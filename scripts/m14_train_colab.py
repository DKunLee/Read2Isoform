#!/usr/bin/env python3
"""M14 Stage 2-B `IsoGemma-CisTrans` Training CLI (`M14-T4`, `D037`/`D038`/`D040`/`D041`).

Supports two execution modes under identical `D037`/`D038` governance and `val`-only selection:
  1. `compact_proxy`: Runnable locally on CPU or Apple Silicon MPS with zero HuggingFace/PEFT/borzoi
     dependencies installed (`D041` lean local env policy).
  2. `colab_gpu`: Guarded lazy-import GPU workflow implementing the verified `D041` coexistence
     recipe (`transformers >= 5.24.0`, `peft`, `borzoi-pytorch --no-deps`, PyTorch native
     `F.scaled_dot_product_attention` RoPE+GQA fallback when `flash_attn` is absent) to extract
     real `johahi/flashzoi-replicate-0` (`MIT`) cis embeddings and `google/cellgemma-e4b`
     (`Apache 2.0`) trans embeddings into SHA-256-verified `CachedEmbeddingStore`s before training
     both full `IsoGemmaCisTrans` and `zero_delta_j` `MarginalOnlyAblation`.

Invariants enforced:
  - Strictly `train` and `val` splits for training, validation, and checkpoint selection (zero
    `confirmation_locked` access; optional `--include-test-cis-cache` extracts frozen `Flashzoi`
    sequence embeddings for `D037`-clean `test` genes only, with zero training/selection on `test`).
  - `allow_training_on_eval_only_outputs == False` everywhere (zero AlphaGenome access).
  - `val`-only checkpoint selection via `select_best_val_checkpoint`.
  - Post-training `CPU float64` `< 1e-12` `audit_swap_equivariance` on reloaded checkpoints.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import importlib
import importlib.machinery
import importlib.util
import json
import math
import sys
import types
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from m14_prepare_features import (  # noqa: E402
    apply_multi_cohort_cis_embeddings,
    atomic_write_json,
    build_data_config,
    canonical_json_sha256,
    compute_cis_cache_coverage,
    filter_dataset_d037_chromosomes,
    ingest_supplementary_test,
    ingest_supplementary_train_val,
    load_toml_config,
    resolve_cli_path,
)

from read2iso.stage1r.capture_v2 import HierarchicalCaptureCalibrator, load_hierarchical_calibrator  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    STAGE2_SCHEMA_VERSION,
    CisTrunkConfig,
    GeneLayerBSample,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LayerBLossConfig,
    LoRAConfig,
    OpenWeightLicenseRegistry,
    PlatformNuisanceConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    SwapEquivarianceReport,
    TransBackboneConfig,
    audit_swap_equivariance,
    load_stage2_checkpoint,
    load_stage2_split_dataset,
)
from read2iso.stage2.baselines import MarginalOnlyAblation  # noqa: E402
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    PerturbationDescriptor,
    build_perturbation_descriptors,
    extract_gene_junction_windows,
    merge_stage2_datasets,
)
from read2iso.stage2.train import (  # noqa: E402
    Stage2TrainConfig,
    Stage2Trainer,
    Stage2TrainRunReport,
    ValCandidateResult,
    select_best_val_checkpoint,
)

DEFAULT_CONFIG_PATH = Path("configs/m14_stage2b.toml")
TrainMode = Literal["compact_proxy", "colab_gpu"]

_DNA_BASE_TO_IDX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}


def _verify_governance(
    cfg: Mapping[str, Any],
    manifest_path: Path,
    *,
    include_test_cis_cache: bool,
) -> tuple[OpenWeightLicenseRegistry, Stage2SplitGuard, dict[str, Any]]:
    gov = cfg["governance"]
    if bool(gov["allow_training_on_eval_only_outputs"]):
        raise ValueError("D037/D038 violation: governance.allow_training_on_eval_only_outputs must be false.")

    registry = OpenWeightLicenseRegistry()
    trans_spec = registry.assert_trainable(str(gov["trans_model_id"]), allow_training_on_eval_only_outputs=False)
    cis_spec = registry.assert_trainable(str(gov["cis_model_id"]), allow_training_on_eval_only_outputs=False)

    blocked_verified: dict[str, bool] = {}
    for blocked in gov.get("eval_only_blocked_models", ()):
        blocked_name = str(blocked)
        if not registry.is_eval_only(blocked_name):
            raise ValueError(f"Expected {blocked_name!r} to be blocked as eval-only.")
        try:
            registry.assert_trainable(blocked_name, allow_training_on_eval_only_outputs=False)
        except ValueError:
            blocked_verified[blocked_name] = True
        else:
            raise ValueError(f"OpenWeightLicenseRegistry unexpectedly allowed eval-only model {blocked_name!r}.")

    split_guard = Stage2SplitGuard.from_manifest(manifest_path)
    split_guard.assert_roles_allowed(frozenset({"train"}), mode="train")
    split_guard.assert_roles_allowed(frozenset({"val"}), mode="val")
    if include_test_cis_cache:
        split_guard.assert_roles_allowed(frozenset({"test"}), mode="eval_test")

    summary: dict[str, Any] = {
        "allow_training_on_eval_only_outputs": False,
        "alphagenome_touched": False,
        "confirmation_locked_touched": False,
        "test_used_for_training_or_selection": False,
        "test_frozen_cis_cache_requested": include_test_cis_cache,
        "trans_model_id": trans_spec.model_id,
        "trans_license_id": trans_spec.license_id,
        "cis_model_id": cis_spec.model_id,
        "cis_license_id": cis_spec.license_id,
        "eval_only_blocked_models": blocked_verified,
        "manifest_path": str(manifest_path),
        "manifest_sha256": split_guard.manifest.manifest_sha256,
    }
    return registry, split_guard, summary


# ---------------------------------------------------------------------------
# D041 Colab GPU Lazy-Import & Native SDPA RoPE+GQA Fallback Protocol
# ---------------------------------------------------------------------------


def _apply_rotary_emb(x: torch.Tensor, rope_dim: int, rope_base: float) -> torch.Tensor:
    """Apply rotary position embeddings to `(B, H, L, D)` tensor on the leading `rope_dim` channels."""
    seq_len = x.shape[2]
    head_dim = x.shape[3]
    rot_dim = min(rope_dim, head_dim)
    if rot_dim < 2 or rot_dim % 2 != 0:
        return x
    inv_freq = 1.0 / (
        rope_base ** (torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32) / float(rot_dim))
    )
    positions = torch.arange(seq_len, device=x.device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)
    sin = torch.sin(freqs).to(dtype=x.dtype).unsqueeze(0).unsqueeze(0)

    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    x_even = x_rot[..., 0::2]
    x_odd = x_rot[..., 1::2]
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    rotated = torch.stack((out_even, out_odd), dim=-1).flatten(-2)
    return torch.cat((rotated, x_pass), dim=-1) if x_pass.shape[-1] > 0 else rotated


class _PyTorchSDPAFlashMHA(nn.Module):
    """D041 PyTorch-native `F.scaled_dot_product_attention` RoPE + GQA drop-in for `flash_attn.modules.mha.MHA`.

    Matches `borzoi-pytorch`'s `johahi/flashzoi-replicate-0` parameter names (`Wqkv` / `out_proj`)
    so pretrained checkpoints load with `0` missing/unexpected keys when prebuilt `flash-attn`
    wheels are unavailable.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        num_heads_kv: int | None = None,
        head_dim: int | None = None,
        qkv_proj_bias: bool = True,
        out_proj_bias: bool = True,
        dropout: float = 0.0,
        causal: bool = False,
        rotary_emb_dim: int = 128,
        rotary_emb_base: float = 20000.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        **_unused_kwargs: Any,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.num_heads_kv = int(num_heads_kv) if num_heads_kv is not None else self.num_heads
        self.head_dim = int(head_dim) if head_dim is not None else (self.embed_dim // self.num_heads)
        if self.num_heads % self.num_heads_kv != 0:
            raise ValueError(
                f"num_heads ({self.num_heads}) must be divisible by num_heads_kv ({self.num_heads_kv})"
            )
        self.dropout = float(dropout)
        self.causal = bool(causal)
        self.rotary_emb_dim = int(rotary_emb_dim)
        self.rotary_emb_base = float(rotary_emb_base)

        qkv_dim = (self.num_heads + 2 * self.num_heads_kv) * self.head_dim
        factory_kwargs: dict[str, Any] = {}
        if device is not None:
            factory_kwargs["device"] = device
        if dtype is not None:
            factory_kwargs["dtype"] = dtype
        self.Wqkv = nn.Linear(self.embed_dim, qkv_dim, bias=qkv_proj_bias, **factory_kwargs)
        self.out_proj = nn.Linear(self.num_heads * self.head_dim, self.embed_dim, bias=out_proj_bias, **factory_kwargs)

    def forward(self, x: torch.Tensor, *_args: Any, **_kwargs: Any) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.Wqkv(x)
        q_size = self.num_heads * self.head_dim
        kv_size = self.num_heads_kv * self.head_dim
        q, k, v = torch.split(qkv, (q_size, kv_size, kv_size), dim=-1)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_heads_kv, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_heads_kv, self.head_dim).transpose(1, 2)

        if self.rotary_emb_dim > 0:
            q = _apply_rotary_emb(q, self.rotary_emb_dim, self.rotary_emb_base)
            k = _apply_rotary_emb(k, self.rotary_emb_dim, self.rotary_emb_base)

        if self.num_heads_kv != self.num_heads:
            repeat_factor = self.num_heads // self.num_heads_kv
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=self.causal,
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
        return self.out_proj(attn_out)


def _install_d041_flash_attn_sdpa_fallback() -> bool:
    """Install PyTorch native SDPA shim for `flash_attn.modules.mha.MHA` when `flash_attn` is absent (`D041`).

    Returns `True` if fallback shim was installed, `False` if native `flash_attn` is already available.
    """
    if importlib.util.find_spec("flash_attn") is not None:
        try:
            importlib.import_module("flash_attn.modules.mha")
            return False
        except ImportError as exc:
            sys.stderr.write(f"[m14_train_colab] flash_attn.modules.mha unavailable ({exc}); installing D041 SDPA shim.\n")

    root_mod = types.ModuleType("flash_attn")
    root_mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn", loader=None, is_package=True)
    root_mod.__path__ = []
    modules_mod = types.ModuleType("flash_attn.modules")
    modules_mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn.modules", loader=None, is_package=True)
    modules_mod.__path__ = []
    mha_mod = types.ModuleType("flash_attn.modules.mha")
    mha_mod.__spec__ = importlib.machinery.ModuleSpec("flash_attn.modules.mha", loader=None, is_package=False)
    mha_mod.MHA = _PyTorchSDPAFlashMHA  # type: ignore[attr-defined]
    modules_mod.mha = mha_mod  # type: ignore[attr-defined]
    root_mod.modules = modules_mod  # type: ignore[attr-defined]

    sys.modules["flash_attn"] = root_mod
    sys.modules["flash_attn.modules"] = modules_mod
    sys.modules["flash_attn.modules.mha"] = mha_mod
    return True


def _lazy_import_colab_stack(
    *,
    use_sdpa_fallback: bool,
) -> tuple[Any, Any, Any, bool]:
    """Lazily import `transformers`, `peft`, and `borzoi_pytorch` strictly inside `colab_gpu` mode (`D041`)."""
    try:
        transformers_mod = importlib.import_module("transformers")
    except ImportError as exc:
        raise ImportError(
            "colab_gpu mode requires `transformers>=5.24.0` (D041). "
            "Install on Colab GPU via: pip install -U 'transformers>=5.24.0' peft && pip install --no-deps borzoi-pytorch"
        ) from exc

    try:
        peft_mod = importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError(
            "colab_gpu mode requires `peft` (D041). Install on Colab GPU via: pip install -U peft"
        ) from exc

    sdpa_fallback_installed = _install_d041_flash_attn_sdpa_fallback() if use_sdpa_fallback else False
    try:
        borzoi_mod = importlib.import_module("borzoi_pytorch")
    except ImportError as exc:
        raise ImportError(
            "colab_gpu mode requires `borzoi-pytorch` installed with `--no-deps` alongside `transformers>=5.24.0` (D041). "
            "Install on Colab GPU via: pip install --no-deps borzoi-pytorch"
        ) from exc

    return transformers_mod, peft_mod, borzoi_mod, sdpa_fallback_installed


def _deterministic_projection_matrix(tag: str, in_dim: int, out_dim: int) -> np.ndarray:
    """Build a deterministic orthonormal-scaled projection matrix `(in_dim, out_dim)` in `float64`."""
    digest = hashlib.sha256(f"{tag}:{in_dim}:{out_dim}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little", signed=False))
    raw = rng.standard_normal((in_dim, out_dim)).astype(np.float64)
    scale = 1.0 / math.sqrt(float(max(1, in_dim)))
    return raw * scale


def _one_hot_encode_dna(sequence: str, target_len: int) -> np.ndarray:
    """One-hot encode uppercase DNA sequence centered into `(4, target_len)` `float32` tensor."""
    arr = np.zeros((4, target_len), dtype=np.float32)
    seq = sequence.upper()
    if len(seq) > target_len:
        trim = (len(seq) - target_len) // 2
        seq = seq[trim : trim + target_len]
    offset = (target_len - len(seq)) // 2
    for idx, base in enumerate(seq):
        b_idx = _DNA_BASE_TO_IDX.get(base)
        if b_idx is not None:
            arr[b_idx, offset + idx] = 1.0
    return arr


def _load_windows_from_jsonl_gz(windows_path: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    with gzip.open(windows_path, mode="rt", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            records[str(item["gene_id"])] = item
    return records


def _collect_sites_by_gene(datasets: Sequence[Stage2Dataset], split_guard: Stage2SplitGuard) -> dict[str, int]:
    sites_by_gene: dict[str, int] = {}
    for ds in datasets:
        for sample in ds.samples:
            m_sites = int(sample.b_tilde.shape[1])
            prev = sites_by_gene.get(sample.gene_id)
            if prev is None or m_sites > prev:
                sites_by_gene[sample.gene_id] = m_sites
    leaked = split_guard.audit_gene_ids_clean(sorted(sites_by_gene.keys()))
    if leaked:
        raise ValueError(f"D037 forbidden genes present prior to Flashzoi extraction: {leaked[:10]}")
    return sites_by_gene


def _load_or_extract_window_records(
    *,
    gtf_path: Path,
    fasta_path: Path,
    window_bp: int,
    windows_path: Path,
    required_gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    allow_partial: bool,
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = _load_windows_from_jsonl_gz(windows_path) if windows_path.is_file() else {}
    missing = [gid for gid in sorted(set(required_gene_ids)) if gid not in records]
    if missing and gtf_path.is_file() and fasta_path.is_file():
        extracted = extract_gene_junction_windows(
            gtf_path,
            fasta_path,
            missing,
            split_guard,
            window_bp=window_bp,
            allow_d037_eval_only=False,
        )
        for gid, win in extracted.items():
            records[gid] = {
                "gene_id": gid,
                "sequence": win.sequence,
                "site_offsets_bp": [list(p) for p in win.site_offsets_bp],
                "window_bp": win.window_bp,
            }
    still_missing = [gid for gid in sorted(set(required_gene_ids)) if gid not in records]
    if still_missing and not allow_partial:
        raise ValueError(
            f"Missing GRCh38 sequence windows for {len(still_missing)} required m_sites > 0 genes "
            f"(sample: {still_missing[:10]}). Run scripts/m14_prepare_features.py with GTF+FASTA "
            f"or pass --allow-partial-cis-cache."
        )
    return records


def _pool_flashzoi_site_choices(
    proj_bins: np.ndarray,
    win_rec: Mapping[str, Any],
    *,
    m_sites: int,
    cis_dim: int,
    input_bp: int,
    bin_stride_bp: float = 32.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Map gene-window splice offsets into centered `Flashzoi` output bins (strictly inside the centered gene span).

    `_one_hot_encode_dna` centers the `win_bp`-length gene sequence inside `input_bp` (`524,288` bp).
    `johahi/flashzoi-replicate-0` outputs `6,144` bins spanning the central `196,608` bp at `32.0` bp/bin
    centered at `n_bins / 2.0`. Each offset `bp in [0, win_bp]` is mapped via
    `center_bin + (bp - win_bp / 2.0) / bp_per_bin` and clamped strictly within the centered gene window
    `[win_min_bin, win_max_bin]` so flanking zero-padding bins are never indexed.
    """
    n_bins = int(proj_bins.shape[0])
    if n_bins < 1:
        raise ValueError("Flashzoi trunk emitted zero sequence bins.")
    site_offsets = win_rec.get("site_offsets_bp", [])
    win_bp = max(1, int(win_rec.get("window_bp", len(str(win_rec["sequence"])))))
    center_bin = float(n_bins) / 2.0
    bp_per_bin = (
        float(bin_stride_bp)
        if (float(n_bins) * float(bin_stride_bp) <= float(input_bp) + 1e-6)
        else (float(input_bp) / float(n_bins))
    )
    half_win_bp = float(win_bp) / 2.0
    half_win_bins = half_win_bp / bp_per_bin
    win_min_bin = max(0, int(math.floor(center_bin - half_win_bins)))
    win_max_bin = min(n_bins - 1, max(win_min_bin, int(math.ceil(center_bin + half_win_bins)) - 1))

    def _bp_to_centered_bin(bp_offset: float) -> int:
        raw_bin = int(math.floor(center_bin + (bp_offset - half_win_bp) / bp_per_bin))
        return min(win_max_bin, max(win_min_bin, raw_bin))

    c0 = np.zeros((m_sites, cis_dim), dtype=np.float64)
    c1 = np.zeros((m_sites, cis_dim), dtype=np.float64)
    for m_idx in range(m_sites):
        if m_idx < len(site_offsets):
            donor_bp = float(site_offsets[m_idx][0])
            acc_bp = float(site_offsets[m_idx][1])
        else:
            donor_bp = ((2.0 * m_idx + 1.0) / float(2 * m_sites + 1)) * float(win_bp)
            acc_bp = ((2.0 * m_idx + 2.0) / float(2 * m_sites + 1)) * float(win_bp)
        c0[m_idx] = proj_bins[_bp_to_centered_bin(donor_bp)]
        c1[m_idx] = proj_bins[_bp_to_centered_bin(acc_bp)]
    return c0, c1


def _validate_existing_flashzoi_store(
    store: CachedEmbeddingStore,
    datasets: Sequence[Stage2Dataset],
    *,
    expected_dim: int,
    allow_partial: bool,
) -> None:
    if int(store.manifest.embedding_dim) != int(expected_dim):
        raise ValueError(
            f"Cached Flashzoi store embedding_dim ({store.manifest.embedding_dim}) != expected ({expected_dim})."
        )
    for idx, ds in enumerate(datasets):
        cov = compute_cis_cache_coverage(ds, store)
        if cov["n_shape_mismatches"] > 0:
            raise ValueError(
                f"Cached Flashzoi store has shape mismatches on dataset[{idx}]: {cov['shape_mismatch_sample']}"
            )
        if cov["n_missing_genes"] > 0 and not allow_partial:
            raise ValueError(
                f"Cached Flashzoi store missing {cov['n_missing_genes']} required genes on dataset[{idx}] "
                f"(sample: {cov['missing_gene_ids_sample']}). Re-extract or pass --allow-partial-cis-cache."
            )


def _extract_or_load_flashzoi_cache(
    *,
    cache_path: Path,
    cfg: Mapping[str, Any],
    datasets: Sequence[Stage2Dataset],
    windows_path: Path,
    gtf_path: Path,
    fasta_path: Path,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
    borzoi_mod: Any,
    gpu_device: torch.device,
    gpu_dtype: torch.dtype,
    allow_partial: bool,
) -> CachedEmbeddingStore:
    colab_cfg = cfg["colab_gpu"]
    cis_model_id = str(colab_cfg["flashzoi_model_id"])
    registry.assert_trainable(cis_model_id, allow_training_on_eval_only_outputs=False)
    cis_dim = int(colab_cfg["cis_embedding_dim"])
    input_bp = int(colab_cfg.get("flashzoi_input_bp", 524288))
    bin_stride_bp = float(colab_cfg.get("flashzoi_bin_stride_bp", 32.0))

    if cache_path.is_file():
        existing = CachedEmbeddingStore.load(cache_path, registry=registry)
        _validate_existing_flashzoi_store(existing, datasets, expected_dim=cis_dim, allow_partial=allow_partial)
        return existing

    sites_by_gene = _collect_sites_by_gene(datasets, split_guard)
    required_genes = [gid for gid, m_sites in sorted(sites_by_gene.items()) if m_sites > 0]
    window_records = _load_or_extract_window_records(
        gtf_path=gtf_path,
        fasta_path=fasta_path,
        window_bp=int(cfg["data"]["window_bp"]),
        windows_path=windows_path,
        required_gene_ids=required_genes,
        split_guard=split_guard,
        allow_partial=allow_partial,
    )

    borzoi_cls = getattr(borzoi_mod, "Borzoi", None)
    if borzoi_cls is None:
        raise AttributeError("borzoi_pytorch module does not expose Borzoi class.")

    flashzoi = borzoi_cls.from_pretrained(cis_model_id).to(device=gpu_device, dtype=gpu_dtype)
    flashzoi.eval()

    embeddings: dict[str, np.ndarray] = {}
    proj_cache: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for gene_id in required_genes:
            m_sites = sites_by_gene[gene_id]
            win_rec = window_records.get(gene_id)
            if win_rec is None:
                continue
            one_hot = _one_hot_encode_dna(str(win_rec["sequence"]), target_len=input_bp)
            seq_tensor = torch.from_numpy(one_hot).unsqueeze(0).to(device=gpu_device, dtype=gpu_dtype)
            trunk_emb = flashzoi.get_embs_after_crop(seq_tensor) if hasattr(flashzoi, "get_embs_after_crop") else flashzoi(seq_tensor)
            emb_t = trunk_emb[0].detach().to(device="cpu", dtype=torch.float64)
            if emb_t.ndim == 2 and emb_t.shape[0] < emb_t.shape[1]:
                emb_t = emb_t.transpose(0, 1)
            emb_np = emb_t.numpy()
            c_dim = int(emb_np.shape[1])
            if c_dim not in proj_cache:
                proj_cache[c_dim] = _deterministic_projection_matrix(f"flashzoi|{cis_model_id}", c_dim, cis_dim)
            c0, c1 = _pool_flashzoi_site_choices(
                emb_np @ proj_cache[c_dim],
                win_rec,
                m_sites=m_sites,
                cis_dim=cis_dim,
                input_bp=input_bp,
                bin_stride_bp=bin_stride_bp,
            )
            embeddings[f"{gene_id}::choice0"] = c0
            embeddings[f"{gene_id}::choice1"] = c1

    del flashzoi
    gc.collect()
    if gpu_device.type == "cuda":
        torch.cuda.empty_cache()

    if not embeddings:
        raise RuntimeError(
            "Flashzoi extraction produced zero gene embeddings; verify gene_sequence_windows.jsonl.gz matches dataset genes."
        )

    store = CachedEmbeddingStore(
        backbone_model_id=cis_model_id,
        backbone_role="cis",
        embeddings=embeddings,
        metadata={
            "source": "colab_gpu_flashzoi_d041",
            "input_bp": input_bp,
            "bin_stride_bp": bin_stride_bp,
            "n_genes": len(embeddings) // 2,
        },
        registry=registry,
    )
    store.save(cache_path)
    return store


def _extract_or_load_cellgemma_cache(
    *,
    cache_path: Path,
    cfg: Mapping[str, Any],
    datasets: Sequence[Stage2Dataset],
    registry: OpenWeightLicenseRegistry,
    transformers_mod: Any,
    gpu_device: torch.device,
    gpu_dtype: torch.dtype,
) -> CachedEmbeddingStore:
    colab_cfg = cfg["colab_gpu"]
    trans_model_id = str(colab_cfg["cellgemma_model_id"])
    registry.assert_trainable(trans_model_id, allow_training_on_eval_only_outputs=False)
    state_dim = int(colab_cfg["cell_state_dim"])
    pert_dim = int(colab_cfg["pert_embedding_dim"])
    if state_dim != pert_dim:
        raise ValueError(
            f"Single CellGemma CachedEmbeddingStore requires cell_state_dim == pert_embedding_dim, got {state_dim} vs {pert_dim}."
        )

    if cache_path.is_file():
        existing = CachedEmbeddingStore.load(cache_path, registry=registry)
        if int(existing.manifest.embedding_dim) != state_dim:
            raise ValueError(
                f"Cached CellGemma store embedding_dim ({existing.manifest.embedding_dim}) != expected ({state_dim})."
            )
        return existing

    prompts: dict[str, str] = {}
    contexts_with_control: set[tuple[str, str]] = set()
    all_contexts: set[tuple[str, str]] = set()
    for ds in datasets:
        for sample in ds.samples:
            ctx_pair = (sample.cohort_id, sample.cell_context)
            all_contexts.add(ctx_pair)
            ctx_key = f"{sample.cohort_id}::{sample.cell_context}"
            prompts.setdefault(
                ctx_key,
                f"Cell context: {sample.cell_context}; cohort: {sample.cohort_id}; platform: {sample.platform}.",
            )
            pert_key = f"{sample.cohort_id}::{sample.cell_context}::{sample.perturbation_id}"
            prompts.setdefault(
                pert_key,
                f"Perturbation: {sample.perturbation_id}; MoA: {sample.moa_family}; cell: {sample.cell_context}; is_control: {sample.is_control}.",
            )
            if sample.is_control:
                contexts_with_control.add(ctx_pair)

    for cohort_id, cell_ctx in sorted(all_contexts - contexts_with_control):
        ctrl_key = f"{cohort_id}::{cell_ctx}::__CONTROL__"
        prompts.setdefault(
            ctrl_key,
            f"Perturbation: __CONTROL__; MoA: control; cell: {cell_ctx}; is_control: True.",
        )

    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(trans_model_id)
    if tokenizer.pad_token is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    cg_model = transformers_mod.AutoModel.from_pretrained(
        trans_model_id,
        torch_dtype=gpu_dtype,
    ).to(gpu_device)
    cg_model.eval()

    embeddings: dict[str, np.ndarray] = {}
    proj_mat: np.ndarray | None = None
    with torch.no_grad():
        for key in sorted(prompts.keys()):
            encoded = tokenizer(
                prompts[key],
                return_tensors="pt",
                truncation=True,
                max_length=128,
            ).to(gpu_device)
            outputs = cg_model(**encoded)
            hidden = outputs.last_hidden_state[0].detach().to(device="cpu", dtype=torch.float64)
            pooled = hidden.mean(dim=0).numpy()
            if proj_mat is None:
                proj_mat = _deterministic_projection_matrix(f"cellgemma|{trans_model_id}", int(pooled.shape[0]), state_dim)
            vec = (pooled @ proj_mat).astype(np.float64)
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec = vec / norm
            embeddings[key] = vec

    del cg_model
    del tokenizer
    gc.collect()
    if gpu_device.type == "cuda":
        torch.cuda.empty_cache()

    store = CachedEmbeddingStore(
        backbone_model_id=trans_model_id,
        backbone_role="trans",
        embeddings=embeddings,
        metadata={
            "source": "colab_gpu_cellgemma_d041",
            "transformers_version": getattr(transformers_mod, "__version__", "unknown"),
            "n_prompts": len(embeddings),
        },
        registry=registry,
    )
    store.save(cache_path)
    return store


# ---------------------------------------------------------------------------
# Model, Data, and Training Builders
# ---------------------------------------------------------------------------


def _build_model_config(
    cfg: Mapping[str, Any],
    *,
    mode: TrainMode,
    n_platforms: int,
    n_batches: int,
    cis_in_dim: int,
    state_dim: int,
    pert_dim: int,
    seed: int,
) -> IsoGemmaCisTransConfig:
    gov = cfg["governance"]
    model_cfg = cfg["model"]
    trans_cfg = model_cfg["trans"]
    cis_cfg = model_cfg["cis"]
    nuis_cfg = model_cfg["nuisance"]
    colab_cfg = cfg["colab_gpu"]

    if mode == "colab_gpu":
        hidden_dim = int(colab_cfg["hidden_dim"])
        z_trans_dim = int(colab_cfg["z_trans_dim"])
        n_layers = int(colab_cfg["n_layers"])
        n_heads = int(colab_cfg["n_heads"])
        lora_rank = int(colab_cfg["lora_rank"])
        lora_alpha = float(colab_cfg["lora_alpha"])
        lora_dropout = float(colab_cfg["lora_dropout"])
    else:
        hidden_dim = int(trans_cfg["hidden_dim"])
        z_trans_dim = int(trans_cfg["z_trans_dim"])
        n_layers = int(trans_cfg["n_layers"])
        n_heads = int(cis_cfg["n_heads"])
        lora_rank = int(trans_cfg["lora_rank"])
        lora_alpha = float(trans_cfg["lora_alpha"])
        lora_dropout = float(trans_cfg["lora_dropout"])

    lora = LoRAConfig(
        rank=lora_rank,
        alpha=lora_alpha,
        dropout=lora_dropout,
        target_modules=tuple(str(m) for m in trans_cfg["lora_target_modules"]),
    )
    trans = TransBackboneConfig(
        model_id=str(gov["trans_model_id"]),
        mode="compact_proxy",
        state_dim=state_dim,
        pert_dim=pert_dim,
        hidden_dim=hidden_dim,
        z_trans_dim=z_trans_dim,
        n_layers=n_layers,
        lora=lora,
        seed=seed,
        allow_training_on_eval_only_outputs=False,
    )
    cis = CisTrunkConfig(
        model_id=str(gov["cis_model_id"]),
        mode="compact_proxy",
        cis_in_dim=cis_in_dim,
        hidden_dim=hidden_dim,
        n_layers=n_layers,
        n_heads=n_heads,
        z_trans_dim=z_trans_dim,
        seed=seed,
        allow_training_on_eval_only_outputs=False,
    )
    nuisance = PlatformNuisanceConfig(
        n_platforms=max(1, int(n_platforms)),
        n_batches=max(1, int(n_batches)),
        embed_dim=int(nuis_cfg["embed_dim"]),
        nuisance_max_abs=float(nuis_cfg["nuisance_max_abs"]),
        l2_weight=float(nuis_cfg["l2_weight"]),
    )
    return IsoGemmaCisTransConfig(
        trans=trans,
        cis=cis,
        nuisance=nuisance,
        iso_in_dim=int(model_cfg["iso_in_dim"]),
        unk_in_dim=int(model_cfg["unk_in_dim"]),
        h_max=float(model_cfg["h_max"]),
        j_max=float(model_cfg["j_max"]),
        unk_max=float(model_cfg["unk_max"]),
        pair_rank=int(model_cfg["pair_rank"]),
    )


def _pick_swap_audit_sample(
    val_dataset: Stage2Dataset,
    train_dataset: Stage2Dataset,
    val_descriptors: Mapping[str, PerturbationDescriptor],
    train_descriptors: Mapping[str, PerturbationDescriptor],
) -> tuple[GeneLayerBSample, PerturbationDescriptor]:
    for ds, descs in ((val_dataset, val_descriptors), (train_dataset, train_descriptors)):
        candidates = sorted(
            ds.samples,
            key=lambda s: (
                s.identifiability_weight > 0.0,
                len(s.active_pairs) > 0,
                int(s.b_tilde.shape[1]) > 0,
                not s.is_control,
                s.likelihoods.n_reads,
            ),
            reverse=True,
        )
        if candidates:
            chosen = candidates[0]
            return chosen, descs[chosen.sample_id]
    raise RuntimeError("No samples available for post-training CPU float64 swap equivariance audit.")


def _audit_reloaded_checkpoint_cpu_f64(
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    audit_sample: GeneLayerBSample,
    audit_desc: PerturbationDescriptor,
    *,
    swap_tol: float,
) -> SwapEquivarianceReport:
    loaded_model, manifest = load_stage2_checkpoint(
        checkpoint_path,
        expected_sha256=checkpoint_sha256,
        map_location="cpu",
    )
    if manifest.state_sha256 != checkpoint_sha256:
        raise AssertionError("Reloaded checkpoint SHA-256 mismatch.")
    loaded_model = loaded_model.to(device=torch.device("cpu"), dtype=torch.float64)
    loaded_model.eval()
    cell_t = torch.from_numpy(np.ascontiguousarray(audit_desc.cell_state_vector, dtype=np.float64))
    pert_t = torch.from_numpy(np.ascontiguousarray(audit_desc.pert_vector, dtype=np.float64))
    report = audit_swap_equivariance(loaded_model, audit_sample, cell_t, pert_t, tol=swap_tol)
    if not report.passed:
        raise AssertionError(
            f"Reloaded checkpoint failed CPU float64 swap audit: max_overall_err={report.max_overall_err} >= {swap_tol}"
        )
    return report


def _serialize_train_report(report: Stage2TrainRunReport) -> dict[str, Any]:
    return {
        "run_id": report.run_id,
        "best_epoch": report.best_epoch,
        "best_val_total_loss": report.best_val_total_loss,
        "best_val_read_nll": report.best_val_read_nll,
        "best_val_mean_jsd": report.best_val_mean_jsd,
        "checkpoint_path": report.checkpoint_path,
        "checkpoint_sha256": report.checkpoint_sha256,
        "trainable_param_count": report.trainable_param_count,
        "frozen_param_count": report.frozen_param_count,
        "device_used": report.device_used,
        "dtype_used": report.dtype_used,
        "zero_delta_j": report.config.zero_delta_j,
        "learning_rate": report.config.learning_rate,
        "swap_report": asdict(report.swap_report) if report.swap_report is not None else None,
        "history": [asdict(ep) for ep in report.history],
    }


def _load_compact_proxy_optional_caches(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    *,
    flashzoi_cache_path: Path,
    cellgemma_cache_path: Path,
    registry: OpenWeightLicenseRegistry,
) -> tuple[CachedEmbeddingStore | None, CachedEmbeddingStore | None, int, int, int]:
    cis_in_dim = int(cfg["data"]["cis_in_dim"])
    state_dim = int(cfg["model"]["trans"]["state_dim"])
    pert_dim = int(cfg["model"]["trans"]["pert_dim"])
    flashzoi_store: CachedEmbeddingStore | None = None
    cellgemma_store: CachedEmbeddingStore | None = None

    if args.flashzoi_cache is not None:
        if not flashzoi_cache_path.is_file():
            raise FileNotFoundError(f"Explicit --flashzoi-cache file does not exist: {flashzoi_cache_path}")
        flashzoi_store = CachedEmbeddingStore.load(flashzoi_cache_path, registry=registry)
        cis_in_dim = int(flashzoi_store.manifest.embedding_dim)
    if args.cellgemma_cache is not None:
        if not cellgemma_cache_path.is_file():
            raise FileNotFoundError(f"Explicit --cellgemma-cache file does not exist: {cellgemma_cache_path}")
        cellgemma_store = CachedEmbeddingStore.load(cellgemma_cache_path, registry=registry)
        state_dim = int(cellgemma_store.manifest.embedding_dim)
        pert_dim = int(cellgemma_store.manifest.embedding_dim)
    return flashzoi_store, cellgemma_store, cis_in_dim, state_dim, pert_dim


def _load_test_dataset_for_frozen_cis_only(
    cfg: Mapping[str, Any],
    *,
    store_root: Path,
    option_a_dir: Path,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator] | None,
    split_guard: Stage2SplitGuard,
    max_genes_per_shard: int | None,
    max_matrix_genes: int,
    cis_in_dim: int,
) -> Stage2Dataset:
    """Load `D037`-clean `test` genes ONLY for frozen Flashzoi cis-sequence cache extraction (never trained on)."""
    test_cfg = build_data_config(
        cfg,
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        max_genes_per_shard=max_genes_per_shard,
        cis_in_dim=cis_in_dim,
    )
    test_store_ds = load_stage2_split_dataset(store_root, split_guard, calibrators=calibrators, config=test_cfg)
    opt_a_test_ds, _ = ingest_supplementary_test(
        cfg,
        option_a_dir=option_a_dir,
        split_guard=split_guard,
        test_data_cfg=test_cfg,
        max_matrix_genes=max_matrix_genes,
    )
    all_test_parts = [test_store_ds, *opt_a_test_ds]
    return merge_stage2_datasets(all_test_parts, split_guard=split_guard) if len(all_test_parts) > 1 else test_store_ds


def _prepare_caches_and_datasets(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    *,
    mode: TrainMode,
    paths: Mapping[str, Path],
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator] | None,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
) -> tuple[
    Stage2Dataset,
    Stage2Dataset,
    CachedEmbeddingStore | None,
    CachedEmbeddingStore | None,
    tuple[int, int, int],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    colab_cfg = cfg["colab_gpu"]
    allow_partial = bool(args.allow_partial_cis_cache)
    max_matrix_genes = (
        int(args.max_matrix_genes)
        if args.max_matrix_genes is not None
        else int(cfg["data"].get("max_matrix_genes", 256))
    )

    if mode == "colab_gpu":
        cis_in_dim = int(colab_cfg["cis_embedding_dim"])
        state_dim = int(colab_cfg["cell_state_dim"])
        pert_dim = int(colab_cfg["pert_embedding_dim"])
        flashzoi_store, cellgemma_store = None, None
    else:
        flashzoi_store, cellgemma_store, cis_in_dim, state_dim, pert_dim = _load_compact_proxy_optional_caches(
            args,
            cfg,
            flashzoi_cache_path=paths["flashzoi_cache"],
            cellgemma_cache_path=paths["cellgemma_cache"],
            registry=registry,
        )

    train_cfg = build_data_config(
        cfg, allowed_roles=frozenset({"train"}), mode="train", max_genes_per_shard=args.max_genes_per_shard, cis_in_dim=cis_in_dim
    )
    val_cfg = build_data_config(
        cfg, allowed_roles=frozenset({"val"}), mode="val", max_genes_per_shard=args.max_genes_per_shard, cis_in_dim=cis_in_dim
    )
    train_store_ds = load_stage2_split_dataset(paths["store_root"], split_guard, calibrators=calibrators, config=train_cfg)
    val_store_ds = load_stage2_split_dataset(paths["store_root"], split_guard, calibrators=calibrators, config=val_cfg)
    if len(train_store_ds) == 0 or len(val_store_ds) == 0:
        raise RuntimeError(f"Empty train ({len(train_store_ds)}) or val ({len(val_store_ds)}) dataset loaded from {paths['store_root']}.")

    supp_train_ds, supp_val_ds, supp_info = ingest_supplementary_train_val(
        cfg,
        longcell_dir=paths["longcell_dir"],
        longbench_dir=paths["longbench_dir"],
        option_a_dir=paths["option_a_dir"],
        prepared_dir=paths["output_dir"] / "prepared_tables",
        split_guard=split_guard,
        train_data_cfg=train_cfg,
        val_data_cfg=val_cfg,
        max_matrix_genes=max_matrix_genes,
    )
    train_dataset = (
        merge_stage2_datasets([train_store_ds, *supp_train_ds], split_guard=split_guard) if supp_train_ds else train_store_ds
    )
    val_dataset = (
        merge_stage2_datasets([val_store_ds, *supp_val_ds], split_guard=split_guard) if supp_val_ds else val_store_ds
    )
    train_dataset, _ = filter_dataset_d037_chromosomes(train_dataset, paths["gtf_path"], split_guard)
    val_dataset, _ = filter_dataset_d037_chromosomes(val_dataset, paths["gtf_path"], split_guard)

    colab_runtime_info: dict[str, Any] = {
        "mode": mode,
        "sdpa_fallback_installed": False,
        "test_frozen_cis_cache_extracted": False,
    }
    if mode == "colab_gpu":
        transformers_mod, peft_mod, borzoi_mod, sdpa_installed = _lazy_import_colab_stack(
            use_sdpa_fallback=bool(colab_cfg.get("use_sdpa_fallback_when_no_flash_attn", True)),
        )
        gpu_device_str = args.device if args.device is not None else str(colab_cfg.get("device", "cuda"))
        if gpu_device_str == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("colab_gpu mode requires CUDA GPU (`torch.cuda.is_available() == False`).")
        gpu_device = torch.device(gpu_device_str)
        gpu_dtype = torch.bfloat16 if str(colab_cfg.get("dtype", "bfloat16")) == "bfloat16" else torch.float32

        cis_extraction_datasets: list[Stage2Dataset] = [train_dataset, val_dataset]
        if bool(args.include_test_cis_cache):
            test_cis_only_ds = _load_test_dataset_for_frozen_cis_only(
                cfg,
                store_root=paths["store_root"],
                option_a_dir=paths["option_a_dir"],
                calibrators=calibrators,
                split_guard=split_guard,
                max_genes_per_shard=args.max_genes_per_shard,
                max_matrix_genes=max_matrix_genes,
                cis_in_dim=cis_in_dim,
            )
            test_cis_only_ds, _ = filter_dataset_d037_chromosomes(test_cis_only_ds, paths["gtf_path"], split_guard)
            cis_extraction_datasets.append(test_cis_only_ds)

        flashzoi_store = _extract_or_load_flashzoi_cache(
            cache_path=paths["flashzoi_cache"],
            cfg=cfg,
            datasets=cis_extraction_datasets,
            windows_path=paths["windows_path"],
            gtf_path=paths["gtf_path"],
            fasta_path=paths["fasta_path"],
            split_guard=split_guard,
            registry=registry,
            borzoi_mod=borzoi_mod,
            gpu_device=gpu_device,
            gpu_dtype=gpu_dtype,
            allow_partial=allow_partial,
        )
        cellgemma_store = _extract_or_load_cellgemma_cache(
            cache_path=paths["cellgemma_cache"],
            cfg=cfg,
            datasets=(train_dataset, val_dataset),
            registry=registry,
            transformers_mod=transformers_mod,
            gpu_device=gpu_device,
            gpu_dtype=gpu_dtype,
        )
        colab_runtime_info = {
            "mode": mode,
            "sdpa_fallback_installed": sdpa_installed,
            "transformers_version": getattr(transformers_mod, "__version__", "unknown"),
            "peft_version": getattr(peft_mod, "__version__", "unknown"),
            "gpu_device": str(gpu_device),
            "test_frozen_cis_cache_extracted": bool(args.include_test_cis_cache),
            "flashzoi_cache_sha256": flashzoi_store.manifest.weights_sha256,
            "cellgemma_cache_sha256": cellgemma_store.manifest.weights_sha256,
        }

    cis_coverage_info: dict[str, Any] = {}
    if flashzoi_store is not None:
        cis_coverage_info = {
            "train": compute_cis_cache_coverage(train_dataset, flashzoi_store),
            "val": compute_cis_cache_coverage(val_dataset, flashzoi_store),
        }
        strict_cis = not allow_partial
        train_dataset = apply_multi_cohort_cis_embeddings(train_dataset, flashzoi_store, split_guard=split_guard, strict=strict_cis)
        val_dataset = apply_multi_cohort_cis_embeddings(val_dataset, flashzoi_store, split_guard=split_guard, strict=strict_cis)

    return (
        train_dataset,
        val_dataset,
        flashzoi_store,
        cellgemma_store,
        (cis_in_dim, state_dim, pert_dim),
        colab_runtime_info,
        supp_info,
        cis_coverage_info,
    )


def _run_val_candidate_sweep(
    *,
    candidate_lrs: Sequence[float],
    base_train_kwargs: Mapping[str, Any],
    model_cfg: IsoGemmaCisTransConfig,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    train_descriptors: Mapping[str, PerturbationDescriptor],
    val_descriptors: Mapping[str, PerturbationDescriptor],
    registry: OpenWeightLicenseRegistry,
    split_guard: Stage2SplitGuard,
    seed: int,
) -> tuple[ValCandidateResult, list[dict[str, Any]]]:
    val_candidates: list[ValCandidateResult] = []
    candidate_reports: list[dict[str, Any]] = []
    for idx, lr in enumerate(candidate_lrs):
        cand_id = f"isogemma_full_cand{idx}_lr{lr:.0e}".replace("+", "").replace("-", "m")
        train_config = Stage2TrainConfig(
            **base_train_kwargs,
            learning_rate=lr,
            seed=seed + idx,
            zero_delta_j=False,
        )
        torch.manual_seed(seed + idx)
        model = IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float32)
        run_report = Stage2Trainer(model, train_config, split_guard=split_guard).fit(
            train_dataset,
            val_dataset,
            train_descriptors=train_descriptors,
            val_descriptors=val_descriptors,
            run_id=cand_id,
        )
        candidate_reports.append(_serialize_train_report(run_report))
        if run_report.checkpoint_path is None or run_report.checkpoint_sha256 is None or run_report.swap_report is None:
            raise RuntimeError(f"Candidate {cand_id} did not emit checkpoint and swap_report.")
        val_candidates.append(
            ValCandidateResult(
                candidate_id=cand_id,
                config=train_config,
                model_config=model_cfg,
                best_epoch=run_report.best_epoch,
                best_val_total_loss=run_report.best_val_total_loss,
                best_val_read_nll=run_report.best_val_read_nll,
                best_val_mean_jsd=run_report.best_val_mean_jsd,
                checkpoint_path=run_report.checkpoint_path,
                checkpoint_sha256=run_report.checkpoint_sha256,
                swap_report=run_report.swap_report,
            )
        )
    return select_best_val_checkpoint(val_candidates), candidate_reports


def _train_and_audit_marginal_ablation(
    *,
    enabled: bool,
    learning_rate: float,
    base_train_kwargs: Mapping[str, Any],
    model_cfg: IsoGemmaCisTransConfig,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    train_descriptors: Mapping[str, PerturbationDescriptor],
    val_descriptors: Mapping[str, PerturbationDescriptor],
    audit_sample: GeneLayerBSample,
    audit_desc: PerturbationDescriptor,
    registry: OpenWeightLicenseRegistry,
    split_guard: Stage2SplitGuard,
    seed: int,
    swap_tol: float,
) -> dict[str, Any]:
    if not enabled:
        return {
            "checkpoint_path": None,
            "checkpoint_sha256": None,
            "reloaded_cpu_f64_swap_audit": None,
            "run_report": None,
        }
    marginal_cfg = Stage2TrainConfig(
        **base_train_kwargs,
        learning_rate=learning_rate,
        seed=seed,
        zero_delta_j=True,
    )
    torch.manual_seed(seed)
    marginal_model = IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float32)
    marginal_run = Stage2Trainer(marginal_model, marginal_cfg, split_guard=split_guard).fit(
        train_dataset,
        val_dataset,
        train_descriptors=train_descriptors,
        val_descriptors=val_descriptors,
        run_id="isogemma_marginal_j0",
    )
    if marginal_run.checkpoint_path is None or marginal_run.checkpoint_sha256 is None:
        raise RuntimeError("MarginalOnlyAblation run did not produce a checkpoint.")
    reloaded_swap = _audit_reloaded_checkpoint_cpu_f64(
        marginal_run.checkpoint_path,
        marginal_run.checkpoint_sha256,
        audit_sample,
        audit_desc,
        swap_tol=swap_tol,
    )
    marginal_loaded, _ = load_stage2_checkpoint(
        marginal_run.checkpoint_path,
        expected_sha256=marginal_run.checkpoint_sha256,
        map_location="cpu",
    )
    ablation_pred = MarginalOnlyAblation(marginal_loaded).predict_sample(audit_sample, audit_desc)
    if ablation_pred.delta_j.size > 0 and float(np.max(np.abs(ablation_pred.delta_j))) != 0.0:
        raise AssertionError("MarginalOnlyAblation emitted non-zero delta_j.")
    return {
        "checkpoint_path": marginal_run.checkpoint_path,
        "checkpoint_sha256": marginal_run.checkpoint_sha256,
        "reloaded_cpu_f64_swap_audit": asdict(reloaded_swap),
        "run_report": _serialize_train_report(marginal_run),
    }


def _cache_summary_dict(path: Path, store: CachedEmbeddingStore | None) -> dict[str, Any]:
    return {
        "path": str(path),
        "loaded": store is not None,
        "weights_sha256": store.manifest.weights_sha256 if store is not None else None,
        "n_entries": store.manifest.n_entries if store is not None else 0,
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train M14 Stage 2-B IsoGemma-CisTrans + J=0 MarginalOnlyAblation with val-only selection.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to M14 Stage 2-B TOML config (default: configs/m14_stage2b.toml).",
    )
    parser.add_argument(
        "--mode",
        choices=("compact_proxy", "colab_gpu"),
        default="compact_proxy",
        help="Execution mode: local compact_proxy (CPU/MPS) or D041 colab_gpu (CUDA real backbones).",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--max-genes-per-shard", type=int, default=None, help="Override max genes loaded per shard.")
    parser.add_argument("--max-matrix-genes", type=int, default=None, help="Override max genes per supplementary TSV.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory for checkpoints and summary.")
    parser.add_argument(
        "--flashzoi-cache",
        type=Path,
        default=None,
        help="Path to verified Flashzoi cis CachedEmbeddingStore (.npz) to load or create.",
    )
    parser.add_argument(
        "--cellgemma-cache",
        type=Path,
        default=None,
        help="Path to verified CellGemma trans CachedEmbeddingStore (.npz) to load or create.",
    )
    parser.add_argument(
        "--include-test-cis-cache",
        action="store_true",
        help="In colab_gpu mode, also extract pure frozen Flashzoi cis embeddings for D037-clean test genes (zero training on test).",
    )
    parser.add_argument(
        "--allow-partial-cis-cache",
        action="store_true",
        help="Opt-in fallback allowing partial Flashzoi cis cache coverage (default: strict=True complete coverage).",
    )
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 calibrator JSON path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--fasta-path", type=Path, default=None, help="Override GRCh38 genome FASTA path.")
    parser.add_argument("--longcell-dir", type=Path, default=None, help="Override persisted Longcell processed directory.")
    parser.add_argument("--longbench-counts-dir", type=Path, default=None, help="Override persisted LongBench counts directory.")
    parser.add_argument("--option-a-dir", type=Path, default=None, help="Override optional Option A processed TSV directory.")
    parser.add_argument("--windows-path", type=Path, default=None, help="Override prepared gene_sequence_windows.jsonl.gz path.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (auto, cpu, mps, cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    return parser.parse_args(argv)


def _resolve_all_paths(args: argparse.Namespace, cfg: Mapping[str, Any]) -> dict[str, Path]:
    paths_cfg = cfg["paths"]
    return {
        "store_root": resolve_cli_path(args.store_root, paths_cfg, "store_root", require_exists_if_override=True, expect_dir=True),
        "manifest_path": resolve_cli_path(args.manifest_path, paths_cfg, "manifest_path", require_exists_if_override=True),
        "calibrator_path": resolve_cli_path(args.calibrator_path, paths_cfg, "calibrator_path", require_exists_if_override=True),
        "gtf_path": resolve_cli_path(args.gtf_path, paths_cfg, "gtf_path", require_exists_if_override=True),
        "fasta_path": resolve_cli_path(args.fasta_path, paths_cfg, "fasta_path", require_exists_if_override=True),
        "longcell_dir": resolve_cli_path(args.longcell_dir, paths_cfg, "longcell_dir", require_exists_if_override=True, expect_dir=True),
        "longbench_dir": resolve_cli_path(
            args.longbench_counts_dir, paths_cfg, "longbench_counts_dir", require_exists_if_override=True, expect_dir=True
        ),
        "option_a_dir": resolve_cli_path(args.option_a_dir, paths_cfg, "option_a_dir", require_exists_if_override=True, expect_dir=True),
        "windows_path": resolve_cli_path(args.windows_path, paths_cfg, "gene_windows_path", require_exists_if_override=True),
        "output_dir": resolve_cli_path(args.output_dir, paths_cfg, "output_dir"),
        "flashzoi_cache": resolve_cli_path(args.flashzoi_cache, paths_cfg, "flashzoi_cache_path"),
        "cellgemma_cache": resolve_cli_path(args.cellgemma_cache, paths_cfg, "cellgemma_cache_path"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    mode: TrainMode = args.mode
    train_cfg_raw = cfg["training"]
    colab_cfg = cfg["colab_gpu"]
    loss_cfg_raw = cfg["loss"]

    paths = _resolve_all_paths(args, cfg)
    ckpt_dir = paths["output_dir"] / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    registry, split_guard, governance_summary = _verify_governance(
        cfg, paths["manifest_path"], include_test_cis_cache=bool(args.include_test_cis_cache)
    )
    seed = int(args.seed) if args.seed is not None else int(train_cfg_raw["seed"])

    calibrators: dict[PlatformType, HierarchicalCaptureCalibrator] | None = None
    if paths["calibrator_path"].is_file():
        calibrators = load_hierarchical_calibrator(paths["calibrator_path"])

    (
        train_dataset,
        val_dataset,
        flashzoi_store,
        cellgemma_store,
        (cis_in_dim, state_dim, pert_dim),
        colab_runtime_info,
        supp_info,
        cis_coverage_info,
    ) = _prepare_caches_and_datasets(
        args,
        cfg,
        mode=mode,
        paths=paths,
        calibrators=calibrators,
        split_guard=split_guard,
        registry=registry,
    )

    train_descriptors = build_perturbation_descriptors(
        train_dataset.samples,
        cell_embedding_store=cellgemma_store,
        pert_embedding_store=cellgemma_store,
        state_dim=state_dim,
        pert_dim=pert_dim,
    )
    val_descriptors = build_perturbation_descriptors(
        val_dataset.samples,
        cell_embedding_store=cellgemma_store,
        pert_embedding_store=cellgemma_store,
        state_dim=state_dim,
        pert_dim=pert_dim,
    )

    all_platforms = sorted(set(train_dataset.platform_vocab()) | set(val_dataset.platform_vocab()))
    all_batches = sorted(set(train_dataset.batch_vocab()) | set(val_dataset.batch_vocab()))
    model_cfg = _build_model_config(
        cfg,
        mode=mode,
        n_platforms=len(all_platforms),
        n_batches=len(all_batches),
        cis_in_dim=cis_in_dim,
        state_dim=state_dim,
        pert_dim=pert_dim,
        seed=seed,
    )
    loss_cfg = LayerBLossConfig(
        contrast_weight=float(loss_cfg_raw["contrast_weight"]),
        nuisance_l2_weight=float(loss_cfg_raw["nuisance_l2_weight"]),
        normalize_by_reads=bool(loss_cfg_raw["normalize_by_reads"]),
        eps=float(loss_cfg_raw["eps"]),
    )

    active_train_block = colab_cfg if mode == "colab_gpu" else train_cfg_raw
    swap_tol = float(train_cfg_raw["swap_tol"])
    base_train_kwargs: dict[str, Any] = {
        "epochs": int(args.epochs) if args.epochs is not None else int(active_train_block["epochs"]),
        "batch_size": int(active_train_block["batch_size"]),
        "grad_accum_steps": int(active_train_block["grad_accum_steps"]),
        "weight_decay": float(active_train_block["weight_decay"]),
        "warmup_steps": int(active_train_block["warmup_steps"]),
        "max_grad_norm": float(active_train_block["max_grad_norm"]),
        "loss_config": loss_cfg,
        "device": args.device if args.device is not None else str(active_train_block["device"]),
        "dtype": str(active_train_block["dtype"]),
        "eval_every_epochs": int(train_cfg_raw["eval_every_epochs"]),
        "early_stop_patience": int(active_train_block["early_stop_patience"]),
        "include_nuisance_in_train": bool(train_cfg_raw["include_nuisance_in_train"]),
        "checkpoint_dir": str(ckpt_dir),
        "verify_swap_after_train": True,
        "swap_tol": swap_tol,
    }
    candidate_lrs = [float(lr) for lr in active_train_block.get("candidate_learning_rates", [active_train_block["learning_rate"]])]

    best_candidate, candidate_reports = _run_val_candidate_sweep(
        candidate_lrs=candidate_lrs,
        base_train_kwargs=base_train_kwargs,
        model_cfg=model_cfg,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_descriptors=train_descriptors,
        val_descriptors=val_descriptors,
        registry=registry,
        split_guard=split_guard,
        seed=seed,
    )

    audit_sample, audit_desc = _pick_swap_audit_sample(val_dataset, train_dataset, val_descriptors, train_descriptors)
    reloaded_full_swap = _audit_reloaded_checkpoint_cpu_f64(
        best_candidate.checkpoint_path,
        best_candidate.checkpoint_sha256,
        audit_sample,
        audit_desc,
        swap_tol=swap_tol,
    )

    marginal_section = _train_and_audit_marginal_ablation(
        enabled=bool(train_cfg_raw.get("train_marginal_ablation", True)),
        learning_rate=best_candidate.config.learning_rate,
        base_train_kwargs=base_train_kwargs,
        model_cfg=model_cfg,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_descriptors=train_descriptors,
        val_descriptors=val_descriptors,
        audit_sample=audit_sample,
        audit_desc=audit_desc,
        registry=registry,
        split_guard=split_guard,
        seed=seed,
        swap_tol=swap_tol,
    )

    summary_body: dict[str, Any] = {
        "schema_version": STAGE2_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "mode": mode,
        "governance": governance_summary,
        "colab_runtime": colab_runtime_info,
        "caches": {
            "flashzoi": _cache_summary_dict(paths["flashzoi_cache"], flashzoi_store),
            "flashzoi_cache_coverage": cis_coverage_info,
            "cellgemma": _cache_summary_dict(paths["cellgemma_cache"], cellgemma_store),
        },
        "supplementary_matrices": supp_info,
        "datasets": {
            "train_samples": len(train_dataset),
            "train_genes": len(train_dataset.gene_ids()),
            "train_contrasts": len(train_dataset.contrast_pairs),
            "val_samples": len(val_dataset),
            "val_genes": len(val_dataset.gene_ids()),
            "val_contrasts": len(val_dataset.contrast_pairs),
        },
        "selected_full_model": {
            "candidate_id": best_candidate.candidate_id,
            "best_epoch": best_candidate.best_epoch,
            "best_val_total_loss": best_candidate.best_val_total_loss,
            "best_val_read_nll": best_candidate.best_val_read_nll,
            "best_val_mean_jsd": best_candidate.best_val_mean_jsd,
            "learning_rate": best_candidate.config.learning_rate,
            "checkpoint_path": best_candidate.checkpoint_path,
            "checkpoint_sha256": best_candidate.checkpoint_sha256,
            "reloaded_cpu_f64_swap_audit": asdict(reloaded_full_swap),
        },
        "marginal_ablation": marginal_section,
        "all_candidates": candidate_reports,
    }
    summary_payload: dict[str, Any] = {
        **summary_body,
        "summary_sha256": canonical_json_sha256(summary_body),
    }

    summary_path = paths["output_dir"] / "train_summary.json"
    atomic_write_json(summary_path, summary_payload)

    print(
        json.dumps(
            {
                "passed": True,
                "mode": mode,
                "summary_path": str(summary_path),
                "selected_candidate": best_candidate.candidate_id,
                "checkpoint_path": best_candidate.checkpoint_path,
                "checkpoint_sha256": best_candidate.checkpoint_sha256,
                "marginal_checkpoint_path": marginal_section["checkpoint_path"],
                "marginal_checkpoint_sha256": marginal_section["checkpoint_sha256"],
                "best_val_total_loss": round(best_candidate.best_val_total_loss, 6),
                "reloaded_swap_max_err": reloaded_full_swap.max_overall_err,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
