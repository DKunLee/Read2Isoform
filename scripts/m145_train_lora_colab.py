#!/usr/bin/env python3
"""M14.5 Stage 2-C End-to-End GPU LoRA Training & Flashzoi Extraction CLI (`M14.5-T3`, `D037`/`D038`/`D041`/`D042`).

Supports three execution workflows under identical `D037`/`D038` governance and `val`-only selection:
  1. `--mode compact_proxy`: Lean local CPU/MPS training using `EndToEndLoRATrainer` with zero
     HuggingFace/PEFT/borzoi packages installed (`D041` lean local env policy).
  2. `--mode colab_hf`: Colab GPU (`H100 -> A100 -> L4`) real `google/cellgemma-e4b` (`Apache 2.0`)
     `bf16` end-to-end LoRA fine-tuning with `enable_input_require_grads()` +
     `gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})`,
     exact control subtraction `z_trans(c, p) = proj(h(c, p) - h(c, p_ctrl))`, contrast-balanced
     RBP mini-batching, swap-invariant `Delta J` supervision, matched `J = 0` ablation, atomic
     `weights_only=True` checkpoints + LoRA adapter manifests + post-LoRA `CachedEmbeddingStore`
     export, and post-training `CPU float64 < 1e-12` swap equivariance audit.
  3. `--extract-flashzoi-only`: Real `johahi/flashzoi-replicate-0` (`MIT`) cis extraction via
     `borzoi-pytorch` + PyTorch native `F.scaled_dot_product_attention` RoPE/GQA fallback, merging
     seamlessly with existing `M14` Flashzoi cis cache.
"""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn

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
    canonical_json_sha256,
    compute_cis_cache_coverage,
    load_toml_config,
    resolve_cli_path,
    resolve_repo_path,
)
from m14_train_colab import (  # noqa: E402
    _deterministic_projection_matrix,
    _install_d041_flash_attn_sdpa_fallback,
    _load_or_extract_window_records,
    _one_hot_encode_dna,
    _pool_flashzoi_site_choices,
)
from m145_build_perturb_corpus import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    build_encode_corpus_config,
    build_multi_axis_policy,
    load_corpus_split_tsv_gz,
    verify_m145_governance,
)

from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    STAGE2_SCHEMA_VERSION,
    CisTrunkConfig,
    GeneLayerBSample,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    IsoGemmaPrediction,
    LayerBIdentifiabilityLoss,
    LayerBLossConfig,
    LoRAConfig,
    OpenWeightLicenseRegistry,
    PlatformNuisanceConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    SwapEquivarianceReport,
    TransBackboneConfig,
    audit_swap_equivariance,
    collate_layer_b_batch,
    load_stage2_checkpoint,
    save_stage2_checkpoint,
)
from read2iso.stage2.baselines import MarginalOnlyAblation  # noqa: E402
from read2iso.stage2.encode_perturb import MultiAxisSplitPolicy, normalize_rbp_symbol  # noqa: E402
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    PerturbationDescriptor,
    build_perturbation_descriptors,
)
from read2iso.stage2.lora_train import (  # noqa: E402
    GPU_TIER_ORDER,
    CellGemmaPromptSpec,
    EndToEndLoRAConfig,
    EndToEndLoRARunReport,
    EndToEndLoRATrainer,
    LoRAEpochMetrics,
    build_cellgemma_prompt_specs,
    build_contrast_balanced_batches,
    compute_swap_invariant_delta_j_loss,
    export_lora_adapted_trans_store,
    save_lora_adapter_weights,
)

TrainMode = Literal["compact_proxy", "colab_hf"]


# ---------------------------------------------------------------------------
# GPU Tier Detection & Strictly Lazy Colab Imports
# ---------------------------------------------------------------------------


def detect_gpu_tier(device: torch.device) -> tuple[str, dict[str, Any]]:
    """Classify runtime compute tier following `H100 -> A100 -> L4` priority order."""
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        name = str(props.name)
        tier = next((c for c in GPU_TIER_ORDER if c in name.upper()), "CUDA_OTHER")
        return tier, {
            "gpu_tier": tier,
            "gpu_tier_order": list(GPU_TIER_ORDER),
            "device_name": name,
            "vram_gb": round(float(props.total_memory) / float(1024**3), 2),
            "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        }
    if device.type == "mps":
        return "MPS", {"gpu_tier": "MPS", "gpu_tier_order": list(GPU_TIER_ORDER), "device_name": "Apple MPS"}
    return "CPU", {"gpu_tier": "CPU", "gpu_tier_order": list(GPU_TIER_ORDER), "device_name": "CPU"}


def _lazy_import_borzoi(*, use_sdpa_fallback: bool) -> tuple[Any, bool]:
    sdpa_installed = _install_d041_flash_attn_sdpa_fallback() if use_sdpa_fallback else False
    try:
        borzoi_mod = importlib.import_module("borzoi_pytorch")
    except ImportError as exc:
        raise ImportError("Flashzoi extraction requires `borzoi-pytorch` (`pip install --no-deps borzoi-pytorch`).") from exc
    return borzoi_mod, sdpa_installed


def _lazy_import_hf_peft() -> tuple[Any, Any]:
    try:
        transformers_mod = importlib.import_module("transformers")
        peft_mod = importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError("colab_hf mode requires `transformers>=5.24.0` and `peft` (D041).") from exc
    return transformers_mod, peft_mod


def _resolve_device(raw_device: str) -> torch.device:
    clean = raw_device.strip().lower()
    if clean == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if clean.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"Requested CUDA device {raw_device!r}, but torch.cuda.is_available() is False.")
    return torch.device(raw_device)


# ---------------------------------------------------------------------------
# Flashzoi Cis Extraction Merging Existing M14 Cache
# ---------------------------------------------------------------------------


def _collect_required_sites_by_gene(datasets: Sequence[Stage2Dataset], split_guard: Stage2SplitGuard) -> dict[str, int]:
    sites_by_gene: dict[str, int] = {}
    for ds in datasets:
        for sample in ds.samples:
            m_sites = int(sample.b_tilde.shape[1])
            if m_sites > sites_by_gene.get(sample.gene_id, 0):
                sites_by_gene[sample.gene_id] = m_sites
    leaked = split_guard.audit_gene_ids_clean(sorted(sites_by_gene.keys()))
    if leaked:
        raise ValueError(f"D037 forbidden genes detected prior to Flashzoi extraction: {leaked[:10]}")
    return sites_by_gene


def _load_existing_cis_entries(
    cache_paths: Sequence[Path],
    *,
    expected_dim: int,
    registry: OpenWeightLicenseRegistry,
) -> tuple[dict[str, np.ndarray], list[str]]:
    merged: dict[str, np.ndarray] = {}
    loaded_sources: list[str] = []
    for path in cache_paths:
        if not path.is_file():
            continue
        store = CachedEmbeddingStore.load(path, registry=registry)
        if int(store.manifest.embedding_dim) != int(expected_dim):
            raise ValueError(f"Existing Flashzoi cache {path} dim={store.manifest.embedding_dim} != expected {expected_dim}.")
        for key in store.keys():
            arr = store.get(key)
            prev = merged.get(key)
            if prev is None or (arr.ndim == 2 and prev.ndim == 2 and arr.shape[0] > prev.shape[0]):
                merged[key] = arr
        loaded_sources.append(str(path))
    return merged, loaded_sources


def _is_gene_covered_in_entries(gene_id: str, m_sites: int, entries: Mapping[str, np.ndarray], expected_dim: int) -> bool:
    for prefix in (gene_id, strip_ensembl_version(gene_id)):
        k0, k1 = f"{prefix}::choice0", f"{prefix}::choice1"
        if k0 in entries and k1 in entries:
            c0, c1 = entries[k0], entries[k1]
            if c0.ndim == 2 and c1.ndim == 2 and c0.shape == c1.shape and c0.shape[1] == expected_dim and c0.shape[0] >= m_sites:
                return True
    return False


def _run_flashzoi_inference_for_genes(
    *,
    missing_genes: Sequence[str],
    sites_by_gene: Mapping[str, int],
    window_records: Mapping[str, Mapping[str, Any]],
    cis_model_id: str,
    cis_dim: int,
    input_bp: int,
    bin_stride_bp: float,
    borzoi_mod: Any,
    device: torch.device,
    use_bf16: bool,
) -> dict[str, np.ndarray]:
    borzoi_cls = getattr(borzoi_mod, "Borzoi", None)
    if borzoi_cls is None:
        raise AttributeError("borzoi_pytorch module does not expose Borzoi class.")
    gpu_dtype = torch.bfloat16 if (device.type == "cuda" and use_bf16) else torch.float32
    flashzoi = borzoi_cls.from_pretrained(cis_model_id).to(device=device, dtype=gpu_dtype)
    flashzoi.eval()

    extracted: dict[str, np.ndarray] = {}
    proj_cache: dict[int, np.ndarray] = {}
    with torch.no_grad():
        for gene_id in missing_genes:
            win_rec = window_records.get(gene_id)
            if win_rec is None:
                continue
            one_hot = _one_hot_encode_dna(str(win_rec["sequence"]), target_len=input_bp)
            seq_tensor = torch.from_numpy(one_hot).unsqueeze(0).to(device=device, dtype=gpu_dtype)
            trunk_emb = flashzoi.get_embs_after_crop(seq_tensor) if hasattr(flashzoi, "get_embs_after_crop") else flashzoi(seq_tensor)
            emb_t = trunk_emb[0].detach().to(device="cpu", dtype=torch.float64)
            if emb_t.ndim == 2 and emb_t.shape[0] < emb_t.shape[1]:
                emb_t = emb_t.transpose(0, 1)
            emb_np = emb_t.numpy()
            c_dim = int(emb_np.shape[1])
            proj_mat = proj_cache.setdefault(c_dim, _deterministic_projection_matrix(f"flashzoi|{cis_model_id}", c_dim, cis_dim))
            c0, c1 = _pool_flashzoi_site_choices(
                emb_np @ proj_mat, win_rec, m_sites=sites_by_gene[gene_id], cis_dim=cis_dim, input_bp=input_bp, bin_stride_bp=bin_stride_bp
            )
            extracted[f"{gene_id}::choice0"] = c0
            extracted[f"{gene_id}::choice1"] = c1

    del flashzoi
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return extracted


def extract_and_merge_flashzoi_cache(
    *,
    cfg: Mapping[str, Any],
    datasets: Sequence[Stage2Dataset],
    output_cache_path: Path,
    m14_cache_path: Path | None,
    windows_path: Path,
    gtf_path: Path,
    fasta_path: Path,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
    device: torch.device,
    allow_partial: bool,
) -> tuple[CachedEmbeddingStore, dict[str, Any]]:
    """Extract real `johahi/flashzoi-replicate-0` cis embeddings and merge with existing M14 cache."""
    colab_cfg = cfg["colab_gpu"]
    cis_model_id = str(colab_cfg["flashzoi_model_id"])
    registry.assert_trainable(cis_model_id, allow_training_on_eval_only_outputs=False)
    cis_dim = int(colab_cfg["cis_embedding_dim"])
    input_bp = int(colab_cfg.get("flashzoi_input_bp", 524288))
    bin_stride_bp = float(colab_cfg.get("flashzoi_bin_stride_bp", 32.0))

    seed_caches = [p for p in (m14_cache_path, output_cache_path) if p is not None and p.is_file()]
    embeddings, loaded_sources = _load_existing_cis_entries(list(dict.fromkeys(seed_caches)), expected_dim=cis_dim, registry=registry)
    sites_by_gene = _collect_required_sites_by_gene(datasets, split_guard)
    missing_genes = [g for g, m in sorted(sites_by_gene.items()) if not _is_gene_covered_in_entries(g, m, embeddings, cis_dim)]

    sdpa_installed = False
    n_newly_extracted = 0
    if missing_genes:
        window_records = _load_or_extract_window_records(
            gtf_path=gtf_path,
            fasta_path=fasta_path,
            window_bp=int(cfg["encode_corpus"].get("window_bp", 8192)),
            windows_path=windows_path,
            required_gene_ids=missing_genes,
            split_guard=split_guard,
            allow_partial=allow_partial,
        )
        extractable_genes = [g for g in missing_genes if g in window_records]
        if extractable_genes:
            borzoi_mod, sdpa_installed = _lazy_import_borzoi(use_sdpa_fallback=bool(colab_cfg.get("use_sdpa_fallback_when_no_flash_attn", True)))
            new_entries = _run_flashzoi_inference_for_genes(
                missing_genes=extractable_genes,
                sites_by_gene=sites_by_gene,
                window_records=window_records,
                cis_model_id=cis_model_id,
                cis_dim=cis_dim,
                input_bp=input_bp,
                bin_stride_bp=bin_stride_bp,
                borzoi_mod=borzoi_mod,
                device=device,
                use_bf16=str(colab_cfg.get("dtype", "bfloat16")) == "bfloat16",
            )
            embeddings.update(new_entries)
            n_newly_extracted = len(new_entries) // 2

    if not embeddings:
        raise RuntimeError("Flashzoi extraction/merge produced zero gene embeddings.")
    store = CachedEmbeddingStore(
        backbone_model_id=cis_model_id,
        backbone_role="cis",
        embeddings=embeddings,
        metadata={
            "source": "m145_flashzoi_merged_d041",
            "merged_from": loaded_sources,
            "n_newly_extracted_genes": n_newly_extracted,
            "input_bp": input_bp,
            "bin_stride_bp": bin_stride_bp,
        },
        registry=registry,
    )
    store.save(output_cache_path)
    return store, {
        "cache_path": str(output_cache_path),
        "weights_sha256": store.manifest.weights_sha256,
        "embedding_dim": store.manifest.embedding_dim,
        "n_entries": store.manifest.n_entries,
        "merged_from": loaded_sources,
        "n_required_genes": len(sites_by_gene),
        "n_missing_before_extraction": len(missing_genes),
        "n_newly_extracted_genes": n_newly_extracted,
        "sdpa_fallback_installed": sdpa_installed,
    }


# ---------------------------------------------------------------------------
# End-to-End Real HF `google/cellgemma-e4b` bf16 LoRA Module & Training Loop
# ---------------------------------------------------------------------------


class _HFCellGemmaLoRAEncoder(nn.Module):
    """Differentiable `google/cellgemma-e4b` LoRA prompt encoder with exact control subtraction.

    `lora_z_proj` is bias-free so `lora_z_proj(h(c, p) - h(c, p_ctrl)) == 0` identically at control,
    and its `lora_` prefix ensures `save_lora_adapter_weights` persists it with PEFT LoRA weights.
    """

    def __init__(self, hf_lora_model: nn.Module, hidden_dim: int, out_dim: int) -> None:
        super().__init__()
        self.hf_lora_model = hf_lora_model
        self.lora_z_proj = nn.Linear(int(hidden_dim), int(out_dim), bias=False, dtype=torch.float32)

    def encode_texts(self, tokenizer: Any, texts: Sequence[str], *, device: torch.device, max_length: int) -> torch.Tensor:
        encoded = {k: v.to(device) for k, v in tokenizer(list(texts), return_tensors="pt", padding=True, truncation=True, max_length=int(max_length)).items()}
        outputs = self.hf_lora_model(**encoded, use_cache=False)
        hidden = getattr(outputs, "last_hidden_state", None)
        if hidden is None:
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is None:
                outputs = self.hf_lora_model(**encoded, output_hidden_states=True)
                hidden_states = getattr(outputs, "hidden_states", None)
            if not hidden_states:
                raise RuntimeError("HF CellGemma model output has neither last_hidden_state nor hidden_states.")
            hidden = hidden_states[-1]
        hidden_f32 = hidden.to(dtype=torch.float32)
        attn_mask = encoded.get("attention_mask")
        if attn_mask is not None:
            mask_f32 = attn_mask.to(dtype=torch.float32).unsqueeze(-1)
            pooled = (hidden_f32 * mask_f32).sum(dim=1) / mask_f32.sum(dim=1).clamp(min=1.0)
        else:
            pooled = hidden_f32.mean(dim=1)
        return self.lora_z_proj(pooled)


def _apply_zero_delta_j_projection(sample: GeneLayerBSample, pred: IsoGemmaPrediction, *, include_nuisance: bool) -> IsoGemmaPrediction:
    if pred.delta_j.numel() == 0 or not sample.active_pairs:
        return pred
    k_known = int(sample.b_tilde.shape[0])
    b_t = torch.as_tensor(sample.b_tilde, dtype=pred.biological_logits.dtype, device=pred.biological_logits.device)
    pair_contrib = torch.zeros(k_known, dtype=pred.biological_logits.dtype, device=pred.biological_logits.device)
    for idx, (m_a, m_b) in enumerate(sample.active_pairs):
        pair_contrib = pair_contrib + pred.delta_j[idx] * (b_t[:, m_a] * b_t[:, m_b])
    bio_logits = pred.biological_logits.clone()
    bio_logits[:k_known] = bio_logits[:k_known] - pair_contrib
    obs_logits = bio_logits + pred.nuisance_logits if include_nuisance else bio_logits
    return IsoGemmaPrediction(
        delta_h_tilde=pred.delta_h_tilde,
        delta_j=torch.zeros_like(pred.delta_j),
        delta_eta_iso=pred.delta_eta_iso,
        delta_eta_unk=pred.delta_eta_unk,
        nuisance_logits=pred.nuisance_logits,
        biological_logits=bio_logits,
        observed_logits=obs_logits,
        pi_biological=torch.softmax(bio_logits, dim=-1),
        pi_observed=torch.softmax(obs_logits, dim=-1),
        z_trans=pred.z_trans,
    )


def _compute_sample_jsd(sample: GeneLayerBSample, pi_pred: torch.Tensor) -> float:
    emp = np.asarray(sample.likelihoods.a.sum(axis=0), dtype=np.float64).ravel()
    total = float(np.sum(emp))
    if total <= 0.0:
        return 0.0
    p = np.clip(emp / total, 1e-12, 1.0)
    p = p / float(np.sum(p))
    q = np.clip(pi_pred.detach().cpu().to(dtype=torch.float64).numpy(), 1e-12, 1.0)
    q = q / float(np.sum(q))
    m = 0.5 * (p + q)
    return max(0.0, 0.5 * float(np.sum(p * np.log(p / m))) + 0.5 * float(np.sum(q * np.log(q / m))))


def _cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def _init_hf_lora_encoder(
    *,
    cellgemma_id: str,
    colab_cfg: Mapping[str, Any],
    pert_dim: int,
    device: torch.device,
    transformers_mod: Any,
    peft_mod: Any,
) -> tuple[_HFCellGemmaLoRAEncoder, Any]:
    tokenizer = transformers_mod.AutoTokenizer.from_pretrained(cellgemma_id)
    if tokenizer.pad_token is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    hf_dtype = torch.bfloat16 if (device.type == "cuda" and str(colab_cfg.get("dtype", "bfloat16")) == "bfloat16") else torch.float32
    base_hf = transformers_mod.AutoModel.from_pretrained(cellgemma_id, torch_dtype=hf_dtype).to(device)
    peft_cfg = peft_mod.LoraConfig(
        r=int(colab_cfg["lora_rank"]),
        lora_alpha=float(colab_cfg["lora_alpha"]),
        lora_dropout=float(colab_cfg["lora_dropout"]),
        target_modules=[str(m) for m in colab_cfg["lora_target_modules"]],
        bias="none",
    )
    hf_lora = peft_mod.get_peft_model(base_hf, peft_cfg)
    hf_cfg = getattr(hf_lora, "config", None)
    if bool(colab_cfg.get("gradient_checkpointing", True)):
        if hf_cfg is not None:
            if hasattr(hf_cfg, "use_cache"):
                hf_cfg.use_cache = False
            text_cfg = getattr(hf_cfg, "text_config", None)
            if text_cfg is not None and hasattr(text_cfg, "use_cache"):
                text_cfg.use_cache = False
        hf_lora.enable_input_require_grads()
        hf_lora.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    raw_hidden = getattr(hf_cfg, "hidden_size", None)
    if raw_hidden is None:
        raw_hidden = getattr(getattr(hf_cfg, "text_config", None), "hidden_size", None)
    hf_hidden = int(raw_hidden) if isinstance(raw_hidden, int) and raw_hidden > 0 else 0
    if hf_hidden <= 0:
        with torch.no_grad():
            probe_enc = {k: v.to(device) for k, v in tokenizer(["probe"], return_tensors="pt").items()}
            probe_out = hf_lora(**probe_enc, output_hidden_states=True)
            probe_h = getattr(probe_out, "last_hidden_state", None)
            if probe_h is None:
                hidden_states = getattr(probe_out, "hidden_states", None)
                if not hidden_states:
                    raise RuntimeError("Unable to infer hidden_size from HF CellGemma model.")
                probe_h = hidden_states[-1]
            hf_hidden = int(probe_h.shape[-1])
    return _HFCellGemmaLoRAEncoder(hf_lora, hf_hidden, pert_dim).to(device), tokenizer


def _build_rbp_grouped_contrast_batches(
    contrast_pairs: Sequence[Any],
    *,
    rbps_per_batch: int,
    seed: int,
    epoch: int,
    max_contrasts_per_rbp: int = 0,
) -> list[tuple[Any, ...]]:
    """Group contrasts by perturbation prompt with optional deterministic cyclic gene slicing per epoch.

    When `max_contrasts_per_rbp > 0`, every perturbation group (100% of train RBPs) participates in
    every epoch while deterministically cycling through all of its gene contrasts across epochs so
    every gene and contrast is covered evenly without CPU-bound single-gene dispatch blowup.
    """
    by_pert: dict[tuple[str, str, str], list[Any]] = {}
    for pair in contrast_pairs:
        key = (pair.treated.cohort_id, pair.treated.cell_context, pair.treated.perturbation_id)
        by_pert.setdefault(key, []).append(pair)
    keys = sorted(by_pert.keys())
    rng = np.random.default_rng(int(seed) + 1009 * int(epoch))
    order = rng.permutation(len(keys)).tolist()
    step = max(1, int(rbps_per_batch))
    cap = max(0, int(max_contrasts_per_rbp))
    batches: list[tuple[Any, ...]] = []
    for start in range(0, len(order), step):
        chunk_pairs: list[Any] = []
        for idx in order[start : start + step]:
            grp = by_pert[keys[idx]]
            if cap > 0 and len(grp) > cap:
                g_rng = np.random.default_rng(int(seed) + 37 * int(idx))
                g_perm = g_rng.permutation(len(grp)).tolist()
                offset = ((max(1, int(epoch)) - 1) * cap) % len(grp)
                chosen = [g_perm[(offset + j) % len(grp)] for j in range(cap)]
                chunk_pairs.extend(grp[c] for c in chosen)
            else:
                chunk_pairs.extend(grp)
        if chunk_pairs:
            batches.append(tuple(chunk_pairs))
    return batches


def _run_colab_hf_train_epoch(
    *,
    encoder: _HFCellGemmaLoRAEncoder,
    tokenizer: Any,
    model: IsoGemmaCisTrans,
    train_dataset: Stage2Dataset,
    train_prompts: Mapping[str, CellGemmaPromptSpec],
    loss_fn: LayerBIdentifiabilityLoss,
    optimizer: torch.optim.Optimizer,
    all_trainable_params: Sequence[nn.Parameter],
    plat_map: Mapping[str, int],
    batch_map: Mapping[str, int],
    device: torch.device,
    epoch: int,
    seed: int,
    contrasts_per_batch: int,
    grad_accum_steps: int,
    lora_lr: float,
    head_lr: float,
    max_grad_norm: float,
    delta_j_weight: float,
    include_nuisance: bool,
    zero_delta_j: bool,
    max_prompt_length: int,
    opt_step: int,
    total_opt_steps: int,
    warmup_steps: int,
    rbps_per_batch: int = 4,
    max_contrasts_per_rbp: int = 0,
    run_id: str = "colab_hf",
) -> tuple[dict[str, float], int]:
    encoder.train()
    model.train()
    if len(train_dataset.contrast_pairs) > max(64, int(contrasts_per_batch) * 4):
        batch_list = _build_rbp_grouped_contrast_batches(
            train_dataset.contrast_pairs,
            rbps_per_batch=rbps_per_batch,
            seed=seed,
            epoch=epoch,
            max_contrasts_per_rbp=max_contrasts_per_rbp,
        )
    else:
        batch_list = list(
            build_contrast_balanced_batches(train_dataset.contrast_pairs, contrasts_per_batch=contrasts_per_batch, seed=seed, epoch=epoch).batches
        )
    optimizer.zero_grad(set_to_none=True)
    ep_total = ep_nll = ep_con = ep_dj = ep_nuis = 0.0
    cur_lora_lr, cur_head_lr = lora_lr, head_lr
    n_batches = len(batch_list)
    ep_t0 = time.monotonic()

    for b_idx, pair_chunk in enumerate(batch_list):
        seen: set[tuple[str, str]] = set()
        chunk_samples: list[GeneLayerBSample] = []
        for pair in pair_chunk:
            for sample in (pair.treated, pair.control):
                if (sample.sample_id, sample.gene_id) not in seen:
                    seen.add((sample.sample_id, sample.gene_id))
                    chunk_samples.append(sample)

        batch = collate_layer_b_batch(chunk_samples, platform_to_index=plat_map, batch_to_index=batch_map, contrast_pairs=pair_chunk)
        unique_texts = sorted({t for s in batch.samples for t in (train_prompts[s.sample_id].control_prompt_text, train_prompts[s.sample_id].prompt_text)})
        encoded_vecs = encoder.encode_texts(tokenizer, unique_texts, device=device, max_length=max_prompt_length)
        vec_by_text = dict(zip(unique_texts, encoded_vecs, strict=True))

        obs_logits_list: list[torch.Tensor] = []
        nuis_tensors: list[torch.Tensor] = []
        bio_by_key: dict[tuple[str, str], torch.Tensor] = {}
        dj_losses: list[torch.Tensor] = []
        for sample in batch.samples:
            spec = train_prompts[sample.sample_id]
            h_ctrl = vec_by_text[spec.control_prompt_text]
            h_pert = h_ctrl if spec.is_control else vec_by_text[spec.prompt_text]
            pred = model.forward_gene(
                sample,
                h_ctrl,
                h_pert,
                control_pert_embedding=h_ctrl,
                platform_idx=plat_map[sample.platform],
                batch_idx=batch_map[sample.batch_id],
                include_nuisance=include_nuisance,
            )
            if zero_delta_j:
                pred = _apply_zero_delta_j_projection(sample, pred, include_nuisance=include_nuisance)
            obs_logits_list.append(pred.observed_logits)
            if include_nuisance:
                nuis_tensors.append(pred.nuisance_logits)
            bio_by_key[(sample.sample_id, sample.gene_id)] = pred.biological_logits
            if delta_j_weight > 0.0:
                dj_losses.append(compute_swap_invariant_delta_j_loss(pred.delta_j, sample))

        breakdown = loss_fn(obs_logits_list, batch, nuisance_tensors=nuis_tensors, biological_logits_by_sample_gene=bio_by_key)
        dj_term = delta_j_weight * torch.stack(dj_losses).mean() if dj_losses else torch.zeros((), dtype=torch.float32, device=device)
        batch_loss = breakdown.total_loss + dj_term
        (batch_loss / float(grad_accum_steps)).backward()

        ep_total += float(batch_loss.detach().cpu().item())
        ep_nll += float(breakdown.weighted_read_nll.detach().cpu().item())
        ep_con += float(breakdown.contrast_loss.detach().cpu().item())
        ep_dj += float(dj_term.detach().cpu().item())
        ep_nuis += float(breakdown.nuisance_penalty.detach().cpu().item())

        if (b_idx + 1) % grad_accum_steps == 0 or (b_idx + 1) == n_batches:
            mult = _cosine_lr_multiplier(opt_step, total_opt_steps, warmup_steps)
            cur_lora_lr, cur_head_lr = lora_lr * mult, head_lr * mult
            optimizer.param_groups[0]["lr"] = cur_lora_lr
            optimizer.param_groups[1]["lr"] = cur_head_lr
            torch.nn.utils.clip_grad_norm_(all_trainable_params, max_norm=max_grad_norm)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            opt_step += 1
        if (b_idx + 1) % 10 == 0 or (b_idx + 1) == n_batches:
            print(
                f"  [{run_id}] ep={epoch} batch {b_idx + 1}/{n_batches} | avg_loss={ep_total / float(b_idx + 1):.4f} "
                f"| elapsed={time.monotonic() - ep_t0:.1f}s",
                flush=True,
            )

    denom = float(max(1, n_batches))
    return {
        "train_total_loss": ep_total / denom,
        "train_read_nll": ep_nll / denom,
        "train_contrast_loss": ep_con / denom,
        "train_delta_j_loss": ep_dj / denom,
        "train_nuisance_penalty": ep_nuis / denom,
        "lora_lr": cur_lora_lr,
        "head_lr": cur_head_lr,
    }, opt_step


def _evaluate_colab_hf_val(
    *,
    encoder: _HFCellGemmaLoRAEncoder,
    tokenizer: Any,
    model: IsoGemmaCisTrans,
    val_dataset: Stage2Dataset,
    val_prompts: Mapping[str, CellGemmaPromptSpec],
    loss_fn: LayerBIdentifiabilityLoss,
    plat_map: Mapping[str, int],
    batch_map: Mapping[str, int],
    device: torch.device,
    max_prompt_length: int,
    zero_delta_j: bool,
    epoch: int,
) -> LoRAEpochMetrics:
    """Evaluate `val_dataset` strictly with `include_nuisance=False`."""
    encoder.eval()
    model.eval()
    unique_texts = sorted({t for s in val_prompts.values() for t in (s.prompt_text, s.control_prompt_text)})
    text_to_vec: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for start in range(0, len(unique_texts), 32):
            sub = unique_texts[start : start + 32]
            for txt, vec in zip(sub, encoder.encode_texts(tokenizer, sub, device=device, max_length=max_prompt_length), strict=True):
                text_to_vec[txt] = vec

        batch = collate_layer_b_batch(val_dataset.samples, platform_to_index=plat_map, batch_to_index=batch_map, contrast_pairs=val_dataset.contrast_pairs)
        obs_logits_list: list[torch.Tensor] = []
        bio_by_key: dict[tuple[str, str], torch.Tensor] = {}
        w_jsd_num = w_jsd_den = anc_jsd_num = 0.0
        eff_genes: set[str] = set()
        all_finite = True
        for sample in batch.samples:
            spec = val_prompts[sample.sample_id]
            h_ctrl = text_to_vec[spec.control_prompt_text]
            h_pert = h_ctrl if spec.is_control else text_to_vec[spec.prompt_text]
            pred = model.forward_gene(
                sample,
                h_ctrl,
                h_pert,
                control_pert_embedding=h_ctrl,
                platform_idx=plat_map[sample.platform],
                batch_idx=batch_map[sample.batch_id],
                include_nuisance=False,
            )
            if zero_delta_j:
                pred = _apply_zero_delta_j_projection(sample, pred, include_nuisance=False)
            all_finite = all_finite and bool(torch.isfinite(pred.observed_logits).all().item())
            obs_logits_list.append(pred.observed_logits)
            bio_by_key[(sample.sample_id, sample.gene_id)] = pred.biological_logits
            w = float(sample.identifiability_weight)
            if w > 0.0:
                eff_genes.add(sample.gene_id)
                w_jsd_num += w * _compute_sample_jsd(sample, pred.pi_biological)
                anc_jsd_num += w * _compute_sample_jsd(sample, torch.softmax(torch.as_tensor(sample.anchor_logits, dtype=torch.float32), dim=-1))
                w_jsd_den += w

        breakdown = loss_fn(obs_logits_list, batch, nuisance_tensors=(), biological_logits_by_sample_gene=bio_by_key)
        val_total = float(breakdown.total_loss.detach().cpu().item())
        val_jsd = (w_jsd_num / w_jsd_den) if w_jsd_den > 0.0 else 0.0
        anc_jsd = (anc_jsd_num / w_jsd_den) if w_jsd_den > 0.0 else 0.0
        return LoRAEpochMetrics(
            epoch=epoch,
            train_total_loss=0.0,
            train_read_nll=0.0,
            train_contrast_loss=0.0,
            train_delta_j_loss=0.0,
            train_nuisance_penalty=0.0,
            val_total_loss=val_total,
            val_read_nll=float(breakdown.weighted_read_nll.detach().cpu().item()),
            val_contrast_loss=float(breakdown.contrast_loss.detach().cpu().item()),
            val_mean_jsd=val_jsd,
            val_normalized_recovery_vs_anchor=(1.0 - val_jsd / anc_jsd) if anc_jsd > 1e-12 else 0.0,
            val_effective_genes=len(eff_genes),
            val_n_contrasts=len(val_dataset.contrast_pairs),
            lora_lr=0.0,
            head_lr=0.0,
            elapsed_seconds=0.0,
            all_finite=all_finite and math.isfinite(val_total),
        )


def _export_hf_post_lora_trans_store(
    *,
    encoder: _HFCellGemmaLoRAEncoder,
    tokenizer: Any,
    datasets: Sequence[Stage2Dataset],
    base_model_id: str,
    cache_path: Path,
    device: torch.device,
    max_prompt_length: int,
    registry: OpenWeightLicenseRegistry,
) -> CachedEmbeddingStore:
    encoder.eval()
    all_samples = [s for ds in datasets for s in ds.samples]
    prompts = build_cellgemma_prompt_specs(all_samples)
    key_to_text: dict[str, str] = {}
    for sample in all_samples:
        spec = prompts[sample.sample_id]
        key_to_text.setdefault(f"{sample.cohort_id}::{sample.cell_context}", spec.control_prompt_text)
        key_to_text.setdefault(f"{sample.cohort_id}::{sample.cell_context}::__CONTROL__", spec.control_prompt_text)
        target_text = spec.control_prompt_text if spec.is_control else spec.prompt_text
        key_to_text.setdefault(f"{sample.cohort_id}::{sample.cell_context}::{sample.perturbation_id}", target_text)

    unique_texts = sorted(set(key_to_text.values()))
    text_to_np: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for start in range(0, len(unique_texts), 32):
            sub = unique_texts[start : start + 32]
            for txt, vec in zip(sub, encoder.encode_texts(tokenizer, sub, device=device, max_length=max_prompt_length), strict=True):
                text_to_np[txt] = np.ascontiguousarray(vec.detach().cpu().to(dtype=torch.float64).numpy(), dtype=np.float64)

    store = CachedEmbeddingStore(
        backbone_model_id=base_model_id,
        backbone_role="trans",
        embeddings={k: text_to_np[txt] for k, txt in sorted(key_to_text.items())},
        metadata={"source": "m145_colab_hf_post_lora_cellgemma", "n_unique_prompts": len(unique_texts)},
        registry=registry,
    )
    store.save(cache_path)
    return store


def _fit_colab_hf_run(
    *,
    run_id: str,
    cfg: Mapping[str, Any],
    model_cfg: IsoGemmaCisTransConfig,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    extra_prompt_datasets: Sequence[Stage2Dataset],
    ckpt_dir: Path,
    post_lora_cache_path: Path | None,
    device: torch.device,
    gpu_tier: str,
    registry: OpenWeightLicenseRegistry,
    transformers_mod: Any,
    peft_mod: Any,
    epochs_override: int | None,
    seed: int,
    zero_delta_j: bool,
) -> dict[str, Any]:
    colab_cfg = cfg["colab_gpu"]
    cellgemma_id = str(colab_cfg["cellgemma_model_id"])
    registry.assert_trainable(cellgemma_id, allow_training_on_eval_only_outputs=False)

    epochs = int(epochs_override) if epochs_override is not None else int(colab_cfg["epochs"])
    contrasts_per_batch = int(colab_cfg["contrasts_per_batch"])
    grad_accum = max(1, int(colab_cfg["grad_accum_steps"]))
    lora_lr, head_lr = float(colab_cfg["lora_learning_rate"]), float(colab_cfg["head_learning_rate"])
    max_prompt_len = int(colab_cfg.get("max_prompt_length", 128))
    lora_targets = tuple(str(m) for m in colab_cfg["lora_target_modules"])

    torch.manual_seed(seed)
    encoder, tokenizer = _init_hf_lora_encoder(
        cellgemma_id=cellgemma_id,
        colab_cfg=colab_cfg,
        pert_dim=model_cfg.trans.pert_dim,
        device=device,
        transformers_mod=transformers_mod,
        peft_mod=peft_mod,
    )
    model = IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float32).to(device)

    lora_params = [p for p in encoder.hf_lora_model.parameters() if p.requires_grad] + [p for p in model.trans_backbone.parameters() if p.requires_grad]
    lora_ids = {id(p) for p in lora_params}
    head_params = [p for p in encoder.lora_z_proj.parameters() if p.requires_grad] + [
        p for p in model.parameters() if p.requires_grad and id(p) not in lora_ids
    ]
    frozen_count = sum(p.numel() for p in encoder.hf_lora_model.parameters() if not p.requires_grad) + sum(
        p.numel() for p in model.parameters() if not p.requires_grad
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lora_lr, "weight_decay": float(colab_cfg["weight_decay"])},
            {"params": head_params, "lr": head_lr, "weight_decay": float(colab_cfg["weight_decay"])},
        ]
    )
    loss_fn = LayerBIdentifiabilityLoss(
        LayerBLossConfig(
            contrast_weight=float(colab_cfg["contrast_weight"]), nuisance_l2_weight=float(colab_cfg["nuisance_l2_weight"]), normalize_by_reads=True, eps=1e-12
        )
    )

    train_prompts = build_cellgemma_prompt_specs(train_dataset.samples)
    val_prompts = build_cellgemma_prompt_specs(val_dataset.samples)
    plat_map = {p: i for i, p in enumerate(sorted(set(train_dataset.platform_vocab()) | set(val_dataset.platform_vocab())))}
    batch_map = {b: i for i, b in enumerate(sorted(set(train_dataset.batch_vocab()) | set(val_dataset.batch_vocab())))}

    rbps_per_batch = int(colab_cfg.get("rbps_per_batch", 4))
    max_contrasts_per_rbp = int(colab_cfg.get("max_contrasts_per_rbp_per_epoch", 0))
    if len(train_dataset.contrast_pairs) > max(64, int(contrasts_per_batch) * 4):
        n_unique_pert_groups = len({(p.treated.cohort_id, p.treated.cell_context, p.treated.perturbation_id) for p in train_dataset.contrast_pairs})
        est_batches = max(1, math.ceil(n_unique_pert_groups / float(max(1, rbps_per_batch))))
    else:
        est_batches = max(1, math.ceil(len(train_dataset.contrast_pairs) / float(max(1, contrasts_per_batch))))
    total_opt_steps = max(1, epochs * math.ceil(est_batches / float(grad_accum)))
    opt_step = best_epoch = no_improve = 0
    best_val_loss = best_val_jsd = float("inf")
    best_val_rec = 0.0
    ckpt_path, adapter_path = ckpt_dir / f"{run_id}_best.pt", ckpt_dir / f"{run_id}_lora_adapter.pt"
    best_ckpt_sha: str | None = None
    best_adapter_sha: str | None = None
    best_enc_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        t0 = time.monotonic()
        tr_stats, opt_step = _run_colab_hf_train_epoch(
            encoder=encoder,
            tokenizer=tokenizer,
            model=model,
            train_dataset=train_dataset,
            train_prompts=train_prompts,
            loss_fn=loss_fn,
            optimizer=optimizer,
            all_trainable_params=lora_params + head_params,
            plat_map=plat_map,
            batch_map=batch_map,
            device=device,
            epoch=epoch,
            seed=seed,
            contrasts_per_batch=contrasts_per_batch,
            grad_accum_steps=grad_accum,
            lora_lr=lora_lr,
            head_lr=head_lr,
            max_grad_norm=float(colab_cfg["max_grad_norm"]),
            delta_j_weight=0.0 if zero_delta_j else float(colab_cfg["delta_j_weight"]),
            include_nuisance=bool(colab_cfg.get("include_nuisance_in_train", True)),
            zero_delta_j=zero_delta_j,
            max_prompt_length=max_prompt_len,
            opt_step=opt_step,
            total_opt_steps=total_opt_steps,
            warmup_steps=int(colab_cfg["warmup_steps"]),
            rbps_per_batch=rbps_per_batch,
            max_contrasts_per_rbp=max_contrasts_per_rbp,
            run_id=run_id,
        )
        val_m = _evaluate_colab_hf_val(
            encoder=encoder,
            tokenizer=tokenizer,
            model=model,
            val_dataset=val_dataset,
            val_prompts=val_prompts,
            loss_fn=loss_fn,
            plat_map=plat_map,
            batch_map=batch_map,
            device=device,
            max_prompt_length=max_prompt_len,
            zero_delta_j=zero_delta_j,
            epoch=epoch,
        )
        elapsed_ep = round(time.monotonic() - t0, 3)
        history.append({**asdict(val_m), **tr_stats, "elapsed_seconds": elapsed_ep})
        peak_gb = round(torch.cuda.max_memory_allocated(device) / 1e9, 2) if device.type == "cuda" else 0.0
        print(
            f"[{run_id}] epoch {epoch}/{epochs} | train_loss={tr_stats['train_total_loss']:.4f} "
            f"| val_loss={val_m.val_total_loss:.4f} val_jsd={val_m.val_mean_jsd:.5f} "
            f"val_rec={val_m.val_normalized_recovery_vs_anchor:+.4f} | {elapsed_ep:.1f}s | peak_vram={peak_gb:.2f}GB",
            flush=True,
        )

        if val_m.all_finite and val_m.val_total_loss < best_val_loss:
            best_val_loss, best_epoch, best_val_jsd, best_val_rec, no_improve = (
                val_m.val_total_loss,
                epoch,
                val_m.val_mean_jsd,
                val_m.val_normalized_recovery_vs_anchor,
                0,
            )
            best_ckpt_sha = save_stage2_checkpoint(
                ckpt_path,
                model,
                metadata={"run_id": run_id, "epoch": epoch, "val_total_loss": best_val_loss, "zero_delta_j": zero_delta_j, "gpu_tier": gpu_tier},
            ).state_sha256
            best_adapter_sha = save_lora_adapter_weights(
                adapter_path,
                encoder,
                base_model_id=cellgemma_id,
                lora_rank=int(colab_cfg["lora_rank"]),
                lora_alpha=float(colab_cfg["lora_alpha"]),
                target_modules=lora_targets,
                metadata={"run_id": run_id, "epoch": epoch, "zero_delta_j": zero_delta_j},
                registry=registry,
            ).adapter_sha256
            best_enc_state = {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items() if "lora_" in k.lower()}
        else:
            no_improve += 1
            if no_improve >= int(colab_cfg["early_stop_patience"]):
                break

    if best_ckpt_sha is None or best_adapter_sha is None or best_enc_state is None:
        raise RuntimeError(f"colab_hf run {run_id!r} failed to produce a valid finite val checkpoint.")

    del optimizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    encoder.load_state_dict(
        {k: v.to(device=device) for k, v in best_enc_state.items()},
        strict=False,
    )

    exported_store = (
        _export_hf_post_lora_trans_store(
            encoder=encoder,
            tokenizer=tokenizer,
            datasets=[train_dataset, val_dataset, *extra_prompt_datasets],
            base_model_id=cellgemma_id,
            cache_path=post_lora_cache_path,
            device=device,
            max_prompt_length=max_prompt_len,
            registry=registry,
        )
        if post_lora_cache_path is not None
        else None
    )

    lora_p_count, head_p_count = sum(p.numel() for p in lora_params), sum(p.numel() for p in head_params)
    del encoder, tokenizer, model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "run_id": run_id,
        "gpu_tier": gpu_tier,
        "best_epoch": best_epoch,
        "best_val_total_loss": best_val_loss,
        "best_val_mean_jsd": best_val_jsd,
        "best_val_normalized_recovery": best_val_rec,
        "checkpoint_path": str(ckpt_path),
        "checkpoint_sha256": best_ckpt_sha,
        "adapter_path": str(adapter_path),
        "adapter_sha256": best_adapter_sha,
        "lora_param_count": lora_p_count,
        "head_param_count": head_p_count,
        "frozen_param_count": frozen_count,
        "zero_delta_j": zero_delta_j,
        "history": history,
        "exported_trans_store": exported_store,
    }


# ---------------------------------------------------------------------------
# Model Builder, Swap Audit, & Mode Workflows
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
    gov, model_raw = cfg["governance"], cfg["model"]
    nuis_raw = model_raw["nuisance"]
    block = cfg["colab_gpu"] if mode == "colab_hf" else cfg["compact_proxy"]
    lora = LoRAConfig(
        rank=int(block["lora_rank"]),
        alpha=float(block["lora_alpha"]),
        dropout=float(block["lora_dropout"]),
        target_modules=tuple(str(m) for m in block["lora_target_modules"]),
    )
    return IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(
            model_id=str(gov["trans_model_id"]),
            mode="compact_proxy",
            state_dim=int(state_dim),
            pert_dim=int(pert_dim),
            hidden_dim=int(block["hidden_dim"]),
            z_trans_dim=int(block["z_trans_dim"]),
            n_layers=int(block["n_layers"]),
            lora=lora,
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        cis=CisTrunkConfig(
            model_id=str(gov["cis_model_id"]),
            mode="compact_proxy",
            cis_in_dim=int(cis_in_dim),
            hidden_dim=int(block["hidden_dim"]),
            n_layers=int(block["n_layers"]),
            n_heads=int(block["n_heads"]),
            z_trans_dim=int(block["z_trans_dim"]),
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        nuisance=PlatformNuisanceConfig(
            n_platforms=max(1, n_platforms),
            n_batches=max(1, n_batches),
            embed_dim=int(nuis_raw["embed_dim"]),
            nuisance_max_abs=float(nuis_raw["nuisance_max_abs"]),
            l2_weight=float(nuis_raw["l2_weight"]),
        ),
        iso_in_dim=int(model_raw["iso_in_dim"]),
        unk_in_dim=int(model_raw["unk_in_dim"]),
        h_max=float(model_raw["h_max"]),
        j_max=float(model_raw["j_max"]),
        unk_max=float(model_raw["unk_max"]),
        pair_rank=int(model_raw["pair_rank"]),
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
            key=lambda s: (s.identifiability_weight > 0.0, len(s.active_pairs) > 0, int(s.b_tilde.shape[1]) > 0, not s.is_control, s.likelihoods.n_reads),
            reverse=True,
        )
        if candidates:
            return candidates[0], descs[candidates[0].sample_id]
    raise RuntimeError("No samples available for post-training CPU float64 swap equivariance audit.")


def _audit_reloaded_checkpoint_cpu_f64(
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    audit_sample: GeneLayerBSample,
    audit_desc: PerturbationDescriptor,
    *,
    swap_tol: float,
) -> SwapEquivarianceReport:
    loaded_model, manifest = load_stage2_checkpoint(checkpoint_path, expected_sha256=checkpoint_sha256, map_location="cpu")
    if manifest.state_sha256 != checkpoint_sha256:
        raise AssertionError("Reloaded checkpoint SHA-256 mismatch.")
    loaded_model = loaded_model.to(device=torch.device("cpu"), dtype=torch.float64)
    loaded_model.eval()
    report = audit_swap_equivariance(
        loaded_model,
        audit_sample,
        torch.from_numpy(np.ascontiguousarray(audit_desc.cell_state_vector, dtype=np.float64)),
        torch.from_numpy(np.ascontiguousarray(audit_desc.pert_vector, dtype=np.float64)),
        tol=swap_tol,
    )
    if not report.passed:
        raise AssertionError(f"Reloaded checkpoint failed CPU float64 swap audit: max_overall_err={report.max_overall_err} >= {swap_tol}")
    return report


def _verify_marginal_zero_delta_j(checkpoint_path: str | Path, checkpoint_sha256: str, sample: GeneLayerBSample, desc: PerturbationDescriptor) -> None:
    marg_loaded, _ = load_stage2_checkpoint(checkpoint_path, expected_sha256=checkpoint_sha256, map_location="cpu")
    ablation_pred = MarginalOnlyAblation(marg_loaded).predict_sample(sample, desc)
    if ablation_pred.delta_j.size > 0 and float(np.max(np.abs(ablation_pred.delta_j))) != 0.0:
        raise AssertionError("MarginalOnlyAblation emitted non-zero delta_j.")


def _serialize_lora_run_report(report: EndToEndLoRARunReport) -> dict[str, Any]:
    return {
        "run_id": report.run_id,
        "gpu_tier": report.gpu_tier,
        "train_contrast_count": report.train_contrast_count,
        "train_rbp_count": report.train_rbp_count,
        "val_contrast_count": report.val_contrast_count,
        "val_rbp_count": report.val_rbp_count,
        "best_epoch": report.best_epoch,
        "best_val_total_loss": report.best_val_total_loss,
        "best_val_mean_jsd": report.best_val_mean_jsd,
        "best_val_normalized_recovery": report.best_val_normalized_recovery,
        "checkpoint_path": report.checkpoint_path,
        "checkpoint_sha256": report.checkpoint_sha256,
        "adapter_path": report.adapter_path,
        "adapter_sha256": report.adapter_sha256,
        "lora_param_count": report.lora_param_count,
        "head_param_count": report.head_param_count,
        "frozen_param_count": report.frozen_param_count,
        "device_used": report.device_used,
        "dtype_used": report.dtype_used,
        "zero_delta_j": report.config.zero_delta_j,
        "swap_report": asdict(report.swap_report) if report.swap_report is not None else None,
        "history": [asdict(ep) for ep in report.history],
    }


def _audit_train_val_disjoint_policy(train_dataset: Stage2Dataset, val_dataset: Stage2Dataset, policy: MultiAxisSplitPolicy) -> None:
    train_rbps = {normalize_rbp_symbol(s.perturbation_id) for s in train_dataset.samples if not s.is_control}
    val_rbps = {normalize_rbp_symbol(s.perturbation_id) for s in val_dataset.samples if not s.is_control}
    if overlap := sorted(train_rbps & val_rbps):
        raise ValueError(f"train/val RBP overlap violates MultiAxisSplitPolicy: {overlap}")
    test_cells = {c.strip().lower() for c in policy.test_cell_lines}
    if leaked := sorted({s.cell_context for ds in (train_dataset, val_dataset) for s in ds.samples if s.cell_context.strip().lower() in test_cells}):
        raise ValueError(f"Held-out test cell lines leaked into train/val: {leaked}")


def _run_colab_hf_workflow(
    *,
    cfg: Mapping[str, Any],
    model_cfg: IsoGemmaCisTransConfig,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    extra_prompt_datasets: Sequence[Stage2Dataset],
    ckpt_dir: Path,
    post_lora_cache_path: Path,
    device: torch.device,
    gpu_tier: str,
    registry: OpenWeightLicenseRegistry,
    epochs_override: int | None,
    seed: int,
    swap_tol: float,
    train_marginal: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    transformers_mod, peft_mod = _lazy_import_hf_peft()
    full_res = _fit_colab_hf_run(
        run_id="m145_isogemma_lora_full",
        cfg=cfg,
        model_cfg=model_cfg,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        extra_prompt_datasets=extra_prompt_datasets,
        ckpt_dir=ckpt_dir,
        post_lora_cache_path=post_lora_cache_path,
        device=device,
        gpu_tier=gpu_tier,
        registry=registry,
        transformers_mod=transformers_mod,
        peft_mod=peft_mod,
        epochs_override=epochs_override,
        seed=seed,
        zero_delta_j=False,
    )
    post_lora_store: CachedEmbeddingStore = full_res.pop("exported_trans_store")
    state_dim, pert_dim = model_cfg.trans.state_dim, model_cfg.trans.pert_dim
    train_descs = build_perturbation_descriptors(
        train_dataset.samples, cell_embedding_store=post_lora_store, pert_embedding_store=post_lora_store, state_dim=state_dim, pert_dim=pert_dim
    )
    val_descs = build_perturbation_descriptors(
        val_dataset.samples, cell_embedding_store=post_lora_store, pert_embedding_store=post_lora_store, state_dim=state_dim, pert_dim=pert_dim
    )
    audit_sample, audit_desc = _pick_swap_audit_sample(val_dataset, train_dataset, val_descs, train_descs)

    full_swap = _audit_reloaded_checkpoint_cpu_f64(full_res["checkpoint_path"], full_res["checkpoint_sha256"], audit_sample, audit_desc, swap_tol=swap_tol)
    full_loaded, _ = load_stage2_checkpoint(full_res["checkpoint_path"], expected_sha256=full_res["checkpoint_sha256"], map_location="cpu")
    z_trans_path = post_lora_cache_path.with_name("cellgemma_post_lora_z_trans.npz")
    z_trans_store = export_lora_adapted_trans_store(full_loaded, {**train_descs, **val_descs}, output_path=z_trans_path, registry=registry)

    marginal_section: dict[str, Any] = {"skipped": True, "checkpoint_path": None, "checkpoint_sha256": None}
    if train_marginal:
        marg_res = _fit_colab_hf_run(
            run_id="m145_isogemma_lora_marginal_j0",
            cfg=cfg,
            model_cfg=model_cfg,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            extra_prompt_datasets=(),
            ckpt_dir=ckpt_dir,
            post_lora_cache_path=None,
            device=device,
            gpu_tier=gpu_tier,
            registry=registry,
            transformers_mod=transformers_mod,
            peft_mod=peft_mod,
            epochs_override=epochs_override,
            seed=seed,
            zero_delta_j=True,
        )
        marg_res.pop("exported_trans_store", None)
        marg_swap = _audit_reloaded_checkpoint_cpu_f64(marg_res["checkpoint_path"], marg_res["checkpoint_sha256"], audit_sample, audit_desc, swap_tol=swap_tol)
        _verify_marginal_zero_delta_j(marg_res["checkpoint_path"], marg_res["checkpoint_sha256"], audit_sample, audit_desc)
        marginal_section = {**marg_res, "reloaded_cpu_f64_swap_audit": asdict(marg_swap)}

    return (
        {**full_res, "reloaded_cpu_f64_swap_audit": asdict(full_swap)},
        marginal_section,
        {
            "trans_embeddings_path": str(post_lora_cache_path),
            "trans_embeddings_sha256": post_lora_store.manifest.weights_sha256,
            "z_trans_audit_path": str(z_trans_path),
            "z_trans_audit_sha256": z_trans_store.manifest.weights_sha256,
        },
    )


def _run_compact_proxy_workflow(
    *,
    cfg: Mapping[str, Any],
    model_cfg: IsoGemmaCisTransConfig,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    ckpt_dir: Path,
    post_lora_cache_path: Path,
    device: torch.device,
    gpu_tier: str,
    split_guard: Stage2SplitGuard,
    policy: MultiAxisSplitPolicy,
    registry: OpenWeightLicenseRegistry,
    epochs_override: int | None,
    seed: int,
    swap_tol: float,
    train_marginal: bool,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    proxy_cfg = cfg["compact_proxy"]
    train_descs = build_perturbation_descriptors(train_dataset.samples, state_dim=model_cfg.trans.state_dim, pert_dim=model_cfg.trans.pert_dim)
    val_descs = build_perturbation_descriptors(val_dataset.samples, state_dim=model_cfg.trans.state_dim, pert_dim=model_cfg.trans.pert_dim)
    base_kwargs: dict[str, Any] = {
        "epochs": int(epochs_override) if epochs_override is not None else int(proxy_cfg["epochs"]),
        "contrasts_per_batch": int(proxy_cfg["contrasts_per_batch"]),
        "grad_accum_steps": int(proxy_cfg["grad_accum_steps"]),
        "lora_learning_rate": float(proxy_cfg["lora_learning_rate"]),
        "head_learning_rate": float(proxy_cfg["head_learning_rate"]),
        "weight_decay": float(proxy_cfg["weight_decay"]),
        "warmup_steps": int(proxy_cfg["warmup_steps"]),
        "max_grad_norm": float(proxy_cfg["max_grad_norm"]),
        "contrast_weight": float(proxy_cfg["contrast_weight"]),
        "delta_j_weight": float(proxy_cfg["delta_j_weight"]),
        "nuisance_l2_weight": float(proxy_cfg["nuisance_l2_weight"]),
        "lora_rank": int(proxy_cfg["lora_rank"]),
        "lora_alpha": float(proxy_cfg["lora_alpha"]),
        "lora_dropout": float(proxy_cfg["lora_dropout"]),
        "lora_target_modules": tuple(str(m) for m in proxy_cfg["lora_target_modules"]),
        "device": str(device),
        "dtype": str(proxy_cfg["dtype"]),
        "seed": seed,
        "eval_every_epochs": int(proxy_cfg["eval_every_epochs"]),
        "early_stop_patience": int(proxy_cfg["early_stop_patience"]),
        "include_nuisance_in_train": bool(proxy_cfg["include_nuisance_in_train"]),
        "verify_swap_after_train": True,
        "swap_tol": swap_tol,
        "checkpoint_dir": str(ckpt_dir),
        "allow_training_on_eval_only_outputs": False,
    }

    torch.manual_seed(seed)
    full_report = EndToEndLoRATrainer(
        IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float32),
        EndToEndLoRAConfig(**base_kwargs, zero_delta_j=False),
        split_guard=split_guard,
        policy=policy,
        registry=registry,
    ).fit(train_dataset, val_dataset, train_descriptors=train_descs, val_descriptors=val_descs, run_id="m145_proxy_lora_full", gpu_tier=gpu_tier)
    if full_report.checkpoint_path is None or full_report.checkpoint_sha256 is None:
        raise RuntimeError("compact_proxy full LoRA run did not produce a checkpoint.")

    audit_sample, audit_desc = _pick_swap_audit_sample(val_dataset, train_dataset, val_descs, train_descs)
    full_swap = _audit_reloaded_checkpoint_cpu_f64(full_report.checkpoint_path, full_report.checkpoint_sha256, audit_sample, audit_desc, swap_tol=swap_tol)
    full_loaded, _ = load_stage2_checkpoint(full_report.checkpoint_path, expected_sha256=full_report.checkpoint_sha256, map_location="cpu")
    z_trans_store = export_lora_adapted_trans_store(full_loaded, {**train_descs, **val_descs}, output_path=post_lora_cache_path, registry=registry)

    marginal_section: dict[str, Any] = {"skipped": True, "checkpoint_path": None, "checkpoint_sha256": None}
    if train_marginal:
        torch.manual_seed(seed)
        marg_report = EndToEndLoRATrainer(
            IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float32),
            EndToEndLoRAConfig(**{**base_kwargs, "delta_j_weight": 0.0}, zero_delta_j=True),
            split_guard=split_guard,
            policy=policy,
            registry=registry,
        ).fit(train_dataset, val_dataset, train_descriptors=train_descs, val_descriptors=val_descs, run_id="m145_proxy_lora_marginal_j0", gpu_tier=gpu_tier)
        if marg_report.checkpoint_path is None or marg_report.checkpoint_sha256 is None:
            raise RuntimeError("compact_proxy marginal J=0 run did not produce a checkpoint.")
        marg_swap = _audit_reloaded_checkpoint_cpu_f64(marg_report.checkpoint_path, marg_report.checkpoint_sha256, audit_sample, audit_desc, swap_tol=swap_tol)
        _verify_marginal_zero_delta_j(marg_report.checkpoint_path, marg_report.checkpoint_sha256, audit_sample, audit_desc)
        marginal_section = {**_serialize_lora_run_report(marg_report), "reloaded_cpu_f64_swap_audit": asdict(marg_swap)}

    return (
        {**_serialize_lora_run_report(full_report), "reloaded_cpu_f64_swap_audit": asdict(full_swap)},
        marginal_section,
        {"z_trans_audit_path": str(post_lora_cache_path), "z_trans_audit_sha256": z_trans_store.manifest.weights_sha256},
    )


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M14.5 Stage 2-C end-to-end LoRA training (`compact_proxy` / `colab_hf`) & Flashzoi extraction CLI.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M14.5 Stage 2-C TOML config.")
    parser.add_argument(
        "--mode", choices=("compact_proxy", "colab_hf"), default="compact_proxy", help="Training mode: local `compact_proxy` or Colab GPU `colab_hf`."
    )
    parser.add_argument(
        "--extract-flashzoi-only", action="store_true", help="Extract & merge johahi/flashzoi-replicate-0 cis embeddings with M14 cache and exit."
    )
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Override M14.5 corpus directory containing train/val/test .tsv.gz.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory for checkpoints and train_summary.json.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--fasta-path", type=Path, default=None, help="Override GRCh38 genome FASTA path.")
    parser.add_argument("--windows-path", type=Path, default=None, help="Override gene_sequence_windows.jsonl.gz path.")
    parser.add_argument("--flashzoi-cache", type=Path, default=None, help="Path to M14.5 Flashzoi cis CachedEmbeddingStore (.npz).")
    parser.add_argument("--m14-flashzoi-cache", type=Path, default=None, help="Path to existing M14 Flashzoi cis cache (.npz) to merge.")
    parser.add_argument("--post-lora-cache", type=Path, default=None, help="Output path for post-LoRA CellGemma trans CachedEmbeddingStore (.npz).")
    parser.add_argument("--include-test-cis-cache", action="store_true", help="Include D037-clean test genes in frozen Flashzoi DNA extraction.")
    parser.add_argument("--include-test-prompts", action="store_true", help="Include test prompt strings (zero labels) when exporting post-LoRA trans cache.")
    parser.add_argument("--allow-partial-cis-cache", action="store_true", help="Opt-in fallback allowing partial Flashzoi cis coverage.")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--device", type=str, default=None, help="Override compute device (auto, cpu, mps, cuda).")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--skip-marginal-ablation", action="store_true", help="Skip matched zero_delta_j MarginalOnlyAblation training.")
    return parser.parse_args(argv)


def _resolve_cis_dim_and_attach_cache(
    *,
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    mode: TrainMode,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    test_dataset: Stage2Dataset | None,
    flashzoi_cache_path: Path,
    m14_flashzoi_cache_path: Path,
    windows_path: Path,
    gtf_path: Path,
    fasta_path: Path,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
    device: torch.device,
) -> tuple[Stage2Dataset, Stage2Dataset, dict[str, Any], dict[str, Any]]:
    flashzoi_store: CachedEmbeddingStore | None = None
    flashzoi_info: dict[str, Any] = {"loaded": False}
    if mode == "colab_hf":
        extract_ds = [train_dataset, val_dataset] + ([test_dataset] if args.include_test_cis_cache and test_dataset is not None else [])
        flashzoi_store, flashzoi_info = extract_and_merge_flashzoi_cache(
            cfg=cfg,
            datasets=extract_ds,
            output_cache_path=flashzoi_cache_path,
            m14_cache_path=m14_flashzoi_cache_path,
            windows_path=windows_path,
            gtf_path=gtf_path,
            fasta_path=fasta_path,
            split_guard=split_guard,
            registry=registry,
            device=device,
            allow_partial=bool(args.allow_partial_cis_cache),
        )
    elif args.flashzoi_cache is not None:
        if not flashzoi_cache_path.is_file():
            raise FileNotFoundError(f"Explicit --flashzoi-cache file not found: {flashzoi_cache_path}")
        flashzoi_store = CachedEmbeddingStore.load(flashzoi_cache_path, registry=registry)
        flashzoi_info = {
            "loaded": True,
            "cache_path": str(flashzoi_cache_path),
            "weights_sha256": flashzoi_store.manifest.weights_sha256,
            "embedding_dim": flashzoi_store.manifest.embedding_dim,
            "n_entries": flashzoi_store.manifest.n_entries,
        }

    cis_coverage: dict[str, Any] = {}
    if flashzoi_store is not None:
        cis_coverage = {"train": compute_cis_cache_coverage(train_dataset, flashzoi_store), "val": compute_cis_cache_coverage(val_dataset, flashzoi_store)}
        strict_cis = not bool(args.allow_partial_cis_cache)
        train_dataset = apply_multi_cohort_cis_embeddings(train_dataset, flashzoi_store, split_guard=split_guard, strict=strict_cis)
        val_dataset = apply_multi_cohort_cis_embeddings(val_dataset, flashzoi_store, split_guard=split_guard, strict=strict_cis)
    return train_dataset, val_dataset, flashzoi_info, cis_coverage


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    mode: TrainMode = args.mode
    gov_cfg, ec_cfg, colab_cfg, proxy_cfg = cfg["governance"], cfg["encode_corpus"], cfg["colab_gpu"], cfg["compact_proxy"]
    active_block = colab_cfg if mode == "colab_hf" else proxy_cfg

    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    fasta_path = resolve_cli_path(args.fasta_path, gov_cfg, "fasta_path", require_exists_if_override=True)
    corpus_dir = resolve_cli_path(args.corpus_dir, ec_cfg, "output_dir", require_exists_if_override=True, expect_dir=True)
    windows_path = resolve_cli_path(args.windows_path, ec_cfg, "gene_windows_path")
    output_dir = resolve_cli_path(args.output_dir, active_block, "output_dir")
    flashzoi_cache_path = resolve_cli_path(args.flashzoi_cache, colab_cfg, "flashzoi_cache_path")
    m14_flashzoi_cache_path = resolve_cli_path(args.m14_flashzoi_cache, colab_cfg, "m14_flashzoi_cache_path")
    post_lora_cache_path = (
        resolve_repo_path(args.post_lora_cache)
        if args.post_lora_cache is not None
        else (
            resolve_repo_path(colab_cfg["cellgemma_post_lora_cache_path"])
            if mode == "colab_hf"
            else output_dir / "caches" / "cellgemma_post_lora_trans_embeddings.npz"
        )
    )

    need_test = bool(args.extract_flashzoi_only or args.include_test_cis_cache or args.include_test_prompts)
    registry, split_guard, gov_summary = verify_m145_governance(cfg, manifest_path, allow_test_role=need_test)
    policy = build_multi_axis_policy(cfg, min_train_rbps=1, min_val_rbps=1)
    seed = int(args.seed) if args.seed is not None else int(active_block["seed"])
    device = _resolve_device(args.device if args.device is not None else str(active_block["device"]))
    gpu_tier, gpu_info = detect_gpu_tier(device)

    if args.extract_flashzoi_only or mode == "colab_hf":
        cis_in_dim = int(colab_cfg["cis_embedding_dim"])
    elif args.flashzoi_cache is not None and flashzoi_cache_path.is_file():
        cis_in_dim = int(CachedEmbeddingStore.load(flashzoi_cache_path, registry=registry).manifest.embedding_dim)
    else:
        cis_in_dim = int(proxy_cfg["cis_in_dim"])

    build_cfg = build_encode_corpus_config(cfg, cis_in_dim=cis_in_dim, seed=seed)
    train_dataset = load_corpus_split_tsv_gz(
        corpus_dir / "train.tsv.gz", role="train", mode="train", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path
    )
    val_dataset = load_corpus_split_tsv_gz(corpus_dir / "val.tsv.gz", role="val", mode="val", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path)
    _audit_train_val_disjoint_policy(train_dataset, val_dataset, policy)

    test_tsv = corpus_dir / "test.tsv.gz"
    test_ds = (
        load_corpus_split_tsv_gz(test_tsv, role="test", mode="eval_test", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path)
        if (need_test and test_tsv.is_file())
        else None
    )

    if args.extract_flashzoi_only:
        extract_ds = [train_dataset, val_dataset] + ([test_ds] if test_ds is not None else [])
        fz_store, fz_info = extract_and_merge_flashzoi_cache(
            cfg=cfg,
            datasets=extract_ds,
            output_cache_path=flashzoi_cache_path,
            m14_cache_path=m14_flashzoi_cache_path,
            windows_path=windows_path,
            gtf_path=gtf_path,
            fasta_path=fasta_path,
            split_guard=split_guard,
            registry=registry,
            device=device,
            allow_partial=bool(args.allow_partial_cis_cache),
        )
        cov = {"train": compute_cis_cache_coverage(train_dataset, fz_store), "val": compute_cis_cache_coverage(val_dataset, fz_store)}
        if test_ds is not None:
            cov["test"] = compute_cis_cache_coverage(test_ds, fz_store)
        print(json.dumps({"passed": True, "mode": "extract_flashzoi_only", "gpu_info": gpu_info, "flashzoi": fz_info, "coverage": cov}, sort_keys=True))
        return 0

    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    train_dataset, val_dataset, flashzoi_info, cis_coverage = _resolve_cis_dim_and_attach_cache(
        args=args,
        cfg=cfg,
        mode=mode,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_ds,
        flashzoi_cache_path=flashzoi_cache_path,
        m14_flashzoi_cache_path=m14_flashzoi_cache_path,
        windows_path=windows_path,
        gtf_path=gtf_path,
        fasta_path=fasta_path,
        split_guard=split_guard,
        registry=registry,
        device=device,
    )

    state_dim = int(colab_cfg["cell_state_dim"]) if mode == "colab_hf" else int(proxy_cfg["state_dim"])
    pert_dim = int(colab_cfg["pert_embedding_dim"]) if mode == "colab_hf" else int(proxy_cfg["pert_dim"])
    model_cfg = _build_model_config(
        cfg,
        mode=mode,
        n_platforms=len(set(train_dataset.platform_vocab()) | set(val_dataset.platform_vocab())),
        n_batches=len(set(train_dataset.batch_vocab()) | set(val_dataset.batch_vocab())),
        cis_in_dim=cis_in_dim,
        state_dim=state_dim,
        pert_dim=pert_dim,
        seed=seed,
    )
    swap_tol = float(active_block["swap_tol"])
    train_marginal = bool(active_block.get("train_marginal_ablation", True)) and not bool(args.skip_marginal_ablation)

    if mode == "colab_hf":
        full_section, marginal_section, post_lora_info = _run_colab_hf_workflow(
            cfg=cfg,
            model_cfg=model_cfg,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            extra_prompt_datasets=[test_ds] if (args.include_test_prompts and test_ds is not None) else (),
            ckpt_dir=ckpt_dir,
            post_lora_cache_path=post_lora_cache_path,
            device=device,
            gpu_tier=gpu_tier,
            registry=registry,
            epochs_override=args.epochs,
            seed=seed,
            swap_tol=swap_tol,
            train_marginal=train_marginal,
        )
    else:
        full_section, marginal_section, post_lora_info = _run_compact_proxy_workflow(
            cfg=cfg,
            model_cfg=model_cfg,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            ckpt_dir=ckpt_dir,
            post_lora_cache_path=post_lora_cache_path,
            device=device,
            gpu_tier=gpu_tier,
            split_guard=split_guard,
            policy=policy,
            registry=registry,
            epochs_override=args.epochs,
            seed=seed,
            swap_tol=swap_tol,
            train_marginal=train_marginal,
        )

    summary_body: dict[str, Any] = {
        "schema_version": STAGE2_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "mode": mode,
        "gpu_info": gpu_info,
        "governance": gov_summary,
        "corpus_dir": str(corpus_dir),
        "datasets": {
            "train_samples": len(train_dataset),
            "train_genes": len(train_dataset.gene_ids()),
            "train_contrasts": len(train_dataset.contrast_pairs),
            "val_samples": len(val_dataset),
            "val_genes": len(val_dataset.gene_ids()),
            "val_contrasts": len(val_dataset.contrast_pairs),
        },
        "caches": {"flashzoi": flashzoi_info, "flashzoi_coverage": cis_coverage, "post_lora_cellgemma": post_lora_info},
        "full_model": full_section,
        "marginal_ablation": marginal_section,
    }
    summary_payload = {**summary_body, "summary_sha256": canonical_json_sha256(summary_body)}
    summary_path = output_dir / "train_summary.json"
    atomic_write_json(summary_path, summary_payload)
    print(
        json.dumps(
            {
                "passed": True,
                "mode": mode,
                "gpu_tier": gpu_tier,
                "summary_path": str(summary_path),
                "summary_sha256": summary_payload["summary_sha256"],
                "checkpoint_path": full_section["checkpoint_path"],
                "checkpoint_sha256": full_section["checkpoint_sha256"],
                "adapter_path": full_section["adapter_path"],
                "adapter_sha256": full_section["adapter_sha256"],
                "marginal_checkpoint_path": marginal_section.get("checkpoint_path"),
                "best_val_total_loss": round(float(full_section["best_val_total_loss"]), 6),
                "reloaded_swap_max_err": full_section["reloaded_cpu_f64_swap_audit"]["max_overall_err"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
