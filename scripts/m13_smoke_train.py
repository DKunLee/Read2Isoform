#!/usr/bin/env python3
"""M13 Stage 2-A CPU float64 math audit + Apple Silicon MPS float32 smoke trainer (`M13-T4`, `D037`/`D038`/`D040`).

Executes:
  1. Hard `D037`/`D038` open-weight licensing and multi-axis split isolation checks.
  2. Real persisted `train` `IsoPerturbBench v1` `Layer B` shard loading with `M12.5`
     `HierarchicalCaptureCalibrator` weighting and `w_g(kappa_design)` identifiability gating.
  3. Exact `CPU float64` `< 1e-12` `0 <-> 1` label-swap equivariance audit on both a real loaded
     `train` sample and a synthetic `Mode B` cryptic-exon (`has_unk=True`, `is_mode_b_expanded=True`)
     sample, plus finite-difference vs. autograd gradient check (`rel_err < 1e-5`, nonzero grads).
  4. Device-selected (`mps` `float32` on Apple Silicon when available, else `cpu` `float32`)
     smoke training for `smoke_steps` verifying finite strictly decreasing loss, nonzero parameter
     updates across trainable groups, exact control baseline `z_trans(c, ctrl) == 0`, and exact
     zero `PlatformNuisanceHead` output when `include_nuisance=False`.
  5. `weights_only=True` SHA-256 checkpoint save/load roundtrip in a temporary directory verifying
     exact `0.0` drift without writing `.pt` files into the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
import tomllib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from scipy import sparse

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.likelihoods import ReadLikelihoods  # noqa: E402
from read2iso.stage1r.bench import SplitRole  # noqa: E402
from read2iso.stage1r.capture_v2 import HierarchicalCaptureCalibrator, load_hierarchical_calibrator  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage1r.store import compute_file_sha256  # noqa: E402
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability  # noqa: E402
from read2iso.stage2.backbones import CisTrunkConfig, LoRAConfig, TransBackboneConfig  # noqa: E402
from read2iso.stage2.data import (  # noqa: E402
    GeneLayerBSample,
    IdentifiabilityWeightConfig,
    Stage2DataConfig,
    Stage2Dataset,
    collate_layer_b_batch,
    compute_kappa_weight,
    load_stage2_split_dataset,
)
from read2iso.stage2.guards import STAGE2_SCHEMA_VERSION, OpenWeightLicenseRegistry, Stage2SplitGuard  # noqa: E402
from read2iso.stage2.model import (  # noqa: E402
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LayerBIdentifiabilityLoss,
    LayerBLossConfig,
    PlatformNuisanceConfig,
    audit_finite_diff_gradients,
    audit_swap_equivariance,
    load_stage2_checkpoint,
    save_stage2_checkpoint,
)

DEFAULT_CONFIG_PATH = Path("configs/m13_stage2a.toml")
DeviceChoice = Literal["auto", "mps", "cpu"]


def _resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def _load_config(config_path: Path) -> dict[str, Any]:
    resolved = _resolve_repo_path(config_path)
    with resolved.open("rb") as handle:
        return tomllib.load(handle)


def _deterministic_vector(namespace: str, key: str, dim: int, seed: int) -> np.ndarray:
    digest = hashlib.sha256(f"{namespace}:{seed}:{key}".encode()).digest()
    rng_seed = int.from_bytes(digest[:8], "little", signed=False)
    rng = np.random.default_rng(rng_seed)
    vec = rng.standard_normal(dim).astype(np.float64)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec = vec / norm
    return vec


def _build_batch_embeddings(
    samples: Sequence[GeneLayerBSample],
    *,
    state_dim: int,
    pert_dim: int,
    seed: int,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct deterministic `(cell_states, pert_embeddings, control_pert_embeddings)` for `samples`.

    Samples with `is_control=True` are anchored identically to `control_pert_embeddings` so that
    `CellGemmaLoRABackbone` emits exact zero `z_trans(c, ctrl) == 0`.
    """
    n_samples = len(samples)
    cell_arr = np.zeros((n_samples, state_dim), dtype=np.float64)
    pert_arr = np.zeros((n_samples, pert_dim), dtype=np.float64)
    ctrl_arr = np.zeros((n_samples, pert_dim), dtype=np.float64)

    for idx, sample in enumerate(samples):
        cell_arr[idx] = _deterministic_vector("cell_context", sample.cell_context, state_dim, seed)
        ctrl_vec = _deterministic_vector("control_anchor", sample.cell_context, pert_dim, seed)
        ctrl_arr[idx] = ctrl_vec
        if sample.is_control:
            pert_arr[idx] = ctrl_vec
        else:
            pert_arr[idx] = _deterministic_vector("perturbation", f"{sample.cell_context}::{sample.perturbation_id}", pert_dim, seed)

    return (
        torch.tensor(cell_arr, dtype=dtype, device=device),
        torch.tensor(pert_arr, dtype=dtype, device=device),
        torch.tensor(ctrl_arr, dtype=dtype, device=device),
    )


def _select_device(requested: DeviceChoice) -> torch.device:
    mps_available = bool(torch.backends.mps.is_available())
    if requested == "auto":
        return torch.device("mps" if mps_available else "cpu")
    if requested == "mps":
        if not mps_available:
            raise RuntimeError("Requested device 'mps', but torch.backends.mps.is_available() is False.")
        return torch.device("mps")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device choice: {requested!r}")


def _build_model_config(
    cfg: Mapping[str, Any],
    *,
    n_platforms: int,
    n_batches: int,
) -> IsoGemmaCisTransConfig:
    gov = cfg["governance"]
    model_cfg = cfg["model"]
    trans_cfg = model_cfg["trans"]
    cis_cfg = model_cfg["cis"]
    nuis_cfg = model_cfg["nuisance"]

    allow_eval_only = bool(gov["allow_training_on_eval_only_outputs"])
    if allow_eval_only:
        raise ValueError("D037/D038 violation: allow_training_on_eval_only_outputs must be false.")

    lora = LoRAConfig(
        rank=int(trans_cfg["lora_rank"]),
        alpha=float(trans_cfg["lora_alpha"]),
        dropout=float(trans_cfg["lora_dropout"]),
        target_modules=tuple(str(item) for item in trans_cfg["lora_target_modules"]),
    )
    trans = TransBackboneConfig(
        model_id=str(trans_cfg.get("model_id", gov["trans_model_id"])),
        mode=str(trans_cfg.get("mode", model_cfg["mode"])),  # type: ignore[arg-type]
        state_dim=int(trans_cfg["state_dim"]),
        pert_dim=int(trans_cfg["pert_dim"]),
        hidden_dim=int(trans_cfg["hidden_dim"]),
        z_trans_dim=int(trans_cfg["z_trans_dim"]),
        n_layers=int(trans_cfg["n_layers"]),
        lora=lora,
        seed=int(model_cfg["seed"]),
        allow_training_on_eval_only_outputs=allow_eval_only,
    )
    cis = CisTrunkConfig(
        model_id=str(cis_cfg.get("model_id", gov["cis_model_id"])),
        mode=str(cis_cfg.get("mode", model_cfg["mode"])),  # type: ignore[arg-type]
        cis_in_dim=int(cis_cfg["cis_in_dim"]),
        hidden_dim=int(cis_cfg["hidden_dim"]),
        n_layers=int(cis_cfg["n_layers"]),
        n_heads=int(cis_cfg["n_heads"]),
        z_trans_dim=int(cis_cfg["z_trans_dim"]),
        seed=int(model_cfg["seed"]),
        allow_training_on_eval_only_outputs=allow_eval_only,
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


def _build_loss_config(cfg: Mapping[str, Any]) -> LayerBLossConfig:
    loss_cfg = cfg["loss"]
    return LayerBLossConfig(
        contrast_weight=float(loss_cfg["contrast_weight"]),
        nuisance_l2_weight=float(loss_cfg["nuisance_l2_weight"]),
        normalize_by_reads=bool(loss_cfg["normalize_by_reads"]),
        eps=float(loss_cfg["eps"]),
    )


def _build_synthetic_mode_b_sample(
    *,
    cis_in_dim: int,
    iso_in_dim: int,
    unk_in_dim: int,
    identifiability_cfg: IdentifiabilityWeightConfig,
    seed: int,
) -> GeneLayerBSample:
    """Create a well-conditioned deterministic `Mode B` cryptic-exon sample (`has_unk=True`, `is_mode_b_expanded=True`)."""
    rng = np.random.default_rng(seed + 4049)
    k_known = 4
    k_total = k_known + 1  # +1 for UNK
    m_sites = 3
    n_reads = 25

    # Well-conditioned sparse read-likelihood matrix across all 5 isoforms (4 known + UNK).
    dense = np.full((n_reads, k_total), 0.05, dtype=np.float64)
    for read_idx in range(n_reads):
        primary = read_idx % k_total
        secondary = (primary + 1) % k_total
        dense[read_idx, primary] = 0.80
        dense[read_idx, secondary] = 0.12 + 0.03 * ((read_idx // k_total) % 3)
    likelihoods = ReadLikelihoods(
        gene_id="SYNTH_MODE_B_CRYPTIC_001",
        sample_id="synth_mode_b_cryptic_sample",
        time=0.0,
        replicate=0,
        a=sparse.csr_array(dense),
    )
    ident_report = compute_design_identifiability(likelihoods, gene_id="SYNTH_MODE_B_CRYPTIC_001")
    w_g = compute_kappa_weight(ident_report, identifiability_cfg)
    if w_g <= 0.0:
        raise RuntimeError(f"Synthetic Mode B sample must be identifiable, got w_g={w_g}, status={ident_report.status}")

    anchor_logits = np.array([0.45, -0.15, 0.25, -0.35, -0.20], dtype=np.float64)
    anchor_logits = anchor_logits - float(np.mean(anchor_logits))

    b_tilde = np.array(
        [
            [-0.5, -0.5, -0.5],
            [+0.5, -0.5, +0.5],
            [-0.5, +0.5, +0.5],
            [+0.5, +0.5, -0.5],
        ],
        dtype=np.float64,
    )
    active_pairs = ((0, 1), (0, 2), (1, 2))
    site_choice0 = rng.normal(0.0, 0.6, size=(m_sites, cis_in_dim)).astype(np.float64)
    site_choice1 = rng.normal(0.0, 0.6, size=(m_sites, cis_in_dim)).astype(np.float64)
    pair_distances = np.array([180.0, 620.0, 440.0], dtype=np.float64)

    iso_features = rng.normal(0.0, 0.5, size=(k_known, iso_in_dim)).astype(np.float64)
    iso_features = iso_features - np.mean(iso_features, axis=0, keepdims=True)
    unk_features = rng.normal(0.0, 0.5, size=(unk_in_dim,)).astype(np.float64)

    return GeneLayerBSample(
        sample_id="synth_mode_b_cryptic_sample",
        cohort_id="synthetic_mode_b_audit",
        cell_context="iPSC_neuron_diff",
        perturbation_id="SYNTH_CRYPTIC_PERT",
        moa_family="cryptic_splicing_audit",
        platform="ONT_CDNA",
        batch_id="synth_batch_0",
        is_control=False,
        gene_id="SYNTH_MODE_B_CRYPTIC_001",
        transcript_ids=(
            "SYNTH_TX_0",
            "SYNTH_TX_1",
            "SYNTH_TX_2_CRYPTIC",
            "SYNTH_TX_3_CRYPTIC",
            "UNK",
        ),
        has_unk=True,
        likelihoods=likelihoods,
        identifiability=ident_report,
        identifiability_weight=w_g,
        anchor_logits=anchor_logits,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=site_choice0,
        site_choice1_features=site_choice1,
        pair_distances=pair_distances,
        isoform_features=iso_features,
        unk_features=unk_features,
        is_mode_b_expanded=True,
    )


def _pick_real_audit_sample(dataset: Stage2Dataset) -> GeneLayerBSample:
    """Select a deterministic real `train` sample prioritizing identifiable non-control multi-site loci."""
    candidates = sorted(
        dataset.samples,
        key=lambda s: (
            s.identifiability_weight > 0.0,
            not s.is_control,
            s.b_tilde.shape[1] > 0,
            len(s.active_pairs) > 0,
            s.identifiability_weight,
            s.likelihoods.n_reads,
        ),
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("Loaded Stage 2 dataset contains zero samples.")
    return candidates[0]


def _verify_governance(
    cfg: Mapping[str, Any],
    manifest_path: Path,
) -> tuple[OpenWeightLicenseRegistry, Stage2SplitGuard, dict[str, Any]]:
    gov = cfg["governance"]
    allow_eval_only = bool(gov["allow_training_on_eval_only_outputs"])
    if allow_eval_only:
        raise ValueError("D037/D038 violation: allow_training_on_eval_only_outputs must be false.")

    registry = OpenWeightLicenseRegistry()
    trans_model_id = str(gov["trans_model_id"])
    cis_model_id = str(gov["cis_model_id"])
    trans_spec = registry.assert_trainable(trans_model_id, allow_training_on_eval_only_outputs=allow_eval_only)
    cis_spec = registry.assert_trainable(cis_model_id, allow_training_on_eval_only_outputs=allow_eval_only)

    blocked_models = [str(item) for item in gov["eval_only_blocked_models"]]
    blocked_verified: dict[str, bool] = {}
    for blocked in blocked_models:
        if not registry.is_eval_only(blocked):
            raise ValueError(f"Expected {blocked!r} to be flagged eval-only by OpenWeightLicenseRegistry.")
        try:
            registry.assert_trainable(blocked, allow_training_on_eval_only_outputs=False)
        except ValueError:
            blocked_verified[blocked] = True
        else:
            raise ValueError(f"OpenWeightLicenseRegistry unexpectedly allowed eval-only model {blocked!r}.")

    # Confirm allow_training_on_eval_only_outputs=True is unconditionally rejected.
    try:
        registry.assert_trainable(trans_model_id, allow_training_on_eval_only_outputs=True)
    except ValueError:
        eval_only_flag_blocked = True
    else:
        raise ValueError("OpenWeightLicenseRegistry unexpectedly accepted allow_training_on_eval_only_outputs=True.")

    split_guard = Stage2SplitGuard.from_manifest(manifest_path)
    data_cfg_raw = cfg["data"]
    configured_mode = str(data_cfg_raw["mode"])
    if configured_mode != "train":
        raise ValueError(f"Stage 2-A smoke training requires data.mode == 'train', got {configured_mode!r}.")
    configured_roles: frozenset[SplitRole] = frozenset(str(r) for r in data_cfg_raw["allowed_roles"])  # type: ignore[arg-type]
    split_guard.assert_roles_allowed(configured_roles, mode="train")

    summary = {
        "allow_training_on_eval_only_outputs": allow_eval_only,
        "eval_only_override_blocked": eval_only_flag_blocked,
        "trans_model_id": trans_spec.model_id,
        "trans_license_id": trans_spec.license_id,
        "cis_model_id": cis_spec.model_id,
        "cis_license_id": cis_spec.license_id,
        "eval_only_blocked_models": blocked_verified,
        "manifest_path": str(manifest_path),
        "manifest_sha256": split_guard.manifest.manifest_sha256,
        "n_forbidden_d037_gene_ids": len(split_guard.forbidden_gene_ids),
    }
    return registry, split_guard, summary


def _parameter_group(name: str) -> str:
    if name.startswith("trans_backbone."):
        return "trans_backbone"
    if name.startswith("cis_trunk."):
        return "cis_trunk"
    if name.startswith("nuisance_head."):
        return "nuisance_head"
    return "heads"


def _snapshot_trainable_params(model: IsoGemmaCisTrans) -> dict[str, torch.Tensor]:
    return {name: param.detach().cpu().to(dtype=torch.float64).clone() for name, param in model.named_parameters() if param.requires_grad}


def _compute_group_deltas(
    before: Mapping[str, torch.Tensor],
    model: IsoGemmaCisTrans,
) -> dict[str, dict[str, Any]]:
    by_group_sq: dict[str, float] = {}
    by_group_max: dict[str, float] = {}
    by_group_count: dict[str, int] = {}
    by_group_updated: dict[str, int] = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group = _parameter_group(name)
        after_t = param.detach().cpu().to(dtype=torch.float64)
        diff = after_t - before[name]
        sq = float(torch.sum(diff * diff).item())
        max_abs = float(torch.max(torch.abs(diff)).item())
        by_group_sq[group] = by_group_sq.get(group, 0.0) + sq
        by_group_max[group] = max(by_group_max.get(group, 0.0), max_abs)
        by_group_count[group] = by_group_count.get(group, 0) + 1
        by_group_updated[group] = by_group_updated.get(group, 0) + (1 if max_abs > 0.0 else 0)

    summary: dict[str, dict[str, Any]] = {}
    for group in sorted(by_group_count):
        l2_delta = float(np.sqrt(by_group_sq[group]))
        summary[group] = {
            "n_tensors": by_group_count[group],
            "n_updated_tensors": by_group_updated[group],
            "l2_delta": l2_delta,
            "max_abs_delta": by_group_max[group],
            "updated": l2_delta > 0.0,
        }
    return summary


def _run_cpu_float64_audits(
    model_cfg: IsoGemmaCisTransConfig,
    loss_cfg: LayerBLossConfig,
    registry: OpenWeightLicenseRegistry,
    real_sample: GeneLayerBSample,
    mode_b_sample: GeneLayerBSample,
    *,
    seed: int,
    swap_tol: float,
    gradcheck_eps: float,
    gradcheck_tol_rel: float,
    gradcheck_max_params: int,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    model_f64 = IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float64)
    loss_fn = LayerBIdentifiabilityLoss(loss_cfg)

    cell_real = torch.tensor(
        _deterministic_vector("cell_context", real_sample.cell_context, model_cfg.trans.state_dim, seed),
        dtype=torch.float64,
    )
    pert_real = torch.tensor(
        _deterministic_vector("perturbation", f"{real_sample.cell_context}::{real_sample.perturbation_id}", model_cfg.trans.pert_dim, seed),
        dtype=torch.float64,
    )
    cell_mb = torch.tensor(
        _deterministic_vector("cell_context", mode_b_sample.cell_context, model_cfg.trans.state_dim, seed),
        dtype=torch.float64,
    )
    pert_mb = torch.tensor(
        _deterministic_vector("perturbation", f"{mode_b_sample.cell_context}::{mode_b_sample.perturbation_id}", model_cfg.trans.pert_dim, seed),
        dtype=torch.float64,
    )

    real_swap = audit_swap_equivariance(model_f64, real_sample, cell_real, pert_real, tol=swap_tol)
    mode_b_swap = audit_swap_equivariance(model_f64, mode_b_sample, cell_mb, pert_mb, tol=swap_tol)
    if not real_swap.passed:
        raise AssertionError(f"CPU float64 swap audit failed on real sample: max_err={real_swap.max_overall_err}")
    if not mode_b_swap.passed:
        raise AssertionError(f"CPU float64 swap audit failed on Mode B sample: max_err={mode_b_swap.max_overall_err}")

    # Run finite-difference gradient check on Mode B sample (guaranteed identifiable, multi-site, UNK-bearing).
    grad_report = audit_finite_diff_gradients(
        model_f64,
        loss_fn,
        mode_b_sample,
        cell_mb,
        pert_mb,
        eps=gradcheck_eps,
        tol_rel=gradcheck_tol_rel,
        max_params=gradcheck_max_params,
    )
    if not grad_report.passed or not grad_report.all_finite or not grad_report.has_nonzero_grad:
        raise AssertionError(
            f"CPU float64 finite-diff gradcheck failed: passed={grad_report.passed}, "
            f"max_rel_err={grad_report.max_rel_err}, all_finite={grad_report.all_finite}, "
            f"has_nonzero_grad={grad_report.has_nonzero_grad}"
        )

    return {
        "dtype": "float64",
        "device": "cpu",
        "real_sample_swap_audit": {
            "sample_id": real_sample.sample_id,
            "gene_id": real_sample.gene_id,
            "n_sites": int(real_sample.b_tilde.shape[1]),
            "n_pairs": len(real_sample.active_pairs),
            "passed": real_swap.passed,
            "max_h_tilde_err": real_swap.max_h_tilde_err,
            "max_j_err": real_swap.max_j_err,
            "max_unk_err": real_swap.max_unk_err,
            "max_pi_err": real_swap.max_pi_err,
            "max_overall_err": real_swap.max_overall_err,
            "tolerance": real_swap.tolerance,
            "n_sites_tested": real_swap.n_sites_tested,
            "n_pairs_tested": real_swap.n_pairs_tested,
        },
        "mode_b_cryptic_swap_audit": {
            "gene_id": mode_b_sample.gene_id,
            "has_unk": mode_b_sample.has_unk,
            "is_mode_b_expanded": mode_b_sample.is_mode_b_expanded,
            "passed": mode_b_swap.passed,
            "max_h_tilde_err": mode_b_swap.max_h_tilde_err,
            "max_j_err": mode_b_swap.max_j_err,
            "max_unk_err": mode_b_swap.max_unk_err,
            "max_pi_err": mode_b_swap.max_pi_err,
            "max_overall_err": mode_b_swap.max_overall_err,
            "tolerance": mode_b_swap.tolerance,
            "n_sites_tested": mode_b_swap.n_sites_tested,
            "n_pairs_tested": mode_b_swap.n_pairs_tested,
        },
        "finite_diff_gradcheck": {
            "gene_id": mode_b_sample.gene_id,
            "passed": grad_report.passed,
            "max_abs_err": grad_report.max_abs_err,
            "max_rel_err": grad_report.max_rel_err,
            "n_params_checked": grad_report.n_params_checked,
            "all_finite": grad_report.all_finite,
            "has_nonzero_grad": grad_report.has_nonzero_grad,
            "tol_rel": grad_report.tol_rel,
        },
    }


def _run_smoke_optimization_loop(
    model: IsoGemmaCisTrans,
    loss_fn: LayerBIdentifiabilityLoss,
    batch: Any,
    cell_states: torch.Tensor,
    pert_embeddings: torch.Tensor,
    control_pert_embeddings: torch.Tensor,
    trainable_params: Sequence[torch.nn.Parameter],
    *,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip_norm: float,
) -> list[dict[str, float | int]]:
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=weight_decay)
    loss_history: list[dict[str, float | int]] = []
    model.train()
    for step_idx in range(steps):
        optimizer.zero_grad(set_to_none=True)
        preds = model.forward_batch(
            batch,
            cell_states,
            pert_embeddings,
            control_pert_embeddings=control_pert_embeddings,
            include_nuisance=True,
        )
        observed_logits = [p.observed_logits for p in preds]
        nuisance_tensors = [p.nuisance_logits for p in preds]
        bio_by_key = {(sample.sample_id, sample.gene_id): pred.biological_logits for sample, pred in zip(batch.samples, preds, strict=True)}
        breakdown = loss_fn(
            observed_logits,
            batch,
            nuisance_tensors=nuisance_tensors,
            biological_logits_by_sample_gene=bio_by_key,
        )
        if not bool(torch.isfinite(breakdown.total_loss).item()):
            raise AssertionError(f"Non-finite training loss at step {step_idx}: {breakdown.total_loss}")
        breakdown.total_loss.backward()
        if grad_clip_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=grad_clip_norm)
        optimizer.step()
        loss_history.append(
            {
                "step": step_idx,
                "total_loss": float(breakdown.total_loss.detach().cpu().item()),
                "weighted_read_nll": float(breakdown.weighted_read_nll.detach().cpu().item()),
                "contrast_loss": float(breakdown.contrast_loss.detach().cpu().item()),
                "nuisance_penalty": float(breakdown.nuisance_penalty.detach().cpu().item()),
            }
        )
    return loss_history


def _evaluate_post_training_invariants(
    model: IsoGemmaCisTrans,
    loss_fn: LayerBIdentifiabilityLoss,
    batch: Any,
    cell_states: torch.Tensor,
    pert_embeddings: torch.Tensor,
    control_pert_embeddings: torch.Tensor,
    *,
    initial_loss: float,
) -> tuple[Any, dict[str, float]]:
    model.eval()
    with torch.no_grad():
        preds_obs = model.forward_batch(
            batch,
            cell_states,
            pert_embeddings,
            control_pert_embeddings=control_pert_embeddings,
            include_nuisance=True,
        )
        final_breakdown = loss_fn(
            [p.observed_logits for p in preds_obs],
            batch,
            nuisance_tensors=[p.nuisance_logits for p in preds_obs],
            biological_logits_by_sample_gene={
                (sample.sample_id, sample.gene_id): pred.biological_logits for sample, pred in zip(batch.samples, preds_obs, strict=True)
            },
        )
        final_loss = float(final_breakdown.total_loss.detach().cpu().item())

        preds_bio = model.forward_batch(
            batch,
            cell_states,
            pert_embeddings,
            control_pert_embeddings=control_pert_embeddings,
            include_nuisance=False,
        )
        max_nuisance_disabled = max(float(torch.max(torch.abs(p.nuisance_logits)).cpu().item()) for p in preds_bio)
        max_bio_obs_diff = max(float(torch.max(torch.abs(p.observed_logits - p.biological_logits)).cpu().item()) for p in preds_bio)
        control_z = [
            float(torch.max(torch.abs(pred.z_trans)).cpu().item()) for sample, pred in zip(batch.samples, preds_bio, strict=True) if sample.is_control
        ]
        treated_z = [
            float(torch.max(torch.abs(pred.z_trans)).cpu().item()) for sample, pred in zip(batch.samples, preds_bio, strict=True) if not sample.is_control
        ]

    max_control_z = max(control_z) if control_z else 0.0
    if not np.isfinite(final_loss):
        raise AssertionError(f"Non-finite final loss: {final_loss}")
    if not (final_loss < initial_loss):
        raise AssertionError(f"Smoke training loss did not decrease: initial_loss={initial_loss}, final_loss={final_loss}")
    if max_nuisance_disabled != 0.0:
        raise AssertionError(f"include_nuisance=False returned non-zero nuisance logits: max_abs={max_nuisance_disabled}")
    if max_bio_obs_diff != 0.0:
        raise AssertionError(f"include_nuisance=False had observed_logits != biological_logits: max_diff={max_bio_obs_diff}")
    if max_control_z != 0.0:
        raise AssertionError(f"Control samples violated exact z_trans(c, ctrl) == 0: max_abs={max_control_z}")

    return final_breakdown, {
        "final_loss": final_loss,
        "max_control_z": max_control_z,
        "max_treated_z": max(treated_z) if treated_z else 0.0,
        "max_nuisance_disabled": max_nuisance_disabled,
        "max_bio_obs_diff": max_bio_obs_diff,
    }


def _verify_checkpoint_roundtrip(
    model_cpu_f32: IsoGemmaCisTrans,
    batch: Any,
    cell_states: torch.Tensor,
    pert_embeddings: torch.Tensor,
    control_pert_embeddings: torch.Tensor,
    *,
    device: torch.device,
    steps: int,
) -> dict[str, Any]:
    """Save and reload `weights_only=True` SHA-256 checkpoint in a temporary directory verifying `0.0` drift."""
    model_cpu_f32.eval()
    probe_sample = batch.samples[0]
    probe_cell = cell_states[0].detach().cpu()
    probe_pert = pert_embeddings[0].detach().cpu()
    probe_ctrl = control_pert_embeddings[0].detach().cpu()
    with torch.no_grad():
        ref_pred = model_cpu_f32.forward_gene(
            probe_sample,
            probe_cell,
            probe_pert,
            control_pert_embedding=probe_ctrl,
            platform_idx=int(batch.platform_indices[0]),
            batch_idx=int(batch.batch_indices[0]),
            include_nuisance=False,
        )

    with tempfile.TemporaryDirectory(prefix="m13_smoke_ckpt_") as tmp_dir:
        ckpt_path = Path(tmp_dir) / "isogemma_smoke.pt"
        saved_manifest = save_stage2_checkpoint(
            ckpt_path,
            model_cpu_f32,
            metadata={"stage": "M13-Stage2A-smoke", "device": str(device), "steps": steps},
        )
        loaded_model, loaded_manifest = load_stage2_checkpoint(
            ckpt_path,
            expected_sha256=saved_manifest.state_sha256,
            map_location="cpu",
        )
        loaded_model.eval()
        if loaded_manifest.state_sha256 != saved_manifest.state_sha256:
            raise AssertionError("Checkpoint manifest SHA-256 mismatch after roundtrip.")

        orig_sd = model_cpu_f32.state_dict()
        loaded_sd = loaded_model.state_dict()
        max_weight_drift = max(float(torch.max(torch.abs(tensor - loaded_sd[key])).item()) for key, tensor in orig_sd.items())
        with torch.no_grad():
            loaded_pred = loaded_model.forward_gene(
                probe_sample,
                probe_cell,
                probe_pert,
                control_pert_embedding=probe_ctrl,
                platform_idx=int(batch.platform_indices[0]),
                batch_idx=int(batch.batch_indices[0]),
                include_nuisance=False,
            )
        max_pred_drift = max(
            float(torch.max(torch.abs(ref_pred.biological_logits - loaded_pred.biological_logits)).item()),
            float(torch.max(torch.abs(ref_pred.pi_biological - loaded_pred.pi_biological)).item()),
        )

    if max_weight_drift != 0.0 or max_pred_drift != 0.0:
        raise AssertionError(f"Checkpoint roundtrip drift nonzero: weight={max_weight_drift}, pred={max_pred_drift}")

    return {
        "passed": True,
        "state_sha256": saved_manifest.state_sha256,
        "benchmark_source_hash": saved_manifest.benchmark_source_hash,
        "schema_version": saved_manifest.schema_version,
        "max_weight_drift": max_weight_drift,
        "max_prediction_drift": max_pred_drift,
        "ephemeral_tempdir_used": True,
    }


def _run_smoke_training_and_roundtrip(
    model_cfg: IsoGemmaCisTransConfig,
    loss_cfg: LayerBLossConfig,
    registry: OpenWeightLicenseRegistry,
    dataset: Stage2Dataset,
    mode_b_sample: GeneLayerBSample,
    *,
    device: torch.device,
    steps: int,
    learning_rate: float,
    weight_decay: float,
    grad_clip_norm: float,
    seed: int,
    swap_tol: float,
) -> dict[str, Any]:
    if steps < 1:
        raise ValueError(f"smoke_steps must be >= 1, got {steps}")

    torch.manual_seed(seed)
    model = IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float32).to(device)
    loss_fn = LayerBIdentifiabilityLoss(loss_cfg)

    platform_to_index = {plat: idx for idx, plat in enumerate(dataset.platform_vocab())}
    batch_to_index = {bid: idx for idx, bid in enumerate(dataset.batch_vocab())}
    batch = collate_layer_b_batch(
        dataset.samples,
        platform_to_index=platform_to_index,
        batch_to_index=batch_to_index,
        contrast_pairs=dataset.contrast_pairs,
    )
    cell_states, pert_embeddings, control_pert_embeddings = _build_batch_embeddings(
        batch.samples,
        state_dim=model_cfg.trans.state_dim,
        pert_dim=model_cfg.trans.pert_dim,
        seed=seed,
        dtype=torch.float32,
        device=device,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    frozen_param_count = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    trainable_param_count = sum(p.numel() for p in trainable_params)
    before_snapshot = _snapshot_trainable_params(model)

    t0 = time.perf_counter()
    loss_history = _run_smoke_optimization_loop(
        model,
        loss_fn,
        batch,
        cell_states,
        pert_embeddings,
        control_pert_embeddings,
        trainable_params,
        steps=steps,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
    )
    initial_loss = float(loss_history[0]["total_loss"])
    final_breakdown, metrics = _evaluate_post_training_invariants(
        model,
        loss_fn,
        batch,
        cell_states,
        pert_embeddings,
        control_pert_embeddings,
        initial_loss=initial_loss,
    )
    elapsed_seconds = time.perf_counter() - t0

    group_deltas = _compute_group_deltas(before_snapshot, model)
    missing_groups = sorted(group for group, info in group_deltas.items() if not info["updated"])
    if missing_groups:
        raise AssertionError(f"Trainable parameter groups received zero updates: {missing_groups}")

    model_cpu_f64 = IsoGemmaCisTrans(model_cfg, registry=registry, dtype=torch.float64)
    model_cpu_f64.load_state_dict({k: v.detach().cpu().to(dtype=torch.float64) for k, v in model.state_dict().items()})
    cell_mb = torch.tensor(_deterministic_vector("cell_context", mode_b_sample.cell_context, model_cfg.trans.state_dim, seed), dtype=torch.float64)
    pert_mb = torch.tensor(
        _deterministic_vector("perturbation", f"{mode_b_sample.cell_context}::{mode_b_sample.perturbation_id}", model_cfg.trans.pert_dim, seed),
        dtype=torch.float64,
    )
    post_train_swap = audit_swap_equivariance(model_cpu_f64, mode_b_sample, cell_mb, pert_mb, tol=swap_tol)
    if not post_train_swap.passed:
        raise AssertionError(f"Post-training float64 swap equivariance failed: max_err={post_train_swap.max_overall_err}")

    model_cpu_f32 = model.to("cpu")
    ckpt_roundtrip = _verify_checkpoint_roundtrip(
        model_cpu_f32,
        batch,
        cell_states,
        pert_embeddings,
        control_pert_embeddings,
        device=device,
        steps=steps,
    )

    final_loss = metrics["final_loss"]
    return {
        "device": str(device),
        "dtype": "float32",
        "mps_available": bool(torch.backends.mps.is_available()),
        "steps": steps,
        "learning_rate": learning_rate,
        "elapsed_seconds": round(elapsed_seconds, 4),
        "n_samples": len(batch.samples),
        "n_control_samples": sum(1 for s in batch.samples if s.is_control),
        "n_treated_samples": sum(1 for s in batch.samples if not s.is_control),
        "n_contrast_pairs": len(batch.contrast_pairs),
        "n_identifiable_genes": final_breakdown.n_identifiable_genes,
        "n_zero_weighted_genes": final_breakdown.n_zero_weighted_genes,
        "effective_weight_sum": final_breakdown.effective_weight_sum,
        "trainable_parameter_count": trainable_param_count,
        "frozen_parameter_count": frozen_param_count,
        "trans_frozen_parameter_count": model_cpu_f32.trans_backbone.frozen_parameter_count(),
        "trans_trainable_parameter_count": model_cpu_f32.trans_backbone.trainable_parameter_count(),
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "loss_delta": final_loss - initial_loss,
        "loss_decreased": final_loss < initial_loss,
        "all_losses_finite": True,
        "loss_history": loss_history,
        "parameter_group_updates": group_deltas,
        "control_baseline_max_abs_z_trans": metrics["max_control_z"],
        "treated_max_abs_z_trans": metrics["max_treated_z"],
        "include_nuisance_false_max_abs_nuisance": metrics["max_nuisance_disabled"],
        "include_nuisance_false_max_bio_obs_diff": metrics["max_bio_obs_diff"],
        "post_train_float64_mode_b_swap_max_err": post_train_swap.max_overall_err,
        "post_train_float64_mode_b_swap_passed": post_train_swap.passed,
        "checkpoint_roundtrip": ckpt_roundtrip,
    }


def _merge_and_write_report(output_path: Path, section_key: str, section_payload: Mapping[str, Any]) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = dict(loaded)

    existing["schema_version"] = STAGE2_SCHEMA_VERSION
    existing["updated_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    existing[section_key] = dict(section_payload)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(existing, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return existing


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M13 Stage 2-A CPU float64 math audit + Apple Silicon MPS float32 smoke trainer.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to M13 Stage 2-A TOML config (default: configs/m13_stage2a.toml).",
    )
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 hierarchical calibrator JSON.")
    parser.add_argument("--output", type=Path, default=None, help="Override output smoke report JSON path.")
    parser.add_argument(
        "--device",
        choices=("auto", "mps", "cpu"),
        default=None,
        help="Override compute device for float32 smoke training (default: from config).",
    )
    parser.add_argument("--steps", type=int, default=None, help="Override number of smoke optimization steps.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = _load_config(args.config)
    paths_cfg = cfg["paths"]
    data_cfg_raw = cfg["data"]
    train_cfg = cfg["training"]
    audit_cfg = cfg["audit"]

    store_root = args.store_root if args.store_root is not None else _resolve_repo_path(paths_cfg["store_root"])
    manifest_path = args.manifest_path if args.manifest_path is not None else _resolve_repo_path(paths_cfg["manifest_path"])
    calibrator_path = args.calibrator_path if args.calibrator_path is not None else _resolve_repo_path(paths_cfg["calibrator_path"])
    output_path = args.output if args.output is not None else _resolve_repo_path(paths_cfg["report_path"])
    requested_device: DeviceChoice = args.device if args.device is not None else str(train_cfg["device"])  # type: ignore[assignment]
    smoke_steps = int(args.steps) if args.steps is not None else int(train_cfg["smoke_steps"])
    seed = int(train_cfg["seed"])

    registry, split_guard, governance_summary = _verify_governance(cfg, manifest_path)

    apply_cal = bool(data_cfg_raw["apply_capture_calibration"])
    calibrators: dict[PlatformType, HierarchicalCaptureCalibrator] | None = None
    calibrator_info: dict[str, Any] = {
        "path": str(calibrator_path),
        "loaded": False,
        "platforms": [],
        "sha256": None,
    }
    if calibrator_path.exists():
        calibrators = load_hierarchical_calibrator(calibrator_path)
        calibrator_info = {
            "path": str(calibrator_path),
            "loaded": True,
            "platforms": sorted(calibrators.keys()),
            "sha256": compute_file_sha256(calibrator_path),
        }
    elif apply_cal or args.calibrator_path is not None:
        raise FileNotFoundError(
            f"Capture calibration requested but calibrator file does not exist: {calibrator_path}"
        )

    ident_raw = data_cfg_raw["identifiability"]
    ident_cfg = IdentifiabilityWeightConfig(
        kappa_good=float(ident_raw["kappa_good"]),
        kappa_bad=float(ident_raw["kappa_bad"]),
        unidentifiable_weight=float(ident_raw["unidentifiable_weight"]),
        decay_power=float(ident_raw["decay_power"]),
    )
    allowed_roles: frozenset[SplitRole] = frozenset(str(r) for r in data_cfg_raw["allowed_roles"])  # type: ignore[arg-type]
    data_cfg = Stage2DataConfig(
        allowed_roles=allowed_roles,
        mode=str(data_cfg_raw["mode"]),  # type: ignore[arg-type]
        max_genes_per_shard=int(data_cfg_raw["max_genes_per_shard"]),
        max_reads_per_gene=int(data_cfg_raw["max_reads_per_gene"]),
        min_reads_per_gene=int(data_cfg_raw["min_reads_per_gene"]),
        apply_capture_calibration=apply_cal,
        allow_level2_calibration=bool(data_cfg_raw["allow_level2_calibration"]),
        cis_in_dim=int(data_cfg_raw["cis_in_dim"]),
        iso_in_dim=int(data_cfg_raw["iso_in_dim"]),
        unk_in_dim=int(data_cfg_raw["unk_in_dim"]),
        identifiability_config=ident_cfg,
        seed=int(data_cfg_raw["seed"]),
    )

    dataset = load_stage2_split_dataset(
        store_root,
        split_guard,
        calibrators=calibrators,
        config=data_cfg,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No eligible train Layer B samples loaded from {store_root}.")

    d037_violations = split_guard.audit_gene_ids_clean(sorted(dataset.gene_ids()))
    if d037_violations:
        raise AssertionError(f"D037 split leakage detected in loaded train dataset: {d037_violations[:10]}")

    model_cfg = _build_model_config(
        cfg,
        n_platforms=len(dataset.platform_vocab()),
        n_batches=len(dataset.batch_vocab()),
    )
    loss_cfg = _build_loss_config(cfg)

    real_audit_sample = _pick_real_audit_sample(dataset)
    mode_b_sample = _build_synthetic_mode_b_sample(
        cis_in_dim=model_cfg.cis.cis_in_dim,
        iso_in_dim=model_cfg.iso_in_dim,
        unk_in_dim=model_cfg.unk_in_dim,
        identifiability_cfg=ident_cfg,
        seed=seed,
    )

    cpu_float64_audit = _run_cpu_float64_audits(
        model_cfg,
        loss_cfg,
        registry,
        real_audit_sample,
        mode_b_sample,
        seed=seed,
        swap_tol=float(audit_cfg["swap_equivariance_tol"]),
        gradcheck_eps=float(audit_cfg["gradcheck_eps"]),
        gradcheck_tol_rel=float(audit_cfg["gradcheck_tol_rel"]),
        gradcheck_max_params=int(audit_cfg["gradcheck_max_params"]),
    )

    device = _select_device(requested_device)
    smoke_training = _run_smoke_training_and_roundtrip(
        model_cfg,
        loss_cfg,
        registry,
        dataset,
        mode_b_sample,
        device=device,
        steps=smoke_steps,
        learning_rate=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
        grad_clip_norm=float(train_cfg["grad_clip_norm"]),
        seed=seed,
        swap_tol=float(audit_cfg["swap_equivariance_tol"]),
    )

    smoke_section: dict[str, Any] = {
        "passed": True,
        "config_path": str(args.config),
        "seed": seed,
        "torch_version": torch.__version__,
        "governance": governance_summary,
        "dataset": {
            "store_root": str(store_root),
            "allowed_roles": sorted(allowed_roles),
            "n_samples": len(dataset),
            "n_unique_genes": len(dataset.gene_ids()),
            "n_contrast_pairs": len(dataset.contrast_pairs),
            "platforms": list(dataset.platform_vocab()),
            "batches": list(dataset.batch_vocab()),
            "d037_gene_violations": list(d037_violations),
            "calibrator": calibrator_info,
        },
        "cpu_float64_audit": cpu_float64_audit,
        "smoke_training": smoke_training,
    }

    _merge_and_write_report(output_path, "smoke_train", smoke_section)

    print(
        json.dumps(
            {
                "passed": True,
                "output": str(output_path),
                "device": smoke_training["device"],
                "n_samples": smoke_training["n_samples"],
                "initial_loss": round(smoke_training["initial_loss"], 6),
                "final_loss": round(smoke_training["final_loss"], 6),
                "real_swap_max_err": cpu_float64_audit["real_sample_swap_audit"]["max_overall_err"],
                "mode_b_swap_max_err": cpu_float64_audit["mode_b_cryptic_swap_audit"]["max_overall_err"],
                "gradcheck_max_rel_err": cpu_float64_audit["finite_diff_gradcheck"]["max_rel_err"],
                "checkpoint_sha256": smoke_training["checkpoint_roundtrip"]["state_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
