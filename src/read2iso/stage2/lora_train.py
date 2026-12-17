"""Stage 2-C end-to-end `google/cellgemma-e4b` LoRA fine-tuning paired with `IsoGemma-CisTrans` (`M14.5-T2`, `D037`/`D038`/`D041`/`D042`).

Implements `read2iso.stage2.lora_train` matching `src/read2iso/stage2/lora_train.pyi`:
  - Canonical `CellGemmaPromptSpec` formatting with exact control baseline identity
    (`prompt_text == control_prompt_text` whenever `is_control is True`).
  - Contrast-balanced, RBP-stratified round-robin mini-batching (`build_contrast_balanced_batches`)
    so steady-state controls never drown out perturbation contrasts.
  - Exact `0 <-> 1` swap-invariant pairwise coordination `Delta J_{m,m'}` supervision
    (`compute_swap_invariant_delta_j_loss`) gated by `w_g(kappa_design)`.
  - Atomic `weights_only=True` LoRA adapter persistence with canonical SHA-256 JSON manifests
    (`save_lora_adapter_weights`, `load_lora_adapter_weights`) behind `OpenWeightLicenseRegistry`.
  - Post-LoRA residual trans-state `CachedEmbeddingStore` export (`export_lora_adapted_trans_store`)
    preserving exact `0.0` control vectors.
  - `EndToEndLoRATrainer`: differential LoRA/head AdamW learning rates, cosine decay with linear
    warmup, gradient accumulation and clipping, `D037` and multi-axis split audits, `val`-only
    model selection (`include_nuisance=False`), matched `J = 0` marginal ablation support, atomic
    checkpoint + adapter persistence, and post-training `CPU float64` `< 1e-12` swap audit.
"""

from __future__ import annotations

import hashlib
import hmac
import io
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import nn

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage2.backbones import CellGemmaLoRABackbone, LoRALinear
from read2iso.stage2.data import GeneLayerBSample, LayerBBatch, Stage2Dataset, WithinPlatformContrastPair, collate_layer_b_batch
from read2iso.stage2.features import CachedEmbeddingStore, PerturbationDescriptor
from read2iso.stage2.guards import OpenWeightLicenseRegistry, Stage2SplitGuard, assert_trainable_backbone_allowed
from read2iso.stage2.model import (
    SWAP_EQUIVARIANCE_TOL,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    IsoGemmaPrediction,
    LayerBIdentifiabilityLoss,
    LayerBLossConfig,
    SwapEquivarianceReport,
    audit_swap_equivariance,
    save_stage2_checkpoint,
)
from read2iso.stage2.train import TrainDType

if TYPE_CHECKING:
    from read2iso.stage2.encode_perturb import MultiAxisSplitPolicy

LORA_ADAPTER_SCHEMA_VERSION: int = 1
DEFAULT_CELLGEMMA_MODEL_ID: str = "google/cellgemma-e4b"
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")
GPU_TIER_ORDER: tuple[str, ...] = ("H100", "A100", "L4")

_VALID_DTYPES: dict[str, torch.dtype] = {"float64": torch.float64, "float32": torch.float32, "bfloat16": torch.bfloat16}
_MIN_LR_RATIO: float = 0.01
_CORNER_EPS_DEFAULT: float = 1e-9
_DIRICHLET_PSEUDOCOUNT: float = 0.5
_RECOVERY_EPS: float = 1e-12
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_RBP_SUFFIX_RE = re.compile(
    r"(?:[-_\s]+(?:HUMAN|KD|KO|OE|SHRNA|SIRNA|CRISPR|CRISPRI|KNOCKDOWN|KNOCKOUT|TARGET))+$",
    re.IGNORECASE,
)

__all__ = [
    "DEFAULT_CELLGEMMA_MODEL_ID", "DEFAULT_LORA_TARGET_MODULES", "GPU_TIER_ORDER", "LORA_ADAPTER_SCHEMA_VERSION",
    "CellGemmaPromptSpec", "ContrastBatchPlan", "EndToEndLoRAConfig", "EndToEndLoRARunReport", "EndToEndLoRATrainer",
    "LoRAAdapterManifest", "LoRAEpochMetrics", "build_cellgemma_prompt_specs", "build_contrast_balanced_batches",
    "compute_swap_invariant_delta_j_loss", "export_lora_adapted_trans_store", "format_cellgemma_perturbation_prompt",
    "load_lora_adapter_weights", "save_lora_adapter_weights",
]

# Private validation, normalization, and numerical helpers


def _set_attrs(obj: object, **fields: object) -> None:
    for name, value in fields.items():
        object.__setattr__(obj, name, value)


def _require_int(name: str, value: object, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}.")
    return out


def _require_float(
    name: str, value: object, *, min_value: float | None = None, min_exclusive: bool = False,
    max_value: float | None = None, max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None and ((min_exclusive and out <= min_value) or (not min_exclusive and out < min_value)):
        op = ">" if min_exclusive else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {out}.")
    if max_value is not None and ((max_exclusive and out >= max_value) or (not max_exclusive and out > max_value)):
        op = "<" if max_exclusive else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {out}.")
    return out


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _require_target_modules(value: object, name: str = "target_modules") -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of non-empty strings, got {value!r}.")
    return tuple(_require_non_empty_str(f"{name}[{i}]", item).strip() for i, item in enumerate(value))


def _normalize_rbp_symbol(raw: str) -> str:
    """Normalize an RBP target label via `encode_perturb.normalize_rbp_symbol` (single source of truth)."""
    from read2iso.stage2.encode_perturb import normalize_rbp_symbol

    return normalize_rbp_symbol(raw)


def _sanitize_json_value(value: object) -> object:
    """Convert Python/NumPy/Path values to strict JSON-serializable objects (no NaN/Inf)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float {fval!r} cannot be serialized to strict JSON.")
        return fval
    if isinstance(value, (np.bool_, np.integer)):
        return bool(value) if isinstance(value, np.bool_) else int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _sanitize_json_value(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    raise TypeError(f"Unsupported value type for JSON serialization: {type(value).__name__}.")


def _numpy_to_tensor(arr: np.ndarray, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Convert numpy array to `(dtype, device)` safely across CPU, CUDA, MPS, and bfloat16."""
    raw = np.asarray(arr)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Input array contains non-finite values.")
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    return torch.from_numpy(np.ascontiguousarray(raw, dtype=np_dtype)).to(device=device, dtype=dtype)


def _resolve_device_and_dtype(device_str: str, dtype_name: TrainDType) -> tuple[torch.device, torch.dtype, str]:
    if device_str == "auto":
        if torch.cuda.is_available():
            target_device = torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            target_device = torch.device("mps")
        else:
            target_device = torch.device("cpu")
    else:
        target_device = torch.device(device_str)
    target_dtype = _VALID_DTYPES[dtype_name]
    dtype_used: str = dtype_name
    if target_device.type == "mps" and target_dtype == torch.float64:
        target_dtype, dtype_used = torch.float32, "float32"
    return target_device, target_dtype, dtype_used


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    exp_v = np.exp(arr - float(np.max(arr)))
    return exp_v / float(np.sum(exp_v))


def _subnormal_safe_soft_counts(likelihoods: ReadLikelihoods) -> np.ndarray:
    """Compute row-scale-invariant float64 soft isoform counts from canonical CSR `ReadLikelihoods`."""
    k_total, a_csr = likelihoods.n_isoforms, likelihoods.a
    if a_csr.shape[0] == 0 or a_csr.nnz == 0:
        return np.zeros((k_total,), dtype=np.float64)
    row_nnz = np.diff(a_csr.indptr)
    row_starts = a_csr.indptr[:-1]
    log_row_max_rep = np.repeat(np.log(np.maximum.reduceat(a_csr.data, row_starts)), row_nnz)
    scaled = np.zeros(a_csr.data.shape, dtype=np.float64)
    pos_mask = a_csr.data > 0.0
    scaled[pos_mask] = np.exp(np.log(a_csr.data[pos_mask]) - log_row_max_rep[pos_mask])
    frac = scaled / np.repeat(np.add.reduceat(scaled, row_starts), row_nnz)
    return np.bincount(a_csr.indices, weights=frac, minlength=k_total).astype(np.float64, copy=False)


def _empirical_read_posterior(likelihoods: ReadLikelihoods) -> np.ndarray:
    counts = _subnormal_safe_soft_counts(likelihoods)
    total = float(np.sum(counts))
    if not math.isfinite(total) or total <= 0.0:
        return np.full((likelihoods.n_isoforms,), 1.0 / float(likelihoods.n_isoforms), dtype=np.float64)
    return counts / total


def _jsd_float64(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon divergence (nats) in float64 with safe handling of boundary zeros."""
    p_arr, q_arr = np.asarray(p, dtype=np.float64), np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError(f"JSD inputs must be non-empty 1-D arrays of equal shape, got {p_arr.shape} and {q_arr.shape}.")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        return float("nan")
    p_clip, q_clip = np.maximum(p_arr, 0.0), np.maximum(q_arr, 0.0)
    p_sum, q_sum = float(np.sum(p_clip)), float(np.sum(q_clip))
    if p_sum <= 0.0 or q_sum <= 0.0:
        return float("nan")
    p_norm, q_norm = p_clip / p_sum, q_clip / q_sum
    m = 0.5 * (p_norm + q_norm)
    p_pos, q_pos = p_norm > 0.0, q_norm > 0.0
    kl_pm = float(np.sum(p_norm[p_pos] * (np.log(p_norm[p_pos]) - np.log(m[p_pos])))) if np.any(p_pos) else 0.0
    kl_qm = float(np.sum(q_norm[q_pos] * (np.log(q_norm[q_pos]) - np.log(m[q_pos])))) if np.any(q_pos) else 0.0
    jsd = 0.5 * (kl_pm + kl_qm)
    return max(0.0, jsd) if math.isfinite(jsd) else float("nan")


def _pairwise_log_odds(pi_known: np.ndarray, b_tilde: np.ndarray, m: int, mp: int, *, eps: float) -> float | None:
    """Compute exact 2x2 pairwise log-odds `(log(p11)+log(p00)) - (log(p10)+log(p01))` (exact `0 <-> 1` antisymmetry)."""
    bm, bmp = b_tilde[:, m], b_tilde[:, mp]
    mask_00, mask_01 = (bm < 0.0) & (bmp < 0.0), (bm < 0.0) & (bmp > 0.0)
    mask_10, mask_11 = (bm > 0.0) & (bmp < 0.0), (bm > 0.0) & (bmp > 0.0)
    if not (np.any(mask_00) and np.any(mask_01) and np.any(mask_10) and np.any(mask_11)):
        return None
    p00 = float(np.sum(pi_known[mask_00])) + eps
    p01 = float(np.sum(pi_known[mask_01])) + eps
    p10 = float(np.sum(pi_known[mask_10])) + eps
    p11 = float(np.sum(pi_known[mask_11])) + eps
    return float((math.log(p11) + math.log(p00)) - (math.log(p10) + math.log(p01)))


def _apply_zero_delta_j(sample: GeneLayerBSample, pred: IsoGemmaPrediction, *, include_nuisance: bool) -> IsoGemmaPrediction:
    """Recompute exact `J = 0` marginal logits from `pred` without mutating model weights or architecture."""
    dtype, device = pred.biological_logits.dtype, pred.biological_logits.device
    anchor_t = _numpy_to_tensor(sample.anchor_logits, dtype=dtype, device=device)
    known_delta = pred.delta_eta_iso
    if int(sample.b_tilde.shape[1]) > 0:
        known_delta = known_delta + torch.matmul(_numpy_to_tensor(sample.b_tilde, dtype=dtype, device=device), pred.delta_h_tilde)
    total_delta = torch.cat([known_delta, pred.delta_eta_unk.reshape(1)], dim=0) if pred.delta_eta_unk is not None else known_delta
    bio_logits = anchor_t + total_delta
    pi_bio = torch.softmax(bio_logits, dim=-1)
    nuisance = pred.nuisance_logits
    obs_logits = bio_logits + nuisance if include_nuisance else bio_logits
    pi_obs = torch.softmax(obs_logits, dim=-1) if include_nuisance else pi_bio
    return IsoGemmaPrediction(
        delta_h_tilde=pred.delta_h_tilde, delta_j=torch.zeros_like(pred.delta_j), delta_eta_iso=pred.delta_eta_iso,
        delta_eta_unk=pred.delta_eta_unk, nuisance_logits=nuisance, biological_logits=bio_logits,
        observed_logits=obs_logits, pi_biological=pi_bio, pi_observed=pi_obs, z_trans=pred.z_trans,
    )


def _compute_lr(step_idx: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    """Compute cosine-annealed learning rate with linear warmup."""
    if warmup_steps > 0 and step_idx < warmup_steps:
        return base_lr * (float(step_idx + 1) / float(warmup_steps))
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, float(step_idx - warmup_steps) / float(decay_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    min_lr = base_lr * _MIN_LR_RATIO
    return min_lr + (base_lr - min_lr) * cosine


def _extract_descriptor_tensors(
    descriptor: PerturbationDescriptor, *, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        _numpy_to_tensor(descriptor.cell_state_vector, dtype=dtype, device=device),
        _numpy_to_tensor(descriptor.pert_vector, dtype=dtype, device=device),
        _numpy_to_tensor(descriptor.control_pert_vector, dtype=dtype, device=device),
    )


def _select_swap_audit_sample(
    val_dataset: Stage2Dataset, train_dataset: Stage2Dataset,
    val_descriptors: Mapping[str, PerturbationDescriptor], train_descriptors: Mapping[str, PerturbationDescriptor],
) -> tuple[GeneLayerBSample, PerturbationDescriptor]:
    """Select the richest available multi-site sample for post-train `CPU float64` swap equivariance audit."""
    pools = ((val_dataset.samples, val_descriptors), (train_dataset.samples, train_descriptors))
    for pool_samples, pool_descs in pools:
        for sample in pool_samples:
            if len(sample.active_pairs) > 0 and int(sample.b_tilde.shape[1]) >= 2:
                return sample, pool_descs[sample.sample_id]
    for pool_samples, pool_descs in pools:
        for sample in pool_samples:
            if int(sample.b_tilde.shape[1]) >= 1:
                return sample, pool_descs[sample.sample_id]
    first = val_dataset.samples[0]
    return first, val_descriptors[first.sample_id]


def _extract_lora_adapter_state(model: nn.Module) -> tuple[dict[str, torch.Tensor], int]:
    """Extract trainable LoRA adapter tensors (and trainable `trans_backbone` params) + frozen base param count."""
    lora_param_ids: set[int] = set()
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            lora_param_ids.update(id(p) for p in mod.parameters() if p.requires_grad)
    if isinstance(model, IsoGemmaCisTrans):
        lora_param_ids.update(id(p) for p in model.trans_backbone.parameters() if p.requires_grad)
    elif isinstance(model, CellGemmaLoRABackbone):
        lora_param_ids.update(id(p) for p in model.parameters() if p.requires_grad)

    adapter_state: dict[str, torch.Tensor] = {}
    frozen_base_param_count = 0
    for name, param in sorted(model.named_parameters(), key=lambda kv: kv[0]):
        if not param.requires_grad:
            frozen_base_param_count += int(param.numel())
            continue
        if id(param) in lora_param_ids or any("lora_" in part.lower() for part in name.split(".")):
            adapter_state[str(name)] = param.detach().to(device="cpu", dtype=param.dtype).clone()
    return adapter_state, frozen_base_param_count


def _apply_last_n_layers_freeze(model: IsoGemmaCisTrans, last_n_layers: int | None) -> None:
    """Optionally freeze LoRA adapters in earlier trans-backbone layers beyond the last `last_n_layers`."""
    if last_n_layers is None:
        return
    trans = model.trans_backbone
    for container in (getattr(trans, "_compact_blocks", None), getattr(getattr(trans, "_hf_model", None), "layers", None)):
        if isinstance(container, nn.ModuleList) and len(container) > last_n_layers:
            for idx in range(len(container) - last_n_layers):
                for param in container[idx].parameters():
                    param.requires_grad_(False)


def _write_temp_fsync(target: Path, data: bytes) -> Path:
    with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as fh:
        tmp = Path(fh.name)
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    return tmp


def _atomic_write_pair(primary_path: Path, primary_bytes: bytes, sidecar_path: Path, sidecar_bytes: bytes) -> None:
    """Atomically write a binary payload and its JSON sidecar with fsync and temp-file cleanup."""
    primary_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_primary = tmp_sidecar = None
    try:
        tmp_primary = _write_temp_fsync(primary_path, primary_bytes)
        tmp_sidecar = _write_temp_fsync(sidecar_path, sidecar_bytes)
        os.replace(tmp_primary, primary_path)
        tmp_primary = None
        os.replace(tmp_sidecar, sidecar_path)
        tmp_sidecar = None
    finally:
        for tmp in (tmp_primary, tmp_sidecar):
            if tmp is not None and tmp.exists():
                tmp.unlink()


def _summarize_split_jsd(samples: Sequence[GeneLayerBSample], preds: Sequence[IsoGemmaPrediction]) -> tuple[float, float, bool]:
    jsd_w_sum = anc_w_sum = jsd_w_tot = jsd_u_sum = anc_u_sum = 0.0
    preds_finite = True
    for sample, pred in zip(samples, preds, strict=True):
        pi_bio = pred.pi_biological.detach().to(device="cpu", dtype=torch.float64).numpy()
        bio_log = pred.biological_logits.detach().to(device="cpu", dtype=torch.float64).numpy()
        if not (np.all(np.isfinite(pi_bio)) and np.all(np.isfinite(bio_log))):
            preds_finite = False
        emp_p = _empirical_read_posterior(sample.likelihoods)
        s_jsd, a_jsd = _jsd_float64(emp_p, pi_bio), _jsd_float64(emp_p, _softmax_f64(sample.anchor_logits))
        if not (math.isfinite(s_jsd) and math.isfinite(a_jsd)):
            preds_finite = False
        jsd_u_sum += s_jsd
        anc_u_sum += a_jsd
        w = float(sample.identifiability_weight)
        if w > 0.0:
            jsd_w_sum += w * s_jsd
            anc_w_sum += w * a_jsd
            jsd_w_tot += w
    if jsd_w_tot > 0.0:
        mean_jsd, anc_jsd = jsd_w_sum / jsd_w_tot, anc_w_sum / jsd_w_tot
    else:
        n_s = float(len(samples))
        mean_jsd, anc_jsd = jsd_u_sum / n_s, anc_u_sum / n_s
    if not (math.isfinite(mean_jsd) and math.isfinite(anc_jsd)):
        norm_recovery = float("nan")
    elif anc_jsd <= _RECOVERY_EPS:
        norm_recovery = 0.0
    else:
        norm_recovery = 1.0 - (mean_jsd / anc_jsd)
    return mean_jsd, norm_recovery, preds_finite


# Public Dataclasses


@dataclass(frozen=True)
class CellGemmaPromptSpec:
    """Canonical natural-language perturbation prompt pair for `google/cellgemma-e4b` LoRA encoding.

    Invariant:
        - Whenever `is_control is True`, `prompt_text == control_prompt_text` identically so
          `h_LoRA(c, p) - h_LoRA(c, p_ctrl) == 0` at control.
    """

    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    is_control: bool
    prompt_text: str
    control_prompt_text: str

    def __post_init__(self) -> None:
        is_ctrl = _require_bool("is_control", self.is_control)
        prompt_text = _require_non_empty_str("prompt_text", self.prompt_text)
        control_prompt_text = _require_non_empty_str("control_prompt_text", self.control_prompt_text)
        if is_ctrl and prompt_text != control_prompt_text:
            raise ValueError(
                "CellGemmaPromptSpec invariant violated: when is_control is True, "
                f"prompt_text ({prompt_text!r}) must equal control_prompt_text ({control_prompt_text!r})."
            )
        for name in ("sample_id", "cohort_id", "cell_context", "perturbation_id", "moa_family"):
            object.__setattr__(self, name, _require_non_empty_str(name, getattr(self, name)))
        _set_attrs(self, is_control=is_ctrl, prompt_text=prompt_text, control_prompt_text=control_prompt_text)


@dataclass(frozen=True)
class EndToEndLoRAConfig:
    """Hyperparameters and governance controls for Stage 2-C end-to-end LoRA training.

    Invariants:
        - `allow_training_on_eval_only_outputs` MUST be `False`.
        - `epochs >= 1`, `contrasts_per_batch >= 1`, `grad_accum_steps >= 1`.
        - `lora_learning_rate > 0.0`, `head_learning_rate > 0.0`, `weight_decay >= 0.0`.
        - `warmup_steps >= 0`, `max_grad_norm > 0.0`, `contrast_weight >= 0.0`,
          `delta_j_weight >= 0.0`, `nuisance_l2_weight >= 0.0`.
        - `lora_rank >= 1`, `lora_alpha > 0.0`, `0.0 <= lora_dropout < 1.0`,
          `lora_target_modules` non-empty.
        - `eval_every_epochs >= 1`, `early_stop_patience >= 1`, `swap_tol > 0.0`.
    """

    epochs: int = 10
    contrasts_per_batch: int = 8
    grad_accum_steps: int = 1
    lora_learning_rate: float = 1e-4
    head_learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    contrast_weight: float = 0.5
    delta_j_weight: float = 0.25
    nuisance_l2_weight: float = 1e-2
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.0
    lora_target_modules: tuple[str, ...] = DEFAULT_LORA_TARGET_MODULES
    lora_last_n_layers: int | None = None
    gradient_checkpointing: bool = False
    device: str = "cpu"
    dtype: TrainDType = "float64"
    seed: int = 0
    eval_every_epochs: int = 1
    early_stop_patience: int = 5
    include_nuisance_in_train: bool = True
    zero_delta_j: bool = False
    verify_swap_after_train: bool = True
    swap_tol: float = SWAP_EQUIVARIANCE_TOL
    checkpoint_dir: str | None = None
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        if _require_bool("allow_training_on_eval_only_outputs", self.allow_training_on_eval_only_outputs):
            raise ValueError("allow_training_on_eval_only_outputs=True is strictly prohibited under D037/D038.")
        device_str = _require_non_empty_str("device", self.device)
        if device_str != "auto":
            try:
                torch.device(device_str)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Invalid device specification {device_str!r}: {exc}") from exc
        if not isinstance(self.dtype, str) or self.dtype not in _VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_VALID_DTYPES)}, got {self.dtype!r}.")
        last_n = _require_int("lora_last_n_layers", self.lora_last_n_layers, min_value=1) if self.lora_last_n_layers is not None else None
        ckpt_dir: str | None = None
        if self.checkpoint_dir is not None:
            raw_dir = str(self.checkpoint_dir) if isinstance(self.checkpoint_dir, Path) else self.checkpoint_dir
            ckpt_dir = _require_non_empty_str("checkpoint_dir", raw_dir)

        updates: dict[str, object] = {
            "lora_dropout": _require_float("lora_dropout", self.lora_dropout, min_value=0.0, max_value=1.0, max_exclusive=True),
            "lora_target_modules": _require_target_modules(self.lora_target_modules, "lora_target_modules"),
            "lora_last_n_layers": last_n,
            "device": device_str,
            "seed": _require_int("seed", self.seed),
            "warmup_steps": _require_int("warmup_steps", self.warmup_steps, min_value=0),
            "checkpoint_dir": ckpt_dir,
            "allow_training_on_eval_only_outputs": False,
        }
        for name in ("epochs", "contrasts_per_batch", "grad_accum_steps", "lora_rank", "eval_every_epochs", "early_stop_patience"):
            updates[name] = _require_int(name, getattr(self, name), min_value=1)
        for name in ("lora_learning_rate", "head_learning_rate", "max_grad_norm", "lora_alpha", "swap_tol"):
            updates[name] = _require_float(name, getattr(self, name), min_value=0.0, min_exclusive=True)
        for name in ("weight_decay", "contrast_weight", "delta_j_weight", "nuisance_l2_weight"):
            updates[name] = _require_float(name, getattr(self, name), min_value=0.0)
        for name in ("gradient_checkpointing", "include_nuisance_in_train", "zero_delta_j", "verify_swap_after_train"):
            updates[name] = _require_bool(name, getattr(self, name))
        _set_attrs(self, **updates)


@dataclass(frozen=True)
class ContrastBatchPlan:
    """Deterministic RBP-balanced mini-batch schedule of paired `(treated, control)` contrasts."""

    epoch: int
    batches: tuple[tuple[WithinPlatformContrastPair, ...], ...]
    n_unique_rbps: int
    n_unique_genes: int

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            epoch=_require_int("epoch", self.epoch, min_value=0),
            n_unique_rbps=_require_int("n_unique_rbps", self.n_unique_rbps, min_value=0),
            n_unique_genes=_require_int("n_unique_genes", self.n_unique_genes, min_value=0),
        )


@dataclass(frozen=True)
class LoRAAdapterManifest:
    """Cryptographically verified manifest paired with a `weights_only=True` LoRA adapter `.pt` file."""

    schema_version: int
    base_model_id: str
    license_id: str
    lora_rank: int
    lora_alpha: float
    target_modules: tuple[str, ...]
    adapter_param_count: int
    frozen_base_param_count: int
    adapter_sha256: str
    metadata: Mapping[str, object]

    def __post_init__(self) -> None:
        sha = _require_non_empty_str("adapter_sha256", self.adapter_sha256).strip().lower()
        if _SHA256_RE.match(sha) is None:
            raise ValueError(f"adapter_sha256 must be a 64-character lowercase hex digest, got {self.adapter_sha256!r}.")
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"metadata must be a Mapping, got {type(self.metadata).__name__}.")
        _set_attrs(
            self,
            schema_version=_require_int("schema_version", self.schema_version, min_value=1),
            base_model_id=_require_non_empty_str("base_model_id", self.base_model_id).strip(),
            license_id=_require_non_empty_str("license_id", self.license_id).strip(),
            lora_rank=_require_int("lora_rank", self.lora_rank, min_value=1),
            lora_alpha=_require_float("lora_alpha", self.lora_alpha, min_value=0.0, min_exclusive=True),
            target_modules=_require_target_modules(self.target_modules, "target_modules"),
            adapter_param_count=_require_int("adapter_param_count", self.adapter_param_count, min_value=0),
            frozen_base_param_count=_require_int("frozen_base_param_count", self.frozen_base_param_count, min_value=0),
            adapter_sha256=sha, metadata=dict(self.metadata),
        )


@dataclass(frozen=True)
class LoRAEpochMetrics:
    """Per-epoch training and `val`-split evaluation metrics (`include_nuisance=False`)."""

    epoch: int
    train_total_loss: float
    train_read_nll: float
    train_contrast_loss: float
    train_delta_j_loss: float
    train_nuisance_penalty: float
    val_total_loss: float
    val_read_nll: float
    val_contrast_loss: float
    val_mean_jsd: float
    val_normalized_recovery_vs_anchor: float
    val_effective_genes: int
    val_n_contrasts: int
    lora_lr: float
    head_lr: float
    elapsed_seconds: float
    all_finite: bool


@dataclass(frozen=True)
class EndToEndLoRARunReport:
    """Complete auditable summary of one Stage 2-C `EndToEndLoRATrainer.fit` run."""

    run_id: str
    config: EndToEndLoRAConfig
    model_config: IsoGemmaCisTransConfig
    gpu_tier: str
    train_contrast_count: int
    train_rbp_count: int
    val_contrast_count: int
    val_rbp_count: int
    history: tuple[LoRAEpochMetrics, ...]
    best_epoch: int
    best_val_total_loss: float
    best_val_mean_jsd: float
    best_val_normalized_recovery: float
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    adapter_path: str | None
    adapter_sha256: str | None
    swap_report: SwapEquivarianceReport | None
    lora_param_count: int
    head_param_count: int
    frozen_param_count: int
    device_used: str
    dtype_used: str


# Prompt Formatting & Contrast-Balanced Batching


def format_cellgemma_perturbation_prompt(
    cell_context: str, perturbation_id: str, moa_family: str, *, is_control: bool = False, control_label: str = "non_targeting_control"
) -> str:
    """Render a deterministic natural-language prompt for `google/cellgemma-e4b` encoding."""
    cell = _require_non_empty_str("cell_context", cell_context).strip()
    pert = _require_non_empty_str("perturbation_id", perturbation_id).strip()
    moa = _require_non_empty_str("moa_family", moa_family).strip()
    ctrl_flag = _require_bool("is_control", is_control)
    ctrl_lbl = _require_non_empty_str("control_label", control_label).strip()
    if ctrl_flag:
        return f"cell_context={cell} | perturbation={ctrl_lbl} | moa_family=control | state=control"
    return f"cell_context={cell} | perturbation={pert} | moa_family={moa} | state=perturbed"


def build_cellgemma_prompt_specs(samples: Sequence[GeneLayerBSample]) -> dict[str, CellGemmaPromptSpec]:
    """Build deterministic `CellGemmaPromptSpec` entries keyed by `sample_id`."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise TypeError(f"samples must be a Sequence of GeneLayerBSample, got {type(samples).__name__}.")
    specs: dict[str, CellGemmaPromptSpec] = {}
    for idx, sample in enumerate(samples):
        if not isinstance(sample, GeneLayerBSample):
            raise TypeError(f"samples[{idx}] must be GeneLayerBSample, got {type(sample).__name__}.")
        control_prompt = format_cellgemma_perturbation_prompt(sample.cell_context, "non_targeting_control", "control", is_control=True)
        prompt = format_cellgemma_perturbation_prompt(sample.cell_context, sample.perturbation_id, sample.moa_family, is_control=sample.is_control)
        spec = CellGemmaPromptSpec(
            sample_id=sample.sample_id, cohort_id=sample.cohort_id, cell_context=sample.cell_context,
            perturbation_id=sample.perturbation_id, moa_family=sample.moa_family, is_control=sample.is_control,
            prompt_text=prompt, control_prompt_text=control_prompt,
        )
        existing = specs.get(sample.sample_id)
        if existing is not None and existing != spec:
            raise ValueError(f"Conflicting sample metadata for sample_id={sample.sample_id!r}: {existing!r} vs {spec!r}.")
        specs[sample.sample_id] = spec
    return {sid: specs[sid] for sid in sorted(specs.keys())}


def build_contrast_balanced_batches(
    contrast_pairs: Sequence[WithinPlatformContrastPair], *, contrasts_per_batch: int, seed: int, epoch: int = 0
) -> ContrastBatchPlan:
    """Construct a deterministic RBP-balanced round-robin schedule of `(treated, control)` contrast batches.

    Guarantees:
        - Every input `WithinPlatformContrastPair` appears exactly once across `plan.batches`.
        - Round-robin interleaving across normalized RBP groups ensures diverse perturbations per batch.
    """
    if isinstance(contrast_pairs, (str, bytes)) or not isinstance(contrast_pairs, Sequence):
        raise TypeError(f"contrast_pairs must be a Sequence of WithinPlatformContrastPair, got {type(contrast_pairs).__name__}.")
    batch_size = _require_int("contrasts_per_batch", contrasts_per_batch, min_value=1)
    seed_val = _require_int("seed", seed)
    epoch_val = _require_int("epoch", epoch, min_value=0)
    if len(contrast_pairs) == 0:
        return ContrastBatchPlan(epoch=epoch_val, batches=(), n_unique_rbps=0, n_unique_genes=0)

    groups: dict[str, list[WithinPlatformContrastPair]] = defaultdict(list)
    unique_genes: set[str] = set()
    for idx, pair in enumerate(contrast_pairs):
        if not isinstance(pair, WithinPlatformContrastPair):
            raise TypeError(f"contrast_pairs[{idx}] must be WithinPlatformContrastPair, got {type(pair).__name__}.")
        groups[_normalize_rbp_symbol(pair.treated.perturbation_id)].append(pair)
        unique_genes.add(pair.gene_id)

    sorted_rbps = sorted(groups.keys())
    rng = np.random.default_rng(np.random.SeedSequence([seed_val & 0xFFFFFFFFFFFFFFFF, epoch_val & 0xFFFFFFFFFFFFFFFF]))
    rbp_order = [sorted_rbps[int(i)] for i in rng.permutation(len(sorted_rbps))]
    shuffled_groups = [[groups[rbp][int(i)] for i in rng.permutation(len(groups[rbp]))] for rbp in rbp_order]

    interleaved: list[WithinPlatformContrastPair] = []
    cursors = [0] * len(shuffled_groups)
    active = list(range(len(shuffled_groups)))
    while active:
        next_active: list[int] = []
        for g_idx in active:
            grp, pos = shuffled_groups[g_idx], cursors[g_idx]
            interleaved.append(grp[pos])
            cursors[g_idx] = pos + 1
            if cursors[g_idx] < len(grp):
                next_active.append(g_idx)
        active = next_active

    batches = tuple(tuple(interleaved[i : i + batch_size]) for i in range(0, len(interleaved), batch_size))
    return ContrastBatchPlan(epoch=epoch_val, batches=batches, n_unique_rbps=len(sorted_rbps), n_unique_genes=len(unique_genes))


# Swap-Invariant Pairwise Delta J Supervision


def compute_swap_invariant_delta_j_loss(pred_delta_j: torch.Tensor, sample: GeneLayerBSample, *, eps: float = _CORNER_EPS_DEFAULT) -> torch.Tensor:
    """Compute `w_g(kappa_design)`-weighted, exact `0 <-> 1` swap-invariant pairwise `Delta J_{m,m'}` MSE loss.

    Guarantees:
        - Returns exact `0.0` scalar tensor (with zero gradient) whenever `sample.identifiability_weight == 0.0`,
          `len(sample.active_pairs) == 0`, or `sample.b_tilde.shape[0] < 4`.
        - Exact invariance (`< 1e-12` in `float64`) under arbitrary `0 <-> 1` site-label swaps because
          both `pred_delta_j` and empirical `obs_delta_j = J_emp - J_anchor` negate identically.
    """
    if not isinstance(pred_delta_j, torch.Tensor):
        raise TypeError(f"pred_delta_j must be a torch.Tensor, got {type(pred_delta_j).__name__}.")
    if not isinstance(sample, GeneLayerBSample):
        raise TypeError(f"sample must be a GeneLayerBSample, got {type(sample).__name__}.")
    eps_val = _require_float("eps", eps, min_value=0.0, min_exclusive=True)

    n_pairs = len(sample.active_pairs)
    if pred_delta_j.ndim != 1 or int(pred_delta_j.shape[0]) != n_pairs:
        raise ValueError(f"pred_delta_j must have shape ({n_pairs},), got {tuple(pred_delta_j.shape)}.")
    if n_pairs > 0 and not bool(torch.isfinite(pred_delta_j).all().item()):
        raise ValueError("pred_delta_j contains non-finite values.")

    w_g = float(sample.identifiability_weight)
    if not math.isfinite(w_g) or w_g < 0.0 or w_g > 1.0:
        raise ValueError(f"sample.identifiability_weight must be finite in [0.0, 1.0], got {w_g!r}.")

    b_tilde = np.asarray(sample.b_tilde, dtype=np.float64)
    k_known = int(b_tilde.shape[0])
    if w_g == 0.0 or n_pairs == 0 or k_known < 4 or sample.likelihoods.n_reads <= 0:
        return pred_delta_j.sum() * 0.0

    counts_known = _subnormal_safe_soft_counts(sample.likelihoods)[:k_known]
    emp_known = (counts_known + _DIRICHLET_PSEUDOCOUNT) / (float(np.sum(counts_known)) + _DIRICHLET_PSEUDOCOUNT * float(k_known))
    anchor_known = _softmax_f64(sample.anchor_logits[:k_known])

    valid_indices: list[int] = []
    obs_targets: list[float] = []
    for p_idx, (m, mp) in enumerate(sample.active_pairs):
        j_emp = _pairwise_log_odds(emp_known, b_tilde, m, mp, eps=eps_val)
        j_anc = _pairwise_log_odds(anchor_known, b_tilde, m, mp, eps=eps_val)
        if j_emp is not None and j_anc is not None:
            valid_indices.append(p_idx)
            obs_targets.append(j_emp - j_anc)

    if not valid_indices:
        return pred_delta_j.sum() * 0.0

    idx_t = torch.tensor(valid_indices, dtype=torch.long, device=pred_delta_j.device)
    target_t = _numpy_to_tensor(np.asarray(obs_targets, dtype=np.float64), dtype=pred_delta_j.dtype, device=pred_delta_j.device)
    diff = pred_delta_j[idx_t] - target_t
    return torch.mean(diff * diff) * w_g


# Atomic LoRA Adapter Persistence & Verification


def save_lora_adapter_weights(
    adapter_path: str | Path, model: nn.Module, *, base_model_id: str, lora_rank: int, lora_alpha: float,
    target_modules: Sequence[str], metadata: Mapping[str, object] | None = None, registry: OpenWeightLicenseRegistry | None = None,
) -> LoRAAdapterManifest:
    """License-check and atomically persist trainable LoRA adapter tensors (`weights_only=True` + SHA-256)."""
    if not isinstance(model, nn.Module):
        raise TypeError(f"model must be an nn.Module, got {type(model).__name__}.")
    model_id = _require_non_empty_str("base_model_id", base_model_id).strip()
    rank_val = _require_int("lora_rank", lora_rank, min_value=1)
    alpha_val = _require_float("lora_alpha", lora_alpha, min_value=0.0, min_exclusive=True)
    target_tuple = _require_target_modules(target_modules, "target_modules")
    if metadata is not None and not isinstance(metadata, Mapping):
        raise ValueError(f"metadata must be a Mapping or None, got {type(metadata).__name__}.")
    if registry is not None and not isinstance(registry, OpenWeightLicenseRegistry):
        raise TypeError(f"registry must be OpenWeightLicenseRegistry or None, got {type(registry).__name__}.")

    license_spec = assert_trainable_backbone_allowed(model_id, registry=registry)
    meta_clean = _sanitize_json_value(dict(metadata) if metadata is not None else {})
    assert isinstance(meta_clean, dict)

    adapter_state, frozen_base_param_count = _extract_lora_adapter_state(model)
    if not adapter_state:
        raise ValueError("No trainable LoRA adapter parameters found in model.")
    for key, tensor in adapter_state.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"LoRA adapter parameter {key!r} contains non-finite values.")

    buf = io.BytesIO()
    torch.save(adapter_state, buf)
    pt_bytes = buf.getvalue()
    adapter_sha256 = hashlib.sha256(pt_bytes).hexdigest()

    manifest = LoRAAdapterManifest(
        schema_version=LORA_ADAPTER_SCHEMA_VERSION, base_model_id=license_spec.model_id, license_id=license_spec.license_id,
        lora_rank=rank_val, lora_alpha=alpha_val, target_modules=target_tuple,
        adapter_param_count=int(sum(t.numel() for t in adapter_state.values())),
        frozen_base_param_count=frozen_base_param_count, adapter_sha256=adapter_sha256, metadata=meta_clean,
    )
    payload = {
        "schema_version": manifest.schema_version, "base_model_id": manifest.base_model_id, "license_id": manifest.license_id,
        "lora_rank": manifest.lora_rank, "lora_alpha": manifest.lora_alpha, "target_modules": list(manifest.target_modules),
        "adapter_param_count": manifest.adapter_param_count, "frozen_base_param_count": manifest.frozen_base_param_count,
        "adapter_sha256": manifest.adapter_sha256, "metadata": dict(manifest.metadata),
    }
    json_bytes = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    pt_file = Path(adapter_path)
    _atomic_write_pair(pt_file, pt_bytes, Path(f"{pt_file}.json"), json_bytes)
    return manifest


def _parse_and_verify_adapter_manifest(
    pt_file: Path, sidecar_file: Path, pt_bytes: bytes, *, expected_sha256: str | None, registry: OpenWeightLicenseRegistry | None
) -> LoRAAdapterManifest:
    try:
        raw = json.loads(sidecar_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in LoRA adapter manifest {sidecar_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"LoRA adapter manifest {sidecar_file} must be a JSON object.")

    required_keys = (
        "schema_version", "base_model_id", "license_id", "lora_rank", "lora_alpha",
        "target_modules", "adapter_param_count", "frozen_base_param_count", "adapter_sha256", "metadata",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise ValueError(f"LoRA adapter manifest {sidecar_file} missing required fields: {missing}.")

    schema_ver = _require_int("schema_version", raw["schema_version"], min_value=1)
    if schema_ver != LORA_ADAPTER_SCHEMA_VERSION:
        raise ValueError(f"Unsupported LoRA adapter schema_version {schema_ver}; expected {LORA_ADAPTER_SCHEMA_VERSION}.")

    base_model_id = _require_non_empty_str("base_model_id", raw["base_model_id"]).strip()
    license_spec = assert_trainable_backbone_allowed(base_model_id, registry=registry)
    license_id = _require_non_empty_str("license_id", raw["license_id"]).strip()
    if license_id.lower() != license_spec.license_id.strip().lower():
        raise ValueError(f"Manifest license_id {license_id!r} mismatches verified registry license {license_spec.license_id!r}.")

    manifest_sha = _require_non_empty_str("adapter_sha256", raw["adapter_sha256"]).strip().lower()
    if _SHA256_RE.match(manifest_sha) is None:
        raise ValueError(f"Invalid adapter_sha256 in {sidecar_file}: {manifest_sha!r}.")
    actual_sha = hashlib.sha256(pt_bytes).hexdigest()
    if not hmac.compare_digest(actual_sha, manifest_sha):
        raise ValueError(f"SHA-256 mismatch for {pt_file}: manifest expects {manifest_sha}, got {actual_sha}.")
    if expected_sha256 is not None:
        exp_clean = _require_non_empty_str("expected_sha256", expected_sha256).strip().lower()
        if _SHA256_RE.match(exp_clean) is None or not hmac.compare_digest(actual_sha, exp_clean):
            raise ValueError(f"SHA-256 mismatch against expected_sha256 for {pt_file}: expected {exp_clean!r}, got {actual_sha!r}.")
    if not isinstance(raw["metadata"], Mapping):
        raise ValueError(f"LoRA adapter manifest metadata in {sidecar_file} must be a JSON object.")

    return LoRAAdapterManifest(
        schema_version=schema_ver, base_model_id=base_model_id, license_id=license_id,
        lora_rank=_require_int("lora_rank", raw["lora_rank"], min_value=1),
        lora_alpha=_require_float("lora_alpha", raw["lora_alpha"], min_value=0.0, min_exclusive=True),
        target_modules=_require_target_modules(raw["target_modules"], "target_modules"),
        adapter_param_count=_require_int("adapter_param_count", raw["adapter_param_count"], min_value=1),
        frozen_base_param_count=_require_int("frozen_base_param_count", raw["frozen_base_param_count"], min_value=0),
        adapter_sha256=actual_sha, metadata=raw["metadata"],
    )


def load_lora_adapter_weights(
    adapter_path: str | Path, *, expected_sha256: str | None = None, registry: OpenWeightLicenseRegistry | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], LoRAAdapterManifest]:
    """Load, license-check, and SHA-256-verify persisted `weights_only=True` LoRA adapter tensors."""
    if registry is not None and not isinstance(registry, OpenWeightLicenseRegistry):
        raise TypeError(f"registry must be OpenWeightLicenseRegistry or None, got {type(registry).__name__}.")

    pt_file, sidecar_file = Path(adapter_path), Path(f"{adapter_path}.json")
    if not pt_file.exists():
        raise FileNotFoundError(f"LoRA adapter weights file not found: {pt_file}")
    if not sidecar_file.exists():
        raise FileNotFoundError(f"LoRA adapter manifest file not found: {sidecar_file}")

    pt_bytes = pt_file.read_bytes()
    manifest = _parse_and_verify_adapter_manifest(pt_file, sidecar_file, pt_bytes, expected_sha256=expected_sha256, registry=registry)

    try:
        raw_state = torch.load(io.BytesIO(pt_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load weights_only=True LoRA adapter {pt_file}: {exc}") from exc
    if not isinstance(raw_state, Mapping) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in raw_state.items()):
        raise ValueError(f"LoRA adapter {pt_file} must store a plain dict[str, torch.Tensor].")

    target_device = torch.device(map_location)
    loaded_state: dict[str, torch.Tensor] = {}
    loaded_count = 0
    for key, tensor in raw_state.items():
        if not bool(torch.isfinite(tensor).all().item()):
            raise ValueError(f"Loaded LoRA adapter tensor {key!r} contains non-finite values.")
        loaded_count += int(tensor.numel())
        if target_device.type == "cpu":
            loaded_state[key] = tensor
        elif target_device.type == "mps" and tensor.dtype == torch.float64:
            loaded_state[key] = tensor.to(device=target_device, dtype=torch.float32)
        else:
            loaded_state[key] = tensor.to(device=target_device)

    if loaded_count != manifest.adapter_param_count:
        raise ValueError(f"LoRA adapter parameter count mismatch for {pt_file}: manifest expects {manifest.adapter_param_count}, loaded {loaded_count}.")
    return loaded_state, manifest


# Post-LoRA Adapted Trans-State Store Export


def export_lora_adapted_trans_store(
    model: IsoGemmaCisTrans, descriptors: Mapping[str, PerturbationDescriptor], *,
    output_path: str | Path | None = None, registry: OpenWeightLicenseRegistry | None = None,
) -> CachedEmbeddingStore:
    """Export post-LoRA adapted residual trans-states `z_trans(c, p)` into a verified `CachedEmbeddingStore`.

    Guarantees:
        - Control samples emit exact `0.0` vectors (`max |z_trans| == 0.0`).
        - License-verified against `OpenWeightLicenseRegistry` (`google/cellgemma-e4b`).
    """
    if not isinstance(model, IsoGemmaCisTrans):
        raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
    if not isinstance(descriptors, Mapping) or len(descriptors) == 0:
        raise ValueError("descriptors must be a non-empty Mapping[str, PerturbationDescriptor].")
    if registry is not None and not isinstance(registry, OpenWeightLicenseRegistry):
        raise TypeError(f"registry must be OpenWeightLicenseRegistry or None, got {type(registry).__name__}.")

    assert_trainable_backbone_allowed(model.config.trans.model_id, registry=registry)
    was_training = model.training
    model.eval()
    ref_param = model.trans_backbone.residual_projector.weight
    dtype, device = ref_param.dtype, ref_param.device

    embeddings: dict[str, np.ndarray] = {}
    n_controls = 0
    try:
        with torch.no_grad():
            for sample_id in sorted(descriptors.keys()):
                clean_sid = _require_non_empty_str("sample_id", sample_id)
                desc = descriptors[sample_id]
                if not isinstance(desc, PerturbationDescriptor):
                    raise TypeError(f"descriptors[{sample_id!r}] must be PerturbationDescriptor, got {type(desc).__name__}.")
                cell_t, pert_t, ctrl_t = _extract_descriptor_tensors(desc, dtype=dtype, device=device)
                z_t = model.trans_backbone(cell_t, pert_t, control_pert_embedding=ctrl_t).reshape(-1)
                if z_t.shape != (model.config.trans.z_trans_dim,):
                    raise ValueError(f"trans_backbone returned unexpected shape {tuple(z_t.shape)} for sample_id={clean_sid!r}.")
                z_np = z_t.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
                if not np.all(np.isfinite(z_np)):
                    raise ValueError(f"Non-finite z_trans vector produced for sample_id={clean_sid!r}.")
                if desc.is_control:
                    n_controls += 1
                    max_abs = float(np.max(np.abs(z_np)))
                    if max_abs != 0.0:
                        raise ValueError(f"Control sample {clean_sid!r} violated exact zero z_trans invariant: max |z_trans|={max_abs}.")
                    z_np = np.zeros_like(z_np)
                embeddings[clean_sid] = z_np
    finally:
        model.train(was_training)

    store = CachedEmbeddingStore(
        backbone_model_id=model.config.trans.model_id,
        backbone_role="trans",
        embeddings=embeddings,
        metadata={
            "source": "lora_adapted_trans_backbone", "trans_model_id": model.config.trans.model_id,
            "trans_mode": model.config.trans.mode, "z_trans_dim": int(model.config.trans.z_trans_dim),
            "lora_rank": int(model.config.trans.lora.rank), "lora_alpha": float(model.config.trans.lora.alpha),
            "n_samples": len(embeddings), "n_controls": n_controls,
        },
        registry=registry,
    )
    if output_path is not None:
        store.save(output_path)
    return store


# Stage 2-C End-to-End LoRA Trainer


class EndToEndLoRATrainer:
    """Stage 2-C end-to-end LoRA + `IsoGemma-CisTrans` trainer with contrast-balanced batching.

    Guarantees:
        - Rejects `config.allow_training_on_eval_only_outputs == True` and verifies trainable
          open-weight licensing on `model.config.trans.model_id` and `model.config.cis.model_id`.
        - Audits `train_dataset` and `val_dataset` for `D037` gene cleanliness and (when `policy`
          is provided) zero RBP overlap between `train` and `val`.
        - Uses differential learning rates (`lora_learning_rate` for `trans_backbone` trainable
          parameters; `head_learning_rate` for `cis_trunk`/heads) while keeping frozen base weights
          strictly untouched (`requires_grad == False`).
        - Evaluates `val_dataset` strictly with `include_nuisance=False` (`D040`), selects best
          checkpoint strictly on `val_total_loss`, saves atomic `weights_only=True` model & LoRA
          adapter checkpoints with SHA-256, and audits `< 1e-12` `CPU float64` swap equivariance.
    """

    model: IsoGemmaCisTrans
    config: EndToEndLoRAConfig
    split_guard: Stage2SplitGuard | None
    policy: MultiAxisSplitPolicy | None

    def __init__(
        self, model: IsoGemmaCisTrans, config: EndToEndLoRAConfig | None = None, *,
        split_guard: Stage2SplitGuard | None = None, policy: MultiAxisSplitPolicy | None = None, registry: OpenWeightLicenseRegistry | None = None,
    ) -> None:
        if not isinstance(model, IsoGemmaCisTrans):
            raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
        cfg = config if config is not None else EndToEndLoRAConfig()
        if not isinstance(cfg, EndToEndLoRAConfig):
            raise TypeError(f"config must be EndToEndLoRAConfig, got {type(cfg).__name__}.")
        if cfg.allow_training_on_eval_only_outputs is not False:
            raise ValueError("allow_training_on_eval_only_outputs=True is strictly prohibited under D037/D038.")
        if split_guard is not None and not isinstance(split_guard, Stage2SplitGuard):
            raise TypeError(f"split_guard must be Stage2SplitGuard or None, got {type(split_guard).__name__}.")
        if registry is not None and not isinstance(registry, OpenWeightLicenseRegistry):
            raise TypeError(f"registry must be OpenWeightLicenseRegistry or None, got {type(registry).__name__}.")
        if policy is not None:
            self._validate_policy_object(policy)

        assert_trainable_backbone_allowed(
            model.config.trans.model_id, registry=registry, allow_training_on_eval_only_outputs=cfg.allow_training_on_eval_only_outputs
        )
        assert_trainable_backbone_allowed(
            model.config.cis.model_id, registry=registry, allow_training_on_eval_only_outputs=cfg.allow_training_on_eval_only_outputs
        )

        self.model = model
        self.config = cfg
        self.split_guard = split_guard
        self.policy = policy
        self._registry = registry
        self._loss_fn = LayerBIdentifiabilityLoss(
            LayerBLossConfig(contrast_weight=cfg.contrast_weight, nuisance_l2_weight=cfg.nuisance_l2_weight)
        )

    @staticmethod
    def _validate_policy_object(policy: MultiAxisSplitPolicy) -> None:
        for attr in ("test_cell_lines", "test_rbps", "val_rbps", "allow_training_on_eval_only_outputs"):
            if not hasattr(policy, attr):
                raise TypeError(f"policy must define attribute {attr!r}, got {type(policy).__name__}.")
        allow_flag = policy.allow_training_on_eval_only_outputs
        if not isinstance(allow_flag, bool) or allow_flag is not False:
            raise ValueError("policy.allow_training_on_eval_only_outputs must be False (D037/D038 guard).")

    def _validate_dataset_and_descriptors(
        self, dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor], *, split_label: str
    ) -> None:
        if not isinstance(dataset, Stage2Dataset):
            raise TypeError(f"{split_label}_dataset must be Stage2Dataset, got {type(dataset).__name__}.")
        if len(dataset) == 0:
            raise ValueError(f"{split_label}_dataset must not be empty.")
        if not isinstance(descriptors, Mapping):
            raise TypeError(f"{split_label}_descriptors must be a Mapping, got {type(descriptors).__name__}.")
        if self.split_guard is not None:
            leaked = self.split_guard.audit_gene_ids_clean([s.gene_id for s in dataset.samples])
            if leaked:
                raise ValueError(f"D037 gene leakage detected in {split_label}_dataset: {leaked[:10]}")
        for sample in dataset.samples:
            if sample.sample_id not in descriptors:
                raise KeyError(f"Missing PerturbationDescriptor for sample_id={sample.sample_id!r} in {split_label}_descriptors.")

    def _audit_multi_axis_train_val(self, train_dataset: Stage2Dataset, val_dataset: Stage2Dataset) -> tuple[set[str], set[str]]:
        train_rbps = {_normalize_rbp_symbol(s.perturbation_id) for s in train_dataset.samples if not s.is_control}
        val_rbps = {_normalize_rbp_symbol(s.perturbation_id) for s in val_dataset.samples if not s.is_control}
        if self.policy is None:
            return train_rbps, val_rbps

        self._validate_policy_object(self.policy)
        overlap = sorted(train_rbps & val_rbps)
        if overlap:
            raise ValueError(f"RBP overlap detected between train and val datasets: {overlap[:10]}")

        test_rbps = {_normalize_rbp_symbol(str(r)) for r in self.policy.test_rbps}
        policy_val_rbps = {_normalize_rbp_symbol(str(r)) for r in self.policy.val_rbps}
        test_cells = {str(c).strip().lower() for c in self.policy.test_cell_lines}

        if leaked_tr := sorted(train_rbps & test_rbps):
            raise ValueError(f"Held-out test_rbps leaked into train_dataset: {leaked_tr[:10]}")
        if leaked_va := sorted(val_rbps & test_rbps):
            raise ValueError(f"Held-out test_rbps leaked into val_dataset: {leaked_va[:10]}")
        if val_in_tr := sorted(train_rbps & policy_val_rbps):
            raise ValueError(f"Policy val_rbps leaked into train_dataset: {val_in_tr[:10]}")
        used_cells = {s.cell_context.strip().lower() for s in (*train_dataset.samples, *val_dataset.samples)}
        if leaked_cells := sorted(used_cells & test_cells):
            raise ValueError(f"Held-out test_cell_lines leaked into train/val datasets: {leaked_cells[:10]}")
        return train_rbps, val_rbps

    def _build_index_maps(self, dataset: Stage2Dataset) -> tuple[dict[str, int], dict[str, int]]:
        n_plat, n_batch = self.model.config.nuisance.n_platforms, self.model.config.nuisance.n_batches
        plat_map = {str(p): idx % n_plat for idx, p in enumerate(dataset.platform_vocab())}
        batch_map = {b: idx % n_batch for idx, b in enumerate(dataset.batch_vocab())}
        return plat_map, batch_map

    def _forward_layer_b_batch(
        self, batch: LayerBBatch, descriptors: Mapping[str, PerturbationDescriptor], *, include_nuisance: bool, dtype: torch.dtype, device: torch.device
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[tuple[str, str], torch.Tensor], list[IsoGemmaPrediction]]:
        obs_logits, nuis_tensors, preds = [], [], []
        bio_by_key: dict[tuple[str, str], torch.Tensor] = {}
        for idx, sample in enumerate(batch.samples):
            cell_t, pert_t, ctrl_t = _extract_descriptor_tensors(descriptors[sample.sample_id], dtype=dtype, device=device)
            pred = self.model.forward_gene(
                sample, cell_t, pert_t, control_pert_embedding=ctrl_t,
                platform_idx=int(batch.platform_indices[idx]), batch_idx=int(batch.batch_indices[idx]), include_nuisance=include_nuisance,
            )
            if self.config.zero_delta_j:
                pred = _apply_zero_delta_j(sample, pred, include_nuisance=include_nuisance)
            preds.append(pred)
            obs_logits.append(pred.observed_logits)
            if include_nuisance:
                nuis_tensors.append(pred.nuisance_logits)
            bio_by_key[(sample.sample_id, sample.gene_id)] = pred.biological_logits
        return obs_logits, nuis_tensors, bio_by_key, preds

    def _build_epoch_batches(
        self, train_dataset: Stage2Dataset, *, epoch: int, plat_map: Mapping[str, int], batch_map: Mapping[str, int]
    ) -> list[LayerBBatch]:
        if train_dataset.contrast_pairs:
            plan = build_contrast_balanced_batches(
                train_dataset.contrast_pairs, contrasts_per_batch=self.config.contrasts_per_batch, seed=self.config.seed, epoch=epoch
            )
            out_batches: list[LayerBBatch] = []
            for pair_chunk in plan.batches:
                seen_keys: set[tuple[str, str]] = set()
                chunk_samples: list[GeneLayerBSample] = []
                for pair in pair_chunk:
                    for sample in (pair.treated, pair.control):
                        key = (sample.sample_id, sample.gene_id)
                        if key not in seen_keys:
                            seen_keys.add(key)
                            chunk_samples.append(sample)
                out_batches.append(
                    collate_layer_b_batch(chunk_samples, platform_to_index=plat_map, batch_to_index=batch_map, contrast_pairs=pair_chunk)  # type: ignore[arg-type]
                )
            return out_batches

        samples = train_dataset.samples
        rng = np.random.default_rng(np.random.SeedSequence([self.config.seed & 0xFFFFFFFFFFFFFFFF, epoch & 0xFFFFFFFFFFFFFFFF]))
        perm = rng.permutation(len(samples))
        chunk_size = max(1, 2 * self.config.contrasts_per_batch)
        return [
            collate_layer_b_batch(
                [samples[int(i)] for i in perm[s : s + chunk_size]], platform_to_index=plat_map, batch_to_index=batch_map, contrast_pairs=()  # type: ignore[arg-type]
            )
            for s in range(0, len(samples), chunk_size)
        ]

    def evaluate_split(
        self, dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor], *, epoch: int = 0, include_nuisance: bool = False
    ) -> LoRAEpochMetrics:
        """Evaluate `Layer B` read NLL, contrast loss, mean JSD, and anchor-relative recovery (`include_nuisance=False` default)."""
        _require_int("epoch", epoch, min_value=0)
        _require_bool("include_nuisance", include_nuisance)
        self._validate_dataset_and_descriptors(dataset, descriptors, split_label="eval")

        start_time = time.perf_counter()
        was_training = self.model.training
        self.model.eval()
        dtype, device = self.model.site_out.weight.dtype, self.model.site_out.weight.device
        plat_map, batch_map = self._build_index_maps(dataset)
        full_batch = collate_layer_b_batch(
            dataset.samples, platform_to_index=plat_map, batch_to_index=batch_map, contrast_pairs=dataset.contrast_pairs  # type: ignore[arg-type]
        )

        try:
            with torch.no_grad():
                obs_logits, nuis_tensors, bio_by_key, preds = self._forward_layer_b_batch(
                    full_batch, descriptors, include_nuisance=include_nuisance, dtype=dtype, device=device
                )
                breakdown = self._loss_fn(
                    obs_logits, full_batch, nuisance_tensors=nuis_tensors if include_nuisance else (), biological_logits_by_sample_gene=bio_by_key
                )
                val_mean_jsd, val_norm_recovery, preds_finite = _summarize_split_jsd(dataset.samples, preds)
                val_read_nll = float(breakdown.weighted_read_nll.detach().item())
                val_contrast_loss = float(breakdown.contrast_loss.detach().item())
                val_total_loss = float(breakdown.total_loss.detach().item())
                val_effective_genes = int(breakdown.n_identifiable_genes)
        finally:
            self.model.train(was_training)

        all_finite = bool(
            preds_finite and all(math.isfinite(v) for v in (val_read_nll, val_contrast_loss, val_total_loss, val_mean_jsd, val_norm_recovery))
        )
        return LoRAEpochMetrics(
            epoch=int(epoch), train_total_loss=0.0, train_read_nll=0.0, train_contrast_loss=0.0, train_delta_j_loss=0.0,
            train_nuisance_penalty=0.0, val_total_loss=val_total_loss, val_read_nll=val_read_nll, val_contrast_loss=val_contrast_loss,
            val_mean_jsd=val_mean_jsd, val_normalized_recovery_vs_anchor=val_norm_recovery, val_effective_genes=val_effective_genes,
            val_n_contrasts=len(dataset.contrast_pairs), lora_lr=0.0, head_lr=0.0,
            elapsed_seconds=float(time.perf_counter() - start_time), all_finite=all_finite,
        )

    def _compute_batch_delta_j_loss(
        self, batch: LayerBBatch, preds: Sequence[IsoGemmaPrediction], *, dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        if self.config.zero_delta_j or self.config.delta_j_weight == 0.0:
            return torch.zeros((), dtype=dtype, device=device)
        per_sample = [compute_swap_invariant_delta_j_loss(pred.delta_j, sample) for sample, pred in zip(batch.samples, preds, strict=True)]
        return self.config.delta_j_weight * torch.stack(per_sample).mean()

    def _run_train_epoch(
        self, train_dataset: Stage2Dataset, train_descriptors: Mapping[str, PerturbationDescriptor], *, epoch: int,
        optimizer: torch.optim.Optimizer, trainable_params: list[torch.nn.Parameter], plat_map: Mapping[str, int],
        batch_map: Mapping[str, int], global_step: int, total_steps: int, dtype: torch.dtype, device: torch.device,
    ) -> tuple[float, float, float, float, float, float, float, bool, int]:
        self.model.train()
        batches = self._build_epoch_batches(train_dataset, epoch=epoch, plat_map=plat_map, batch_map=batch_map)
        total_sum = read_sum = contrast_sum = dj_sum = nuis_sum = 0.0
        sample_count, epoch_finite = 0, True
        last_lora_lr = _compute_lr(global_step, total_steps, self.config.lora_learning_rate, self.config.warmup_steps)
        last_head_lr = _compute_lr(global_step, total_steps, self.config.head_learning_rate, self.config.warmup_steps)

        accum = self.config.grad_accum_steps
        optimizer.zero_grad(set_to_none=True)
        for win_start in range(0, len(batches), accum):
            window = batches[win_start : win_start + accum]
            win_len, win_has_grad, win_finite = len(window), False, True
            for batch in window:
                obs_logits, nuis_tensors, bio_by_key, preds = self._forward_layer_b_batch(
                    batch, train_descriptors, include_nuisance=self.config.include_nuisance_in_train, dtype=dtype, device=device
                )
                breakdown = self._loss_fn(
                    obs_logits, batch, nuisance_tensors=nuis_tensors if self.config.include_nuisance_in_train else (),
                    biological_logits_by_sample_gene=bio_by_key,
                )
                dj_term = self._compute_batch_delta_j_loss(batch, preds, dtype=dtype, device=device)
                batch_total = breakdown.total_loss + dj_term
                vals = (
                    float(batch_total.detach().item()), float(breakdown.weighted_read_nll.detach().item()),
                    float(breakdown.contrast_loss.detach().item()), float(dj_term.detach().item()), float(breakdown.nuisance_penalty.detach().item()),
                )
                n_b = len(batch.samples)
                total_sum += vals[0] * n_b
                read_sum += vals[1] * n_b
                contrast_sum += vals[2] * n_b
                dj_sum += vals[3] * n_b
                nuis_sum += vals[4] * n_b
                sample_count += n_b
                if not all(math.isfinite(v) for v in vals):
                    epoch_finite = win_finite = False
                    continue
                if batch_total.requires_grad:
                    (batch_total / float(win_len)).backward()
                    win_has_grad = True

            if win_finite and win_has_grad:
                if all(bool(torch.isfinite(p.grad).all().item()) for p in trainable_params if p.grad is not None):
                    last_lora_lr = _compute_lr(global_step, total_steps, self.config.lora_learning_rate, self.config.warmup_steps)
                    last_head_lr = _compute_lr(global_step, total_steps, self.config.head_learning_rate, self.config.warmup_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = last_lora_lr if group.get("group_role") == "lora" else last_head_lr
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.config.max_grad_norm)
                    optimizer.step()
                else:
                    epoch_finite = False
            elif not win_finite:
                epoch_finite = False
            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        denom = float(max(1, sample_count))
        return (
            total_sum / denom, read_sum / denom, contrast_sum / denom, dj_sum / denom, nuis_sum / denom,
            last_lora_lr, last_head_lr, epoch_finite, global_step,
        )

    def _validate_run_id(self, run_id: str) -> str:
        clean_run_id = _require_non_empty_str("run_id", run_id)
        if self.config.checkpoint_dir is not None and (Path(clean_run_id).name != clean_run_id or clean_run_id in {".", ".."}):
            raise ValueError(f"run_id must be a safe single filename component when checkpoint_dir is set, got {run_id!r}.")
        return clean_run_id

    def _build_optimizer(self) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter], int, int, int]:
        trans_ids = {id(p) for p in self.model.trans_backbone.parameters()}
        lora_params, head_params, frozen_count = [], [], 0
        for param in self.model.parameters():
            if not param.requires_grad:
                frozen_count += int(param.numel())
            elif id(param) in trans_ids:
                lora_params.append(param)
            else:
                head_params.append(param)
        trainable_params = lora_params + head_params
        if not trainable_params:
            raise ValueError("Model has zero trainable parameters (requires_grad == True).")
        groups: list[dict[str, object]] = []
        if lora_params:
            groups.append({"params": lora_params, "lr": self.config.lora_learning_rate, "group_role": "lora"})
        if head_params:
            groups.append({"params": head_params, "lr": self.config.head_learning_rate, "group_role": "head"})
        optimizer = torch.optim.AdamW(groups, weight_decay=self.config.weight_decay)
        return optimizer, trainable_params, int(sum(p.numel() for p in lora_params)), int(sum(p.numel() for p in head_params)), frozen_count

    def _run_post_train_swap_audit(
        self, val_dataset: Stage2Dataset, train_dataset: Stage2Dataset,
        val_descriptors: Mapping[str, PerturbationDescriptor], train_descriptors: Mapping[str, PerturbationDescriptor],
    ) -> SwapEquivarianceReport | None:
        if not self.config.verify_swap_after_train:
            return None
        sample, desc = _select_swap_audit_sample(val_dataset, train_dataset, val_descriptors, train_descriptors)
        cell = _numpy_to_tensor(desc.cell_state_vector, dtype=torch.float64, device=torch.device("cpu"))
        pert = _numpy_to_tensor(desc.pert_vector, dtype=torch.float64, device=torch.device("cpu"))
        return audit_swap_equivariance(self.model, sample, cell, pert, tol=self.config.swap_tol)

    def _save_run_artifacts(
        self, *, clean_run_id: str, gpu_tier: str, best_epoch: int, best_val_total_loss: float, best_val_mean_jsd: float,
        best_val_normalized_recovery: float, target_device: torch.device, dtype_used: str, lora_param_count: int,
        head_param_count: int, frozen_param_count: int, swap_report: SwapEquivarianceReport | None,
    ) -> tuple[str | None, str | None, str | None, str | None]:
        if self.config.checkpoint_dir is None:
            return None, None, None, None
        meta: dict[str, object] = {
            "run_id": clean_run_id, "gpu_tier": gpu_tier, "best_epoch": int(best_epoch),
            "zero_delta_j": bool(self.config.zero_delta_j), "device_used": str(target_device), "dtype_used": dtype_used,
            "lora_param_count": lora_param_count, "head_param_count": head_param_count, "frozen_param_count": frozen_param_count,
        }
        val_scalars = (
            ("best_val_total_loss", best_val_total_loss),
            ("best_val_mean_jsd", best_val_mean_jsd),
            ("best_val_normalized_recovery", best_val_normalized_recovery),
        )
        for key, val in val_scalars:
            if math.isfinite(val):
                meta[key] = float(val)
        if swap_report is not None:
            meta["swap_passed"] = bool(swap_report.passed)
            if math.isfinite(swap_report.max_overall_err):
                meta["swap_max_overall_err"] = float(swap_report.max_overall_err)

        ckpt_file = Path(self.config.checkpoint_dir) / f"{clean_run_id}.pt"
        ckpt_manifest = save_stage2_checkpoint(ckpt_file, self.model, metadata=meta)
        adapter_path: str | None = None
        adapter_sha256: str | None = None
        if lora_param_count > 0:
            adapter_file = Path(self.config.checkpoint_dir) / f"{clean_run_id}.lora_adapter.pt"
            adapter_manifest = save_lora_adapter_weights(
                adapter_file, self.model, base_model_id=self.model.config.trans.model_id,
                lora_rank=self.model.config.trans.lora.rank, lora_alpha=self.model.config.trans.lora.alpha,
                target_modules=self.model.config.trans.lora.target_modules, metadata=meta, registry=self._registry,
            )
            adapter_path, adapter_sha256 = str(adapter_file), adapter_manifest.adapter_sha256
        return str(ckpt_file), ckpt_manifest.state_sha256, adapter_path, adapter_sha256

    def _run_epoch_loop(
        self, train_dataset: Stage2Dataset, val_dataset: Stage2Dataset, *,
        train_descriptors: Mapping[str, PerturbationDescriptor], val_descriptors: Mapping[str, PerturbationDescriptor],
        optimizer: torch.optim.Optimizer, trainable_params: list[torch.nn.Parameter], plat_map: Mapping[str, int],
        batch_map: Mapping[str, int], total_steps: int, target_dtype: torch.dtype, target_device: torch.device,
    ) -> tuple[list[LoRAEpochMetrics], dict[str, torch.Tensor] | None, int, float, float, float]:
        history: list[LoRAEpochMetrics] = []
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch, best_val_loss, best_val_jsd, best_val_rec = 1, math.inf, math.inf, -math.inf
        stale_epochs = global_step = 0
        last_val = self.evaluate_split(val_dataset, val_descriptors, epoch=0, include_nuisance=False) if self.config.eval_every_epochs > 1 else None

        fork_devices = [target_device] if target_device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(self.config.seed)
            for epoch in range(1, self.config.epochs + 1):
                t0 = time.perf_counter()
                tr_tot, tr_read, tr_con, tr_dj, tr_nuis, lora_lr, head_lr, tr_fin, global_step = self._run_train_epoch(
                    train_dataset, train_descriptors, epoch=epoch, optimizer=optimizer, trainable_params=trainable_params,
                    plat_map=plat_map, batch_map=batch_map, global_step=global_step, total_steps=total_steps,
                    dtype=target_dtype, device=target_device,
                )
                should_eval = (epoch % self.config.eval_every_epochs == 0) or (epoch == self.config.epochs)
                if should_eval:
                    last_val = self.evaluate_split(val_dataset, val_descriptors, epoch=epoch, include_nuisance=False)
                assert last_val is not None
                history.append(
                    LoRAEpochMetrics(
                        epoch=epoch, train_total_loss=float(tr_tot), train_read_nll=float(tr_read),
                        train_contrast_loss=float(tr_con), train_delta_j_loss=float(tr_dj), train_nuisance_penalty=float(tr_nuis),
                        val_total_loss=float(last_val.val_total_loss), val_read_nll=float(last_val.val_read_nll),
                        val_contrast_loss=float(last_val.val_contrast_loss), val_mean_jsd=float(last_val.val_mean_jsd),
                        val_normalized_recovery_vs_anchor=float(last_val.val_normalized_recovery_vs_anchor),
                        val_effective_genes=int(last_val.val_effective_genes), val_n_contrasts=int(last_val.val_n_contrasts),
                        lora_lr=float(lora_lr), head_lr=float(head_lr),
                        elapsed_seconds=float(time.perf_counter() - t0), all_finite=bool(tr_fin and last_val.all_finite),
                    )
                )
                if not should_eval:
                    continue
                if last_val.all_finite and math.isfinite(last_val.val_total_loss) and last_val.val_total_loss < best_val_loss:
                    best_val_loss = float(last_val.val_total_loss)
                    best_val_jsd = float(last_val.val_mean_jsd)
                    best_val_rec = float(last_val.val_normalized_recovery_vs_anchor)
                    best_epoch = epoch
                    best_state = {k: v.detach().to(device="cpu").clone() for k, v in self.model.state_dict().items()}
                    stale_epochs = 0
                else:
                    stale_epochs += 1
                if stale_epochs >= self.config.early_stop_patience:
                    break
        return history, best_state, best_epoch, best_val_loss, best_val_jsd, best_val_rec

    def fit(
        self, train_dataset: Stage2Dataset, val_dataset: Stage2Dataset, *,
        train_descriptors: Mapping[str, PerturbationDescriptor], val_descriptors: Mapping[str, PerturbationDescriptor],
        run_id: str = "lora_stage2c_run", gpu_tier: str = "CPU",
    ) -> EndToEndLoRARunReport:
        """Train `self.model` with contrast-balanced RBP batching, `Delta J` supervision, `val`-only selection, and swap audit."""
        clean_run_id = self._validate_run_id(run_id)
        clean_gpu_tier = _require_non_empty_str("gpu_tier", gpu_tier).strip()
        self._validate_dataset_and_descriptors(train_dataset, train_descriptors, split_label="train")
        self._validate_dataset_and_descriptors(val_dataset, val_descriptors, split_label="val")
        train_rbps, val_rbps = self._audit_multi_axis_train_val(train_dataset, val_dataset)

        _apply_last_n_layers_freeze(self.model, self.config.lora_last_n_layers)
        if self.config.gradient_checkpointing:
            hf_model = getattr(self.model.trans_backbone, "_hf_model", None)
            if hf_model is not None and hasattr(hf_model, "gradient_checkpointing_enable"):
                try:
                    hf_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                except TypeError:
                    hf_model.gradient_checkpointing_enable()
                if hasattr(hf_model, "enable_input_require_grads"):
                    hf_model.enable_input_require_grads()

        target_device, target_dtype, dtype_used = _resolve_device_and_dtype(self.config.device, self.config.dtype)
        self.model.to(device=target_device, dtype=target_dtype)
        optimizer, trainable_params, lora_count, head_count, frozen_count = self._build_optimizer()
        plat_map, batch_map = self._build_index_maps(train_dataset)
        probe_batches = self._build_epoch_batches(train_dataset, epoch=1, plat_map=plat_map, batch_map=batch_map)
        total_steps = max(1, self.config.epochs * max(1, math.ceil(len(probe_batches) / self.config.grad_accum_steps)))

        history, best_state, best_epoch, best_val_loss, best_val_jsd, best_val_rec = self._run_epoch_loop(
            train_dataset, val_dataset, train_descriptors=train_descriptors, val_descriptors=val_descriptors,
            optimizer=optimizer, trainable_params=trainable_params, plat_map=plat_map, batch_map=batch_map,
            total_steps=total_steps, target_dtype=target_dtype, target_device=target_device,
        )
        if best_state is not None:
            self.model.load_state_dict({k: v.to(device=target_device, dtype=v.dtype) for k, v in best_state.items()}, strict=True)
        else:
            last = history[-1]
            best_epoch, best_val_loss, best_val_jsd, best_val_rec = last.epoch, last.val_total_loss, last.val_mean_jsd, last.val_normalized_recovery_vs_anchor

        self.model.eval()
        swap_report = self._run_post_train_swap_audit(val_dataset, train_dataset, val_descriptors, train_descriptors)
        ckpt_path, ckpt_sha, adapter_path, adapter_sha = self._save_run_artifacts(
            clean_run_id=clean_run_id, gpu_tier=clean_gpu_tier, best_epoch=best_epoch,
            best_val_total_loss=best_val_loss, best_val_mean_jsd=best_val_jsd, best_val_normalized_recovery=best_val_rec,
            target_device=target_device, dtype_used=dtype_used, lora_param_count=lora_count,
            head_param_count=head_count, frozen_param_count=frozen_count, swap_report=swap_report,
        )
        return EndToEndLoRARunReport(
            run_id=clean_run_id, config=self.config, model_config=self.model.config, gpu_tier=clean_gpu_tier,
            train_contrast_count=len(train_dataset.contrast_pairs), train_rbp_count=len(train_rbps),
            val_contrast_count=len(val_dataset.contrast_pairs), val_rbp_count=len(val_rbps), history=tuple(history),
            best_epoch=int(best_epoch), best_val_total_loss=float(best_val_loss), best_val_mean_jsd=float(best_val_jsd),
            best_val_normalized_recovery=float(best_val_rec), checkpoint_path=ckpt_path, checkpoint_sha256=ckpt_sha,
            adapter_path=adapter_path, adapter_sha256=adapter_sha, swap_report=swap_report, lora_param_count=lora_count,
            head_param_count=head_count, frozen_param_count=frozen_count, device_used=str(target_device), dtype_used=dtype_used,
        )
