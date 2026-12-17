"""Multi-epoch `IsoGemma-CisTrans` training, `val`-only selection, and post-train audits (`M14-T2`, `D037`/`D038`/`D040`/`D041`).

Implements:
  - `Stage2TrainConfig`, `EpochMetrics`, `ValCandidateResult`, `Stage2TrainRunReport`.
  - `Stage2Trainer`: `D037`-audited multi-epoch trainer optimizing strictly trainable parameters
    (`requires_grad == True`, preserving frozen base backbone weights), supporting gradient
    accumulation, cosine LR with linear warmup, gradient norm clipping, deterministic contrast-aware
    epoch shuffling, early stopping, `J = 0` marginal ablation mode (`zero_delta_j=True`),
    strictly `include_nuisance=False` validation evaluation (`D040`), best-validation weight
    restoration, atomic `weights_only=True` SHA-256 checkpointing, and post-training `CPU float64`
    `< 1e-12` swap-equivariance verification.
  - `select_best_val_checkpoint`: deterministic `val`-only model selection enforcing finiteness and
    `swap_report.passed is True`.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage2.data import (
    GeneLayerBSample,
    LayerBBatch,
    Stage2Dataset,
    WithinPlatformContrastPair,
    collate_layer_b_batch,
)
from read2iso.stage2.guards import Stage2SplitGuard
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

if TYPE_CHECKING:
    from read2iso.stage2.features import PerturbationDescriptor

TrainDType = Literal["float64", "float32", "bfloat16"]

_VALID_DTYPES: dict[str, torch.dtype] = {
    "float64": torch.float64,
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
}
_MIN_LR_RATIO: float = 0.01

__all__ = [
    "EpochMetrics",
    "Stage2TrainConfig",
    "Stage2TrainRunReport",
    "Stage2Trainer",
    "TrainDType",
    "ValCandidateResult",
    "select_best_val_checkpoint",
]


# ---------------------------------------------------------------------------
# Private validation & numerical helpers
# ---------------------------------------------------------------------------


def _require_int(name: str, value: object, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}.")
    return out


def _require_float(
    name: str,
    value: object,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {value!r}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if min_exclusive and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}.")
        if not min_exclusive and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}.")
    return out


def _require_bool(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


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
        target_dtype = torch.float32
        dtype_used = "float32"
    return target_device, target_dtype, dtype_used


def _empirical_read_posterior(likelihoods: ReadLikelihoods) -> np.ndarray:
    """Compute subnormal-safe float64 empirical isoform distribution from canonical CSR `ReadLikelihoods`."""
    k_total = likelihoods.n_isoforms
    a_csr = likelihoods.a
    n_reads = a_csr.shape[0]
    if n_reads == 0 or a_csr.nnz == 0:
        return np.full((k_total,), 1.0 / float(k_total), dtype=np.float64)

    row_nnz = np.diff(a_csr.indptr)
    row_starts = a_csr.indptr[:-1]
    row_max = np.maximum.reduceat(a_csr.data, row_starts)
    log_row_max = np.log(row_max)
    log_row_max_rep = np.repeat(log_row_max, row_nnz)

    scaled = np.zeros(a_csr.data.shape, dtype=np.float64)
    pos_mask = a_csr.data > 0.0
    scaled[pos_mask] = np.exp(np.log(a_csr.data[pos_mask]) - log_row_max_rep[pos_mask])

    row_sums = np.add.reduceat(scaled, row_starts)
    frac = scaled / np.repeat(row_sums, row_nnz)
    counts = np.bincount(a_csr.indices, weights=frac, minlength=k_total).astype(np.float64, copy=False)
    total = float(np.sum(counts))
    if not math.isfinite(total) or total <= 0.0:
        return np.full((k_total,), 1.0 / float(k_total), dtype=np.float64)
    return counts / total


def _jsd_float64(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon divergence (nats) in float64 with safe handling of boundary zeros."""
    p_arr = np.asarray(p, dtype=np.float64)
    q_arr = np.asarray(q, dtype=np.float64)
    if p_arr.shape != q_arr.shape or p_arr.ndim != 1 or p_arr.size == 0:
        raise ValueError(f"JSD inputs must be non-empty 1-D arrays of equal shape, got {p_arr.shape} and {q_arr.shape}.")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        return float("nan")
    p_clip = np.maximum(p_arr, 0.0)
    q_clip = np.maximum(q_arr, 0.0)
    p_sum = float(np.sum(p_clip))
    q_sum = float(np.sum(q_clip))
    if p_sum <= 0.0 or q_sum <= 0.0:
        return float("nan")
    p_norm = p_clip / p_sum
    q_norm = q_clip / q_sum
    m = 0.5 * (p_norm + q_norm)

    kl_pm = 0.0
    p_pos = p_norm > 0.0
    if np.any(p_pos):
        kl_pm = float(np.sum(p_norm[p_pos] * (np.log(p_norm[p_pos]) - np.log(m[p_pos]))))
    kl_qm = 0.0
    q_pos = q_norm > 0.0
    if np.any(q_pos):
        kl_qm = float(np.sum(q_norm[q_pos] * (np.log(q_norm[q_pos]) - np.log(m[q_pos]))))

    jsd = 0.5 * (kl_pm + kl_qm)
    if not math.isfinite(jsd):
        return float("nan")
    return max(0.0, jsd)


def _apply_zero_delta_j(
    sample: GeneLayerBSample,
    pred: IsoGemmaPrediction,
    *,
    include_nuisance: bool,
) -> IsoGemmaPrediction:
    """Recompute exact `J = 0` marginal logits from `pred` without mutating model weights or architecture."""
    dtype = pred.biological_logits.dtype
    device = pred.biological_logits.device
    anchor_t = _numpy_to_tensor(sample.anchor_logits, dtype=dtype, device=device)

    known_delta = pred.delta_eta_iso
    if int(sample.b_tilde.shape[1]) > 0:
        b_tilde_t = _numpy_to_tensor(sample.b_tilde, dtype=dtype, device=device)
        known_delta = known_delta + torch.matmul(b_tilde_t, pred.delta_h_tilde)

    if pred.delta_eta_unk is not None:
        total_delta = torch.cat([known_delta, pred.delta_eta_unk.reshape(1)], dim=0)
    else:
        total_delta = known_delta

    bio_logits = anchor_t + total_delta
    pi_bio = torch.softmax(bio_logits, dim=-1)
    nuisance = pred.nuisance_logits
    obs_logits = bio_logits + nuisance if include_nuisance else bio_logits
    pi_obs = torch.softmax(obs_logits, dim=-1) if include_nuisance else pi_bio

    return IsoGemmaPrediction(
        delta_h_tilde=pred.delta_h_tilde,
        delta_j=torch.zeros_like(pred.delta_j),
        delta_eta_iso=pred.delta_eta_iso,
        delta_eta_unk=pred.delta_eta_unk,
        nuisance_logits=nuisance,
        biological_logits=bio_logits,
        observed_logits=obs_logits,
        pi_biological=pi_bio,
        pi_observed=pi_obs,
        z_trans=pred.z_trans,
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


def _group_contrast_components(
    samples: Sequence[GeneLayerBSample],
    contrast_pairs: Sequence[WithinPlatformContrastPair],
) -> list[list[int]]:
    """Group sample indices into contrast-connected components so paired endpoints stay together."""
    n_samples = len(samples)
    key_to_idx: dict[tuple[str, str], int] = {
        (s.sample_id, s.gene_id): idx for idx, s in enumerate(samples)
    }
    parent = list(range(n_samples))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for pair in contrast_pairs:
        idx_t = key_to_idx.get((pair.treated.sample_id, pair.treated.gene_id))
        idx_c = key_to_idx.get((pair.control.sample_id, pair.control.gene_id))
        if idx_t is not None and idx_c is not None:
            ra, rb = _find(idx_t), _find(idx_c)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)

    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n_samples):
        comp_map[_find(idx)].append(idx)
    return [comp_map[root] for root in sorted(comp_map)]


def _pack_components_into_batches(
    components: Sequence[list[int]],
    perm: np.ndarray,
    batch_size: int,
) -> list[list[int]]:
    """Greedily pack permuted index components into batches targeting `batch_size`."""
    batches: list[list[int]] = []
    current: list[int] = []
    for comp_pos in perm:
        comp = components[int(comp_pos)]
        if current and len(current) + len(comp) > batch_size:
            batches.append(current)
            current = []
        current.extend(comp)
        if len(current) >= batch_size:
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def _build_contrast_aware_batches(
    dataset: Stage2Dataset,
    *,
    batch_size: int,
    seed: int,
    epoch: int,
    platform_to_index: Mapping[str, int],
    batch_to_index: Mapping[str, int],
) -> list[LayerBBatch]:
    """Deterministically shuffle samples into mini-batches while keeping contrast pairs co-located."""
    samples = dataset.samples
    components = _group_contrast_components(samples, dataset.contrast_pairs)
    rng = np.random.default_rng(int(seed) + int(epoch) * 1_000_003)
    batches_indices = _pack_components_into_batches(components, rng.permutation(len(components)), batch_size)

    out_batches: list[LayerBBatch] = []
    for idx_chunk in batches_indices:
        chunk_samples = [samples[i] for i in idx_chunk]
        chunk_keys = {(s.sample_id, s.gene_id) for s in chunk_samples}
        chunk_pairs: list[WithinPlatformContrastPair] = [
            pair
            for pair in dataset.contrast_pairs
            if (pair.treated.sample_id, pair.treated.gene_id) in chunk_keys
            and (pair.control.sample_id, pair.control.gene_id) in chunk_keys
        ]
        out_batches.append(
            collate_layer_b_batch(
                chunk_samples,
                platform_to_index=platform_to_index,  # type: ignore[arg-type]
                batch_to_index=batch_to_index,
                contrast_pairs=chunk_pairs,
            )
        )
    return out_batches


def _select_swap_audit_sample(
    val_dataset: Stage2Dataset,
    train_dataset: Stage2Dataset,
    val_descriptors: Mapping[str, PerturbationDescriptor],
    train_descriptors: Mapping[str, PerturbationDescriptor],
) -> tuple[GeneLayerBSample, PerturbationDescriptor]:
    """Select the richest available multi-site sample for post-train `CPU float64` swap equivariance audit."""
    pools: tuple[tuple[Sequence[GeneLayerBSample], Mapping[str, PerturbationDescriptor]], ...] = (
        (val_dataset.samples, val_descriptors),
        (train_dataset.samples, train_descriptors),
    )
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


def _extract_descriptor_tensors(
    descriptor: PerturbationDescriptor,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cell_t = _numpy_to_tensor(descriptor.cell_state_vector, dtype=dtype, device=device)
    pert_t = _numpy_to_tensor(descriptor.pert_vector, dtype=dtype, device=device)
    ctrl_t = _numpy_to_tensor(descriptor.control_pert_vector, dtype=dtype, device=device)
    return cell_t, pert_t, ctrl_t


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Stage2TrainConfig:
    """Hyperparameters and runtime controls for multi-epoch `IsoGemma-CisTrans` training.

    Invariants:
        - `epochs >= 1`, `batch_size >= 1`, `grad_accum_steps >= 1`.
        - `learning_rate > 0.0`, `weight_decay >= 0.0`, `warmup_steps >= 0`, `max_grad_norm > 0.0`.
        - `eval_every_epochs >= 1`, `early_stop_patience >= 1`.
        - `swap_tol > 0.0` (default `1e-12`).
    """

    epochs: int = 10
    batch_size: int = 16
    grad_accum_steps: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 0
    max_grad_norm: float = 1.0
    loss_config: LayerBLossConfig = field(default_factory=LayerBLossConfig)
    device: str = "cpu"
    dtype: TrainDType = "float64"
    seed: int = 0
    eval_every_epochs: int = 1
    early_stop_patience: int = 5
    include_nuisance_in_train: bool = True
    zero_delta_j: bool = False
    checkpoint_dir: str | None = None
    verify_swap_after_train: bool = True
    swap_tol: float = SWAP_EQUIVARIANCE_TOL

    def __post_init__(self) -> None:
        epochs = _require_int("epochs", self.epochs, min_value=1)
        batch_size = _require_int("batch_size", self.batch_size, min_value=1)
        grad_accum = _require_int("grad_accum_steps", self.grad_accum_steps, min_value=1)
        lr = _require_float("learning_rate", self.learning_rate, min_value=0.0, min_exclusive=True)
        wd = _require_float("weight_decay", self.weight_decay, min_value=0.0)
        warmup = _require_int("warmup_steps", self.warmup_steps, min_value=0)
        max_gn = _require_float("max_grad_norm", self.max_grad_norm, min_value=0.0, min_exclusive=True)
        if not isinstance(self.loss_config, LayerBLossConfig):
            raise TypeError(f"loss_config must be LayerBLossConfig, got {type(self.loss_config).__name__}.")
        device_str = _require_non_empty_str("device", self.device)
        if device_str != "auto":
            try:
                torch.device(device_str)
            except (RuntimeError, ValueError) as exc:
                raise ValueError(f"Invalid device specification {device_str!r}: {exc}") from exc
        if not isinstance(self.dtype, str) or self.dtype not in _VALID_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_VALID_DTYPES)}, got {self.dtype!r}.")
        seed = _require_int("seed", self.seed)
        eval_every = _require_int("eval_every_epochs", self.eval_every_epochs, min_value=1)
        patience = _require_int("early_stop_patience", self.early_stop_patience, min_value=1)
        inc_nuis = _require_bool("include_nuisance_in_train", self.include_nuisance_in_train)
        zero_j = _require_bool("zero_delta_j", self.zero_delta_j)
        verify_swap = _require_bool("verify_swap_after_train", self.verify_swap_after_train)
        swap_tol = _require_float("swap_tol", self.swap_tol, min_value=0.0, min_exclusive=True)

        ckpt_dir: str | None = None
        if self.checkpoint_dir is not None:
            raw_dir = str(self.checkpoint_dir) if isinstance(self.checkpoint_dir, Path) else self.checkpoint_dir
            ckpt_dir = _require_non_empty_str("checkpoint_dir", raw_dir)

        object.__setattr__(self, "epochs", epochs)
        object.__setattr__(self, "batch_size", batch_size)
        object.__setattr__(self, "grad_accum_steps", grad_accum)
        object.__setattr__(self, "learning_rate", lr)
        object.__setattr__(self, "weight_decay", wd)
        object.__setattr__(self, "warmup_steps", warmup)
        object.__setattr__(self, "max_grad_norm", max_gn)
        object.__setattr__(self, "device", device_str)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "eval_every_epochs", eval_every)
        object.__setattr__(self, "early_stop_patience", patience)
        object.__setattr__(self, "include_nuisance_in_train", inc_nuis)
        object.__setattr__(self, "zero_delta_j", zero_j)
        object.__setattr__(self, "checkpoint_dir", ckpt_dir)
        object.__setattr__(self, "verify_swap_after_train", verify_swap)
        object.__setattr__(self, "swap_tol", swap_tol)


@dataclass(frozen=True)
class EpochMetrics:
    """Per-epoch training and `val`-split biological evaluation metrics (`include_nuisance=False`)."""

    epoch: int
    train_total_loss: float
    train_read_nll: float
    train_contrast_loss: float
    train_nuisance_penalty: float
    val_read_nll: float
    val_contrast_loss: float
    val_total_loss: float
    val_mean_jsd: float
    val_effective_genes: int
    lr: float
    elapsed_seconds: float
    all_finite: bool


@dataclass(frozen=True)
class ValCandidateResult:
    """Validation-only model-selection candidate record (`test` strictly untouched)."""

    candidate_id: str
    config: Stage2TrainConfig
    model_config: IsoGemmaCisTransConfig
    best_epoch: int
    best_val_total_loss: float
    best_val_read_nll: float
    best_val_mean_jsd: float
    checkpoint_path: str
    checkpoint_sha256: str
    swap_report: SwapEquivarianceReport


@dataclass(frozen=True)
class Stage2TrainRunReport:
    """Complete auditable summary of one `Stage2Trainer.fit` run."""

    run_id: str
    config: Stage2TrainConfig
    model_config: IsoGemmaCisTransConfig
    train_sample_count: int
    train_contrast_count: int
    val_sample_count: int
    val_contrast_count: int
    history: tuple[EpochMetrics, ...]
    best_epoch: int
    best_val_total_loss: float
    best_val_read_nll: float
    best_val_mean_jsd: float
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    swap_report: SwapEquivarianceReport | None
    trainable_param_count: int
    frozen_param_count: int
    device_used: str
    dtype_used: str


# ---------------------------------------------------------------------------
# Stage 2-B Trainer
# ---------------------------------------------------------------------------


class Stage2Trainer:
    """Multi-epoch `Stage 2-B` trainer for `IsoGemmaCisTrans` and its `J = 0` marginal ablation.

    Guarantees:
        - Audits both `train_dataset` and `val_dataset` against `split_guard` when supplied
          (rejecting any `D037`-locked gene or empty split).
        - Optimizes strictly trainable parameters (`requires_grad == True`, preserving frozen
          base backbone weights).
        - Evaluates `val_dataset` strictly with `include_nuisance=False` (`D040`).
        - Restores the best `val_total_loss` state at completion, saves atomic `weights_only=True`
          SHA-256 checkpoint when `checkpoint_dir` is set, and audits `< 1e-12` swap equivariance
          in `CPU float64` when `verify_swap_after_train=True`.
    """

    model: IsoGemmaCisTrans
    config: Stage2TrainConfig
    split_guard: Stage2SplitGuard | None

    def __init__(
        self,
        model: IsoGemmaCisTrans,
        config: Stage2TrainConfig | None = None,
        *,
        split_guard: Stage2SplitGuard | None = None,
    ) -> None:
        if not isinstance(model, IsoGemmaCisTrans):
            raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
        cfg = config if config is not None else Stage2TrainConfig()
        if not isinstance(cfg, Stage2TrainConfig):
            raise TypeError(f"config must be Stage2TrainConfig, got {type(cfg).__name__}.")
        if split_guard is not None and not isinstance(split_guard, Stage2SplitGuard):
            raise TypeError(f"split_guard must be Stage2SplitGuard or None, got {type(split_guard).__name__}.")

        self.model = model
        self.config = cfg
        self.split_guard = split_guard
        self._loss_fn = LayerBIdentifiabilityLoss(cfg.loss_config)

    def _validate_dataset_and_descriptors(
        self,
        dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        split_label: str,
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
                raise ValueError(
                    f"D037 gene leakage detected in {split_label}_dataset: {leaked[:10]}"
                )
        for sample in dataset.samples:
            if sample.sample_id not in descriptors:
                raise KeyError(
                    f"Missing PerturbationDescriptor for sample_id={sample.sample_id!r} in {split_label}_descriptors."
                )

    def _build_index_maps(self, dataset: Stage2Dataset) -> tuple[dict[str, int], dict[str, int]]:
        n_plat = self.model.config.nuisance.n_platforms
        n_batch = self.model.config.nuisance.n_batches
        plat_map = {str(p): idx % n_plat for idx, p in enumerate(dataset.platform_vocab())}
        batch_map = {b: idx % n_batch for idx, b in enumerate(dataset.batch_vocab())}
        return plat_map, batch_map

    def _forward_layer_b_batch(
        self,
        batch: LayerBBatch,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        include_nuisance: bool,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[tuple[str, str], torch.Tensor], list[IsoGemmaPrediction]]:
        obs_logits: list[torch.Tensor] = []
        nuis_tensors: list[torch.Tensor] = []
        bio_by_key: dict[tuple[str, str], torch.Tensor] = {}
        preds: list[IsoGemmaPrediction] = []

        for idx, sample in enumerate(batch.samples):
            desc = descriptors[sample.sample_id]
            cell_t, pert_t, ctrl_t = _extract_descriptor_tensors(desc, dtype=dtype, device=device)
            pred = self.model.forward_gene(
                sample,
                cell_t,
                pert_t,
                control_pert_embedding=ctrl_t,
                platform_idx=int(batch.platform_indices[idx]),
                batch_idx=int(batch.batch_indices[idx]),
                include_nuisance=include_nuisance,
            )
            if self.config.zero_delta_j:
                pred = _apply_zero_delta_j(sample, pred, include_nuisance=include_nuisance)

            preds.append(pred)
            obs_logits.append(pred.observed_logits)
            if include_nuisance:
                nuis_tensors.append(pred.nuisance_logits)
            bio_by_key[(sample.sample_id, sample.gene_id)] = pred.biological_logits

        return obs_logits, nuis_tensors, bio_by_key, preds

    def evaluate_split(
        self,
        dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        epoch: int = 0,
        include_nuisance: bool = False,
    ) -> EpochMetrics:
        """Compute `Layer B` read NLL, contrast loss, and mean JSD on `dataset` (`include_nuisance=False` default)."""
        _require_int("epoch", epoch, min_value=0)
        _require_bool("include_nuisance", include_nuisance)
        self._validate_dataset_and_descriptors(dataset, descriptors, split_label="eval")

        start_time = time.perf_counter()
        was_training = self.model.training
        self.model.eval()
        dtype = self.model.site_out.weight.dtype
        device = self.model.site_out.weight.device

        plat_map, batch_map = self._build_index_maps(dataset)
        full_batch = collate_layer_b_batch(
            dataset.samples,
            platform_to_index=plat_map,  # type: ignore[arg-type]
            batch_to_index=batch_map,
            contrast_pairs=dataset.contrast_pairs,
        )

        try:
            with torch.no_grad():
                obs_logits, nuis_tensors, bio_by_key, preds = self._forward_layer_b_batch(
                    full_batch,
                    descriptors,
                    include_nuisance=include_nuisance,
                    dtype=dtype,
                    device=device,
                )
                breakdown = self._loss_fn(
                    obs_logits,
                    full_batch,
                    nuisance_tensors=nuis_tensors if include_nuisance else (),
                    biological_logits_by_sample_gene=bio_by_key,
                )

                jsd_weighted_sum = 0.0
                jsd_weight_total = 0.0
                jsd_unweighted_sum = 0.0
                preds_all_finite = True

                for sample, pred in zip(dataset.samples, preds, strict=True):
                    pi_bio_np = pred.pi_biological.detach().to(device="cpu", dtype=torch.float64).numpy()
                    bio_logits_np = pred.biological_logits.detach().to(device="cpu", dtype=torch.float64).numpy()
                    if not (np.all(np.isfinite(pi_bio_np)) and np.all(np.isfinite(bio_logits_np))):
                        preds_all_finite = False
                    emp_p = _empirical_read_posterior(sample.likelihoods)
                    sample_jsd = _jsd_float64(emp_p, pi_bio_np)
                    if not math.isfinite(sample_jsd):
                        preds_all_finite = False
                    jsd_unweighted_sum += sample_jsd
                    w = float(sample.identifiability_weight)
                    if w > 0.0:
                        jsd_weighted_sum += w * sample_jsd
                        jsd_weight_total += w

                if jsd_weight_total > 0.0:
                    val_mean_jsd = jsd_weighted_sum / jsd_weight_total
                else:
                    val_mean_jsd = jsd_unweighted_sum / float(len(dataset.samples))

                val_read_nll = float(breakdown.weighted_read_nll.detach().item())
                val_contrast_loss = float(breakdown.contrast_loss.detach().item())
                val_total_loss = float(breakdown.total_loss.detach().item())
                val_effective_genes = int(breakdown.n_identifiable_genes)
        finally:
            self.model.train(was_training)

        all_finite = bool(
            preds_all_finite
            and math.isfinite(val_read_nll)
            and math.isfinite(val_contrast_loss)
            and math.isfinite(val_total_loss)
            and math.isfinite(val_mean_jsd)
        )
        elapsed = time.perf_counter() - start_time
        return EpochMetrics(
            epoch=int(epoch),
            train_total_loss=0.0,
            train_read_nll=0.0,
            train_contrast_loss=0.0,
            train_nuisance_penalty=0.0,
            val_read_nll=val_read_nll,
            val_contrast_loss=val_contrast_loss,
            val_total_loss=val_total_loss,
            val_mean_jsd=val_mean_jsd,
            val_effective_genes=val_effective_genes,
            lr=0.0,
            elapsed_seconds=float(elapsed),
            all_finite=all_finite,
        )

    def _run_train_epoch(
        self,
        train_dataset: Stage2Dataset,
        train_descriptors: Mapping[str, PerturbationDescriptor],
        *,
        epoch: int,
        optimizer: torch.optim.Optimizer,
        trainable_params: list[torch.nn.Parameter],
        plat_map: Mapping[str, int],
        batch_map: Mapping[str, int],
        global_step: int,
        total_steps: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[float, float, float, float, float, bool, int]:
        self.model.train()
        batches = _build_contrast_aware_batches(
            train_dataset,
            batch_size=self.config.batch_size,
            seed=self.config.seed,
            epoch=epoch,
            platform_to_index=plat_map,
            batch_to_index=batch_map,
        )

        total_loss_sum = 0.0
        read_nll_sum = 0.0
        contrast_sum = 0.0
        nuisance_sum = 0.0
        sample_count = 0
        epoch_all_finite = True
        last_lr = _compute_lr(global_step, total_steps, self.config.learning_rate, self.config.warmup_steps)

        accum = self.config.grad_accum_steps
        optimizer.zero_grad(set_to_none=True)

        for win_start in range(0, len(batches), accum):
            window = batches[win_start : win_start + accum]
            win_len = len(window)
            window_has_grad = False
            window_finite = True

            for batch in window:
                obs_logits, nuis_tensors, bio_by_key, _ = self._forward_layer_b_batch(
                    batch,
                    train_descriptors,
                    include_nuisance=self.config.include_nuisance_in_train,
                    dtype=dtype,
                    device=device,
                )
                breakdown = self._loss_fn(
                    obs_logits,
                    batch,
                    nuisance_tensors=nuis_tensors if self.config.include_nuisance_in_train else (),
                    biological_logits_by_sample_gene=bio_by_key,
                )

                b_total = float(breakdown.total_loss.detach().item())
                b_read = float(breakdown.weighted_read_nll.detach().item())
                b_contrast = float(breakdown.contrast_loss.detach().item())
                b_nuis = float(breakdown.nuisance_penalty.detach().item())
                n_b = len(batch.samples)

                total_loss_sum += b_total * n_b
                read_nll_sum += b_read * n_b
                contrast_sum += b_contrast * n_b
                nuisance_sum += b_nuis * n_b
                sample_count += n_b

                if not (
                    math.isfinite(b_total)
                    and math.isfinite(b_read)
                    and math.isfinite(b_contrast)
                    and math.isfinite(b_nuis)
                ):
                    epoch_all_finite = False
                    window_finite = False
                    continue

                if breakdown.total_loss.requires_grad:
                    scaled_loss = breakdown.total_loss / float(win_len)
                    scaled_loss.backward()
                    window_has_grad = True

            if window_finite and window_has_grad:
                grads_finite = all(
                    bool(torch.isfinite(p.grad).all().item())
                    for p in trainable_params
                    if p.grad is not None
                )
                if grads_finite:
                    cur_lr = _compute_lr(global_step, total_steps, self.config.learning_rate, self.config.warmup_steps)
                    for group in optimizer.param_groups:
                        group["lr"] = cur_lr
                    last_lr = cur_lr
                    torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=self.config.max_grad_norm)
                    optimizer.step()
                else:
                    epoch_all_finite = False
            elif not window_finite:
                epoch_all_finite = False

            optimizer.zero_grad(set_to_none=True)
            global_step += 1

        denom = float(max(1, sample_count))
        return (
            total_loss_sum / denom,
            read_nll_sum / denom,
            contrast_sum / denom,
            nuisance_sum / denom,
            last_lr,
            epoch_all_finite,
            global_step,
        )

    def _run_post_train_swap_audit(
        self,
        val_dataset: Stage2Dataset,
        train_dataset: Stage2Dataset,
        val_descriptors: Mapping[str, PerturbationDescriptor],
        train_descriptors: Mapping[str, PerturbationDescriptor],
    ) -> SwapEquivarianceReport | None:
        if not self.config.verify_swap_after_train:
            return None
        audit_sample, audit_desc = _select_swap_audit_sample(
            val_dataset,
            train_dataset,
            val_descriptors,
            train_descriptors,
        )
        audit_cell = _numpy_to_tensor(audit_desc.cell_state_vector, dtype=torch.float64, device=torch.device("cpu"))
        audit_pert = _numpy_to_tensor(audit_desc.pert_vector, dtype=torch.float64, device=torch.device("cpu"))
        return audit_swap_equivariance(
            self.model,
            audit_sample,
            audit_cell,
            audit_pert,
            tol=self.config.swap_tol,
        )

    def _save_run_checkpoint(
        self,
        *,
        clean_run_id: str,
        best_epoch: int,
        best_val_total_loss: float,
        best_val_read_nll: float,
        best_val_mean_jsd: float,
        target_device: torch.device,
        dtype_used: str,
        trainable_param_count: int,
        frozen_param_count: int,
        swap_report: SwapEquivarianceReport | None,
    ) -> tuple[str | None, str | None]:
        if self.config.checkpoint_dir is None:
            return None, None
        ckpt_file = Path(self.config.checkpoint_dir) / f"{clean_run_id}.pt"
        ckpt_meta: dict[str, object] = {
            "run_id": clean_run_id,
            "best_epoch": int(best_epoch),
            "zero_delta_j": bool(self.config.zero_delta_j),
            "device_used": str(target_device),
            "dtype_used": dtype_used,
            "trainable_param_count": trainable_param_count,
            "frozen_param_count": frozen_param_count,
        }
        for key, val in (
            ("best_val_total_loss", best_val_total_loss),
            ("best_val_read_nll", best_val_read_nll),
            ("best_val_mean_jsd", best_val_mean_jsd),
        ):
            if math.isfinite(val):
                ckpt_meta[key] = float(val)
        if swap_report is not None:
            ckpt_meta["swap_passed"] = bool(swap_report.passed)
            if math.isfinite(swap_report.max_overall_err):
                ckpt_meta["swap_max_overall_err"] = float(swap_report.max_overall_err)

        manifest = save_stage2_checkpoint(ckpt_file, self.model, metadata=ckpt_meta)
        return str(ckpt_file), manifest.state_sha256

    def _estimate_total_steps(
        self,
        train_dataset: Stage2Dataset,
        plat_map: Mapping[str, int],
        batch_map: Mapping[str, int],
    ) -> int:
        probe_batches = _build_contrast_aware_batches(
            train_dataset,
            batch_size=self.config.batch_size,
            seed=self.config.seed,
            epoch=1,
            platform_to_index=plat_map,
            batch_to_index=batch_map,
        )
        steps_per_epoch = max(1, math.ceil(len(probe_batches) / self.config.grad_accum_steps))
        return max(1, self.config.epochs * steps_per_epoch)

    def _validate_run_id(self, run_id: str) -> str:
        clean_run_id = _require_non_empty_str("run_id", run_id)
        if self.config.checkpoint_dir is not None and (
            Path(clean_run_id).name != clean_run_id or clean_run_id in {".", ".."}
        ):
            raise ValueError(
                f"run_id must be a safe single filename component when checkpoint_dir is set, got {run_id!r}."
            )
        return clean_run_id

    def _run_epoch_loop(
        self,
        train_dataset: Stage2Dataset,
        val_dataset: Stage2Dataset,
        *,
        train_descriptors: Mapping[str, PerturbationDescriptor],
        val_descriptors: Mapping[str, PerturbationDescriptor],
        optimizer: torch.optim.Optimizer,
        trainable_params: list[torch.nn.Parameter],
        plat_map: Mapping[str, int],
        batch_map: Mapping[str, int],
        total_steps: int,
        target_dtype: torch.dtype,
        target_device: torch.device,
    ) -> tuple[
        list[EpochMetrics],
        dict[str, torch.Tensor] | None,
        int,
        float,
        float,
        float,
    ]:
        history: list[EpochMetrics] = []
        best_state_dict: dict[str, torch.Tensor] | None = None
        best_epoch = 1
        best_val_total_loss = math.inf
        best_val_read_nll = math.inf
        best_val_mean_jsd = math.inf
        epochs_without_improvement = 0
        global_step = 0

        last_val_metrics: EpochMetrics | None = (
            self.evaluate_split(val_dataset, val_descriptors, epoch=0, include_nuisance=False)
            if self.config.eval_every_epochs > 1
            else None
        )

        fork_devices = [target_device] if target_device.type == "cuda" else []
        with torch.random.fork_rng(devices=fork_devices):
            torch.manual_seed(self.config.seed)
            for epoch in range(1, self.config.epochs + 1):
                epoch_start = time.perf_counter()
                train_total, train_read, train_contrast, train_nuis, epoch_lr, train_finite, global_step = (
                    self._run_train_epoch(
                        train_dataset,
                        train_descriptors,
                        epoch=epoch,
                        optimizer=optimizer,
                        trainable_params=trainable_params,
                        plat_map=plat_map,
                        batch_map=batch_map,
                        global_step=global_step,
                        total_steps=total_steps,
                        dtype=target_dtype,
                        device=target_device,
                    )
                )

                should_eval = (epoch % self.config.eval_every_epochs == 0) or (epoch == self.config.epochs)
                if should_eval:
                    last_val_metrics = self.evaluate_split(
                        val_dataset, val_descriptors, epoch=epoch, include_nuisance=False
                    )
                assert last_val_metrics is not None
                val_metrics = last_val_metrics

                history.append(
                    EpochMetrics(
                        epoch=epoch,
                        train_total_loss=float(train_total),
                        train_read_nll=float(train_read),
                        train_contrast_loss=float(train_contrast),
                        train_nuisance_penalty=float(train_nuis),
                        val_read_nll=float(val_metrics.val_read_nll),
                        val_contrast_loss=float(val_metrics.val_contrast_loss),
                        val_total_loss=float(val_metrics.val_total_loss),
                        val_mean_jsd=float(val_metrics.val_mean_jsd),
                        val_effective_genes=int(val_metrics.val_effective_genes),
                        lr=float(epoch_lr),
                        elapsed_seconds=float(time.perf_counter() - epoch_start),
                        all_finite=bool(train_finite and val_metrics.all_finite),
                    )
                )

                if not should_eval:
                    continue
                improved = (
                    val_metrics.all_finite
                    and math.isfinite(val_metrics.val_total_loss)
                    and val_metrics.val_total_loss < best_val_total_loss
                )
                if improved:
                    best_val_total_loss = float(val_metrics.val_total_loss)
                    best_val_read_nll = float(val_metrics.val_read_nll)
                    best_val_mean_jsd = float(val_metrics.val_mean_jsd)
                    best_epoch = epoch
                    best_state_dict = {
                        k: v.detach().to(device="cpu").clone() for k, v in self.model.state_dict().items()
                    }
                    epochs_without_improvement = 0
                else:
                    epochs_without_improvement += 1
                if epochs_without_improvement >= self.config.early_stop_patience:
                    break

        return history, best_state_dict, best_epoch, best_val_total_loss, best_val_read_nll, best_val_mean_jsd

    def fit(
        self,
        train_dataset: Stage2Dataset,
        val_dataset: Stage2Dataset,
        *,
        train_descriptors: Mapping[str, PerturbationDescriptor],
        val_descriptors: Mapping[str, PerturbationDescriptor],
        run_id: str = "stage2_run",
    ) -> Stage2TrainRunReport:
        """Train `self.model` across `config.epochs` with `val`-only selection and post-train swap audit."""
        clean_run_id = self._validate_run_id(run_id)
        self._validate_dataset_and_descriptors(train_dataset, train_descriptors, split_label="train")
        self._validate_dataset_and_descriptors(val_dataset, val_descriptors, split_label="val")

        target_device, target_dtype, dtype_used = _resolve_device_and_dtype(self.config.device, self.config.dtype)
        self.model.to(device=target_device, dtype=target_dtype)

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        trainable_param_count = int(sum(p.numel() for p in trainable_params))
        frozen_param_count = int(sum(p.numel() for p in self.model.parameters() if not p.requires_grad))
        if trainable_param_count == 0:
            raise ValueError("Model has zero trainable parameters (requires_grad == True).")

        optimizer = torch.optim.AdamW(
            trainable_params,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        plat_map, batch_map = self._build_index_maps(train_dataset)
        total_steps = self._estimate_total_steps(train_dataset, plat_map, batch_map)

        (
            history,
            best_state_dict,
            best_epoch,
            best_val_total_loss,
            best_val_read_nll,
            best_val_mean_jsd,
        ) = self._run_epoch_loop(
            train_dataset,
            val_dataset,
            train_descriptors=train_descriptors,
            val_descriptors=val_descriptors,
            optimizer=optimizer,
            trainable_params=trainable_params,
            plat_map=plat_map,
            batch_map=batch_map,
            total_steps=total_steps,
            target_dtype=target_dtype,
            target_device=target_device,
        )

        if best_state_dict is not None:
            self.model.load_state_dict(
                {k: v.to(device=target_device, dtype=v.dtype) for k, v in best_state_dict.items()},
                strict=True,
            )
        else:
            last_rec = history[-1]
            best_epoch = last_rec.epoch
            best_val_total_loss = last_rec.val_total_loss
            best_val_read_nll = last_rec.val_read_nll
            best_val_mean_jsd = last_rec.val_mean_jsd

        self.model.eval()
        swap_report = self._run_post_train_swap_audit(
            val_dataset, train_dataset, val_descriptors, train_descriptors
        )
        checkpoint_path, checkpoint_sha256 = self._save_run_checkpoint(
            clean_run_id=clean_run_id,
            best_epoch=best_epoch,
            best_val_total_loss=best_val_total_loss,
            best_val_read_nll=best_val_read_nll,
            best_val_mean_jsd=best_val_mean_jsd,
            target_device=target_device,
            dtype_used=dtype_used,
            trainable_param_count=trainable_param_count,
            frozen_param_count=frozen_param_count,
            swap_report=swap_report,
        )

        return Stage2TrainRunReport(
            run_id=clean_run_id,
            config=self.config,
            model_config=self.model.config,
            train_sample_count=len(train_dataset),
            train_contrast_count=len(train_dataset.contrast_pairs),
            val_sample_count=len(val_dataset),
            val_contrast_count=len(val_dataset.contrast_pairs),
            history=tuple(history),
            best_epoch=int(best_epoch),
            best_val_total_loss=float(best_val_total_loss),
            best_val_read_nll=float(best_val_read_nll),
            best_val_mean_jsd=float(best_val_mean_jsd),
            checkpoint_path=checkpoint_path,
            checkpoint_sha256=checkpoint_sha256,
            swap_report=swap_report,
            trainable_param_count=trainable_param_count,
            frozen_param_count=frozen_param_count,
            device_used=str(target_device),
            dtype_used=dtype_used,
        )


# ---------------------------------------------------------------------------
# Validation-Only Model Selection
# ---------------------------------------------------------------------------


def select_best_val_checkpoint(
    candidates: Sequence[ValCandidateResult],
) -> ValCandidateResult:
    """Deterministically select the best `val`-split candidate passing swap equivariance & finiteness.

    Ranking key (ascending):
        `(best_val_total_loss, best_val_read_nll, best_val_mean_jsd, candidate_id)`.

    Raises:
        ValueError: Empty `candidates` or zero eligible candidates passing finiteness & `swap_report.passed`.
    """
    if not candidates:
        raise ValueError("candidates must not be empty.")

    eligible: list[ValCandidateResult] = []
    for item in candidates:
        if not isinstance(item, ValCandidateResult):
            raise TypeError(f"candidates items must be ValCandidateResult, got {type(item).__name__}.")
        if (
            item.swap_report is not None
            and item.swap_report.passed is True
            and math.isfinite(item.swap_report.max_overall_err)
            and math.isfinite(item.best_val_total_loss)
            and math.isfinite(item.best_val_read_nll)
            and math.isfinite(item.best_val_mean_jsd)
        ):
            eligible.append(item)

    if not eligible:
        raise ValueError(
            "Zero eligible validation candidates passed finiteness and swap_report.passed is True."
        )

    return min(
        eligible,
        key=lambda c: (
            float(c.best_val_total_loss),
            float(c.best_val_read_nll),
            float(c.best_val_mean_jsd),
            c.candidate_id,
        ),
    )
