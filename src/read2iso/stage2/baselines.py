"""Gate G-S2 baseline comparators & `IsoGemmaCisTrans` biological prediction wrappers (`M14-T2`, `D038`/`D040`).

Implements the unified `BaselinePrediction` contract (strictly `include_nuisance=False`, finite
`float64` biological logits, simplex-valid `pi_biological`) across:
  1. `predict_isogemma_dataset`: biological inference for `IsoGemmaCisTrans` with optional exact
     `zero_delta_j=True` marginal recomputation.
  2. `MeanShiftBaseline`: global mean perturbation logit shift (`Delta J = 0`, zero gene/cis/trans specificity).
  3. `RhaisterBaseline`: Empirical-Bayes shrunk MoA/perturbation mean shift + global fallback (`Delta J = 0`).
  4. `MarginalOnlyAblation`: `IsoGemmaCisTrans` wrapper with `Delta J = 0` identically.
  5. `HelixStaticCisRBPBaseline`: static additive `cis + RBP` ridge regression (`Delta J = 0`, no FiLM/2D attn).
  6. `FlashzoiStaticBaseline`: sequence-only static `cis` ridge regression (`z_trans = 0`, `Delta J = 0`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.model import IsoGemmaCisTrans

if TYPE_CHECKING:
    from read2iso.stage2.features import PerturbationDescriptor

_EMPIRICAL_EPS: float = 1e-30
_SITE_PROJ_REG: float = 1e-8
_SIMPLEX_TOL: float = 1e-9

__all__ = [
    "BaselineConfig",
    "BaselinePrediction",
    "FlashzoiStaticBaseline",
    "HelixStaticCisRBPBaseline",
    "MarginalOnlyAblation",
    "MeanShiftBaseline",
    "RhaisterBaseline",
    "predict_isogemma_dataset",
]


# ---------------------------------------------------------------------------
# Private validation & numerical helpers
# ---------------------------------------------------------------------------


def _require_positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    out = float(value)
    if not math.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    return out


def _require_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    return int(value)


def _require_non_empty_str(name: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value


def _softmax_float64(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"logits must be a finite non-empty 1-D array, got shape={arr.shape}.")
    shifted = arr - float(np.max(arr))
    exps = np.exp(shifted)
    total = float(np.sum(exps))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError("Softmax normalization produced non-finite or non-positive denominator.")
    pi = exps / total
    return np.ascontiguousarray(pi, dtype=np.float64)


def _clamp_delta(values: np.ndarray, max_abs_delta: float) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.clip(arr, -max_abs_delta, max_abs_delta).astype(np.float64, copy=False)


def _numpy_to_tensor(arr: np.ndarray, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    raw = np.asarray(arr)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Input array contains non-finite values.")
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    return torch.from_numpy(np.ascontiguousarray(raw, dtype=np_dtype)).to(device=device, dtype=dtype)


def _empirical_centered_log_props(likelihoods: ReadLikelihoods) -> np.ndarray:
    """Compute subnormal-safe empirical centered log-proportions in float64 from `ReadLikelihoods`."""
    a_csr = likelihoods.a
    n_reads, n_iso = a_csr.shape
    if n_reads == 0 or a_csr.nnz == 0:
        return np.zeros((n_iso,), dtype=np.float64)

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
    counts = np.bincount(a_csr.indices, weights=frac, minlength=n_iso).astype(np.float64, copy=False)
    alpha = 0.5
    probs = (counts + alpha) / (float(np.sum(counts)) + alpha * float(n_iso))
    log_p = np.log(np.maximum(probs, _EMPIRICAL_EPS))
    return (log_p - float(np.mean(log_p))).astype(np.float64, copy=False)


def _project_known_delta_to_sites(b_tilde: np.ndarray, known_delta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Decompose known-isoform logit shift into site-level `h_obs` and zero-centered isoform residual."""
    k_known = known_delta.shape[0]
    m_sites = int(b_tilde.shape[1])
    if m_sites == 0:
        r_iso = known_delta - float(np.mean(known_delta))
        return np.zeros((0,), dtype=np.float64), r_iso.astype(np.float64, copy=False)

    gram = b_tilde.T @ b_tilde + _SITE_PROJ_REG * np.eye(m_sites, dtype=np.float64)
    rhs = b_tilde.T @ known_delta
    h_obs = np.linalg.solve(gram, rhs).astype(np.float64, copy=False)
    r_iso = known_delta - b_tilde @ h_obs
    if k_known > 1:
        r_iso = r_iso - float(np.mean(r_iso))
    else:
        r_iso = np.zeros((k_known,), dtype=np.float64)
    return h_obs, r_iso.astype(np.float64, copy=False)


def _extract_training_shift_observations(
    train_dataset: Stage2Dataset,
    *,
    include_control_zeros: bool,
) -> list[tuple[GeneLayerBSample, np.ndarray, float]]:
    """Extract `(sample, target_delta_logits, weight)` tuples from contrasts or anchor residuals."""
    if not isinstance(train_dataset, Stage2Dataset):
        raise TypeError(f"train_dataset must be Stage2Dataset, got {type(train_dataset).__name__}.")
    if len(train_dataset) == 0:
        raise ValueError("train_dataset must not be empty.")

    observations: list[tuple[GeneLayerBSample, np.ndarray, float]] = []
    if train_dataset.contrast_pairs:
        seen_controls: set[tuple[str, str]] = set()
        for pair in train_dataset.contrast_pairs:
            w_pair = min(
                float(pair.treated.identifiability_weight),
                float(pair.control.identifiability_weight),
            )
            if w_pair <= 0.0:
                continue
            if pair.treated.likelihoods.n_reads == 0 or pair.control.likelihoods.n_reads == 0:
                continue
            emp_t = _empirical_centered_log_props(pair.treated.likelihoods)
            emp_c = _empirical_centered_log_props(pair.control.likelihoods)
            delta_y = emp_t - emp_c
            observations.append((pair.treated, delta_y, w_pair))
            if include_control_zeros:
                ctrl_key = (pair.control.sample_id, pair.control.gene_id)
                if ctrl_key not in seen_controls:
                    seen_controls.add(ctrl_key)
                    observations.append(
                        (pair.control, np.zeros_like(delta_y, dtype=np.float64), w_pair)
                    )
        if observations:
            return observations

    non_controls = [s for s in train_dataset.samples if not s.is_control]
    pool = train_dataset.samples if include_control_zeros or not non_controls else non_controls
    for sample in pool:
        w = float(sample.identifiability_weight)
        if w <= 0.0 or sample.likelihoods.n_reads == 0:
            continue
        if sample.is_control and include_control_zeros:
            delta_y = np.zeros((sample.likelihoods.n_isoforms,), dtype=np.float64)
        else:
            delta_y = _empirical_centered_log_props(sample.likelihoods) - np.asarray(
                sample.anchor_logits, dtype=np.float64
            )
        observations.append((sample, delta_y, w))
    return observations


def _fit_weighted_ridge(
    x_rows: list[np.ndarray],
    y_vals: list[float],
    weights: list[float],
    *,
    feature_dim: int,
    ridge_alpha: float,
) -> np.ndarray:
    """Solve weighted L2 ridge regression `(X^T W X + alpha I) beta = X^T W y` in float64."""
    if not x_rows or feature_dim == 0:
        return np.zeros((feature_dim,), dtype=np.float64)
    x_mat = np.asarray(x_rows, dtype=np.float64)
    y_vec = np.asarray(y_vals, dtype=np.float64)
    w_vec = np.asarray(weights, dtype=np.float64)
    if x_mat.shape != (len(y_vals), feature_dim):
        raise ValueError(f"Ridge design matrix shape mismatch: expected ({len(y_vals)}, {feature_dim}), got {x_mat.shape}.")
    if not (np.all(np.isfinite(x_mat)) and np.all(np.isfinite(y_vec)) and np.all(np.isfinite(w_vec))):
        raise ValueError("Ridge inputs contain non-finite values.")

    xw = x_mat * w_vec[:, np.newaxis]
    gram = xw.T @ x_mat + float(ridge_alpha) * np.eye(feature_dim, dtype=np.float64)
    rhs = xw.T @ y_vec
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
    return np.asarray(beta, dtype=np.float64)


def _is_sample_control(sample: GeneLayerBSample, descriptor: PerturbationDescriptor | None) -> bool:
    if sample.is_control:
        return True
    if descriptor is not None and bool(descriptor.is_control):
        return True
    return False


@dataclass(frozen=True)
class _ShiftProfile:
    """Internal shift statistics (site scalar, per-K_known isoform residual, UNK scalar)."""

    site_shift: float
    iso_resid_by_k: Mapping[int, np.ndarray]
    unk_shift: float


def _aggregate_shift_profile(
    observations: list[tuple[GeneLayerBSample, np.ndarray, float]],
) -> tuple[_ShiftProfile, float]:
    """Compute weighted mean shift profile and total effective weight."""
    site_num = 0.0
    site_den = 0.0
    unk_num = 0.0
    unk_den = 0.0
    iso_num: dict[int, np.ndarray] = {}
    iso_den: dict[int, float] = defaultdict(float)
    total_w = 0.0

    for sample, delta_y, w in observations:
        if w <= 0.0:
            continue
        total_w += w
        k_total = sample.likelihoods.n_isoforms
        k_known = k_total - 1 if sample.has_unk else k_total
        known_delta = delta_y[:k_known]
        h_obs, _ = _project_known_delta_to_sites(sample.b_tilde, known_delta)
        if h_obs.size > 0:
            site_num += w * float(np.mean(h_obs))
            site_den += w
        if sample.has_unk:
            unk_num += w * float(delta_y[-1])
            unk_den += w

    site_shift = site_num / site_den if site_den > 0.0 else 0.0
    unk_shift = unk_num / unk_den if unk_den > 0.0 else 0.0

    for sample, delta_y, w in observations:
        if w <= 0.0:
            continue
        k_total = sample.likelihoods.n_isoforms
        k_known = k_total - 1 if sample.has_unk else k_total
        known_delta = delta_y[:k_known]
        m_sites = int(sample.b_tilde.shape[1])
        site_contrib = (
            sample.b_tilde @ np.full((m_sites,), site_shift, dtype=np.float64)
            if m_sites > 0
            else np.zeros((k_known,), dtype=np.float64)
        )
        resid = known_delta - site_contrib
        if k_known > 1:
            resid = resid - float(np.mean(resid))
        else:
            resid = np.zeros((k_known,), dtype=np.float64)
        if k_known not in iso_num:
            iso_num[k_known] = np.zeros((k_known,), dtype=np.float64)
        iso_num[k_known] = iso_num[k_known] + w * resid
        iso_den[k_known] += w

    iso_by_k = {
        k: (iso_num[k] / iso_den[k]).astype(np.float64, copy=False)
        for k in iso_num
        if iso_den[k] > 0.0
    }
    return _ShiftProfile(site_shift=float(site_shift), iso_resid_by_k=iso_by_k, unk_shift=float(unk_shift)), total_w


def _shrink_profile(
    emp: _ShiftProfile,
    prior: _ShiftProfile,
    *,
    effective_weight: float,
    tau: float,
) -> _ShiftProfile:
    """Empirical-Bayes linear shrinkage `lam * emp + (1 - lam) * prior` with `lam = w / (w + tau)`."""
    lam = effective_weight / (effective_weight + tau) if effective_weight > 0.0 else 0.0
    site_shift = lam * emp.site_shift + (1.0 - lam) * prior.site_shift
    unk_shift = lam * emp.unk_shift + (1.0 - lam) * prior.unk_shift

    all_ks = set(emp.iso_resid_by_k) | set(prior.iso_resid_by_k)
    iso_by_k: dict[int, np.ndarray] = {}
    for k in all_ks:
        e_vec = emp.iso_resid_by_k.get(k)
        p_vec = prior.iso_resid_by_k.get(k)
        if e_vec is not None and p_vec is not None:
            iso_by_k[k] = (lam * e_vec + (1.0 - lam) * p_vec).astype(np.float64, copy=False)
        elif e_vec is not None:
            iso_by_k[k] = (lam * e_vec).astype(np.float64, copy=False)
        elif p_vec is not None:
            iso_by_k[k] = p_vec.astype(np.float64, copy=True)

    return _ShiftProfile(site_shift=float(site_shift), iso_resid_by_k=iso_by_k, unk_shift=float(unk_shift))


def _predict_from_shift_profile(
    sample: GeneLayerBSample,
    profile: _ShiftProfile,
    *,
    model_name: str,
    max_abs_delta: float,
    is_control: bool,
) -> BaselinePrediction:
    """Apply a `_ShiftProfile` to `sample` with exact control identity and `max_abs_delta` clamping."""
    m_sites = int(sample.b_tilde.shape[1])
    n_pairs = len(sample.active_pairs)
    delta_j = np.zeros((n_pairs,), dtype=np.float64)
    anchor = np.asarray(sample.anchor_logits, dtype=np.float64).copy()

    if is_control:
        delta_h = np.zeros((m_sites,), dtype=np.float64)
        pi_bio = _softmax_float64(anchor)
        return BaselinePrediction(
            sample_id=sample.sample_id,
            gene_id=sample.gene_id,
            model_name=model_name,
            biological_logits=anchor,
            pi_biological=pi_bio,
            delta_h_tilde=delta_h,
            delta_j=delta_j,
        )

    k_total = sample.likelihoods.n_isoforms
    k_known = k_total - 1 if sample.has_unk else k_total
    clamped_site = float(np.clip(profile.site_shift, -max_abs_delta, max_abs_delta))
    delta_h = np.full((m_sites,), clamped_site, dtype=np.float64)

    known_delta = (
        sample.b_tilde @ delta_h if m_sites > 0 else np.zeros((k_known,), dtype=np.float64)
    )
    iso_resid = profile.iso_resid_by_k.get(k_known)
    if iso_resid is not None:
        known_delta = known_delta + _clamp_delta(iso_resid, max_abs_delta)

    if sample.has_unk:
        unk_delta = float(np.clip(profile.unk_shift, -max_abs_delta, max_abs_delta))
        total_delta = np.concatenate([known_delta, np.array([unk_delta], dtype=np.float64)])
    else:
        total_delta = known_delta

    total_delta = _clamp_delta(total_delta, max_abs_delta)
    bio_logits = anchor + total_delta
    pi_bio = _softmax_float64(bio_logits)
    return BaselinePrediction(
        sample_id=sample.sample_id,
        gene_id=sample.gene_id,
        model_name=model_name,
        biological_logits=bio_logits,
        pi_biological=pi_bio,
        delta_h_tilde=delta_h,
        delta_j=delta_j,
    )


def _predict_isogemma_sample(
    model: IsoGemmaCisTrans,
    sample: GeneLayerBSample,
    descriptor: PerturbationDescriptor,
    *,
    model_name: str,
    zero_delta_j: bool,
) -> BaselinePrediction:
    """Run biological (`include_nuisance=False`) inference for one `GeneLayerBSample` on `IsoGemmaCisTrans`."""
    dtype = model.site_out.weight.dtype
    device = model.site_out.weight.device
    cell_t = _numpy_to_tensor(descriptor.cell_state_vector, dtype=dtype, device=device)
    pert_t = _numpy_to_tensor(descriptor.pert_vector, dtype=dtype, device=device)
    ctrl_t = _numpy_to_tensor(descriptor.control_pert_vector, dtype=dtype, device=device)

    pred = model.forward_gene(
        sample,
        cell_t,
        pert_t,
        control_pert_embedding=ctrl_t,
        platform_idx=0,
        batch_idx=0,
        include_nuisance=False,
    )
    delta_h = pred.delta_h_tilde.detach().to(device="cpu", dtype=torch.float64).numpy().copy()

    if zero_delta_j:
        delta_j = np.zeros((len(sample.active_pairs),), dtype=np.float64)
        anchor = np.asarray(sample.anchor_logits, dtype=np.float64)
        delta_eta_iso = pred.delta_eta_iso.detach().to(device="cpu", dtype=torch.float64).numpy()
        known_delta = delta_eta_iso.copy()
        if int(sample.b_tilde.shape[1]) > 0:
            known_delta = known_delta + sample.b_tilde @ delta_h
        if pred.delta_eta_unk is not None:
            delta_unk = float(
                pred.delta_eta_unk.detach().to(device="cpu", dtype=torch.float64).reshape(()).item()
            )
            total_delta = np.concatenate([known_delta, np.array([delta_unk], dtype=np.float64)])
        else:
            total_delta = known_delta
        bio_logits = anchor + total_delta
    else:
        delta_j = pred.delta_j.detach().to(device="cpu", dtype=torch.float64).numpy().copy()
        bio_logits = pred.biological_logits.detach().to(device="cpu", dtype=torch.float64).numpy().copy()

    pi_bio = _softmax_float64(bio_logits)
    return BaselinePrediction(
        sample_id=sample.sample_id,
        gene_id=sample.gene_id,
        model_name=model_name,
        biological_logits=bio_logits,
        pi_biological=pi_bio,
        delta_h_tilde=delta_h,
        delta_j=delta_j,
    )


# ---------------------------------------------------------------------------
# Public Dataclasses & IsoGemma Inference Helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaselineConfig:
    """Hyperparameters shared by lightweight parametric `Gate G-S2` baselines.

    Invariants:
        - `ridge_alpha > 0.0`, `shrinkage_tau > 0.0`.
        - `max_abs_delta > 0.0`.
    """

    ridge_alpha: float = 1.0
    shrinkage_tau: float = 1.0
    max_abs_delta: float = 6.0
    seed: int = 0

    def __post_init__(self) -> None:
        alpha = _require_positive_float("ridge_alpha", self.ridge_alpha)
        tau = _require_positive_float("shrinkage_tau", self.shrinkage_tau)
        max_d = _require_positive_float("max_abs_delta", self.max_abs_delta)
        seed = _require_int("seed", self.seed)
        object.__setattr__(self, "ridge_alpha", alpha)
        object.__setattr__(self, "shrinkage_tau", tau)
        object.__setattr__(self, "max_abs_delta", max_d)
        object.__setattr__(self, "seed", seed)


@dataclass(frozen=True)
class BaselinePrediction:
    """Uniform biological prediction record emitted by `IsoGemmaCisTrans` and every `Gate G-S2` baseline.

    Invariants:
        - `biological_logits` and `pi_biological` are finite 1-D `float64` arrays of shape `(K_total,)`.
        - `pi_biological` lies on the probability simplex (`>= 0`, `abs(sum - 1.0) < 1e-9`).
        - `delta_h_tilde` has shape `(M_sites,)` and `delta_j` has shape `(len(active_pairs),)`.
    """

    sample_id: str
    gene_id: str
    model_name: str
    biological_logits: np.ndarray
    pi_biological: np.ndarray
    delta_h_tilde: np.ndarray
    delta_j: np.ndarray

    def __post_init__(self) -> None:
        _require_non_empty_str("sample_id", self.sample_id)
        _require_non_empty_str("gene_id", self.gene_id)
        _require_non_empty_str("model_name", self.model_name)

        bio = np.asarray(self.biological_logits, dtype=np.float64).copy()
        pi = np.asarray(self.pi_biological, dtype=np.float64).copy()
        dh = np.asarray(self.delta_h_tilde, dtype=np.float64).copy()
        dj = np.asarray(self.delta_j, dtype=np.float64).copy()

        if bio.ndim != 1 or bio.size == 0 or not np.all(np.isfinite(bio)):
            raise ValueError(f"biological_logits must be a finite non-empty 1-D float64 array, got shape={bio.shape}.")
        if pi.ndim != 1 or pi.shape != bio.shape or not np.all(np.isfinite(pi)):
            raise ValueError(f"pi_biological must be a finite 1-D float64 array of shape {bio.shape}, got {pi.shape}.")
        if np.any(pi < 0.0) or abs(float(np.sum(pi)) - 1.0) >= _SIMPLEX_TOL:
            raise ValueError(
                f"pi_biological must lie on the probability simplex (min={float(np.min(pi))}, sum={float(np.sum(pi))})."
            )
        if dh.ndim != 1 or not np.all(np.isfinite(dh)):
            raise ValueError(f"delta_h_tilde must be a finite 1-D float64 array, got shape={dh.shape}.")
        if dj.ndim != 1 or not np.all(np.isfinite(dj)):
            raise ValueError(f"delta_j must be a finite 1-D float64 array, got shape={dj.shape}.")

        object.__setattr__(self, "biological_logits", bio)
        object.__setattr__(self, "pi_biological", pi)
        object.__setattr__(self, "delta_h_tilde", dh)
        object.__setattr__(self, "delta_j", dj)


def predict_isogemma_dataset(
    model: IsoGemmaCisTrans,
    dataset: Stage2Dataset,
    descriptors: Mapping[str, PerturbationDescriptor],
    *,
    model_name: str = "IsoGemmaCisTrans",
    zero_delta_j: bool = False,
) -> dict[tuple[str, str], BaselinePrediction]:
    """Run `IsoGemmaCisTrans` biological inference (`include_nuisance=False`) across `dataset`.

    When `zero_delta_j=True`, recomputes biological logits with pairwise `delta_j` identically
    set to `0.0` (exact `J = 0` marginal projection while preserving `delta_h_tilde` and `delta_eta_unk`).
    """
    if not isinstance(model, IsoGemmaCisTrans):
        raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
    if not isinstance(dataset, Stage2Dataset):
        raise TypeError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")
    if not isinstance(descriptors, Mapping):
        raise TypeError(f"descriptors must be a Mapping, got {type(descriptors).__name__}.")
    _require_non_empty_str("model_name", model_name)
    if not isinstance(zero_delta_j, bool):
        raise ValueError(f"zero_delta_j must be bool, got {type(zero_delta_j).__name__}.")

    was_training = model.training
    model.eval()
    results: dict[tuple[str, str], BaselinePrediction] = {}
    try:
        with torch.no_grad():
            for sample in dataset.samples:
                if sample.sample_id not in descriptors:
                    raise KeyError(f"Missing PerturbationDescriptor for sample_id={sample.sample_id!r}.")
                results[(sample.sample_id, sample.gene_id)] = _predict_isogemma_sample(
                    model,
                    sample,
                    descriptors[sample.sample_id],
                    model_name=model_name,
                    zero_delta_j=zero_delta_j,
                )
    finally:
        model.train(was_training)
    return results


# ---------------------------------------------------------------------------
# Baseline 1: MeanShiftBaseline
# ---------------------------------------------------------------------------


class MeanShiftBaseline:
    """Global mean-shift perturbation baseline (`Delta J = 0`, zero gene/cis specificity)."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None:
        cfg = config if config is not None else BaselineConfig()
        if not isinstance(cfg, BaselineConfig):
            raise TypeError(f"config must be BaselineConfig or None, got {type(cfg).__name__}.")
        self.model_name = "MeanShiftBaseline"
        self.config = cfg
        self._global_profile: _ShiftProfile | None = None

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> MeanShiftBaseline:
        _ = descriptors
        observations = _extract_training_shift_observations(train_dataset, include_control_zeros=False)
        profile, _ = _aggregate_shift_profile(observations)
        self._global_profile = profile
        return self

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None = None,
    ) -> BaselinePrediction:
        if self._global_profile is None:
            raise ValueError(f"{self.model_name} must be fitted before calling predict_sample.")
        if not isinstance(sample, GeneLayerBSample):
            raise TypeError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")
        return _predict_from_shift_profile(
            sample,
            self._global_profile,
            model_name=self.model_name,
            max_abs_delta=self.config.max_abs_delta,
            is_control=_is_sample_control(sample, descriptor),
        )

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> dict[tuple[str, str], BaselinePrediction]:
        if not isinstance(dataset, Stage2Dataset):
            raise TypeError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")
        return {
            (sample.sample_id, sample.gene_id): self.predict_sample(
                sample,
                descriptors.get(sample.sample_id) if descriptors is not None else None,
            )
            for sample in dataset.samples
        }


# ---------------------------------------------------------------------------
# Baseline 2: RhaisterBaseline (Empirical-Bayes MoA/Perturbation Shrinkage)
# ---------------------------------------------------------------------------


class RhaisterBaseline:
    """Shrinkage-regularized MoA/perturbation mean-shift baseline (`Rhaister`-style comparator)."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None:
        cfg = config if config is not None else BaselineConfig()
        if not isinstance(cfg, BaselineConfig):
            raise TypeError(f"config must be BaselineConfig or None, got {type(cfg).__name__}.")
        self.model_name = "RhaisterBaseline"
        self.config = cfg
        self._global_profile: _ShiftProfile | None = None
        self._moa_profiles: dict[str, _ShiftProfile] = {}
        self._pert_profiles: dict[str, _ShiftProfile] = {}

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> RhaisterBaseline:
        observations = _extract_training_shift_observations(train_dataset, include_control_zeros=False)
        global_profile, _ = _aggregate_shift_profile(observations)

        by_moa: dict[str, list[tuple[GeneLayerBSample, np.ndarray, float]]] = defaultdict(list)
        by_pert: dict[str, list[tuple[GeneLayerBSample, np.ndarray, float]]] = defaultdict(list)
        pert_to_moa: dict[str, str] = {}

        for obs in observations:
            sample = obs[0]
            desc = descriptors.get(sample.sample_id) if descriptors is not None else None
            moa = desc.moa_family if desc is not None else sample.moa_family
            pert = desc.perturbation_id if desc is not None else sample.perturbation_id
            by_moa[moa].append(obs)
            by_pert[pert].append(obs)
            pert_to_moa.setdefault(pert, moa)

        tau = self.config.shrinkage_tau
        moa_profiles: dict[str, _ShiftProfile] = {}
        for moa, moa_obs in by_moa.items():
            emp_moa, w_moa = _aggregate_shift_profile(moa_obs)
            moa_profiles[moa] = _shrink_profile(emp_moa, global_profile, effective_weight=w_moa, tau=tau)

        pert_profiles: dict[str, _ShiftProfile] = {}
        for pert, pert_obs in by_pert.items():
            emp_pert, w_pert = _aggregate_shift_profile(pert_obs)
            moa_prior = moa_profiles.get(pert_to_moa[pert], global_profile)
            pert_profiles[pert] = _shrink_profile(emp_pert, moa_prior, effective_weight=w_pert, tau=tau)

        self._global_profile = global_profile
        self._moa_profiles = moa_profiles
        self._pert_profiles = pert_profiles
        return self

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None = None,
    ) -> BaselinePrediction:
        if self._global_profile is None:
            raise ValueError(f"{self.model_name} must be fitted before calling predict_sample.")
        if not isinstance(sample, GeneLayerBSample):
            raise TypeError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")

        pert = descriptor.perturbation_id if descriptor is not None else sample.perturbation_id
        moa = descriptor.moa_family if descriptor is not None else sample.moa_family
        if pert in self._pert_profiles:
            profile = self._pert_profiles[pert]
        elif moa in self._moa_profiles:
            profile = self._moa_profiles[moa]
        else:
            profile = self._global_profile

        return _predict_from_shift_profile(
            sample,
            profile,
            model_name=self.model_name,
            max_abs_delta=self.config.max_abs_delta,
            is_control=_is_sample_control(sample, descriptor),
        )

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> dict[tuple[str, str], BaselinePrediction]:
        if not isinstance(dataset, Stage2Dataset):
            raise TypeError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")
        return {
            (sample.sample_id, sample.gene_id): self.predict_sample(
                sample,
                descriptors.get(sample.sample_id) if descriptors is not None else None,
            )
            for sample in dataset.samples
        }


# ---------------------------------------------------------------------------
# Baseline 3: MarginalOnlyAblation (IsoGemmaCisTrans with Delta J = 0)
# ---------------------------------------------------------------------------


class MarginalOnlyAblation:
    """`IsoGemmaCisTrans` ablation with pairwise junction coupling identically zeroed (`Delta J = 0`)."""

    model_name: str
    model: IsoGemmaCisTrans

    def __init__(self, model: IsoGemmaCisTrans, *, model_name: str = "MarginalOnlyAblation") -> None:
        if not isinstance(model, IsoGemmaCisTrans):
            raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
        _require_non_empty_str("model_name", model_name)
        self.model = model
        self.model_name = model_name

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor,
    ) -> BaselinePrediction:
        if not isinstance(sample, GeneLayerBSample):
            raise TypeError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                return _predict_isogemma_sample(
                    self.model,
                    sample,
                    descriptor,
                    model_name=self.model_name,
                    zero_delta_j=True,
                )
        finally:
            self.model.train(was_training)

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor],
    ) -> dict[tuple[str, str], BaselinePrediction]:
        return predict_isogemma_dataset(
            self.model,
            dataset,
            descriptors,
            model_name=self.model_name,
            zero_delta_j=True,
        )


# ---------------------------------------------------------------------------
# Shared Additive Ridge Core for HelixStaticCisRBPBaseline & FlashzoiStaticBaseline
# ---------------------------------------------------------------------------


def _site_cis_features(sample: GeneLayerBSample, site_idx: int) -> np.ndarray:
    c0 = np.asarray(sample.site_choice0_features[site_idx], dtype=np.float64)
    c1 = np.asarray(sample.site_choice1_features[site_idx], dtype=np.float64)
    return np.concatenate([c1 - c0, 0.5 * (c0 + c1)])


def _rbp_trans_features(descriptor: PerturbationDescriptor) -> np.ndarray:
    pert = np.asarray(descriptor.pert_vector, dtype=np.float64).reshape(-1)
    ctrl = np.asarray(descriptor.control_pert_vector, dtype=np.float64).reshape(-1)
    state = np.asarray(descriptor.cell_state_vector, dtype=np.float64).reshape(-1)
    if pert.shape != ctrl.shape:
        raise ValueError(f"pert_vector shape {pert.shape} != control_pert_vector shape {ctrl.shape}.")
    if not (np.all(np.isfinite(pert)) and np.all(np.isfinite(ctrl)) and np.all(np.isfinite(state))):
        raise ValueError("PerturbationDescriptor vectors contain non-finite values.")
    return np.concatenate([pert - ctrl, state])


class _AdditiveRidgeMixin:
    """Shared ridge fitting and prediction logic (`Delta J = 0`, no FiLM/2D attention)."""

    model_name: str
    config: BaselineConfig
    _use_rbp: bool
    _site_beta: np.ndarray | None
    _iso_beta: np.ndarray | None
    _unk_beta: np.ndarray | None
    _cis_dim: int
    _iso_dim: int
    _unk_dim: int
    _rbp_dim: int
    _fitted: bool

    def _init_ridge_state(self, *, use_rbp: bool) -> None:
        self._use_rbp = use_rbp
        self._site_beta = None
        self._iso_beta = None
        self._unk_beta = None
        self._cis_dim = 0
        self._iso_dim = 0
        self._unk_dim = 0
        self._rbp_dim = 0
        self._fitted = False

    def _build_site_row(self, sample: GeneLayerBSample, site_idx: int, rbp_vec: np.ndarray | None) -> np.ndarray:
        cis_vec = _site_cis_features(sample, site_idx)
        if self._use_rbp:
            assert rbp_vec is not None
            return np.concatenate([cis_vec, rbp_vec, np.array([1.0], dtype=np.float64)])
        return np.concatenate([cis_vec, np.array([1.0], dtype=np.float64)])

    def _build_unk_row(self, sample: GeneLayerBSample, rbp_vec: np.ndarray | None) -> np.ndarray:
        unk_vec = np.asarray(sample.unk_features, dtype=np.float64).reshape(-1)
        if self._use_rbp:
            assert rbp_vec is not None
            return np.concatenate([unk_vec, rbp_vec, np.array([1.0], dtype=np.float64)])
        return np.concatenate([unk_vec, np.array([1.0], dtype=np.float64)])

    def _fit_ridge(
        self,
        train_dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor] | None,
    ) -> None:
        observations = _extract_training_shift_observations(
            train_dataset,
            include_control_zeros=self._use_rbp,
        )
        first_sample = train_dataset.samples[0]
        self._cis_dim = int(first_sample.site_choice0_features.shape[1])
        self._iso_dim = int(first_sample.isoform_features.shape[1])
        self._unk_dim = int(first_sample.unk_features.shape[0])

        if self._use_rbp:
            if descriptors is None or not isinstance(descriptors, Mapping):
                raise TypeError(f"{self.model_name}.fit requires a descriptors Mapping.")
            if first_sample.sample_id not in descriptors:
                raise KeyError(f"Missing PerturbationDescriptor for sample_id={first_sample.sample_id!r}.")
            self._rbp_dim = int(_rbp_trans_features(descriptors[first_sample.sample_id]).shape[0])
        else:
            self._rbp_dim = 0

        site_feat_dim = 2 * self._cis_dim + (self._rbp_dim if self._use_rbp else 0) + 1
        unk_feat_dim = self._unk_dim + (self._rbp_dim if self._use_rbp else 0) + 1

        site_x: list[np.ndarray] = []
        site_y: list[float] = []
        site_w: list[float] = []

        iso_x: list[np.ndarray] = []
        iso_y: list[float] = []
        iso_w: list[float] = []

        unk_x: list[np.ndarray] = []
        unk_y: list[float] = []
        unk_w: list[float] = []

        for sample, delta_y, w in observations:
            if w <= 0.0:
                continue
            if int(sample.site_choice0_features.shape[1]) != self._cis_dim:
                raise ValueError(
                    f"Inconsistent cis_in_dim for sample {sample.sample_id!r}: "
                    f"expected {self._cis_dim}, got {int(sample.site_choice0_features.shape[1])}."
                )
            if int(sample.isoform_features.shape[1]) != self._iso_dim:
                raise ValueError(
                    f"Inconsistent iso_in_dim for sample {sample.sample_id!r}: "
                    f"expected {self._iso_dim}, got {int(sample.isoform_features.shape[1])}."
                )
            if int(sample.unk_features.shape[0]) != self._unk_dim:
                raise ValueError(
                    f"Inconsistent unk_in_dim for sample {sample.sample_id!r}: "
                    f"expected {self._unk_dim}, got {int(sample.unk_features.shape[0])}."
                )
            rbp_vec: np.ndarray | None = None
            if self._use_rbp:
                assert descriptors is not None
                if sample.sample_id not in descriptors:
                    raise KeyError(f"Missing PerturbationDescriptor for sample_id={sample.sample_id!r}.")
                rbp_vec = _rbp_trans_features(descriptors[sample.sample_id])
                if rbp_vec.shape[0] != self._rbp_dim:
                    raise ValueError(
                        f"Inconsistent RBP feature dimension for sample {sample.sample_id!r}: "
                        f"expected {self._rbp_dim}, got {rbp_vec.shape[0]}."
                    )

            k_total = sample.likelihoods.n_isoforms
            k_known = k_total - 1 if sample.has_unk else k_total
            known_delta = delta_y[:k_known]
            h_obs, r_iso = _project_known_delta_to_sites(sample.b_tilde, known_delta)

            for m_idx in range(h_obs.shape[0]):
                site_x.append(self._build_site_row(sample, m_idx, rbp_vec))
                site_y.append(float(h_obs[m_idx]))
                site_w.append(w)

            iso_feats = np.asarray(sample.isoform_features, dtype=np.float64)
            for k_idx in range(k_known):
                iso_x.append(iso_feats[k_idx])
                iso_y.append(float(r_iso[k_idx]))
                iso_w.append(w)

            if sample.has_unk:
                unk_x.append(self._build_unk_row(sample, rbp_vec))
                unk_y.append(float(delta_y[-1]))
                unk_w.append(w)

        alpha = self.config.ridge_alpha
        self._site_beta = _fit_weighted_ridge(site_x, site_y, site_w, feature_dim=site_feat_dim, ridge_alpha=alpha)
        self._iso_beta = _fit_weighted_ridge(iso_x, iso_y, iso_w, feature_dim=self._iso_dim, ridge_alpha=alpha)
        self._unk_beta = _fit_weighted_ridge(unk_x, unk_y, unk_w, feature_dim=unk_feat_dim, ridge_alpha=alpha)
        self._fitted = True

    def _predict_ridge_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None,
    ) -> BaselinePrediction:
        if not self._fitted or self._site_beta is None or self._iso_beta is None or self._unk_beta is None:
            raise ValueError(f"{self.model_name} must be fitted before calling predict_sample.")
        if not isinstance(sample, GeneLayerBSample):
            raise TypeError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")
        if int(sample.site_choice0_features.shape[1]) != self._cis_dim:
            raise ValueError(
                f"Expected cis_in_dim={self._cis_dim}, got {int(sample.site_choice0_features.shape[1])}."
            )
        if int(sample.isoform_features.shape[1]) != self._iso_dim:
            raise ValueError(
                f"Expected iso_in_dim={self._iso_dim}, got {int(sample.isoform_features.shape[1])}."
            )
        if int(sample.unk_features.shape[0]) != self._unk_dim:
            raise ValueError(
                f"Expected unk_in_dim={self._unk_dim}, got {int(sample.unk_features.shape[0])}."
            )

        rbp_vec: np.ndarray | None = None
        if self._use_rbp:
            if descriptor is None:
                raise ValueError(f"{self.model_name}.predict_sample requires a PerturbationDescriptor.")
            rbp_vec = _rbp_trans_features(descriptor)
            if rbp_vec.shape[0] != self._rbp_dim:
                raise ValueError(f"Expected RBP feature dim {self._rbp_dim}, got {rbp_vec.shape[0]}.")

        max_d = self.config.max_abs_delta
        k_total = sample.likelihoods.n_isoforms
        k_known = k_total - 1 if sample.has_unk else k_total
        m_sites = int(sample.b_tilde.shape[1])
        n_pairs = len(sample.active_pairs)

        if m_sites > 0:
            site_mat = np.vstack([self._build_site_row(sample, m, rbp_vec) for m in range(m_sites)])
            raw_h = site_mat @ self._site_beta
            delta_h = _clamp_delta(raw_h, max_d)
        else:
            delta_h = np.zeros((0,), dtype=np.float64)

        delta_j = np.zeros((n_pairs,), dtype=np.float64)

        iso_feats = np.asarray(sample.isoform_features, dtype=np.float64)
        raw_iso = iso_feats @ self._iso_beta
        if k_known > 1:
            raw_iso = raw_iso - float(np.mean(raw_iso))
        else:
            raw_iso = np.zeros((k_known,), dtype=np.float64)
        delta_iso = _clamp_delta(raw_iso, max_d)

        known_delta = delta_iso + (sample.b_tilde @ delta_h if m_sites > 0 else 0.0)
        if sample.has_unk:
            unk_row = self._build_unk_row(sample, rbp_vec)
            delta_unk = float(np.clip(float(unk_row @ self._unk_beta), -max_d, max_d))
            total_delta = np.concatenate([known_delta, np.array([delta_unk], dtype=np.float64)])
        else:
            total_delta = known_delta

        total_delta = _clamp_delta(total_delta, max_d)
        bio_logits = np.asarray(sample.anchor_logits, dtype=np.float64) + total_delta
        pi_bio = _softmax_float64(bio_logits)
        return BaselinePrediction(
            sample_id=sample.sample_id,
            gene_id=sample.gene_id,
            model_name=self.model_name,
            biological_logits=bio_logits,
            pi_biological=pi_bio,
            delta_h_tilde=delta_h,
            delta_j=delta_j,
        )


# ---------------------------------------------------------------------------
# Baseline 4: HelixStaticCisRBPBaseline
# ---------------------------------------------------------------------------


class HelixStaticCisRBPBaseline(_AdditiveRidgeMixin):
    """Static additive `cis + RBP` ridge baseline without FiLM `cis x trans` gating or 2D junction attention."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None:
        cfg = config if config is not None else BaselineConfig()
        if not isinstance(cfg, BaselineConfig):
            raise TypeError(f"config must be BaselineConfig or None, got {type(cfg).__name__}.")
        self.model_name = "HelixStaticCisRBPBaseline"
        self.config = cfg
        self._init_ridge_state(use_rbp=True)

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor],
    ) -> HelixStaticCisRBPBaseline:
        self._fit_ridge(train_dataset, descriptors)
        return self

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor,
    ) -> BaselinePrediction:
        return self._predict_ridge_sample(sample, descriptor)

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor],
    ) -> dict[tuple[str, str], BaselinePrediction]:
        if not isinstance(dataset, Stage2Dataset):
            raise TypeError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")
        if not isinstance(descriptors, Mapping):
            raise TypeError(f"descriptors must be a Mapping, got {type(descriptors).__name__}.")
        out: dict[tuple[str, str], BaselinePrediction] = {}
        for sample in dataset.samples:
            if sample.sample_id not in descriptors:
                raise KeyError(f"Missing PerturbationDescriptor for sample_id={sample.sample_id!r}.")
            out[(sample.sample_id, sample.gene_id)] = self.predict_sample(
                sample, descriptors[sample.sample_id]
            )
        return out


# ---------------------------------------------------------------------------
# Baseline 5: FlashzoiStaticBaseline
# ---------------------------------------------------------------------------


class FlashzoiStaticBaseline(_AdditiveRidgeMixin):
    """Sequence-only static `cis` ridge baseline (`z_trans = 0`, `Delta J = 0`) using cis features only."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None:
        cfg = config if config is not None else BaselineConfig()
        if not isinstance(cfg, BaselineConfig):
            raise TypeError(f"config must be BaselineConfig or None, got {type(cfg).__name__}.")
        self.model_name = "FlashzoiStaticBaseline"
        self.config = cfg
        self._init_ridge_state(use_rbp=False)

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> FlashzoiStaticBaseline:
        _ = descriptors
        self._fit_ridge(train_dataset, None)
        return self

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None = None,
    ) -> BaselinePrediction:
        _ = descriptor
        return self._predict_ridge_sample(sample, None)

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> dict[tuple[str, str], BaselinePrediction]:
        _ = descriptors
        if not isinstance(dataset, Stage2Dataset):
            raise TypeError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")
        return {
            (sample.sample_id, sample.gene_id): self.predict_sample(sample, None)
            for sample in dataset.samples
        }
