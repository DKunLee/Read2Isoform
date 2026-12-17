"""Chromosome-grouped 5-fold CV and non-ODE forecast baselines B0-B2 for M07 (D034, D037).

Implements the public surface specified in
`docs/m07-tokenizer-and-baselines/interface-contract-baselines.md` (v1.1, Safeguards S1-S3):
- Deterministic 5-fold chromosome-grouped cross-validation on D037 development genes (`fold = -1`
  for confirmation genes; *HNRNPD* and *ACTN4* excluded from sequence/prior fitting).
- Exact log-gamma `dirichlet_multinomial_loglik` (`Layer A`) and multinomial ceiling/gap-closed
  evaluation primitives.
- Matched baseline ladder (`B0`, `B1_uniform`, `B1`, `B1_UNK`, `B2_tier0a`, `B2`), incorporating:
  - Safeguard S1: `SeqDirectSpline(..., tier0b_iso_dim: int = D_ISO0B)` (`16`).
  - Safeguard S2: Structurally antisymmetrized site readout
    `g_{theta,t}(de, me) = 0.5 * (h_{theta,t}(de, me) - h_{theta,t}(-de, me))`
    over `b_tilde_active` (`active_site_indices`) for `< 1e-15` `0 <-> 1` label-swap invariance.
  - Safeguard S3: `ShrunkPersistenceBaseline.fit_fold` optimizes `kappa_0 > 0` on training-fold
    Day-3/Day-5 `Layer A` forecast loss (strictly decoupled from auxiliary Day-0 `p^0_g`
    cross-entropy to prevent in-sample Day-0 self-likelihood collapse `kappa_0 -> 0`).
- Paired 2,000-draw gene-bootstrap 95% CIs and prespecified Gate G1 evaluation (`M07-C4`).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.optimize as opt
import scipy.special as sp
import torch
import torch.nn.functional as F
from torch import nn

from read2iso.forecast.features import (
    D_ISO0B,
    GeneFeatureBundle,
    MotifScannerEncoder,
    collate_site_windows,
)
from read2iso.tokenizer import GeneCohortRecord, GeneTokenization, LayerACohort

BaselineName = Literal["B0", "B1_uniform", "B1", "B1_UNK", "B2_tier0a", "B2"]
FORECAST_DAYS_GSE245324: tuple[float, float] = (3.0, 5.0)
_PROB_SUM_TOL: float = 1e-6

__all__ = [
    "BaselineFitConfig",
    "BaselineName",
    "FORECAST_DAYS_GSE245324",
    "GateG1Result",
    "GeneForecastPrediction",
    "HorizonMetrics",
    "PairedBootstrapComparison",
    "PersistenceBaseline",
    "SeqDirectSpline",
    "ShrunkPersistenceBaseline",
    "assert_confirmation_masked",
    "assign_chromosome_cv_folds",
    "dirichlet_multinomial_loglik",
    "evaluate_oof_predictions",
    "is_clearly_changing_gene",
    "multinomial_loglik_and_ceiling",
    "paired_gene_bootstrap",
    "run_m07_chromosome_cv",
]


@dataclass(frozen=True)
class BaselineFitConfig:
    """Deterministic training and evaluation settings for M07 B0-B2 baselines."""

    n_folds: int = 5
    seed: int = 20261118
    b0_boundary_pseudocount: float = 0.5
    embed_dim: int = 16
    hidden_dim: int = 24
    lr: float = 3e-3
    weight_decay: float = 1e-3
    max_epochs: int = 250
    patience: int = 30
    batch_genes: int = 256
    n_bootstrap: int = 2000
    changing_tv_min: float = 0.10
    changing_rep_mult: float = 2.0
    direction_delta_min: float = 0.10
    boundary_pi_tol: float = 1e-6


@dataclass(frozen=True)
class GeneForecastPrediction:
    """Out-of-fold Day-3 and Day-5 simplex share predictions for one development gene."""

    gene_id: str
    fold: int
    pi_day3: np.ndarray
    pi_day5: np.ndarray


@dataclass(frozen=True)
class HorizonMetrics:
    """Out-of-fold metrics for one forecast horizon (`day3`, `day5`, or `combined`)."""

    horizon: Literal["day3", "day5", "combined"]
    n_genes: int
    n_changing_genes: int
    total_reads: float
    multinomial_ll_per_read: float
    ceiling_ll_per_read: float
    dm_ll_per_read: float
    gap_closed: float
    mean_ae_all: float
    mean_ae_changing: float
    mean_jsd_all: float
    direction_accuracy: float
    n_direction_tokens: int
    unk_mae_all: float
    unk_mae_has_unk: float
    unk_calibration_slope: float
    observed_unk_mean_share: float
    observed_unk_artifact_mean_share: float
    observed_unk_isoform_mean_share: float
    observed_unk_artifact_read_fraction: float
    boundary_estimate_rate: float


@dataclass(frozen=True)
class PairedBootstrapComparison:
    """Paired gene-bootstrap 95% CI comparing `candidate` minus `reference`."""

    candidate: str
    reference: str
    horizon: Literal["day3", "day5", "combined"]
    delta_multinomial_ll_per_read: float
    ci95_multinomial_ll_per_read: tuple[float, float]
    delta_dm_ll_per_read: float
    ci95_dm_ll_per_read: tuple[float, float]
    delta_gap_closed: float
    ci95_gap_closed: tuple[float, float]
    delta_mean_ae_all: float
    ci95_mean_ae_all: tuple[float, float]
    passes_strictly_positive_ll: bool


@dataclass(frozen=True)
class GateG1Result:
    """Prespecified Gate G1 evaluation summary (`M07-C4`, `D037`)."""

    passed: bool
    b2_vs_b1_day3: PairedBootstrapComparison
    b2_vs_b1_day5: PairedBootstrapComparison
    b2_vs_b1_combined: PairedBootstrapComparison
    b2_vs_b2_tier0a_combined: PairedBootstrapComparison
    metrics_by_model: Mapping[str, Mapping[str, HorizonMetrics]]


# ---------------------------------------------------------------------------
# Hygiene Guards, Fold Assignment, and Likelihood Primitives
# ---------------------------------------------------------------------------


def assert_confirmation_masked(cohort: LayerACohort) -> None:
    """Raise `ValueError` if confirmation targets are unmasked or hold finite Day-3/5 counts."""
    if not cohort.confirmation_targets_masked:
        raise ValueError("Confirmation targets must be masked (cohort.confirmation_targets_masked is False).")
    for rec in cohort.genes:
        if rec.split == "confirmation":
            if not rec.targets_masked:
                raise ValueError(
                    f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) has targets_masked=False."
                )
            if not np.isnan(rec.token_counts[3:9, :]).all():
                raise ValueError(
                    f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) contains non-NaN Day-3/5 token_counts."
                )
            if not np.isnan(rec.unk_artifact_counts[3:9]).all():
                raise ValueError(
                    f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) contains non-NaN Day-3/5 unk_artifact_counts."
                )
            if not np.isnan(rec.unk_isoform_counts[3:9]).all():
                raise ValueError(
                    f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) contains non-NaN Day-3/5 unk_isoform_counts."
                )


def assign_chromosome_cv_folds(
    cohort: LayerACohort,
    *,
    n_folds: int = 5,
) -> dict[str, int]:
    """Return greedy chromosome-balanced fold map (`0..n_folds-1` dev, `-1` confirmation)."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")

    chrom_counts: dict[str, int] = defaultdict(int)
    for rec in cohort.genes:
        if rec.split == "development":
            chrom_counts[rec.chrom] += 1
        elif rec.split != "confirmation":
            raise ValueError(f"Unknown cohort split {rec.split!r} for gene {rec.gene_id!r}.")

    if len(chrom_counts) < n_folds:
        raise ValueError(
            f"Need at least n_folds={n_folds} distinct development chromosomes, got {len(chrom_counts)}."
        )

    sorted_chroms = sorted(chrom_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    fold_loads = [0] * n_folds
    chrom_to_fold: dict[str, int] = {}
    for chrom, count in sorted_chroms:
        best_fold = min(range(n_folds), key=lambda f: fold_loads[f])
        chrom_to_fold[chrom] = best_fold
        fold_loads[best_fold] += count

    fold_map: dict[str, int] = {}
    for rec in cohort.genes:
        if rec.split == "confirmation":
            fold_map[rec.gene_id] = -1
        else:
            fold_map[rec.gene_id] = chrom_to_fold[rec.chrom]
    return fold_map


def _validate_and_compute_dm_torch(
    counts: torch.Tensor,
    probs: torch.Tensor,
    concentration: torch.Tensor,
) -> torch.Tensor:
    """Compute differentiable float64 Dirichlet-multinomial log-likelihood in PyTorch."""
    c_t = counts.to(dtype=torch.float64)
    p_t = probs.to(dtype=torch.float64)
    phi_t = concentration.to(dtype=torch.float64)

    if c_t.ndim < 1 or c_t.shape[-1] < 1:
        raise ValueError(f"counts must have at least 1 dimension and C >= 1, got shape {tuple(c_t.shape)}.")
    if p_t.ndim < 1 or p_t.shape[-1] != c_t.shape[-1]:
        raise ValueError(
            f"probs last dimension ({p_t.shape[-1] if p_t.ndim >= 1 else None}) must match counts ({c_t.shape[-1]})."
        )
    if not torch.isfinite(phi_t).all() or (phi_t <= 0.0).any():
        raise ValueError("concentration must be finite and strictly positive.")
    if not torch.isfinite(c_t).all() or (c_t < 0.0).any():
        raise ValueError("counts must be finite and non-negative.")
    if not torch.isfinite(p_t).all() or (p_t <= 0.0).any():
        raise ValueError("probs must be finite and strictly positive.")
    if (torch.abs(p_t.sum(dim=-1) - 1.0) > _PROB_SUM_TOL).any():
        raise ValueError("probs must sum to 1.0 along the last axis within tolerance 1e-6.")

    p_b = p_t.expand_as(c_t) if p_t.shape != c_t.shape else p_t
    total_n = c_t.sum(dim=-1)
    alpha = phi_t.unsqueeze(-1) * p_b if phi_t.ndim > 0 else phi_t * p_b

    ll = (
        torch.lgamma(phi_t)
        - torch.lgamma(total_n + phi_t)
        + (torch.lgamma(c_t + alpha) - torch.lgamma(alpha)).sum(dim=-1)
    )

    # Exact mathematical identity at N = 1 (one-hot single read): lgamma cancellation -> log(pi_{c*}).
    is_single_read = (total_n == 1.0) & ((c_t == 1.0).sum(dim=-1) == 1) & ((c_t == 0.0).sum(dim=-1) == c_t.shape[-1] - 1)
    if is_single_read.any():
        single_ll = torch.where(c_t > 0.0, c_t * torch.log(p_b), c_t.new_zeros(())).sum(dim=-1)
        ll = torch.where(is_single_read, single_ll, ll)
    return ll


def _validate_and_compute_dm_numpy(
    counts: np.ndarray,
    probs: np.ndarray,
    concentration: float,
) -> np.ndarray:
    """Compute exact float64 Dirichlet-multinomial log-likelihood in NumPy/SciPy."""
    c_arr = np.asarray(counts, dtype=np.float64)
    p_arr = np.asarray(probs, dtype=np.float64)
    phi = float(concentration)

    if c_arr.ndim < 1 or c_arr.shape[-1] < 1:
        raise ValueError(f"counts must have at least 1 dimension and C >= 1, got shape {c_arr.shape}.")
    if p_arr.ndim < 1 or p_arr.shape[-1] != c_arr.shape[-1]:
        raise ValueError(
            f"probs last dimension ({p_arr.shape[-1] if p_arr.ndim >= 1 else None}) must match counts ({c_arr.shape[-1]})."
        )
    if not np.isfinite(phi) or phi <= 0.0:
        raise ValueError(f"concentration must be finite and strictly positive, got {concentration}.")
    if not np.isfinite(c_arr).all() or (c_arr < 0.0).any():
        raise ValueError("counts must be finite and non-negative.")
    if not np.isfinite(p_arr).all() or (p_arr <= 0.0).any():
        raise ValueError("probs must be finite and strictly positive.")
    if (np.abs(p_arr.sum(axis=-1) - 1.0) > _PROB_SUM_TOL).any():
        raise ValueError("probs must sum to 1.0 along the last axis within tolerance 1e-6.")

    p_b = np.broadcast_to(p_arr, c_arr.shape)
    total_n = c_arr.sum(axis=-1)
    alpha = phi * p_b

    ll = (
        sp.gammaln(phi)
        - sp.gammaln(total_n + phi)
        + np.sum(sp.gammaln(c_arr + alpha) - sp.gammaln(alpha), axis=-1)
    )
    ll = np.asarray(ll, dtype=np.float64)

    is_single_read = (
        (total_n == 1.0)
        & ((c_arr == 1.0).sum(axis=-1) == 1)
        & ((c_arr == 0.0).sum(axis=-1) == c_arr.shape[-1] - 1)
    )
    if np.any(is_single_read):
        safe_p_single = np.where(c_arr > 0.0, p_b, 1.0)
        single_ll = np.where(c_arr > 0.0, c_arr * np.log(safe_p_single), 0.0).sum(axis=-1)
        ll = np.asarray(np.where(is_single_read, single_ll, ll), dtype=np.float64)
    return ll


def dirichlet_multinomial_loglik(
    counts: torch.Tensor | np.ndarray,
    probs: torch.Tensor | np.ndarray,
    concentration: torch.Tensor | float,
) -> torch.Tensor | np.ndarray:
    """Compute exact log-gamma Dirichlet-multinomial log-likelihood (`Layer A`)."""
    if (
        isinstance(counts, torch.Tensor)
        or isinstance(probs, torch.Tensor)
        or isinstance(concentration, torch.Tensor)
    ):
        c_t = counts if isinstance(counts, torch.Tensor) else torch.as_tensor(counts, dtype=torch.float64)
        p_t = probs if isinstance(probs, torch.Tensor) else torch.as_tensor(probs, dtype=torch.float64, device=c_t.device)
        phi_t = (
            concentration
            if isinstance(concentration, torch.Tensor)
            else torch.tensor(float(concentration), dtype=torch.float64, device=c_t.device)
        )
        return _validate_and_compute_dm_torch(c_t, p_t, phi_t)
    return _validate_and_compute_dm_numpy(np.asarray(counts), np.asarray(probs), float(concentration))


def multinomial_loglik_and_ceiling(
    counts: np.ndarray,
    probs: np.ndarray,
) -> tuple[float, float, float]:
    """Return `(model_ll_sum, ceiling_ll_sum, total_reads)` across target-day replicates."""
    c_arr = np.asarray(counts, dtype=np.float64)
    if c_arr.ndim == 1:
        c_arr = c_arr.reshape(1, -1)
    if c_arr.ndim != 2 or c_arr.shape[1] < 1:
        raise ValueError(f"counts must have shape (S_t, C_g) with C_g >= 1, got {c_arr.shape}.")
    if not np.isfinite(c_arr).all() or (c_arr < 0.0).any():
        raise ValueError("counts must be finite and non-negative.")

    p_arr = np.asarray(probs, dtype=np.float64)
    if p_arr.ndim == 1:
        if p_arr.shape[0] != c_arr.shape[1]:
            raise ValueError(f"probs shape {p_arr.shape} incompatible with counts shape {c_arr.shape}.")
        p_b = np.broadcast_to(p_arr, c_arr.shape)
    elif p_arr.shape == c_arr.shape:
        p_b = p_arr
    else:
        raise ValueError(f"probs shape {p_arr.shape} incompatible with counts shape {c_arr.shape}.")

    if not np.isfinite(p_b).all() or (p_b <= 0.0).any():
        raise ValueError("probs must be finite and strictly positive.")
    if (np.abs(p_b.sum(axis=1) - 1.0) > _PROB_SUM_TOL).any():
        raise ValueError("probs must sum to 1.0 along the token axis within tolerance 1e-6.")

    total_reads = float(c_arr.sum())
    safe_p_b = np.where(c_arr > 0.0, p_b, 1.0)
    model_ll_sum = float(np.where(c_arr > 0.0, c_arr * np.log(safe_p_b), 0.0).sum())

    if total_reads <= 0.0:
        return 0.0, 0.0, 0.0

    pooled = c_arr.sum(axis=0)
    p_ceil = pooled / total_reads
    safe_p_ceil = np.where(pooled > 0.0, p_ceil, 1.0)
    ceiling_ll_sum = float(np.where(pooled > 0.0, pooled * np.log(safe_p_ceil), 0.0).sum())
    return model_ll_sum, ceiling_ll_sum, total_reads


def _mean_same_day_rep_tv(rows: np.ndarray) -> list[float]:
    """Compute pairwise total-variation distances across non-empty replicates within one day."""
    shares: list[np.ndarray] = []
    for row in rows:
        tot = float(row.sum())
        if tot > 0.0:
            shares.append(row / tot)
    tvs: list[float] = []
    for i in range(len(shares)):
        for j in range(i + 1, len(shares)):
            tvs.append(0.5 * float(np.abs(shares[i] - shares[j]).sum()))
    return tvs


def is_clearly_changing_gene(
    record: GeneCohortRecord,
    target_day: Literal[3, 5],
    *,
    tv_min: float = 0.10,
    rep_mult: float = 2.0,
) -> bool:
    """Return `True` iff Day-`t` vs. Day-0 TV >= `tv_min` and >= `rep_mult * rep_tv`."""
    if target_day == 3:
        target_rows = record.token_counts[3:6, :]
    elif target_day == 5:
        target_rows = record.token_counts[6:9, :]
    else:
        raise ValueError(f"target_day must be 3 or 5, got {target_day!r}.")

    if record.targets_masked or not np.isfinite(target_rows).all():
        raise ValueError(f"Target counts for gene {record.gene_id!r} day {target_day} are masked or non-finite.")

    day0_rows = record.token_counts[0:3, :]
    day0_pooled = np.asarray(record.day0_pooled_counts, dtype=np.float64)
    n0 = float(day0_pooled.sum())
    target_pooled = target_rows.sum(axis=0)
    nt = float(target_pooled.sum())
    if n0 <= 0.0 or nt <= 0.0:
        raise ValueError(f"Gene {record.gene_id!r} must have positive read totals on Day 0 and Day {target_day}.")

    pi0 = day0_pooled / n0
    pit = target_pooled / nt
    tv_shift = 0.5 * float(np.abs(pit - pi0).sum())

    rep_tvs = _mean_same_day_rep_tv(day0_rows) + _mean_same_day_rep_tv(target_rows)
    mean_rep_tv = float(np.mean(rep_tvs)) if rep_tvs else 0.0
    return bool(tv_shift >= tv_min and tv_shift >= rep_mult * mean_rep_tv)


# ---------------------------------------------------------------------------
# B0 & B1 Baselines (Safeguard S3)
# ---------------------------------------------------------------------------


class PersistenceBaseline:
    """B0: Empirical pooled Day-0 token shares with optional minimal boundary pseudocount."""

    def __init__(self, boundary_pseudocount: float = 0.5) -> None:
        val = float(boundary_pseudocount)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"boundary_pseudocount must be finite and >= 0, got {boundary_pseudocount}.")
        self.boundary_pseudocount = val

    def fit(self, train_records: Sequence[GeneCohortRecord]) -> PersistenceBaseline:
        """No-op fit returning `self` for API uniformity across fold runners."""
        _ = train_records
        return self

    def predict_gene(
        self,
        record: GeneCohortRecord,
        *,
        fold: int = 0,
    ) -> GeneForecastPrediction:
        """Predict constant Day-3 and Day-5 shares from `record.day0_pooled_counts`."""
        counts = np.asarray(record.day0_pooled_counts, dtype=np.float64)
        if counts.ndim != 1 or counts.shape[0] < 2:
            raise ValueError(f"Expected 1D day0_pooled_counts with C_g >= 2 for {record.gene_id!r}, got {counts.shape}.")
        if not np.isfinite(counts).all() or (counts < 0.0).any():
            raise ValueError(f"Invalid day0_pooled_counts for {record.gene_id!r}.")
        total = float(counts.sum())
        if total <= 0.0:
            raise ValueError(f"Gene {record.gene_id!r} has non-positive Day-0 read count {total}.")

        c_g = counts.shape[0]
        if self.boundary_pseudocount > 0.0 and np.any(counts <= 0.0):
            pi = (counts + self.boundary_pseudocount / float(c_g)) / (total + self.boundary_pseudocount)
        else:
            pi = counts / total
        pi = (pi / pi.sum()).astype(np.float64, copy=False)
        return GeneForecastPrediction(
            gene_id=record.gene_id,
            fold=int(fold),
            pi_day3=pi.copy(),
            pi_day5=pi.copy(),
        )


def _estimate_dm_concentration_from_replicates(train_records: Sequence[GeneCohortRecord]) -> float:
    """Estimate scalar `phi_DM > 0` on `train_records` same-day replicate triples."""
    rep_chunks: list[np.ndarray] = []
    day_prob_chunks: list[np.ndarray] = []
    row_totals_list: list[np.ndarray] = []

    for rec in train_records:
        if rec.targets_masked:
            raise ValueError(f"Cannot estimate DM concentration on masked record {rec.gene_id!r}.")
        for s0, s1 in ((0, 3), (3, 6), (6, 9)):
            tri = np.asarray(rec.token_counts[s0:s1, :], dtype=np.float64)
            if not np.isfinite(tri).all() or (tri < 0.0).any():
                raise ValueError(f"Invalid replicate counts for {rec.gene_id!r} in slice [{s0}:{s1}].")
            row_sums = tri.sum(axis=1)
            day_sum = float(row_sums.sum())
            if day_sum <= 0.0:
                continue
            p_day = np.maximum(tri.sum(axis=0) / day_sum, 1e-6)
            p_day /= p_day.sum()
            rep_chunks.append(tri.ravel())
            day_prob_chunks.append(np.tile(p_day, 3))
            row_totals_list.append(row_sums)

    if not row_totals_list:
        raise ValueError("No valid replicate triples available to estimate DM concentration.")

    flat_counts = np.concatenate(rep_chunks)
    flat_probs = np.concatenate(day_prob_chunks)
    row_totals = np.concatenate(row_totals_list)
    n_rows = float(row_totals.shape[0])

    def neg_dm_ll(log_phi: float) -> float:
        phi = float(np.exp(log_phi))
        alpha = phi * flat_probs
        ll = (
            n_rows * sp.gammaln(phi)
            - float(np.sum(sp.gammaln(row_totals + phi)))
            + float(np.sum(sp.gammaln(flat_counts + alpha) - sp.gammaln(alpha)))
        )
        return -ll

    res = opt.minimize_scalar(neg_dm_ll, bounds=(0.0, float(np.log(1e4))), method="bounded")
    return float(np.clip(np.exp(float(res.x)), 1.0, 1e4))


def _compute_context_stats(
    records: Sequence[GeneCohortRecord],
    features: Mapping[str, GeneFeatureBundle],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute training-fold mean and std of 4D `gene_context`, guarding zero-variance axes."""
    ctx_mat = np.stack([features[rec.gene_id].gene_context for rec in records], axis=0).astype(np.float64)
    mean = ctx_mat.mean(axis=0)
    raw_std = ctx_mat.std(axis=0)
    std = np.where(raw_std < 1e-6, 1.0, raw_std)
    return mean, std


class ShrunkPersistenceBaseline(nn.Module):
    """B1 (`use_feature_prior=True`) or B1_uniform (`use_feature_prior=False`) shrunk Day-0 anchor.

    Safeguard S3: `fit_fold` estimates training-fold Dirichlet-multinomial concentration
    `phi_DM > 0` on `train_records` same-day replicate triples and optimizes `kappa_0 > 0`
    (plus prior parameters `theta_0` when `use_feature_prior=True`) on `train_records`'s
    training-fold Day-3 and Day-5 `Layer A` Dirichlet-multinomial forecast loss (`samples 3..8`).
    Any optional auxiliary Day-0 cross-entropy on `p^0_g(theta_0)` is strictly decoupled from
    `kappa_0` to prevent in-sample Day-0 self-likelihood collapse (`kappa_0 -> 0`). Held-out
    `predict_gene` uses only `record.day0_pooled_counts` and `features` (`tier0a_centered`,
    `gene_context`), never inspecting `record.token_counts[3:9]`.
    """

    def __init__(self, *, use_feature_prior: bool = True, iso_feature_dim: int = 14) -> None:
        super().__init__()
        if iso_feature_dim <= 0:
            raise ValueError(f"iso_feature_dim must be positive, got {iso_feature_dim}.")
        self.use_feature_prior = bool(use_feature_prior)
        self.iso_feature_dim = int(iso_feature_dim)
        self.dm_concentration_: float = 50.0

        self.raw_kappa = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        self.register_buffer("_ctx_mean", torch.zeros((4,), dtype=torch.float64))
        self.register_buffer("_ctx_std", torch.ones((4,), dtype=torch.float64))

        if self.use_feature_prior:
            self.iso_prior_linear = nn.Linear(self.iso_feature_dim, 1, bias=False, dtype=torch.float64)
            self.unk_prior_linear = nn.Linear(4, 1, bias=True, dtype=torch.float64)
            nn.init.zeros_(self.iso_prior_linear.weight)
            nn.init.zeros_(self.unk_prior_linear.weight)
            nn.init.zeros_(self.unk_prior_linear.bias)
        else:
            self.iso_prior_linear = None
            self.unk_prior_linear = None

    @property
    def kappa_0_tensor(self) -> torch.Tensor:
        """Strictly positive shrinkage concentration `kappa_0 = softplus(raw_kappa) + 1e-3`."""
        return F.softplus(self.raw_kappa) + 1e-3

    @property
    def kappa_0_value(self) -> float:
        """Scalar Python float value of `kappa_0`."""
        return float(self.kappa_0_tensor.detach().item())

    def prior_probs_tensor(
        self,
        record: GeneCohortRecord,
        features: GeneFeatureBundle,
    ) -> torch.Tensor:
        """Return strictly positive prior simplex vector `p^0_g` of shape `(C_g,)` (`float64`)."""
        k_g = len(record.isoform_ids)
        c_g = k_g + (1 if record.has_unk else 0)
        if not self.use_feature_prior:
            return torch.full((c_g,), 1.0 / float(c_g), dtype=torch.float64)

        assert self.iso_prior_linear is not None and self.unk_prior_linear is not None
        t0a = torch.as_tensor(features.tier0a_centered, dtype=torch.float64)
        a_known = self.iso_prior_linear(t0a).squeeze(-1)
        if record.has_unk:
            ctx = torch.as_tensor(features.gene_context, dtype=torch.float64)
            ctx_std = (ctx - self._ctx_mean) / self._ctx_std
            a_unk = self.unk_prior_linear(ctx_std)
            logits = torch.cat([a_known, a_unk], dim=0)
        else:
            logits = a_known
        return torch.softmax(logits, dim=-1)

    def shrunk_day0_probs_tensor(
        self,
        record: GeneCohortRecord,
        features: GeneFeatureBundle,
    ) -> torch.Tensor:
        """Return shrunk Day-0 simplex shares `(n_0 + kappa_0 * p^0) / (N_0 + kappa_0)`."""
        day0_counts = torch.as_tensor(record.day0_pooled_counts, dtype=torch.float64)
        p0 = self.prior_probs_tensor(record, features)
        kappa0 = self.kappa_0_tensor
        return (day0_counts + kappa0 * p0) / (day0_counts.sum() + kappa0)

    def fit_fold(
        self,
        train_records: Sequence[GeneCohortRecord],
        train_features: Mapping[str, GeneFeatureBundle],
        cfg: BaselineFitConfig,
    ) -> ShrunkPersistenceBaseline:
        """Fit `kappa_0 > 0` (and optional `theta_0`) on training-fold Day-3/5 forecast loss."""
        if not train_records:
            raise ValueError("train_records must not be empty.")
        for rec in train_records:
            if rec.is_encoder_train_excluded or rec.split != "development" or rec.targets_masked:
                raise ValueError(
                    f"Gene {rec.gene_id!r} is excluded or masked and cannot enter ShrunkPersistenceBaseline.fit_fold."
                )

        self.dm_concentration_ = _estimate_dm_concentration_from_replicates(train_records)
        mean_np, std_np = _compute_context_stats(train_records, train_features)
        self._ctx_mean.copy_(torch.from_numpy(mean_np))
        self._ctx_std.copy_(torch.from_numpy(std_np))

        n_genes = len(train_records)
        k_list = [len(rec.isoform_ids) for rec in train_records]
        c_list = [len(rec.token_names) for rec in train_records]
        c_max = max(c_list)

        day0_pad = torch.zeros((n_genes, c_max), dtype=torch.float64)
        tok_mask = torch.zeros((n_genes, c_max), dtype=torch.bool)
        known_mask = torch.zeros((n_genes, c_max), dtype=torch.bool)
        unk_col_idx = torch.full((n_genes,), -1, dtype=torch.long)
        has_unk_arr = torch.zeros((n_genes,), dtype=torch.bool)
        target_pad = torch.zeros((n_genes, 6, c_max), dtype=torch.float64)

        t0a_chunks: list[torch.Tensor] = []
        iso_gene_idx_chunks: list[torch.Tensor] = []
        iso_col_idx_chunks: list[torch.Tensor] = []
        ctx_std_mat = torch.zeros((n_genes, 4), dtype=torch.float64)

        for b_idx, rec in enumerate(train_records):
            k_g = k_list[b_idx]
            c_g = c_list[b_idx]
            feat = train_features[rec.gene_id]
            day0_pad[b_idx, :c_g] = torch.from_numpy(rec.day0_pooled_counts.astype(np.float64, copy=False))
            tok_mask[b_idx, :c_g] = True
            known_mask[b_idx, :k_g] = True
            if rec.has_unk:
                has_unk_arr[b_idx] = True
                unk_col_idx[b_idx] = k_g
            target_pad[b_idx, :, :c_g] = torch.from_numpy(rec.token_counts[3:9, :].astype(np.float64, copy=False))

            t0a_chunks.append(torch.from_numpy(feat.tier0a_centered.astype(np.float64, copy=False)))
            iso_gene_idx_chunks.append(torch.full((k_g,), b_idx, dtype=torch.long))
            iso_col_idx_chunks.append(torch.arange(k_g, dtype=torch.long))
            ctx = torch.from_numpy(feat.gene_context.astype(np.float64, copy=False))
            ctx_std_mat[b_idx] = (ctx - self._ctx_mean) / self._ctx_std

        n0_totals = day0_pad.sum(dim=1, keepdim=True)
        day0_shares_pad = day0_pad / torch.clamp(n0_totals, min=1.0)
        target_row_totals = target_pad.sum(dim=2)  # (G, 6)
        total_target_reads = float(target_row_totals.sum().item())
        if total_target_reads <= 0.0:
            raise ValueError("train_records has zero total Day-3/Day-5 target reads.")

        t0a_flat = torch.cat(t0a_chunks, dim=0)
        iso_gene_idx = torch.cat(iso_gene_idx_chunks, dim=0)
        iso_col_idx = torch.cat(iso_col_idx_chunks, dim=0)
        has_unk_rows = torch.nonzero(has_unk_arr, as_tuple=False).squeeze(1)
        has_unk_cols = unk_col_idx[has_unk_rows]

        phi_t = torch.tensor(self.dm_concentration_, dtype=torch.float64)
        lgamma_phi = torch.lgamma(phi_t)

        if self.use_feature_prior:
            assert self.iso_prior_linear is not None and self.unk_prior_linear is not None
            opt_params = [
                {"params": [self.raw_kappa], "weight_decay": 0.0},
                {"params": [self.iso_prior_linear.weight, self.unk_prior_linear.weight], "weight_decay": cfg.weight_decay},
                {"params": [self.unk_prior_linear.bias], "weight_decay": 0.0},
            ]
        else:
            opt_params = [{"params": [self.raw_kappa], "weight_decay": 0.0}]

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            optimizer = torch.optim.AdamW(opt_params, lr=0.05)

            for _ in range(300):
                optimizer.zero_grad(set_to_none=True)
                if self.use_feature_prior:
                    assert self.iso_prior_linear is not None and self.unk_prior_linear is not None
                    logits_pad = torch.full((n_genes, c_max), -torch.inf, dtype=torch.float64)
                    a_known = self.iso_prior_linear(t0a_flat).squeeze(-1)
                    logits_pad[iso_gene_idx, iso_col_idx] = a_known
                    if has_unk_rows.numel() > 0:
                        a_unk = self.unk_prior_linear(ctx_std_mat[has_unk_rows]).squeeze(-1)
                        logits_pad[has_unk_rows, has_unk_cols] = a_unk
                    p0_pad = torch.softmax(logits_pad, dim=1)
                else:
                    c_lens = tok_mask.sum(dim=1, keepdim=True).to(dtype=torch.float64)
                    p0_pad = torch.where(tok_mask, 1.0 / c_lens, 0.0)

                kappa0 = self.kappa_0_tensor
                pi_pad = (day0_pad + kappa0 * p0_pad) / (n0_totals + kappa0)
                pi_safe = torch.where(tok_mask, pi_pad, 1.0).unsqueeze(1)  # (G, 1, C_max)
                alpha = phi_t * pi_safe
                dm_ll = (
                    (lgamma_phi - torch.lgamma(target_row_totals + phi_t)).sum()
                    + (torch.lgamma(target_pad + alpha) - torch.lgamma(alpha)).sum()
                )
                loss = -dm_ll / total_target_reads

                if self.use_feature_prior:
                    # Safeguard S3: Auxiliary Day-0 cross-entropy on p^0_g alone, strictly decoupled from kappa_0.
                    log_p0_safe = torch.where(tok_mask, torch.log(torch.clamp(p0_pad, min=1e-30)), 0.0)
                    aux_day0_ce = -(day0_shares_pad * log_p0_safe).sum(dim=1).mean()
                    loss = loss + 0.1 * aux_day0_ce

                loss.backward()
                optimizer.step()

        return self

    def predict_gene(
        self,
        record: GeneCohortRecord,
        features: GeneFeatureBundle,
        *,
        fold: int = 0,
    ) -> GeneForecastPrediction:
        """Predict shrunk Day-0 shares `(n_{g,c}(0) + kappa_0 * p^0_{g,c}) / (N_g(0) + kappa_0)`."""
        with torch.no_grad():
            pi_t = self.shrunk_day0_probs_tensor(record, features)
            pi_np = pi_t.cpu().numpy().astype(np.float64, copy=True)
            pi_np /= pi_np.sum()
        return GeneForecastPrediction(
            gene_id=record.gene_id,
            fold=int(fold),
            pi_day3=pi_np.copy(),
            pi_day5=pi_np.copy(),
        )


# ---------------------------------------------------------------------------
# SeqDirectSpline (`B1_UNK`, `B2_tier0a`, `B2` — Safeguards S1, S2, S3)
# ---------------------------------------------------------------------------


@dataclass
class _PackedGeneBatchData:
    """Pre-packed `torch.float64` tensors for vectorized CPU training/validation."""

    n_genes: int
    c_max: int
    day0_pad: torch.Tensor
    n0_totals: torch.Tensor
    tok_mask: torch.Tensor
    has_unk_rows: torch.Tensor
    has_unk_cols: torch.Tensor
    target_pad: torch.Tensor
    target_row_totals: torch.Tensor
    total_target_reads: float
    t0a_flat: torch.Tensor
    t0b_iso_flat: torch.Tensor
    iso_gene_idx: torch.Tensor
    iso_col_idx: torch.Tensor
    iso_counts_inv: torch.Tensor
    ctx_std_mat: torch.Tensor
    site_raw_0: torch.Tensor
    site_raw_1: torch.Tensor
    edge_iso_idx: torch.Tensor
    edge_site_idx: torch.Tensor
    edge_b_val: torch.Tensor


class SeqDirectSpline(nn.Module):
    """Direct two-horizon (`Day 3`, `Day 5`) non-ODE forecast model (`B1_UNK`, `B2_tier0a`, `B2`).

    Mode controls active feature pathways (`R10` matched ablation ladder):
    - `variant="B1_UNK"`: Shrunk Day-0 anchor + 4D Day-0 gene-context `UNK` shift only
      (`w_iso = 0, w_site = 0`).
    - `variant="B2_tier0a"`: Adds within-gene centered `Tier 0a` isoform features + centered
      Day-0 log-share.
    - `variant="B2"`: Adds `Tier 0b` `MotifScannerEncoder` structurally odd-symmetric site
      contrasts over `b_tilde_active` (`active_site_indices`) (`Safeguard S2`):
      `g_{theta,t}(delta_e, mean_e) = 0.5 * (`
      `h_{theta,t}(delta_e, mean_e) - h_{theta,t}(-delta_e, mean_e))`
      plus within-gene centered `Tier 0b` isoform features
      (`tier0b_iso_dim = D_ISO0B = 16`, `Safeguard S1`) across all usable genes.
    Output layers are zero-initialized so epoch-0 predictions equal Shrunk Persistence (`B1`),
    and shrinkage `kappa_0 > 0` follows `Safeguard S3` training-fold forecast-loss fitting.
    """

    def __init__(
        self,
        *,
        variant: Literal["B1_UNK", "B2_tier0a", "B2"] = "B2",
        tier0a_dim: int = 14,
        tier0b_iso_dim: int = D_ISO0B,
        gene_context_dim: int = 4,
        embed_dim: int = 16,
        hidden_dim: int = 24,
    ) -> None:
        super().__init__()
        if variant not in {"B1_UNK", "B2_tier0a", "B2"}:
            raise ValueError(f"Unsupported variant {variant!r}; expected 'B1_UNK', 'B2_tier0a', or 'B2'.")
        if tier0a_dim <= 0 or tier0b_iso_dim <= 0 or gene_context_dim <= 0 or embed_dim <= 0 or hidden_dim <= 0:
            raise ValueError("All feature, embedding, and hidden dimensions must be positive.")

        self.variant = variant
        self.tier0a_dim = int(tier0a_dim)
        self.tier0b_iso_dim = int(tier0b_iso_dim)
        self.gene_context_dim = int(gene_context_dim)
        self.embed_dim = int(embed_dim)
        self.hidden_dim = int(hidden_dim)

        self.anchor = ShrunkPersistenceBaseline(use_feature_prior=True, iso_feature_dim=self.tier0a_dim)
        self.register_buffer("_ctx_mean", torch.zeros((self.gene_context_dim,), dtype=torch.float64))
        self.register_buffer("_ctx_std", torch.ones((self.gene_context_dim,), dtype=torch.float64))

        self.unk_head = nn.Sequential(
            nn.Linear(self.gene_context_dim, self.hidden_dim, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(self.hidden_dim, 2, dtype=torch.float64),
        )
        self._zero_last_linear(self.unk_head)

        if self.variant in {"B2_tier0a", "B2"}:
            iso_in_dim = self.tier0a_dim + 1 + (self.tier0b_iso_dim if self.variant == "B2" else 0)
            self.iso_head: nn.Sequential | None = nn.Sequential(
                nn.Linear(iso_in_dim, self.hidden_dim, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 2, dtype=torch.float64),
            )
            self._zero_last_linear(self.iso_head)
        else:
            self.iso_head = None

        if self.variant == "B2":
            self.motif_encoder: MotifScannerEncoder | None = MotifScannerEncoder(
                embed_dim=self.embed_dim,
                hidden_dim=self.hidden_dim,
            )
            self.site_readout: nn.Sequential | None = nn.Sequential(
                nn.Linear(2 * self.embed_dim, self.hidden_dim, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, 2, dtype=torch.float64),
            )
            self._zero_last_linear(self.site_readout)
        else:
            self.motif_encoder = None
            self.site_readout = None

    @staticmethod
    def _zero_last_linear(seq: nn.Sequential) -> None:
        last = seq[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _site_antisymmetric_readout(
        self,
        delta_e: torch.Tensor,
        mean_e: torch.Tensor,
    ) -> torch.Tensor:
        """Safeguard S2: `0.5 * (h_t(de, me) - h_t(-de, me))` over `(M_act, embed_dim)` -> `(M_act, 2)`."""
        assert self.site_readout is not None
        h_pos = self.site_readout(torch.cat([delta_e, mean_e], dim=-1))
        h_neg = self.site_readout(torch.cat([-delta_e, mean_e], dim=-1))
        return 0.5 * (h_pos - h_neg)

    def forward_gene(
        self,
        record: GeneCohortRecord,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(pi_day3, pi_day5)` tensors of shape `(C_g,)` (`torch.float64`, sum `1.0`)."""
        k_g = len(record.isoform_ids)
        if features.tier0a_centered.shape != (k_g, self.tier0a_dim):
            raise ValueError(
                f"Expected tier0a_centered shape {(k_g, self.tier0a_dim)}, got {features.tier0a_centered.shape}."
            )
        if features.gene_context.shape != (self.gene_context_dim,):
            raise ValueError(
                f"Expected gene_context shape {(self.gene_context_dim,)}, got {features.gene_context.shape}."
            )
        if self.variant == "B2" and features.tier0b_iso_centered.shape != (k_g, self.tier0b_iso_dim):
            raise ValueError(
                f"Expected tier0b_iso_centered shape {(k_g, self.tier0b_iso_dim)}, "
                f"got {features.tier0b_iso_centered.shape}."
            )

        pi0_shrunk = self.anchor.shrunk_day0_probs_tensor(record, features)
        eta0 = torch.log(pi0_shrunk)
        eta0_known = eta0[:k_g]
        eta0_known_c = eta0_known - eta0_known.mean()

        ctx = torch.as_tensor(features.gene_context, dtype=torch.float64)
        ctx_std = (ctx - self._ctx_mean) / self._ctx_std
        unk_delta = self.unk_head(ctx_std)  # (2,)

        if self.variant == "B1_UNK":
            known_delta = eta0.new_zeros((k_g, 2))
        else:
            assert self.iso_head is not None
            t0a = torch.as_tensor(features.tier0a_centered, dtype=torch.float64)
            iso_parts = [t0a, eta0_known_c.unsqueeze(1)]
            if self.variant == "B2":
                t0b = torch.as_tensor(features.tier0b_iso_centered, dtype=torch.float64)
                iso_parts.insert(1, t0b)
            raw_iso = self.iso_head(torch.cat(iso_parts, dim=1))
            known_delta = raw_iso - raw_iso.mean(dim=0, keepdim=True)

            if self.variant == "B2" and len(tokenization.active_site_indices) > 0:
                assert self.motif_encoder is not None
                active_wins = [features.site_windows[m] for m in tokenization.active_site_indices]
                c0_batch, c1_batch = collate_site_windows(active_wins, device=eta0.device)
                delta_e, mean_e = self.motif_encoder(c0_batch, c1_batch)
                g_site = self._site_antisymmetric_readout(delta_e, mean_e)  # (M_act, 2)
                b_act = torch.as_tensor(tokenization.b_tilde_active, dtype=torch.float64, device=eta0.device)
                raw_site = b_act @ g_site  # (K_g, 2)
                known_delta = known_delta + (raw_site - raw_site.mean(dim=0, keepdim=True))

        if record.has_unk:
            delta_all = torch.cat([known_delta, unk_delta.unsqueeze(0)], dim=0)  # (C_g, 2)
        else:
            delta_all = known_delta

        logits_3 = eta0 + delta_all[:, 0]
        logits_5 = eta0 + delta_all[:, 1]
        return torch.softmax(logits_3, dim=-1), torch.softmax(logits_5, dim=-1)

    def _precompute_site_raw(
        self,
        records: Sequence[GeneCohortRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Extract deterministic `(M_act, D_MOTIF)` raw motif features once per gene."""
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.variant != "B2" or self.motif_encoder is None:
            return out

        all_wins = []
        slices: list[tuple[str, int, int]] = []
        offset = 0
        for rec in records:
            tok = tokenizations[rec.gene_id]
            feat = features[rec.gene_id]
            m_act = len(tok.active_site_indices)
            if m_act > 0:
                for m in tok.active_site_indices:
                    all_wins.append(feat.site_windows[m])
                slices.append((rec.gene_id, offset, offset + m_act))
                offset += m_act

        if all_wins:
            c0_b, c1_b = collate_site_windows(all_wins, device="cpu")
            with torch.no_grad():
                raw0 = self.motif_encoder.extract_raw_features(c0_b)
                raw1 = self.motif_encoder.extract_raw_features(c1_b)
            for gid, s0, s1 in slices:
                out[gid] = (raw0[s0:s1], raw1[s0:s1])
        return out

    def _pack_records(
        self,
        records: Sequence[GeneCohortRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        precomputed_site_raw: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> _PackedGeneBatchData:
        """Pre-pack variable-size genes into contiguous `float64` batch tensors."""
        n_genes = len(records)
        c_list = [len(rec.token_names) for rec in records]
        c_max = max(c_list)

        day0_pad = torch.zeros((n_genes, c_max), dtype=torch.float64)
        tok_mask = torch.zeros((n_genes, c_max), dtype=torch.bool)
        has_unk_arr = torch.zeros((n_genes,), dtype=torch.bool)
        unk_col_idx = torch.full((n_genes,), -1, dtype=torch.long)
        target_pad = torch.zeros((n_genes, 6, c_max), dtype=torch.float64)

        t0a_chunks: list[torch.Tensor] = []
        t0b_chunks: list[torch.Tensor] = []
        iso_gene_chunks: list[torch.Tensor] = []
        iso_col_chunks: list[torch.Tensor] = []
        iso_counts_inv = torch.zeros((n_genes, 1), dtype=torch.float64)
        ctx_std_mat = torch.zeros((n_genes, self.gene_context_dim), dtype=torch.float64)

        active_site_wins = []
        pre_raw0_chunks: list[torch.Tensor] = []
        pre_raw1_chunks: list[torch.Tensor] = []
        edge_iso_chunks: list[torch.Tensor] = []
        edge_site_chunks: list[torch.Tensor] = []
        edge_b_chunks: list[torch.Tensor] = []
        iso_offset = 0
        site_offset = 0

        for b_idx, rec in enumerate(records):
            k_g = len(rec.isoform_ids)
            c_g = len(rec.token_names)
            feat = features[rec.gene_id]
            tok = tokenizations[rec.gene_id]

            day0_pad[b_idx, :c_g] = torch.from_numpy(rec.day0_pooled_counts.astype(np.float64, copy=False))
            tok_mask[b_idx, :c_g] = True
            if rec.has_unk:
                has_unk_arr[b_idx] = True
                unk_col_idx[b_idx] = k_g
            target_pad[b_idx, :, :c_g] = torch.from_numpy(rec.token_counts[3:9, :].astype(np.float64, copy=False))

            t0a_chunks.append(torch.from_numpy(feat.tier0a_centered.astype(np.float64, copy=False)))
            t0b_chunks.append(torch.from_numpy(feat.tier0b_iso_centered.astype(np.float64, copy=False)))
            iso_gene_chunks.append(torch.full((k_g,), b_idx, dtype=torch.long))
            iso_col_chunks.append(torch.arange(k_g, dtype=torch.long))
            iso_counts_inv[b_idx, 0] = 1.0 / float(k_g)

            ctx = torch.from_numpy(feat.gene_context.astype(np.float64, copy=False))
            ctx_std_mat[b_idx] = (ctx - self._ctx_mean) / self._ctx_std

            if self.variant == "B2" and len(tok.active_site_indices) > 0:
                m_act = len(tok.active_site_indices)
                if precomputed_site_raw is not None and rec.gene_id in precomputed_site_raw:
                    r0, r1 = precomputed_site_raw[rec.gene_id]
                    pre_raw0_chunks.append(r0)
                    pre_raw1_chunks.append(r1)
                else:
                    for m in tok.active_site_indices:
                        active_site_wins.append(feat.site_windows[m])
                b_act = torch.from_numpy(tok.b_tilde_active.astype(np.float64, copy=False))
                k_grid = torch.arange(iso_offset, iso_offset + k_g, dtype=torch.long).unsqueeze(1).expand(k_g, m_act)
                s_grid = torch.arange(site_offset, site_offset + m_act, dtype=torch.long).unsqueeze(0).expand(k_g, m_act)
                edge_iso_chunks.append(k_grid.reshape(-1))
                edge_site_chunks.append(s_grid.reshape(-1))
                edge_b_chunks.append(b_act.reshape(-1))
                site_offset += m_act

            iso_offset += k_g

        n0_totals = day0_pad.sum(dim=1, keepdim=True)
        has_unk_rows = torch.nonzero(has_unk_arr, as_tuple=False).squeeze(1)
        has_unk_cols = unk_col_idx[has_unk_rows]
        target_row_totals = target_pad.sum(dim=2)
        total_target_reads = float(target_row_totals.sum().item())

        if self.variant == "B2" and pre_raw0_chunks:
            site_raw_0 = torch.cat(pre_raw0_chunks, dim=0)
            site_raw_1 = torch.cat(pre_raw1_chunks, dim=0)
            edge_iso_idx = torch.cat(edge_iso_chunks, dim=0)
            edge_site_idx = torch.cat(edge_site_chunks, dim=0)
            edge_b_val = torch.cat(edge_b_chunks, dim=0)
        elif self.variant == "B2" and active_site_wins:
            assert self.motif_encoder is not None
            c0_b, c1_b = collate_site_windows(active_site_wins, device="cpu")
            with torch.no_grad():
                site_raw_0 = self.motif_encoder.extract_raw_features(c0_b)
                site_raw_1 = self.motif_encoder.extract_raw_features(c1_b)
            edge_iso_idx = torch.cat(edge_iso_chunks, dim=0)
            edge_site_idx = torch.cat(edge_site_chunks, dim=0)
            edge_b_val = torch.cat(edge_b_chunks, dim=0)
        else:
            d_motif = self.motif_encoder.raw_feature_dim if self.motif_encoder is not None else 24
            site_raw_0 = torch.zeros((0, d_motif), dtype=torch.float64)
            site_raw_1 = torch.zeros((0, d_motif), dtype=torch.float64)
            edge_iso_idx = torch.zeros((0,), dtype=torch.long)
            edge_site_idx = torch.zeros((0,), dtype=torch.long)
            edge_b_val = torch.zeros((0,), dtype=torch.float64)

        return _PackedGeneBatchData(
            n_genes=n_genes,
            c_max=c_max,
            day0_pad=day0_pad,
            n0_totals=n0_totals,
            tok_mask=tok_mask,
            has_unk_rows=has_unk_rows,
            has_unk_cols=has_unk_cols,
            target_pad=target_pad,
            target_row_totals=target_row_totals,
            total_target_reads=total_target_reads,
            t0a_flat=torch.cat(t0a_chunks, dim=0),
            t0b_iso_flat=torch.cat(t0b_chunks, dim=0),
            iso_gene_idx=torch.cat(iso_gene_chunks, dim=0),
            iso_col_idx=torch.cat(iso_col_chunks, dim=0),
            iso_counts_inv=iso_counts_inv,
            ctx_std_mat=ctx_std_mat,
            site_raw_0=site_raw_0,
            site_raw_1=site_raw_1,
            edge_iso_idx=edge_iso_idx,
            edge_site_idx=edge_site_idx,
            edge_b_val=edge_b_val,
        )

    def _batched_nll_loss(self, packed: _PackedGeneBatchData, phi_dm: float) -> torch.Tensor:
        """Compute batched Day-3/Day-5 negative DM log-likelihood per read."""
        b_size = packed.n_genes
        k_sum = packed.t0a_flat.shape[0]

        # 1. Anchor Day-0 log-probabilities
        assert self.anchor.iso_prior_linear is not None and self.anchor.unk_prior_linear is not None
        prior_logits = torch.full((b_size, packed.c_max), -torch.inf, dtype=torch.float64)
        a_known = self.anchor.iso_prior_linear(packed.t0a_flat).squeeze(-1)
        prior_logits[packed.iso_gene_idx, packed.iso_col_idx] = a_known
        if packed.has_unk_rows.numel() > 0:
            a_unk = self.anchor.unk_prior_linear(packed.ctx_std_mat[packed.has_unk_rows]).squeeze(-1)
            prior_logits[packed.has_unk_rows, packed.has_unk_cols] = a_unk
        p0_pad = torch.softmax(prior_logits, dim=1)

        kappa0 = self.anchor.kappa_0_tensor
        pi0_pad = (packed.day0_pad + kappa0 * p0_pad) / (packed.n0_totals + kappa0)
        eta0_pad = torch.where(packed.tok_mask, torch.log(torch.clamp(pi0_pad, min=1e-300)), -torch.inf)
        eta0_known = eta0_pad[packed.iso_gene_idx, packed.iso_col_idx]

        # Center eta0_known within each gene
        eta0_means = torch.zeros((b_size,), dtype=torch.float64)
        eta0_means.index_add_(0, packed.iso_gene_idx, eta0_known)
        eta0_means = eta0_means * packed.iso_counts_inv.squeeze(1)
        eta0_known_c = eta0_known - eta0_means[packed.iso_gene_idx]

        # 2. Temporal deltas (Day 3, Day 5)
        unk_delta = self.unk_head(packed.ctx_std_mat)  # (B, 2)

        if self.variant == "B1_UNK":
            known_delta = eta0_known.new_zeros((k_sum, 2))
        else:
            assert self.iso_head is not None
            iso_parts = [packed.t0a_flat, eta0_known_c.unsqueeze(1)]
            if self.variant == "B2":
                iso_parts.insert(1, packed.t0b_iso_flat)
            raw_iso = self.iso_head(torch.cat(iso_parts, dim=1))
            iso_means = torch.zeros((b_size, 2), dtype=torch.float64)
            iso_means.index_add_(0, packed.iso_gene_idx, raw_iso)
            iso_means = iso_means * packed.iso_counts_inv
            known_delta = raw_iso - iso_means[packed.iso_gene_idx]

            if self.variant == "B2" and packed.site_raw_0.shape[0] > 0:
                assert self.motif_encoder is not None
                e0 = self.motif_encoder.net(packed.site_raw_0)
                e1 = self.motif_encoder.net(packed.site_raw_1)
                de = e1 - e0
                me = 0.5 * (e1 + e0)
                g_site = self._site_antisymmetric_readout(de, me)  # (M_sum, 2)

                edge_contrib = packed.edge_b_val.unsqueeze(1) * g_site[packed.edge_site_idx]
                raw_site = torch.zeros((k_sum, 2), dtype=torch.float64)
                raw_site.index_add_(0, packed.edge_iso_idx, edge_contrib)

                site_means = torch.zeros((b_size, 2), dtype=torch.float64)
                site_means.index_add_(0, packed.iso_gene_idx, raw_site)
                site_means = site_means * packed.iso_counts_inv
                known_delta = known_delta + (raw_site - site_means[packed.iso_gene_idx])

        delta_pad = torch.zeros((b_size, 2, packed.c_max), dtype=torch.float64)
        delta_pad[packed.iso_gene_idx, :, packed.iso_col_idx] = known_delta
        if packed.has_unk_rows.numel() > 0:
            delta_pad[packed.has_unk_rows, :, packed.has_unk_cols] = unk_delta[packed.has_unk_rows]

        logits_pad = eta0_pad.unsqueeze(1) + delta_pad  # (B, 2, C_max)
        pi_h = torch.softmax(logits_pad, dim=2)  # (B, 2, C_max)

        # Expand Day 3 to replicates 0..2 and Day 5 to replicates 3..5 -> (B, 6, C_max)
        pi_reps = torch.cat(
            [pi_h[:, 0:1, :].expand(b_size, 3, packed.c_max), pi_h[:, 1:2, :].expand(b_size, 3, packed.c_max)],
            dim=1,
        )
        safe_mask = packed.tok_mask.unsqueeze(1).expand(b_size, 6, packed.c_max)
        pi_safe = torch.where(safe_mask, pi_reps, 1.0)
        alpha = phi_dm * pi_safe
        phi_t = torch.tensor(phi_dm, dtype=torch.float64)
        lgamma_phi = torch.lgamma(phi_t)
        dm_ll = (
            (lgamma_phi - torch.lgamma(packed.target_row_totals + phi_t)).sum()
            + (torch.lgamma(packed.target_pad + alpha) - torch.lgamma(alpha)).sum()
        )
        return -dm_ll / packed.total_target_reads

    def fit_fold(
        self,
        train_records: Sequence[GeneCohortRecord],
        val_records: Sequence[GeneCohortRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        cfg: BaselineFitConfig,
    ) -> dict[str, float]:
        """Fit model parameters on `train_records` with early stopping on inner `val_records`."""
        if not train_records:
            raise ValueError("train_records must not be empty.")
        for rec in list(train_records) + list(val_records):
            if rec.is_encoder_train_excluded or rec.split != "development" or rec.targets_masked:
                raise ValueError(
                    f"Gene {rec.gene_id!r} is excluded or masked and cannot enter SeqDirectSpline.fit_fold."
                )

        # Fit Day-0 anchor (`B1`) on train_records so epoch 0 matches B1 (< 1e-15).
        self.anchor.fit_fold(train_records, features, cfg)
        self._ctx_mean.copy_(self.anchor._ctx_mean)
        self._ctx_std.copy_(self.anchor._ctx_std)

        # Reset output heads to zero for exact epoch-0 equivalence with B1.
        self._zero_last_linear(self.unk_head)
        if self.iso_head is not None:
            self._zero_last_linear(self.iso_head)
        if self.site_readout is not None:
            self._zero_last_linear(self.site_readout)

        phi_dm = self.anchor.dm_concentration_
        pre_train_raw = self._precompute_site_raw(train_records, tokenizations, features)
        packed_train = self._pack_records(train_records, tokenizations, features, pre_train_raw)
        packed_val = self._pack_records(val_records, tokenizations, features) if val_records else None

        # Split train_records into mini-batches if larger than cfg.batch_genes for better Adam steps.
        use_minibatch = packed_train.n_genes > cfg.batch_genes

        def eval_nll(packed_data: _PackedGeneBatchData) -> float:
            with torch.no_grad():
                return float(self._batched_nll_loss(packed_data, phi_dm).item())

        eval_target = packed_val if packed_val is not None else packed_train
        best_val_nll = eval_nll(eval_target)
        best_epoch = 0
        best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
        epochs_no_improve = 0

        weight_params: list[nn.Parameter] = []
        bias_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name == "anchor.raw_kappa" or name.endswith(".bias"):
                bias_params.append(param)
            else:
                weight_params.append(param)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            optimizer = torch.optim.AdamW(
                [
                    {"params": weight_params, "weight_decay": cfg.weight_decay},
                    {"params": bias_params, "weight_decay": 0.0},
                ],
                lr=cfg.lr,
            )

            if use_minibatch:
                rng = np.random.default_rng(cfg.seed)
                n_tr = len(train_records)
                n_schedules = 4
                mini_schedules: list[list[_PackedGeneBatchData]] = []
                for _ in range(n_schedules):
                    perm = rng.permutation(n_tr)
                    epoch_batches: list[_PackedGeneBatchData] = []
                    for start in range(0, n_tr, cfg.batch_genes):
                        batch_idx = perm[start : start + cfg.batch_genes]
                        batch_recs = [train_records[int(i)] for i in batch_idx]
                        epoch_batches.append(self._pack_records(batch_recs, tokenizations, features, pre_train_raw))
                    mini_schedules.append(epoch_batches)

            for epoch in range(1, cfg.max_epochs + 1):
                if not use_minibatch:
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._batched_nll_loss(packed_train, phi_dm)
                    loss.backward()
                    optimizer.step()
                else:
                    for packed_b in mini_schedules[(epoch - 1) % n_schedules]:
                        optimizer.zero_grad(set_to_none=True)
                        loss = self._batched_nll_loss(packed_b, phi_dm)
                        loss.backward()
                        optimizer.step()

                val_nll = eval_nll(eval_target)
                if val_nll < best_val_nll - 1e-12:
                    best_val_nll = val_nll
                    best_epoch = epoch
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= cfg.patience:
                        break

        self.load_state_dict(best_state)
        final_train_nll = eval_nll(packed_train)
        return {
            "best_epoch": float(best_epoch),
            "best_val_nll": float(best_val_nll),
            "train_nll": float(final_train_nll),
            "kappa_0": float(self.anchor.kappa_0_value),
            "dm_concentration": float(phi_dm),
        }

    def predict_gene(
        self,
        record: GeneCohortRecord,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
        *,
        fold: int = 0,
    ) -> GeneForecastPrediction:
        """Predict out-of-fold Day-3 and Day-5 simplex shares from Day-0 + static features."""
        with torch.no_grad():
            pi3_t, pi5_t = self.forward_gene(record, tokenization, features)
            pi3 = pi3_t.cpu().numpy().astype(np.float64, copy=True)
            pi5 = pi5_t.cpu().numpy().astype(np.float64, copy=True)
            pi3 /= pi3.sum()
            pi5 /= pi5.sum()
        return GeneForecastPrediction(
            gene_id=record.gene_id,
            fold=int(fold),
            pi_day3=pi3,
            pi_day5=pi5,
        )


# ---------------------------------------------------------------------------
# Evaluation, Paired 2,000-Draw Gene Bootstrap, and 5-Fold Chromosome CV
# ---------------------------------------------------------------------------


def _validate_eval_inputs(
    records: Sequence[GeneCohortRecord],
    predictions: Mapping[str, GeneForecastPrediction],
    b0_predictions: Mapping[str, GeneForecastPrediction] | None,
    dm_concentration: float,
) -> None:
    """Validate evaluation inputs against R16 and confirmation-masking invariants."""
    if not records:
        raise ValueError("records must not be empty.")
    if not np.isfinite(dm_concentration) or dm_concentration <= 0.0:
        raise ValueError(f"dm_concentration must be finite and positive, got {dm_concentration}.")
    for rec in records:
        if rec.split == "confirmation" or rec.targets_masked:
            raise ValueError(f"Evaluation records must not include confirmation or masked gene {rec.gene_id!r}.")
        if not np.isfinite(rec.token_counts[3:9, :]).all():
            raise ValueError(f"Gene {rec.gene_id!r} contains non-finite target counts.")
        if rec.gene_id not in predictions:
            raise ValueError(f"Missing prediction for gene {rec.gene_id!r}.")
        if b0_predictions is not None and rec.gene_id not in b0_predictions:
            raise ValueError(f"Missing B0 reference prediction for gene {rec.gene_id!r}.")


def _jsd_nats(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon divergence in nats between simplex distributions `p` and `q`."""
    m = 0.5 * (p + q)
    safe_m = np.where(m > 0.0, m, 1.0)
    log_m = np.log(safe_m)
    kl_pm = float(np.where(p > 0.0, p * (np.log(np.where(p > 0.0, p, 1.0)) - log_m), 0.0).sum())
    kl_qm = float(np.where(q > 0.0, q * (np.log(np.where(q > 0.0, q, 1.0)) - log_m), 0.0).sum())
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def _horizon_slice(target_day: Literal[3, 5]) -> slice:
    return slice(3, 6) if target_day == 3 else slice(6, 9)


def evaluate_oof_predictions(
    records: Sequence[GeneCohortRecord],
    predictions: Mapping[str, GeneForecastPrediction],
    *,
    b0_predictions: Mapping[str, GeneForecastPrediction],
    dm_concentration: float,
    cfg: BaselineFitConfig,
) -> Mapping[str, HorizonMetrics]:
    """Compute `day3`, `day5`, and `combined` out-of-fold `HorizonMetrics` on dev genes."""
    _validate_eval_inputs(records, predictions, b0_predictions, dm_concentration)

    day_items: dict[int, dict[str, list[float]]] = {}
    changing_gene_flags: dict[int, list[bool]] = {}

    for day in (3, 5):
        sl = _horizon_slice(day)
        mn_ll_list: list[float] = []
        ceil_ll_list: list[float] = []
        b0_ll_list: list[float] = []
        dm_ll_list: list[float] = []
        reads_list: list[float] = []
        ae_list: list[float] = []
        jsd_list: list[float] = []
        changing_list: list[bool] = []
        dir_correct = 0
        dir_total = 0
        unk_obs_list: list[float] = []
        unk_pred_list: list[float] = []
        unk_has_list: list[bool] = []
        unk_art_share_list: list[float] = []
        unk_iso_share_list: list[float] = []
        unk_art_reads_total = 0.0
        unk_all_reads_total = 0.0
        boundary_hits = 0

        for rec in records:
            counts_t = np.asarray(rec.token_counts[sl, :], dtype=np.float64)
            pred = predictions[rec.gene_id]
            b0_pred = b0_predictions[rec.gene_id]
            pi_hat = pred.pi_day3 if day == 3 else pred.pi_day5
            pi_b0 = b0_pred.pi_day3 if day == 3 else b0_pred.pi_day5

            mn_sum, ceil_sum, n_reads = multinomial_loglik_and_ceiling(counts_t, pi_hat)
            b0_sum, _, _ = multinomial_loglik_and_ceiling(counts_t, pi_b0)
            dm_sum = float(np.sum(dirichlet_multinomial_loglik(counts_t, pi_hat, dm_concentration)))

            mn_ll_list.append(mn_sum)
            ceil_ll_list.append(ceil_sum)
            b0_ll_list.append(b0_sum)
            dm_ll_list.append(dm_sum)
            reads_list.append(n_reads)

            pooled_t = counts_t.sum(axis=0)
            pi_obs = pooled_t / n_reads
            ae_list.append(float(np.mean(np.abs(pi_hat - pi_obs))))
            jsd_list.append(_jsd_nats(pi_obs, pi_hat))

            is_chg = is_clearly_changing_gene(
                rec,
                day,
                tv_min=cfg.changing_tv_min,
                rep_mult=cfg.changing_rep_mult,
            )
            changing_list.append(is_chg)

            pi0 = np.asarray(rec.day0_pooled_counts, dtype=np.float64)
            pi0 = pi0 / float(pi0.sum())
            obs_delta = pi_obs - pi0
            pred_delta = pi_hat - pi0
            sig_mask = np.abs(obs_delta) >= cfg.direction_delta_min
            if np.any(sig_mask):
                dir_total += int(sig_mask.sum())
                dir_correct += int(np.sum((obs_delta[sig_mask] * pred_delta[sig_mask]) > 0.0))

            if rec.has_unk:
                obs_unk = float(pooled_t[-1] / n_reads)
                pred_unk = float(pi_hat[-1])
                art_reads = float(rec.unk_artifact_counts[sl].sum())
                iso_reads = float(rec.unk_isoform_counts[sl].sum())
                unk_art_share = art_reads / n_reads
                unk_iso_share = iso_reads / n_reads
                unk_art_reads_total += art_reads
                unk_all_reads_total += art_reads + iso_reads
            else:
                obs_unk = 0.0
                pred_unk = 0.0
                unk_art_share = 0.0
                unk_iso_share = 0.0

            unk_obs_list.append(obs_unk)
            unk_pred_list.append(pred_unk)
            unk_has_list.append(bool(rec.has_unk))
            unk_art_share_list.append(unk_art_share)
            unk_iso_share_list.append(unk_iso_share)

            if float(np.min(pi_hat)) < cfg.boundary_pi_tol:
                boundary_hits += 1

        changing_gene_flags[day] = changing_list
        day_items[day] = {
            "mn_ll": mn_ll_list,
            "ceil_ll": ceil_ll_list,
            "b0_ll": b0_ll_list,
            "dm_ll": dm_ll_list,
            "reads": reads_list,
            "ae": ae_list,
            "jsd": jsd_list,
            "dir_correct": [float(dir_correct)],
            "dir_total": [float(dir_total)],
            "unk_obs": unk_obs_list,
            "unk_pred": unk_pred_list,
            "unk_has": [1.0 if h else 0.0 for h in unk_has_list],
            "unk_art_share": unk_art_share_list,
            "unk_iso_share": unk_iso_share_list,
            "unk_art_reads": [unk_art_reads_total],
            "unk_all_reads": [unk_all_reads_total],
            "boundary_hits": [float(boundary_hits)],
        }

    def summarize_horizon(h_name: Literal["day3", "day5", "combined"]) -> HorizonMetrics:
        days = (3,) if h_name == "day3" else ((5,) if h_name == "day5" else (3, 5))
        mn_sum = sum(sum(day_items[d]["mn_ll"]) for d in days)
        ceil_sum = sum(sum(day_items[d]["ceil_ll"]) for d in days)
        b0_sum = sum(sum(day_items[d]["b0_ll"]) for d in days)
        dm_sum = sum(sum(day_items[d]["dm_ll"]) for d in days)
        tot_reads = sum(sum(day_items[d]["reads"]) for d in days)
        if tot_reads <= 0.0:
            raise ValueError(f"Zero total reads for horizon {h_name!r}.")

        mn_pr = mn_sum / tot_reads
        ceil_pr = ceil_sum / tot_reads
        b0_pr = b0_sum / tot_reads
        dm_pr = dm_sum / tot_reads
        denom = ceil_pr - b0_pr
        if denom <= 1e-12:
            raise ValueError(
                f"Degenerate gap_closed denominator (LL_ceiling={ceil_pr:.8f} <= LL_B0={b0_pr:.8f}) on {h_name!r}."
            )
        gap_closed = (mn_pr - b0_pr) / denom

        ae_all_vals = [v for d in days for v in day_items[d]["ae"]]
        jsd_vals = [v for d in days for v in day_items[d]["jsd"]]
        chg_mask = [flag for d in days for flag in changing_gene_flags[d]]
        ae_chg_vals = [ae for ae, flag in zip(ae_all_vals, chg_mask, strict=True) if flag]

        if h_name == "combined":
            n_changing = sum(
                1 for idx in range(len(records)) if changing_gene_flags[3][idx] or changing_gene_flags[5][idx]
            )
        else:
            n_changing = sum(1 for flag in changing_gene_flags[days[0]] if flag)

        d_corr = int(sum(day_items[d]["dir_correct"][0] for d in days))
        d_tot = int(sum(day_items[d]["dir_total"][0] for d in days))
        dir_acc = float(d_corr / d_tot) if d_tot > 0 else float("nan")

        u_obs = np.array([v for d in days for v in day_items[d]["unk_obs"]], dtype=np.float64)
        u_pred = np.array([v for d in days for v in day_items[d]["unk_pred"]], dtype=np.float64)
        u_has = np.array([v > 0.5 for d in days for v in day_items[d]["unk_has"]], dtype=bool)
        u_art_share = np.array([v for d in days for v in day_items[d]["unk_art_share"]], dtype=np.float64)
        u_iso_share = np.array([v for d in days for v in day_items[d]["unk_iso_share"]], dtype=np.float64)

        unk_mae_all = float(np.mean(np.abs(u_pred - u_obs)))
        unk_mae_has = float(np.mean(np.abs(u_pred[u_has] - u_obs[u_has]))) if np.any(u_has) else float("nan")

        var_pred = float(np.var(u_pred))
        if var_pred < 1e-12:
            unk_slope = float("nan")
        else:
            cov_xy = float(np.mean((u_pred - np.mean(u_pred)) * (u_obs - np.mean(u_obs))))
            unk_slope = cov_xy / var_pred

        art_reads = sum(day_items[d]["unk_art_reads"][0] for d in days)
        all_unk_reads = sum(day_items[d]["unk_all_reads"][0] for d in days)
        art_frac = float(art_reads / all_unk_reads) if all_unk_reads > 0.0 else float("nan")

        b_hits = sum(day_items[d]["boundary_hits"][0] for d in days)
        n_obs = float(len(records) * len(days))

        return HorizonMetrics(
            horizon=h_name,
            n_genes=len(records),
            n_changing_genes=n_changing,
            total_reads=float(tot_reads),
            multinomial_ll_per_read=float(mn_pr),
            ceiling_ll_per_read=float(ceil_pr),
            dm_ll_per_read=float(dm_pr),
            gap_closed=float(gap_closed),
            mean_ae_all=float(np.mean(ae_all_vals)),
            mean_ae_changing=float(np.mean(ae_chg_vals)) if ae_chg_vals else float("nan"),
            mean_jsd_all=float(np.mean(jsd_vals)),
            direction_accuracy=dir_acc,
            n_direction_tokens=d_tot,
            unk_mae_all=unk_mae_all,
            unk_mae_has_unk=unk_mae_has,
            unk_calibration_slope=unk_slope,
            observed_unk_mean_share=float(np.mean(u_obs)),
            observed_unk_artifact_mean_share=float(np.mean(u_art_share)),
            observed_unk_isoform_mean_share=float(np.mean(u_iso_share)),
            observed_unk_artifact_read_fraction=art_frac,
            boundary_estimate_rate=float(b_hits / n_obs),
        )

    return {
        "day3": summarize_horizon("day3"),
        "day5": summarize_horizon("day5"),
        "combined": summarize_horizon("combined"),
    }


def paired_gene_bootstrap(
    records: Sequence[GeneCohortRecord],
    candidate_preds: Mapping[str, GeneForecastPrediction],
    reference_preds: Mapping[str, GeneForecastPrediction],
    *,
    b0_preds: Mapping[str, GeneForecastPrediction],
    candidate_name: str,
    reference_name: str,
    dm_concentration: float,
    cfg: BaselineFitConfig,
) -> Mapping[str, PairedBootstrapComparison]:
    """Compute paired 2,000-draw gene-bootstrap 95% CIs across `day3`, `day5`, and `combined`."""
    _validate_eval_inputs(records, candidate_preds, b0_preds, dm_concentration)
    _validate_eval_inputs(records, reference_preds, None, dm_concentration)

    n_genes = len(records)
    per_day: dict[int, dict[str, np.ndarray]] = {}
    for day in (3, 5):
        sl = _horizon_slice(day)
        reads = np.empty((n_genes,), dtype=np.float64)
        mn_cand = np.empty((n_genes,), dtype=np.float64)
        mn_ref = np.empty((n_genes,), dtype=np.float64)
        mn_b0 = np.empty((n_genes,), dtype=np.float64)
        mn_ceil = np.empty((n_genes,), dtype=np.float64)
        dm_cand = np.empty((n_genes,), dtype=np.float64)
        dm_ref = np.empty((n_genes,), dtype=np.float64)
        ae_cand = np.empty((n_genes,), dtype=np.float64)
        ae_ref = np.empty((n_genes,), dtype=np.float64)

        for idx, rec in enumerate(records):
            counts_t = np.asarray(rec.token_counts[sl, :], dtype=np.float64)
            c_pred = candidate_preds[rec.gene_id]
            r_pred = reference_preds[rec.gene_id]
            b_pred = b0_preds[rec.gene_id]

            pi_c = c_pred.pi_day3 if day == 3 else c_pred.pi_day5
            pi_r = r_pred.pi_day3 if day == 3 else r_pred.pi_day5
            pi_b = b_pred.pi_day3 if day == 3 else b_pred.pi_day5

            c_ll, ceil_ll, n_r = multinomial_loglik_and_ceiling(counts_t, pi_c)
            r_ll, _, _ = multinomial_loglik_and_ceiling(counts_t, pi_r)
            b_ll, _, _ = multinomial_loglik_and_ceiling(counts_t, pi_b)

            reads[idx] = n_r
            mn_cand[idx] = c_ll
            mn_ref[idx] = r_ll
            mn_b0[idx] = b_ll
            mn_ceil[idx] = ceil_ll
            dm_cand[idx] = float(np.sum(dirichlet_multinomial_loglik(counts_t, pi_c, dm_concentration)))
            dm_ref[idx] = float(np.sum(dirichlet_multinomial_loglik(counts_t, pi_r, dm_concentration)))

            pi_obs = counts_t.sum(axis=0) / n_r
            ae_cand[idx] = float(np.mean(np.abs(pi_c - pi_obs)))
            ae_ref[idx] = float(np.mean(np.abs(pi_r - pi_obs)))

        per_day[day] = {
            "reads": reads,
            "mn_cand": mn_cand,
            "mn_ref": mn_ref,
            "mn_b0": mn_b0,
            "mn_ceil": mn_ceil,
            "dm_cand": dm_cand,
            "dm_ref": dm_ref,
            "ae_cand": ae_cand,
            "ae_ref": ae_ref,
        }

    # Pre-generate bootstrap weights once per comparison so day3/day5/combined share identical draws.
    rng = np.random.default_rng(cfg.seed)
    n_boot = int(cfg.n_bootstrap)
    if n_boot < 1:
        raise ValueError(f"n_bootstrap must be >= 1, got {n_boot}.")

    out: dict[str, PairedBootstrapComparison] = {}
    boot_indices_chunks: list[np.ndarray] = []
    chunk_size = 500
    for start in range(0, n_boot, chunk_size):
        sz = min(chunk_size, n_boot - start)
        boot_indices_chunks.append(rng.integers(0, n_genes, size=(sz, n_genes), dtype=np.int32))

    for h_name in ("day3", "day5", "combined"):
        if h_name == "day3":
            d = per_day[3]
            reads = d["reads"]
            d_mn = d["mn_cand"] - d["mn_ref"]
            d_dm = d["dm_cand"] - d["dm_ref"]
            denom_vec = d["mn_ceil"] - d["mn_b0"]
            d_ae = d["ae_cand"] - d["ae_ref"]
        elif h_name == "day5":
            d = per_day[5]
            reads = d["reads"]
            d_mn = d["mn_cand"] - d["mn_ref"]
            d_dm = d["dm_cand"] - d["dm_ref"]
            denom_vec = d["mn_ceil"] - d["mn_b0"]
            d_ae = d["ae_cand"] - d["ae_ref"]
        else:
            d3, d5 = per_day[3], per_day[5]
            reads = d3["reads"] + d5["reads"]
            d_mn = (d3["mn_cand"] + d5["mn_cand"]) - (d3["mn_ref"] + d5["mn_ref"])
            d_dm = (d3["dm_cand"] + d5["dm_cand"]) - (d3["dm_ref"] + d5["dm_ref"])
            denom_vec = (d3["mn_ceil"] + d5["mn_ceil"]) - (d3["mn_b0"] + d5["mn_b0"])
            d_ae = 0.5 * ((d3["ae_cand"] - d3["ae_ref"]) + (d5["ae_cand"] - d5["ae_ref"]))

        tot_reads = float(reads.sum())
        if tot_reads <= 0.0:
            raise ValueError(f"Zero total reads for horizon {h_name!r}.")
        tot_denom = float(denom_vec.sum())
        denom_pr = tot_denom / tot_reads
        if denom_pr <= 1e-12:
            raise ValueError(
                f"Degenerate ceiling - B0 denominator (per-read={denom_pr:.8e} <= 1e-12) on {h_name!r}."
            )

        point_mn = float(d_mn.sum() / tot_reads)
        point_dm = float(d_dm.sum() / tot_reads)
        point_gap = float(d_mn.sum() / tot_denom)
        point_ae = float(d_ae.mean())

        boot_mn = np.empty((n_boot,), dtype=np.float64)
        boot_dm = np.empty((n_boot,), dtype=np.float64)
        boot_gap = np.empty((n_boot,), dtype=np.float64)
        boot_ae = np.empty((n_boot,), dtype=np.float64)

        pos = 0
        for idx_chunk in boot_indices_chunks:
            sz = idx_chunk.shape[0]
            r_sum = reads[idx_chunk].sum(axis=1)
            mn_sum = d_mn[idx_chunk].sum(axis=1)
            dm_sum = d_dm[idx_chunk].sum(axis=1)
            den_sum = denom_vec[idx_chunk].sum(axis=1)
            den_pr = den_sum / np.where(r_sum > 0.0, r_sum, 1.0)
            valid_den = (r_sum > 0.0) & (den_pr > 1e-12)
            boot_mn[pos : pos + sz] = mn_sum / r_sum
            boot_dm[pos : pos + sz] = dm_sum / r_sum
            boot_gap[pos : pos + sz] = np.where(valid_den, mn_sum / np.where(valid_den, den_sum, 1.0), np.nan)
            boot_ae[pos : pos + sz] = d_ae[idx_chunk].mean(axis=1)
            pos += sz

        ci_mn = (float(np.percentile(boot_mn, 2.5)), float(np.percentile(boot_mn, 97.5)))
        ci_dm = (float(np.percentile(boot_dm, 2.5)), float(np.percentile(boot_dm, 97.5)))
        if np.any(np.isfinite(boot_gap)):
            ci_gap = (float(np.nanpercentile(boot_gap, 2.5)), float(np.nanpercentile(boot_gap, 97.5)))
        else:
            ci_gap = (float("nan"), float("nan"))
        ci_ae = (float(np.percentile(boot_ae, 2.5)), float(np.percentile(boot_ae, 97.5)))

        out[h_name] = PairedBootstrapComparison(
            candidate=candidate_name,
            reference=reference_name,
            horizon=h_name,
            delta_multinomial_ll_per_read=point_mn,
            ci95_multinomial_ll_per_read=ci_mn,
            delta_dm_ll_per_read=point_dm,
            ci95_dm_ll_per_read=ci_dm,
            delta_gap_closed=point_gap,
            ci95_gap_closed=ci_gap,
            delta_mean_ae_all=point_ae,
            ci95_mean_ae_all=ci_ae,
            passes_strictly_positive_ll=bool(ci_mn[0] > 0.0 and ci_dm[0] > 0.0),
        )

    return out


def _select_inner_val_split(
    train_pool: Sequence[GeneCohortRecord],
) -> tuple[list[GeneCohortRecord], list[GeneCohortRecord]]:
    """Deterministically hold out 1 chromosome group from `train_pool` for inner early stopping."""
    chrom_counts: dict[str, int] = defaultdict(int)
    for rec in train_pool:
        chrom_counts[rec.chrom] += 1
    if len(chrom_counts) < 2:
        return list(train_pool), []

    sorted_chroms = sorted(chrom_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    val_chrom = sorted_chroms[len(sorted_chroms) // 2][0]
    inner_train = [rec for rec in train_pool if rec.chrom != val_chrom]
    inner_val = [rec for rec in train_pool if rec.chrom == val_chrom]
    return inner_train, inner_val


def _run_m07_chromosome_cv_with_artifacts(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    cfg: BaselineFitConfig,
) -> tuple[
    GateG1Result,
    dict[str, dict[str, GeneForecastPrediction]],
    dict[str, int],
    float,
    list[dict[str, object]],
]:
    """Run full 5-fold CV and return `(GateG1Result, oof_preds, fold_map, common_phi_dm, fold_summaries)`."""
    assert_confirmation_masked(cohort)
    fold_map = assign_chromosome_cv_folds(cohort, n_folds=cfg.n_folds)

    dev_records = [rec for rec in cohort.genes if rec.split == "development"]
    if not dev_records:
        raise ValueError("LayerACohort contains no development-split genes.")
    for rec in dev_records:
        if rec.gene_id not in tokenizations:
            raise KeyError(f"Missing GeneTokenization for development gene {rec.gene_id!r}.")
        if rec.gene_id not in features:
            raise KeyError(f"Missing GeneFeatureBundle for development gene {rec.gene_id!r}.")

    model_names: tuple[BaselineName, ...] = ("B0", "B1_uniform", "B1", "B1_UNK", "B2_tier0a", "B2")
    oof_preds: dict[str, dict[str, GeneForecastPrediction]] = {name: {} for name in model_names}
    fold_dm_phis: list[float] = []
    fold_summaries: list[dict[str, object]] = []

    for fold in range(cfg.n_folds):
        val_eval_records = [rec for rec in dev_records if fold_map[rec.gene_id] == fold]
        train_pool = [
            rec
            for rec in dev_records
            if fold_map[rec.gene_id] != fold and not rec.is_encoder_train_excluded
        ]
        if not val_eval_records or not train_pool:
            raise ValueError(f"Fold {fold} has empty train_pool ({len(train_pool)}) or val_eval ({len(val_eval_records)}).")

        inner_train, inner_val = _select_inner_val_split(train_pool)

        b0 = PersistenceBaseline(cfg.b0_boundary_pseudocount).fit(train_pool)
        b1_uni = ShrunkPersistenceBaseline(use_feature_prior=False).fit_fold(train_pool, features, cfg)
        b1 = ShrunkPersistenceBaseline(use_feature_prior=True).fit_fold(train_pool, features, cfg)
        fold_dm_phis.append(b1.dm_concentration_)

        b1_unk = SeqDirectSpline(variant="B1_UNK", embed_dim=cfg.embed_dim, hidden_dim=cfg.hidden_dim)
        b1_unk_info = b1_unk.fit_fold(inner_train, inner_val, tokenizations, features, cfg)

        b2_t0a = SeqDirectSpline(variant="B2_tier0a", embed_dim=cfg.embed_dim, hidden_dim=cfg.hidden_dim)
        b2_t0a_info = b2_t0a.fit_fold(inner_train, inner_val, tokenizations, features, cfg)

        b2 = SeqDirectSpline(variant="B2", embed_dim=cfg.embed_dim, hidden_dim=cfg.hidden_dim)
        b2_info = b2.fit_fold(inner_train, inner_val, tokenizations, features, cfg)

        for rec in val_eval_records:
            gid = rec.gene_id
            tok = tokenizations[gid]
            feat = features[gid]
            oof_preds["B0"][gid] = b0.predict_gene(rec, fold=fold)
            oof_preds["B1_uniform"][gid] = b1_uni.predict_gene(rec, feat, fold=fold)
            oof_preds["B1"][gid] = b1.predict_gene(rec, feat, fold=fold)
            oof_preds["B1_UNK"][gid] = b1_unk.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["B2_tier0a"][gid] = b2_t0a.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["B2"][gid] = b2.predict_gene(rec, tok, feat, fold=fold)

        fold_summaries.append(
            {
                "fold": fold,
                "n_train_pool": len(train_pool),
                "n_inner_train": len(inner_train),
                "n_inner_val": len(inner_val),
                "n_eval": len(val_eval_records),
                "dm_concentration": float(b1.dm_concentration_),
                "b1_uniform_kappa0": float(b1_uni.kappa_0_value),
                "b1_kappa0": float(b1.kappa_0_value),
                "b1_unk": b1_unk_info,
                "b2_tier0a": b2_t0a_info,
                "b2": b2_info,
            }
        )

    common_dm_phi = float(np.mean(fold_dm_phis))
    metrics_by_model: dict[str, Mapping[str, HorizonMetrics]] = {
        name: evaluate_oof_predictions(
            dev_records,
            oof_preds[name],
            b0_predictions=oof_preds["B0"],
            dm_concentration=common_dm_phi,
            cfg=cfg,
        )
        for name in model_names
    }

    b2_vs_b1 = paired_gene_bootstrap(
        dev_records,
        oof_preds["B2"],
        oof_preds["B1"],
        b0_preds=oof_preds["B0"],
        candidate_name="B2",
        reference_name="B1",
        dm_concentration=common_dm_phi,
        cfg=cfg,
    )
    b2_vs_t0a = paired_gene_bootstrap(
        dev_records,
        oof_preds["B2"],
        oof_preds["B2_tier0a"],
        b0_preds=oof_preds["B0"],
        candidate_name="B2",
        reference_name="B2_tier0a",
        dm_concentration=common_dm_phi,
        cfg=cfg,
    )

    passed = bool(
        b2_vs_b1["combined"].passes_strictly_positive_ll and b2_vs_b1["day5"].passes_strictly_positive_ll
    )
    result = GateG1Result(
        passed=passed,
        b2_vs_b1_day3=b2_vs_b1["day3"],
        b2_vs_b1_day5=b2_vs_b1["day5"],
        b2_vs_b1_combined=b2_vs_b1["combined"],
        b2_vs_b2_tier0a_combined=b2_vs_t0a["combined"],
        metrics_by_model=metrics_by_model,
    )
    return result, oof_preds, fold_map, common_dm_phi, fold_summaries


def run_m07_chromosome_cv(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    cfg: BaselineFitConfig,
) -> GateG1Result:
    """Execute full 5-fold chromosome-grouped CV across `B0-B2` and evaluate Gate G1."""
    result, _, _, _, _ = _run_m07_chromosome_cv_with_artifacts(cohort, tokenizations, features, cfg)
    return result
