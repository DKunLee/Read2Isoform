"""Stage 3 perturbation operators, isoform-rewired PPI feedback, and selective reliability (`M15-T2`, `D037`/`D038`/`D044`/`D045`).

Implements:
  1. `pava_isotonic_regression` & `evaluate_pava`: exact deterministic `O(N)` Pool Adjacent
     Violators Algorithm (PAVA) in `float64` with weighted-mean duplicate-`x` merging and flat
     endpoint clamping.
  2. `project_logits_to_simplex` & `compute_systema_pearson_delta_pert`: numerically stable
     `float64` simplex projection and exact Systema `Pearson Delta_pert` referenced to the
     per-gene `Perturbed Mean` (`mu_obs`), where predicting `ctrl_pi + mu_obs` returns `0.0`.
  3. `Zo1IsoOperator`: closed-form 2-stage diagonal + reduced-rank ridge operator (`Zo-1 Eq. 7–9`)
     with `Axis C` basal-scaled cross-context transfer (`clip(4*p*(1-p), 0.1, 1.0)`) and `Axis P`
     Empirical-Bayes kernel-mass-shrunk (`num / (den + tau)`) PPI neighbor retrieval, supporting
     apples-to-apples comparison of `K_iso` vs. leak-free gene `STRING v12`.
  4. `Iso2StructPpiFeedbackModel`: dynamic isoform-rewired PPI residual feedback atop `Stage 2`
     biological predictions (`train`-only fit, `val`-only hyperparameter selection, zero treated-count
     leakage at predict time, `include_nuisance=False`, exact simplex projection, `< 1e-12`
     determinism and site-swap invariance).
  5. `SelectiveReliabilityHead`: parsimonious 5-fold cross-fit ridge (`||pred_res||`,
     `log1p(axis_p_mass)`, `is_donor_free`) + PAVA isotonic calibration onto `[0, 1]`, always
     reporting single-feature `||pred_res||` alongside the calibrated head.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata, spearmanr

from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage2.baselines import BaselinePrediction, _empirical_centered_log_props
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.eval_gs2 import _empirical_isoform_proportions, _jensen_shannon_divergence
from read2iso.stage3.ppi_rewire import (
    GeneIsoformPpiKernel,
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _set_attrs,
)

STAGE3_FEEDBACK_TOL: float = 1e-12

_SITE_PROJ_REG: float = 1e-8
_STD_FLOOR: float = 1e-8
_DEGEN_NORM_TOL: float = 1e-12
_PERT_SUFFIX_RE = re.compile(
    r"(?:_|-)(?:kd|ko|oe|crispri|crispra|crispr|shrna|sirna|aso|pert|knockdown|knockout|overexpression)$",
    flags=re.IGNORECASE,
)

__all__ = [
    "STAGE3_FEEDBACK_TOL",
    "Iso2StructFeedbackConfig",
    "Iso2StructPpiFeedbackModel",
    "ReliabilityFeatures",
    "ReliabilityHeadConfig",
    "ReliabilityPrediction",
    "SelectivePredictionCurve",
    "SelectiveReliabilityHead",
    "Zo1IsoOperator",
    "Zo1IsoOperatorConfig",
    "Zo1OperatorDiagnostics",
    "compute_systema_pearson_delta_pert",
    "evaluate_pava",
    "pava_isotonic_regression",
    "project_logits_to_simplex",
]


# ---------------------------------------------------------------------------
# Private validation & numerical helpers
# ---------------------------------------------------------------------------


def _require_float_grid(
    values: object, name: str, *, min_value: float = 0.0, min_exclusive: bool = False
) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence) or len(values) == 0:
        raise ValueError(f"{name} must be a non-empty sequence of finite floats.")
    return tuple(_require_finite_float(v, f"{name} item", min_value=min_value, min_exclusive=min_exclusive) for v in values)


def _project_known_delta_to_sites(b_tilde: np.ndarray, known_delta: np.ndarray) -> np.ndarray:
    b_arr = np.asarray(b_tilde, dtype=np.float64)
    m_sites = int(b_arr.shape[1]) if b_arr.ndim == 2 else 0
    if m_sites == 0:
        return np.zeros((0,), dtype=np.float64)
    gram = b_arr.T @ b_arr + _SITE_PROJ_REG * np.eye(m_sites, dtype=np.float64)
    return np.asarray(np.linalg.solve(gram, b_arr.T @ np.asarray(known_delta, dtype=np.float64)), dtype=np.float64)


def _center_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    centered = arr - float(np.mean(arr))
    return (centered - float(np.mean(centered))).astype(np.float64, copy=False)


def _build_gene_lookup(gene_ids: Sequence[str]) -> tuple[dict[str, int], dict[str, int]]:
    exact: dict[str, int] = {}
    norm_counts: dict[str, int] = defaultdict(int)
    norm_first: dict[str, int] = {}
    for idx, gid in enumerate(gene_ids):
        cleaned = _require_non_empty_str(gid, "gene_ids item")
        if cleaned in exact:
            raise ValueError(f"Duplicate gene_id {cleaned!r} in gene_ids.")
        exact[cleaned] = idx
        for key in {cleaned.upper(), strip_ensembl_version(cleaned), strip_ensembl_version(cleaned).upper()}:
            norm_counts[key] += 1
            norm_first[key] = idx
    return exact, {k: v for k, v in norm_first.items() if norm_counts[k] == 1}


def _resolve_gene_id_to_index(identifier: str, exact: Mapping[str, int], unique_norm: Mapping[str, int]) -> int | None:
    cleaned = identifier.strip()
    if cleaned in exact:
        return exact[cleaned]
    for cand in (cleaned.upper(), strip_ensembl_version(cleaned), strip_ensembl_version(cleaned).upper()):
        if cand in unique_norm:
            return unique_norm[cand]
    return None


def _resolve_perturbation_to_gene_index(
    perturbation_id: str,
    exact: Mapping[str, int],
    unique_norm: Mapping[str, int],
) -> int | None:
    cleaned = perturbation_id.strip()
    if not cleaned:
        return None
    direct = _resolve_gene_id_to_index(cleaned, exact, unique_norm)
    if direct is not None:
        return direct
    stripped = _PERT_SUFFIX_RE.sub("", cleaned).strip()
    if stripped and stripped != cleaned:
        idx = _resolve_gene_id_to_index(stripped, exact, unique_norm)
        if idx is not None:
            return idx
    for sep in ("_", "-"):
        if sep in cleaned:
            head = cleaned.split(sep, 1)[0].strip()
            if head:
                idx = _resolve_gene_id_to_index(head, exact, unique_norm)
                if idx is not None:
                    return idx
    return None


@dataclass(frozen=True)
class _PpiNeighborIndex:
    kernel: np.ndarray
    exact_gene_idx: Mapping[str, int]
    norm_gene_idx: Mapping[str, int]
    res_by_pg: Mapping[tuple[str, str], np.ndarray]
    train_perts_by_gene: Mapping[str, tuple[str, ...]]
    train_genes_by_pert: Mapping[str, tuple[str, ...]]
    pert_to_gene_idx: Mapping[str, int | None]


def _build_ppi_neighbor_index(
    kernel: np.ndarray,
    exact_idx: Mapping[str, int],
    norm_idx: Mapping[str, int],
    res_by_pg: Mapping[tuple[str, str], np.ndarray],
) -> _PpiNeighborIndex:
    perts_by_gene: dict[str, list[str]] = defaultdict(list)
    genes_by_pert: dict[str, list[str]] = defaultdict(list)
    for pert, gid in res_by_pg:
        perts_by_gene[gid].append(pert)
        genes_by_pert[pert].append(gid)
    return _PpiNeighborIndex(
        kernel=kernel,
        exact_gene_idx=exact_idx,
        norm_gene_idx=norm_idx,
        res_by_pg=res_by_pg,
        train_perts_by_gene={g: tuple(sorted(ps)) for g, ps in perts_by_gene.items()},
        train_genes_by_pert={p: tuple(sorted(gs)) for p, gs in genes_by_pert.items()},
        pert_to_gene_idx={p: _resolve_perturbation_to_gene_index(p, exact_idx, norm_idx) for p in sorted(genes_by_pert)},
    )


def _sum_pert_ppi_neighbors(
    index: _PpiNeighborIndex, pert: str, gid: str, k_total: int
) -> tuple[np.ndarray, float]:
    num = np.zeros((k_total,), dtype=np.float64)
    den = 0.0
    idx_p = _resolve_perturbation_to_gene_index(pert, index.exact_gene_idx, index.norm_gene_idx)
    if idx_p is None or gid not in index.train_perts_by_gene:
        return num, den
    for p_train in index.train_perts_by_gene[gid]:
        idx_q = None if p_train == pert else index.pert_to_gene_idx.get(p_train)
        if idx_q is None or idx_q == idx_p:
            continue
        k_pq = float(index.kernel[idx_p, idx_q])
        neighbor = index.res_by_pg[(p_train, gid)]
        if k_pq > 0.0 and neighbor.shape[0] == k_total:
            num += k_pq * neighbor
            den += k_pq
    return num, den


def _sum_gene_ppi_neighbors(
    index: _PpiNeighborIndex,
    pert: str,
    gid: str,
    k_total: int,
    mu_by_gene: Mapping[str, np.ndarray] | None,
    include_neighbor_mu: bool,
) -> tuple[np.ndarray, float]:
    num = np.zeros((k_total,), dtype=np.float64)
    den = 0.0
    idx_g = _resolve_gene_id_to_index(gid, index.exact_gene_idx, index.norm_gene_idx)
    if idx_g is None or pert not in index.train_genes_by_pert:
        return num, den
    for g_train in index.train_genes_by_pert[pert]:
        idx_gp = None if g_train == gid else _resolve_gene_id_to_index(g_train, index.exact_gene_idx, index.norm_gene_idx)
        if idx_gp is None or idx_gp == idx_g:
            continue
        k_gg = float(index.kernel[idx_g, idx_gp])
        neighbor = index.res_by_pg[(pert, g_train)]
        if k_gg > 0.0 and neighbor.shape[0] == k_total:
            n_mu = mu_by_gene.get(g_train) if (include_neighbor_mu and mu_by_gene is not None) else None
            vec = neighbor + n_mu if (n_mu is not None and n_mu.shape[0] == k_total) else neighbor
            num += k_gg * vec
            den += k_gg
    return num, den


def _retrieve_ppi_neighbor_sum(
    index: _PpiNeighborIndex,
    *,
    pert: str,
    gid: str,
    k_total: int,
    mu_by_gene: Mapping[str, np.ndarray] | None = None,
    include_neighbor_mu: bool = False,
) -> tuple[np.ndarray, float]:
    """Accumulate symmetric PPI kernel-weighted neighbor vectors across perturbation and target-gene neighbors."""
    num_p, den_p = _sum_pert_ppi_neighbors(index, pert, gid, k_total)
    num_g, den_g = _sum_gene_ppi_neighbors(index, pert, gid, k_total, mu_by_gene, include_neighbor_mu)
    return num_p + num_g, float(den_p + den_g)


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = np.asarray(a, dtype=np.float64).ravel(), np.asarray(b, dtype=np.float64).ravel()
    if a64.size < 2 or a64.shape != b64.shape:
        return 0.0
    ac, bc = a64 - float(np.mean(a64)), b64 - float(np.mean(b64))
    norm_a, norm_b = float(np.linalg.norm(ac)), float(np.linalg.norm(bc))
    if norm_a <= _DEGEN_NORM_TOL or norm_b <= _DEGEN_NORM_TOL:
        return 0.0
    corr = float(np.dot(ac, bc) / (norm_a * norm_b))
    return 0.0 if not math.isfinite(corr) else float(min(1.0, max(-1.0, corr)))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x64, y64 = np.asarray(x, dtype=np.float64).ravel(), np.asarray(y, dtype=np.float64).ravel()
    if x64.size < 2 or x64.shape != y64.shape:
        return 0.0
    if float(np.std(x64)) <= _DEGEN_NORM_TOL or float(np.std(y64)) <= _DEGEN_NORM_TOL:
        return 0.0
    rho = float(spearmanr(x64, y64).statistic)
    return 0.0 if not math.isfinite(rho) else float(min(1.0, max(-1.0, rho)))


def _compute_auroc_binary(scores: np.ndarray, positives: np.ndarray) -> float:
    s64 = np.asarray(scores, dtype=np.float64).ravel()
    pos = np.asarray(positives, dtype=bool).ravel()
    n_pos = int(np.sum(pos))
    n_neg = int(pos.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(s64, method="average")
    u_stat = float(np.sum(ranks[pos])) - 0.5 * float(n_pos * (n_pos + 1))
    return float(min(1.0, max(0.0, u_stat / float(n_pos * n_neg))))


def _normalized_recovery_from_errors(errors: np.ndarray, baseline_errors: np.ndarray) -> float:
    base_mean = float(np.mean(baseline_errors)) if baseline_errors.size > 0 else 0.0
    if not math.isfinite(base_mean) or base_mean <= _DEGEN_NORM_TOL:
        return 0.0
    return float(1.0 - float(np.mean(errors)) / base_mean)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Zo1IsoOperatorConfig:
    """Hyperparameters for closed-form `Zo1IsoOperator` (`Zo-1 Eq. 7–11`, `D045`).

    Invariants:
        - `ridge_lambda > 0.0`, `rank_r >= 1`, `axis_p_shrinkage_tau > 0.0`.
        - `axis_c_weight >= 0.0`, `axis_p_weight >= 0.0`, `max_abs_delta > 0.0`.
    """

    ridge_lambda: float = 1.0
    rank_r: int = 8
    axis_p_shrinkage_tau: float = 1.0
    axis_c_weight: float = 0.5
    axis_p_weight: float = 0.5
    max_abs_delta: float = 6.0
    use_basal_scaling: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            ridge_lambda=_require_finite_float(self.ridge_lambda, "ridge_lambda", min_value=0.0, min_exclusive=True),
            rank_r=_require_int(self.rank_r, "rank_r", min_value=1),
            axis_p_shrinkage_tau=_require_finite_float(self.axis_p_shrinkage_tau, "axis_p_shrinkage_tau", min_value=0.0, min_exclusive=True),
            axis_c_weight=_require_finite_float(self.axis_c_weight, "axis_c_weight", min_value=0.0),
            axis_p_weight=_require_finite_float(self.axis_p_weight, "axis_p_weight", min_value=0.0),
            max_abs_delta=_require_finite_float(self.max_abs_delta, "max_abs_delta", min_value=0.0, min_exclusive=True),
            use_basal_scaling=_require_bool(self.use_basal_scaling, "use_basal_scaling"),
            seed=_require_int(self.seed, "seed"),
        )


@dataclass(frozen=True)
class Zo1OperatorDiagnostics:
    """Side-by-side JSD and exact Systema `Pearson Delta_pert` diagnostics for one `Zo1IsoOperator` kernel."""

    kernel_name: str
    n_contrasts: int
    n_donor_free_contrasts: int
    mean_axis_p_mass: float
    mean_axis_c_mass: float
    mean_jsd: float
    perturbed_mean_jsd: float
    jsd_gain_vs_perturbed_mean: float
    systema_pearson_delta_pert: float
    perturbed_mean_systema_pearson: float

    def __post_init__(self) -> None:
        nc = _require_int(self.n_contrasts, "n_contrasts", min_value=0)
        ndf = _require_int(self.n_donor_free_contrasts, "n_donor_free_contrasts", min_value=0)
        if ndf > nc:
            raise ValueError(f"n_donor_free_contrasts ({ndf}) cannot exceed n_contrasts ({nc}).")
        _set_attrs(
            self,
            kernel_name=_require_non_empty_str(self.kernel_name, "kernel_name"),
            n_contrasts=nc,
            n_donor_free_contrasts=ndf,
            mean_axis_p_mass=_require_finite_float(self.mean_axis_p_mass, "mean_axis_p_mass", min_value=0.0),
            mean_axis_c_mass=_require_finite_float(self.mean_axis_c_mass, "mean_axis_c_mass", min_value=0.0),
            mean_jsd=_require_finite_float(self.mean_jsd, "mean_jsd", min_value=0.0),
            perturbed_mean_jsd=_require_finite_float(self.perturbed_mean_jsd, "perturbed_mean_jsd", min_value=0.0),
            jsd_gain_vs_perturbed_mean=_require_finite_float(self.jsd_gain_vs_perturbed_mean, "jsd_gain_vs_perturbed_mean"),
            systema_pearson_delta_pert=_require_finite_float(self.systema_pearson_delta_pert, "systema_pearson_delta_pert", min_value=-1.0, max_value=1.0),
            perturbed_mean_systema_pearson=_require_finite_float(
                self.perturbed_mean_systema_pearson, "perturbed_mean_systema_pearson", min_value=-1.0, max_value=1.0
            ),
        )


@dataclass(frozen=True)
class Iso2StructFeedbackConfig:
    """Hyperparameters for `Iso2StructPpiFeedbackModel` (`train`-fit, `val`-selected)."""

    feedback_strength_grid: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0)
    shrinkage_tau_grid: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 5.0)
    ridge_alpha: float = 1.0
    max_abs_feedback: float = 4.0
    use_isoform_contrast_modulation: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            feedback_strength_grid=_require_float_grid(self.feedback_strength_grid, "feedback_strength_grid", min_value=0.0),
            shrinkage_tau_grid=_require_float_grid(self.shrinkage_tau_grid, "shrinkage_tau_grid", min_value=0.0, min_exclusive=True),
            ridge_alpha=_require_finite_float(self.ridge_alpha, "ridge_alpha", min_value=0.0, min_exclusive=True),
            max_abs_feedback=_require_finite_float(self.max_abs_feedback, "max_abs_feedback", min_value=0.0, min_exclusive=True),
            use_isoform_contrast_modulation=_require_bool(self.use_isoform_contrast_modulation, "use_isoform_contrast_modulation"),
            seed=_require_int(self.seed, "seed"),
        )


@dataclass(frozen=True)
class ReliabilityHeadConfig:
    """Configuration for parsimonious 5-fold cross-fit + PAVA isotonic reliability head (`D045`)."""

    n_folds: int = 5
    ridge_alpha: float = 1.0
    abstention_floor: float = 0.5
    use_extended_features: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            n_folds=_require_int(self.n_folds, "n_folds", min_value=2),
            ridge_alpha=_require_finite_float(self.ridge_alpha, "ridge_alpha", min_value=0.0, min_exclusive=True),
            abstention_floor=_require_finite_float(self.abstention_floor, "abstention_floor", min_value=0.0, max_value=1.0),
            use_extended_features=_require_bool(self.use_extended_features, "use_extended_features"),
            seed=_require_int(self.seed, "seed"),
        )


@dataclass(frozen=True)
class ReliabilityFeatures:
    """Per-contrast reliability features (zero treated-label leakage)."""

    sample_id: str
    gene_id: str
    perturbation_id: str
    pred_residual_norm: float
    axis_p_kernel_mass: float
    axis_c_kernel_mass: float
    is_donor_free: bool
    identifiability_weight: float = 1.0
    idr_risk_flag: float = 0.0

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            sample_id=_require_non_empty_str(self.sample_id, "sample_id"),
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            perturbation_id=_require_non_empty_str(self.perturbation_id, "perturbation_id"),
            pred_residual_norm=_require_finite_float(self.pred_residual_norm, "pred_residual_norm", min_value=0.0),
            axis_p_kernel_mass=_require_finite_float(self.axis_p_kernel_mass, "axis_p_kernel_mass", min_value=0.0),
            axis_c_kernel_mass=_require_finite_float(self.axis_c_kernel_mass, "axis_c_kernel_mass", min_value=0.0),
            is_donor_free=_require_bool(self.is_donor_free, "is_donor_free"),
            identifiability_weight=_require_finite_float(self.identifiability_weight, "identifiability_weight", min_value=0.0, max_value=1.0),
            idr_risk_flag=_require_finite_float(self.idr_risk_flag, "idr_risk_flag", min_value=0.0, max_value=1.0),
        )


@dataclass(frozen=True)
class ReliabilityPrediction:
    """Calibrated selective-prediction reliability output alongside single-feature `||pred_res||`."""

    sample_id: str
    gene_id: str
    calibrated_reliability: float
    norm_only_score: float
    abstain: bool

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            sample_id=_require_non_empty_str(self.sample_id, "sample_id"),
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            calibrated_reliability=_require_finite_float(self.calibrated_reliability, "calibrated_reliability", min_value=0.0, max_value=1.0),
            norm_only_score=_require_finite_float(self.norm_only_score, "norm_only_score", min_value=0.0),
            abstain=_require_bool(self.abstain, "abstain"),
        )


@dataclass(frozen=True)
class SelectivePredictionCurve:
    """Selective-prediction evaluation comparing cross-fit PAVA reliability vs. `||pred_res||` alone."""

    model_name: str
    n_points: int
    spearman_rho: float
    auroc_top_half: float
    norm_only_spearman_rho: float
    norm_only_auroc_top_half: float
    top50_recovery: float
    top25_recovery: float
    full_coverage_recovery: float
    abstention_rate: float
    retained_mean_error: float
    abstained_mean_error: float

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            model_name=_require_non_empty_str(self.model_name, "model_name"),
            n_points=_require_int(self.n_points, "n_points", min_value=1),
            spearman_rho=_require_finite_float(self.spearman_rho, "spearman_rho", min_value=-1.0, max_value=1.0),
            auroc_top_half=_require_finite_float(self.auroc_top_half, "auroc_top_half", min_value=0.0, max_value=1.0),
            norm_only_spearman_rho=_require_finite_float(self.norm_only_spearman_rho, "norm_only_spearman_rho", min_value=-1.0, max_value=1.0),
            norm_only_auroc_top_half=_require_finite_float(self.norm_only_auroc_top_half, "norm_only_auroc_top_half", min_value=0.0, max_value=1.0),
            top50_recovery=_require_finite_float(self.top50_recovery, "top50_recovery"),
            top25_recovery=_require_finite_float(self.top25_recovery, "top25_recovery"),
            full_coverage_recovery=_require_finite_float(self.full_coverage_recovery, "full_coverage_recovery"),
            abstention_rate=_require_finite_float(self.abstention_rate, "abstention_rate", min_value=0.0, max_value=1.0),
            retained_mean_error=_require_finite_float(self.retained_mean_error, "retained_mean_error", min_value=0.0),
            abstained_mean_error=_require_finite_float(self.abstained_mean_error, "abstained_mean_error", min_value=0.0),
        )


# ---------------------------------------------------------------------------
# Public Primitives: PAVA, Simplex Projection, Systema Pearson Delta_pert
# ---------------------------------------------------------------------------


def pava_isotonic_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Pool Adjacent Violators Algorithm (PAVA) returning non-decreasing `(x_knots, y_knots)`."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape or x_arr.size == 0:
        raise ValueError(f"x and y must be non-empty 1-D arrays of equal length, got {x_arr.shape} and {y_arr.shape}.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x and y must contain only finite values.")

    if sample_weight is None:
        w_arr = np.ones(x_arr.shape, dtype=np.float64)
    else:
        w_arr = np.asarray(sample_weight, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape != x_arr.shape or not np.all(np.isfinite(w_arr)) or float(np.min(w_arr)) < 0.0:
            raise ValueError("sample_weight must be a finite non-negative 1-D array matching x.")
        pos_mask = w_arr > 0.0
        if not np.any(pos_mask):
            raise ValueError("sample_weight must have strictly positive total weight.")
        x_arr, y_arr, w_arr = x_arr[pos_mask], y_arr[pos_mask], w_arr[pos_mask]

    order = np.argsort(x_arr, kind="mergesort")
    ux_list: list[float] = []
    sum_wy_list: list[float] = []
    sum_w_list: list[float] = []
    for xi, yi, wi in zip(x_arr[order], y_arr[order], w_arr[order], strict=True):
        xf, wf = float(xi), float(wi)
        if ux_list and xf == ux_list[-1]:
            sum_wy_list[-1] += wf * float(yi)
            sum_w_list[-1] += wf
        else:
            ux_list.append(xf)
            sum_wy_list.append(wf * float(yi))
            sum_w_list.append(wf)

    blocks: list[list[float | int]] = []
    for idx in range(len(ux_list)):
        blocks.append([idx, idx, sum_wy_list[idx], sum_w_list[idx]])
        while len(blocks) >= 2 and float(blocks[-2][2]) * float(blocks[-1][3]) > float(blocks[-1][2]) * float(blocks[-2][3]):
            curr = blocks.pop()
            blocks[-1][1] = curr[1]
            blocks[-1][2] = float(blocks[-1][2]) + float(curr[2])
            blocks[-1][3] = float(blocks[-1][3]) + float(curr[3])

    x_knots = np.asarray(ux_list, dtype=np.float64)
    y_knots = np.empty((len(ux_list),), dtype=np.float64)
    for start_i, end_i, sum_wy, sum_w in blocks:
        y_knots[int(start_i) : int(end_i) + 1] = float(sum_wy) / float(sum_w)
    y_knots = np.maximum.accumulate(y_knots)
    return np.ascontiguousarray(x_knots, dtype=np.float64), np.ascontiguousarray(y_knots, dtype=np.float64)


def evaluate_pava(x_new: np.ndarray, x_knots: np.ndarray, y_knots: np.ndarray) -> np.ndarray:
    """Evaluate monotone piecewise-linear PAVA curve at `x_new` with flat endpoint clamping."""
    x_arr = np.asarray(x_new, dtype=np.float64)
    xk = np.asarray(x_knots, dtype=np.float64)
    yk = np.asarray(y_knots, dtype=np.float64)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("x_new must contain only finite values.")
    if xk.ndim != 1 or yk.ndim != 1 or xk.shape != yk.shape or xk.size == 0:
        raise ValueError("x_knots and y_knots must be non-empty 1-D arrays of equal length.")
    if not (np.all(np.isfinite(xk)) and np.all(np.isfinite(yk))):
        raise ValueError("x_knots and y_knots must contain only finite values.")
    if xk.size > 1 and float(np.min(np.diff(xk))) < 0.0:
        raise ValueError("x_knots must be sorted in non-decreasing order.")
    if yk.size > 1 and float(np.min(np.diff(yk))) < -STAGE3_FEEDBACK_TOL:
        raise ValueError("y_knots must be monotonically non-decreasing.")
    return np.ascontiguousarray(np.interp(x_arr, xk, yk, left=float(yk[0]), right=float(yk[-1])), dtype=np.float64)


def project_logits_to_simplex(logits: np.ndarray) -> np.ndarray:
    """Numerically stable `float64` softmax mapping finite logits onto the probability simplex."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.size == 0 or arr.ndim == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"logits must be a finite non-empty array with ndim >= 1, got shape={arr.shape}.")
    exps = np.exp(arr - np.max(arr, axis=-1, keepdims=True))
    denom = np.sum(exps, axis=-1, keepdims=True)
    if not np.all(np.isfinite(denom)) or float(np.min(denom)) <= 0.0:
        raise ValueError("Softmax normalization produced a non-finite or non-positive denominator.")
    return np.ascontiguousarray(exps / denom, dtype=np.float64)


def _extract_systema_deltas(
    shared_keys: Sequence[tuple[str, str]],
    pred_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    obs_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    ctrl_pi_by_key: Mapping[tuple[str, str], np.ndarray],
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], np.ndarray], dict[str, list[tuple[str, str]]]]:
    delta_obs: dict[tuple[str, str], np.ndarray] = {}
    delta_pred: dict[tuple[str, str], np.ndarray] = {}
    keys_by_gene: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for key in shared_keys:
        pred_v = np.asarray(pred_pi_by_key[key], dtype=np.float64)
        obs_v = np.asarray(obs_pi_by_key[key], dtype=np.float64)
        ctrl_v = np.asarray(ctrl_pi_by_key[key], dtype=np.float64)
        if pred_v.ndim != 1 or pred_v.shape != obs_v.shape or pred_v.shape != ctrl_v.shape or pred_v.size == 0:
            raise ValueError(
                f"Invalid probability shapes for key {key!r}: pred={pred_v.shape}, obs={obs_v.shape}, ctrl={ctrl_v.shape}."
            )
        if not (np.all(np.isfinite(pred_v)) and np.all(np.isfinite(obs_v)) and np.all(np.isfinite(ctrl_v))):
            raise ValueError(f"Non-finite probability values for key {key!r}.")
        delta_obs[key] = obs_v - ctrl_v
        delta_pred[key] = pred_v - ctrl_v
        keys_by_gene[key[1]].append(key)
    return delta_obs, delta_pred, keys_by_gene


def compute_systema_pearson_delta_pert(
    pred_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    obs_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    ctrl_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    *,
    perturbation_by_key: Mapping[tuple[str, str], str] | None = None,
) -> float:
    """Compute exact simplex-projected Systema `Pearson Delta_pert` referenced to the perturbed mean.

    Invariants:
        - Let `delta_obs(s, g) = obs_pi - ctrl_pi` and `delta_pred(s, g) = pred_pi - ctrl_pi`.
        - Let `mu_obs(g)` be the per-gene mean of `delta_obs` across evaluation perturbations
          (the `Perturbed Mean` reference).
        - Systema `Pearson Delta_pert` is the mean per-perturbation (or pooled when `perturbation_by_key`
          is `None`) Pearson correlation between `(delta_pred - mu_obs)` and `(delta_obs - mu_obs)`.
        - Predicting `ctrl_pi + mu_obs` (`Perturbed Mean`) has zero residual variance and returns
          identically `0.0`.
    """
    shared_keys = sorted(set(pred_pi_by_key) & set(obs_pi_by_key) & set(ctrl_pi_by_key))
    if not shared_keys:
        raise ValueError("No shared (sample_id, gene_id) keys across pred, obs, and ctrl mappings.")

    delta_obs, delta_pred, keys_by_gene = _extract_systema_deltas(
        shared_keys, pred_pi_by_key, obs_pi_by_key, ctrl_pi_by_key
    )
    mu_obs_by_gene: dict[str, np.ndarray] = {}
    for gene_id, g_keys in keys_by_gene.items():
        first_len = delta_obs[g_keys[0]].shape[0]
        if any(delta_obs[k].shape[0] != first_len for k in g_keys):
            raise ValueError(f"Inconsistent isoform dimension across samples for gene {gene_id!r}.")
        mu_obs_by_gene[gene_id] = np.mean(np.stack([delta_obs[k] for k in g_keys], axis=0), axis=0, dtype=np.float64)

    res_obs = {k: delta_obs[k] - mu_obs_by_gene[k[1]] for k in shared_keys}
    res_pred = {k: delta_pred[k] - mu_obs_by_gene[k[1]] for k in shared_keys}

    if perturbation_by_key is None:
        return _safe_pearson(
            np.concatenate([res_pred[k] for k in shared_keys], axis=0),
            np.concatenate([res_obs[k] for k in shared_keys], axis=0),
        )

    keys_by_pert: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for key in shared_keys:
        if key not in perturbation_by_key:
            raise ValueError(f"perturbation_by_key is missing shared key {key!r}.")
        keys_by_pert[_require_non_empty_str(perturbation_by_key[key], "perturbation_by_key value")].append(key)

    corrs = [
        _safe_pearson(
            np.concatenate([res_pred[k] for k in keys_by_pert[pert]], axis=0),
            np.concatenate([res_obs[k] for k in keys_by_pert[pert]], axis=0),
        )
        for pert in sorted(keys_by_pert)
    ]
    return float(np.mean(corrs)) if corrs else 0.0


# ---------------------------------------------------------------------------
# Zo1IsoOperator Helpers & Implementation
# ---------------------------------------------------------------------------


def _extract_zo1_train_observations(
    train_dataset: Stage2Dataset,
) -> tuple[dict[str, list[tuple[str, str, np.ndarray, float]]], dict[str, int]]:
    obs_by_gene: dict[str, list[tuple[str, str, np.ndarray, float]]] = defaultdict(list)
    k_dim_by_gene: dict[str, int] = {}
    for pair in train_dataset.contrast_pairs:
        w_pair = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
        if w_pair <= 0.0 or pair.treated.likelihoods.n_reads == 0 or pair.control.likelihoods.n_reads == 0:
            continue
        delta_logit = _center_vector(
            _empirical_centered_log_props(pair.treated.likelihoods)
            - _empirical_centered_log_props(pair.control.likelihoods)
        )
        gid = pair.gene_id
        if gid in k_dim_by_gene and k_dim_by_gene[gid] != delta_logit.shape[0]:
            raise ValueError(f"Inconsistent isoform dimension for gene {gid!r} in train_dataset.")
        k_dim_by_gene[gid] = int(delta_logit.shape[0])
        obs_by_gene[gid].append((pair.treated.perturbation_id, pair.cell_context, delta_logit, w_pair))
    if not obs_by_gene:
        raise ValueError("train_dataset contains no identifiable contrast pairs with reads.")
    return obs_by_gene, k_dim_by_gene


def _compute_zo1_gene_means(
    obs_by_gene: Mapping[str, Sequence[tuple[str, str, np.ndarray, float]]],
    k_dim_by_gene: Mapping[str, int],
    perturbed_mean_by_gene: Mapping[str, np.ndarray] | None,
) -> dict[str, np.ndarray]:
    mu_by_gene: dict[str, np.ndarray] = {}
    for gid in sorted(obs_by_gene):
        k_g = k_dim_by_gene[gid]
        if perturbed_mean_by_gene is not None and gid in perturbed_mean_by_gene:
            mu_ext = np.asarray(perturbed_mean_by_gene[gid], dtype=np.float64)
            if mu_ext.ndim != 1 or mu_ext.shape[0] != k_g or not np.all(np.isfinite(mu_ext)):
                raise ValueError(f"perturbed_mean_by_gene[{gid!r}] must be a finite 1-D array of length {k_g}.")
            mu_by_gene[gid] = _center_vector(mu_ext)
        else:
            num = np.zeros((k_g,), dtype=np.float64)
            den = 0.0
            for _, _, delta_logit, w in obs_by_gene[gid]:
                num += w * delta_logit
                den += w
            mu_by_gene[gid] = _center_vector(num / den) if den > 0.0 else np.zeros((k_g,), dtype=np.float64)
    return mu_by_gene


def _fit_zo1_two_stage_residuals(
    pg_num: Mapping[tuple[str, str], np.ndarray],
    pg_den: Mapping[tuple[str, str], float],
    sorted_perts: Sequence[str],
    sorted_genes: Sequence[str],
    k_dim_by_gene: Mapping[str, int],
    *,
    ridge_lambda: float,
    rank_r: int,
) -> dict[tuple[str, str], np.ndarray]:
    pert_row = {p: i for i, p in enumerate(sorted_perts)}
    col_slices: dict[str, tuple[int, int]] = {}
    cursor = 0
    for gid in sorted_genes:
        k_g = k_dim_by_gene[gid]
        col_slices[gid] = (cursor, cursor + k_g)
        cursor += k_g

    n_perts = len(sorted_perts)
    m_obs = np.zeros((n_perts, cursor), dtype=np.float64)
    m_stage1 = np.zeros((n_perts, cursor), dtype=np.float64)

    for (pert, gid), num_vec in pg_num.items():
        w_pg = pg_den[(pert, gid)]
        raw_res = _center_vector(num_vec / w_pg)
        r_idx = pert_row[pert]
        c0, c1 = col_slices[gid]
        m_obs[r_idx, c0:c1] = raw_res
        m_stage1[r_idx, c0:c1] = (w_pg / (w_pg + ridge_lambda)) * raw_res

    residual_e1 = m_obs - m_stage1
    if n_perts > 0 and cursor > 0 and float(np.linalg.norm(residual_e1)) > 0.0:
        u_mat, s_vals, vt_mat = np.linalg.svd(residual_e1, full_matrices=False)
        rank = min(rank_r, s_vals.shape[0])
        s_top = s_vals[:rank]
        filt = (s_top * s_top) / (s_top * s_top + ridge_lambda)
        m_zo1 = m_stage1 + (u_mat[:, :rank] * (s_top * filt)) @ vt_mat[:rank, :]
    else:
        m_zo1 = m_stage1

    return {
        (pert, gid): _center_vector(m_zo1[pert_row[pert], col_slices[gid][0] : col_slices[gid][1]])
        for pert, gid in pg_den
    }


class Zo1IsoOperator:
    """Closed-form 2-stage diagonal + reduced-rank ridge causal splicing operator (`Zo-1`, `D045`)."""

    config: Zo1IsoOperatorConfig
    kernel_name: str
    is_fitted: bool

    def __init__(
        self,
        config: Zo1IsoOperatorConfig | None = None,
        *,
        kernel_name: str = "K_iso",
    ) -> None:
        cfg = Zo1IsoOperatorConfig() if config is None else config
        if not isinstance(cfg, Zo1IsoOperatorConfig):
            raise ValueError(f"config must be Zo1IsoOperatorConfig or None, got {type(cfg).__name__}.")
        self.config = cfg
        self.kernel_name = _require_non_empty_str(kernel_name, "kernel_name")
        self.is_fitted = False

        self._ppi_index: _PpiNeighborIndex | None = None
        self._mu_by_gene: dict[str, np.ndarray] = {}
        self._zo1_res_by_pg: dict[tuple[str, str], np.ndarray] = {}
        self._zo1_res_by_pcg: dict[tuple[str, str, str], np.ndarray] = {}
        self._weight_by_pg: dict[tuple[str, str], float] = {}
        self._weight_by_pcg: dict[tuple[str, str, str], float] = {}

    def fit(
        self,
        train_dataset: Stage2Dataset,
        ppi_kernel: np.ndarray,
        gene_ids: Sequence[str],
        *,
        perturbed_mean_by_gene: Mapping[str, np.ndarray] | None = None,
    ) -> Zo1IsoOperator:
        """Fit closed-form 2-stage ridge operator strictly on `train_dataset` contrasts.

        Raises:
            ValueError: Empty `train_dataset` contrasts, non-square/mismatched `ppi_kernel`,
                or non-finite kernel entries.
        """
        if not isinstance(train_dataset, Stage2Dataset):
            raise ValueError(f"train_dataset must be Stage2Dataset, got {type(train_dataset).__name__}.")
        if not train_dataset.contrast_pairs:
            raise ValueError("train_dataset must contain at least one contrast pair.")
        if isinstance(gene_ids, (str, bytes)) or len(gene_ids) == 0:
            raise ValueError("gene_ids must be a non-empty sequence of unique gene IDs.")

        gids = tuple(_require_non_empty_str(g, "gene_ids item") for g in gene_ids)
        exact_idx, norm_idx = _build_gene_lookup(gids)
        n_genes = len(gids)

        k_mat = np.asarray(ppi_kernel, dtype=np.float64)
        if k_mat.ndim != 2 or k_mat.shape != (n_genes, n_genes) or not np.all(np.isfinite(k_mat)) or float(np.min(k_mat)) < 0.0:
            raise ValueError(f"ppi_kernel must be a finite non-negative ({n_genes}, {n_genes}) matrix.")
        k_clean = np.ascontiguousarray(0.5 * (k_mat + k_mat.T), dtype=np.float64)
        np.fill_diagonal(k_clean, 0.0)

        obs_by_gene, k_dim_by_gene = _extract_zo1_train_observations(train_dataset)
        mu_by_gene = _compute_zo1_gene_means(obs_by_gene, k_dim_by_gene, perturbed_mean_by_gene)

        pg_num: dict[tuple[str, str], np.ndarray] = {}
        pg_den: dict[tuple[str, str], float] = defaultdict(float)
        pcg_num: dict[tuple[str, str, str], np.ndarray] = {}
        pcg_den: dict[tuple[str, str, str], float] = defaultdict(float)
        all_perts: set[str] = set()

        for gid, entries in obs_by_gene.items():
            mu_g, k_g = mu_by_gene[gid], k_dim_by_gene[gid]
            for pert, ctx, delta_logit, w in entries:
                all_perts.add(pert)
                res = _center_vector(delta_logit - mu_g)
                pg_key, pcg_key = (pert, gid), (pert, ctx, gid)
                pg_num[pg_key] = pg_num.get(pg_key, np.zeros((k_g,), dtype=np.float64)) + w * res
                pg_den[pg_key] += w
                pcg_num[pcg_key] = pcg_num.get(pcg_key, np.zeros((k_g,), dtype=np.float64)) + w * res
                pcg_den[pcg_key] += w

        sorted_perts = sorted(all_perts)
        zo1_res_by_pg = _fit_zo1_two_stage_residuals(
            pg_num,
            pg_den,
            sorted_perts,
            sorted(obs_by_gene),
            k_dim_by_gene,
            ridge_lambda=self.config.ridge_lambda,
            rank_r=self.config.rank_r,
        )

        lam = self.config.ridge_lambda
        zo1_res_by_pcg = {
            (pert, ctx, gid): _center_vector(
                (pcg_den[(pert, ctx, gid)] / (pcg_den[(pert, ctx, gid)] + lam)) * _center_vector(num_vec / pcg_den[(pert, ctx, gid)])
                + (lam / (pcg_den[(pert, ctx, gid)] + lam)) * zo1_res_by_pg[(pert, gid)]
            )
            for (pert, ctx, gid), num_vec in pcg_num.items()
        }

        self._ppi_index = _build_ppi_neighbor_index(k_clean, exact_idx, norm_idx, zo1_res_by_pg)
        self._mu_by_gene = mu_by_gene
        self._zo1_res_by_pg = zo1_res_by_pg
        self._zo1_res_by_pcg = zo1_res_by_pcg
        self._weight_by_pg = dict(pg_den)
        self._weight_by_pcg = dict(pcg_den)
        self.is_fitted = True
        return self

    def _compute_axis_c_contribution(
        self,
        pert: str,
        ctx: str,
        gid: str,
        k_total: int,
        basal_scale: np.ndarray,
    ) -> tuple[np.ndarray, float]:
        pcg_vec = self._zo1_res_by_pcg.get((pert, ctx, gid))
        if pcg_vec is not None and pcg_vec.shape[0] == k_total:
            return _center_vector(pcg_vec * basal_scale), float(self._weight_by_pcg[(pert, ctx, gid)])
        pg_vec = self._zo1_res_by_pg.get((pert, gid))
        if pg_vec is not None and pg_vec.shape[0] == k_total:
            return _center_vector(pg_vec * basal_scale), float(self._weight_by_pg[(pert, gid)])
        return np.zeros((k_total,), dtype=np.float64), 0.0

    def predict_sample(
        self,
        sample: GeneLayerBSample,
    ) -> tuple[BaselinePrediction, float, float]:
        """Predict `(BaselinePrediction, axis_p_mass, axis_c_mass)` strictly with `include_nuisance=False`."""
        if not self.is_fitted:
            raise RuntimeError("Zo1IsoOperator must be fitted before calling predict_sample.")
        if not isinstance(sample, GeneLayerBSample):
            raise ValueError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")

        # Zero treated-count leakage: NEVER access sample.likelihoods at prediction time!
        anchor = np.asarray(sample.anchor_logits, dtype=np.float64).copy()
        k_total = int(anchor.shape[0])
        k_known = k_total - 1 if sample.has_unk else k_total
        m_sites = int(sample.b_tilde.shape[1]) if sample.b_tilde.ndim == 2 else 0
        delta_j = np.zeros((len(sample.active_pairs),), dtype=np.float64)

        if sample.is_control:
            return (
                BaselinePrediction(
                    sample_id=sample.sample_id,
                    gene_id=sample.gene_id,
                    model_name=self.kernel_name,
                    biological_logits=anchor,
                    pi_biological=project_logits_to_simplex(anchor),
                    delta_h_tilde=np.zeros((m_sites,), dtype=np.float64),
                    delta_j=delta_j,
                ),
                0.0,
                0.0,
            )

        pi_basal = project_logits_to_simplex(anchor)
        basal_scale = (
            np.clip(4.0 * pi_basal * (1.0 - pi_basal), 0.1, 1.0)
            if self.config.use_basal_scaling
            else np.ones((k_total,), dtype=np.float64)
        )
        mu_g = self._mu_by_gene.get(sample.gene_id)
        gid_has_mu = mu_g is not None and mu_g.shape[0] == k_total
        mu_vec = mu_g if gid_has_mu else np.zeros((k_total,), dtype=np.float64)

        r_axis_c, axis_c_mass = self._compute_axis_c_contribution(
            sample.perturbation_id, sample.cell_context, sample.gene_id, k_total, basal_scale
        )
        assert self._ppi_index is not None
        num_p, axis_p_mass = _retrieve_ppi_neighbor_sum(
            self._ppi_index,
            pert=sample.perturbation_id,
            gid=sample.gene_id,
            k_total=k_total,
            mu_by_gene=self._mu_by_gene,
            include_neighbor_mu=not gid_has_mu,
        )
        r_axis_p = (
            _center_vector(num_p / (axis_p_mass + self.config.axis_p_shrinkage_tau))
            if axis_p_mass > 0.0
            else np.zeros((k_total,), dtype=np.float64)
        )

        active_c = self.config.axis_c_weight if axis_c_mass > 0.0 else 0.0
        active_p = self.config.axis_p_weight if axis_p_mass > 0.0 else 0.0
        active_sum = active_c + active_p
        r_comb = (active_c * r_axis_c + active_p * r_axis_p) / active_sum if active_sum > 0.0 else np.zeros((k_total,), dtype=np.float64)

        total_delta = np.clip(mu_vec + r_comb, -self.config.max_abs_delta, self.config.max_abs_delta)
        bio_logits = (anchor + total_delta).astype(np.float64, copy=False)
        pred = BaselinePrediction(
            sample_id=sample.sample_id,
            gene_id=sample.gene_id,
            model_name=self.kernel_name,
            biological_logits=bio_logits,
            pi_biological=project_logits_to_simplex(bio_logits),
            delta_h_tilde=_project_known_delta_to_sites(sample.b_tilde, total_delta[:k_known]),
            delta_j=delta_j,
        )
        return pred, axis_p_mass, axis_c_mass

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
    ) -> tuple[dict[tuple[str, str], BaselinePrediction], dict[tuple[str, str], tuple[float, float]]]:
        """Predict across all samples in `dataset`, returning predictions and `(axis_p_mass, axis_c_mass)`."""
        if not self.is_fitted:
            raise RuntimeError("Zo1IsoOperator must be fitted before calling predict_dataset.")
        if not isinstance(dataset, Stage2Dataset):
            raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")

        preds: dict[tuple[str, str], BaselinePrediction] = {}
        masses: dict[tuple[str, str], tuple[float, float]] = {}
        for sample in dataset.samples:
            pred, p_mass, c_mass = self.predict_sample(sample)
            key = (sample.sample_id, sample.gene_id)
            preds[key] = pred
            masses[key] = (p_mass, c_mass)
        return preds, masses


# ---------------------------------------------------------------------------
# Iso2StructPpiFeedbackModel Helpers & Implementation
# ---------------------------------------------------------------------------


_FeedbackEvalItem = tuple[GeneLayerBSample, BaselinePrediction, np.ndarray, float]


def _extract_feedback_train_residuals(
    train_dataset: Stage2Dataset,
    base_train_predictions: Mapping[tuple[str, str], BaselinePrediction],
) -> tuple[dict[tuple[str, str], np.ndarray], dict[tuple[str, str], float], list[_FeedbackEvalItem]]:
    pg_num: dict[tuple[str, str], np.ndarray] = {}
    pg_den: dict[tuple[str, str], float] = defaultdict(float)
    eval_items: list[_FeedbackEvalItem] = []

    if train_dataset.contrast_pairs:
        records = [
            (
                pair.treated,
                min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight)),
                pair.control.likelihoods,
            )
            for pair in train_dataset.contrast_pairs
        ]
    else:
        records = [
            (sample, float(sample.identifiability_weight), None)
            for sample in train_dataset.samples
            if not sample.is_control
        ]

    for sample, weight, ctrl_lik in records:
        key = (sample.sample_id, sample.gene_id)
        if key not in base_train_predictions:
            raise ValueError(f"base_train_predictions is missing training key {key!r}.")
        if weight <= 0.0 or sample.likelihoods.n_reads == 0 or (ctrl_lik is not None and ctrl_lik.n_reads == 0):
            continue
        base_pred = base_train_predictions[key]
        ref_logits = (
            _empirical_centered_log_props(ctrl_lik)
            if ctrl_lik is not None
            else np.asarray(sample.anchor_logits, dtype=np.float64)
        )
        obs_delta = _center_vector(_empirical_centered_log_props(sample.likelihoods) - ref_logits)
        base_delta = _center_vector(
            np.asarray(base_pred.biological_logits, dtype=np.float64) - np.asarray(sample.anchor_logits, dtype=np.float64)
        )
        if obs_delta.shape != base_delta.shape:
            raise ValueError(f"Shape mismatch between base prediction and sample for key {key!r}.")
        res_y = _center_vector(obs_delta - base_delta)
        pg_key = (sample.perturbation_id, sample.gene_id)
        pg_num[pg_key] = pg_num.get(pg_key, np.zeros(res_y.shape, dtype=np.float64)) + weight * res_y
        pg_den[pg_key] += weight
        eval_items.append((sample, base_pred, _empirical_isoform_proportions(sample.likelihoods), weight))

    if not pg_num:
        raise ValueError("train_dataset contains no identifiable non-control observations with reads.")
    return pg_num, pg_den, eval_items


def _build_val_selection_pool(
    val_dataset: Stage2Dataset,
    base_val_predictions: Mapping[tuple[str, str], BaselinePrediction],
) -> list[_FeedbackEvalItem]:
    pool: list[_FeedbackEvalItem] = []
    pairs = (
        [(p.treated, min(float(p.treated.identifiability_weight), float(p.control.identifiability_weight))) for p in val_dataset.contrast_pairs]
        if val_dataset.contrast_pairs
        else [(s, float(s.identifiability_weight)) for s in val_dataset.samples if not s.is_control]
    )
    for sample, weight in pairs:
        key = (sample.sample_id, sample.gene_id)
        if key not in base_val_predictions:
            raise ValueError(f"base_val_predictions is missing validation key {key!r}.")
        if weight <= 0.0 or sample.likelihoods.n_reads == 0:
            continue
        pool.append((sample, base_val_predictions[key], _empirical_isoform_proportions(sample.likelihoods), weight))
    return pool


class Iso2StructPpiFeedbackModel:
    """Dynamic isoform-rewired PPI feedback atop base `Stage 2` biological predictions (`M15-C4`)."""

    model_name: str
    config: Iso2StructFeedbackConfig
    selected_feedback_strength: float
    selected_shrinkage_tau: float
    is_fitted: bool

    def __init__(
        self,
        config: Iso2StructFeedbackConfig | None = None,
        *,
        model_name: str = "Iso2Struct-PPI",
    ) -> None:
        cfg = Iso2StructFeedbackConfig() if config is None else config
        if not isinstance(cfg, Iso2StructFeedbackConfig):
            raise ValueError(f"config must be Iso2StructFeedbackConfig or None, got {type(cfg).__name__}.")
        self.config = cfg
        self.model_name = _require_non_empty_str(model_name, "model_name")
        self.selected_feedback_strength = 0.0
        self.selected_shrinkage_tau = float(cfg.shrinkage_tau_grid[0])
        self.is_fitted = False

        self._use_isoform_kernel: bool = True
        self._ppi_index: _PpiNeighborIndex | None = None
        self._centered_isoform_deltas: Mapping[str, np.ndarray] = {}

    def _compute_raw_feedback(self, sample: GeneLayerBSample, tau: float) -> tuple[np.ndarray, float]:
        assert self._ppi_index is not None
        k_total = int(sample.anchor_logits.shape[0])
        k_known = k_total - 1 if sample.has_unk else k_total
        num, axis_p_mass = _retrieve_ppi_neighbor_sum(
            self._ppi_index, pert=sample.perturbation_id, gid=sample.gene_id, k_total=k_total
        )
        if axis_p_mass <= 0.0:
            return np.zeros((k_total,), dtype=np.float64), 0.0

        raw_fb = _center_vector(num / (axis_p_mass + tau))
        if self._use_isoform_kernel and self.config.use_isoform_contrast_modulation:
            iso_delta = self._centered_isoform_deltas.get(sample.gene_id)
            if iso_delta is not None and iso_delta.shape[0] in (k_known, k_total):
                raw_fb = raw_fb.copy()
                raw_fb[:k_known] *= 1.0 + 0.25 * iso_delta[:k_known]
                raw_fb = _center_vector(raw_fb)
        return raw_fb, axis_p_mass

    def _select_hyperparameters(self, selection_pool: Sequence[_FeedbackEvalItem]) -> tuple[float, float]:
        best_strength = float(self.config.feedback_strength_grid[0])
        best_tau = float(self.config.shrinkage_tau_grid[0])
        if not selection_pool:
            return best_strength, best_tau

        best_score = math.inf
        strength_order = sorted(set(self.config.feedback_strength_grid))
        tau_order = sorted(set(self.config.shrinkage_tau_grid), reverse=True)
        for tau in tau_order:
            cached_fb = [self._compute_raw_feedback(s, tau)[0] for s, _, _, _ in selection_pool]
            for strength in strength_order:
                jsd_num = 0.0
                jsd_den = 0.0
                for (_sample, base_pred, obs_pi, w_val), raw_fb in zip(selection_pool, cached_fb, strict=True):
                    fb_delta = np.clip(strength * raw_fb, -self.config.max_abs_feedback, self.config.max_abs_feedback)
                    pi_pred = project_logits_to_simplex(np.asarray(base_pred.biological_logits, dtype=np.float64) + fb_delta)
                    jsd_num += w_val * _jensen_shannon_divergence(pi_pred, obs_pi)
                    jsd_den += w_val
                mean_jsd = jsd_num / jsd_den if jsd_den > 0.0 else math.inf
                better = mean_jsd + STAGE3_FEEDBACK_TOL < best_score
                tie_better = abs(mean_jsd - best_score) <= STAGE3_FEEDBACK_TOL and (
                    strength < best_strength or (strength == best_strength and tau > best_tau)
                )
                if better or tie_better:
                    best_score, best_strength, best_tau = mean_jsd, float(strength), float(tau)
        return best_strength, best_tau

    def fit(
        self,
        train_dataset: Stage2Dataset,
        base_train_predictions: Mapping[tuple[str, str], BaselinePrediction],
        ppi_kernel: GeneIsoformPpiKernel,
        *,
        use_isoform_kernel: bool = True,
        val_dataset: Stage2Dataset | None = None,
        base_val_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    ) -> Iso2StructPpiFeedbackModel:
        """Fit residual PPI feedback strictly on `train_dataset` and select `(strength, tau)` on `val_dataset`.

        Raises:
            ValueError: Empty `train_dataset`, missing base predictions, or invalid kernel shapes.
        """
        if not isinstance(train_dataset, Stage2Dataset) or len(train_dataset) == 0:
            raise ValueError("train_dataset must be a non-empty Stage2Dataset.")
        if not isinstance(ppi_kernel, GeneIsoformPpiKernel):
            raise ValueError(f"ppi_kernel must be GeneIsoformPpiKernel, got {type(ppi_kernel).__name__}.")
        if not ppi_kernel.hygiene_audit.forbidden_channels_excluded:
            raise ValueError("Refusing to fit Iso2StructPpiFeedbackModel on non-hygienic PPI kernel (D045).")
        use_iso = _require_bool(use_isoform_kernel, "use_isoform_kernel")
        if val_dataset is not None and (not isinstance(val_dataset, Stage2Dataset) or base_val_predictions is None):
            raise ValueError("Valid val_dataset and base_val_predictions must be supplied together.")

        exact_idx, norm_idx = _build_gene_lookup(ppi_kernel.gene_ids)
        k_raw = ppi_kernel.isoform_rewired_kernel if use_iso else ppi_kernel.gene_static_kernel
        k_clean = np.ascontiguousarray(0.5 * (k_raw + k_raw.T), dtype=np.float64)
        np.fill_diagonal(k_clean, 0.0)

        pg_num, pg_den, train_eval_items = _extract_feedback_train_residuals(train_dataset, base_train_predictions)
        alpha = self.config.ridge_alpha
        train_res_by_pg = {
            pg_key: _center_vector((pg_den[pg_key] / (pg_den[pg_key] + alpha)) * (num_vec / pg_den[pg_key]))
            for pg_key, num_vec in pg_num.items()
        }

        self._use_isoform_kernel = use_iso
        self._ppi_index = _build_ppi_neighbor_index(k_clean, exact_idx, norm_idx, train_res_by_pg)
        self._centered_isoform_deltas = ppi_kernel.centered_isoform_deltas_by_gene

        selection_pool = (
            _build_val_selection_pool(val_dataset, base_val_predictions)
            if (val_dataset is not None and base_val_predictions is not None)
            else train_eval_items
        )
        self.selected_feedback_strength, self.selected_shrinkage_tau = self._select_hyperparameters(selection_pool)
        self.is_fitted = True
        return self

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        base_prediction: BaselinePrediction,
    ) -> tuple[BaselinePrediction, float]:
        """Apply learned PPI feedback to `base_prediction` and return `(BaselinePrediction, axis_p_mass)`."""
        if not self.is_fitted:
            raise RuntimeError("Iso2StructPpiFeedbackModel must be fitted before calling predict_sample.")
        if not isinstance(sample, GeneLayerBSample):
            raise ValueError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")
        if base_prediction.sample_id != sample.sample_id or base_prediction.gene_id != sample.gene_id:
            raise ValueError(
                f"base_prediction key ({base_prediction.sample_id!r}, {base_prediction.gene_id!r}) "
                f"does not match sample ({sample.sample_id!r}, {sample.gene_id!r})."
            )

        # Zero treated-count leakage: NEVER access sample.likelihoods here!
        base_logits = np.asarray(base_prediction.biological_logits, dtype=np.float64).copy()
        k_total = int(sample.anchor_logits.shape[0])
        if base_logits.ndim != 1 or base_logits.shape[0] != k_total:
            raise ValueError(
                f"base_prediction.biological_logits shape {base_logits.shape} does not match anchor_logits ({k_total},)."
            )
        base_dh = np.asarray(base_prediction.delta_h_tilde, dtype=np.float64).copy()
        base_dj = np.asarray(base_prediction.delta_j, dtype=np.float64).copy()

        if sample.is_control:
            return (
                BaselinePrediction(
                    sample_id=sample.sample_id,
                    gene_id=sample.gene_id,
                    model_name=self.model_name,
                    biological_logits=base_logits,
                    pi_biological=project_logits_to_simplex(base_logits),
                    delta_h_tilde=base_dh,
                    delta_j=base_dj,
                ),
                0.0,
            )

        raw_fb, axis_p_mass = self._compute_raw_feedback(sample, self.selected_shrinkage_tau)
        fb_delta = np.clip(
            self.selected_feedback_strength * raw_fb, -self.config.max_abs_feedback, self.config.max_abs_feedback
        )
        bio_logits = (base_logits + fb_delta).astype(np.float64, copy=False)
        k_known = k_total - 1 if sample.has_unk else k_total
        delta_h = (base_dh + _project_known_delta_to_sites(sample.b_tilde, fb_delta[:k_known])).astype(np.float64, copy=False)

        return (
            BaselinePrediction(
                sample_id=sample.sample_id,
                gene_id=sample.gene_id,
                model_name=self.model_name,
                biological_logits=bio_logits,
                pi_biological=project_logits_to_simplex(bio_logits),
                delta_h_tilde=delta_h,
                delta_j=base_dj,
            ),
            axis_p_mass,
        )

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        base_predictions: Mapping[tuple[str, str], BaselinePrediction],
    ) -> tuple[dict[tuple[str, str], BaselinePrediction], dict[tuple[str, str], float]]:
        """Predict across `dataset` strictly with `include_nuisance=False` and exact simplex projection."""
        if not self.is_fitted:
            raise RuntimeError("Iso2StructPpiFeedbackModel must be fitted before calling predict_dataset.")
        if not isinstance(dataset, Stage2Dataset):
            raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}.")

        preds: dict[tuple[str, str], BaselinePrediction] = {}
        masses: dict[tuple[str, str], float] = {}
        for sample in dataset.samples:
            key = (sample.sample_id, sample.gene_id)
            if key not in base_predictions:
                raise ValueError(f"base_predictions is missing key {key!r}.")
            preds[key], masses[key] = self.predict_sample(sample, base_predictions[key])
        return preds, masses


# ---------------------------------------------------------------------------
# SelectiveReliabilityHead (5-Fold Cross-Fit Ridge + PAVA Isotonic Calibration)
# ---------------------------------------------------------------------------


def _extract_reliability_design_matrix(features: Sequence[ReliabilityFeatures], *, use_extended_features: bool) -> np.ndarray:
    rows: list[list[float]] = []
    for feat in features:
        if not isinstance(feat, ReliabilityFeatures):
            raise ValueError(f"features entries must be ReliabilityFeatures, got {type(feat).__name__}.")
        row = [float(feat.pred_residual_norm), math.log1p(float(feat.axis_p_kernel_mass)), 1.0 if feat.is_donor_free else 0.0]
        if use_extended_features:
            row.extend([math.log1p(float(feat.axis_c_kernel_mass)), float(feat.identifiability_weight), float(feat.idr_risk_flag)])
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def _fit_standardized_ridge_with_intercept(
    x_mat: np.ndarray, y_vec: np.ndarray, *, ridge_alpha: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    mean = np.mean(x_mat, axis=0, dtype=np.float64)
    std = np.std(x_mat, axis=0, dtype=np.float64)
    safe_std = np.where(std > _STD_FLOOR, std, 1.0)
    z = (x_mat - mean) / safe_std
    n_samples, n_feats = z.shape
    design = np.ones((n_samples, n_feats + 1), dtype=np.float64)
    design[:, 1:] = z
    gram = design.T @ design + np.diag([0.0] + [ridge_alpha] * n_feats)
    rhs = design.T @ y_vec
    try:
        params = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        params, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
    return mean, safe_std, np.asarray(params[1:], dtype=np.float64), float(params[0])


def _predict_standardized_ridge(
    x_mat: np.ndarray, mean: np.ndarray, safe_std: np.ndarray, weights: np.ndarray, intercept: float
) -> np.ndarray:
    return np.asarray(((x_mat - mean) / safe_std) @ weights + intercept, dtype=np.float64)


def _assign_deterministic_folds(
    n_samples: int, n_folds: int, *, group_ids: Sequence[str] | None, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if group_ids is not None:
        unique_groups = sorted(set(group_ids))
        if len(unique_groups) >= 2:
            eff_folds = min(n_folds, len(unique_groups))
            perm = rng.permutation(len(unique_groups))
            group_to_fold = {unique_groups[int(g_idx)]: int(pos % eff_folds) for pos, g_idx in enumerate(perm)}
            return np.asarray([group_to_fold[g] for g in group_ids], dtype=np.int64)

    eff_folds = min(n_folds, n_samples)
    fold_ids = np.empty((n_samples,), dtype=np.int64)
    for pos, idx in enumerate(rng.permutation(n_samples)):
        fold_ids[int(idx)] = int(pos % eff_folds)
    return fold_ids


class SelectiveReliabilityHead:
    """Parsimonious 5-fold cross-fit + PAVA isotonic selective-prediction reliability head (`D045`)."""

    config: ReliabilityHeadConfig
    is_fitted: bool

    def __init__(self, config: ReliabilityHeadConfig | None = None) -> None:
        cfg = ReliabilityHeadConfig() if config is None else config
        if not isinstance(cfg, ReliabilityHeadConfig):
            raise ValueError(f"config must be ReliabilityHeadConfig or None, got {type(cfg).__name__}.")
        self.config = cfg
        self.is_fitted = False

        self._feat_mean: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._feat_std: np.ndarray = np.ones((0,), dtype=np.float64)
        self._ridge_weights: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._ridge_intercept: float = 0.0
        self._pava_x_knots: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._pava_y_knots: np.ndarray = np.zeros((0,), dtype=np.float64)

    def fit(
        self,
        features: Sequence[ReliabilityFeatures],
        errors: Sequence[float],
        *,
        group_ids: Sequence[str] | None = None,
    ) -> SelectiveReliabilityHead:
        """Fit 5-fold cross-fit ridge predictor + monotone PAVA isotonic calibration onto `[0, 1]`.

        Raises:
            ValueError: Mismatched lengths, fewer than `2` samples, or non-finite values.
        """
        n_samples = len(features)
        if n_samples != len(errors):
            raise ValueError(f"features ({n_samples}) and errors ({len(errors)}) must have equal length.")
        if n_samples < 2:
            raise ValueError(f"SelectiveReliabilityHead requires at least 2 samples, got {n_samples}.")

        cleaned_groups: list[str] | None = None
        if group_ids is not None:
            if len(group_ids) != n_samples:
                raise ValueError(f"group_ids ({len(group_ids)}) must match features ({n_samples}).")
            cleaned_groups = [_require_non_empty_str(g, "group_ids item") for g in group_ids]

        err_arr = np.asarray([_require_finite_float(e, "errors item", min_value=0.0) for e in errors], dtype=np.float64)
        x_mat = _extract_reliability_design_matrix(features, use_extended_features=self.config.use_extended_features)
        y_quality = -err_arr

        fold_ids = _assign_deterministic_folds(n_samples, self.config.n_folds, group_ids=cleaned_groups, seed=self.config.seed)
        oof_scores = np.zeros((n_samples,), dtype=np.float64)
        for fold in range(int(np.max(fold_ids)) + 1):
            val_mask = fold_ids == fold
            train_mask = ~val_mask
            if np.any(train_mask):
                mean_f, std_f, w_f, b_f = _fit_standardized_ridge_with_intercept(
                    x_mat[train_mask], y_quality[train_mask], ridge_alpha=self.config.ridge_alpha
                )
                oof_scores[val_mask] = _predict_standardized_ridge(x_mat[val_mask], mean_f, std_f, w_f, b_f)

        if float(np.max(err_arr) - np.min(err_arr)) <= _DEGEN_NORM_TOL:
            y_cal = np.full((n_samples,), 0.5, dtype=np.float64)
        else:
            y_cal = np.clip(1.0 - (rankdata(err_arr, method="average") - 1.0) / float(n_samples - 1), 0.0, 1.0)

        x_knots, y_knots = pava_isotonic_regression(oof_scores, y_cal)
        self._feat_mean, self._feat_std, self._ridge_weights, self._ridge_intercept = _fit_standardized_ridge_with_intercept(
            x_mat, y_quality, ridge_alpha=self.config.ridge_alpha
        )
        self._pava_x_knots = x_knots
        self._pava_y_knots = np.clip(y_knots, 0.0, 1.0)
        self.is_fitted = True
        return self

    def predict(
        self,
        features: Sequence[ReliabilityFeatures],
    ) -> tuple[ReliabilityPrediction, ...]:
        """Predict calibrated reliability (`[0, 1]`), single-feature `||pred_res||`, and abstention flag."""
        if not self.is_fitted:
            raise RuntimeError("SelectiveReliabilityHead must be fitted before calling predict.")
        if len(features) == 0:
            return ()

        x_mat = _extract_reliability_design_matrix(features, use_extended_features=self.config.use_extended_features)
        raw_scores = _predict_standardized_ridge(
            x_mat, self._feat_mean, self._feat_std, self._ridge_weights, self._ridge_intercept
        )
        calibrated = np.clip(evaluate_pava(raw_scores, self._pava_x_knots, self._pava_y_knots), 0.0, 1.0)
        floor = self.config.abstention_floor
        return tuple(
            ReliabilityPrediction(
                sample_id=feat.sample_id,
                gene_id=feat.gene_id,
                calibrated_reliability=float(cal_val),
                norm_only_score=float(feat.pred_residual_norm),
                abstain=bool(float(cal_val) < floor),
            )
            for feat, cal_val in zip(features, calibrated, strict=True)
        )

    def evaluate_curve(
        self,
        predictions: Sequence[ReliabilityPrediction],
        errors: Sequence[float],
        baseline_errors: Sequence[float],
        *,
        model_name: str,
    ) -> SelectivePredictionCurve:
        """Evaluate Spearman rho, top-half AUROC, and top-50%/top-25% recovery vs. `||pred_res||` alone."""
        mname = _require_non_empty_str(model_name, "model_name")
        n_pts = len(predictions)
        if n_pts == 0:
            raise ValueError("predictions must not be empty.")
        if len(errors) != n_pts or len(baseline_errors) != n_pts:
            raise ValueError(
                f"Length mismatch: predictions={n_pts}, errors={len(errors)}, baseline_errors={len(baseline_errors)}."
            )

        for pred in predictions:
            if not isinstance(pred, ReliabilityPrediction):
                raise ValueError(f"predictions entries must be ReliabilityPrediction, got {type(pred).__name__}.")

        cal_scores = np.array([p.calibrated_reliability for p in predictions], dtype=np.float64)
        norm_scores = np.array([p.norm_only_score for p in predictions], dtype=np.float64)
        abstain_mask = np.array([p.abstain for p in predictions], dtype=bool)
        err_arr = np.asarray([_require_finite_float(e, "errors item", min_value=0.0) for e in errors], dtype=np.float64)
        base_arr = np.asarray(
            [_require_finite_float(e, "baseline_errors item", min_value=0.0) for e in baseline_errors], dtype=np.float64
        )

        quality_target = -err_arr
        spearman_rho = _safe_spearman(cal_scores, quality_target)
        norm_only_spearman_rho = _safe_spearman(norm_scores, quality_target)

        if float(np.max(err_arr) - np.min(err_arr)) <= _DEGEN_NORM_TOL:
            auroc_top_half, norm_only_auroc_top_half = 0.5, 0.5
        else:
            median_err = float(np.median(err_arr))
            top_half_pos = err_arr <= median_err
            if np.all(top_half_pos):
                top_half_pos = err_arr < median_err
            auroc_top_half = _compute_auroc_binary(cal_scores, top_half_pos)
            norm_only_auroc_top_half = _compute_auroc_binary(norm_scores, top_half_pos)

        rank_order = sorted(range(n_pts), key=lambda i: (-float(cal_scores[i]), -float(norm_scores[i]), i))
        idx_top50 = np.asarray(rank_order[: max(1, n_pts // 2)], dtype=np.int64)
        idx_top25 = np.asarray(rank_order[: max(1, n_pts // 4)], dtype=np.int64)
        retained_mask = ~abstain_mask

        return SelectivePredictionCurve(
            model_name=mname,
            n_points=n_pts,
            spearman_rho=spearman_rho,
            auroc_top_half=auroc_top_half,
            norm_only_spearman_rho=norm_only_spearman_rho,
            norm_only_auroc_top_half=norm_only_auroc_top_half,
            top50_recovery=_normalized_recovery_from_errors(err_arr[idx_top50], base_arr[idx_top50]),
            top25_recovery=_normalized_recovery_from_errors(err_arr[idx_top25], base_arr[idx_top25]),
            full_coverage_recovery=_normalized_recovery_from_errors(err_arr, base_arr),
            abstention_rate=float(np.mean(abstain_mask)),
            retained_mean_error=float(np.mean(err_arr[retained_mask])) if np.any(retained_mask) else 0.0,
            abstained_mean_error=float(np.mean(err_arr[abstain_mask])) if np.any(abstain_mask) else 0.0,
        )
