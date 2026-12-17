"""Deterministic Two-Stage `CandidateReliabilityGate` (`M18A-T2`, `D038`/`D045`).

Wraps `read2iso.stage3.feedback.SelectiveReliabilityHead` in a deterministic, strictly
permutation-invariant two-stage selective-abstention gate:

  - **Stage 1 (Absolute Physical & Safety Hard-Abstain — executes first; can abstain 100% on
    negative/OOD/unsafe pools)**: Unconditionally enforces `stage1_passed = False`,
    `delta_j_low <= 0.0`, and `abstain = True` whenever `headroom_up < min_headroom`,
    `safety_eligible == False`, worst-quantile physical rescue `phys_delta_j_low <= 0.0`,
    `d2_ctrl > ood_d2_ceiling`, or any non-finite input.
  - **Stage 2 (Label-Free Empirical-Bayes Target-Context Alignment with Small-Pool Shrinkage)**:
    Over the `n_elig` Stage-1-passing candidates ONLY, computes sorted deterministic unlabeled
    `(median, MAD)` (floored at `min_mad_scale`) and shrinks toward reference OOF
    `(ref_median, ref_mad)` with weight `w = n_elig / (n_elig + eb_prior_pool_size)`.
    Large shifted target pools recover `coverage >= 0.25` without target labels, while tiny
    or all-negative pools shrink smoothly to reference OOF and never force spurious retentions.
  - Guarantees `(delta_j_low <= 0.0) <=> (abstain == True)` identically and `< 1e-12`
    permutation invariance across candidate pools.
  - Zero eval-only oracle imports (`EVAL_ONLY_NEVER_TRAIN`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import rankdata

from read2iso.stage3.feedback import (
    ReliabilityFeatures,
    ReliabilityHeadConfig,
    SelectiveReliabilityHead,
    evaluate_pava,
    pava_isotonic_regression,
)
from read2iso.stage3.ppi_rewire import (
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _set_attrs,
)

D045_PRECISION_TARGET: float = 0.80
D045_MIN_COVERAGE_FLOOR: float = 0.25
RELIABILITY_INVARIANCE_TOL: float = 1e-12

_MAD_CONSISTENCY_FACTOR: float = 1.4826
_CONST_SPREAD_TOL: float = 1e-12
_STAGE3_SIGNAL_STD_TOL: float = 1e-6
_STAGE3_BLEND_WEIGHT: float = 0.15

Stage1AbstainReason = Literal[
    "ok",
    "low_headroom",
    "safety_ineligible",
    "nonpositive_phys_lcb",
    "ood_ceiling",
]

_VALID_STAGE1_REASONS: frozenset[str] = frozenset(
    {
        "ok",
        "low_headroom",
        "safety_ineligible",
        "nonpositive_phys_lcb",
        "ood_ceiling",
    }
)

__all__ = [
    "D045_MIN_COVERAGE_FLOOR",
    "D045_PRECISION_TARGET",
    "RELIABILITY_INVARIANCE_TOL",
    "CandidateReliabilityDecision",
    "CandidateReliabilityGate",
    "CandidateReliabilityInput",
    "ReliabilityEvalMetrics",
    "ReliabilityGateConfig",
    "ReliabilityGateSummary",
    "Stage1AbstainReason",
    "audit_reliability_permutation_invariance",
    "evaluate_reliability_gate",
]


# ---------------------------------------------------------------------------
# Private deterministic reduction & validation helpers
# ---------------------------------------------------------------------------


def _coerce_float_allow_nonfinite(value: object, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}.")
    return float(value)


def _deterministic_median(values: np.ndarray) -> float:
    """Bit-for-bit permutation-invariant median via mergesort reduction in `float64`."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute median of an empty array.")
    ordered = np.sort(arr, kind="mergesort")
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _deterministic_mad(values: np.ndarray, median_val: float, min_mad_scale: float) -> float:
    """Bit-for-bit permutation-invariant normal-consistent MAD floored at `min_mad_scale`."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return float(min_mad_scale)
    abs_dev = np.abs(arr - float(median_val))
    raw_mad = _deterministic_median(abs_dev)
    return float(max(_MAD_CONSISTENCY_FACTOR * raw_mad, float(min_mad_scale)))


def _deterministic_quantile(values: np.ndarray, q: float) -> float:
    """Bit-for-bit permutation-invariant linear quantile in `[0.0, 1.0]`."""
    arr = np.asarray(values, dtype=np.float64).ravel()
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute quantile of an empty array.")
    q_clamped = min(1.0, max(0.0, float(q)))
    ordered = np.sort(arr, kind="mergesort")
    if n == 1:
        return float(ordered[0])
    pos = q_clamped * float(n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - float(lo)
    return float((1.0 - frac) * float(ordered[lo]) + frac * float(ordered[hi]))


def _safe_pearson_1d(x: np.ndarray, y: np.ndarray) -> float:
    x64 = np.asarray(x, dtype=np.float64).ravel()
    y64 = np.asarray(y, dtype=np.float64).ravel()
    if x64.size < 2 or x64.shape != y64.shape:
        return 0.0
    xc = x64 - float(np.mean(x64))
    yc = y64 - float(np.mean(y64))
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx <= _CONST_SPREAD_TOL or ny <= _CONST_SPREAD_TOL:
        return 0.0
    corr = float(np.dot(xc, yc) / (nx * ny))
    return 0.0 if not math.isfinite(corr) else corr


def _to_stage3_features(inp: CandidateReliabilityInput) -> ReliabilityFeatures:
    """Map one `CandidateReliabilityInput` to Stage 3 `ReliabilityFeatures` safely."""
    pred_norm = float(inp.pred_residual_norm) if math.isfinite(inp.pred_residual_norm) else 0.0
    axis_p = float(inp.axis_p_kernel_mass) if math.isfinite(inp.axis_p_kernel_mass) else 0.0
    axis_c = float(inp.axis_c_kernel_mass) if math.isfinite(inp.axis_c_kernel_mass) else 0.0
    ident_w = float(inp.identifiability_weight) if math.isfinite(inp.identifiability_weight) else 1.0
    return ReliabilityFeatures(
        sample_id=inp.candidate_id,
        gene_id=inp.gene_id,
        perturbation_id=inp.gene_id,
        pred_residual_norm=max(0.0, pred_norm),
        axis_p_kernel_mass=max(0.0, axis_p),
        axis_c_kernel_mass=max(0.0, axis_c),
        is_donor_free=inp.is_donor_free,
        identifiability_weight=min(1.0, max(0.0, ident_w)),
        idr_risk_flag=0.0,
    )


def _are_core_fields_finite(inp: CandidateReliabilityInput) -> bool:
    numeric_vals = (
        inp.raw_reliability_score,
        inp.expected_rescue,
        inp.epistemic_dispersion,
        inp.pred_residual_norm,
        inp.axis_p_kernel_mass,
        inp.axis_c_kernel_mass,
        inp.identifiability_weight,
    )
    return all(math.isfinite(v) for v in numeric_vals) and inp.epistemic_dispersion >= 0.0


def _compute_phys_lcb(inp: CandidateReliabilityInput, epistemic_phys_z: float) -> float:
    finite_ok = (
        math.isfinite(inp.expected_rescue)
        and math.isfinite(inp.headroom_up)
        and math.isfinite(inp.epistemic_dispersion)
        and inp.epistemic_dispersion >= 0.0
    )
    if not finite_ok:
        return -1.0
    return float(min(inp.expected_rescue, inp.headroom_up) - epistemic_phys_z * inp.epistemic_dispersion)


def _validate_eval_inputs(
    decisions: Sequence[CandidateReliabilityDecision],
    observed_rescues: Sequence[float],
    hit_labels: Sequence[bool],
) -> tuple[np.ndarray, list[bool]]:
    n_total = len(decisions)
    if n_total == 0:
        raise ValueError("decisions must not be empty.")
    if len(observed_rescues) != n_total or len(hit_labels) != n_total:
        raise ValueError(
            f"Length mismatch: decisions={n_total}, observed_rescues={len(observed_rescues)}, hit_labels={len(hit_labels)}."
        )
    for idx, dec in enumerate(decisions):
        if not isinstance(dec, CandidateReliabilityDecision):
            raise ValueError(f"decisions[{idx}] must be CandidateReliabilityDecision, got {type(dec).__name__}.")
    rescues = np.asarray(
        [_require_finite_float(r, f"observed_rescues[{i}]") for i, r in enumerate(observed_rescues)],
        dtype=np.float64,
    )
    hits: list[bool] = []
    for idx, h in enumerate(hit_labels):
        if not isinstance(h, (bool, np.bool_)):
            raise ValueError(f"hit_labels[{idx}] must be a bool, got {type(h).__name__}.")
        hits.append(bool(h))
    return rescues, hits


def _check_decisions_hard_abstain_ok(decisions: Sequence[CandidateReliabilityDecision]) -> bool:
    for dec in decisions:
        if (dec.delta_j_low <= 0.0) != dec.abstain:
            return False
        if (not dec.stage1_passed) and (not dec.abstain or dec.delta_j_low > 0.0 or dec.high_confidence_d045):
            return False
        if dec.high_confidence_d045 and dec.abstain:
            return False
    return True


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReliabilityGateConfig:
    """Hyperparameters for the deterministic Two-Stage `CandidateReliabilityGate` (`D045`)."""

    min_headroom: float = 0.01
    ood_d2_ceiling: float = 25.0
    dispersion_penalty_weight: float = 0.5
    d2_shift_penalty_weight: float = 0.05
    epistemic_phys_z: float = 1.0
    target_coverage: float = D045_MIN_COVERAGE_FLOOR
    high_conf_precision_target: float = D045_PRECISION_TARGET
    eb_prior_pool_size: float = 40.0
    min_mad_scale: float = 1e-3
    max_scale_ratio: float = 5.0
    use_stage3_pava_calibration: bool = True
    seed: int = 0

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            min_headroom=_require_finite_float(self.min_headroom, "min_headroom", min_value=0.0),
            ood_d2_ceiling=_require_finite_float(self.ood_d2_ceiling, "ood_d2_ceiling", min_value=0.0, min_exclusive=True),
            dispersion_penalty_weight=_require_finite_float(
                self.dispersion_penalty_weight, "dispersion_penalty_weight", min_value=0.0
            ),
            d2_shift_penalty_weight=_require_finite_float(
                self.d2_shift_penalty_weight, "d2_shift_penalty_weight", min_value=0.0
            ),
            epistemic_phys_z=_require_finite_float(self.epistemic_phys_z, "epistemic_phys_z", min_value=0.0),
            target_coverage=_require_finite_float(
                self.target_coverage, "target_coverage", min_value=0.0, min_exclusive=True, max_value=1.0
            ),
            high_conf_precision_target=_require_finite_float(
                self.high_conf_precision_target,
                "high_conf_precision_target",
                min_value=0.0,
                min_exclusive=True,
                max_value=1.0,
            ),
            eb_prior_pool_size=_require_finite_float(self.eb_prior_pool_size, "eb_prior_pool_size", min_value=0.0),
            min_mad_scale=_require_finite_float(self.min_mad_scale, "min_mad_scale", min_value=0.0, min_exclusive=True),
            max_scale_ratio=_require_finite_float(self.max_scale_ratio, "max_scale_ratio", min_value=1.0),
            use_stage3_pava_calibration=_require_bool(self.use_stage3_pava_calibration, "use_stage3_pava_calibration"),
            seed=_require_int(self.seed, "seed"),
        )


@dataclass(frozen=True)
class CandidateReliabilityInput:
    """Zero-label per-candidate inputs for Two-Stage selective abstention."""

    candidate_id: str
    gene_id: str
    raw_reliability_score: float
    expected_rescue: float
    epistemic_dispersion: float
    headroom_up: float
    d2_ctrl: float
    safety_eligible: bool
    pred_residual_norm: float = 0.0
    axis_p_kernel_mass: float = 0.0
    axis_c_kernel_mass: float = 0.0
    is_donor_free: bool = False
    identifiability_weight: float = 1.0

    def __post_init__(self) -> None:
        # Numeric fields allow non-finite values at construction so Stage 1 can hard-abstain cleanly
        # in `decide(...)`, while `fit_reference(...)` rejects non-finite training inputs with ValueError.
        _set_attrs(
            self,
            candidate_id=_require_non_empty_str(self.candidate_id, "candidate_id"),
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            raw_reliability_score=_coerce_float_allow_nonfinite(self.raw_reliability_score, "raw_reliability_score"),
            expected_rescue=_coerce_float_allow_nonfinite(self.expected_rescue, "expected_rescue"),
            epistemic_dispersion=_coerce_float_allow_nonfinite(self.epistemic_dispersion, "epistemic_dispersion"),
            headroom_up=_coerce_float_allow_nonfinite(self.headroom_up, "headroom_up"),
            d2_ctrl=_coerce_float_allow_nonfinite(self.d2_ctrl, "d2_ctrl"),
            safety_eligible=_require_bool(self.safety_eligible, "safety_eligible"),
            pred_residual_norm=_coerce_float_allow_nonfinite(self.pred_residual_norm, "pred_residual_norm"),
            axis_p_kernel_mass=_coerce_float_allow_nonfinite(self.axis_p_kernel_mass, "axis_p_kernel_mass"),
            axis_c_kernel_mass=_coerce_float_allow_nonfinite(self.axis_c_kernel_mass, "axis_c_kernel_mass"),
            is_donor_free=_require_bool(self.is_donor_free, "is_donor_free"),
            identifiability_weight=_coerce_float_allow_nonfinite(self.identifiability_weight, "identifiability_weight"),
        )


@dataclass(frozen=True)
class CandidateReliabilityDecision:
    """Per-candidate Stage-1 + Stage-2 abstention decision satisfying `(delta_j_low <= 0.0) <=> abstain`."""

    candidate_id: str
    gene_id: str
    stage1_passed: bool
    stage1_abstain_reason: Stage1AbstainReason
    phys_delta_j_low: float
    aligned_reliability: float
    calibrated_probability: float
    delta_j_low: float
    abstain: bool
    high_confidence_d045: bool

    def __post_init__(self) -> None:
        if self.stage1_abstain_reason not in _VALID_STAGE1_REASONS:
            raise ValueError(f"Invalid stage1_abstain_reason: {self.stage1_abstain_reason!r}.")
        s1_passed = _require_bool(self.stage1_passed, "stage1_passed")
        dj_low = _require_finite_float(self.delta_j_low, "delta_j_low")
        abstain_flag = _require_bool(self.abstain, "abstain")
        hc_flag = _require_bool(self.high_confidence_d045, "high_confidence_d045")
        if (dj_low <= 0.0) != abstain_flag:
            raise ValueError(
                f"Hard-abstain invariant violated: delta_j_low={dj_low} vs abstain={abstain_flag}."
            )
        if not s1_passed and (not abstain_flag or dj_low > 0.0 or hc_flag):
            raise ValueError("Stage-1 failure must imply abstain=True, delta_j_low<=0.0, and high_confidence_d045=False.")
        if hc_flag and abstain_flag:
            raise ValueError("high_confidence_d045 cannot be True when abstain is True.")
        _set_attrs(
            self,
            candidate_id=_require_non_empty_str(self.candidate_id, "candidate_id"),
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            stage1_passed=s1_passed,
            phys_delta_j_low=_require_finite_float(self.phys_delta_j_low, "phys_delta_j_low"),
            aligned_reliability=_require_finite_float(self.aligned_reliability, "aligned_reliability"),
            calibrated_probability=_require_finite_float(
                self.calibrated_probability, "calibrated_probability", min_value=0.0, max_value=1.0
            ),
            delta_j_low=dj_low,
            abstain=abstain_flag,
            high_confidence_d045=hc_flag,
        )


@dataclass(frozen=True)
class ReliabilityGateSummary:
    """Pool-level diagnostics and Empirical-Bayes alignment statistics for one `decide(...)` call."""

    n_total: int
    n_stage1_passed: int
    n_retained: int
    n_high_confidence_d045: int
    coverage: float
    high_confidence_coverage: float
    eb_shrinkage_weight: float
    ref_median: float
    ref_mad: float
    target_aligned_median: float
    target_aligned_mad: float
    hard_abstain_ok: bool
    zero_retention_on_all_ineligible: bool

    def __post_init__(self) -> None:
        nt = _require_int(self.n_total, "n_total", min_value=0)
        ns1 = _require_int(self.n_stage1_passed, "n_stage1_passed", min_value=0)
        nr = _require_int(self.n_retained, "n_retained", min_value=0)
        nhc = _require_int(self.n_high_confidence_d045, "n_high_confidence_d045", min_value=0)
        if ns1 > nt or nr > ns1 or nhc > nr:
            raise ValueError(
                f"Inconsistent counts: n_total={nt}, n_stage1_passed={ns1}, n_retained={nr}, n_high_conf={nhc}."
            )
        _set_attrs(
            self,
            n_total=nt,
            n_stage1_passed=ns1,
            n_retained=nr,
            n_high_confidence_d045=nhc,
            coverage=_require_finite_float(self.coverage, "coverage", min_value=0.0, max_value=1.0),
            high_confidence_coverage=_require_finite_float(
                self.high_confidence_coverage, "high_confidence_coverage", min_value=0.0, max_value=1.0
            ),
            eb_shrinkage_weight=_require_finite_float(
                self.eb_shrinkage_weight, "eb_shrinkage_weight", min_value=0.0, max_value=1.0
            ),
            ref_median=_require_finite_float(self.ref_median, "ref_median"),
            ref_mad=_require_finite_float(self.ref_mad, "ref_mad", min_value=0.0, min_exclusive=True),
            target_aligned_median=_require_finite_float(self.target_aligned_median, "target_aligned_median"),
            target_aligned_mad=_require_finite_float(
                self.target_aligned_mad, "target_aligned_mad", min_value=0.0, min_exclusive=True
            ),
            hard_abstain_ok=_require_bool(self.hard_abstain_ok, "hard_abstain_ok"),
            zero_retention_on_all_ineligible=_require_bool(
                self.zero_retention_on_all_ineligible, "zero_retention_on_all_ineligible"
            ),
        )


@dataclass(frozen=True)
class ReliabilityEvalMetrics:
    """Evaluation summary for selective abstention across both `coverage >= 0.25` and `D045 >= 0.80` tiers."""

    split_name: str
    n_total: int
    n_retained: int
    coverage: float
    base_hit_rate: float
    retained_hit_precision: float
    precision_lift_vs_base: float
    high_conf_n_retained: int
    high_conf_coverage: float
    high_conf_precision: float
    retained_mean_rescue: float
    abstained_mean_rescue: float
    hard_abstain_ok: bool
    permutation_max_abs_diff: float

    def __post_init__(self) -> None:
        nt = _require_int(self.n_total, "n_total", min_value=1)
        nr = _require_int(self.n_retained, "n_retained", min_value=0)
        nhc = _require_int(self.high_conf_n_retained, "high_conf_n_retained", min_value=0)
        if nr > nt or nhc > nr:
            raise ValueError(f"Inconsistent eval counts: n_total={nt}, n_retained={nr}, high_conf_n_retained={nhc}.")
        _set_attrs(
            self,
            split_name=_require_non_empty_str(self.split_name, "split_name"),
            n_total=nt,
            n_retained=nr,
            coverage=_require_finite_float(self.coverage, "coverage", min_value=0.0, max_value=1.0),
            base_hit_rate=_require_finite_float(self.base_hit_rate, "base_hit_rate", min_value=0.0, max_value=1.0),
            retained_hit_precision=_require_finite_float(
                self.retained_hit_precision, "retained_hit_precision", min_value=0.0, max_value=1.0
            ),
            precision_lift_vs_base=_require_finite_float(self.precision_lift_vs_base, "precision_lift_vs_base"),
            high_conf_n_retained=nhc,
            high_conf_coverage=_require_finite_float(
                self.high_conf_coverage, "high_conf_coverage", min_value=0.0, max_value=1.0
            ),
            high_conf_precision=_require_finite_float(
                self.high_conf_precision, "high_conf_precision", min_value=0.0, max_value=1.0
            ),
            retained_mean_rescue=_require_finite_float(self.retained_mean_rescue, "retained_mean_rescue"),
            abstained_mean_rescue=_require_finite_float(self.abstained_mean_rescue, "abstained_mean_rescue"),
            hard_abstain_ok=_require_bool(self.hard_abstain_ok, "hard_abstain_ok"),
            permutation_max_abs_diff=_require_finite_float(
                self.permutation_max_abs_diff, "permutation_max_abs_diff", min_value=0.0
            ),
        )


# ---------------------------------------------------------------------------
# Two-Stage CandidateReliabilityGate
# ---------------------------------------------------------------------------


class CandidateReliabilityGate:
    """Two-Stage permutation-invariant reliability gate wrapping `Stage 3` `SelectiveReliabilityHead`."""

    config: ReliabilityGateConfig

    def __init__(self, config: ReliabilityGateConfig | None = None) -> None:
        cfg = ReliabilityGateConfig() if config is None else config
        if not isinstance(cfg, ReliabilityGateConfig):
            raise ValueError(f"config must be ReliabilityGateConfig or None, got {type(cfg).__name__}.")
        self.config = cfg
        self._is_fitted: bool = False
        self._stage3_head: SelectiveReliabilityHead | None = None
        self._stage3_blend_weight: float = 0.0
        self._ref_median: float = 0.0
        self._ref_mad: float = float(cfg.min_mad_scale)
        self._operating_cutoff: float = 0.0
        self._high_conf_cutoff: float = 0.0
        self._score_pava_x: np.ndarray = np.zeros((0,), dtype=np.float64)
        self._score_pava_y: np.ndarray = np.zeros((0,), dtype=np.float64)

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def stage3_head(self) -> SelectiveReliabilityHead | None:
        return self._stage3_head

    def _compute_composite_score(self, inp: CandidateReliabilityInput) -> float:
        return float(
            inp.raw_reliability_score
            - self.config.dispersion_penalty_weight * max(0.0, inp.epistemic_dispersion)
            - self.config.d2_shift_penalty_weight * math.log1p(max(0.0, inp.d2_ctrl))
        )

    def _evaluate_stage1(self, inp: CandidateReliabilityInput) -> tuple[bool, Stage1AbstainReason, float]:
        """Stage 1 absolute physical & safety hard-abstain (purely per-candidate, order-independent)."""
        cfg = self.config
        phys_lcb = _compute_phys_lcb(inp, cfg.epistemic_phys_z)

        # 1. Headroom check (including non-finite headroom_up)
        if not math.isfinite(inp.headroom_up) or inp.headroom_up < cfg.min_headroom:
            return False, "low_headroom", phys_lcb

        # 2. Multi-tissue safety eligibility check
        if not inp.safety_eligible:
            return False, "safety_ineligible", phys_lcb

        # 3. Worst-quantile physical directional rescue + finiteness of score/feature inputs
        if not _are_core_fields_finite(inp) or phys_lcb <= 0.0:
            safe_lcb = min(0.0, phys_lcb) if math.isfinite(phys_lcb) else -1.0
            return False, "nonpositive_phys_lcb", safe_lcb

        # 4. Control-only OOD Mahalanobis/shift ceiling (including non-finite d2_ctrl)
        if not math.isfinite(inp.d2_ctrl) or inp.d2_ctrl < 0.0 or inp.d2_ctrl > cfg.ood_d2_ceiling:
            return False, "ood_ceiling", phys_lcb

        return True, "ok", phys_lcb

    def _validate_oof_inputs(
        self,
        oof_inputs: Sequence[CandidateReliabilityInput],
        oof_hit_labels: Sequence[float] | None,
        group_ids: Sequence[str] | None,
    ) -> tuple[np.ndarray, np.ndarray, list[str] | None]:
        n = len(oof_inputs)
        if n < 2:
            raise ValueError(f"fit_reference requires at least 2 valid reference samples, got {n}.")

        for idx, inp in enumerate(oof_inputs):
            if not isinstance(inp, CandidateReliabilityInput):
                raise ValueError(
                    f"oof_inputs[{idx}] must be CandidateReliabilityInput, got {type(inp).__name__}."
                )
            _require_finite_float(inp.raw_reliability_score, f"oof_inputs[{idx}].raw_reliability_score")
            _require_finite_float(inp.expected_rescue, f"oof_inputs[{idx}].expected_rescue")
            _require_finite_float(inp.epistemic_dispersion, f"oof_inputs[{idx}].epistemic_dispersion", min_value=0.0)
            _require_finite_float(inp.headroom_up, f"oof_inputs[{idx}].headroom_up", min_value=0.0)
            _require_finite_float(inp.d2_ctrl, f"oof_inputs[{idx}].d2_ctrl", min_value=0.0)
            _require_finite_float(inp.pred_residual_norm, f"oof_inputs[{idx}].pred_residual_norm", min_value=0.0)
            _require_finite_float(inp.axis_p_kernel_mass, f"oof_inputs[{idx}].axis_p_kernel_mass", min_value=0.0)
            _require_finite_float(inp.axis_c_kernel_mass, f"oof_inputs[{idx}].axis_c_kernel_mass", min_value=0.0)
            _require_finite_float(
                inp.identifiability_weight,
                f"oof_inputs[{idx}].identifiability_weight",
                min_value=0.0,
                max_value=1.0,
            )

        cleaned_groups: list[str] | None = None
        if group_ids is not None:
            if len(group_ids) != n:
                raise ValueError(f"group_ids length ({len(group_ids)}) must match oof_inputs ({n}).")
            cleaned_groups = [_require_non_empty_str(g, "group_ids item") for g in group_ids]

        if oof_hit_labels is not None:
            if len(oof_hit_labels) != n:
                raise ValueError(f"oof_hit_labels length ({len(oof_hit_labels)}) must match oof_inputs ({n}).")
            label_vals = np.asarray(
                [
                    float(1.0 if v else 0.0)
                    if isinstance(v, (bool, np.bool_))
                    else _require_finite_float(v, "oof_hit_labels item")
                    for v in oof_hit_labels
                ],
                dtype=np.float64,
            )
            if float(np.min(label_vals)) >= 0.0 and float(np.max(label_vals)) <= 1.0:
                y_hit = (label_vals >= 0.5).astype(np.float64)
                errors = np.clip(1.0 - label_vals, 0.0, 1.0)
            else:
                y_hit = (label_vals > 0.0).astype(np.float64)
                errors = np.maximum(0.0, float(np.max(label_vals)) - label_vals)
        else:
            exp_rescues = np.asarray([inp.expected_rescue for inp in oof_inputs], dtype=np.float64)
            if float(np.max(exp_rescues) - np.min(exp_rescues)) > _CONST_SPREAD_TOL:
                y_hit = np.clip((rankdata(exp_rescues, method="average") - 1.0) / float(n - 1), 0.0, 1.0)
            else:
                raw_arr = np.asarray([inp.raw_reliability_score for inp in oof_inputs], dtype=np.float64)
                if float(np.max(raw_arr) - np.min(raw_arr)) > _CONST_SPREAD_TOL:
                    y_hit = np.clip((rankdata(raw_arr, method="average") - 1.0) / float(n - 1), 0.0, 1.0)
                else:
                    y_hit = np.full((n,), 0.5, dtype=np.float64)
            errors = np.maximum(0.0, float(np.max(exp_rescues)) - exp_rescues)

        return y_hit, errors, cleaned_groups

    def _calibrate_high_conf_cutoff(
        self,
        scores_ref: np.ndarray,
        y_hit_ref: np.ndarray,
        p_cal_ref: np.ndarray,
        operating_cutoff: float,
        ref_mad: float,
    ) -> float:
        """Select lowest threshold `>= operating_cutoff` achieving `high_conf_precision_target` without relaxation."""
        target = self.config.high_conf_precision_target
        unique_sorted = np.unique(np.sort(scores_ref, kind="mergesort"))
        for cand_thresh in unique_sorted:
            t_val = float(cand_thresh)
            if t_val < operating_cutoff:
                continue
            mask = scores_ref >= t_val
            if not np.any(mask):
                continue
            emp_prec = float(np.mean(y_hit_ref[mask]))
            min_p_cal = float(np.min(p_cal_ref[mask]))
            if emp_prec + RELIABILITY_INVARIANCE_TOL >= target and min_p_cal + RELIABILITY_INVARIANCE_TOL >= target:
                return t_val
        # If no prefix reaches `high_conf_precision_target` on OOF, keep the threshold honestly unreachable.
        return float(np.max(scores_ref)) + max(ref_mad, 1.0)

    def fit_reference(
        self,
        oof_inputs: Sequence[CandidateReliabilityInput],
        oof_hit_labels: Sequence[float] | None = None,
        *,
        group_ids: Sequence[str] | None = None,
    ) -> CandidateReliabilityGate:
        """Calibrate reference OOF `(median, MAD)`, cutoffs, and wrapped PAVA head strictly on training OOF.

        Raises:
            ValueError: Fewer than `2` valid reference samples, mismatched lengths, or non-finite values.
        """
        y_hit_all, errors_all, cleaned_groups = self._validate_oof_inputs(oof_inputs, oof_hit_labels, group_ids)
        n = len(oof_inputs)

        stage1_passed_mask = np.asarray([self._evaluate_stage1(inp)[0] for inp in oof_inputs], dtype=bool)
        all_scores = np.asarray([self._compute_composite_score(inp) for inp in oof_inputs], dtype=np.float64)

        n_s1 = int(np.sum(stage1_passed_mask))
        ref_mask = stage1_passed_mask if n_s1 >= 2 else np.ones((n,), dtype=bool)
        scores_ref = all_scores[ref_mask]
        y_hit_ref = y_hit_all[ref_mask]

        ref_median = _deterministic_median(scores_ref)
        ref_mad = _deterministic_mad(scores_ref, ref_median, self.config.min_mad_scale)

        x_knots, y_knots = pava_isotonic_regression(scores_ref, y_hit_ref)
        y_knots = np.clip(y_knots, 0.0, 1.0)
        p_score_ref = np.clip(evaluate_pava(scores_ref, x_knots, y_knots), 0.0, 1.0)

        stage3_head: SelectiveReliabilityHead | None = None
        blend_w = 0.0
        p_s3_ref = p_score_ref
        if self.config.use_stage3_pava_calibration:
            s3_features = [_to_stage3_features(inp) for inp in oof_inputs]
            s3_head = SelectiveReliabilityHead(ReliabilityHeadConfig(seed=self.config.seed))
            s3_head.fit(s3_features, errors_all.tolist(), group_ids=cleaned_groups)
            s3_preds = s3_head.predict(s3_features)
            s3_probs_all = np.asarray([p.calibrated_reliability for p in s3_preds], dtype=np.float64)
            p_s3_ref = s3_probs_all[ref_mask]
            if float(np.std(p_s3_ref)) > _STAGE3_SIGNAL_STD_TOL and _safe_pearson_1d(p_s3_ref, y_hit_ref) > 0.05:
                blend_w = _STAGE3_BLEND_WEIGHT
            stage3_head = s3_head

        p_cal_ref = np.clip((1.0 - blend_w) * p_score_ref + blend_w * p_s3_ref, 0.0, 1.0)

        oof_s1_rate = float(n_s1) / float(n) if n_s1 >= 2 else 1.0
        base_keep_frac = min(0.95, self.config.target_coverage / max(oof_s1_rate, 1e-6))
        keep_frac = min(0.95, max(base_keep_frac * 1.2, min(0.50, base_keep_frac * 2.0)))
        operating_cutoff = _deterministic_quantile(scores_ref, 1.0 - keep_frac)
        if float(np.max(scores_ref) - np.min(scores_ref)) <= _CONST_SPREAD_TOL:
            operating_cutoff = float(np.min(scores_ref)) - 1e-6
        elif float(np.mean(scores_ref > operating_cutoff)) < min(keep_frac, self.config.target_coverage):
            lower_scores = scores_ref[scores_ref < operating_cutoff]
            if lower_scores.size > 0:
                operating_cutoff = 0.5 * (float(np.max(lower_scores)) + operating_cutoff)
            else:
                operating_cutoff = operating_cutoff - 1e-6

        high_conf_cutoff = self._calibrate_high_conf_cutoff(
            scores_ref, y_hit_ref, p_cal_ref, operating_cutoff, ref_mad
        )

        self._stage3_head = stage3_head
        self._stage3_blend_weight = blend_w
        self._ref_median = ref_median
        self._ref_mad = ref_mad
        self._operating_cutoff = operating_cutoff
        self._high_conf_cutoff = high_conf_cutoff
        self._score_pava_x = x_knots
        self._score_pava_y = y_knots
        self._is_fitted = True
        return self

    def _compute_stage2_alignment(
        self,
        inputs: Sequence[CandidateReliabilityInput],
        elig_indices: Sequence[int],
    ) -> tuple[float, float, float, float, float]:
        n_elig = len(elig_indices)
        if n_elig == 0:
            eb_weight = 0.0
            pool_median = self._ref_median
            target_aligned_median = self._ref_median
            target_aligned_mad = self._ref_mad
            scale_ratio = 1.0
        else:
            elig_scores = np.asarray([self._compute_composite_score(inputs[i]) for i in elig_indices], dtype=np.float64)
            pool_median = _deterministic_median(elig_scores)
            pool_mad = _deterministic_mad(elig_scores, pool_median, self.config.min_mad_scale)
            eb_weight = float(n_elig) / (float(n_elig) + self.config.eb_prior_pool_size)
            target_aligned_median = float(eb_weight * pool_median + (1.0 - eb_weight) * self._ref_median)
            target_aligned_mad = float(
                max(self.config.min_mad_scale, eb_weight * pool_mad + (1.0 - eb_weight) * self._ref_mad)
            )
            raw_ratio = self._ref_mad / max(self.config.min_mad_scale, pool_mad)
            scale_ratio = float(min(self.config.max_scale_ratio, max(1.0 / self.config.max_scale_ratio, raw_ratio)))
        return eb_weight, pool_median, target_aligned_median, target_aligned_mad, scale_ratio

    def _align_score(
        self,
        raw_score: float,
        eb_weight: float,
        pool_median: float,
        scale_ratio: float,
    ) -> float:
        pool_aligned = self._ref_median + (raw_score - pool_median) * scale_ratio
        return float(eb_weight * pool_aligned + (1.0 - eb_weight) * raw_score)

    def _build_stage1_failed_decision(
        self,
        inp: CandidateReliabilityInput,
        s1_reason: Stage1AbstainReason,
        phys_lcb: float,
        eb_weight: float,
        pool_median: float,
        scale_ratio: float,
    ) -> CandidateReliabilityDecision:
        raw_score = self._compute_composite_score(inp)
        aligned = (
            self._align_score(raw_score, eb_weight, pool_median, scale_ratio)
            if math.isfinite(raw_score)
            else float(self._ref_median - 10.0 * self._ref_mad)
        )
        safe_lcb = phys_lcb if math.isfinite(phys_lcb) else -1.0
        return CandidateReliabilityDecision(
            candidate_id=inp.candidate_id,
            gene_id=inp.gene_id,
            stage1_passed=False,
            stage1_abstain_reason=s1_reason,
            phys_delta_j_low=safe_lcb,
            aligned_reliability=aligned,
            calibrated_probability=0.0,
            delta_j_low=float(min(0.0, safe_lcb)),
            abstain=True,
            high_confidence_d045=False,
        )

    def _build_stage2_decision(
        self,
        inp: CandidateReliabilityInput,
        phys_lcb: float,
        eb_weight: float,
        pool_median: float,
        scale_ratio: float,
        s3_prob: float | None,
    ) -> CandidateReliabilityDecision:
        raw_score = self._compute_composite_score(inp)
        aligned = self._align_score(raw_score, eb_weight, pool_median, scale_ratio)
        p_score = float(
            np.clip(
                evaluate_pava(np.asarray([aligned], dtype=np.float64), self._score_pava_x, self._score_pava_y)[0],
                0.0,
                1.0,
            )
        )
        if s3_prob is not None and self._stage3_blend_weight > 0.0:
            p_cal = float(
                np.clip(
                    (1.0 - self._stage3_blend_weight) * p_score + self._stage3_blend_weight * s3_prob,
                    0.0,
                    1.0,
                )
            )
        else:
            p_cal = p_score

        margin = aligned - self._operating_cutoff
        if margin > 0.0:
            gate_factor = margin / (margin + self._ref_mad)
            dj_low = float(phys_lcb * gate_factor)
            if dj_low <= 0.0:
                dj_low = float(min(phys_lcb, RELIABILITY_INVARIANCE_TOL))
        else:
            dj_low = float(margin)

        abstain_flag = bool(dj_low <= 0.0)
        high_conf = bool(
            (not abstain_flag)
            and (aligned >= self._high_conf_cutoff - RELIABILITY_INVARIANCE_TOL)
            and (p_cal >= self.config.high_conf_precision_target - RELIABILITY_INVARIANCE_TOL)
        )
        return CandidateReliabilityDecision(
            candidate_id=inp.candidate_id,
            gene_id=inp.gene_id,
            stage1_passed=True,
            stage1_abstain_reason="ok",
            phys_delta_j_low=phys_lcb,
            aligned_reliability=aligned,
            calibrated_probability=p_cal,
            delta_j_low=dj_low,
            abstain=abstain_flag,
            high_confidence_d045=high_conf,
        )

    def decide(
        self,
        inputs: Sequence[CandidateReliabilityInput],
    ) -> tuple[tuple[CandidateReliabilityDecision, ...], ReliabilityGateSummary]:
        """Apply Stage-1 absolute hard-abstain followed by Stage-2 label-free Empirical-Bayes context alignment."""
        if not self._is_fitted:
            raise RuntimeError("CandidateReliabilityGate must be fitted via fit_reference(...) before calling decide(...).")

        n_total = len(inputs)
        if n_total == 0:
            return (
                (),
                ReliabilityGateSummary(
                    n_total=0,
                    n_stage1_passed=0,
                    n_retained=0,
                    n_high_confidence_d045=0,
                    coverage=0.0,
                    high_confidence_coverage=0.0,
                    eb_shrinkage_weight=0.0,
                    ref_median=self._ref_median,
                    ref_mad=self._ref_mad,
                    target_aligned_median=self._ref_median,
                    target_aligned_mad=self._ref_mad,
                    hard_abstain_ok=True,
                    zero_retention_on_all_ineligible=True,
                ),
            )

        for idx, inp in enumerate(inputs):
            if not isinstance(inp, CandidateReliabilityInput):
                raise ValueError(f"inputs[{idx}] must be CandidateReliabilityInput, got {type(inp).__name__}.")

        stage1_results = [self._evaluate_stage1(inp) for inp in inputs]
        elig_indices = [idx for idx, (passed, _, _) in enumerate(stage1_results) if passed]
        eb_weight, pool_median, target_aligned_median, target_aligned_mad, scale_ratio = self._compute_stage2_alignment(
            inputs, elig_indices
        )

        s3_probs: list[float] | None = None
        if self._stage3_head is not None:
            s3_preds = self._stage3_head.predict([_to_stage3_features(inp) for inp in inputs])
            s3_probs = [p.calibrated_reliability for p in s3_preds]

        decisions = tuple(
            self._build_stage2_decision(
                inp, phys_lcb, eb_weight, pool_median, scale_ratio, None if s3_probs is None else s3_probs[idx]
            )
            if s1_passed
            else self._build_stage1_failed_decision(inp, s1_reason, phys_lcb, eb_weight, pool_median, scale_ratio)
            for idx, (inp, (s1_passed, s1_reason, phys_lcb)) in enumerate(zip(inputs, stage1_results, strict=True))
        )

        n_elig = len(elig_indices)
        n_retained = sum(1 for d in decisions if not d.abstain)
        n_high_conf = sum(1 for d in decisions if d.high_confidence_d045)
        summary = ReliabilityGateSummary(
            n_total=n_total,
            n_stage1_passed=n_elig,
            n_retained=n_retained,
            n_high_confidence_d045=n_high_conf,
            coverage=float(n_retained) / float(n_total),
            high_confidence_coverage=float(n_high_conf) / float(n_total),
            eb_shrinkage_weight=eb_weight,
            ref_median=self._ref_median,
            ref_mad=self._ref_mad,
            target_aligned_median=target_aligned_median,
            target_aligned_mad=target_aligned_mad,
            hard_abstain_ok=_check_decisions_hard_abstain_ok(decisions),
            zero_retention_on_all_ineligible=bool(n_elig > 0 or n_retained == 0),
        )
        return decisions, summary


# ---------------------------------------------------------------------------
# Evaluation & Permutation-Invariance Audit
# ---------------------------------------------------------------------------


def evaluate_reliability_gate(
    split_name: str,
    decisions: Sequence[CandidateReliabilityDecision],
    observed_rescues: Sequence[float],
    hit_labels: Sequence[bool],
    *,
    summary: ReliabilityGateSummary | None = None,
    permutation_max_abs_diff: float = 0.0,
) -> ReliabilityEvalMetrics:
    """Compute retained precision, precision lift, high-confidence `D045` tier metrics, and hard-abstain audit."""
    sname = _require_non_empty_str(split_name, "split_name")
    perm_diff = _require_finite_float(permutation_max_abs_diff, "permutation_max_abs_diff", min_value=0.0)
    rescues, hits = _validate_eval_inputs(decisions, observed_rescues, hit_labels)

    n_total = len(decisions)
    hits_arr = np.asarray(hits, dtype=np.float64)
    retained_mask = np.asarray([not d.abstain for d in decisions], dtype=bool)
    abstained_mask = ~retained_mask
    high_conf_mask = np.asarray([d.high_confidence_d045 for d in decisions], dtype=bool)

    n_retained = int(np.sum(retained_mask))
    high_conf_n = int(np.sum(high_conf_mask))
    base_hit_rate = float(np.mean(hits_arr))
    retained_prec = float(np.mean(hits_arr[retained_mask])) if n_retained > 0 else 0.0
    precision_lift = float(retained_prec - base_hit_rate) if n_retained > 0 else 0.0
    high_conf_prec = float(np.mean(hits_arr[high_conf_mask])) if high_conf_n > 0 else 0.0

    retained_mean_rescue = float(np.mean(rescues[retained_mask])) if n_retained > 0 else 0.0
    abstained_mean_rescue = float(np.mean(rescues[abstained_mask])) if np.any(abstained_mask) else 0.0

    hard_ok = _check_decisions_hard_abstain_ok(decisions)
    if summary is not None:
        if not isinstance(summary, ReliabilityGateSummary):
            raise ValueError(f"summary must be ReliabilityGateSummary or None, got {type(summary).__name__}.")
        hard_ok = bool(
            hard_ok
            and summary.hard_abstain_ok
            and summary.zero_retention_on_all_ineligible
            and summary.n_total == n_total
            and summary.n_retained == n_retained
        )

    return ReliabilityEvalMetrics(
        split_name=sname,
        n_total=n_total,
        n_retained=n_retained,
        coverage=float(n_retained) / float(n_total),
        base_hit_rate=base_hit_rate,
        retained_hit_precision=retained_prec,
        precision_lift_vs_base=precision_lift,
        high_conf_n_retained=high_conf_n,
        high_conf_coverage=float(high_conf_n) / float(n_total),
        high_conf_precision=high_conf_prec,
        retained_mean_rescue=retained_mean_rescue,
        abstained_mean_rescue=abstained_mean_rescue,
        hard_abstain_ok=hard_ok,
        permutation_max_abs_diff=perm_diff,
    )


def audit_reliability_permutation_invariance(
    gate: CandidateReliabilityGate,
    inputs: Sequence[CandidateReliabilityInput],
    *,
    seed: int = 0,
) -> float:
    """Verify candidate-pool permutation invariance and return max absolute difference in `delta_j_low` (`< 1e-12`)."""
    if not isinstance(gate, CandidateReliabilityGate):
        raise ValueError(f"gate must be CandidateReliabilityGate, got {type(gate).__name__}.")
    seed_int = _require_int(seed, "seed")
    n = len(inputs)
    base_decisions, _ = gate.decide(inputs)
    if n <= 1:
        return 0.0

    rng = np.random.default_rng(seed_int)
    perms: list[np.ndarray] = [
        np.arange(n - 1, -1, -1, dtype=np.int64),
        rng.permutation(n).astype(np.int64, copy=False),
        rng.permutation(n).astype(np.int64, copy=False),
    ]

    max_diff = 0.0
    for perm in perms:
        perm_inputs = [inputs[int(i)] for i in perm]
        perm_decisions, _ = gate.decide(perm_inputs)
        for pos, orig_idx_np in enumerate(perm):
            orig_idx = int(orig_idx_np)
            d_base = base_decisions[orig_idx]
            d_perm = perm_decisions[pos]
            if (
                d_base.stage1_passed != d_perm.stage1_passed
                or d_base.stage1_abstain_reason != d_perm.stage1_abstain_reason
                or d_base.abstain != d_perm.abstain
                or d_base.high_confidence_d045 != d_perm.high_confidence_d045
            ):
                return float("inf")
            max_diff = max(
                max_diff,
                abs(d_base.delta_j_low - d_perm.delta_j_low),
                abs(d_base.aligned_reliability - d_perm.aligned_reliability),
                abs(d_base.calibrated_probability - d_perm.calibrated_probability),
            )
    return float(max_diff)
