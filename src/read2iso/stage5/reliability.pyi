"""Public interface stub for `read2iso.stage5.reliability` (`M18A-T2`, `D038`/`D045`).

Implements the deterministic, permutation-invariant Two-Stage `CandidateReliabilityGate` wrapping
`read2iso.stage3.feedback.SelectiveReliabilityHead`:

  - **Stage 1 (Absolute Physical & Safety Hard-Abstain — executes first, can abstain 100% on negative/OOD loci)**:
    Hard-abstains (`delta_j_low <= 0.0`, `abstain == True`) whenever:
      1. `headroom_up < min_headroom`,
      2. `safety_eligible == False`,
      3. worst-quantile physical rescue `phys_delta_j_low <= 0.0`, or
      4. `d2_ctrl > ood_d2_ceiling`.
  - **Stage 2 (Label-Free Target-Context Alignment with Empirical-Bayes Small-Pool Shrinkage)**:
    Over the `n_elig` Stage-1-passing candidates, computes unlabeled `(median, MAD)` and shrinks toward
    reference training-OOF `(ref_median, ref_mad)` with deterministic weight
    `w = n_elig / (n_elig + eb_prior_pool_size)`. Aligns scores back to the reference OOF scale before applying
    pre-registered cutoffs — recovering `>= 0.25` coverage on large shifted pools (e.g., `K562`) without target
    labels and without forcing spurious retentions on tiny or all-negative loci.
  - Preserves `(delta_j_low <= 0.0) <=> (abstain == True)` identically and reports both the `coverage >= 0.25`
    operating point and the `D045 >= 0.80` high-confidence precision tier.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from read2iso.stage3.feedback import SelectiveReliabilityHead

D045_PRECISION_TARGET: float
D045_MIN_COVERAGE_FLOOR: float
RELIABILITY_INVARIANCE_TOL: float

Stage1AbstainReason = Literal[
    "ok",
    "low_headroom",
    "safety_ineligible",
    "nonpositive_phys_lcb",
    "ood_ceiling",
]


@dataclass(frozen=True)
class ReliabilityGateConfig:
    """Hyperparameters for the deterministic Two-Stage `CandidateReliabilityGate` (`D045`)."""

    min_headroom: float = ...
    ood_d2_ceiling: float = ...
    dispersion_penalty_weight: float = ...
    d2_shift_penalty_weight: float = ...
    epistemic_phys_z: float = ...
    target_coverage: float = ...
    high_conf_precision_target: float = ...
    eb_prior_pool_size: float = ...
    min_mad_scale: float = ...
    max_scale_ratio: float = ...
    use_stage3_pava_calibration: bool = ...
    seed: int = ...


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
    pred_residual_norm: float = ...
    axis_p_kernel_mass: float = ...
    axis_c_kernel_mass: float = ...
    is_donor_free: bool = ...
    identifiability_weight: float = ...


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


class CandidateReliabilityGate:
    """Two-Stage permutation-invariant reliability gate wrapping `Stage 3` `SelectiveReliabilityHead`."""

    config: ReliabilityGateConfig

    def __init__(self, config: ReliabilityGateConfig | None = None) -> None: ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def stage3_head(self) -> SelectiveReliabilityHead | None: ...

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
        ...

    def decide(
        self,
        inputs: Sequence[CandidateReliabilityInput],
    ) -> tuple[tuple[CandidateReliabilityDecision, ...], ReliabilityGateSummary]:
        """Apply Stage-1 absolute hard-abstain followed by Stage-2 label-free Empirical-Bayes context alignment."""
        ...


def evaluate_reliability_gate(
    split_name: str,
    decisions: Sequence[CandidateReliabilityDecision],
    observed_rescues: Sequence[float],
    hit_labels: Sequence[bool],
    *,
    summary: ReliabilityGateSummary | None = None,
    permutation_max_abs_diff: float = ...,
) -> ReliabilityEvalMetrics:
    """Compute retained precision, precision lift, high-confidence `D045` tier metrics, and hard-abstain audit."""
    ...


def audit_reliability_permutation_invariance(
    gate: CandidateReliabilityGate,
    inputs: Sequence[CandidateReliabilityInput],
    *,
    seed: int = ...,
) -> float:
    """Verify candidate-pool permutation invariance and return max absolute difference in `delta_j_low` (`< 1e-12`)."""
    ...
