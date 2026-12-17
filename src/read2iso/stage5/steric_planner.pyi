"""Public interface stub for `read2iso.stage5.steric_planner` (`M18A-T1`, `D037`/`D038`/`D045`/`D047`).

Implements the promoted Step 2.5 `r1_b0_a2` cis-dynamic fusion planner (`StericASOPlanner`):
  - Hierarchical Empirical-Bayes isoform-simplex physics + decoupled `ETD2RK` rollout dynamics (`6 h`, `24 h`, `72 h`,
    `log(P/P0)`) + multi-geometry P-Norm reliability ensemble + physically clamped (`[-h_dn, +h_up]`) expected-rescue
    ranking fusion.
  - Strictly enforces `D037` (`chr8`, `chr9`, `chr18` excluded from `.fit(...)`) and `0% K562` treated fitting (`D047`).
  - Emits 5 aligned ablation regimes (`dynamic`, `static_comp`, `zero_feedback`, `feedback_sign_shuffled`, `random_tiling`)
    using identical candidate budgets and safety penalties.
  - Zero `AlphaGenome`, `AlphaGenome Atlas`, or `AlphaFold 3` imports (`EVAL_ONLY_NEVER_TRAIN`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from read2iso.stage5.cis_adapter import StericOligoFeatures

PLANNER_VARIANT_ID: str
PLANNER_ABLATION_REGIMES: tuple[str, ...]
D037_EXCLUDED_TRAIN_CHROMS: frozenset[str]

AblationRegime = Literal[
    "dynamic",
    "static_comp",
    "zero_feedback",
    "feedback_sign_shuffled",
    "random_tiling",
]


@dataclass(frozen=True)
class StericCandidateRecord:
    """One steric-blocking ASO or splice-switching perturbation candidate with frozen `Stage 2-4` inputs."""

    candidate_id: str
    gene_id: str
    chrom: str
    perturbation_id: str
    rbp_symbol: str
    cell_context: str
    utility_weights: np.ndarray
    p_ctrl: np.ndarray
    p_zero_fb: np.ndarray
    p_static_comp: np.ndarray
    p_dynamic: np.ndarray
    anchor_logits: np.ndarray
    delta_eta: np.ndarray
    log_delta: np.ndarray
    log_synth: np.ndarray
    domain_retention: np.ndarray
    is_ptc_nmd: np.ndarray
    gamma_m16: float
    kd_log2fc: float
    ident_weight: float
    is_nmd_exosome: bool
    k_iso_degree: float
    k_iso_max: float
    d2_ctrl: float
    safety_penalty: float
    safety_eligible: bool = ...
    oligo_features: StericOligoFeatures | None = ...
    flank_seqs: tuple[str, ...] = ...
    flashzoi_embedding: np.ndarray | None = ...
    observed_rescue: float | None = ...


@dataclass(frozen=True)
class StericPlannerConfig:
    """Hyperparameters and governance locks for `StericASOPlanner` (`HepG2` dev-only fit)."""

    ref_context: str = ...
    n_cv_folds: int = ...
    l2_reg: float = ...
    pnorm_sharp_p: float = ...
    safety_penalty_weight: float = ...
    min_headroom: float = ...
    excluded_train_chroms: frozenset[str] = ...
    seed: int = ...


@dataclass(frozen=True)
class PlannerCandidateOutput:
    """Per-candidate ranking, physically clamped expected rescue, and uncalibrated reliability inputs."""

    candidate_id: str
    gene_id: str
    score: float
    expected_rescue: float
    raw_reliability_score: float
    epistemic_dispersion: float
    headroom_up: float
    headroom_down: float
    d2_ctrl: float
    safety_eligible: bool
    safety_penalty: float
    rollout_delta_6h: float
    rollout_delta_24h: float
    rollout_delta_72h: float
    log_proteoform_ratio: float


@dataclass(frozen=True)
class PlannerPredictionBundle:
    """Aligned candidate outputs across all 5 ablation regimes plus training-OOF reliability references."""

    dynamic: tuple[PlannerCandidateOutput, ...]
    static_comp: tuple[PlannerCandidateOutput, ...]
    zero_feedback: tuple[PlannerCandidateOutput, ...]
    feedback_sign_shuffled: tuple[PlannerCandidateOutput, ...]
    random_tiling: tuple[PlannerCandidateOutput, ...]
    oof_raw_reliability: np.ndarray
    oof_epistemic_dispersion: np.ndarray
    oof_headroom_up: np.ndarray
    oof_d2_ctrl: np.ndarray
    oof_expected_rescue: np.ndarray


def compute_candidate_headroom(
    utility_weights: np.ndarray,
    p_ctrl: np.ndarray,
) -> tuple[float, float]:
    """Compute exact physical rescue headroom `(headroom_up, headroom_down)` with both entries `>= 0.0`."""
    ...


class StericASOPlanner:
    """Promoted `r1_b0_a2` cis-dynamic steric ASO planner over frozen `Stage 2-4` forward representations."""

    config: StericPlannerConfig

    def __init__(self, config: StericPlannerConfig | None = None) -> None: ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def n_train_records(self) -> int: ...

    @property
    def k562_treated_rows_in_fit(self) -> int: ...

    @property
    def d037_chrom_rows_in_fit(self) -> int: ...

    def fit(
        self,
        train_records: Sequence[StericCandidateRecord],
        *,
        fold_ids: Sequence[int] | None = None,
    ) -> StericASOPlanner:
        """Fit strictly on `D037`-clean `HepG2` records with non-None `observed_rescue` (`0` `K562`, `0` `chr8/9/18`).

        Raises:
            ValueError: Empty `train_records`, missing `observed_rescue`, `K562` row present, `chrom` in
                `excluded_train_chroms`, or non-finite input arrays.
        """
        ...

    def predict_regime(
        self,
        records: Sequence[StericCandidateRecord],
        *,
        regime: AblationRegime = ...,
        seed: int | None = None,
    ) -> tuple[PlannerCandidateOutput, ...]:
        """Predict deterministic candidate scores and physically clamped expected rescue for one ablation regime."""
        ...

    def predict_with_ablations(
        self,
        records: Sequence[StericCandidateRecord],
        *,
        seed: int | None = None,
    ) -> PlannerPredictionBundle:
        """Emit aligned outputs across `dynamic`, `static_comp`, `zero_feedback`, `feedback_sign_shuffled`, `random_tiling`."""
        ...

    def oof_reference_statistics(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(oof_raw_reliability, oof_epistemic_dispersion, oof_headroom_up, oof_d2_ctrl, oof_expected_rescue)`."""
        ...
