"""Public interface stub for `read2iso.stage4.eval_gs4` (`M17-T5`, `D037`/`D038`/`D045`/`D048`).

Executes `R03`-honest, single-touch `Gate G-S4` (`Stage 4-B` closed-loop self-rewiring virtual cell) evaluation:
  - `G-S4.1` (Stiff `0-720 h` ODE): `ETD2RK` vs. piecewise `Radau (rtol=1e-12)` (`rel_l2 < 1e-3`, `0` negatives,
    `0` divergence, `< 1e-12` CPU `float64` `0 <-> 1` isoform swap equivariance, `is_qssa == False`).
  - `G-S4.2` (Signed `K_iso` Feedback + `q(P)` + `0% K562-treated` Wiener Damping): Side-by-side `val` (`HepG2`),
    `Transport` (`K562`), and single-touch `test` (`Zero_shot_c`, `Unseen_p`, pooled `test`), jointly gating BOTH
    identifiability-weighted JSD and `Systema Pearson Delta_pert` against isolated feedback-only sign-shuffled
    negative control, kinetic zero-feedback (`lambda=0`), and static-composition ablations, plus `PTBP1`/`SFPQ`/
    `HNRNPK` repressor & NMD direction/JSD and `< 1e-12` swap equivariance.
  - `G-S4.3` (Longitudinal Trajectories): `Xu et al. 2026` (`D037`-clean gene-disjoint CV `xu_val` MAE/JSD < Eq. 3),
    `GSE245323` 5-day differentiation anchor, and strict zero-shot Day-0-initialized `Schubert et al. 2026` (`E3` vs `IsoB11`).
  - `G-S4.4` (Single-Cell Population Decoder): Exact abundance-space mean conservation (`max_abs_mean_err < 1e-12`,
    `min_abundance >= 0`) and `Longcell` (`Jurkat`) `E-distance` / `Wasserstein-1` / `J(t)` vs. control-covariance copula.
  - `G-S4.5` (Governance, Provenance & Honest `UNRESOLVED` Disclosure): `0` touches to `D037` `gse245324_local`,
    `EVAL_ONLY_NEVER_TRAIN` intact, `include_nuisance == False`, `k562_treated_rows_in_fit == 0`, unchanged
    `benchmark.source_hash()`, cryptographic SHA-256 `SingleTouchTestReceipt` refusing overwrite, and explicit
    `UNRESOLVED / Unavailable` entries for exogenous `A -> B` vs. `B -> A` and demux-blocked `CRISPore-seq`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage4.closed_loop_ode import StiffSolverAuditReport, TrajectoryEvalMetrics
from read2iso.stage4.population_decoder import SingleCellEvalMetrics
from read2iso.stage4.signed_feedback import FeedbackAblationMetrics, FeedbackSwapAuditReport

GATE_GS4_SCHEMA_VERSION: int


class Stage4BSingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S4` test report."""


@dataclass(frozen=True)
class GateGS4Config:
    """Non-relaxed `Gate G-S4` acceptance thresholds (`M17`, `R03`-honest)."""

    max_stiff_rel_l2: float = ...
    max_swap_err: float = ...
    max_pop_mean_err: float = ...
    min_val_jsd_gain_vs_zero_fb: float = ...
    min_val_jsd_gain_vs_sign_shuffled: float = ...
    min_val_systema_gain_vs_sign_shuffled: float = ...
    min_transport_jsd_gain_vs_zero_fb: float = ...
    min_transport_systema_gain_vs_sign_shuffled: float = ...
    min_xu_mae_gain_vs_eq3: float = ...


@dataclass(frozen=True)
class Stage4BGovernanceAudit:
    """Governance and provenance verification record for `Gate G-S4.5`."""

    d037_confirmation_locked_touched: bool
    gse245324_local_touched: bool
    d037_excluded_gene_count: int
    allow_training_on_eval_only_outputs: bool
    eval_only_blocked_models: tuple[str, ...]
    include_nuisance_at_eval: bool
    k562_treated_rows_in_fit: int
    val_rows_in_fit: int
    schubert_zero_shot_only: bool
    benchmark_source_hash: str
    expected_benchmark_source_hash: str
    passed: bool


@dataclass(frozen=True)
class GateGS4Report:
    """Complete, `R03`-honest `Gate G-S4` (`Stage 4-B`) evaluation report."""

    schema_version: int
    eval_mode: Literal["val_only", "single_touch_test"]
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    stiff_solver_audit: StiffSolverAuditReport
    feedback_metrics_by_split: Mapping[str, FeedbackAblationMetrics]
    feedback_swap_audit: FeedbackSwapAuditReport
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics]
    population_metrics: SingleCellEvalMetrics
    governance_audit: Stage4BGovernanceAudit
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    test_receipt: SingleTouchTestReceipt | None
    notes: tuple[str, ...]


def build_stage4b_unresolved_dimensions(
    *,
    feedback_metrics_by_split: Mapping[str, FeedbackAblationMetrics],
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics],
    population_metrics: SingleCellEvalMetrics,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `UNRESOLVED / Unavailable` disclosure table (including exogenous `A -> B` and `CRISPore-seq`)."""
    ...


def evaluate_gate_gs4(
    *,
    eval_mode: Literal["val_only", "single_touch_test"],
    stiff_solver_audit: StiffSolverAuditReport,
    feedback_metrics_by_split: Mapping[str, FeedbackAblationMetrics],
    feedback_swap_audit: FeedbackSwapAuditReport,
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics],
    population_metrics: SingleCellEvalMetrics,
    governance_audit: Stage4BGovernanceAudit,
    test_receipt: SingleTouchTestReceipt | None = None,
    cfg: GateGS4Config | None = None,
    notes: Sequence[str] = ...,
) -> GateGS4Report:
    """Compute `R03`-honest `Gate G-S4` verdict across all 5 sub-gates (`G-S4.1`..`G-S4.5`) without relaxing thresholds."""
    ...


def gate_gs4_report_to_dict(report: GateGS4Report) -> dict[str, object]:
    """Serialize `GateGS4Report` to a JSON-compatible dictionary."""
    ...


def write_single_touch_gs4_report(
    report: GateGS4Report,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS4Report` JSON; raises `Stage4BSingleTouchGuardError` if `single_touch_test` file exists."""
    ...
