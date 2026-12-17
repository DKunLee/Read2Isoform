"""Public interface stub for `read2iso.stage4.closed_loop_ode` (`M17-T1`, `D037`/`D038`/`D045`/`D048`).

Implements the stiff-safe `0-720 h` (`0-30` day) closed-loop self-rewiring isoform-mRNA + proteoform ODE
integrator promoted from the M17 Build-to-Learn funnel (`V2` event-aligned `ETD2RK` + `V1` exact `phi_1`/`phi_2`
Taylor guards; `V3` adiabatic QSSA explicitly killed):

  dm_{g,k}/dt = alpha_{0,g,k} * kd_g(t) * exp(2 * tanh(0.5 * (W_signed @ dq(P))_{g,k})) - delta_{g,k} * m_{g,k}
  dP_g/dt     = k_{tl,g} * (sum_k w_{iso,g,k} * m_{g,k}) / (1 + beta_0 * sum_{g,k} m_{g,k}) - gamma_g * P_g
  dq_r(P)     = tanh((P_r - P_{0,r}) / (P_{0,r} + 1e-6))

Rules (non-negotiable):
  - Exact diagonal exponential splitting (`ETD2RK` IMEX-2, `is_qssa == False`) with `phi_1(-x)` and `phi_2(-x)`
    degree-4 Taylor guards for `|x| < taylor_threshold` (default `1e-6`).
  - Event-aligned breakpoints at every `PerturbationEvent.t_hour` inside `(t_eval[0], t_eval[-1])`, with refined
    `dt_event_hours` inside `event_window_hours` after each switch.
  - Sorted summation along isoform axes guarantees `< 1e-12` CPU `float64` `0 <-> 1` isoform swap equivariance,
    `0` negative trajectories (`min_m >= 0.0`, `min_P >= 0.0`), and `< 1e-3` rel-L2 vs. piecewise `Radau (rtol=1e-12)`.
  - Longitudinal calibration (`ClosedLoopTrajectoryCalibrator`) fits strictly on `D037`-clean `xu2026_train` genes
    only; `Schubert et al. 2026` remains strictly zero-shot Day-0 initialized, and `gse245324_local` is untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

import numpy as np

ETD_TAYLOR_THRESHOLD: float
STIFF_REL_L2_TOL: float
STIFF_SWAP_TOL: float
STIFF_HORIZON_HOURS: float


@dataclass(frozen=True)
class PerturbationEvent:
    """Piecewise-constant transcriptional knockdown/perturbation switch at `t_hour`."""

    t_hour: float
    gene_idx: int
    kd_factor: float


@dataclass(frozen=True)
class ClosedLoopOdeProblem:
    """Self-contained coupled isoform-mRNA + proteoform stiff ODE specification (`0-720 h`)."""

    n_genes: int
    k_iso: int
    m0: np.ndarray
    P0: np.ndarray
    alpha_0: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    k_tl: np.ndarray
    w_iso: np.ndarray
    beta_0: float
    w_signed: np.ndarray
    t_eval_hours: np.ndarray
    events: tuple[PerturbationEvent, ...] = ...


@dataclass(frozen=True)
class Etd2rkConfig:
    """Numerical configuration for event-aligned `ETD2RK` IMEX-2 integration."""

    dt_base_hours: float = ...
    dt_event_hours: float = ...
    event_window_hours: float = ...
    taylor_threshold: float = ...


@dataclass(frozen=True)
class ClosedLoopRolloutResult:
    """Trajectory output of `integrate_closed_loop_etd2rk` or `integrate_closed_loop_radau_ref`."""

    t_eval_hours: np.ndarray
    m_traj: np.ndarray
    P_traj: np.ndarray
    psi_traj: np.ndarray
    n_substeps: int
    min_m: float
    min_P: float
    all_finite: bool
    is_qssa: Literal[False]


@dataclass(frozen=True)
class StiffSolverAuditReport:
    """CPU `float64` accuracy, positivity, and `0 <-> 1` isoform swap equivariance audit vs. piecewise `Radau`."""

    rel_l2_m: float
    rel_l2_P: float
    rel_l2_psi: float
    max_abs_swap_err_m: float
    max_abs_swap_err_P: float
    max_abs_swap_err_psi: float
    min_m: float
    min_P: float
    all_finite: bool
    etd2rk_runtime_ms: float
    radau_runtime_ms: float
    passed: bool


@dataclass(frozen=True)
class LongitudinalGeneRecord:
    """Day-0-initialized longitudinal isoform trajectory record (`Xu 2026`, `GSE245323`, or zero-shot `Schubert`)."""

    gene_id: str
    isoform_ids: tuple[str, ...]
    psi_day0: np.ndarray
    expr_day0: np.ndarray
    is_ptc_nmd: np.ndarray
    has_upstream_uorf: np.ndarray
    ms_detected: np.ndarray
    uniprot_canonical_match: np.ndarray
    utr3_length_nt: np.ndarray
    orf_length_nt: np.ndarray
    transcript_length_nt: np.ndarray
    time_hours: tuple[float, ...]
    psi_targets: np.ndarray | None = ...


@dataclass(frozen=True)
class TrajectoryCalibrationConfig:
    """Configuration for `D037`-clean gene-disjoint `Xu 2026` turnover/ribosome-capacity calibration."""

    l2_reg: float = ...
    max_beta0: float = ...
    min_log_gamma: float = ...
    max_log_gamma: float = ...
    seed: int = ...


@dataclass(frozen=True)
class TrajectoryEvalMetrics:
    """Day-0-initialized longitudinal cohort accuracy vs. persistence, decoupled Eq. 3, and optional linear AR."""

    cohort_name: str
    n_genes: int
    n_timepoints: int
    model_mae: float
    model_jsd: float
    day0_mae: float
    day0_jsd: float
    eq3_decoupled_mae: float
    eq3_decoupled_jsd: float
    linear_ar_mae: float | None
    linear_ar_jsd: float | None
    mae_gain_vs_eq3: float
    jsd_gain_vs_eq3: float
    d037_clean: bool


class ClosedLoopTrajectoryCalibrator:
    """Gene-disjoint longitudinal calibrator fitting scalar `beta_0`, turnover `gamma_rel`, and bounded drift on `xu_train`."""

    def __init__(self, config: TrajectoryCalibrationConfig | None = None) -> None: ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def beta_0(self) -> float: ...

    @property
    def gamma_rel(self) -> float: ...

    @property
    def n_train_genes(self) -> int: ...

    def fit(
        self,
        xu_train_genes: Sequence[LongitudinalGeneRecord],
        *,
        excluded_gene_ids: AbstractSet[str] = ...,
    ) -> ClosedLoopTrajectoryCalibrator:
        """Fit strictly on `D037`-clean `xu_train_genes` with non-None `psi_targets`.

        Raises `ValueError` if `xu_train_genes` is empty, any gene appears in `excluded_gene_ids`,
        or any training record is missing `psi_targets`.
        """
        ...

    def rollout_gene(self, gene: LongitudinalGeneRecord) -> np.ndarray:
        """Predict `(k_iso, len(gene.time_hours) - 1)` isoform simplex trajectories from Day-0 state only."""
        ...

    def rollout_cohort(self, genes: Sequence[LongitudinalGeneRecord]) -> dict[str, np.ndarray]:
        """Roll out every gene in `genes` keyed by `gene_id`."""
        ...


def phi1_phi2_neg(
    x: np.ndarray,
    *,
    taylor_threshold: float = ...,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `phi_1(-x) = (1 - exp(-x)) / x` and `phi_2(-x) = (exp(-x) - 1 + x) / x^2` for `x >= 0`.

    Switches to degree-4 Taylor polynomials for `x < taylor_threshold` (`1e-6` default).
    Raises `ValueError` if any entry of `x` is negative or non-finite.
    """
    ...


def canonical_closed_loop_rhs(
    t: float,
    m: np.ndarray,
    P: np.ndarray,
    problem: ClosedLoopOdeProblem,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact coupled `(dm/dt, dP/dt)` at time `t` using permutation-invariant sorted reductions."""
    ...


def integrate_closed_loop_etd2rk(
    problem: ClosedLoopOdeProblem,
    cfg: Etd2rkConfig | None = None,
) -> ClosedLoopRolloutResult:
    """Integrate `problem` over `t_eval_hours` via event-aligned exact-diagonal `ETD2RK` IMEX-2 in CPU `float64`."""
    ...


def integrate_closed_loop_radau_ref(
    problem: ClosedLoopOdeProblem,
    *,
    rtol: float = ...,
    atol: float = ...,
) -> ClosedLoopRolloutResult:
    """Integrate `problem` via piecewise `scipy.integrate.solve_ivp(method='Radau')` split at event breakpoints."""
    ...


def audit_stiff_solver_against_radau(
    problem: ClosedLoopOdeProblem,
    cfg: Etd2rkConfig | None = None,
    *,
    rel_l2_tol: float = ...,
    swap_tol: float = ...,
) -> StiffSolverAuditReport:
    """Audit `ETD2RK` vs. piecewise `Radau (rtol=1e-12)` plus `0 <-> 1` isoform label-swap equivariance (`< 1e-12`)."""
    ...


def evaluate_longitudinal_cohort(
    cohort_name: str,
    genes: Sequence[LongitudinalGeneRecord],
    predictions_by_gene: Mapping[str, np.ndarray],
    *,
    eq3_predictions_by_gene: Mapping[str, np.ndarray],
    linear_ar_predictions_by_gene: Mapping[str, np.ndarray] | None = None,
    d037_clean: bool = ...,
) -> TrajectoryEvalMetrics:
    """Compute gene-averaged future-timepoint MAE and JSD against Day-0 persistence, Eq. 3, and optional linear AR."""
    ...
