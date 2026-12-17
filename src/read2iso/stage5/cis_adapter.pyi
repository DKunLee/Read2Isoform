"""Public interface stub for `read2iso.stage5.cis_adapter` (`M18A-T1`, `D037`/`D038`/`D049`).

Implements the flux-conserving steric splice-redistribution adapter (`CisBlockadeAdapter`) mapping steric
antisense oligo thermodynamics (nearest-neighbor Turner `Delta G`, GC, self-hairpin), local accessibility,
and open-weight `Flashzoi` motif occlusion into frozen `Stage 4-B` `ETD2RK` (`0-720 h`) dynamics:

  alpha'_{g,k} = (sum_j alpha_{0,g,j}) * (alpha_{0,g,k} * exp(delta_r_{g,k})) / sum_j (alpha_{0,g,j} * exp(delta_r_{g,j}))

Rules (non-negotiable):
  - Strictly additive: zero edits to frozen `Stage 4-B` `closed_loop_ode.py` or `Stage 1R-4B` weights.
  - Zero `AlphaGenome`, `AlphaGenome Atlas`, or `AlphaFold 3` imports (`EVAL_ONLY_NEVER_TRAIN`).
  - Separates steric splice redistribution (`delta_r`) orthogonally from transcriptional knockdown (`kd_factor`),
    conserving total gene transcription flux (`|sum_k alpha'_k - sum_k alpha_0_k| < 1e-12`).
  - Null redistribution (`delta_r == 0` or constant shift) matches untouched `Stage 4-B` `ETD2RK` within `< 1e-12`.
  - Sorted isoform reductions guarantee `< 1e-12` CPU `float64` `0 <-> 1` / `S_K` permutation equivariance,
    `min_m >= 0.0`, `min_P >= 0.0`, `is_qssa == False`, and `< 1e-3` rel-L2 vs. piecewise `Radau (rtol=1e-12)`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from read2iso.stage4.closed_loop_ode import (
    ClosedLoopOdeProblem,
    ClosedLoopRolloutResult,
    Etd2rkConfig,
)

CIS_ADAPTER_REL_L2_TOL: float
CIS_ADAPTER_SWAP_TOL: float
CIS_ADAPTER_FLUX_TOL: float
CIS_ADAPTER_NULL_TOL: float
CIS_ADAPTER_HORIZON_HOURS: float


@dataclass(frozen=True)
class RedistributionEvent:
    """Piecewise-constant steric splice-redistribution event acting on isoform synthesis logits at `t_hour`."""

    t_hour: float
    gene_idx: int
    delta_r: np.ndarray


@dataclass(frozen=True)
class StericOligoFeatures:
    """Biophysical and open-weight `Flashzoi` cis features for one steric-blocking ASO candidate."""

    oligo_id: str
    gene_id: str
    sequence_5to3: str
    duplex_dg_kcal: float
    gc_fraction: float
    self_hairpin_dg_kcal: float
    local_accessibility: float
    flashzoi_occlusion_norm: float
    flashzoi_coherence: float
    flashzoi_dispersion: float
    flank_seqs: tuple[str, ...] = ...


@dataclass(frozen=True)
class CisRedistributionConfig:
    """Configuration for mapping steric oligo features to flux-conserving `RedistributionEvent` rollouts."""

    max_abs_delta_r: float = ...
    turner_weight: float = ...
    accessibility_weight: float = ...
    flashzoi_weight: float = ...
    etd_cfg: Etd2rkConfig = ...


@dataclass(frozen=True)
class CisAdapterAuditReport:
    """CPU `float64` numerical invariant audit (`G-S5A.1`) vs. piecewise `Radau` and untouched `Stage 4-B` `ETD2RK`."""

    rel_l2_m: float
    rel_l2_P: float
    rel_l2_psi: float
    max_alpha_conservation_err: float
    null_max_abs_diff: float
    max_abs_swap_err_m: float
    max_abs_swap_err_P: float
    max_abs_swap_err_psi: float
    min_m: float
    min_P: float
    all_finite: bool
    is_qssa: Literal[False]
    etd2rk_runtime_ms: float
    radau_runtime_ms: float
    passed: bool


def compute_turner_duplex_dg(sequence_5to3: str) -> float:
    """Compute deterministic nearest-neighbor Turner hybridization `Delta G` (kcal/mol) for an ACGTU oligo.

    Raises:
        ValueError: Empty sequence or invalid nucleotide characters outside `{A, C, G, T, U}`.
    """
    ...


def extract_steric_oligo_features(
    oligo_id: str,
    gene_id: str,
    sequence_5to3: str,
    *,
    flank_seqs: Sequence[str] = ...,
    flashzoi_embedding: np.ndarray | None = None,
) -> StericOligoFeatures:
    """Extract deterministic biophysical thermodynamics, local accessibility, and `Flashzoi` cis summary features."""
    ...


def redistribute_synthesis_rates(
    alpha_0: np.ndarray,
    delta_r: np.ndarray,
) -> np.ndarray:
    """Apply exact flux-conserving, permutation-equivariant softmax redistribution along the last isoform axis.

    Guarantees `alpha_eff >= 0`, `sum_k alpha_eff_k == sum_k alpha_0_k` (within `1e-12`), shift invariance
    (`delta_r + c == delta_r`), and `S_K` permutation equivariance via sorted reductions.

    Raises:
        ValueError: Shape mismatch, non-finite inputs, or negative `alpha_0` entries.
    """
    ...


def canonical_redistribution_rhs(
    t: float,
    m: np.ndarray,
    P: np.ndarray,
    problem: ClosedLoopOdeProblem,
    redist_events: Sequence[RedistributionEvent] = ...,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact coupled `(dm/dt, dP/dt)` under piecewise-constant `PerturbationEvent` and `RedistributionEvent`."""
    ...


def integrate_redistribution_etd2rk(
    problem: ClosedLoopOdeProblem,
    redist_events: Sequence[RedistributionEvent] = ...,
    cfg: Etd2rkConfig | None = None,
) -> ClosedLoopRolloutResult:
    """Integrate `problem` with steric `redist_events` via event-aligned exact-diagonal `ETD2RK` in CPU `float64`."""
    ...


def integrate_redistribution_radau_ref(
    problem: ClosedLoopOdeProblem,
    redist_events: Sequence[RedistributionEvent] = ...,
    *,
    rtol: float = ...,
    atol: float = ...,
) -> ClosedLoopRolloutResult:
    """Integrate `problem` + `redist_events` via piecewise `scipy.integrate.solve_ivp(method='Radau')` at breakpoints."""
    ...


class CisBlockadeAdapter:
    """External steric-blockade adapter driving frozen `Stage 4-B` `ETD2RK` without modifying frozen weights."""

    config: CisRedistributionConfig

    def __init__(self, config: CisRedistributionConfig | None = None) -> None: ...

    def build_redistribution_event(
        self,
        features: StericOligoFeatures,
        *,
        gene_idx: int,
        isoform_weights: np.ndarray,
        t_hour: float = ...,
    ) -> RedistributionEvent:
        """Convert steric oligo features + target isoform weights into a bounded `RedistributionEvent`."""
        ...

    def rollout(
        self,
        problem: ClosedLoopOdeProblem,
        redist_events: Sequence[RedistributionEvent] = ...,
    ) -> ClosedLoopRolloutResult:
        """Run flux-conserving event-aligned `ETD2RK` rollout under `self.config.etd_cfg`."""
        ...


def audit_cis_adapter_invariants(
    problem: ClosedLoopOdeProblem,
    redist_events: Sequence[RedistributionEvent],
    cfg: Etd2rkConfig | None = None,
    *,
    rel_l2_tol: float = ...,
    swap_tol: float = ...,
    flux_tol: float = ...,
    null_tol: float = ...,
) -> CisAdapterAuditReport:
    """Audit `CisBlockadeAdapter` `0-720 h` `ETD2RK` accuracy, flux conservation, null identity, and `0 <-> 1` swap."""
    ...
