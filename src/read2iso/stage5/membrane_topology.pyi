"""Public interface stub for `read2iso.stage5.membrane_topology` (`M18B-T1`, `D037`/`D051`).

Implements oriented membrane-isoform topology physics for CAR-T surface-antigen switches:
  - N-terminal transmembrane (TM) helix parity orientation:
      `Phi_orient(x; k) = sigma_0(k) * (-1)^{n_TM(x)} in {-1, +1}` (+1 = EC, -1 = IC)
    where `sigma_0(k) = +1` for Type I / signal-peptide-cleaved / N-out multi-pass and
    `sigma_0(k) = -1` for Type II signal-anchor / N-in multi-pass.
  - Isoform-level expected extracellular surface presentation `E_surf(pi) in [0, 1]`,
    TM-less secreted soluble-decoy fraction `D_sol(pi) in [0, 1]`, hidden/intracellular mass
    `R_hidden(pi) = 1 - E_surf(pi) - D_sol(pi) >= 0`, and decoy-discounted effective binding
    availability `A_eff(pi; beta) = E_surf(pi) / (1 + beta * D_sol(pi))`.
  - Strict explicit abstention (`GPI_ANCHOR_UNMODELED`, `UNKNOWN_TOPOLOGY`) with zero silent
    zero-fill: abstained targets return `e_surf = d_sol = r_hidden = a_eff = None` and are
    accounted over the full denominator (`coverage + abstention_rate == 1.0`).
  - Deterministic sorted reductions guaranteeing `S_K` isoform permutation invariance `< 1e-12`.
  - Zero `AlphaGenome`, `AlphaGenome Atlas`, `AlphaGenome 2`, or `AlphaFold 3` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

TOPOLOGY_INVARIANCE_TOL: float
DEFAULT_DECOY_SINK_BETA: float
STAGE5B_COMPARATOR_NAMES: tuple[str, ...]

AbstainReason = Literal["GPI_ANCHOR_UNMODELED", "UNKNOWN_TOPOLOGY"]
NTerminalSide = Literal["extracellular", "intracellular", "unknown"]
TopologyClass = Literal[
    "type_i_single_pass",
    "type_ii_signal_anchor",
    "multipass_n_out",
    "multipass_n_in",
    "soluble_secreted",
    "intracellular_unanchored",
    "gpi_anchored",
    "unknown",
]
ComparatorName = Literal["oriented", "gene_expr_only", "unoriented_stage3", "shuffled_topology"]


@dataclass(frozen=True)
class TransmembraneSpan:
    """Closed 1-based residue interval `[start_1based, end_1based]` of one TM helix."""

    start_1based: int
    end_1based: int


@dataclass(frozen=True)
class EpitopeInterval:
    """Closed 1-based residue interval `[start_1based, end_1based]` of a target CAR-T/antibody epitope."""

    start_1based: int
    end_1based: int
    label: str = ...


@dataclass(frozen=True)
class IsoformTopologySpec:
    """Structural membrane-topology specification for a single protein isoform (never used as oracle label)."""

    isoform_id: str
    gene_symbol: str
    protein_length: int
    has_signal_peptide: bool
    signal_peptide_end_1based: int = ...
    is_type_ii_signal_anchor: bool = ...
    n_terminal_side: NTerminalSide = ...
    tm_spans: tuple[TransmembraneSpan, ...] = ...
    has_gpi_anchor: bool = ...
    topology_known: bool = ...
    er_retention_risk: float = ...
    canonical_ec_length: int | None = ...
    retained_epitope_fraction: float | None = ...
    decoy_binding_fraction: float | None = ...
    stage3_unoriented_tm_score: float | None = ...


@dataclass(frozen=True)
class IsoformSurfaceScore:
    """Per-isoform oriented topology classification, surface presentation, decoy fraction, and abstention."""

    isoform_id: str
    topology_class: TopologyClass
    sigma_0: int | None
    n_tm_helices: int
    is_membrane_anchored: bool
    abstained: bool
    abstain_reason: AbstainReason | None
    f_ec: float | None
    q_fold: float | None
    e_surf: float | None
    d_sol: float | None
    r_hidden: float | None


@dataclass(frozen=True)
class BaselineScoreBundle:
    """Aligned baseline comparators for one gene-level surface-switch prediction."""

    oriented: float | None
    gene_expr_only: float
    unoriented_stage3: float
    shuffled_topology: float
    unoriented_stage3_tm_loss: float


@dataclass(frozen=True)
class GeneSurfaceSwitchPrediction:
    """Gene-level oriented surface presentation, soluble decoy mass, decoy-discounted availability, and baselines."""

    gene_symbol: str
    abstained: bool
    abstain_reason: AbstainReason | None
    total_expression: float
    e_surf: float | None
    d_sol: float | None
    r_hidden: float | None
    a_eff: float | None
    effective_surface_signal: float | None
    decoy_sink_beta: float
    isoform_scores: tuple[IsoformSurfaceScore, ...]
    baselines: BaselineScoreBundle


@dataclass(frozen=True)
class AbstentionAccounting:
    """Full-denominator abstention accounting confirming zero silent zero-fills."""

    n_total: int
    n_modeled: int
    n_abstained: int
    n_abstained_gpi: int
    n_abstained_unknown: int
    coverage: float
    abstention_rate: float
    n_silent_zero_fills: int
    accounting_exact: bool


@dataclass(frozen=True)
class TopologyPermutationAudit:
    """Numerical `S_K` isoform permutation-invariance and mass-conservation audit."""

    n_permutations_tested: int
    max_abs_err_e_surf: float
    max_abs_err_d_sol: float
    max_abs_err_r_hidden: float
    max_abs_err_a_eff: float
    max_conservation_err: float
    passed: bool


def resolve_n_terminal_polarity(spec: IsoformTopologySpec) -> int | None:
    """Resolve N-terminal orientation sign `sigma_0 in {+1, -1}`, or `None` when abstained/unknown."""
    ...


def compute_phi_orient(sigma_0: int, n_tm_before: int) -> int:
    """Compute exact TM-parity orientation `sigma_0 * (-1)^n_tm_before in {-1, +1}`."""
    ...


def compute_epitope_ec_fraction(
    spec: IsoformTopologySpec,
    epitope: EpitopeInterval | None = None,
) -> float:
    """Compute extracellular exposure fraction `f_ec in [0.0, 1.0]` via N-terminal TM parity."""
    ...


def compute_decoy_discounted_availability(
    e_surf: float,
    d_sol: float,
    *,
    beta: float = ...,
) -> float:
    """Compute `A_eff = e_surf / (1 + beta * d_sol)` with strict domain validation (`beta >= 0`)."""
    ...


def score_isoform_topology(
    spec: IsoformTopologySpec,
    *,
    target_epitope: EpitopeInterval | None = None,
) -> IsoformSurfaceScore:
    """Score one isoform's oriented surface presentation `e_surf`, decoy `d_sol`, or explicit abstention."""
    ...


def predict_gene_surface_switch(
    gene_symbol: str,
    isoforms: Sequence[IsoformTopologySpec],
    proportions: Sequence[float],
    *,
    total_expression: float = ...,
    target_epitope: EpitopeInterval | None = None,
    decoy_sink_beta: float = ...,
    shuffle_seed: int = ...,
) -> GeneSurfaceSwitchPrediction:
    """Aggregate isoform proportions into gene-level `E_surf`, `D_sol`, `A_eff`, and aligned baselines."""
    ...


def summarize_abstention_accounting(
    predictions: Sequence[GeneSurfaceSwitchPrediction],
) -> AbstentionAccounting:
    """Compute full-denominator abstention accounting and verify `n_silent_zero_fills == 0`."""
    ...


def audit_topology_permutation_invariance(
    gene_symbol: str,
    isoforms: Sequence[IsoformTopologySpec],
    proportions: Sequence[float],
    *,
    target_epitope: EpitopeInterval | None = None,
    decoy_sink_beta: float = ...,
    n_permutations: int = ...,
    seed: int = ...,
) -> TopologyPermutationAudit:
    """Verify `S_K` permutation invariance (`< 1e-12`) and exact mass conservation `E_surf + D_sol + R_hidden = 1`."""
    ...
