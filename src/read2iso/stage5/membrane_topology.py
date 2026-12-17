"""Oriented membrane-isoform topology engine for CAR-T surface-antigen switches (`M18B-T1`, `D037`/`D051`).

Implements:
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
  - Zero eval-only oracle imports (`EVAL_ONLY_NEVER_TRAIN`).
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from read2iso.stage3.ppi_rewire import (
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _set_attrs,
)

TOPOLOGY_INVARIANCE_TOL: float = 1e-12
DEFAULT_DECOY_SINK_BETA: float = 1.0
STAGE5B_COMPARATOR_NAMES: tuple[str, ...] = (
    "oriented",
    "gene_expr_only",
    "unoriented_stage3",
    "shuffled_topology",
)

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

_VALID_ABSTAIN_REASONS: frozenset[str] = frozenset({"GPI_ANCHOR_UNMODELED", "UNKNOWN_TOPOLOGY"})
_VALID_N_TERMINAL_SIDES: frozenset[str] = frozenset({"extracellular", "intracellular", "unknown"})
_VALID_TOPOLOGY_CLASSES: frozenset[str] = frozenset(
    {
        "type_i_single_pass",
        "type_ii_signal_anchor",
        "multipass_n_out",
        "multipass_n_in",
        "soluble_secreted",
        "intracellular_unanchored",
        "gpi_anchored",
        "unknown",
    }
)

__all__ = [
    "DEFAULT_DECOY_SINK_BETA",
    "STAGE5B_COMPARATOR_NAMES",
    "TOPOLOGY_INVARIANCE_TOL",
    "AbstainReason",
    "AbstentionAccounting",
    "BaselineScoreBundle",
    "ComparatorName",
    "EpitopeInterval",
    "GeneSurfaceSwitchPrediction",
    "IsoformSurfaceScore",
    "IsoformTopologySpec",
    "NTerminalSide",
    "TopologyClass",
    "TopologyPermutationAudit",
    "TransmembraneSpan",
    "audit_topology_permutation_invariance",
    "compute_decoy_discounted_availability",
    "compute_epitope_ec_fraction",
    "compute_phi_orient",
    "predict_gene_surface_switch",
    "resolve_n_terminal_polarity",
    "score_isoform_topology",
    "summarize_abstention_accounting",
]


# ---------------------------------------------------------------------------
# Private validation & interval-geometry helpers
# ---------------------------------------------------------------------------


def _require_optional_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, name, min_value=min_value, max_value=max_value)


def _require_optional_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
) -> int | None:
    if value is None:
        return None
    return _require_int(value, name, min_value=min_value)


def _require_sigma0(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be -1 or +1, got {type(value).__name__}.")
    ival = int(value)
    if ival not in (-1, 1):
        raise ValueError(f"{name} must be -1 or +1, got {ival}.")
    return ival


def _deterministic_gene_seed(shuffle_seed: int, gene_symbol: str) -> int:
    payload = f"{shuffle_seed}:{gene_symbol.strip().upper()}".encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _mature_non_tm_segments(
    spec: IsoformTopologySpec,
    sigma_0: int,
) -> tuple[tuple[int, int, int], ...]:
    """Return `(seg_start, seg_end, phi_orient)` for mature non-TM residue segments."""
    mature_start = (
        spec.signal_peptide_end_1based + 1
        if (spec.has_signal_peptide and spec.signal_peptide_end_1based > 0)
        else 1
    )
    protein_len = spec.protein_length
    if mature_start > protein_len:
        return ()

    segments: list[tuple[int, int, int]] = []
    cursor = 1
    n_tm_before = 0
    for span in spec.tm_spans:
        seg_lo = max(cursor, mature_start)
        seg_hi = min(span.start_1based - 1, protein_len)
        if seg_lo <= seg_hi:
            segments.append((seg_lo, seg_hi, compute_phi_orient(sigma_0, n_tm_before)))
        cursor = span.end_1based + 1
        n_tm_before += 1

    tail_lo = max(cursor, mature_start)
    tail_hi = protein_len
    if tail_lo <= tail_hi:
        segments.append((tail_lo, tail_hi, compute_phi_orient(sigma_0, n_tm_before)))

    return tuple(segments)


def _isoform_sort_key(item: tuple[IsoformTopologySpec, float]) -> tuple[object, ...]:
    spec, prop = item
    return (
        spec.isoform_id,
        spec.gene_symbol,
        spec.protein_length,
        spec.has_signal_peptide,
        spec.signal_peptide_end_1based,
        spec.is_type_ii_signal_anchor,
        spec.n_terminal_side,
        tuple((span.start_1based, span.end_1based) for span in spec.tm_spans),
        spec.has_gpi_anchor,
        spec.topology_known,
        spec.er_retention_risk,
        -1 if spec.canonical_ec_length is None else spec.canonical_ec_length,
        -1.0 if spec.retained_epitope_fraction is None else spec.retained_epitope_fraction,
        -1.0 if spec.decoy_binding_fraction is None else spec.decoy_binding_fraction,
        -1.0 if spec.stage3_unoriented_tm_score is None else spec.stage3_unoriented_tm_score,
        prop,
    )


def _classify_modeled_topology(
    spec: IsoformTopologySpec,
    sigma_0: int,
) -> TopologyClass:
    n_tm = len(spec.tm_spans)
    if n_tm == 0:
        return "soluble_secreted" if spec.has_signal_peptide else "intracellular_unanchored"
    if n_tm == 1:
        return "type_i_single_pass" if sigma_0 == 1 else "type_ii_signal_anchor"
    return "multipass_n_out" if sigma_0 == 1 else "multipass_n_in"


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TransmembraneSpan:
    """Closed 1-based residue interval `[start_1based, end_1based]` of one TM helix."""

    start_1based: int
    end_1based: int

    def __post_init__(self) -> None:
        start = _require_int(self.start_1based, "start_1based", min_value=1)
        end = _require_int(self.end_1based, "end_1based", min_value=1)
        if end < start:
            raise ValueError(
                f"TransmembraneSpan requires start_1based <= end_1based, got [{start}, {end}]."
            )
        _set_attrs(self, start_1based=start, end_1based=end)


@dataclass(frozen=True)
class EpitopeInterval:
    """Closed 1-based residue interval `[start_1based, end_1based]` of a target CAR-T/antibody epitope."""

    start_1based: int
    end_1based: int
    label: str = "target_epitope"

    def __post_init__(self) -> None:
        start = _require_int(self.start_1based, "start_1based", min_value=1)
        end = _require_int(self.end_1based, "end_1based", min_value=1)
        if end < start:
            raise ValueError(
                f"EpitopeInterval requires start_1based <= end_1based, got [{start}, {end}]."
            )
        if not isinstance(self.label, str):
            raise ValueError(f"label must be a string, got {type(self.label).__name__}.")
        _set_attrs(self, start_1based=start, end_1based=end, label=self.label.strip())


@dataclass(frozen=True)
class IsoformTopologySpec:
    """Structural membrane-topology specification for a single protein isoform (never used as oracle label)."""

    isoform_id: str
    gene_symbol: str
    protein_length: int
    has_signal_peptide: bool
    signal_peptide_end_1based: int = 0
    is_type_ii_signal_anchor: bool = False
    n_terminal_side: NTerminalSide = "unknown"
    tm_spans: tuple[TransmembraneSpan, ...] = ()
    has_gpi_anchor: bool = False
    topology_known: bool = True
    er_retention_risk: float = 0.0
    canonical_ec_length: int | None = None
    retained_epitope_fraction: float | None = None
    decoy_binding_fraction: float | None = None
    stage3_unoriented_tm_score: float | None = None

    def __post_init__(self) -> None:
        iso_id = _require_non_empty_str(self.isoform_id, "isoform_id")
        gene_sym = _require_non_empty_str(self.gene_symbol, "gene_symbol")
        prot_len = _require_int(self.protein_length, "protein_length", min_value=1)
        has_sp = _require_bool(self.has_signal_peptide, "has_signal_peptide")
        sp_end = _require_int(self.signal_peptide_end_1based, "signal_peptide_end_1based", min_value=0)
        if sp_end > prot_len:
            raise ValueError(
                f"signal_peptide_end_1based ({sp_end}) must be <= protein_length ({prot_len})."
            )
        is_type_ii = _require_bool(self.is_type_ii_signal_anchor, "is_type_ii_signal_anchor")
        if self.n_terminal_side not in _VALID_N_TERMINAL_SIDES:
            raise ValueError(
                f"n_terminal_side must be one of {sorted(_VALID_N_TERMINAL_SIDES)!r}, "
                f"got {self.n_terminal_side!r}."
            )

        spans = tuple(self.tm_spans)
        prev_end = 0
        for idx, span in enumerate(spans):
            if not isinstance(span, TransmembraneSpan):
                raise ValueError(
                    f"tm_spans[{idx}] must be TransmembraneSpan, got {type(span).__name__}."
                )
            if span.end_1based > prot_len:
                raise ValueError(
                    f"tm_spans[{idx}] end ({span.end_1based}) exceeds protein_length ({prot_len})."
                )
            if span.start_1based <= prev_end:
                raise ValueError(
                    f"tm_spans must be strictly ordered and non-overlapping; "
                    f"span[{idx}] starts at {span.start_1based} <= previous end {prev_end}."
                )
            prev_end = span.end_1based

        _set_attrs(
            self,
            isoform_id=iso_id,
            gene_symbol=gene_sym,
            protein_length=prot_len,
            has_signal_peptide=has_sp,
            signal_peptide_end_1based=sp_end,
            is_type_ii_signal_anchor=is_type_ii,
            tm_spans=spans,
            has_gpi_anchor=_require_bool(self.has_gpi_anchor, "has_gpi_anchor"),
            topology_known=_require_bool(self.topology_known, "topology_known"),
            er_retention_risk=_require_finite_float(
                self.er_retention_risk, "er_retention_risk", min_value=0.0, max_value=1.0
            ),
            canonical_ec_length=_require_optional_int(
                self.canonical_ec_length, "canonical_ec_length", min_value=0
            ),
            retained_epitope_fraction=_require_optional_finite_float(
                self.retained_epitope_fraction,
                "retained_epitope_fraction",
                min_value=0.0,
                max_value=1.0,
            ),
            decoy_binding_fraction=_require_optional_finite_float(
                self.decoy_binding_fraction,
                "decoy_binding_fraction",
                min_value=0.0,
                max_value=1.0,
            ),
            stage3_unoriented_tm_score=_require_optional_finite_float(
                self.stage3_unoriented_tm_score,
                "stage3_unoriented_tm_score",
                min_value=0.0,
                max_value=1.0,
            ),
        )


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

    def __post_init__(self) -> None:
        if self.topology_class not in _VALID_TOPOLOGY_CLASSES:
            raise ValueError(f"Invalid topology_class: {self.topology_class!r}.")
        sigma_val = None if self.sigma_0 is None else _require_sigma0(self.sigma_0, "sigma_0")
        abstained_flag = _require_bool(self.abstained, "abstained")
        if self.abstain_reason is not None and self.abstain_reason not in _VALID_ABSTAIN_REASONS:
            raise ValueError(f"Invalid abstain_reason: {self.abstain_reason!r}.")
        if abstained_flag and self.abstain_reason is None:
            raise ValueError("abstain_reason must be set when abstained=True.")
        _set_attrs(
            self,
            isoform_id=_require_non_empty_str(self.isoform_id, "isoform_id"),
            sigma_0=sigma_val,
            n_tm_helices=_require_int(self.n_tm_helices, "n_tm_helices", min_value=0),
            is_membrane_anchored=_require_bool(self.is_membrane_anchored, "is_membrane_anchored"),
            abstained=abstained_flag,
            f_ec=_require_optional_finite_float(self.f_ec, "f_ec", min_value=0.0, max_value=1.0),
            q_fold=_require_optional_finite_float(self.q_fold, "q_fold", min_value=0.0, max_value=1.0),
            e_surf=_require_optional_finite_float(self.e_surf, "e_surf", min_value=0.0, max_value=1.0),
            d_sol=_require_optional_finite_float(self.d_sol, "d_sol", min_value=0.0, max_value=1.0),
            r_hidden=_require_optional_finite_float(
                self.r_hidden, "r_hidden", min_value=0.0, max_value=1.0
            ),
        )


@dataclass(frozen=True)
class BaselineScoreBundle:
    """Aligned baseline comparators for one gene-level surface-switch prediction."""

    oriented: float | None
    gene_expr_only: float
    unoriented_stage3: float
    shuffled_topology: float
    unoriented_stage3_tm_loss: float

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            oriented=_require_optional_finite_float(self.oriented, "oriented", min_value=0.0),
            gene_expr_only=_require_finite_float(self.gene_expr_only, "gene_expr_only", min_value=0.0),
            unoriented_stage3=_require_finite_float(
                self.unoriented_stage3, "unoriented_stage3", min_value=0.0
            ),
            shuffled_topology=_require_finite_float(
                self.shuffled_topology, "shuffled_topology", min_value=0.0
            ),
            unoriented_stage3_tm_loss=_require_finite_float(
                self.unoriented_stage3_tm_loss,
                "unoriented_stage3_tm_loss",
                min_value=0.0,
                max_value=1.0,
            ),
        )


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

    def __post_init__(self) -> None:
        abstained_flag = _require_bool(self.abstained, "abstained")
        if self.abstain_reason is not None and self.abstain_reason not in _VALID_ABSTAIN_REASONS:
            raise ValueError(f"Invalid abstain_reason: {self.abstain_reason!r}.")
        if abstained_flag and self.abstain_reason is None:
            raise ValueError("abstain_reason must be set when abstained=True.")
        scores = tuple(self.isoform_scores)
        for idx, score in enumerate(scores):
            if not isinstance(score, IsoformSurfaceScore):
                raise ValueError(
                    f"isoform_scores[{idx}] must be IsoformSurfaceScore, got {type(score).__name__}."
                )
        if not isinstance(self.baselines, BaselineScoreBundle):
            raise ValueError(
                f"baselines must be BaselineScoreBundle, got {type(self.baselines).__name__}."
            )
        _set_attrs(
            self,
            gene_symbol=_require_non_empty_str(self.gene_symbol, "gene_symbol"),
            abstained=abstained_flag,
            total_expression=_require_finite_float(
                self.total_expression, "total_expression", min_value=0.0
            ),
            e_surf=_require_optional_finite_float(self.e_surf, "e_surf", min_value=0.0, max_value=1.0),
            d_sol=_require_optional_finite_float(self.d_sol, "d_sol", min_value=0.0, max_value=1.0),
            r_hidden=_require_optional_finite_float(
                self.r_hidden, "r_hidden", min_value=0.0, max_value=1.0
            ),
            a_eff=_require_optional_finite_float(self.a_eff, "a_eff", min_value=0.0, max_value=1.0),
            effective_surface_signal=_require_optional_finite_float(
                self.effective_surface_signal, "effective_surface_signal", min_value=0.0
            ),
            decoy_sink_beta=_require_finite_float(
                self.decoy_sink_beta, "decoy_sink_beta", min_value=0.0
            ),
            isoform_scores=scores,
        )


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

    def __post_init__(self) -> None:
        nt = _require_int(self.n_total, "n_total", min_value=0)
        nm = _require_int(self.n_modeled, "n_modeled", min_value=0)
        na = _require_int(self.n_abstained, "n_abstained", min_value=0)
        ng = _require_int(self.n_abstained_gpi, "n_abstained_gpi", min_value=0)
        nu = _require_int(self.n_abstained_unknown, "n_abstained_unknown", min_value=0)
        if nm + na != nt or ng + nu != na:
            raise ValueError(
                f"Inconsistent abstention counts: total={nt}, modeled={nm}, "
                f"abstained={na}, gpi={ng}, unknown={nu}."
            )
        _set_attrs(
            self,
            n_total=nt,
            n_modeled=nm,
            n_abstained=na,
            n_abstained_gpi=ng,
            n_abstained_unknown=nu,
            coverage=_require_finite_float(self.coverage, "coverage", min_value=0.0, max_value=1.0),
            abstention_rate=_require_finite_float(
                self.abstention_rate, "abstention_rate", min_value=0.0, max_value=1.0
            ),
            n_silent_zero_fills=_require_int(
                self.n_silent_zero_fills, "n_silent_zero_fills", min_value=0
            ),
            accounting_exact=_require_bool(self.accounting_exact, "accounting_exact"),
        )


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

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            n_permutations_tested=_require_int(
                self.n_permutations_tested, "n_permutations_tested", min_value=1
            ),
            max_abs_err_e_surf=_require_finite_float(
                self.max_abs_err_e_surf, "max_abs_err_e_surf", min_value=0.0
            ),
            max_abs_err_d_sol=_require_finite_float(
                self.max_abs_err_d_sol, "max_abs_err_d_sol", min_value=0.0
            ),
            max_abs_err_r_hidden=_require_finite_float(
                self.max_abs_err_r_hidden, "max_abs_err_r_hidden", min_value=0.0
            ),
            max_abs_err_a_eff=_require_finite_float(
                self.max_abs_err_a_eff, "max_abs_err_a_eff", min_value=0.0
            ),
            max_conservation_err=_require_finite_float(
                self.max_conservation_err, "max_conservation_err", min_value=0.0
            ),
            passed=_require_bool(self.passed, "passed"),
        )


# ---------------------------------------------------------------------------
# Public Topology Physics Functions
# ---------------------------------------------------------------------------


def resolve_n_terminal_polarity(spec: IsoformTopologySpec) -> int | None:
    """Resolve N-terminal orientation sign `sigma_0 in {+1, -1}`, or `None` when abstained/unknown."""
    if not isinstance(spec, IsoformTopologySpec):
        raise ValueError(f"spec must be IsoformTopologySpec, got {type(spec).__name__}.")
    if spec.has_gpi_anchor or not spec.topology_known:
        return None
    if spec.is_type_ii_signal_anchor:
        return -1
    if spec.n_terminal_side == "extracellular":
        return 1
    if spec.n_terminal_side == "intracellular":
        return -1
    if spec.has_signal_peptide:
        return 1
    return -1


def compute_phi_orient(sigma_0: int, n_tm_before: int) -> int:
    """Compute exact TM-parity orientation `sigma_0 * (-1)^n_tm_before in {-1, +1}`."""
    s0 = _require_sigma0(sigma_0, "sigma_0")
    n_tm = _require_int(n_tm_before, "n_tm_before", min_value=0)
    return s0 if (n_tm % 2 == 0) else -s0


def compute_epitope_ec_fraction(
    spec: IsoformTopologySpec,
    epitope: EpitopeInterval | None = None,
) -> float:
    """Compute extracellular exposure fraction `f_ec in [0.0, 1.0]` via N-terminal TM parity."""
    if not isinstance(spec, IsoformTopologySpec):
        raise ValueError(f"spec must be IsoformTopologySpec, got {type(spec).__name__}.")
    if epitope is not None and not isinstance(epitope, EpitopeInterval):
        raise ValueError(f"epitope must be EpitopeInterval or None, got {type(epitope).__name__}.")

    sigma_0 = resolve_n_terminal_polarity(spec)
    if sigma_0 is None:
        reason = "GPI_ANCHOR_UNMODELED" if spec.has_gpi_anchor else "UNKNOWN_TOPOLOGY"
        raise ValueError(
            f"Cannot compute extracellular epitope fraction for abstained isoform "
            f"{spec.isoform_id!r} ({reason})."
        )

    segments = _mature_non_tm_segments(spec, sigma_0)

    if epitope is not None:
        ep_len = epitope.end_1based - epitope.start_1based + 1
        ec_overlap = 0
        for seg_lo, seg_hi, phi in segments:
            if phi == 1:
                ov_lo = max(seg_lo, epitope.start_1based)
                ov_hi = min(seg_hi, epitope.end_1based)
                if ov_lo <= ov_hi:
                    ec_overlap += ov_hi - ov_lo + 1
        geom_frac = float(ec_overlap) / float(ep_len)
        if spec.retained_epitope_fraction is not None:
            geom_frac *= spec.retained_epitope_fraction
        return float(min(1.0, max(0.0, geom_frac)))

    ec_len = sum(seg_hi - seg_lo + 1 for seg_lo, seg_hi, phi in segments if phi == 1)
    if ec_len == 0:
        return 0.0

    if spec.canonical_ec_length is not None:
        base_frac = (
            min(1.0, float(ec_len) / float(spec.canonical_ec_length))
            if spec.canonical_ec_length > 0
            else 0.0
        )
        if spec.retained_epitope_fraction is not None:
            base_frac *= spec.retained_epitope_fraction
        return float(min(1.0, max(0.0, base_frac)))

    if spec.retained_epitope_fraction is not None:
        return float(min(1.0, max(0.0, spec.retained_epitope_fraction)))

    mature_nontm_len = sum(seg_hi - seg_lo + 1 for seg_lo, seg_hi, _ in segments)
    if mature_nontm_len == 0:
        return 0.0
    return float(min(1.0, max(0.0, float(ec_len) / float(mature_nontm_len))))


def compute_decoy_discounted_availability(
    e_surf: float,
    d_sol: float,
    *,
    beta: float = DEFAULT_DECOY_SINK_BETA,
) -> float:
    """Compute `A_eff = e_surf / (1 + beta * d_sol)` with strict domain validation (`beta >= 0`)."""
    es = _require_finite_float(e_surf, "e_surf", min_value=0.0, max_value=1.0)
    ds = _require_finite_float(d_sol, "d_sol", min_value=0.0, max_value=1.0)
    b = _require_finite_float(beta, "beta", min_value=0.0)
    denom = 1.0 + b * ds
    return float(min(es, max(0.0, es / denom)))


def score_isoform_topology(
    spec: IsoformTopologySpec,
    *,
    target_epitope: EpitopeInterval | None = None,
) -> IsoformSurfaceScore:
    """Score one isoform's oriented surface presentation `e_surf`, decoy `d_sol`, or explicit abstention."""
    if not isinstance(spec, IsoformTopologySpec):
        raise ValueError(f"spec must be IsoformTopologySpec, got {type(spec).__name__}.")
    if target_epitope is not None and not isinstance(target_epitope, EpitopeInterval):
        raise ValueError(
            f"target_epitope must be EpitopeInterval or None, got {type(target_epitope).__name__}."
        )

    n_tm = len(spec.tm_spans)
    is_anchored = n_tm >= 1

    # Strict explicit abstention: GPI priority over UNKNOWN_TOPOLOGY, zero silent zero-fill.
    if spec.has_gpi_anchor:
        return IsoformSurfaceScore(
            isoform_id=spec.isoform_id,
            topology_class="gpi_anchored",
            sigma_0=None,
            n_tm_helices=n_tm,
            is_membrane_anchored=is_anchored,
            abstained=True,
            abstain_reason="GPI_ANCHOR_UNMODELED",
            f_ec=None,
            q_fold=None,
            e_surf=None,
            d_sol=None,
            r_hidden=None,
        )
    if not spec.topology_known:
        return IsoformSurfaceScore(
            isoform_id=spec.isoform_id,
            topology_class="unknown",
            sigma_0=None,
            n_tm_helices=n_tm,
            is_membrane_anchored=is_anchored,
            abstained=True,
            abstain_reason="UNKNOWN_TOPOLOGY",
            f_ec=None,
            q_fold=None,
            e_surf=None,
            d_sol=None,
            r_hidden=None,
        )

    sigma_0 = resolve_n_terminal_polarity(spec)
    if sigma_0 is None:
        raise RuntimeError(f"Unexpected unresolved N-terminal polarity for isoform {spec.isoform_id!r}.")
    topo_class = _classify_modeled_topology(spec, sigma_0)
    f_ec = compute_epitope_ec_fraction(spec, target_epitope)
    q_fold = float(min(1.0, max(0.0, 1.0 - spec.er_retention_risk)))

    if is_anchored:
        e_surf = float(min(1.0, max(0.0, q_fold * f_ec)))
        d_sol = 0.0
    elif spec.has_signal_peptide:
        e_surf = 0.0
        f_decoy = f_ec if spec.decoy_binding_fraction is None else spec.decoy_binding_fraction
        d_sol = float(min(1.0, max(0.0, f_decoy)))
    else:
        e_surf = 0.0
        d_sol = 0.0

    r_hidden = float(min(1.0, max(0.0, 1.0 - e_surf - d_sol)))
    return IsoformSurfaceScore(
        isoform_id=spec.isoform_id,
        topology_class=topo_class,
        sigma_0=sigma_0,
        n_tm_helices=n_tm,
        is_membrane_anchored=is_anchored,
        abstained=False,
        abstain_reason=None,
        f_ec=f_ec,
        q_fold=q_fold,
        e_surf=e_surf,
        d_sol=d_sol,
        r_hidden=r_hidden,
    )


def _compute_shuffled_topology_baseline(
    *,
    gene_symbol: str,
    pis_sorted: Sequence[float],
    scores_sorted: Sequence[IsoformSurfaceScore],
    total_expression: float,
    decoy_sink_beta: float,
    shuffle_seed: int,
) -> float:
    k_iso = len(scores_sorted)
    rng = random.Random(_deterministic_gene_seed(shuffle_seed, gene_symbol))

    if k_iso == 1:
        null_frac = rng.random()
        return float(total_expression * null_frac)

    perm = list(range(k_iso))
    rng.shuffle(perm)
    if perm == list(range(k_iso)):
        perm = perm[1:] + perm[:1]

    if all(not s.abstained for s in scores_sorted):
        shuf_e = float(
            min(
                1.0,
                max(
                    0.0,
                    math.fsum(
                        pis_sorted[i] * float(scores_sorted[perm[i]].e_surf or 0.0)
                        for i in range(k_iso)
                    ),
                ),
            )
        )
        shuf_d = float(
            min(
                1.0,
                max(
                    0.0,
                    math.fsum(
                        pis_sorted[i] * float(scores_sorted[perm[i]].d_sol or 0.0)
                        for i in range(k_iso)
                    ),
                ),
            )
        )
        shuf_a = compute_decoy_discounted_availability(shuf_e, shuf_d, beta=decoy_sink_beta)
        return float(total_expression * shuf_a)

    # For genes containing abstained isoforms, emit a deterministic uniform null comparator.
    null_vals = [rng.random() for _ in range(k_iso)]
    shuf_null = float(min(1.0, max(0.0, math.fsum(pis_sorted[i] * null_vals[perm[i]] for i in range(k_iso)))))
    return float(total_expression * shuf_null)


def _normalize_sorted_isoform_inputs(
    isoforms: Sequence[IsoformTopologySpec],
    proportions: Sequence[float],
) -> tuple[
    tuple[tuple[int, IsoformTopologySpec, float], ...],
    tuple[float, ...],
    tuple[IsoformTopologySpec, ...],
]:
    k_iso = len(isoforms)
    if k_iso == 0:
        raise ValueError("isoforms must not be empty.")
    if len(proportions) != k_iso:
        raise ValueError(
            f"Length mismatch: len(isoforms)={k_iso} != len(proportions)={len(proportions)}."
        )
    raw_pairs: list[tuple[int, IsoformTopologySpec, float]] = []
    for idx, (spec, prop) in enumerate(zip(isoforms, proportions, strict=True)):
        if not isinstance(spec, IsoformTopologySpec):
            raise ValueError(
                f"isoforms[{idx}] must be IsoformTopologySpec, got {type(spec).__name__}."
            )
        p_val = _require_finite_float(prop, f"proportions[{idx}]", min_value=0.0)
        raw_pairs.append((idx, spec, p_val))

    ordered_triples = tuple(sorted(raw_pairs, key=lambda t: _isoform_sort_key((t[1], t[2]))))
    total_prop = math.fsum(t[2] for t in ordered_triples)
    if not math.isfinite(total_prop) or total_prop <= 0.0:
        raise ValueError(f"proportions must sum to a positive finite value, got {total_prop}.")

    pis_sorted = tuple(t[2] / total_prop for t in ordered_triples)
    specs_sorted = tuple(t[1] for t in ordered_triples)
    return ordered_triples, pis_sorted, specs_sorted


def _compute_unoriented_stage3_fraction(
    pis_sorted: Sequence[float],
    specs_sorted: Sequence[IsoformTopologySpec],
) -> float:
    terms = [
        pi
        * (
            spec.stage3_unoriented_tm_score
            if spec.stage3_unoriented_tm_score is not None
            else (1.0 if len(spec.tm_spans) >= 1 else 0.0)
        )
        for pi, spec in zip(pis_sorted, specs_sorted, strict=True)
    ]
    return float(min(1.0, max(0.0, math.fsum(terms))))


def _resolve_gene_abstain_reason(scores_sorted: Sequence[IsoformSurfaceScore]) -> AbstainReason | None:
    if any(s.abstain_reason == "GPI_ANCHOR_UNMODELED" for s in scores_sorted):
        return "GPI_ANCHOR_UNMODELED"
    if any(s.abstain_reason == "UNKNOWN_TOPOLOGY" for s in scores_sorted):
        return "UNKNOWN_TOPOLOGY"
    return None


def _aggregate_modeled_mass_fractions(
    pis_sorted: Sequence[float],
    scores_sorted: Sequence[IsoformSurfaceScore],
) -> tuple[float, float, float]:
    e_terms = [
        pi * float(s.e_surf)
        for pi, s in zip(pis_sorted, scores_sorted, strict=True)
        if s.e_surf is not None
    ]
    d_terms = [
        pi * float(s.d_sol)
        for pi, s in zip(pis_sorted, scores_sorted, strict=True)
        if s.d_sol is not None
    ]
    e_surf = float(min(1.0, max(0.0, math.fsum(e_terms))))
    d_sol = float(min(1.0, max(0.0, math.fsum(d_terms))))
    if e_surf + d_sol > 1.0:
        d_sol = float(max(0.0, 1.0 - e_surf))
    r_hidden = float(min(1.0, max(0.0, 1.0 - e_surf - d_sol)))
    return e_surf, d_sol, r_hidden


def predict_gene_surface_switch(
    gene_symbol: str,
    isoforms: Sequence[IsoformTopologySpec],
    proportions: Sequence[float],
    *,
    total_expression: float = 1.0,
    target_epitope: EpitopeInterval | None = None,
    decoy_sink_beta: float = DEFAULT_DECOY_SINK_BETA,
    shuffle_seed: int = 20261214,
) -> GeneSurfaceSwitchPrediction:
    """Aggregate isoform proportions into gene-level `E_surf`, `D_sol`, `A_eff`, and aligned baselines."""
    gene_sym = _require_non_empty_str(gene_symbol, "gene_symbol")
    tot_expr = _require_finite_float(total_expression, "total_expression", min_value=0.0)
    beta = _require_finite_float(decoy_sink_beta, "decoy_sink_beta", min_value=0.0)
    seed_val = _require_int(shuffle_seed, "shuffle_seed")
    if target_epitope is not None and not isinstance(target_epitope, EpitopeInterval):
        raise ValueError(
            f"target_epitope must be EpitopeInterval or None, got {type(target_epitope).__name__}."
        )

    ordered_triples, pis_sorted, specs_sorted = _normalize_sorted_isoform_inputs(isoforms, proportions)
    scores_sorted = tuple(
        score_isoform_topology(spec, target_epitope=target_epitope) for spec in specs_sorted
    )

    scores_by_orig_idx: list[IsoformSurfaceScore | None] = [None] * len(isoforms)
    for (orig_idx, _, _), score in zip(ordered_triples, scores_sorted, strict=True):
        scores_by_orig_idx[orig_idx] = score
    isoform_scores_in_order = tuple(s for s in scores_by_orig_idx if s is not None)

    unoriented_tm_frac = _compute_unoriented_stage3_fraction(pis_sorted, specs_sorted)
    unoriented_stage3_val = float(tot_expr * unoriented_tm_frac)
    unoriented_stage3_tm_loss_val = float(min(1.0, max(0.0, 1.0 - unoriented_tm_frac)))
    shuffled_val = _compute_shuffled_topology_baseline(
        gene_symbol=gene_sym,
        pis_sorted=pis_sorted,
        scores_sorted=scores_sorted,
        total_expression=tot_expr,
        decoy_sink_beta=beta,
        shuffle_seed=seed_val,
    )

    gene_reason = _resolve_gene_abstain_reason(scores_sorted)
    if gene_reason is not None:
        return GeneSurfaceSwitchPrediction(
            gene_symbol=gene_sym,
            abstained=True,
            abstain_reason=gene_reason,
            total_expression=tot_expr,
            e_surf=None,
            d_sol=None,
            r_hidden=None,
            a_eff=None,
            effective_surface_signal=None,
            decoy_sink_beta=beta,
            isoform_scores=isoform_scores_in_order,
            baselines=BaselineScoreBundle(
                oriented=None,
                gene_expr_only=tot_expr,
                unoriented_stage3=unoriented_stage3_val,
                shuffled_topology=shuffled_val,
                unoriented_stage3_tm_loss=unoriented_stage3_tm_loss_val,
            ),
        )

    e_surf, d_sol, r_hidden = _aggregate_modeled_mass_fractions(pis_sorted, scores_sorted)
    a_eff = compute_decoy_discounted_availability(e_surf, d_sol, beta=beta)
    effective_signal = float(tot_expr * a_eff)

    return GeneSurfaceSwitchPrediction(
        gene_symbol=gene_sym,
        abstained=False,
        abstain_reason=None,
        total_expression=tot_expr,
        e_surf=e_surf,
        d_sol=d_sol,
        r_hidden=r_hidden,
        a_eff=a_eff,
        effective_surface_signal=effective_signal,
        decoy_sink_beta=beta,
        isoform_scores=isoform_scores_in_order,
        baselines=BaselineScoreBundle(
            oriented=effective_signal,
            gene_expr_only=tot_expr,
            unoriented_stage3=unoriented_stage3_val,
            shuffled_topology=shuffled_val,
            unoriented_stage3_tm_loss=unoriented_stage3_tm_loss_val,
        ),
    )


def _abstained_prediction_has_zero_fill(pred: GeneSurfaceSwitchPrediction) -> bool:
    gene_vals = (
        pred.e_surf,
        pred.d_sol,
        pred.r_hidden,
        pred.a_eff,
        pred.effective_surface_signal,
        pred.baselines.oriented,
    )
    if any(val is not None for val in gene_vals):
        return True
    for iso in pred.isoform_scores:
        if iso.abstained and any(
            val is not None for val in (iso.f_ec, iso.q_fold, iso.e_surf, iso.d_sol, iso.r_hidden)
        ):
            return True
    return False


def _modeled_prediction_fields_complete(pred: GeneSurfaceSwitchPrediction) -> bool:
    return all(
        val is not None
        for val in (
            pred.e_surf,
            pred.d_sol,
            pred.r_hidden,
            pred.a_eff,
            pred.effective_surface_signal,
            pred.baselines.oriented,
        )
    )


def _prediction_has_silent_zero_fill(pred: GeneSurfaceSwitchPrediction) -> bool:
    if pred.abstained:
        return _abstained_prediction_has_zero_fill(pred)
    return pred.abstain_reason is not None or any(iso.abstained for iso in pred.isoform_scores)


def _validate_prediction_sequence(predictions: Sequence[GeneSurfaceSwitchPrediction]) -> None:
    for idx, pred in enumerate(predictions):
        if not isinstance(pred, GeneSurfaceSwitchPrediction):
            raise ValueError(
                f"predictions[{idx}] must be GeneSurfaceSwitchPrediction, got {type(pred).__name__}."
            )


def _tally_abstention_counts(
    predictions: Sequence[GeneSurfaceSwitchPrediction],
) -> tuple[int, int, int, int, bool]:
    n_abstained = 0
    n_abstained_gpi = 0
    n_abstained_unknown = 0
    n_silent_zero_fills = 0
    modeled_fields_valid = True
    for pred in predictions:
        if pred.abstained:
            n_abstained += 1
            if pred.abstain_reason == "GPI_ANCHOR_UNMODELED":
                n_abstained_gpi += 1
            elif pred.abstain_reason == "UNKNOWN_TOPOLOGY":
                n_abstained_unknown += 1
        elif not _modeled_prediction_fields_complete(pred):
            modeled_fields_valid = False
        if _prediction_has_silent_zero_fill(pred):
            n_silent_zero_fills += 1
    return n_abstained, n_abstained_gpi, n_abstained_unknown, n_silent_zero_fills, modeled_fields_valid


def summarize_abstention_accounting(
    predictions: Sequence[GeneSurfaceSwitchPrediction],
) -> AbstentionAccounting:
    """Compute full-denominator abstention accounting and verify `n_silent_zero_fills == 0`."""
    _validate_prediction_sequence(predictions)

    n_total = len(predictions)
    if n_total == 0:
        return AbstentionAccounting(
            n_total=0,
            n_modeled=0,
            n_abstained=0,
            n_abstained_gpi=0,
            n_abstained_unknown=0,
            coverage=0.0,
            abstention_rate=0.0,
            n_silent_zero_fills=0,
            accounting_exact=False,
        )

    n_abstained, n_abstained_gpi, n_abstained_unknown, n_silent_zero_fills, modeled_fields_valid = (
        _tally_abstention_counts(predictions)
    )
    n_modeled = n_total - n_abstained
    coverage = float(n_modeled) / float(n_total)
    abstention_rate = float(n_abstained) / float(n_total)
    accounting_exact = (
        (n_modeled + n_abstained == n_total)
        and (n_abstained_gpi + n_abstained_unknown == n_abstained)
        and abs((coverage + abstention_rate) - 1.0) <= TOPOLOGY_INVARIANCE_TOL
        and n_silent_zero_fills == 0
        and modeled_fields_valid
    )

    return AbstentionAccounting(
        n_total=n_total,
        n_modeled=n_modeled,
        n_abstained=n_abstained,
        n_abstained_gpi=n_abstained_gpi,
        n_abstained_unknown=n_abstained_unknown,
        coverage=coverage,
        abstention_rate=abstention_rate,
        n_silent_zero_fills=n_silent_zero_fills,
        accounting_exact=accounting_exact,
    )


def _compare_permuted_prediction(
    ref: GeneSurfaceSwitchPrediction,
    pred: GeneSurfaceSwitchPrediction,
) -> tuple[bool, float, float, float, float, float]:
    if ref.abstained:
        ok = (
            pred.abstained
            and pred.abstain_reason == ref.abstain_reason
            and not _abstained_prediction_has_zero_fill(pred)
        )
        return ok, 0.0, 0.0, 0.0, 0.0, 0.0

    if pred.abstained or not _modeled_prediction_fields_complete(pred) or not _modeled_prediction_fields_complete(ref):
        return False, 0.0, 0.0, 0.0, 0.0, 0.0

    err_e = abs(float(pred.e_surf or 0.0) - float(ref.e_surf or 0.0))
    err_d = abs(float(pred.d_sol or 0.0) - float(ref.d_sol or 0.0))
    err_r = abs(float(pred.r_hidden or 0.0) - float(ref.r_hidden or 0.0))
    err_a = abs(float(pred.a_eff or 0.0) - float(ref.a_eff or 0.0))
    cons_err = abs((float(pred.e_surf or 0.0) + float(pred.d_sol or 0.0) + float(pred.r_hidden or 0.0)) - 1.0)
    return True, err_e, err_d, err_r, err_a, cons_err


def audit_topology_permutation_invariance(
    gene_symbol: str,
    isoforms: Sequence[IsoformTopologySpec],
    proportions: Sequence[float],
    *,
    target_epitope: EpitopeInterval | None = None,
    decoy_sink_beta: float = DEFAULT_DECOY_SINK_BETA,
    n_permutations: int = 24,
    seed: int = 20261214,
) -> TopologyPermutationAudit:
    """Verify `S_K` permutation invariance (`< 1e-12`) and exact mass conservation `E_surf + D_sol + R_hidden = 1`."""
    n_perm = _require_int(n_permutations, "n_permutations", min_value=1)
    seed_val = _require_int(seed, "seed")

    ref = predict_gene_surface_switch(
        gene_symbol,
        isoforms,
        proportions,
        target_epitope=target_epitope,
        decoy_sink_beta=decoy_sink_beta,
        shuffle_seed=seed_val,
    )

    k_iso = len(isoforms)
    rng = random.Random(seed_val)
    max_err_e = 0.0
    max_err_d = 0.0
    max_err_r = 0.0
    max_err_a = 0.0
    max_cons_err = (
        0.0
        if ref.abstained
        else abs((float(ref.e_surf or 0.0) + float(ref.d_sol or 0.0) + float(ref.r_hidden or 0.0)) - 1.0)
    )
    consistent = True

    for perm_idx in range(n_perm):
        order = list(reversed(range(k_iso))) if (perm_idx == 0 and k_iso >= 2) else list(range(k_iso))
        if perm_idx > 0 or k_iso < 2:
            rng.shuffle(order)

        pred = predict_gene_surface_switch(
            gene_symbol,
            [isoforms[i] for i in order],
            [proportions[i] for i in order],
            target_epitope=target_epitope,
            decoy_sink_beta=decoy_sink_beta,
            shuffle_seed=seed_val,
        )
        ok, err_e, err_d, err_r, err_a, cons_err = _compare_permuted_prediction(ref, pred)
        consistent = consistent and ok
        max_err_e = max(max_err_e, err_e)
        max_err_d = max(max_err_d, err_d)
        max_err_r = max(max_err_r, err_r)
        max_err_a = max(max_err_a, err_a)
        max_cons_err = max(max_cons_err, cons_err)

    passed = (
        consistent
        and max_err_e < TOPOLOGY_INVARIANCE_TOL
        and max_err_d < TOPOLOGY_INVARIANCE_TOL
        and max_err_r < TOPOLOGY_INVARIANCE_TOL
        and max_err_a < TOPOLOGY_INVARIANCE_TOL
        and max_cons_err < TOPOLOGY_INVARIANCE_TOL
    )

    return TopologyPermutationAudit(
        n_permutations_tested=n_perm,
        max_abs_err_e_surf=max_err_e,
        max_abs_err_d_sol=max_err_d,
        max_abs_err_r_hidden=max_err_r,
        max_abs_err_a_eff=max_err_a,
        max_conservation_err=max_cons_err,
        passed=passed,
    )
