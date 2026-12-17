"""Rigid-domain, AFDB pLDDT, HPA membrane & strict IDR / Boltz-2 safety filter (`M15-T1`).

Implements `read2iso.stage3.domains_idr` matching `domains_idr.pyi` (`D037`/`D038`/`D044`):
  - Exon/coding-interval projection onto canonical reviewed human `UniProtKB` / `InterPro` rigid
    domains, `AFDB` pLDDT confidence, `HPA` subcellular/membrane localization, and `Disordered` IDRs.
  - Bounded `[0, 1]` structural retention & disruption scoring weighting `rigid_domain` and
    `binding_site` strictly above `idr` (`>= 5x`) so equal-fraction rigid-domain loss strictly
    dominates IDR loss (`run_idr_safety_audit >= 95%` pass rate).
  - Fail-closed MIT-licensed `Boltz-2` co-folding `ipTM` safety gate rejecting `AlphaFold 3` /
    eval-only / non-`Boltz-2` models, invalid/short inputs, low-pLDDT or IDR-dominated interfaces,
    ungrounded protein-RNA decoys, and sub-threshold `ipTM` predictions.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from read2iso.stage2.guards import OpenWeightLicenseRegistry

DEFAULT_RIGID_PLDDT_MIN: float = 70.0
DEFAULT_MAX_IDR_OVERLAP_FRACTION: float = 0.5
DEFAULT_MIN_BOLTZ2_IPTM: float = 0.6
APPROVED_COFOLDING_MODEL_ID: str = "boltz-2"
APPROVED_COFOLDING_LICENSE: str = "mit"

AnnotationSource = Literal["uniprot", "interpro", "afdb", "hpa"]
RegionKind = Literal[
    "rigid_domain",
    "idr",
    "transmembrane",
    "signal_peptide",
    "binding_site",
    "other",
]
SubcellularCompartment = Literal[
    "nuclear",
    "cytoplasmic",
    "membrane",
    "secreted",
    "mitochondrial",
    "other",
    "unknown",
]
CofoldGateVerdict = Literal[
    "ALLOW_BOLTZ2",
    "BLOCK_IDR_OVERLAP",
    "BLOCK_LOW_PLDDT",
    "BLOCK_PROTEIN_RNA_DECOY",
    "BLOCK_EVAL_ONLY_MODEL",
    "BLOCK_LOW_IPTM",
    "BLOCK_INVALID_INPUT",
]

_VALID_ANNOTATION_SOURCES: frozenset[str] = frozenset({"uniprot", "interpro", "afdb", "hpa"})
_VALID_REGION_KINDS: frozenset[str] = frozenset(
    {"rigid_domain", "idr", "transmembrane", "signal_peptide", "binding_site", "other"}
)
_VALID_COMPARTMENTS: frozenset[str] = frozenset(
    {"nuclear", "cytoplasmic", "membrane", "secreted", "mitochondrial", "other", "unknown"}
)
_VALID_INTERACTION_TYPES: frozenset[str] = frozenset({"protein_protein", "protein_rna"})

# Strict structural disruption weights:
# W_RIGID / W_IDR = 13.75x (>= 5x), W_BINDING / W_IDR = 6.25x (>= 5x),
# and W_RIGID (0.55) > W_BINDING + W_TM + W_TOPO + W_IDR (0.45).
_W_RIGID: float = 0.55
_W_BINDING: float = 0.25
_W_TM: float = 0.10
_W_TOPO: float = 0.06
_W_IDR: float = 0.04
_IDR_ONLY_MAX_DISRUPTION: float = 0.10
_PTC_NMD_SURVIVAL_SCALE: float = 0.15

_DEFAULT_PLDDT_BY_KIND: dict[str, float] = {
    "rigid_domain": 85.0,
    "binding_site": 85.0,
    "transmembrane": 82.0,
    "signal_peptide": 65.0,
    "idr": 40.0,
    "other": 65.0,
}

_APPROVED_BOLTZ2_IDS: frozenset[str] = frozenset(
    {
        "boltz-2",
        "boltz2",
        "boltz-2.1",
        "boltz2.1",
        "jwohlwend/boltz-2",
        "boltz-community/boltz-2",
    }
)

_PROTEIN_SEQ_RE = re.compile(r"^[ACDEFGHIKLMNPQRSTVWY]+$")
_RNA_SEQ_RE = re.compile(r"^[ACGUT]+$")
_MIN_RNA_MOTIF_NT: int = 4

__all__ = [
    "APPROVED_COFOLDING_LICENSE",
    "APPROVED_COFOLDING_MODEL_ID",
    "DEFAULT_MAX_IDR_OVERLAP_FRACTION",
    "DEFAULT_MIN_BOLTZ2_IPTM",
    "DEFAULT_RIGID_PLDDT_MIN",
    "AnnotationSource",
    "Boltz2CandidateInterface",
    "Boltz2CofoldSafetyConfig",
    "Boltz2GateDecision",
    "CofoldGateVerdict",
    "GeneStructuralProfile",
    "IdrSafetyAuditReport",
    "IsoformStructuralDelta",
    "ProteinRegionAnnotation",
    "RegionKind",
    "SubcellularCompartment",
    "build_boltz2_yaml_spec",
    "compute_isoform_structural_delta",
    "gate_boltz2_cofolding_candidate",
    "run_idr_safety_audit",
]


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    if min_value is not None:
        if min_exclusive and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not min_exclusive and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None:
        if max_exclusive and out >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {out}")
        if not max_exclusive and out > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        return False
    return math.isfinite(float(value))


@dataclass(frozen=True)
class ProteinRegionAnnotation:
    """One 1-based closed amino-acid structural or functional region annotation on a canonical protein.

    Invariants:
        - `1 <= aa_start <= aa_end`.
        - When `mean_plddt` is not `None`, `0.0 <= mean_plddt <= 100.0`.
    """

    region_id: str
    name: str
    kind: RegionKind
    source: AnnotationSource
    aa_start: int
    aa_end: int
    mean_plddt: float | None = None
    is_interface_core: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.region_id, "region_id")
        _require_non_empty_str(self.name, "name")
        if self.kind not in _VALID_REGION_KINDS:
            raise ValueError(f"kind must be one of {sorted(_VALID_REGION_KINDS)}, got {self.kind!r}")
        if self.source not in _VALID_ANNOTATION_SOURCES:
            raise ValueError(f"source must be one of {sorted(_VALID_ANNOTATION_SOURCES)}, got {self.source!r}")
        aa_start = _require_int(self.aa_start, "aa_start", min_value=1)
        aa_end = _require_int(self.aa_end, "aa_end", min_value=aa_start)
        object.__setattr__(self, "aa_start", aa_start)
        object.__setattr__(self, "aa_end", aa_end)
        if self.mean_plddt is not None:
            plddt = _require_float(self.mean_plddt, "mean_plddt", min_value=0.0, max_value=100.0)
            object.__setattr__(self, "mean_plddt", plddt)
        _require_bool(self.is_interface_core, "is_interface_core")

    def length(self) -> int:
        """Return region length in amino acids (`aa_end - aa_start + 1 >= 1`)."""
        return self.aa_end - self.aa_start + 1


@dataclass(frozen=True)
class GeneStructuralProfile:
    """Canonical `UniProtKB` / `InterPro` / `AFDB` / `HPA` structural profile for one human gene."""

    gene_id: str
    gene_symbol: str
    uniprot_accession: str
    canonical_aa_length: int
    regions: tuple[ProteinRegionAnnotation, ...]
    hpa_compartments: tuple[SubcellularCompartment, ...] = ()
    is_membrane_protein: bool = False
    mean_afdb_plddt: float | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.gene_id, "gene_id")
        _require_non_empty_str(self.gene_symbol, "gene_symbol")
        _require_non_empty_str(self.uniprot_accession, "uniprot_accession")
        canonical_len = _require_int(self.canonical_aa_length, "canonical_aa_length", min_value=1)
        object.__setattr__(self, "canonical_aa_length", canonical_len)

        if isinstance(self.regions, (str, bytes)) or not isinstance(self.regions, Sequence):
            raise ValueError("regions must be a sequence of ProteinRegionAnnotation")
        reg_tuple = tuple(self.regions)
        for idx, reg in enumerate(reg_tuple):
            if not isinstance(reg, ProteinRegionAnnotation):
                raise ValueError(f"regions[{idx}] must be ProteinRegionAnnotation, got {type(reg).__name__}")
        object.__setattr__(self, "regions", reg_tuple)

        if isinstance(self.hpa_compartments, (str, bytes)) or not isinstance(self.hpa_compartments, Sequence):
            raise ValueError("hpa_compartments must be a sequence of SubcellularCompartment")
        comp_tuple = tuple(self.hpa_compartments)
        for idx, comp in enumerate(comp_tuple):
            if comp not in _VALID_COMPARTMENTS:
                raise ValueError(f"hpa_compartments[{idx}] must be one of {sorted(_VALID_COMPARTMENTS)}, got {comp!r}")
        object.__setattr__(self, "hpa_compartments", comp_tuple)

        _require_bool(self.is_membrane_protein, "is_membrane_protein")
        if self.mean_afdb_plddt is not None:
            plddt = _require_float(self.mean_afdb_plddt, "mean_afdb_plddt", min_value=0.0, max_value=100.0)
            object.__setattr__(self, "mean_afdb_plddt", plddt)


@dataclass(frozen=True)
class IsoformStructuralDelta:
    """Bounded `[0, 1]` structural retention & disruption summary for one expressed isoform.

    Invariants:
        - All retention & disruption fractions lie strictly in `[0.0, 1.0]`.
        - `rigid_domain_disruption == 1.0 - rigid_domain_retention` (within float tol).
        - `idr_disruption == 1.0 - idr_retention` (within float tol).
        - `structural_disruption_score` lies in `[0.0, 1.0]` and weights rigid domains and
          binding sites strictly more strongly than IDRs so equal-fraction rigid-domain loss
          strictly dominates IDR loss.
    """

    gene_id: str
    transcript_id: str
    canonical_aa_length: int
    isoform_aa_length: int
    retained_aa_intervals: tuple[tuple[int, int], ...]
    rigid_domain_retention: float
    idr_retention: float
    transmembrane_retention: float
    binding_site_retention: float
    rigid_domain_disruption: float
    idr_disruption: float
    membrane_topology_switched: bool
    mean_retained_plddt: float
    structural_disruption_score: float


@dataclass(frozen=True)
class IdrSafetyAuditReport:
    """Audit verifying rigid-domain excision scores strictly above equal-fraction IDR excision."""

    n_proteins_tested: int
    n_ordered_pairs_passed: int
    pass_rate: float
    min_margin: float
    mean_margin: float
    passed: bool
    threshold: float


@dataclass(frozen=True)
class Boltz2CofoldSafetyConfig:
    """Fail-closed structural & licensing safety thresholds for selective MIT-licensed `Boltz-2` co-folding."""

    model_id: str = APPROVED_COFOLDING_MODEL_ID
    min_plddt: float = DEFAULT_RIGID_PLDDT_MIN
    max_idr_overlap_fraction: float = DEFAULT_MAX_IDR_OVERLAP_FRACTION
    min_structured_aa: int = 20
    min_expected_iptm: float = DEFAULT_MIN_BOLTZ2_IPTM
    require_grounded_rna_motif: bool = True
    allow_eval_only_models: bool = False

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_id, "model_id")
        object.__setattr__(self, "min_plddt", _require_float(self.min_plddt, "min_plddt", min_value=0.0, max_value=100.0))
        object.__setattr__(
            self,
            "max_idr_overlap_fraction",
            _require_float(self.max_idr_overlap_fraction, "max_idr_overlap_fraction", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(self, "min_structured_aa", _require_int(self.min_structured_aa, "min_structured_aa", min_value=1))
        object.__setattr__(
            self,
            "min_expected_iptm",
            _require_float(self.min_expected_iptm, "min_expected_iptm", min_value=0.0, max_value=1.0),
        )
        _require_bool(self.require_grounded_rna_motif, "require_grounded_rna_motif")
        _require_bool(self.allow_eval_only_models, "allow_eval_only_models")


@dataclass(frozen=True)
class Boltz2CandidateInterface:
    """Candidate novel/cryptic interface submitted to the fail-closed `Boltz-2` co-folding gate."""

    candidate_id: str
    gene_a: str
    gene_b: str
    transcript_a: str
    transcript_b: str | None
    sequence_a: str
    sequence_b_or_rna: str
    interaction_type: Literal["protein_protein", "protein_rna"]
    interface_mean_plddt: float
    interface_idr_overlap_fraction: float
    has_experimental_rna_binding_support: bool = False
    model_id: str = APPROVED_COFOLDING_MODEL_ID
    observed_iptm: float | None = None


@dataclass(frozen=True)
class Boltz2GateDecision:
    """Fail-closed safety gate decision and MIT-licensed `Boltz-2` YAML payload (when allowed)."""

    candidate_id: str
    allowed: bool
    verdict: CofoldGateVerdict
    reason: str
    yaml_payload: str | None


def _clamp_and_merge_intervals(
    intervals: Sequence[tuple[int, int]],
    canonical_aa_length: int,
) -> tuple[tuple[int, int], ...]:
    if isinstance(intervals, (str, bytes)) or not isinstance(intervals, Sequence):
        raise ValueError("retained_aa_intervals must be a sequence of (start, end) integer pairs")
    clamped: list[tuple[int, int]] = []
    for idx, pair in enumerate(intervals):
        if isinstance(pair, (str, bytes)) or not isinstance(pair, Sequence) or len(pair) != 2:
            raise ValueError(f"retained_aa_intervals[{idx}] must be a (start, end) pair, got {pair!r}")
        raw_s, raw_e = pair[0], pair[1]
        s = _require_int(raw_s, f"retained_aa_intervals[{idx}][0]")
        e = _require_int(raw_e, f"retained_aa_intervals[{idx}][1]")
        if s > e:
            raise ValueError(f"retained_aa_intervals[{idx}] has start > end: ({s}, {e})")
        if e < 1 or s > canonical_aa_length:
            continue
        cs = max(1, s)
        ce = min(canonical_aa_length, e)
        if cs <= ce:
            clamped.append((cs, ce))
    if not clamped:
        return ()
    clamped.sort()
    merged: list[tuple[int, int]] = [clamped[0]]
    for s, e in clamped[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e + 1:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return tuple(merged)


def _interval_length(intervals: Sequence[tuple[int, int]]) -> int:
    return sum(e - s + 1 for s, e in intervals)


def _intersect_intervals(
    a: Sequence[tuple[int, int]],
    b: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    out: list[tuple[int, int]] = []
    i = 0
    j = 0
    na = len(a)
    nb = len(b)
    while i < na and j < nb:
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s <= e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tuple(out)


def _subtract_intervals(
    base: Sequence[tuple[int, int]],
    remove: Sequence[tuple[int, int]],
) -> tuple[tuple[int, int], ...]:
    if not base or not remove:
        return tuple(base)
    out: list[tuple[int, int]] = []
    j = 0
    n_rem = len(remove)
    for bs, be in base:
        cur = bs
        while j < n_rem and remove[j][1] < cur:
            j += 1
        k = j
        while k < n_rem and remove[k][0] <= be:
            rs, re_ = remove[k]
            if rs > cur:
                out.append((cur, rs - 1))
            cur = max(cur, re_ + 1)
            if cur > be:
                break
            k += 1
        if cur <= be:
            out.append((cur, be))
    return tuple(out)


def _take_prefix_aa(intervals: Sequence[tuple[int, int]], n_aa: int) -> tuple[tuple[int, int], ...]:
    if n_aa <= 0 or not intervals:
        return ()
    out: list[tuple[int, int]] = []
    remaining = n_aa
    for s, e in intervals:
        seg_len = e - s + 1
        if seg_len <= remaining:
            out.append((s, e))
            remaining -= seg_len
        else:
            out.append((s, s + remaining - 1))
            remaining = 0
        if remaining == 0:
            break
    return tuple(out)


def _kind_intervals(profile: GeneStructuralProfile, kind: RegionKind) -> tuple[tuple[int, int], ...]:
    raw = [(r.aa_start, r.aa_end) for r in profile.regions if r.kind == kind]
    if not raw:
        return ()
    return _clamp_and_merge_intervals(raw, profile.canonical_aa_length)


def _compute_mean_retained_plddt(
    profile: GeneStructuralProfile,
    retained: tuple[tuple[int, int], ...],
    isoform_aa_length: int,
) -> float:
    if isoform_aa_length <= 0:
        return 0.0

    explicit_weighted_sum = 0.0
    explicit_weight_len = 0
    explicit_covered_raw: list[tuple[int, int]] = []

    fallback_weighted_sum = 0.0
    fallback_weight_len = 0
    fallback_covered_raw: list[tuple[int, int]] = []

    for reg in profile.regions:
        reg_clamped = _clamp_and_merge_intervals(((reg.aa_start, reg.aa_end),), profile.canonical_aa_length)
        if not reg_clamped:
            continue
        inter = _intersect_intervals(reg_clamped, retained)
        inter_len = _interval_length(inter)
        if inter_len <= 0:
            continue
        if reg.mean_plddt is not None:
            explicit_weighted_sum += float(reg.mean_plddt) * float(inter_len)
            explicit_weight_len += inter_len
            explicit_covered_raw.extend(inter)
        else:
            default_val = _DEFAULT_PLDDT_BY_KIND.get(reg.kind, 65.0)
            fallback_weighted_sum += default_val * float(inter_len)
            fallback_weight_len += inter_len
            fallback_covered_raw.extend(inter)

    if explicit_weight_len > 0:
        covered_merged = _clamp_and_merge_intervals(explicit_covered_raw, profile.canonical_aa_length)
        covered_aa = _interval_length(covered_merged)
        mean_explicit = explicit_weighted_sum / float(explicit_weight_len)
        uncovered_aa = max(0, isoform_aa_length - covered_aa)
        if uncovered_aa > 0 and profile.mean_afdb_plddt is not None:
            blended = (
                mean_explicit * float(covered_aa) + float(profile.mean_afdb_plddt) * float(uncovered_aa)
            ) / float(isoform_aa_length)
            return min(100.0, max(0.0, blended))
        return min(100.0, max(0.0, mean_explicit))

    if profile.mean_afdb_plddt is not None:
        return min(100.0, max(0.0, float(profile.mean_afdb_plddt)))

    if fallback_weight_len > 0:
        covered_merged = _clamp_and_merge_intervals(fallback_covered_raw, profile.canonical_aa_length)
        covered_aa = _interval_length(covered_merged)
        mean_fb = fallback_weighted_sum / float(fallback_weight_len)
        uncovered_aa = max(0, isoform_aa_length - covered_aa)
        if uncovered_aa > 0:
            blended = (mean_fb * float(covered_aa) + 70.0 * float(uncovered_aa)) / float(isoform_aa_length)
            return min(100.0, max(0.0, blended))
        return min(100.0, max(0.0, mean_fb))

    return 70.0


def _region_retention(
    region_iv: tuple[tuple[int, int], ...],
    merged_retained: tuple[tuple[int, int], ...],
) -> tuple[int, float]:
    total = _interval_length(region_iv)
    if total <= 0:
        return 0, 1.0
    retained = _interval_length(_intersect_intervals(region_iv, merged_retained))
    return total, min(1.0, max(0.0, float(retained) / float(total)))


def _detect_membrane_topology_switch(
    profile: GeneStructuralProfile,
    merged: tuple[tuple[int, int], ...],
    *,
    tm_tot: int,
    tm_ret: float,
    sp_tot: int,
    sp_ret: float,
    has_membrane_context: bool,
    isoform_aa_len: int,
) -> bool:
    if tm_tot > 0:
        if tm_ret < 0.8:
            return True
        for reg in profile.regions:
            if reg.kind != "transmembrane":
                continue
            rc = _clamp_and_merge_intervals(((reg.aa_start, reg.aa_end),), profile.canonical_aa_length)
            rlen = _interval_length(rc)
            if rlen > 0 and (_interval_length(_intersect_intervals(rc, merged)) / float(rlen)) < 0.5:
                return True
    if sp_tot > 0 and sp_ret < 0.5:
        return True
    return bool(has_membrane_context and tm_tot == 0 and sp_tot == 0 and isoform_aa_len == 0)


def _compute_base_disruption_score(
    *,
    rigid_tot: int,
    rigid_disrupt: float,
    bind_tot: int,
    bind_disrupt: float,
    tm_tot: int,
    tm_disrupt: float,
    idr_tot: int,
    idr_disrupt: float,
    has_membrane_context: bool,
    membrane_switched: bool,
    isoform_aa_len: int,
    canonical_aa_length: int,
) -> float:
    if (rigid_tot > 0) or (bind_tot > 0) or (tm_tot > 0):
        components = (
            (rigid_tot > 0, _W_RIGID, rigid_disrupt),
            (bind_tot > 0, _W_BINDING, bind_disrupt),
            (tm_tot > 0, _W_TM, tm_disrupt),
            (has_membrane_context, _W_TOPO, 1.0 if membrane_switched else 0.0),
            (idr_tot > 0, _W_IDR, idr_disrupt),
        )
        present_weight = sum(w for present, w, _ in components if present)
        weighted_disrupt = sum(w * d for present, w, d in components if present)
        raw = weighted_disrupt / present_weight if present_weight > 0.0 else 0.0
    elif idr_tot > 0:
        raw = _IDR_ONLY_MAX_DISRUPTION * idr_disrupt
    else:
        raw = 1.0 - (float(isoform_aa_len) / float(canonical_aa_length))
    return min(1.0, max(0.0, raw))


def compute_isoform_structural_delta(
    profile: GeneStructuralProfile,
    transcript_id: str,
    retained_aa_intervals: Sequence[tuple[int, int]],
    *,
    is_ptc_nmd: bool = False,
    survival_prob: float = 1.0,
) -> IsoformStructuralDelta:
    """Project retained coding intervals onto a `GeneStructuralProfile` to compute bounded structural deltas."""
    if not isinstance(profile, GeneStructuralProfile):
        raise ValueError(f"profile must be GeneStructuralProfile, got {type(profile).__name__}")
    clean_tx = _require_non_empty_str(transcript_id, "transcript_id").strip()
    nmd_flag = _require_bool(is_ptc_nmd, "is_ptc_nmd")
    surv = _require_float(survival_prob, "survival_prob", min_value=0.0, max_value=1.0)

    merged = _clamp_and_merge_intervals(retained_aa_intervals, profile.canonical_aa_length)
    isoform_aa_len = _interval_length(merged)

    rigid_tot, rigid_ret = _region_retention(_kind_intervals(profile, "rigid_domain"), merged)
    idr_tot, idr_ret = _region_retention(_kind_intervals(profile, "idr"), merged)
    tm_tot, tm_ret = _region_retention(_kind_intervals(profile, "transmembrane"), merged)
    bind_tot, bind_ret = _region_retention(_kind_intervals(profile, "binding_site"), merged)
    sp_tot, sp_ret = _region_retention(_kind_intervals(profile, "signal_peptide"), merged)

    rigid_disrupt = 1.0 - rigid_ret
    idr_disrupt = 1.0 - idr_ret
    has_membrane_context = bool(
        profile.is_membrane_protein or tm_tot > 0 or sp_tot > 0 or ("membrane" in profile.hpa_compartments)
    )
    membrane_switched = _detect_membrane_topology_switch(
        profile,
        merged,
        tm_tot=tm_tot,
        tm_ret=tm_ret,
        sp_tot=sp_tot,
        sp_ret=sp_ret,
        has_membrane_context=has_membrane_context,
        isoform_aa_len=isoform_aa_len,
    )
    base_score = _compute_base_disruption_score(
        rigid_tot=rigid_tot,
        rigid_disrupt=rigid_disrupt,
        bind_tot=bind_tot,
        bind_disrupt=1.0 - bind_ret,
        tm_tot=tm_tot,
        tm_disrupt=1.0 - tm_ret,
        idr_tot=idr_tot,
        idr_disrupt=idr_disrupt,
        has_membrane_context=has_membrane_context,
        membrane_switched=membrane_switched,
        isoform_aa_len=isoform_aa_len,
        canonical_aa_length=profile.canonical_aa_length,
    )
    eff_survival = (_PTC_NMD_SURVIVAL_SCALE * surv) if nmd_flag else surv
    disruption_score = min(1.0, max(0.0, 1.0 - (1.0 - base_score) * eff_survival))
    mean_plddt = _compute_mean_retained_plddt(profile, merged, isoform_aa_len)

    return IsoformStructuralDelta(
        gene_id=profile.gene_id,
        transcript_id=clean_tx,
        canonical_aa_length=profile.canonical_aa_length,
        isoform_aa_length=isoform_aa_len,
        retained_aa_intervals=merged,
        rigid_domain_retention=rigid_ret,
        idr_retention=idr_ret,
        transmembrane_retention=tm_ret,
        binding_site_retention=bind_ret,
        rigid_domain_disruption=rigid_disrupt,
        idr_disruption=idr_disrupt,
        membrane_topology_switched=membrane_switched,
        mean_retained_plddt=mean_plddt,
        structural_disruption_score=disruption_score,
    )


def run_idr_safety_audit(
    profiles: Sequence[GeneStructuralProfile],
    *,
    pass_threshold: float = 0.95,
) -> IdrSafetyAuditReport:
    """Audit rigid-domain > IDR disruption ordering across proteins containing both region kinds."""
    if isinstance(profiles, (str, bytes)) or not isinstance(profiles, Sequence):
        raise ValueError("profiles must be a sequence of GeneStructuralProfile")
    thresh = _require_float(pass_threshold, "pass_threshold", min_value=0.0, min_exclusive=True, max_value=1.0)

    margins: list[float] = []
    for idx, profile in enumerate(profiles):
        if not isinstance(profile, GeneStructuralProfile):
            raise ValueError(f"profiles[{idx}] must be GeneStructuralProfile, got {type(profile).__name__}")
        rigid_iv = _kind_intervals(profile, "rigid_domain")
        idr_iv = _kind_intervals(profile, "idr")
        l_rigid = _interval_length(rigid_iv)
        l_idr = _interval_length(idr_iv)
        if l_rigid <= 0 or l_idr <= 0:
            continue

        full_protein = ((1, profile.canonical_aa_length),)
        pure_rigid = _subtract_intervals(rigid_iv, idr_iv)
        pure_idr = _subtract_intervals(idr_iv, rigid_iv)
        p_rigid = _interval_length(pure_rigid)
        p_idr = _interval_length(pure_idr)

        if p_rigid > 0 and p_idr > 0:
            matched_frac = min(float(p_rigid) / float(l_rigid), float(p_idr) / float(l_idr))
            k_rigid = max(1, min(p_rigid, int(round(matched_frac * float(l_rigid)))))
            k_idr = max(1, min(p_idr, int(round(matched_frac * float(l_idr)))))
            excise_rigid = _take_prefix_aa(pure_rigid, k_rigid)
            excise_idr = _take_prefix_aa(pure_idr, k_idr)
        else:
            excise_rigid = rigid_iv
            excise_idr = idr_iv

        retained_without_rigid = _subtract_intervals(full_protein, excise_rigid)
        retained_without_idr = _subtract_intervals(full_protein, excise_idr)

        delta_rigid = compute_isoform_structural_delta(
            profile,
            f"{profile.gene_id}__audit_excise_rigid",
            retained_without_rigid,
        )
        delta_idr = compute_isoform_structural_delta(
            profile,
            f"{profile.gene_id}__audit_excise_idr",
            retained_without_idr,
        )
        margins.append(float(delta_rigid.structural_disruption_score - delta_idr.structural_disruption_score))

    n_tested = len(margins)
    if n_tested == 0:
        return IdrSafetyAuditReport(
            n_proteins_tested=0,
            n_ordered_pairs_passed=0,
            pass_rate=0.0,
            min_margin=0.0,
            mean_margin=0.0,
            passed=False,
            threshold=thresh,
        )

    n_passed = sum(1 for m in margins if m > 0.0)
    pass_rate = float(n_passed) / float(n_tested)
    min_margin = float(min(margins))
    mean_margin = float(sum(margins) / float(n_tested))
    return IdrSafetyAuditReport(
        n_proteins_tested=n_tested,
        n_ordered_pairs_passed=n_passed,
        pass_rate=pass_rate,
        min_margin=min_margin,
        mean_margin=mean_margin,
        passed=bool(pass_rate >= thresh),
        threshold=thresh,
    )


def _validate_candidate_sequences(
    candidate: Boltz2CandidateInterface,
    *,
    min_structured_aa: int,
) -> tuple[bool, str, str, str]:
    if not isinstance(candidate.sequence_a, str) or not candidate.sequence_a.strip():
        return False, "sequence_a must be a non-empty amino-acid string", "", ""
    if not isinstance(candidate.sequence_b_or_rna, str) or not candidate.sequence_b_or_rna.strip():
        return False, "sequence_b_or_rna must be a non-empty sequence string", "", ""
    if candidate.interaction_type not in _VALID_INTERACTION_TYPES:
        return False, f"Invalid interaction_type: {candidate.interaction_type!r}", "", ""

    seq_a = candidate.sequence_a.strip().upper()
    seq_b = candidate.sequence_b_or_rna.strip().upper()

    if _PROTEIN_SEQ_RE.fullmatch(seq_a) is None:
        return False, "sequence_a contains invalid non-standard amino-acid characters", "", ""
    if len(seq_a) < min_structured_aa:
        return False, f"sequence_a length {len(seq_a)} < min_structured_aa ({min_structured_aa})", "", ""

    if candidate.interaction_type == "protein_protein":
        if _PROTEIN_SEQ_RE.fullmatch(seq_b) is None:
            return False, "sequence_b_or_rna contains invalid non-standard amino-acid characters", "", ""
        if len(seq_b) < min_structured_aa:
            return False, f"sequence_b_or_rna length {len(seq_b)} < min_structured_aa ({min_structured_aa})", "", ""
    else:
        if _RNA_SEQ_RE.fullmatch(seq_b) is None:
            return False, "sequence_b_or_rna contains invalid non-RNA characters", "", ""
        if len(seq_b) < _MIN_RNA_MOTIF_NT:
            return False, f"RNA sequence length {len(seq_b)} < minimum motif length ({_MIN_RNA_MOTIF_NT})", "", ""

    return True, "ok", seq_a, seq_b


def build_boltz2_yaml_spec(candidate: Boltz2CandidateInterface) -> str:
    """Render a deterministic MIT-licensed `Boltz-2` YAML input specification for an approved interface."""
    if not isinstance(candidate, Boltz2CandidateInterface):
        raise ValueError(f"candidate must be Boltz2CandidateInterface, got {type(candidate).__name__}")
    ok, err, seq_a, seq_b = _validate_candidate_sequences(candidate, min_structured_aa=1)
    if not ok:
        raise ValueError(f"Cannot build Boltz-2 YAML spec for invalid candidate: {err}")

    entity_b = "protein" if candidate.interaction_type == "protein_protein" else "rna"
    lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {seq_a}",
        f"  - {entity_b}:",
        "      id: B",
        f"      sequence: {seq_b}",
    ]
    return "\n".join(lines) + "\n"


def _is_approved_boltz2_model(model_id: str, registry: OpenWeightLicenseRegistry) -> tuple[bool, str]:
    cleaned = model_id.strip()
    if registry.is_eval_only(cleaned):
        return False, f"Model {cleaned!r} is restricted to evaluation/analysis only under D037/D038"
    low = cleaned.lower()
    if low not in _APPROVED_BOLTZ2_IDS:
        return (
            False,
            f"Model {cleaned!r} is not an approved MIT-licensed Boltz-2 co-folding model "
            f"(expected {APPROVED_COFOLDING_MODEL_ID!r})",
        )
    return True, "ok"


def _block_decision(cand_id: str, verdict: CofoldGateVerdict, reason: str) -> Boltz2GateDecision:
    return Boltz2GateDecision(candidate_id=cand_id, allowed=False, verdict=verdict, reason=reason, yaml_payload=None)


def _check_candidate_model_licensing(
    candidate: Boltz2CandidateInterface,
    cfg: Boltz2CofoldSafetyConfig,
    reg: OpenWeightLicenseRegistry,
    cand_id: str,
) -> Boltz2GateDecision | None:
    if not isinstance(candidate.model_id, str) or not candidate.model_id.strip():
        return _block_decision(cand_id, "BLOCK_INVALID_INPUT", "candidate.model_id must be a non-empty string")
    for model_id in (cfg.model_id, candidate.model_id):
        ok, reason = _is_approved_boltz2_model(model_id, reg)
        if not ok:
            return _block_decision(cand_id, "BLOCK_EVAL_ONLY_MODEL", reason)
    return None


def _check_candidate_inputs(
    candidate: Boltz2CandidateInterface,
    cfg: Boltz2CofoldSafetyConfig,
    cand_id: str,
) -> Boltz2GateDecision | None:
    meta_fields = (candidate.candidate_id, candidate.gene_a, candidate.gene_b, candidate.transcript_a)
    if any(not isinstance(val, str) or not val.strip() for val in meta_fields):
        return _block_decision(
            cand_id,
            "BLOCK_INVALID_INPUT",
            "candidate metadata fields (candidate_id, gene_a, gene_b, transcript_a) must be non-empty strings",
        )
    if not isinstance(candidate.has_experimental_rna_binding_support, bool):
        return _block_decision(cand_id, "BLOCK_INVALID_INPUT", "has_experimental_rna_binding_support must be a bool")

    numeric_checks = (
        ("interface_mean_plddt", candidate.interface_mean_plddt, 0.0, 100.0, False),
        ("interface_idr_overlap_fraction", candidate.interface_idr_overlap_fraction, 0.0, 1.0, False),
        ("observed_iptm", candidate.observed_iptm, 0.0, 1.0, True),
    )
    for field_name, val, lo, hi, allow_none in numeric_checks:
        if val is None and allow_none:
            continue
        if not _is_finite_number(val) or not (lo <= float(val) <= hi):
            return _block_decision(cand_id, "BLOCK_INVALID_INPUT", f"{field_name} must be finite in [{lo}, {hi}], got {val!r}")

    seq_ok, seq_reason, _, _ = _validate_candidate_sequences(candidate, min_structured_aa=cfg.min_structured_aa)
    if not seq_ok:
        return _block_decision(cand_id, "BLOCK_INVALID_INPUT", seq_reason)
    return None


def gate_boltz2_cofolding_candidate(
    candidate: Boltz2CandidateInterface,
    *,
    config: Boltz2CofoldSafetyConfig | None = None,
    license_registry: OpenWeightLicenseRegistry | None = None,
) -> Boltz2GateDecision:
    """Apply fail-closed licensing, IDR, pLDDT, protein–RNA decoy, and `ipTM` safety gates for `Boltz-2`."""
    if not isinstance(candidate, Boltz2CandidateInterface):
        raise ValueError(f"candidate must be Boltz2CandidateInterface, got {type(candidate).__name__}")
    cfg = config if config is not None else Boltz2CofoldSafetyConfig()
    if not isinstance(cfg, Boltz2CofoldSafetyConfig):
        raise ValueError(f"config must be Boltz2CofoldSafetyConfig or None, got {type(cfg).__name__}")

    # (1) Fail-closed licensing & eval-only model guard
    if cfg.allow_eval_only_models:
        raise ValueError("allow_eval_only_models=True is unconditionally prohibited under D037/D038")

    cand_id = candidate.candidate_id if isinstance(candidate.candidate_id, str) else ""
    reg = license_registry if license_registry is not None else OpenWeightLicenseRegistry()

    model_block = _check_candidate_model_licensing(candidate, cfg, reg, cand_id)
    if model_block is not None:
        return model_block

    # (2) Invalid/short sequences or non-finite numeric inputs
    input_block = _check_candidate_inputs(candidate, cfg, cand_id)
    if input_block is not None:
        return input_block

    # (3) Rigid pLDDT threshold gate
    plddt_val = float(candidate.interface_mean_plddt)
    if plddt_val < cfg.min_plddt:
        return _block_decision(
            cand_id, "BLOCK_LOW_PLDDT", f"interface_mean_plddt={plddt_val:.2f} < min_plddt={cfg.min_plddt:.2f}"
        )

    # (4) IDR overlap ceiling gate
    idr_frac = float(candidate.interface_idr_overlap_fraction)
    if idr_frac > cfg.max_idr_overlap_fraction:
        return _block_decision(
            cand_id,
            "BLOCK_IDR_OVERLAP",
            f"interface_idr_overlap_fraction={idr_frac:.3f} > max_idr_overlap_fraction={cfg.max_idr_overlap_fraction:.3f}",
        )

    # (5) Ungrounded protein-RNA decoy gate
    if candidate.interaction_type == "protein_rna" and cfg.require_grounded_rna_motif and not candidate.has_experimental_rna_binding_support:
        return _block_decision(
            cand_id, "BLOCK_PROTEIN_RNA_DECOY", "protein_rna candidate lacks experimental CLIP/RNA-binding motif support"
        )

    # (6) ipTM confidence floor gate
    if candidate.observed_iptm is not None and float(candidate.observed_iptm) < cfg.min_expected_iptm:
        return _block_decision(
            cand_id,
            "BLOCK_LOW_IPTM",
            f"observed_iptm={float(candidate.observed_iptm):.3f} < min_expected_iptm={cfg.min_expected_iptm:.3f}",
        )

    # (7) Approved for MIT-licensed Boltz-2 co-folding
    yaml_payload = build_boltz2_yaml_spec(candidate)
    return Boltz2GateDecision(
        candidate_id=cand_id,
        allowed=True,
        verdict="ALLOW_BOLTZ2",
        reason=f"Approved for MIT-licensed {APPROVED_COFOLDING_MODEL_ID} co-folding (pLDDT={plddt_val:.2f}, idr_overlap={idr_frac:.3f})",
        yaml_payload=yaml_payload,
    )
