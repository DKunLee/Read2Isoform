"""Public multi-tissue off-target and oligo sequence-safety screener (`M18A-T2`, `D038`/`D049`).

Implements `MultiTissueSafetyScreener` integrating:
  - Public `GTEx` (54 tissues), Human Protein Atlas (`HPA`), and `gnomAD` (`pLI`/`LOEUF`)
    gene-level expression and constraint profiles.
  - Local `gencode.v44` `<= 3`-mismatch Watson-Crick antisense hybridization scanning with
    splice-site proximity (`<= 100 bp` of annotated 5'ss/3'ss).
  - Oligo sequence-liability rules (GC bounds and homopolymer runs).
  - Hard disqualification (`safety_eligible = False`) on exact (`0`-mismatch) off-target matches,
    constrained (`LOEUF <= 0.35`, `pLI >= 0.90`, or haploinsufficient) `1`-mismatch splice-proximal
    hits, extreme GC/homopolymer runs, or total off-target hazard exceeding `max_allowed_hazard_score`.
  - Explicit `MANTRI_2026_STATUS = "UNRESOLVED / Controlled-Access"` disclosure with zero synthetic
    scLR imputation and zero eval-only oracle imports (`EVAL_ONLY_NEVER_TRAIN`).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np

from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage3.ppi_rewire import (
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _set_attrs,
)

MAX_OFFTARGET_MISMATCHES: int = 3
DEFAULT_SPLICE_PROXIMITY_BP: int = 100
MANTRI_2026_STATUS: Literal["UNRESOLVED / Controlled-Access"] = "UNRESOLVED / Controlled-Access"
GTEX_N_TISSUES_EXPECTED: int = 54

_VALID_STRANDS: frozenset[str] = frozenset({"+", "-"})
_VALID_SITE_TYPES: frozenset[str] = frozenset({"donor_5ss", "acceptor_3ss", "exon_internal"})
_DNA_ACGT_SET: frozenset[str] = frozenset({"A", "C", "G", "T"})
_DNA_ACGTN_SET: frozenset[str] = frozenset({"A", "C", "G", "T", "N"})
_RC_TABLE = str.maketrans("ACGTN", "TGCAN")
_TOP_HITS_LIMIT: int = 20
_MISMATCH_WEIGHTS: Mapping[int, float] = MappingProxyType({0: 4.0, 1: 1.5, 2: 0.4, 3: 0.1})

__all__ = [
    "DEFAULT_SPLICE_PROXIMITY_BP",
    "GTEX_N_TISSUES_EXPECTED",
    "MANTRI_2026_STATUS",
    "MAX_OFFTARGET_MISMATCHES",
    "CandidateSafetyReport",
    "MultiTissueSafetyScreener",
    "MultiTissueSafetySummary",
    "OffTargetHit",
    "SafetyScreeningConfig",
    "SpliceSiteWindow",
    "TissueExpressionProfile",
    "hamming_mismatches",
    "reverse_complement_dna",
]


# ---------------------------------------------------------------------------
# Sequence normalization & private validation helpers
# ---------------------------------------------------------------------------


def _normalize_dna_seq(seq: object, name: str, *, allow_n: bool = False) -> str:
    if not isinstance(seq, str) or not seq.strip():
        raise ValueError(f"{name} must be a non-empty nucleotide string.")
    cleaned = seq.strip().upper().replace("U", "T")
    allowed = _DNA_ACGTN_SET if allow_n else _DNA_ACGT_SET
    bad = sorted({ch for ch in cleaned if ch not in allowed})
    if bad:
        raise ValueError(f"{name} contains invalid nucleotide character(s): {bad!r}.")
    return cleaned


def _compute_gc_fraction(seq_dna: str) -> float:
    if not seq_dna:
        return 0.0
    gc_count = sum(1 for ch in seq_dna if ch in ("G", "C"))
    return float(gc_count) / float(len(seq_dna))


def _compute_max_homopolymer_run(seq_dna: str) -> int:
    if not seq_dna:
        return 0
    best = 1
    curr = 1
    for prev, ch in zip(seq_dna, seq_dna[1:], strict=False):
        if ch == prev:
            curr += 1
            if curr > best:
                best = curr
        else:
            curr = 1
    return best


def _gene_norm_keys(identifier: str) -> frozenset[str]:
    cleaned = identifier.strip()
    if not cleaned:
        return frozenset()
    base = strip_ensembl_version(cleaned)
    return frozenset({cleaned, cleaned.upper(), base, base.upper()})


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


# ---------------------------------------------------------------------------
# Public Sequence Utilities
# ---------------------------------------------------------------------------


def reverse_complement_dna(seq: str) -> str:
    """Return canonical uppercase 5'->3' DNA reverse complement (`U` normalized to `T`)."""
    cleaned = _normalize_dna_seq(seq, "seq", allow_n=True)
    return cleaned.translate(_RC_TABLE)[::-1]


def hamming_mismatches(seq_a: str, seq_b: str) -> int:
    """Return exact Hamming mismatch count between equal-length ACGT sequences (raises `ValueError` on mismatch length)."""
    if not isinstance(seq_a, str) or not isinstance(seq_b, str):
        raise ValueError("seq_a and seq_b must be strings.")
    a_clean = seq_a.strip().upper().replace("U", "T")
    b_clean = seq_b.strip().upper().replace("U", "T")
    if len(a_clean) != len(b_clean):
        raise ValueError(f"Sequence length mismatch: len(seq_a)={len(a_clean)} != len(seq_b)={len(b_clean)}.")
    if not a_clean:
        return 0
    bad_a = sorted({ch for ch in a_clean if ch not in _DNA_ACGT_SET})
    bad_b = sorted({ch for ch in b_clean if ch not in _DNA_ACGT_SET})
    if bad_a or bad_b:
        raise ValueError(f"Sequences must contain only A/C/G/T/U characters; invalid={bad_a + bad_b!r}.")
    return int(sum(1 for ca, cb in zip(a_clean, b_clean, strict=True) if ca != cb))


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TissueExpressionProfile:
    """Public `GTEx` 54-tissue + `HPA` + `gnomAD` gene-level hazard profile for an off-target gene."""

    gene_id: str
    gene_symbol: str
    gtex_max_tpm: float
    gtex_n_expressed_tissues: int
    gtex_top_tissue: str
    hpa_essential_or_ubiquitous: bool
    gnomad_pli: float | None
    gnomad_loeuf: float | None
    is_haploinsufficient_risk: bool

    def __post_init__(self) -> None:
        if not isinstance(self.gtex_top_tissue, str):
            raise ValueError(f"gtex_top_tissue must be a string, got {type(self.gtex_top_tissue).__name__}.")
        _set_attrs(
            self,
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            gene_symbol=_require_non_empty_str(self.gene_symbol, "gene_symbol"),
            gtex_max_tpm=_require_finite_float(self.gtex_max_tpm, "gtex_max_tpm", min_value=0.0),
            gtex_n_expressed_tissues=_require_int(
                self.gtex_n_expressed_tissues, "gtex_n_expressed_tissues", min_value=0
            ),
            gtex_top_tissue=self.gtex_top_tissue.strip(),
            hpa_essential_or_ubiquitous=_require_bool(
                self.hpa_essential_or_ubiquitous, "hpa_essential_or_ubiquitous"
            ),
            gnomad_pli=_require_optional_finite_float(self.gnomad_pli, "gnomad_pli", min_value=0.0, max_value=1.0),
            gnomad_loeuf=_require_optional_finite_float(self.gnomad_loeuf, "gnomad_loeuf", min_value=0.0),
            is_haploinsufficient_risk=_require_bool(self.is_haploinsufficient_risk, "is_haploinsufficient_risk"),
        )


@dataclass(frozen=True)
class SpliceSiteWindow:
    """Annotated `gencode.v44` splice-site sequence window for `<= 3`-mismatch off-target screening."""

    transcript_id: str
    gene_id: str
    gene_symbol: str
    chrom: str
    strand: Literal["+", "-"]
    site_pos_1based: int
    site_type: Literal["donor_5ss", "acceptor_3ss", "exon_internal"]
    window_seq_5to3: str

    def __post_init__(self) -> None:
        if self.strand not in _VALID_STRANDS:
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}.")
        if self.site_type not in _VALID_SITE_TYPES:
            raise ValueError(f"site_type must be one of {sorted(_VALID_SITE_TYPES)!r}, got {self.site_type!r}.")
        _set_attrs(
            self,
            transcript_id=_require_non_empty_str(self.transcript_id, "transcript_id"),
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            gene_symbol=_require_non_empty_str(self.gene_symbol, "gene_symbol"),
            chrom=_require_non_empty_str(self.chrom, "chrom"),
            site_pos_1based=_require_int(self.site_pos_1based, "site_pos_1based", min_value=1),
            window_seq_5to3=_normalize_dna_seq(self.window_seq_5to3, "window_seq_5to3", allow_n=True),
        )


@dataclass(frozen=True)
class OffTargetHit:
    """One off-target hybridization match (`0..3` mismatches) annotated with splice proximity and gene constraint."""

    target_gene_id: str
    target_gene_symbol: str
    transcript_id: str
    chrom: str
    mismatches: int
    distance_to_splice_bp: int
    is_splice_proximal: bool
    offtarget_loeuf: float | None
    offtarget_gtex_max_tpm: float
    hazard_contribution: float

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            target_gene_id=_require_non_empty_str(self.target_gene_id, "target_gene_id"),
            target_gene_symbol=_require_non_empty_str(self.target_gene_symbol, "target_gene_symbol"),
            transcript_id=_require_non_empty_str(self.transcript_id, "transcript_id"),
            chrom=_require_non_empty_str(self.chrom, "chrom"),
            mismatches=_require_int(self.mismatches, "mismatches", min_value=0),
            distance_to_splice_bp=_require_int(self.distance_to_splice_bp, "distance_to_splice_bp", min_value=0),
            is_splice_proximal=_require_bool(self.is_splice_proximal, "is_splice_proximal"),
            offtarget_loeuf=_require_optional_finite_float(self.offtarget_loeuf, "offtarget_loeuf", min_value=0.0),
            offtarget_gtex_max_tpm=_require_finite_float(
                self.offtarget_gtex_max_tpm, "offtarget_gtex_max_tpm", min_value=0.0
            ),
            hazard_contribution=_require_finite_float(self.hazard_contribution, "hazard_contribution", min_value=0.0),
        )


@dataclass(frozen=True)
class SafetyScreeningConfig:
    """Deterministic multi-tissue off-target and oligo sequence-safety thresholds (`G-S5A.4`)."""

    max_mismatches: int = MAX_OFFTARGET_MISMATCHES
    splice_proximity_bp: int = DEFAULT_SPLICE_PROXIMITY_BP
    hard_block_zero_mm_offtarget: bool = True
    hard_block_constrained_1mm_splice: bool = True
    loeuf_constraint_cutoff: float = 0.35
    pli_constraint_cutoff: float = 0.90
    gtex_expression_tpm_cutoff: float = 1.0
    max_allowed_hazard_score: float = 5.0
    gc_min: float = 0.25
    gc_max: float = 0.75
    max_homopolymer_run: int = 4

    def __post_init__(self) -> None:
        gc_lo = _require_finite_float(self.gc_min, "gc_min", min_value=0.0, max_value=1.0)
        gc_hi = _require_finite_float(self.gc_max, "gc_max", min_value=0.0, max_value=1.0)
        if gc_lo > gc_hi:
            raise ValueError(f"gc_min ({gc_lo}) must be <= gc_max ({gc_hi}).")
        _set_attrs(
            self,
            max_mismatches=_require_int(self.max_mismatches, "max_mismatches", min_value=0),
            splice_proximity_bp=_require_int(self.splice_proximity_bp, "splice_proximity_bp", min_value=0),
            hard_block_zero_mm_offtarget=_require_bool(
                self.hard_block_zero_mm_offtarget, "hard_block_zero_mm_offtarget"
            ),
            hard_block_constrained_1mm_splice=_require_bool(
                self.hard_block_constrained_1mm_splice, "hard_block_constrained_1mm_splice"
            ),
            loeuf_constraint_cutoff=_require_finite_float(
                self.loeuf_constraint_cutoff, "loeuf_constraint_cutoff", min_value=0.0
            ),
            pli_constraint_cutoff=_require_finite_float(
                self.pli_constraint_cutoff, "pli_constraint_cutoff", min_value=0.0, max_value=1.0
            ),
            gtex_expression_tpm_cutoff=_require_finite_float(
                self.gtex_expression_tpm_cutoff, "gtex_expression_tpm_cutoff", min_value=0.0
            ),
            max_allowed_hazard_score=_require_finite_float(
                self.max_allowed_hazard_score, "max_allowed_hazard_score", min_value=0.0
            ),
            gc_min=gc_lo,
            gc_max=gc_hi,
            max_homopolymer_run=_require_int(self.max_homopolymer_run, "max_homopolymer_run", min_value=1),
        )


@dataclass(frozen=True)
class CandidateSafetyReport:
    """Per-oligo multi-tissue safety verdict, continuous penalty, and off-target mismatch audit."""

    candidate_id: str
    target_gene_id: str
    sequence_5to3: str
    safety_eligible: bool
    safety_penalty: float
    n_offtarget_0mm: int
    n_offtarget_1mm: int
    n_offtarget_2mm: int
    n_offtarget_3mm: int
    n_splice_proximal_hits: int
    n_constrained_offtarget_hits: int
    gc_fraction: float
    max_homopolymer_run: int
    disqualifying_reasons: tuple[str, ...]
    top_offtarget_hits: tuple[OffTargetHit, ...]

    def __post_init__(self) -> None:
        reasons = tuple(_require_non_empty_str(r, "disqualifying_reasons item") for r in self.disqualifying_reasons)
        hits = tuple(self.top_offtarget_hits)
        for idx, hit in enumerate(hits):
            if not isinstance(hit, OffTargetHit):
                raise ValueError(f"top_offtarget_hits[{idx}] must be OffTargetHit, got {type(hit).__name__}.")
        _set_attrs(
            self,
            candidate_id=_require_non_empty_str(self.candidate_id, "candidate_id"),
            target_gene_id=_require_non_empty_str(self.target_gene_id, "target_gene_id"),
            sequence_5to3=_normalize_dna_seq(self.sequence_5to3, "sequence_5to3", allow_n=False),
            safety_eligible=_require_bool(self.safety_eligible, "safety_eligible"),
            safety_penalty=_require_finite_float(self.safety_penalty, "safety_penalty", min_value=0.0),
            n_offtarget_0mm=_require_int(self.n_offtarget_0mm, "n_offtarget_0mm", min_value=0),
            n_offtarget_1mm=_require_int(self.n_offtarget_1mm, "n_offtarget_1mm", min_value=0),
            n_offtarget_2mm=_require_int(self.n_offtarget_2mm, "n_offtarget_2mm", min_value=0),
            n_offtarget_3mm=_require_int(self.n_offtarget_3mm, "n_offtarget_3mm", min_value=0),
            n_splice_proximal_hits=_require_int(self.n_splice_proximal_hits, "n_splice_proximal_hits", min_value=0),
            n_constrained_offtarget_hits=_require_int(
                self.n_constrained_offtarget_hits, "n_constrained_offtarget_hits", min_value=0
            ),
            gc_fraction=_require_finite_float(self.gc_fraction, "gc_fraction", min_value=0.0, max_value=1.0),
            max_homopolymer_run=_require_int(self.max_homopolymer_run, "max_homopolymer_run", min_value=1),
            disqualifying_reasons=reasons,
            top_offtarget_hits=hits,
        )


@dataclass(frozen=True)
class MultiTissueSafetySummary:
    """Aggregate `G-S5A.4` multi-tissue safety audit confirming `0` ineligible retained candidates."""

    n_screened: int
    n_eligible: int
    n_ineligible: int
    n_retained_ineligible: int
    gtex_genes_indexed: int
    hpa_genes_indexed: int
    gnomad_genes_indexed: int
    gencode_windows_indexed: int
    mantri_2026_status: Literal["UNRESOLVED / Controlled-Access"]
    passed: bool

    def __post_init__(self) -> None:
        ns = _require_int(self.n_screened, "n_screened", min_value=0)
        ne = _require_int(self.n_eligible, "n_eligible", min_value=0)
        ni = _require_int(self.n_ineligible, "n_ineligible", min_value=0)
        nri = _require_int(self.n_retained_ineligible, "n_retained_ineligible", min_value=0)
        if ne + ni != ns or nri > ni:
            raise ValueError(
                f"Inconsistent safety counts: n_screened={ns}, n_eligible={ne}, "
                f"n_ineligible={ni}, n_retained_ineligible={nri}."
            )
        if self.mantri_2026_status != MANTRI_2026_STATUS:
            raise ValueError(
                f"mantri_2026_status must be {MANTRI_2026_STATUS!r}, got {self.mantri_2026_status!r}."
            )
        _set_attrs(
            self,
            n_screened=ns,
            n_eligible=ne,
            n_ineligible=ni,
            n_retained_ineligible=nri,
            gtex_genes_indexed=_require_int(self.gtex_genes_indexed, "gtex_genes_indexed", min_value=0),
            hpa_genes_indexed=_require_int(self.hpa_genes_indexed, "hpa_genes_indexed", min_value=0),
            gnomad_genes_indexed=_require_int(self.gnomad_genes_indexed, "gnomad_genes_indexed", min_value=0),
            gencode_windows_indexed=_require_int(self.gencode_windows_indexed, "gencode_windows_indexed", min_value=0),
            passed=_require_bool(self.passed, "passed"),
        )


# ---------------------------------------------------------------------------
# MultiTissueSafetyScreener
# ---------------------------------------------------------------------------


_EMPTY_PROFILES: Mapping[str, TissueExpressionProfile] = MappingProxyType({})


@dataclass(frozen=True)
class _IndexedSpliceWindow:
    window: SpliceSiteWindow
    seq_bytes: np.ndarray
    gene_norm_keys: frozenset[str]
    profile: TissueExpressionProfile | None
    is_constrained: bool


class MultiTissueSafetyScreener:
    """Deterministic `GTEx` + `HPA` + `gnomAD` + `gencode.v44` `<= 3`-mismatch splice-proximity screener."""

    config: SafetyScreeningConfig

    def __init__(
        self,
        *,
        tissue_profiles: Mapping[str, TissueExpressionProfile] = _EMPTY_PROFILES,
        splice_windows: Sequence[SpliceSiteWindow] = (),
        config: SafetyScreeningConfig | None = None,
    ) -> None:
        cfg = SafetyScreeningConfig() if config is None else config
        if not isinstance(cfg, SafetyScreeningConfig):
            raise ValueError(f"config must be SafetyScreeningConfig or None, got {type(cfg).__name__}.")
        if not isinstance(tissue_profiles, Mapping):
            raise ValueError(f"tissue_profiles must be a Mapping, got {type(tissue_profiles).__name__}.")

        self.config = cfg

        profile_lookup: dict[str, TissueExpressionProfile] = {}
        unique_profiles: dict[tuple[str, str], TissueExpressionProfile] = {}
        for map_key, prof in tissue_profiles.items():
            if not isinstance(prof, TissueExpressionProfile):
                raise ValueError(
                    f"tissue_profiles[{map_key!r}] must be TissueExpressionProfile, got {type(prof).__name__}."
                )
            canonical_key = (strip_ensembl_version(prof.gene_id).upper(), prof.gene_symbol.upper())
            unique_profiles[canonical_key] = prof
            for alias in _gene_norm_keys(str(map_key)) | _gene_norm_keys(prof.gene_id) | _gene_norm_keys(prof.gene_symbol):
                profile_lookup.setdefault(alias, prof)

        self._profile_lookup: Mapping[str, TissueExpressionProfile] = profile_lookup
        self._gtex_genes_indexed: int = len(unique_profiles)
        self._hpa_genes_indexed: int = len(unique_profiles)
        self._gnomad_genes_indexed: int = sum(
            1 for p in unique_profiles.values() if p.gnomad_pli is not None or p.gnomad_loeuf is not None
        )

        indexed_windows: list[_IndexedSpliceWindow] = []
        for idx, win in enumerate(splice_windows):
            if not isinstance(win, SpliceSiteWindow):
                raise ValueError(f"splice_windows[{idx}] must be SpliceSiteWindow, got {type(win).__name__}.")
            prof = self._resolve_profile(win.gene_id, win.gene_symbol)
            indexed_windows.append(
                _IndexedSpliceWindow(
                    window=win,
                    seq_bytes=np.frombuffer(win.window_seq_5to3.encode("ascii"), dtype=np.uint8),
                    gene_norm_keys=_gene_norm_keys(win.gene_id) | _gene_norm_keys(win.gene_symbol),
                    profile=prof,
                    is_constrained=self._is_gene_constrained(prof),
                )
            )
        self._indexed_windows: tuple[_IndexedSpliceWindow, ...] = tuple(indexed_windows)

    def _resolve_profile(self, gene_id: str, gene_symbol: str = "") -> TissueExpressionProfile | None:
        for key in (
            gene_id.strip(),
            gene_id.strip().upper(),
            strip_ensembl_version(gene_id.strip()),
            strip_ensembl_version(gene_id.strip()).upper(),
        ):
            if key in self._profile_lookup:
                return self._profile_lookup[key]
        if gene_symbol:
            for key in (gene_symbol.strip(), gene_symbol.strip().upper()):
                if key in self._profile_lookup:
                    return self._profile_lookup[key]
        return None

    def _is_gene_constrained(self, profile: TissueExpressionProfile | None) -> bool:
        if profile is None:
            return False
        if profile.gnomad_loeuf is not None and profile.gnomad_loeuf <= self.config.loeuf_constraint_cutoff:
            return True
        if profile.gnomad_pli is not None and profile.gnomad_pli >= self.config.pli_constraint_cutoff:
            return True
        return bool(profile.is_haploinsufficient_risk)

    def _compute_hit_hazard(
        self,
        mismatches: int,
        is_splice_proximal: bool,
        profile: TissueExpressionProfile | None,
        is_constrained: bool,
    ) -> float:
        mm_weight = float(_MISMATCH_WEIGHTS.get(mismatches, 0.05))
        splice_mult = 2.0 if is_splice_proximal else 1.0
        if profile is not None:
            tpm_cut = max(self.config.gtex_expression_tpm_cutoff, 1e-6)
            if profile.gtex_max_tpm >= self.config.gtex_expression_tpm_cutoff:
                expr_mult = 1.0 + 0.25 * math.log1p(profile.gtex_max_tpm / tpm_cut)
            else:
                expr_mult = 0.5
            tissue_frac = min(profile.gtex_n_expressed_tissues, GTEX_N_TISSUES_EXPECTED) / float(
                GTEX_N_TISSUES_EXPECTED
            )
            tissue_breadth = 1.0 + 0.5 * tissue_frac
            hpa_mult = 1.35 if profile.hpa_essential_or_ubiquitous else 1.0
        else:
            expr_mult = 1.0
            tissue_breadth = 1.0
            hpa_mult = 1.0
        constraint_mult = 1.8 if is_constrained else 1.0
        return float(mm_weight * splice_mult * expr_mult * tissue_breadth * hpa_mult * constraint_mult)

    def _distance_to_splice(self, win: SpliceSiteWindow, start: int, oligo_len: int) -> tuple[int, bool]:
        if win.site_type == "exon_internal":
            return int(self.config.splice_proximity_bp + 1), False
        center_idx = len(win.window_seq_5to3) // 2
        if start <= center_idx < start + oligo_len:
            dist = 0
        else:
            dist = min(abs(start - center_idx), abs((start + oligo_len - 1) - center_idx))
        return int(dist), bool(dist <= self.config.splice_proximity_bp)

    def _best_window_match(
        self,
        entry: _IndexedSpliceWindow,
        query_bytes: np.ndarray,
    ) -> tuple[int, int, bool] | None:
        oligo_len = int(query_bytes.size)
        win_len = int(entry.seq_bytes.size)
        if win_len < oligo_len:
            return None

        views = np.lib.stride_tricks.sliding_window_view(entry.seq_bytes, oligo_len)
        mm_counts = np.sum(views != query_bytes, axis=1)
        min_mm = int(np.min(mm_counts))
        if min_mm > self.config.max_mismatches:
            return None

        candidate_starts = np.flatnonzero(mm_counts == min_mm)
        best_dist = math.inf
        best_prox = False
        for start_np in candidate_starts:
            dist, is_prox = self._distance_to_splice(entry.window, int(start_np), oligo_len)
            if dist < best_dist:
                best_dist = float(dist)
                best_prox = is_prox
                if dist == 0:
                    break
        return min_mm, int(best_dist), best_prox

    def _resolve_on_target_keys(self, target_gene_id: str) -> frozenset[str]:
        keys = set(_gene_norm_keys(target_gene_id))
        on_target_prof = self._resolve_profile(target_gene_id)
        if on_target_prof is not None:
            keys |= _gene_norm_keys(on_target_prof.gene_id)
            keys |= _gene_norm_keys(on_target_prof.gene_symbol)
        return frozenset(keys)

    def _scan_offtarget_windows(
        self,
        on_target_keys: frozenset[str],
        query_bytes: np.ndarray,
    ) -> tuple[list[OffTargetHit], dict[int, int], int, int, int, float]:
        hits: list[OffTargetHit] = []
        mm_bucket: dict[int, int] = {0: 0, 1: 0, 2: 0, 3: 0}
        n_splice_prox = 0
        n_constrained = 0
        n_constrained_1mm_splice = 0
        total_hazard = 0.0

        for entry in self._indexed_windows:
            if entry.gene_norm_keys & on_target_keys:
                continue
            match = self._best_window_match(entry, query_bytes)
            if match is None:
                continue
            mm, dist_bp, is_prox = match
            win = entry.window
            prof = entry.profile
            hazard = self._compute_hit_hazard(mm, is_prox, prof, entry.is_constrained)
            total_hazard += hazard
            if mm in mm_bucket:
                mm_bucket[mm] += 1
            n_splice_prox += int(is_prox)
            n_constrained += int(entry.is_constrained)
            if entry.is_constrained and mm == 1 and is_prox:
                n_constrained_1mm_splice += 1
            hits.append(
                OffTargetHit(
                    target_gene_id=win.gene_id,
                    target_gene_symbol=win.gene_symbol,
                    transcript_id=win.transcript_id,
                    chrom=win.chrom,
                    mismatches=mm,
                    distance_to_splice_bp=dist_bp,
                    is_splice_proximal=is_prox,
                    offtarget_loeuf=prof.gnomad_loeuf if prof is not None else None,
                    offtarget_gtex_max_tpm=prof.gtex_max_tpm if prof is not None else 0.0,
                    hazard_contribution=hazard,
                )
            )
        return hits, mm_bucket, n_splice_prox, n_constrained, n_constrained_1mm_splice, total_hazard

    def _evaluate_disqualifications(
        self,
        *,
        n_0mm: int,
        n_constrained_1mm_splice: int,
        gc_frac: float,
        max_run: int,
        total_offtarget_hazard: float,
    ) -> tuple[tuple[str, ...], float]:
        reasons: list[str] = []
        seq_penalty = 0.0
        if self.config.hard_block_zero_mm_offtarget and n_0mm > 0:
            reasons.append("exact_0mm_offtarget")
        if self.config.hard_block_constrained_1mm_splice and n_constrained_1mm_splice > 0:
            reasons.append("constrained_1mm_splice_offtarget")
        if gc_frac < self.config.gc_min:
            reasons.append("gc_below_min")
            seq_penalty += 2.0 * (self.config.gc_min - gc_frac)
        if gc_frac > self.config.gc_max:
            reasons.append("gc_above_max")
            seq_penalty += 2.0 * (gc_frac - self.config.gc_max)
        if max_run > self.config.max_homopolymer_run:
            reasons.append("homopolymer_run_exceeded")
            seq_penalty += 0.5 * float(max_run - self.config.max_homopolymer_run)
        if total_offtarget_hazard > self.config.max_allowed_hazard_score:
            reasons.append("hazard_score_exceeded")
        return tuple(reasons), seq_penalty

    def screen_candidate(
        self,
        candidate_id: str,
        target_gene_id: str,
        sequence_5to3: str,
    ) -> CandidateSafetyReport:
        """Screen one steric ASO candidate against off-target splice windows and public tissue/constraint profiles."""
        cid = _require_non_empty_str(candidate_id, "candidate_id")
        tgid = _require_non_empty_str(target_gene_id, "target_gene_id")
        seq_dna = _normalize_dna_seq(sequence_5to3, "sequence_5to3", allow_n=False)

        # Antisense oligo hybridizes to its Watson-Crick reverse complement on sense pre-mRNA windows.
        sense_target_query = reverse_complement_dna(seq_dna)
        query_bytes = np.frombuffer(sense_target_query.encode("ascii"), dtype=np.uint8)
        on_target_keys = self._resolve_on_target_keys(tgid)

        hits, mm_bucket, n_splice_prox, n_constrained_hits, n_constrained_1mm_splice, total_hazard = (
            self._scan_offtarget_windows(on_target_keys, query_bytes)
        )
        gc_frac = _compute_gc_fraction(seq_dna)
        max_run = _compute_max_homopolymer_run(seq_dna)
        reasons, seq_penalty = self._evaluate_disqualifications(
            n_0mm=mm_bucket[0],
            n_constrained_1mm_splice=n_constrained_1mm_splice,
            gc_frac=gc_frac,
            max_run=max_run,
            total_offtarget_hazard=total_hazard,
        )

        hits.sort(
            key=lambda h: (
                h.mismatches,
                -h.hazard_contribution,
                h.distance_to_splice_bp,
                h.target_gene_id,
                h.transcript_id,
            )
        )

        return CandidateSafetyReport(
            candidate_id=cid,
            target_gene_id=tgid,
            sequence_5to3=seq_dna,
            safety_eligible=(len(reasons) == 0),
            safety_penalty=float(total_hazard + seq_penalty),
            n_offtarget_0mm=mm_bucket[0],
            n_offtarget_1mm=mm_bucket[1],
            n_offtarget_2mm=mm_bucket[2],
            n_offtarget_3mm=mm_bucket[3],
            n_splice_proximal_hits=n_splice_prox,
            n_constrained_offtarget_hits=n_constrained_hits,
            gc_fraction=gc_frac,
            max_homopolymer_run=max_run,
            disqualifying_reasons=reasons,
            top_offtarget_hits=tuple(hits[:_TOP_HITS_LIMIT]),
        )

    def screen_batch(
        self,
        candidates: Sequence[tuple[str, str, str]],
    ) -> tuple[CandidateSafetyReport, ...]:
        """Screen a batch of `(candidate_id, target_gene_id, sequence_5to3)` tuples deterministically."""
        reports: list[CandidateSafetyReport] = []
        for idx, item in enumerate(candidates):
            if not isinstance(item, tuple) or len(item) != 3:
                raise ValueError(
                    f"candidates[{idx}] must be a (candidate_id, target_gene_id, sequence_5to3) 3-tuple."
                )
            cid, tgid, seq = item
            reports.append(self.screen_candidate(cid, tgid, seq))
        return tuple(reports)

    def summarize_screening(
        self,
        reports: Sequence[CandidateSafetyReport],
        *,
        retained_candidate_ids: AbstractSet[str] = frozenset(),
    ) -> MultiTissueSafetySummary:
        """Aggregate screening counts and verify `n_retained_ineligible == 0` for `G-S5A.4`."""
        for idx, rep in enumerate(reports):
            if not isinstance(rep, CandidateSafetyReport):
                raise ValueError(f"reports[{idx}] must be CandidateSafetyReport, got {type(rep).__name__}.")
        if not isinstance(retained_candidate_ids, AbstractSet):
            raise ValueError(
                f"retained_candidate_ids must be a set/frozenset, got {type(retained_candidate_ids).__name__}."
            )

        n_screened = len(reports)
        n_eligible = sum(1 for r in reports if r.safety_eligible)
        n_ineligible = n_screened - n_eligible
        n_retained_ineligible = sum(
            1 for r in reports if (not r.safety_eligible) and (r.candidate_id in retained_candidate_ids)
        )

        return MultiTissueSafetySummary(
            n_screened=n_screened,
            n_eligible=n_eligible,
            n_ineligible=n_ineligible,
            n_retained_ineligible=n_retained_ineligible,
            gtex_genes_indexed=self._gtex_genes_indexed,
            hpa_genes_indexed=self._hpa_genes_indexed,
            gnomad_genes_indexed=self._gnomad_genes_indexed,
            gencode_windows_indexed=len(self._indexed_windows),
            mantri_2026_status=MANTRI_2026_STATUS,
            passed=(n_retained_ineligible == 0),
        )
