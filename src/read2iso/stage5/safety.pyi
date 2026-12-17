"""Public interface stub for `read2iso.stage5.safety` (`M18A-T2`, `D038`/`D049`).

Implements public multi-tissue off-target and sequence-safety screening (`MultiTissueSafetyScreener`):
  - Integrates public `GTEx` (54 tissues), Human Protein Atlas (`HPA`), `gnomAD` (`pLI`/`LOEUF`), and local
    `gencode.v44` `<= 3`-mismatch splice-proximity scanning (`<= 100 bp` of annotated 5'ss/3'ss).
  - Hard-disqualifies (`safety_eligible = False`) oligos with exact (`0`-mismatch) off-target transcript matches,
    constrained (`LOEUF <= 0.35` or `pLI >= 0.90`) `1`-mismatch splice-proximal off-targets, extreme GC/homopolymer
    liabilities, or total hazard exceeding `max_allowed_hazard_score`.
  - Explicitly discloses `mantri_2026_atlas` as `UNRESOLVED / Controlled-Access` (zero synthetic scLR imputation).
  - Zero `AlphaGenome`, `AlphaGenome Atlas`, or `AlphaFold 3` imports (`EVAL_ONLY_NEVER_TRAIN`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

MAX_OFFTARGET_MISMATCHES: int
DEFAULT_SPLICE_PROXIMITY_BP: int
MANTRI_2026_STATUS: Literal["UNRESOLVED / Controlled-Access"]
GTEX_N_TISSUES_EXPECTED: int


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


@dataclass(frozen=True)
class SafetyScreeningConfig:
    """Deterministic multi-tissue off-target and oligo sequence-safety thresholds (`G-S5A.4`)."""

    max_mismatches: int = ...
    splice_proximity_bp: int = ...
    hard_block_zero_mm_offtarget: bool = ...
    hard_block_constrained_1mm_splice: bool = ...
    loeuf_constraint_cutoff: float = ...
    pli_constraint_cutoff: float = ...
    gtex_expression_tpm_cutoff: float = ...
    max_allowed_hazard_score: float = ...
    gc_min: float = ...
    gc_max: float = ...
    max_homopolymer_run: int = ...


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


def reverse_complement_dna(seq: str) -> str:
    """Return canonical uppercase 5'->3' DNA reverse complement (`U` normalized to `T`)."""
    ...


def hamming_mismatches(seq_a: str, seq_b: str) -> int:
    """Return exact Hamming mismatch count between equal-length ACGT sequences (raises `ValueError` on mismatch length)."""
    ...


class MultiTissueSafetyScreener:
    """Deterministic `GTEx` + `HPA` + `gnomAD` + `gencode.v44` `<= 3`-mismatch splice-proximity screener."""

    config: SafetyScreeningConfig

    def __init__(
        self,
        *,
        tissue_profiles: Mapping[str, TissueExpressionProfile] = ...,
        splice_windows: Sequence[SpliceSiteWindow] = ...,
        config: SafetyScreeningConfig | None = None,
    ) -> None: ...

    def screen_candidate(
        self,
        candidate_id: str,
        target_gene_id: str,
        sequence_5to3: str,
    ) -> CandidateSafetyReport:
        """Screen one steric ASO candidate against off-target splice windows and public tissue/constraint profiles."""
        ...

    def screen_batch(
        self,
        candidates: Sequence[tuple[str, str, str]],
    ) -> tuple[CandidateSafetyReport, ...]:
        """Screen a batch of `(candidate_id, target_gene_id, sequence_5to3)` tuples deterministically."""
        ...

    def summarize_screening(
        self,
        reports: Sequence[CandidateSafetyReport],
        *,
        retained_candidate_ids: AbstractSet[str] = ...,
    ) -> MultiTissueSafetySummary:
        """Aggregate screening counts and verify `n_retained_ineligible == 0` for `G-S5A.4`."""
        ...
