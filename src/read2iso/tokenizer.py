"""Two-level hybrid splicing-site and isoform/UNK tokenizer for Part II (M07, D034, D037).

Implements the public surface specified in
`docs/m07-tokenizer-and-baselines/interface-contract-tokenizer.md` (v1.1, Safeguard S4):
- Centered binary splicing-site incidence `b_tilde` in `{-0.5, +0.5}` and full-column-rank
  active-site / active-pair selection (`1 + M_act + P_act == design_rank <= K_g`).
- Canonical `2x2` isoform permutations (`PERM_HNRNPD = (3, 1, 0, 2)`,
  `PERM_ACTN4 = (3, 2, 1, 0)`) and exact dyadic reference-anchored logit adapters.
- Mode A variable-site read marginalization (`Mode B` deferred per D034).
- Reproducible 3,552-gene Layer A cohort construction with D037 confirmation-split Day-3/Day-5
  `NaN` masking and SQANTI `Artifact` vs. `Isoform` UNK decomposition, plus 200-gene M06
  site/rank feasibility auditing.
"""

from __future__ import annotations

import csv
import gzip
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.sparse as sp
import torch

from read2iso.likelihoods import ReadLikelihoods

CONFIRMATION_CHROMS: frozenset[str] = frozenset({"chr8", "8", "chr9", "9", "chr18", "18"})
HNRNPD_GENE_ID: str = "ENSG00000138668.19"
ACTN4_GENE_ID: str = "ENSG00000130402.12"
LAYER_B_CASE_STUDY_GENES: frozenset[str] = frozenset({HNRNPD_GENE_ID, ACTN4_GENE_ID})

PERM_HNRNPD: tuple[int, int, int, int] = (3, 1, 0, 2)
PERM_ACTN4: tuple[int, int, int, int] = (3, 2, 1, 0)
CANONICAL_2X2_PATTERNS: tuple[tuple[int, int], ...] = ((0, 0), (1, 0), (0, 1), (1, 1))

BinaryEventType = Literal[
    "cassette_exon",
    "mutually_exclusive_exons",
    "alt_5ss",
    "alt_3ss",
]
NonBinaryEventType = Literal[
    "terminal_5utr",
    "terminal_3utr",
    "multiway_internal",
    "intron_retention",
]
RepresentationMode = Literal["site_level", "isoform_level"]
CohortSplit = Literal["development", "confirmation"]

BINARY_EVENT_TYPES: tuple[str, ...] = (
    "cassette_exon",
    "mutually_exclusive_exons",
    "alt_5ss",
    "alt_3ss",
)
NONBINARY_EVENT_TYPES: tuple[str, ...] = (
    "terminal_5utr",
    "terminal_3utr",
    "multiway_internal",
    "intron_retention",
)
SAMPLE_COLUMNS_GSE245324: tuple[str, ...] = (
    "day0_1",
    "day0_2",
    "day0_3",
    "day3_1",
    "day3_2",
    "day3_3",
    "day5_1",
    "day5_2",
    "day5_3",
)
SAMPLE_TIMES_GSE245324: tuple[float, ...] = (0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0)
SAMPLE_REPLICATES_GSE245324: tuple[int, ...] = (1, 2, 3, 1, 2, 3, 1, 2, 3)

__all__ = [
    "ACTN4_GENE_ID",
    "BINARY_EVENT_TYPES",
    "BinaryEventType",
    "CANONICAL_2X2_PATTERNS",
    "CONFIRMATION_CHROMS",
    "CohortSplit",
    "GeneCohortRecord",
    "GeneTokenization",
    "HNRNPD_GENE_ID",
    "LAYER_B_CASE_STUDY_GENES",
    "LayerACohort",
    "NONBINARY_EVENT_TYPES",
    "NonBinaryEvent",
    "NonBinaryEventType",
    "PERM_ACTN4",
    "PERM_HNRNPD",
    "RepresentationMode",
    "SAMPLE_COLUMNS_GSE245324",
    "SAMPLE_REPLICATES_GSE245324",
    "SAMPLE_TIMES_GSE245324",
    "SplicingChoicePath",
    "SplicingSiteToken",
    "SplicingTokenizer",
    "TranscriptStructure",
    "build_layer_a_cohort",
    "build_m6_site_feasibility_table",
    "build_reference_adapter",
    "canonical_2x2_permutation",
    "centered_adapter_2x2",
    "compute_active_sites_and_pairs",
    "is_confirmation_gene",
    "load_layer_a_cohort",
    "parse_gff_structures",
    "phi_to_reference_logits_2x2",
    "reference_logits_to_phi_2x2",
    "reorder_isoform_array",
    "reorder_read_likelihoods",
    "save_layer_a_cohort",
]


@dataclass(frozen=True)
class TranscriptStructure:
    """Genomic exon structure of one annotated transcript (0-based half-open intervals).

    Attributes:
        transcript_id: Catalog transcript identifier (e.g., `TCONS_...`).
        gene_id: Ensembl or catalog gene identifier.
        chrom: Chromosome contig name.
        strand: Transcription strand (`"+"` or `"-"`).
        exons: Sorted ascending 0-based half-open genomic exon intervals `(start0, end0)`
            with `0 <= start0 < end0` and strictly non-overlapping intervals.
    """

    transcript_id: str
    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    exons: tuple[tuple[int, int], ...]

    @property
    def spliced_length(self) -> int:
        """Total spliced exonic length in nucleotides."""
        return int(sum(end0 - start0 for start0, end0 in self.exons))

    def transcription_ordered_exons(self) -> tuple[tuple[int, int], ...]:
        """Exons ordered 5' -> 3' along transcription ('+' ascending, '-' descending)."""
        return tuple(self.exons) if self.strand == "+" else tuple(reversed(self.exons))


@dataclass(frozen=True)
class SplicingChoicePath:
    """Genomic splice-junction and internal-segment coordinates for binary choice `c in {0, 1}`.

    All genomic coordinates are 0-based half-open `[start0, end0)` on `chrom`:
    - `upstream_donor_pos`: 0-based genomic coordinate of the last exonic base before the
      upstream intron (`up_exon_end0 - 1` on `'+'`; `up_exon_start0` on `'-'`).
    - `downstream_acceptor_pos`: 0-based genomic coordinate of the first exonic base after
      the downstream intron (`down_exon_start0` on `'+'`; `down_exon_end0 - 1` on `'-'`).
    - `internal_segment`: `(start0, end0)` of the alternative exon or alternative exonic
      extension included by this choice, or `None` when skipped.
    - `upstream_intron_nt`: Genomic intron length (nt) upstream of `internal_segment` (or
      full skipping intron length when `internal_segment is None`).
    - `downstream_intron_nt`: Genomic intron length (nt) downstream of `internal_segment`
      (or full skipping intron length when `internal_segment is None`).
    """

    upstream_donor_pos: int
    downstream_acceptor_pos: int
    internal_segment: tuple[int, int] | None
    upstream_intron_nt: int
    downstream_intron_nt: int

    @property
    def has_internal(self) -> bool:
        """Whether this choice includes an internal exon or exonic extension."""
        return self.internal_segment is not None

    @property
    def alt_exonic_nt(self) -> int:
        """Length in nucleotides of `internal_segment` (`0` when `internal_segment is None`)."""
        if self.internal_segment is None:
            return 0
        return int(self.internal_segment[1] - self.internal_segment[0])


@dataclass(frozen=True)
class SplicingSiteToken:
    """Structured binary internal splicing event token `tau_{g,m}` ordered 5' -> 3'."""

    site_id: str
    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    event_type: BinaryEventType
    choice_0: SplicingChoicePath
    choice_1: SplicingChoicePath
    intron_span: tuple[int, int]


@dataclass(frozen=True)
class NonBinaryEvent:
    """Logged terminal UTR or >=3-way internal variation not encoded as a binary site column."""

    event_type: NonBinaryEventType
    genomic_span: tuple[int, int]
    n_variants: int
    description: str


@dataclass(frozen=True)
class GeneTokenization:
    """Two-level hybrid site + whole-isoform tokenization of known Isoform set `Omega_g`."""

    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    isoform_ids: tuple[str, ...]
    sites: tuple[SplicingSiteToken, ...]
    active_site_indices: tuple[int, ...]
    b_binary: np.ndarray
    b_tilde: np.ndarray
    b_tilde_active: np.ndarray
    active_pairs: tuple[tuple[int, int], ...]
    p_tilde: np.ndarray
    design_rank: int
    representation_mode: RepresentationMode
    nonbinary_events: tuple[NonBinaryEvent, ...]
    intervening_exonic_nt: int | None


@dataclass(frozen=True)
class GeneCohortRecord:
    """One usable gene in the 3,552-gene Layer A cohort (`D037`)."""

    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    split: CohortSplit
    m2_split: Literal["tuning", "reporting", "none"]
    is_encoder_train_excluded: bool
    isoform_ids: tuple[str, ...]
    has_unk: bool
    token_names: tuple[str, ...]
    u_transcript_ids: tuple[str, ...]
    token_counts: np.ndarray
    unk_artifact_counts: np.ndarray
    unk_isoform_counts: np.ndarray
    day0_pooled_counts: np.ndarray
    day0_unk_artifact_count: float
    day0_unk_isoform_count: float
    day0_oov_observed_tx_count: int
    targets_masked: bool


@dataclass(frozen=True)
class LayerACohort:
    """Complete 3,552-gene Layer A cohort table with explicit D037 split and masking provenance."""

    sample_ids: tuple[str, ...]
    sample_times: np.ndarray
    sample_replicates: np.ndarray
    genes: tuple[GeneCohortRecord, ...]
    confirmation_targets_masked: bool
    min_sample_reads: int = 20
    min_day0_isoform_share: float = 0.05


def _open_text_maybe_gzip(path: str | Path):
    """Open plain text or gzip-compressed text file for UTF-8 line reading."""
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    return open(p, encoding="utf-8")


def _parse_gff_attributes(attr_str: str) -> dict[str, str]:
    """Parse both GTF (`key "val";`) and GFF3 (`key=val;`) attribute strings."""
    attrs: dict[str, str] = {}
    for part in attr_str.strip().split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" in part and (" " not in part.split("=", 1)[0]):
            key, val = part.split("=", 1)
        else:
            pieces = part.split(None, 1)
            if len(pieces) != 2:
                continue
            key, val = pieces
        attrs[key.strip()] = val.strip().strip('"').strip("'")
    return attrs


def _validate_structures(structures: Sequence[TranscriptStructure]) -> tuple[str, str, Literal["+", "-"]]:
    """Validate transcript collection invariance and exon intervals."""
    if not structures:
        raise ValueError("structures must not be empty.")
    seen_tx: set[str] = set()
    first = structures[0]
    if first.strand not in {"+", "-"}:
        raise ValueError(f"Unsupported strand {first.strand!r} for {first.transcript_id}.")
    for tx in structures:
        if tx.transcript_id in seen_tx:
            raise ValueError(f"Duplicate transcript_id {tx.transcript_id!r} in structures.")
        seen_tx.add(tx.transcript_id)
        if tx.gene_id != first.gene_id or tx.chrom != first.chrom or tx.strand != first.strand:
            raise ValueError(
                f"Inconsistent gene metadata in structures: expected {(first.gene_id, first.chrom, first.strand)}, "
                f"got {(tx.gene_id, tx.chrom, tx.strand)} for {tx.transcript_id}."
            )
        if not tx.exons:
            raise ValueError(f"Transcript {tx.transcript_id!r} has no exons.")
        prev_end = -1
        for start0, end0 in tx.exons:
            if start0 < 0 or start0 >= end0:
                raise ValueError(f"Invalid exon interval {(start0, end0)} in {tx.transcript_id!r}.")
            if prev_end >= 0 and start0 <= prev_end:
                raise ValueError(
                    f"Overlapping or unsorted exon intervals in {tx.transcript_id!r}: prev_end={prev_end}, start0={start0}."
                )
            prev_end = end0
    return first.gene_id, first.chrom, first.strand


def _to_tx_coords(exons: tuple[tuple[int, int], ...], strand: Literal["+", "-"]) -> list[tuple[int, int]]:
    """Convert genomic exons to monotonic 5'->3' transcription coordinates."""
    if strand == "+":
        return list(exons)
    return [(-end0, -start0) for start0, end0 in reversed(exons)]


def _to_genomic(tx_s: int, tx_e: int, strand: Literal["+", "-"]) -> tuple[int, int]:
    """Map transcription-ordered `[tx_s, tx_e)` back to genomic 0-based `[start0, end0)`."""
    return (tx_s, tx_e) if strand == "+" else (-tx_e, -tx_s)


def _donor_pos(tx_d: int, strand: Literal["+", "-"]) -> int:
    """Genomic 0-based coordinate of the last exonic base before donor `tx_d`."""
    return tx_d - 1 if strand == "+" else -tx_d


def _acceptor_pos(tx_a: int, strand: Literal["+", "-"]) -> int:
    """Genomic 0-based coordinate of the first exonic base at acceptor `tx_a`."""
    return tx_a if strand == "+" else -tx_a - 1


def _build_site_token(
    *,
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    site_index: int,
    event_type: BinaryEventType,
    choice_0: SplicingChoicePath,
    choice_1: SplicingChoicePath,
    intron_span: tuple[int, int],
) -> SplicingSiteToken:
    """Construct deterministic `SplicingSiteToken` with canonical `site_id`."""
    site_id = f"{gene_id}:site_{site_index}:{event_type}:{intron_span[0]}-{intron_span[1]}"
    return SplicingSiteToken(
        site_id=site_id,
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        event_type=event_type,
        choice_0=choice_0,
        choice_1=choice_1,
        intron_span=intron_span,
    )


def _make_cassette_site(
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    site_index: int,
    x0: int,
    x1: int,
    exon: tuple[int, int],
) -> SplicingSiteToken:
    """Build `cassette_exon` token for bounding anchors `(D: x0, A: x1)` and exon `(tx_s, tx_e)`."""
    d_pos = _donor_pos(x0, strand)
    a_pos = _acceptor_pos(x1, strand)
    skip_len = int(x1 - x0)
    choice_0 = SplicingChoicePath(
        upstream_donor_pos=d_pos,
        downstream_acceptor_pos=a_pos,
        internal_segment=None,
        upstream_intron_nt=skip_len,
        downstream_intron_nt=skip_len,
    )
    choice_1 = SplicingChoicePath(
        upstream_donor_pos=d_pos,
        downstream_acceptor_pos=a_pos,
        internal_segment=_to_genomic(exon[0], exon[1], strand),
        upstream_intron_nt=int(exon[0] - x0),
        downstream_intron_nt=int(x1 - exon[1]),
    )
    return _build_site_token(
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        site_index=site_index,
        event_type="cassette_exon",
        choice_0=choice_0,
        choice_1=choice_1,
        intron_span=_to_genomic(x0, x1, strand),
    )


def _make_mxe_site(
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    site_index: int,
    x0: int,
    x1: int,
    exon_0: tuple[int, int],
    exon_1: tuple[int, int],
) -> SplicingSiteToken:
    """Build `mutually_exclusive_exons` token (`exon_0` is 5'-proximal, `exon_1` is 3'-proximal)."""
    d_pos = _donor_pos(x0, strand)
    a_pos = _acceptor_pos(x1, strand)
    choice_0 = SplicingChoicePath(
        upstream_donor_pos=d_pos,
        downstream_acceptor_pos=a_pos,
        internal_segment=_to_genomic(exon_0[0], exon_0[1], strand),
        upstream_intron_nt=int(exon_0[0] - x0),
        downstream_intron_nt=int(x1 - exon_0[1]),
    )
    choice_1 = SplicingChoicePath(
        upstream_donor_pos=d_pos,
        downstream_acceptor_pos=a_pos,
        internal_segment=_to_genomic(exon_1[0], exon_1[1], strand),
        upstream_intron_nt=int(exon_1[0] - x0),
        downstream_intron_nt=int(x1 - exon_1[1]),
    )
    return _build_site_token(
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        site_index=site_index,
        event_type="mutually_exclusive_exons",
        choice_0=choice_0,
        choice_1=choice_1,
        intron_span=_to_genomic(x0, x1, strand),
    )


def _make_alt5_site(
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    site_index: int,
    d_short: int,
    d_long: int,
    x_acc: int,
    upstream_intron_0: int,
    upstream_intron_1: int,
) -> SplicingSiteToken:
    """Build `alt_5ss` token (`choice_0` shorter exon, `choice_1` extended exon)."""
    a_pos = _acceptor_pos(x_acc, strand)
    choice_0 = SplicingChoicePath(
        upstream_donor_pos=_donor_pos(d_short, strand),
        downstream_acceptor_pos=a_pos,
        internal_segment=None,
        upstream_intron_nt=int(upstream_intron_0),
        downstream_intron_nt=int(x_acc - d_short),
    )
    choice_1 = SplicingChoicePath(
        upstream_donor_pos=_donor_pos(d_long, strand),
        downstream_acceptor_pos=a_pos,
        internal_segment=_to_genomic(d_short, d_long, strand),
        upstream_intron_nt=int(upstream_intron_1),
        downstream_intron_nt=int(x_acc - d_long),
    )
    return _build_site_token(
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        site_index=site_index,
        event_type="alt_5ss",
        choice_0=choice_0,
        choice_1=choice_1,
        intron_span=_to_genomic(d_short, x_acc, strand),
    )


def _make_alt3_site(
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    site_index: int,
    x_donor: int,
    a_long: int,
    a_short: int,
    downstream_intron_0: int,
    downstream_intron_1: int,
) -> SplicingSiteToken:
    """Build `alt_3ss` token (`choice_0` shorter exon at `a_short`, `choice_1` extended at `a_long`)."""
    d_pos = _donor_pos(x_donor, strand)
    choice_0 = SplicingChoicePath(
        upstream_donor_pos=d_pos,
        downstream_acceptor_pos=_acceptor_pos(a_short, strand),
        internal_segment=None,
        upstream_intron_nt=int(a_short - x_donor),
        downstream_intron_nt=int(downstream_intron_0),
    )
    choice_1 = SplicingChoicePath(
        upstream_donor_pos=d_pos,
        downstream_acceptor_pos=_acceptor_pos(a_long, strand),
        internal_segment=_to_genomic(a_long, a_short, strand),
        upstream_intron_nt=int(a_long - x_donor),
        downstream_intron_nt=int(downstream_intron_1),
    )
    return _build_site_token(
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        site_index=site_index,
        event_type="alt_3ss",
        choice_0=choice_0,
        choice_1=choice_1,
        intron_span=_to_genomic(x_donor, a_short, strand),
    )


def _decompose_gene(
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    structures: Sequence[TranscriptStructure],
) -> tuple[list[SplicingSiteToken], list[list[int]], list[NonBinaryEvent]]:
    """Decompose a gene's exon structures into ordered binary sites and non-binary events."""
    tx_exons = [_to_tx_coords(tx.exons, strand) for tx in structures]
    d_sets = [{ex[j][1] for j in range(len(ex) - 1)} for ex in tx_exons]
    a_sets = [{ex[j][0] for j in range(1, len(ex))} for ex in tx_exons]
    univ_d = set.intersection(*d_sets)
    univ_a = set.intersection(*a_sets)
    anchors = sorted([("A", x) for x in univ_a] + [("D", x) for x in univ_d], key=lambda item: item[1])

    sites: list[SplicingSiteToken] = []
    bit_cols: list[list[int]] = []
    nonbinary: list[NonBinaryEvent] = []

    if not anchors:
        t5_starts = {ex[0][0] for ex in tx_exons}
        if len(t5_starts) > 1:
            span = _to_genomic(min(t5_starts), max(ex[0][1] for ex in tx_exons), strand)
            nonbinary.append(NonBinaryEvent("terminal_5utr", span, len(t5_starts), "Variable 5' TSS without universal anchor."))
        t3_ends = {ex[-1][1] for ex in tx_exons}
        if len(t3_ends) > 1:
            span = _to_genomic(min(ex[-1][0] for ex in tx_exons), max(t3_ends), strand)
            nonbinary.append(NonBinaryEvent("terminal_3utr", span, len(t3_ends), "Variable 3' TTS without universal anchor."))
        if any(len(ex) > 1 for ex in tx_exons):
            span = _to_genomic(min(ex[0][0] for ex in tx_exons), max(ex[-1][1] for ex in tx_exons), strand)
            n_var = len({tuple(ex) for ex in tx_exons})
            if any(len(ex) == 1 for ex in tx_exons):
                nonbinary.append(NonBinaryEvent("intron_retention", span, n_var, "Single-exon isoform spans internal splices."))
            else:
                nonbinary.append(NonBinaryEvent("multiway_internal", span, n_var, "Internal splices lack universal anchor."))
        return sites, bit_cols, nonbinary

    # Prefix before first universal anchor
    first_t, first_x = anchors[0]
    pre_frags = [[e for e in ex if e[1] <= first_x] for ex in tx_exons]
    if first_t == "D":
        if any(ex[0][1] < first_x for ex in tx_exons):
            span = _to_genomic(min(ex[0][0] for ex in tx_exons), first_x, strand)
            if any(len(p) == 1 for p in pre_frags):
                nonbinary.append(NonBinaryEvent("intron_retention", span, len({tuple(p) for p in pre_frags}), "Prefix intron retention."))
            nonbinary.append(NonBinaryEvent("terminal_5utr", span, len({tuple(p) for p in pre_frags}), "Alternative 5' prefix structure."))
        elif len({ex[0][0] for ex in tx_exons}) > 1:
            span = _to_genomic(min(ex[0][0] for ex in tx_exons), first_x, strand)
            nonbinary.append(NonBinaryEvent("terminal_5utr", span, len({ex[0][0] for ex in tx_exons}), "Variable 5' TSS before first anchor."))
    else:  # first_t == "A"
        if all(len(p) == 1 for p in pre_frags):
            if len({p[0][0] for p in pre_frags}) > 1:
                span = _to_genomic(min(p[0][0] for p in pre_frags), first_x, strand)
                nonbinary.append(NonBinaryEvent("terminal_5utr", span, len({p[0][0] for p in pre_frags}), "Variable 5' TSS."))
            donors = sorted({p[0][1] for p in pre_frags})
            max_tss = max(p[0][0] for p in pre_frags)
            if len(donors) == 2 and max_tss < donors[0]:
                sites.append(_make_alt5_site(gene_id, chrom, strand, len(sites), donors[0], donors[1], first_x, 0, 0))
                bit_cols.append([0 if p[0][1] == donors[0] else 1 for p in pre_frags])
            elif len(donors) != 1:
                span = _to_genomic(min(p[0][0] for p in pre_frags), first_x, strand)
                nonbinary.append(NonBinaryEvent("terminal_5utr", span, len(donors), "Prefix 5' donor ambiguity overlaps TSS."))
        else:
            span = _to_genomic(min(ex[0][0] for ex in tx_exons), first_x, strand)
            nonbinary.append(NonBinaryEvent("terminal_5utr", span, len({tuple(p) for p in pre_frags}), "Multi-exon 5' prefix variation."))

    # Internal regions between adjacent universal anchors
    for idx in range(len(anchors) - 1):
        t0, x0 = anchors[idx]
        t1, x1 = anchors[idx + 1]
        span = _to_genomic(x0, x1, strand)
        if t0 == "A" and t1 == "D":
            mids = [tuple(e for e in ex if x0 <= e[0] and e[1] <= x1) for ex in tx_exons]
            if not all(m == ((x0, x1),) for m in mids):
                n_var = len(set(mids))
                if ((x0, x1),) in mids:
                    nonbinary.append(NonBinaryEvent("intron_retention", span, n_var, "Internal constitutive exon split by retained/spliced intron."))
                else:
                    nonbinary.append(NonBinaryEvent("multiway_internal", span, n_var, "Non-constitutive A->D internal region."))
        elif t0 == "D" and t1 == "A":
            paths = [tuple(e for e in ex if x0 < e[0] and e[1] < x1) for ex in tx_exons]
            uniq = sorted(set(paths), key=lambda p: (len(p), p))
            if len(uniq) == 2:
                p0, p1 = uniq
                if p0 == () and len(p1) == 1:
                    sites.append(_make_cassette_site(gene_id, chrom, strand, len(sites), x0, x1, p1[0]))
                    bit_cols.append([0 if p == () else 1 for p in paths])
                elif len(p0) == 1 and len(p1) == 1 and (p0[0][1] < p1[0][0] or p1[0][1] < p0[0][0]):
                    if p0[0][0] > p1[0][0]:
                        p0, p1 = p1, p0
                    sites.append(_make_mxe_site(gene_id, chrom, strand, len(sites), x0, x1, p0[0], p1[0]))
                    bit_cols.append([0 if p == p0 else 1 for p in paths])
                else:
                    nonbinary.append(NonBinaryEvent("multiway_internal", span, len(uniq), "Complex 2-path D->A internal locus."))
            elif len(uniq) > 2:
                nonbinary.append(NonBinaryEvent("multiway_internal", span, len(uniq), f"{len(uniq)}-way D->A internal splicing locus."))
        elif t0 == "A" and t1 == "A":
            mids = [tuple(e for e in ex if x0 <= e[0] and e[1] < x1) for ex in tx_exons]
            if all(len(m) == 1 for m in mids):
                donors = sorted({m[0][1] for m in mids})
                if len(donors) == 2:
                    d_short, d_long = donors
                    up_short = [
                        x0 - ex[j - 1][1]
                        for ex, m in zip(tx_exons, mids, strict=True)
                        if m[0][1] == d_short
                        for j, seg in enumerate(ex)
                        if seg == m[0] and j > 0
                    ]
                    up_long = [
                        x0 - ex[j - 1][1]
                        for ex, m in zip(tx_exons, mids, strict=True)
                        if m[0][1] == d_long
                        for j, seg in enumerate(ex)
                        if seg == m[0] and j > 0
                    ]
                    sites.append(
                        _make_alt5_site(
                            gene_id,
                            chrom,
                            strand,
                            len(sites),
                            d_short,
                            d_long,
                            x1,
                            min(up_short),
                            min(up_long),
                        )
                    )
                    bit_cols.append([0 if m[0][1] == d_short else 1 for m in mids])
                elif len(donors) > 2:
                    nonbinary.append(NonBinaryEvent("multiway_internal", span, len(donors), f"{len(donors)}-way alt_5ss locus."))
            else:
                nonbinary.append(NonBinaryEvent("multiway_internal", span, len(set(mids)), "Complex A->A multi-exon locus."))
        else:  # t0 == "D" and t1 == "D"
            mids = [tuple(e for e in ex if x0 < e[0] and e[1] <= x1) for ex in tx_exons]
            if all(len(m) == 1 for m in mids):
                acceptors = sorted({m[0][0] for m in mids})
                if len(acceptors) == 2:
                    a_long, a_short = acceptors
                    dn_short = [
                        ex[j + 1][0] - x1
                        for ex, m in zip(tx_exons, mids, strict=True)
                        if m[0][0] == a_short
                        for j, seg in enumerate(ex)
                        if seg == m[0] and j + 1 < len(ex)
                    ]
                    dn_long = [
                        ex[j + 1][0] - x1
                        for ex, m in zip(tx_exons, mids, strict=True)
                        if m[0][0] == a_long
                        for j, seg in enumerate(ex)
                        if seg == m[0] and j + 1 < len(ex)
                    ]
                    sites.append(
                        _make_alt3_site(
                            gene_id,
                            chrom,
                            strand,
                            len(sites),
                            x0,
                            a_long,
                            a_short,
                            min(dn_short),
                            min(dn_long),
                        )
                    )
                    bit_cols.append([0 if m[0][0] == a_short else 1 for m in mids])
                elif len(acceptors) > 2:
                    nonbinary.append(NonBinaryEvent("multiway_internal", span, len(acceptors), f"{len(acceptors)}-way alt_3ss locus."))
            else:
                nonbinary.append(NonBinaryEvent("multiway_internal", span, len(set(mids)), "Complex D->D multi-exon locus."))

    # Suffix after last universal anchor
    last_t, last_x = anchors[-1]
    post_frags = [[e for e in ex if e[0] >= last_x] for ex in tx_exons]
    if last_t == "A":
        if any(ex[-1][0] > last_x for ex in tx_exons):
            span = _to_genomic(last_x, max(ex[-1][1] for ex in tx_exons), strand)
            if any(len(p) == 1 for p in post_frags):
                nonbinary.append(NonBinaryEvent("intron_retention", span, len({tuple(p) for p in post_frags}), "Suffix intron retention."))
            nonbinary.append(NonBinaryEvent("terminal_3utr", span, len({tuple(p) for p in post_frags}), "Alternative 3' suffix structure."))
        elif len({ex[-1][1] for ex in tx_exons}) > 1:
            span = _to_genomic(last_x, max(ex[-1][1] for ex in tx_exons), strand)
            nonbinary.append(NonBinaryEvent("terminal_3utr", span, len({ex[-1][1] for ex in tx_exons}), "Variable 3' TTS after last anchor."))
    else:  # last_t == "D"
        if all(len(p) == 1 for p in post_frags):
            if len({p[0][1] for p in post_frags}) > 1:
                span = _to_genomic(last_x, max(p[0][1] for p in post_frags), strand)
                nonbinary.append(NonBinaryEvent("terminal_3utr", span, len({p[0][1] for p in post_frags}), "Variable 3' TTS."))
            acceptors = sorted({p[0][0] for p in post_frags})
            min_tts = min(p[0][1] for p in post_frags)
            if len(acceptors) == 2 and min_tts > acceptors[1]:
                a_long, a_short = acceptors
                sites.append(_make_alt3_site(gene_id, chrom, strand, len(sites), last_x, a_long, a_short, 0, 0))
                bit_cols.append([0 if p[0][0] == a_short else 1 for p in post_frags])
            elif len(acceptors) != 1:
                span = _to_genomic(last_x, max(p[0][1] for p in post_frags), strand)
                nonbinary.append(NonBinaryEvent("terminal_3utr", span, len(acceptors), "Suffix 3' acceptor ambiguity overlaps TTS."))
        else:
            span = _to_genomic(last_x, max(ex[-1][1] for ex in tx_exons), strand)
            nonbinary.append(NonBinaryEvent("terminal_3utr", span, len({tuple(p) for p in post_frags}), "Multi-exon 3' suffix variation."))

    return sites, bit_cols, nonbinary


def _compute_intervening_exonic_nt(
    structures: Sequence[TranscriptStructure],
    sites: Sequence[SplicingSiteToken],
) -> int | None:
    """Compute exact shared internal exonic nt strictly between sites[0] and sites[1] when M_g == 2."""
    if len(sites) != 2:
        return None
    span0 = sites[0].intron_span
    span1 = sites[1].intron_span
    if span0[1] <= span1[0]:
        gap_start, gap_end = span0[1], span1[0]
    elif span1[1] <= span0[0]:
        gap_start, gap_end = span1[1], span0[0]
    else:
        return 0
    internal_exon_sets = [set(tx.exons[1:-1]) for tx in structures]
    if not internal_exon_sets:
        return 0
    shared_internal = set.intersection(*internal_exon_sets)
    return int(sum(e0 - s0 for s0, e0 in shared_internal if gap_start <= s0 and e0 <= gap_end))


def _validate_perm(perm: Sequence[int]) -> list[int]:
    """Validate and convert `perm` into a list forming a bijection on `range(len(perm))`."""
    perm_list = [int(x) for x in perm]
    if not perm_list or set(perm_list) != set(range(len(perm_list))):
        raise ValueError(f"perm must be a permutation of 0..{len(perm_list) - 1}, got {perm!r}.")
    return perm_list


class SplicingTokenizer:
    """Parser and Mode-A projection engine for two-level splicing site + isoform/UNK tokens."""

    def __init__(self, *, rank_tol: float = 1e-10) -> None:
        if rank_tol <= 0.0 or not np.isfinite(rank_tol):
            raise ValueError(f"rank_tol must be finite and positive, got {rank_tol!r}.")
        self.rank_tol = float(rank_tol)

    def tokenize_gene(
        self,
        structures: Sequence[TranscriptStructure],
        *,
        reorder_complete_2x2: bool = False,
    ) -> GeneTokenization:
        """Tokenize one gene's known isoform exon structures into hybrid site/isoform matrices."""
        gene_id, chrom, strand = _validate_structures(structures)
        sites, bit_cols, nonbinary = _decompose_gene(gene_id, chrom, strand, structures)

        k_g = len(structures)
        m_g = len(sites)
        isoform_ids = tuple(tx.transcript_id for tx in structures)
        if m_g == 0:
            b_binary = np.zeros((k_g, 0), dtype=np.int64)
        else:
            b_binary = np.column_stack([np.asarray(col, dtype=np.int64) for col in bit_cols])

        if reorder_complete_2x2 and k_g == 4 and m_g == 2 and set(map(tuple, b_binary.tolist())) == set(CANONICAL_2X2_PATTERNS):
            perm = canonical_2x2_permutation(b_binary)
            idx = list(perm)
            isoform_ids = tuple(isoform_ids[i] for i in idx)
            b_binary = b_binary[idx, :]

        b_tilde = b_binary.astype(np.float64) - 0.5
        active_site_indices, active_pairs, p_tilde, design_rank = compute_active_sites_and_pairs(
            b_binary, rank_tol=self.rank_tol
        )
        b_tilde_active = (
            b_tilde[:, list(active_site_indices)].copy()
            if active_site_indices
            else np.zeros((k_g, 0), dtype=np.float64)
        )

        has_multiway = any(ev.event_type == "multiway_internal" for ev in nonbinary)
        unique_rows = len({tuple(row) for row in b_binary.tolist()})
        representation_mode: RepresentationMode = (
            "site_level"
            if (k_g >= 2 and m_g >= 1 and not has_multiway and unique_rows == k_g)
            else "isoform_level"
        )
        intervening_nt = _compute_intervening_exonic_nt(structures, sites)

        return GeneTokenization(
            gene_id=gene_id,
            chrom=chrom,
            strand=strand,
            isoform_ids=isoform_ids,
            sites=tuple(sites),
            active_site_indices=active_site_indices,
            b_binary=b_binary,
            b_tilde=b_tilde,
            b_tilde_active=b_tilde_active,
            active_pairs=active_pairs,
            p_tilde=p_tilde,
            design_rank=design_rank,
            representation_mode=representation_mode,
            nonbinary_events=tuple(nonbinary),
            intervening_exonic_nt=intervening_nt,
        )

    def swap_site_label(
        self,
        tokenization: GeneTokenization,
        site_index: int,
    ) -> GeneTokenization:
        """Flip `0 <-> 1` choice polarity at `site_index`, negating `b_tilde` column exactly."""
        n_sites = len(tokenization.sites)
        if site_index < 0 or site_index >= n_sites:
            raise IndexError(f"site_index {site_index} out of range for {n_sites} sites.")

        new_sites = list(tokenization.sites)
        old_site = new_sites[site_index]
        new_sites[site_index] = SplicingSiteToken(
            site_id=old_site.site_id,
            gene_id=old_site.gene_id,
            chrom=old_site.chrom,
            strand=old_site.strand,
            event_type=old_site.event_type,
            choice_0=old_site.choice_1,
            choice_1=old_site.choice_0,
            intron_span=old_site.intron_span,
        )

        new_b_binary = tokenization.b_binary.copy()
        new_b_binary[:, site_index] = 1 - new_b_binary[:, site_index]

        new_b_tilde = tokenization.b_tilde.copy()
        new_b_tilde[:, site_index] = -new_b_tilde[:, site_index]

        if tokenization.active_site_indices:
            new_b_tilde_active = new_b_tilde[:, list(tokenization.active_site_indices)].copy()
        else:
            new_b_tilde_active = np.zeros((len(tokenization.isoform_ids), 0), dtype=np.float64)

        new_p_tilde = tokenization.p_tilde.copy()
        for col_idx, (m_a, m_b) in enumerate(tokenization.active_pairs):
            if m_a == site_index or m_b == site_index:
                new_p_tilde[:, col_idx] = -new_p_tilde[:, col_idx]

        return GeneTokenization(
            gene_id=tokenization.gene_id,
            chrom=tokenization.chrom,
            strand=tokenization.strand,
            isoform_ids=tokenization.isoform_ids,
            sites=tuple(new_sites),
            active_site_indices=tokenization.active_site_indices,
            b_binary=new_b_binary,
            b_tilde=new_b_tilde,
            b_tilde_active=new_b_tilde_active,
            active_pairs=tokenization.active_pairs,
            p_tilde=new_p_tilde,
            design_rank=tokenization.design_rank,
            representation_mode=tokenization.representation_mode,
            nonbinary_events=tokenization.nonbinary_events,
            intervening_exonic_nt=tokenization.intervening_exonic_nt,
        )

    def project_read_tokens_mode_a(
        self,
        observed_site_logliks: Mapping[str, tuple[float, float]],
        tokenization: GeneTokenization,
        *,
        span_loglik: np.ndarray | None = None,
        mode: Literal["A", "B"] = "A",
    ) -> np.ndarray:
        """Project per-site read log-likelihoods onto `Omega_g` via Mode A marginalization."""
        if mode == "B":
            raise NotImplementedError("Mode B open-site graph expansion is deferred per D034")
        if mode != "A":
            raise ValueError(f"Invalid projection mode {mode!r}; expected 'A' or 'B'.")

        k_g = len(tokenization.isoform_ids)
        log_a = np.zeros((k_g,), dtype=np.float64)
        if span_loglik is not None:
            span = np.asarray(span_loglik, dtype=np.float64)
            if span.shape != (k_g,) or not np.isfinite(span).all():
                raise ValueError(f"span_loglik must have finite shape {(k_g,)}, got shape={span.shape}.")
            log_a += span

        site_to_col = {site.site_id: idx for idx, site in enumerate(tokenization.sites)}
        for site_id, pair in observed_site_logliks.items():
            if len(pair) != 2:
                raise ValueError(f"Log-likelihood entry for {site_id!r} must have length 2, got {len(pair)}.")
            lp_zero = float(pair[0])
            lp_one = float(pair[1])
            if not (np.isfinite(lp_zero) and np.isfinite(lp_one)):
                raise ValueError(f"Non-finite site log-likelihoods for {site_id!r}: {pair!r}.")
            col_idx = site_to_col.get(site_id)
            if col_idx is not None:
                b_col = tokenization.b_binary[:, col_idx]
                log_a += np.where(b_col == 0, lp_zero, lp_one)

        return log_a


def parse_gff_structures(
    gff_path: str | Path,
    *,
    target_genes: set[str] | None = None,
    target_transcripts: set[str] | None = None,
) -> dict[str, TranscriptStructure]:
    """Parse GFF/GTF exon annotations into 0-based half-open `TranscriptStructure` records."""
    exons_by_tx: dict[str, list[tuple[int, int]]] = defaultdict(list)
    meta_by_tx: dict[str, tuple[str, str, Literal["+", "-"]]] = {}

    with _open_text_maybe_gzip(gff_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9 or cols[2] != "exon":
                continue
            attrs = _parse_gff_attributes(cols[8])
            tx_id = attrs.get("transcript_id") or attrs.get("Parent")
            if not tx_id:
                continue
            if target_transcripts is not None and tx_id not in target_transcripts:
                continue
            gene_id = attrs.get("gene_id", "")
            if target_genes is not None and gene_id not in target_genes:
                continue
            strand_raw = cols[6]
            if strand_raw not in {"+", "-"}:
                raise ValueError(f"Unsupported strand {strand_raw!r} on exon line for {tx_id!r}.")
            strand: Literal["+", "-"] = "+" if strand_raw == "+" else "-"
            start0 = int(cols[3]) - 1
            end0 = int(cols[4])
            if start0 < 0 or start0 >= end0:
                raise ValueError(f"Invalid GFF exon coordinates {cols[3]}..{cols[4]} for {tx_id!r}.")
            exons_by_tx[tx_id].append((start0, end0))
            meta_by_tx[tx_id] = (gene_id, cols[0], strand)

    out: dict[str, TranscriptStructure] = {}
    for tx_id, ex_list in exons_by_tx.items():
        gene_id, chrom, strand = meta_by_tx[tx_id]
        out[tx_id] = TranscriptStructure(
            transcript_id=tx_id,
            gene_id=gene_id,
            chrom=chrom,
            strand=strand,
            exons=tuple(sorted(ex_list)),
        )
    return out


def compute_active_sites_and_pairs(
    b_binary: np.ndarray,
    *,
    rank_tol: float = 1e-10,
) -> tuple[tuple[int, ...], tuple[tuple[int, int], ...], np.ndarray, int]:
    """Select full-column-rank main-effect sites and complete `2x2` active interaction pairs."""
    arr = np.asarray(b_binary, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] < 1:
        raise ValueError(f"b_binary must have shape (K_g >= 1, M_g), got {arr.shape}.")
    if arr.size > 0 and not np.isin(arr, [0, 1]).all():
        raise ValueError("b_binary entries must be in {0, 1}.")

    k_g, m_g = arr.shape
    b_tilde = arr.astype(np.float64) - 0.5
    design = np.ones((k_g, 1), dtype=np.float64)
    rank = int(np.linalg.matrix_rank(design, tol=rank_tol))

    active_sites: list[int] = []
    for m in range(m_g):
        candidate = np.column_stack([design, b_tilde[:, m]])
        new_rank = int(np.linalg.matrix_rank(candidate, tol=rank_tol))
        if new_rank == rank + 1:
            design = candidate
            rank = new_rank
            active_sites.append(m)

    active_pairs: list[tuple[int, int]] = []
    pair_cols: list[np.ndarray] = []
    full_2x2 = set(CANONICAL_2X2_PATTERNS)
    for i, m_a in enumerate(active_sites):
        for m_b in active_sites[i + 1 :]:
            patterns = {(int(arr[k, m_a]), int(arr[k, m_b])) for k in range(k_g)}
            if patterns != full_2x2:
                continue
            p_col = b_tilde[:, m_a] * b_tilde[:, m_b]
            candidate = np.column_stack([design, p_col])
            new_rank = int(np.linalg.matrix_rank(candidate, tol=rank_tol))
            if new_rank == rank + 1:
                design = candidate
                rank = new_rank
                active_pairs.append((m_a, m_b))
                pair_cols.append(p_col)

    p_tilde = (
        np.column_stack(pair_cols).astype(np.float64)
        if pair_cols
        else np.zeros((k_g, 0), dtype=np.float64)
    )
    return tuple(active_sites), tuple(active_pairs), p_tilde, rank


def canonical_2x2_permutation(b_binary: np.ndarray) -> tuple[int, int, int, int]:
    """Return index permutation mapping catalog order `(0..3)` to canonical `(00, 10, 01, 11)`."""
    arr = np.asarray(b_binary, dtype=np.int64)
    if arr.shape != (4, 2):
        raise ValueError(f"canonical_2x2_permutation requires shape (4, 2), got {arr.shape}.")
    row_map: dict[tuple[int, int], int] = {}
    for idx in range(4):
        key = (int(arr[idx, 0]), int(arr[idx, 1]))
        if key not in CANONICAL_2X2_PATTERNS or key in row_map:
            raise ValueError(f"b_binary rows must be a bijection onto {CANONICAL_2X2_PATTERNS}, got {arr.tolist()}.")
        row_map[key] = idx
    return (
        row_map[(0, 0)],
        row_map[(1, 0)],
        row_map[(0, 1)],
        row_map[(1, 1)],
    )


def reorder_read_likelihoods(
    record: ReadLikelihoods,
    perm: Sequence[int],
    *,
    keep_trailing_unk: bool = True,
) -> ReadLikelihoods:
    """Return a copy of `record` with known-isoform columns reordered by `perm`."""
    perm_list = _validate_perm(perm)
    k_perm = len(perm_list)
    n_cols = record.a.shape[1]
    if n_cols == k_perm:
        col_idx = perm_list
    elif keep_trailing_unk and n_cols == k_perm + 1:
        col_idx = [*perm_list, k_perm]
    else:
        raise ValueError(
            f"Incompatible ReadLikelihoods column count {n_cols} for perm length {k_perm} "
            f"(keep_trailing_unk={keep_trailing_unk})."
        )
    a_reordered = sp.csr_array(record.a[:, col_idx].astype(np.float64, copy=True))
    return ReadLikelihoods(
        gene_id=record.gene_id,
        sample_id=record.sample_id,
        time=record.time,
        replicate=record.replicate,
        a=a_reordered,
    )


def reorder_isoform_array(
    arr: np.ndarray,
    perm: Sequence[int],
    *,
    axis: int = -1,
    keep_trailing_unk: bool = True,
) -> np.ndarray:
    """Reorder known-isoform entries along `axis` by `perm`, preserving optional trailing UNK."""
    arr_np = np.asarray(arr)
    perm_list = _validate_perm(perm)
    k_perm = len(perm_list)
    norm_axis = axis if axis >= 0 else arr_np.ndim + axis
    if norm_axis < 0 or norm_axis >= arr_np.ndim:
        raise ValueError(f"axis {axis} out of range for array with ndim={arr_np.ndim}.")
    dim = arr_np.shape[norm_axis]
    if dim == k_perm:
        col_idx = perm_list
    elif keep_trailing_unk and dim == k_perm + 1:
        col_idx = [*perm_list, k_perm]
    else:
        raise ValueError(
            f"Incompatible array axis size {dim} for perm length {k_perm} "
            f"(keep_trailing_unk={keep_trailing_unk})."
        )
    return np.take(arr_np, col_idx, axis=norm_axis).copy()


def centered_adapter_2x2() -> tuple[np.ndarray, np.ndarray]:
    """Return exact `3x3` dyadic reference-anchored logit adapter `(L_tilde, L_tilde_inv)`."""
    l_tilde = np.array(
        [
            [-1.0, -1.0, 0.0],
            [0.0, -1.0, -0.5],
            [-1.0, 0.0, -0.5],
        ],
        dtype=np.float64,
    )
    l_tilde_inv = np.array(
        [
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [1.0, -1.0, -1.0],
        ],
        dtype=np.float64,
    )
    return l_tilde, l_tilde_inv


def _apply_adapter_2x2(values: np.ndarray | torch.Tensor, mat_np: np.ndarray, name: str) -> np.ndarray | torch.Tensor:
    """Apply `(3, 3)` linear map across last axis preserving numpy float64 or torch Tensor metadata."""
    if isinstance(values, torch.Tensor):
        if values.ndim < 1 or values.shape[-1] != 3:
            raise ValueError(f"{name} last dimension must be 3, got shape {tuple(values.shape)}.")
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values.")
        mat_t = torch.as_tensor(mat_np, dtype=values.dtype, device=values.device)
        return torch.matmul(values, mat_t.T)

    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim < 1 or arr.shape[-1] != 3:
        raise ValueError(f"{name} last dimension must be 3, got shape {arr.shape}.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} contains non-finite values.")
    return (arr @ mat_np.T).astype(np.float64, copy=False)


def phi_to_reference_logits_2x2(
    phi: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Map centered `(h_tilde_1, h_tilde_2, J)` parameters to reference-anchored logits `z`."""
    l_tilde, _ = centered_adapter_2x2()
    return _apply_adapter_2x2(phi, l_tilde, "phi")


def reference_logits_to_phi_2x2(
    z: np.ndarray | torch.Tensor,
) -> np.ndarray | torch.Tensor:
    """Map reference-anchored logits `(z_00, z_10, z_01)` (`z_11 = 0`) back to `phi_tilde`."""
    _, l_tilde_inv = centered_adapter_2x2()
    return _apply_adapter_2x2(z, l_tilde_inv, "z")


def build_reference_adapter(
    b_tilde_active: np.ndarray,
    p_tilde: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build reference-anchored logit adapter and pseudoinverse for `(K_g, M_act, P_act)`."""
    b = np.asarray(b_tilde_active, dtype=np.float64)
    p = np.asarray(p_tilde, dtype=np.float64)
    if b.ndim != 2 or p.ndim != 2 or b.shape[0] != p.shape[0] or b.shape[0] < 1:
        raise ValueError(f"Incompatible shapes for adapter: b_tilde_active={b.shape}, p_tilde={p.shape}.")
    x = np.hstack([b, p])
    k_g = x.shape[0]
    if k_g == 1:
        l_mat = np.zeros((0, x.shape[1]), dtype=np.float64)
    else:
        l_mat = (x[:-1, :] - x[-1:, :]).astype(np.float64)
    l_pinv = np.linalg.pinv(l_mat).astype(np.float64, copy=False)
    return l_mat, l_pinv


def is_confirmation_gene(chrom: str, m2_split: str = "none") -> bool:
    """Return `True` iff gene belongs to D037 confirmation split (`chr8,9,18` or M02 reporting)."""
    return chrom in CONFIRMATION_CHROMS or m2_split == "reporting"


def _read_m2_shortlist(path: str | Path) -> dict[str, Literal["tuning", "reporting"]]:
    """Read `reports/m2-shortlist.tsv` gene -> split mapping."""
    out: dict[str, Literal["tuning", "reporting"]] = {}
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            split = row["split"]
            if split == "tuning":
                out[row["gene_id"]] = "tuning"
            elif split == "reporting":
                out[row["gene_id"]] = "reporting"
            else:
                raise ValueError(f"Unexpected m2-shortlist split {split!r} for {row.get('gene_id')!r}.")
    return out


def _read_gff_tx_chrom_strand(gff_path: str | Path) -> dict[str, tuple[str, str, Literal["+", "-"]]]:
    """Read `(gene_id, chrom, strand)` per transcript from GFF/GTF exon or transcript records."""
    tx_meta: dict[str, tuple[str, str, Literal["+", "-"]]] = {}
    with _open_text_maybe_gzip(gff_path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            attrs = _parse_gff_attributes(cols[8])
            tx_id = attrs.get("transcript_id") or attrs.get("Parent")
            if not tx_id or tx_id in tx_meta:
                continue
            strand_raw = cols[6]
            if strand_raw not in {"+", "-"}:
                continue
            strand: Literal["+", "-"] = "+" if strand_raw == "+" else "-"
            tx_meta[tx_id] = (attrs.get("gene_id", ""), cols[0], strand)
    return tx_meta


def build_layer_a_cohort(
    *,
    counts_path: str | Path,
    classification_path: str | Path,
    tx2gene_path: str | Path,
    gff_path: str | Path,
    m2_shortlist_path: str | Path,
    min_sample_reads: int = 20,
    min_day0_isoform_share: float = 0.05,
    mask_confirmation_targets: bool = True,
) -> LayerACohort:
    """Construct the 3,552-gene Layer A cohort with D037 split and Artifact/Isoform UNK counts."""
    gene_to_txs: dict[str, list[str]] = defaultdict(list)
    tx_to_gene: dict[str, str] = {}
    with open(tx2gene_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            tx = row["transcript_id"]
            gid = row["gene_id"]
            tx_to_gene[tx] = gid
            gene_to_txs[gid].append(tx)

    cls_filter: dict[str, str] = {}
    with _open_text_maybe_gzip(classification_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            cls_filter[row["isoform"]] = row["filter_result"]
    missing_cls = set(tx_to_gene) - set(cls_filter)
    if missing_cls:
        raise ValueError(f"{len(missing_cls)} transcripts in tx2gene lack classification rows (e.g. {next(iter(missing_cls))!r}).")

    gff_meta = _read_gff_tx_chrom_strand(gff_path)
    missing_gff = set(tx_to_gene) - set(gff_meta)
    if missing_gff:
        raise ValueError(f"{len(missing_gff)} transcripts in tx2gene lack GFF chrom/strand (e.g. {next(iter(missing_gff))!r}).")

    counts_by_tx: dict[str, np.ndarray] = {}
    with _open_text_maybe_gzip(counts_path) as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        expected_header = ["transcript_id", *SAMPLE_COLUMNS_GSE245324]
        if header != expected_header:
            raise ValueError(f"Expected counts header {expected_header!r}, got {header!r}.")
        for row in reader:
            vals = np.array([float(x) for x in row[1:]], dtype=np.float64)
            if not np.isfinite(vals).all() or (vals < 0.0).any():
                raise ValueError(f"Invalid negative or non-finite counts for transcript {row[0]!r}.")
            counts_by_tx[row[0]] = vals

    m2_map = _read_m2_shortlist(m2_shortlist_path)
    zero_vec = np.zeros((9,), dtype=np.float64)
    records: list[GeneCohortRecord] = []

    for gene_id in sorted(gene_to_txs):
        txs = sorted(gene_to_txs[gene_id])
        mat = np.vstack([counts_by_tx.get(tx, zero_vec) for tx in txs])  # (T_g, 9)
        gene_totals = mat.sum(axis=0)
        if float(gene_totals.min()) < float(min_sample_reads):
            continue
        day0_total = float(gene_totals[:3].sum())
        if day0_total <= 0.0:
            continue

        day0_tx_sums = mat[:, :3].sum(axis=1)
        omega_list: list[str] = []
        omega_idx: list[int] = []
        u_list: list[str] = []
        u_idx: list[int] = []
        for idx, tx in enumerate(txs):
            if cls_filter[tx] == "Isoform" and (float(day0_tx_sums[idx]) / day0_total) >= min_day0_isoform_share:
                omega_list.append(tx)
                omega_idx.append(idx)
            else:
                u_list.append(tx)
                u_idx.append(idx)

        if not omega_list:
            continue
        has_unk = any(tx in counts_by_tx for tx in u_list)
        c_g = len(omega_list) + (1 if has_unk else 0)
        if c_g < 2:
            continue

        _, chrom, strand = gff_meta[omega_list[0]]
        m2_split: Literal["tuning", "reporting", "none"] = m2_map.get(gene_id, "none")
        confirm = is_confirmation_gene(chrom, m2_split)
        split: CohortSplit = "confirmation" if confirm else "development"
        excluded = confirm or (gene_id in LAYER_B_CASE_STUDY_GENES)
        targets_masked = bool(mask_confirmation_targets and confirm)

        cols: list[np.ndarray] = [mat[omega_idx, :].T]  # (9, K_g)
        unk_artifact = np.zeros((9,), dtype=np.float64)
        unk_isoform = np.zeros((9,), dtype=np.float64)
        day0_oov_observed = 0

        if has_unk:
            art_mask = np.array([cls_filter[tx] == "Artifact" for tx in u_list], dtype=bool)
            u_mat = mat[u_idx, :]  # (|U_g|, 9)
            if art_mask.any():
                unk_artifact = u_mat[art_mask, :].sum(axis=0)
            if (~art_mask).any():
                unk_isoform = u_mat[~art_mask, :].sum(axis=0)
            unk_col = (unk_artifact + unk_isoform).reshape(9, 1)
            cols.append(unk_col)
            day0_oov_observed = int((u_mat[:, :3].sum(axis=1) > 0.0).sum())

        token_counts = np.hstack(cols).astype(np.float64, copy=False)
        day0_pooled = token_counts[:3, :].sum(axis=0).astype(np.float64, copy=False)
        day0_unk_art = float(unk_artifact[:3].sum())
        day0_unk_iso = float(unk_isoform[:3].sum())

        if targets_masked:
            token_counts = token_counts.copy()
            token_counts[3:9, :] = np.nan
            unk_artifact = unk_artifact.copy()
            unk_artifact[3:9] = np.nan
            unk_isoform = unk_isoform.copy()
            unk_isoform[3:9] = np.nan

        token_names = tuple(omega_list) + (("UNK",) if has_unk else ())
        records.append(
            GeneCohortRecord(
                gene_id=gene_id,
                chrom=chrom,
                strand=strand,
                split=split,
                m2_split=m2_split,
                is_encoder_train_excluded=excluded,
                isoform_ids=tuple(omega_list),
                has_unk=has_unk,
                token_names=token_names,
                u_transcript_ids=tuple(u_list),
                token_counts=token_counts,
                unk_artifact_counts=unk_artifact,
                unk_isoform_counts=unk_isoform,
                day0_pooled_counts=day0_pooled,
                day0_unk_artifact_count=day0_unk_art,
                day0_unk_isoform_count=day0_unk_iso,
                day0_oov_observed_tx_count=day0_oov_observed,
                targets_masked=targets_masked,
            )
        )

    return LayerACohort(
        sample_ids=SAMPLE_COLUMNS_GSE245324,
        sample_times=np.asarray(SAMPLE_TIMES_GSE245324, dtype=np.float64),
        sample_replicates=np.asarray(SAMPLE_REPLICATES_GSE245324, dtype=np.int64),
        genes=tuple(records),
        confirmation_targets_masked=bool(mask_confirmation_targets),
        min_sample_reads=int(min_sample_reads),
        min_day0_isoform_share=float(min_day0_isoform_share),
    )


def _pack_str_csr(groups: Sequence[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray]:
    """Pack ragged tuples of strings into pickle-free `(indptr, flat_unicode)` arrays."""
    indptr = np.zeros((len(groups) + 1,), dtype=np.int64)
    flat_items: list[str] = []
    pos = 0
    for idx, grp in enumerate(groups):
        flat_items.extend(grp)
        pos += len(grp)
        indptr[idx + 1] = pos
    flat_arr = np.asarray(flat_items, dtype=str) if flat_items else np.array([], dtype="U1")
    return indptr, flat_arr


def _unpack_str_csr(indptr: np.ndarray, flat_arr: np.ndarray) -> list[tuple[str, ...]]:
    """Unpack CSR string arrays back into Python string tuples."""
    out: list[tuple[str, ...]] = []
    for i in range(len(indptr) - 1):
        s, e = int(indptr[i]), int(indptr[i + 1])
        out.append(tuple(str(x) for x in flat_arr[s:e]))
    return out


def save_layer_a_cohort(path: str | Path, cohort: LayerACohort) -> None:
    """Serialize `LayerACohort` losslessly to a pickle-free compressed `.npz` archive."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    genes = cohort.genes
    n_genes = len(genes)

    iso_indptr, iso_flat = _pack_str_csr([g.isoform_ids for g in genes])
    tok_indptr, tok_flat = _pack_str_csr([g.token_names for g in genes])
    utx_indptr, utx_flat = _pack_str_csr([g.u_transcript_ids for g in genes])

    cg_indptr = np.zeros((n_genes + 1,), dtype=np.int64)
    for idx, g in enumerate(genes):
        cg_indptr[idx + 1] = cg_indptr[idx] + len(g.token_names)

    if n_genes > 0:
        token_counts_flat = np.hstack([g.token_counts for g in genes]).astype(np.float64, copy=False)
        day0_pooled_flat = np.concatenate([g.day0_pooled_counts for g in genes]).astype(np.float64, copy=False)
        unk_art_mat = np.vstack([g.unk_artifact_counts for g in genes]).astype(np.float64, copy=False)
        unk_iso_mat = np.vstack([g.unk_isoform_counts for g in genes]).astype(np.float64, copy=False)
    else:
        token_counts_flat = np.zeros((9, 0), dtype=np.float64)
        day0_pooled_flat = np.zeros((0,), dtype=np.float64)
        unk_art_mat = np.zeros((0, 9), dtype=np.float64)
        unk_iso_mat = np.zeros((0, 9), dtype=np.float64)

    def _str_vec(vals: list[str]) -> np.ndarray:
        return np.asarray(vals, dtype=str) if vals else np.array([], dtype="U1")

    np.savez_compressed(
        out_path,
        sample_ids=np.asarray(cohort.sample_ids, dtype=str),
        sample_times=np.asarray(cohort.sample_times, dtype=np.float64),
        sample_replicates=np.asarray(cohort.sample_replicates, dtype=np.int64),
        confirmation_targets_masked=np.array(cohort.confirmation_targets_masked, dtype=np.bool_),
        min_sample_reads=np.array(cohort.min_sample_reads, dtype=np.int64),
        min_day0_isoform_share=np.array(cohort.min_day0_isoform_share, dtype=np.float64),
        gene_id=_str_vec([g.gene_id for g in genes]),
        chrom=_str_vec([g.chrom for g in genes]),
        strand=_str_vec([g.strand for g in genes]),
        split=_str_vec([g.split for g in genes]),
        m2_split=_str_vec([g.m2_split for g in genes]),
        is_encoder_train_excluded=np.asarray([g.is_encoder_train_excluded for g in genes], dtype=np.bool_),
        has_unk=np.asarray([g.has_unk for g in genes], dtype=np.bool_),
        targets_masked=np.asarray([g.targets_masked for g in genes], dtype=np.bool_),
        day0_unk_artifact_count=np.asarray([g.day0_unk_artifact_count for g in genes], dtype=np.float64),
        day0_unk_isoform_count=np.asarray([g.day0_unk_isoform_count for g in genes], dtype=np.float64),
        day0_oov_observed_tx_count=np.asarray([g.day0_oov_observed_tx_count for g in genes], dtype=np.int64),
        unk_artifact_counts=unk_art_mat,
        unk_isoform_counts=unk_iso_mat,
        isoform_ids_indptr=iso_indptr,
        isoform_ids_flat=iso_flat,
        token_names_indptr=tok_indptr,
        token_names_flat=tok_flat,
        u_tx_indptr=utx_indptr,
        u_tx_flat=utx_flat,
        cg_indptr=cg_indptr,
        token_counts_flat=token_counts_flat,
        day0_pooled_counts_flat=day0_pooled_flat,
    )


def load_layer_a_cohort(path: str | Path) -> LayerACohort:
    """Load `LayerACohort` from a pickle-free `.npz` archive (`allow_pickle=False`)."""
    with np.load(Path(path), allow_pickle=False) as data:
        iso_groups = _unpack_str_csr(data["isoform_ids_indptr"], data["isoform_ids_flat"])
        tok_groups = _unpack_str_csr(data["token_names_indptr"], data["token_names_flat"])
        utx_groups = _unpack_str_csr(data["u_tx_indptr"], data["u_tx_flat"])

        gene_ids = data["gene_id"]
        chroms = data["chrom"]
        strands = data["strand"]
        splits = data["split"]
        m2_splits = data["m2_split"]
        excluded = data["is_encoder_train_excluded"]
        has_unks = data["has_unk"]
        targets_masked = data["targets_masked"]
        day0_art = data["day0_unk_artifact_count"]
        day0_iso = data["day0_unk_isoform_count"]
        day0_oov = data["day0_oov_observed_tx_count"]
        unk_art = data["unk_artifact_counts"]
        unk_iso = data["unk_isoform_counts"]
        cg_indptr = data["cg_indptr"]
        token_counts_flat = data["token_counts_flat"]
        day0_pooled_flat = data["day0_pooled_counts_flat"]

        records: list[GeneCohortRecord] = []
        for idx in range(len(gene_ids)):
            c_start, c_end = int(cg_indptr[idx]), int(cg_indptr[idx + 1])
            strand_str: Literal["+", "-"] = "+" if str(strands[idx]) == "+" else "-"
            split_str: CohortSplit = "confirmation" if str(splits[idx]) == "confirmation" else "development"
            m2_raw = str(m2_splits[idx])
            m2_str: Literal["tuning", "reporting", "none"] = (
                "tuning" if m2_raw == "tuning" else ("reporting" if m2_raw == "reporting" else "none")
            )
            records.append(
                GeneCohortRecord(
                    gene_id=str(gene_ids[idx]),
                    chrom=str(chroms[idx]),
                    strand=strand_str,
                    split=split_str,
                    m2_split=m2_str,
                    is_encoder_train_excluded=bool(excluded[idx]),
                    isoform_ids=iso_groups[idx],
                    has_unk=bool(has_unks[idx]),
                    token_names=tok_groups[idx],
                    u_transcript_ids=utx_groups[idx],
                    token_counts=np.array(token_counts_flat[:, c_start:c_end], dtype=np.float64, copy=True),
                    unk_artifact_counts=np.array(unk_art[idx, :], dtype=np.float64, copy=True),
                    unk_isoform_counts=np.array(unk_iso[idx, :], dtype=np.float64, copy=True),
                    day0_pooled_counts=np.array(day0_pooled_flat[c_start:c_end], dtype=np.float64, copy=True),
                    day0_unk_artifact_count=float(day0_art[idx]),
                    day0_unk_isoform_count=float(day0_iso[idx]),
                    day0_oov_observed_tx_count=int(day0_oov[idx]),
                    targets_masked=bool(targets_masked[idx]),
                )
            )

        return LayerACohort(
            sample_ids=tuple(str(x) for x in data["sample_ids"]),
            sample_times=np.array(data["sample_times"], dtype=np.float64, copy=True),
            sample_replicates=np.array(data["sample_replicates"], dtype=np.int64, copy=True),
            genes=tuple(records),
            confirmation_targets_masked=bool(data["confirmation_targets_masked"]),
            min_sample_reads=int(data["min_sample_reads"]),
            min_day0_isoform_share=float(data["min_day0_isoform_share"]),
        )


def _count_bridging_reads(
    tok: GeneTokenization,
    gene_records: Sequence[ReadLikelihoods],
) -> tuple[int, int]:
    """Count total simulated reads and bridging reads distinguishing both site 0 and site 1."""
    total_reads = sum(rec.n_reads for rec in gene_records)
    if len(tok.sites) < 2 or len(tok.isoform_ids) < 2:
        return int(total_reads), 0

    b_mat = tok.b_binary
    k_g = len(tok.isoform_ids)
    pairs_m0: list[tuple[int, int]] = []
    pairs_m1: list[tuple[int, int]] = []
    for k0 in range(k_g):
        for k1 in range(k0 + 1, k_g):
            if b_mat[k0, 0] != b_mat[k1, 0] and np.array_equal(b_mat[k0, 1:], b_mat[k1, 1:]):
                pairs_m0.append((k0, k1))
            if b_mat[k0, 1] != b_mat[k1, 1] and np.array_equal(np.delete(b_mat[k0], 1), np.delete(b_mat[k1], 1)):
                pairs_m1.append((k0, k1))

    if not pairs_m0 or not pairs_m1:
        return int(total_reads), 0

    bridging = 0
    for rec in gene_records:
        dense = rec.a[:, :k_g].toarray()
        d0 = np.zeros((rec.n_reads,), dtype=bool)
        for k0, k1 in pairs_m0:
            d0 |= ~np.isclose(dense[:, k0], dense[:, k1], rtol=1e-9, atol=1e-12)
        d1 = np.zeros((rec.n_reads,), dtype=bool)
        for k0, k1 in pairs_m1:
            d1 |= ~np.isclose(dense[:, k0], dense[:, k1], rtol=1e-9, atol=1e-12)
        bridging += int((d0 & d1).sum())
    return int(total_reads), bridging


def build_m6_site_feasibility_table(
    *,
    m6_gene_set_path: str | Path,
    gff_path: str | Path,
    m2_shortlist_path: str | Path,
    asrk_npz_path: str | Path | None = None,
) -> list[dict[str, object]]:
    """Audit splicing-site tokenization, design rank, and bridging reads on the 200 M06 genes."""
    with open(m6_gene_set_path, newline="", encoding="utf-8") as fh:
        m6_rows = list(csv.DictReader(fh, delimiter="\t"))

    target_txs: set[str] = set()
    gene_txs: list[tuple[dict[str, str], list[str]]] = []
    for row in m6_rows:
        txs = [tx.strip() for tx in row["isoform_ids"].split(",") if tx.strip()]
        target_txs.update(txs)
        gene_txs.append((row, txs))

    structures_by_tx = parse_gff_structures(gff_path, target_transcripts=target_txs)
    m2_map = _read_m2_shortlist(m2_shortlist_path)

    asrk_by_gene: dict[str, list[ReadLikelihoods]] = defaultdict(list)
    if asrk_npz_path is not None:
        from read2iso.likelihoods import load_dataset

        asrk_records, _ = load_dataset(asrk_npz_path)
        for rec in asrk_records:
            asrk_by_gene[rec.gene_id].append(rec)

    known_gene_names = {
        HNRNPD_GENE_ID: "HNRNPD",
        ACTN4_GENE_ID: "ACTN4",
    }
    tokenizer = SplicingTokenizer()
    table: list[dict[str, object]] = []

    for row, txs in gene_txs:
        gene_id = row["gene_id"]
        gene_structs = [structures_by_tx[tx] for tx in txs]
        tok = tokenizer.tokenize_gene(gene_structs)
        m2_split = m2_map.get(gene_id, "none")
        split: CohortSplit = "confirmation" if is_confirmation_gene(tok.chrom, m2_split) else "development"
        is_complete = bool(
            len(tok.isoform_ids) == 4
            and len(tok.sites) == 2
            and set(map(tuple, tok.b_binary.tolist())) == set(CANONICAL_2X2_PATTERNS)
        )
        perm_str = ",".join(map(str, canonical_2x2_permutation(tok.b_binary))) if is_complete else "NA"

        if asrk_npz_path is not None:
            sim_total, sim_bridging = _count_bridging_reads(tok, asrk_by_gene.get(gene_id, ()))
        else:
            sim_total, sim_bridging = "NA", "NA"

        table.append(
            {
                "gene_id": gene_id,
                "gene_name": known_gene_names.get(gene_id, gene_id),
                "chrom": tok.chrom,
                "strand": tok.strand,
                "split": split,
                "m2_split": m2_split,
                "k_isoforms": len(tok.isoform_ids),
                "m_sites": len(tok.sites),
                "m_active_sites": len(tok.active_site_indices),
                "p_active_pairs": len(tok.active_pairs),
                "design_rank": tok.design_rank,
                "representation_mode": tok.representation_mode,
                "event_types": ";".join(site.event_type for site in tok.sites) if tok.sites else "none",
                "nonbinary_event_types": (
                    ";".join(sorted({ev.event_type for ev in tok.nonbinary_events})) if tok.nonbinary_events else "none"
                ),
                "is_complete_2x2": is_complete,
                "canonical_perm": perm_str,
                "intervening_exonic_nt": tok.intervening_exonic_nt if tok.intervening_exonic_nt is not None else "NA",
                "sim_total_reads": sim_total,
                "sim_bridging_reads": sim_bridging,
            }
        )

    return table
