"""Public interface stub for `read2iso.stage1r.tokenizer_v2` (`M11-T3`, `D038`).

Provides `IsoMatchIndex` intron-chain catalog harmonization (eliminating 71.2% cross-catalog ID drift),
deterministic `SplicingTokenizer v2 Mode B` de novo cryptic-exon graph expansion with `< 1e-15`
`0 <-> 1` label-swap equivariance, and Zhang et al. (Mar 2026) design-matrix condition number
`kappa_design` + `ker G` identifiability tagging.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.tokenizer import GeneTokenization, TranscriptStructure

IdentifiabilityStatus = Literal["IDENTIFIABLE", "CONDITIONALLY_IDENTIFIABLE", "UNIDENTIFIABLE"]

@dataclass(frozen=True)
class IntronChainKey:
    """Canonical transcript structural identity defined strictly by `(chrom, strand, introns)`.

    Attributes:
        chrom: Normalized chromosome contig name.
        strand: Transcription strand (`"+"` or `"-"`).
        introns: Sorted ascending tuple of 0-based half-open genomic intron intervals `(donor_end0, acceptor_start0)`.
            Empty tuple for mono-exonic transcripts (disambiguated by `monoexon_bin`).
        monoexon_bin: `(start_bin, end_bin)` rounded by end-tolerance for mono-exonic transcripts, else `None`.
    """

    chrom: str
    strand: Literal["+", "-"]
    introns: tuple[tuple[int, int], ...]
    monoexon_bin: tuple[int, int] | None = ...

@dataclass(frozen=True)
class CatalogTranscriptEntry:
    """One transcript structure tagged with its source annotation catalog (e.g., `GENCODE`, `RefSeq`, `CHESS`, `NOVEL`)."""

    catalog: str
    structure: TranscriptStructure

@dataclass(frozen=True)
class IsoMatchGroup:
    """All cross-catalog transcripts sharing one canonical `IntronChainKey`."""

    canonical_id: str
    key: IntronChainKey
    members: tuple[CatalogTranscriptEntry, ...]
    representative: TranscriptStructure

@dataclass(frozen=True)
class IsoMatchIndex:
    """Harmonized cross-catalog intron-chain index resolving transcript-ID drift across GENCODE/RefSeq/CHESS/novel."""

    groups: tuple[IsoMatchGroup, ...]
    by_key: Mapping[IntronChainKey, IsoMatchGroup]
    transcript_to_canonical: Mapping[tuple[str, str], str]
    end_tolerance_nt: int

    def lookup(self, structure: TranscriptStructure) -> IsoMatchGroup | None:
        """Return the matching `IsoMatchGroup` for `structure` by canonical intron chain, or `None` if novel."""
        ...

@dataclass(frozen=True)
class CrypticJunctionEvidence:
    """Observed de novo splice-junction / cryptic-exon evidence candidate for `Mode B` expansion.

    Attributes:
        gene_id: Target gene identifier.
        chrom: Chromosome contig name.
        strand: Strand (`"+"` or `"-"`).
        cryptic_exon: 0-based half-open `(start0, end0)` of the candidate novel internal exon (`end0 > start0`).
        upstream_exon: Flanking upstream annotated exon `(start0, end0)` in genomic ascending order (`upstream_exon[1] < cryptic_exon[0]`).
        downstream_exon: Flanking downstream annotated exon `(start0, end0)` in genomic ascending order (`cryptic_exon[1] < downstream_exon[0]`).
        supporting_reads: Number of non-artifact reads spanning the cryptic junctions (`>= 0`).
        supporting_replicates: Number of independent replicates/cells supporting the cryptic exon (`>= 0`).
        is_artifact: Whether upstream `ArtifactFilter` flagged this candidate as an RT/PCR artifact.
        canonical_splice_motif: Whether flanking donor/acceptor dinucleotides are canonical (`GT-AG`/`GC-AG`/`AT-AC`).
    """

    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    cryptic_exon: tuple[int, int]
    upstream_exon: tuple[int, int]
    downstream_exon: tuple[int, int]
    supporting_reads: int
    supporting_replicates: int
    is_artifact: bool = ...
    canonical_splice_motif: bool = ...

@dataclass(frozen=True)
class ModeBExpansionConfig:
    """Eligibility gates controlling promotion of de novo cryptic exons from `UNK` into `Mode B` graph."""

    min_supporting_reads: int = ...
    min_supporting_replicates: int = ...
    require_canonical_motif: bool = ...
    reject_artifacts: bool = ...

@dataclass(frozen=True)
class ModeBExpansionResult:
    """Output of `ModeBCrypticExpander.expand_gene_graph_mode_b`.

    Attributes:
        gene_id: Gene identifier.
        base_tokenization: Original `Mode A` `GeneTokenization`.
        expanded_tokenization: Updated `GeneTokenization` incorporating promoted novel cryptic isoforms & sites.
        expanded_structures: All annotated + promoted cryptic `TranscriptStructure` objects in exact column order.
        promoted_cryptic_ids: Newly promoted cryptic isoform IDs elevated out of `UNK`.
        rejected_candidates: Tuple of `(candidate_index, rejection_reason)` for candidates retained in `UNK` / `Artifact`.
        swap_equivariance_max_err: Verified worst-case numerical error under `0 <-> 1` label swap across all active sites (`< 1e-15`).
    """

    gene_id: str
    base_tokenization: GeneTokenization
    expanded_tokenization: GeneTokenization
    expanded_structures: tuple[TranscriptStructure, ...]
    promoted_cryptic_ids: tuple[str, ...]
    rejected_candidates: tuple[tuple[int, str], ...]
    swap_equivariance_max_err: float

class ModeBCrypticExpander:
    """Deterministic `SplicingTokenizer v2 Mode B` cryptic-exon graph expander with strict swap equivariance."""

    config: ModeBExpansionConfig

    def __init__(self, config: ModeBExpansionConfig | None = None) -> None: ...

    def expand_gene_graph_mode_b(
        self,
        annotated_structures: Sequence[TranscriptStructure],
        candidates: Sequence[CrypticJunctionEvidence],
    ) -> ModeBExpansionResult:
        """Promote eligible non-artifact cryptic exons into an expanded `GeneTokenization` without mutating inputs.

        Invariants:
            - Artifact candidates (`is_artifact=True` when `reject_artifacts=True`) are NEVER promoted and are recorded in `rejected_candidates`.
            - Deterministic output independent of candidate input ordering.
            - Exact `< 1e-15` `0 <-> 1` site-label swap equivariance verified across every active site (including newly created cryptic sites).

        Raises:
            ValueError: Empty `annotated_structures`, mismatched `gene_id`/`chrom`/`strand`, or invalid exon coordinates.
        """
        ...

@dataclass(frozen=True)
class DesignIdentifiabilityReport:
    """Gene-level isoform design-matrix identifiability diagnostics (Zhang et al., *Brief. Bioinform.* Mar 2026).

    Attributes:
        gene_id: Gene identifier.
        n_reads: Number of reads `R`.
        n_isoforms: Number of isoform columns `K`.
        numerical_rank: Numerical rank of column-normalized design matrix `A_norm`.
        nullspace_dim: `dim(ker G) = K - numerical_rank >= 0`.
        kappa_design: Condition number `sigma_max / sigma_min` (`np.inf` when `nullspace_dim > 0` or `R == 0`).
        singular_values: Descending float64 singular values of `A_norm`.
        collinear_pairs: Sorted pairs `(i, j)` of isoform indices whose cosine similarity exceeds `collinearity_cos_threshold`.
        zero_support_isoforms: Sorted isoform indices with zero total likelihood mass.
        status: `"IDENTIFIABLE"`, `"CONDITIONALLY_IDENTIFIABLE"`, or `"UNIDENTIFIABLE"`.
    """

    gene_id: str
    n_reads: int
    n_isoforms: int
    numerical_rank: int
    nullspace_dim: int
    kappa_design: float
    singular_values: np.ndarray
    collinear_pairs: tuple[tuple[int, int], ...]
    zero_support_isoforms: tuple[int, ...]
    status: IdentifiabilityStatus

def canonicalize_intron_chain(
    structure: TranscriptStructure,
    *,
    monoexon_bin_nt: int = ...,
) -> IntronChainKey:
    """Extract canonical `(chrom, strand, introns)` structural identity from `TranscriptStructure`."""
    ...

def harmonize_catalogs(
    entries: Sequence[CatalogTranscriptEntry],
    *,
    end_tolerance_nt: int = ...,
) -> IsoMatchIndex:
    """Group multi-catalog transcripts with identical internal intron chains into canonical `IsoMatchGroup`s."""
    ...

def compute_design_identifiability(
    likelihoods: ReadLikelihoods | sparse.spmatrix | sparse.sparray | np.ndarray,
    *,
    gene_id: str = ...,
    rank_rtol: float = ...,
    kappa_warn_threshold: float = ...,
    kappa_unidentifiable_threshold: float = ...,
    collinearity_cos_threshold: float = ...,
) -> DesignIdentifiabilityReport:
    """Compute float64 SVD design-matrix condition number `kappa_design`, `dim(ker G)`, and identifiability verdict.

    Status rules:
        - `UNIDENTIFIABLE`: `n_reads == 0`, any `zero_support_isoforms`, `nullspace_dim > 0`,
          or `kappa_design >= kappa_unidentifiable_threshold`.
        - `CONDITIONALLY_IDENTIFIABLE`: full rank (`nullspace_dim == 0`), no zero-support columns,
          and `kappa_warn_threshold <= kappa_design < kappa_unidentifiable_threshold`.
        - `IDENTIFIABLE`: full rank (`nullspace_dim == 0`), no zero-support columns,
          and `kappa_design < kappa_warn_threshold`.

    Raises:
        ValueError: Non-2D input, negative/non-finite entries, `K == 0`, or invalid threshold ordering.
    """
    ...
