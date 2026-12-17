"""Stage 1R Tokenizer v2: IsoMatch harmonization, Mode B cryptic expansion, and design identifiability (`M11-T3`, `D038`).

Provides:
- `IsoMatchIndex` exact internal intron-chain harmonization across GENCODE/RefSeq/CHESS/novel catalogs.
- Deterministic `ModeBCrypticExpander` promoting eligible non-artifact cryptic exons out of `UNK`
  with verified `< 1e-15` `0 <-> 1` label-swap equivariance in float64.
- Zhang et al. (*Brief. Bioinform.* Mar 2026) float64 SVD design-matrix condition number
  `kappa_design`, `dim(ker G)`, collinearity detection, and identifiability tagging.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.tokenizer import (
    GeneTokenization,
    SplicingChoicePath,
    SplicingSiteToken,
    SplicingTokenizer,
    TranscriptStructure,
    build_reference_adapter,
    compute_active_sites_and_pairs,
)

IdentifiabilityStatus = Literal["IDENTIFIABLE", "CONDITIONALLY_IDENTIFIABLE", "UNIDENTIFIABLE"]

_CATALOG_PRIORITY: Mapping[str, int] = MappingProxyType(
    {
        "gencode": 0,
        "refseq": 1,
        "chess": 2,
        "ensembl": 3,
        "novel": 4,
    }
)

__all__ = [
    "CatalogTranscriptEntry",
    "CrypticJunctionEvidence",
    "DesignIdentifiabilityReport",
    "IdentifiabilityStatus",
    "IntronChainKey",
    "IsoMatchGroup",
    "IsoMatchIndex",
    "ModeBCrypticExpander",
    "ModeBExpansionConfig",
    "ModeBExpansionResult",
    "canonicalize_intron_chain",
    "compute_design_identifiability",
    "harmonize_catalogs",
]


def _normalize_chrom(chrom: str) -> str:
    """Normalize chromosome contig names consistently across GENCODE/RefSeq/CHESS/novel catalogs."""
    raw = chrom.strip()
    if not raw:
        raise ValueError("chrom must be non-empty.")
    low = raw.lower()
    body = raw[3:] if low.startswith("chr") else raw
    if not body:
        raise ValueError(f"Invalid chromosome name {chrom!r}.")
    upper_body = body.upper()
    if upper_body in {"M", "MT"}:
        return "chrM"
    if upper_body.isdigit() or upper_body in {"X", "Y"}:
        return f"chr{upper_body}"
    return f"chr{body}" if low.startswith("chr") else raw


def _validate_structure(structure: TranscriptStructure) -> None:
    """Validate transcript strand and strictly ascending non-overlapping 0-based half-open exons."""
    if not structure.transcript_id or not structure.transcript_id.strip():
        raise ValueError("transcript_id must be non-empty.")
    if structure.strand not in {"+", "-"}:
        raise ValueError(f"Unsupported strand {structure.strand!r} for {structure.transcript_id!r}.")
    if not structure.exons:
        raise ValueError(f"Transcript {structure.transcript_id!r} has no exons.")
    prev_end = -1
    for start0, end0 in structure.exons:
        if start0 < 0 or start0 >= end0:
            raise ValueError(f"Invalid exon interval {(start0, end0)} in {structure.transcript_id!r}.")
        if prev_end >= 0 and start0 <= prev_end:
            raise ValueError(
                f"Overlapping or unsorted exon intervals in {structure.transcript_id!r}: "
                f"prev_end={prev_end}, start0={start0}."
            )
        prev_end = end0


def _canonical_id_for_key(key: IntronChainKey) -> str:
    """Derive a deterministic, order-independent canonical IsoMatch ID from an `IntronChainKey`."""
    if key.introns:
        intron_str = ";".join(f"{start0}-{end0}" for start0, end0 in key.introns)
        payload = f"{key.chrom}|{key.strand}|multi|{intron_str}"
    else:
        b0, b1 = key.monoexon_bin if key.monoexon_bin is not None else (0, 0)
        payload = f"{key.chrom}|{key.strand}|mono|{b0}:{b1}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    strand_tag = "P" if key.strand == "+" else "M"
    return f"ISOMATCH_{key.chrom}_{strand_tag}_{digest}"


def _catalog_sort_key(entry: CatalogTranscriptEntry) -> tuple[int, str, str, str, tuple[tuple[int, int], ...]]:
    """Deterministic ordering for cross-catalog members within one `IsoMatchGroup`."""
    cat_rank = _CATALOG_PRIORITY.get(entry.catalog.strip().lower(), 99)
    return (
        cat_rank,
        entry.catalog,
        entry.structure.transcript_id,
        entry.structure.gene_id,
        entry.structure.exons,
    )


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
    monoexon_bin: tuple[int, int] | None = None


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
        key = canonicalize_intron_chain(structure, monoexon_bin_nt=self.end_tolerance_nt)
        if len(structure.exons) != 1:
            return self.by_key.get(key)

        start0, end0 = structure.exons[0]
        tol = self.end_tolerance_nt
        best_match: tuple[tuple[int, int, str], IsoMatchGroup] | None = None
        for group in self.groups:
            if group.key.introns or group.key.chrom != key.chrom or group.key.strand != key.strand:
                continue
            for member in group.members:
                ms, me = member.structure.exons[0]
                ds, de = abs(start0 - ms), abs(end0 - me)
                if ds <= tol and de <= tol:
                    rank = (max(ds, de), ds + de, group.canonical_id)
                    if best_match is None or rank < best_match[0]:
                        best_match = (rank, group)
        return best_match[1] if best_match is not None else None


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
    is_artifact: bool = False
    canonical_splice_motif: bool = True


@dataclass(frozen=True)
class ModeBExpansionConfig:
    """Eligibility gates controlling promotion of de novo cryptic exons from `UNK` into `Mode B` graph."""

    min_supporting_reads: int = 5
    min_supporting_replicates: int = 2
    require_canonical_motif: bool = True
    reject_artifacts: bool = True

    def __post_init__(self) -> None:
        if self.min_supporting_reads < 0:
            raise ValueError(f"min_supporting_reads must be >= 0, got {self.min_supporting_reads}.")
        if self.min_supporting_replicates < 0:
            raise ValueError(f"min_supporting_replicates must be >= 0, got {self.min_supporting_replicates}.")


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


def _verify_swap_equivariance(
    tokenizer: SplicingTokenizer,
    tokenization: GeneTokenization,
) -> float:
    """Verify exact float64 `0 <-> 1` label-swap equivariance across all active sites."""
    if not tokenization.active_site_indices:
        return 0.0

    max_err = 0.0
    l_orig, _ = build_reference_adapter(tokenization.b_tilde_active, tokenization.p_tilde)
    active_pos = {site_idx: pos for pos, site_idx in enumerate(tokenization.active_site_indices)}
    n_active = len(tokenization.active_site_indices)
    n_pairs = len(tokenization.active_pairs)

    # Deterministic per-site log-likelihood fixture for Mode A projection swap check.
    base_obs = {
        site.site_id: (-0.37 * (i + 1), -1.13 * (i + 1))
        for i, site in enumerate(tokenization.sites)
    }
    log_a_orig = tokenizer.project_read_tokens_mode_a(base_obs, tokenization, mode="A")

    for site_idx in tokenization.active_site_indices:
        swapped = tokenizer.swap_site_label(tokenization, site_idx)
        double_swapped = tokenizer.swap_site_label(swapped, site_idx)

        # 1. Centered incidence negation at site_idx and invariance elsewhere.
        err_col = float(np.max(np.abs(swapped.b_tilde[:, site_idx] + tokenization.b_tilde[:, site_idx])))
        max_err = max(max_err, err_col)
        for other_idx in range(len(tokenization.sites)):
            if other_idx != site_idx:
                err_other = float(np.max(np.abs(swapped.b_tilde[:, other_idx] - tokenization.b_tilde[:, other_idx])))
                max_err = max(max_err, err_other)

        # 2. Interaction column sign-flip equivariance.
        if n_pairs > 0:
            for col_idx, (m_a, m_b) in enumerate(tokenization.active_pairs):
                if m_a == site_idx or m_b == site_idx:
                    err_p = float(np.max(np.abs(swapped.p_tilde[:, col_idx] + tokenization.p_tilde[:, col_idx])))
                else:
                    err_p = float(np.max(np.abs(swapped.p_tilde[:, col_idx] - tokenization.p_tilde[:, col_idx])))
                max_err = max(max_err, err_p)

        # 3. Reference-anchored logit adapter equivariance: L_swap @ diag(s) == L_orig.
        l_swap, _ = build_reference_adapter(swapped.b_tilde_active, swapped.p_tilde)
        sign_vec = np.ones(n_active + n_pairs, dtype=np.float64)
        sign_vec[active_pos[site_idx]] = -1.0
        for pair_idx, (m_a, m_b) in enumerate(tokenization.active_pairs):
            if m_a == site_idx or m_b == site_idx:
                sign_vec[n_active + pair_idx] = -1.0
        if l_orig.size > 0:
            err_adapter = float(np.max(np.abs(l_swap * sign_vec[None, :] - l_orig)))
            max_err = max(max_err, err_adapter)

        # 4. Read projection equivariance under swapping (lp_0, lp_1) <-> (lp_1, lp_0) at site_idx.
        swapped_obs = dict(base_obs)
        site_id = tokenization.sites[site_idx].site_id
        lp0, lp1 = swapped_obs[site_id]
        swapped_obs[site_id] = (lp1, lp0)
        log_a_swap = tokenizer.project_read_tokens_mode_a(swapped_obs, swapped, mode="A")
        err_proj = float(np.max(np.abs(log_a_swap - log_a_orig)))
        max_err = max(max_err, err_proj)

        # 5. Double-swap involution.
        err_inv_b = float(np.max(np.abs(double_swapped.b_tilde - tokenization.b_tilde)))
        max_err = max(max_err, err_inv_b)
        if n_pairs > 0:
            err_inv_p = float(np.max(np.abs(double_swapped.p_tilde - tokenization.p_tilde)))
            max_err = max(max_err, err_inv_p)

    return max_err


def _find_flanking_template(
    annotated_structures: Sequence[TranscriptStructure],
    upstream_exon: tuple[int, int],
    downstream_exon: tuple[int, int],
) -> tuple[TranscriptStructure, int] | None:
    """Select deterministic template structure and insertion index for a cryptic exon."""
    exact_matches: list[tuple[str, TranscriptStructure, int]] = []
    intron_matches: list[tuple[str, TranscriptStructure, int]] = []
    target_intron = (upstream_exon[1], downstream_exon[0])

    for tx in annotated_structures:
        for idx in range(len(tx.exons) - 1):
            if tx.exons[idx] == upstream_exon and tx.exons[idx + 1] == downstream_exon:
                exact_matches.append((tx.transcript_id, tx, idx + 1))
                break
            if (tx.exons[idx][1], tx.exons[idx + 1][0]) == target_intron:
                intron_matches.append((tx.transcript_id, tx, idx + 1))
                break

    if exact_matches:
        exact_matches.sort(key=lambda item: item[0])
        _, tx, insert_idx = exact_matches[0]
        return tx, insert_idx
    if intron_matches:
        intron_matches.sort(key=lambda item: item[0])
        _, tx, insert_idx = intron_matches[0]
        return tx, insert_idx
    return None


def _validate_candidate_evidence(
    idx: int,
    cand: CrypticJunctionEvidence,
    *,
    gene_id: str,
    chrom: str,
    norm_chrom: str,
    strand: Literal["+", "-"],
) -> None:
    """Validate candidate metadata, non-negative support counts, and flanking/cryptic coordinates."""
    if cand.gene_id != gene_id or _normalize_chrom(cand.chrom) != norm_chrom or cand.strand != strand:
        raise ValueError(
            f"Candidate {idx} metadata {(cand.gene_id, cand.chrom, cand.strand)} does not match "
            f"annotated gene metadata {(gene_id, chrom, strand)}."
        )
    if cand.supporting_reads < 0 or cand.supporting_replicates < 0:
        raise ValueError(
            f"Candidate {idx} has negative support counts: "
            f"reads={cand.supporting_reads}, replicates={cand.supporting_replicates}."
        )
    up_s, up_e = cand.upstream_exon
    cr_s, cr_e = cand.cryptic_exon
    dn_s, dn_e = cand.downstream_exon
    valid_intervals = (0 <= up_s < up_e) and (0 <= cr_s < cr_e) and (0 <= dn_s < dn_e)
    if not (valid_intervals and up_e < cr_s and cr_e < dn_s):
        raise ValueError(
            f"Candidate {idx} has invalid flanking/cryptic coordinates: "
            f"upstream={cand.upstream_exon}, cryptic={cand.cryptic_exon}, downstream={cand.downstream_exon}."
        )


def _candidate_rejection_reason(cand: CrypticJunctionEvidence, config: ModeBExpansionConfig) -> str | None:
    """Return rejection reason if `cand` fails Mode B eligibility gates, else `None`."""
    if config.reject_artifacts and cand.is_artifact:
        return "artifact"
    if config.require_canonical_motif and not cand.canonical_splice_motif:
        return "non_canonical_motif"
    if cand.supporting_reads < config.min_supporting_reads:
        return "insufficient_reads"
    if cand.supporting_replicates < config.min_supporting_replicates:
        return "insufficient_replicates"
    return None


def _next_cryptic_id(gene_id: str, cryptic_exon: tuple[int, int], existing_ids: set[str]) -> str:
    """Generate a unique deterministic cryptic isoform identifier."""
    base_id = f"{gene_id}:cryptic:{cryptic_exon[0]}-{cryptic_exon[1]}"
    cryptic_id = base_id
    suffix = 1
    while cryptic_id in existing_ids:
        cryptic_id = f"{base_id}:{suffix}"
        suffix += 1
    return cryptic_id


def _build_cryptic_cassette_site(
    gene_id: str,
    chrom: str,
    strand: Literal["+", "-"],
    cand: CrypticJunctionEvidence,
) -> SplicingSiteToken:
    """Build canonical binary `cassette_exon` token for a promoted cryptic exon."""
    up_e = cand.upstream_exon[1]
    cr_s, cr_e = cand.cryptic_exon
    dn_s = cand.downstream_exon[0]
    skip_len = int(dn_s - up_e)
    if strand == "+":
        donor_pos = int(up_e - 1)
        acceptor_pos = int(dn_s)
        up_intron_1 = int(cr_s - up_e)
        dn_intron_1 = int(dn_s - cr_e)
    else:
        donor_pos = int(dn_s)
        acceptor_pos = int(up_e - 1)
        up_intron_1 = int(dn_s - cr_e)
        dn_intron_1 = int(cr_s - up_e)

    choice_0 = SplicingChoicePath(
        upstream_donor_pos=donor_pos,
        downstream_acceptor_pos=acceptor_pos,
        internal_segment=None,
        upstream_intron_nt=skip_len,
        downstream_intron_nt=skip_len,
    )
    choice_1 = SplicingChoicePath(
        upstream_donor_pos=donor_pos,
        downstream_acceptor_pos=acceptor_pos,
        internal_segment=(int(cr_s), int(cr_e)),
        upstream_intron_nt=up_intron_1,
        downstream_intron_nt=dn_intron_1,
    )
    intron_span = (int(up_e), int(dn_s))
    return SplicingSiteToken(
        site_id=f"{gene_id}:site_0:cassette_exon:{intron_span[0]}-{intron_span[1]}",
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        event_type="cassette_exon",
        choice_0=choice_0,
        choice_1=choice_1,
        intron_span=intron_span,
    )


def _eval_site_binary_column(
    site: SplicingSiteToken,
    structures: Sequence[TranscriptStructure],
) -> list[int] | None:
    """Evaluate a binary site column on `structures`; return `None` if non-binary or degenerate."""
    cols: list[int] = []
    if site.event_type == "cassette_exon":
        seg = site.choice_1.internal_segment if site.choice_1.has_internal else site.choice_0.internal_segment
        if seg is None:
            return None
        one_when_present = site.choice_1.has_internal
        for tx in structures:
            present = seg in tx.exons
            cols.append((1 if present else 0) if one_when_present else (0 if present else 1))
    elif site.event_type == "mutually_exclusive_exons":
        seg0, seg1 = site.choice_0.internal_segment, site.choice_1.internal_segment
        if seg0 is None or seg1 is None:
            return None
        for tx in structures:
            has0, has1 = seg0 in tx.exons, seg1 in tx.exons
            if has0 == has1:
                return None
            cols.append(1 if has1 else 0)
    else:
        return None
    return cols if len(set(cols)) == 2 else None


def _collect_mode_b_site_entries(
    *,
    base_tokenization: GeneTokenization,
    raw_expanded: GeneTokenization,
    expanded_structures: Sequence[TranscriptStructure],
    missing_cands: Sequence[CrypticJunctionEvidence],
) -> list[tuple[SplicingSiteToken, list[int]]]:
    """Collect deduplicated binary `(SplicingSiteToken, bit_col)` pairs sorted 5' -> 3'."""
    gene_id, chrom, strand = raw_expanded.gene_id, raw_expanded.chrom, raw_expanded.strand
    site_entries: list[tuple[SplicingSiteToken, list[int]]] = []
    seen_sigs: set[tuple[str, SplicingChoicePath, SplicingChoicePath]] = set()

    for idx, site in enumerate(raw_expanded.sites):
        seen_sigs.add((site.event_type, site.choice_0, site.choice_1))
        site_entries.append((site, [int(v) for v in raw_expanded.b_binary[:, idx]]))

    for base_site in base_tokenization.sites:
        sig = (base_site.event_type, base_site.choice_0, base_site.choice_1)
        if sig in seen_sigs:
            continue
        col = _eval_site_binary_column(base_site, expanded_structures)
        if col is not None:
            seen_sigs.add(sig)
            site_entries.append((base_site, col))

    for cand in missing_cands:
        cryptic_site = _build_cryptic_cassette_site(gene_id, chrom, strand, cand)
        sig = (cryptic_site.event_type, cryptic_site.choice_0, cryptic_site.choice_1)
        if sig in seen_sigs:
            continue
        col = [1 if cand.cryptic_exon in tx.exons else 0 for tx in expanded_structures]
        if len(set(col)) == 2:
            seen_sigs.add(sig)
            site_entries.append((cryptic_site, col))

    if strand == "+":
        site_entries.sort(key=lambda item: (item[0].intron_span[0], item[0].intron_span[1], item[0].event_type))
    else:
        site_entries.sort(key=lambda item: (-item[0].intron_span[1], -item[0].intron_span[0], item[0].event_type))
    return site_entries


def _augment_mode_b_tokenization(
    *,
    base_tokenization: GeneTokenization,
    raw_expanded: GeneTokenization,
    expanded_structures: Sequence[TranscriptStructure],
    promoted_candidates: Sequence[CrypticJunctionEvidence],
    rank_tol: float,
) -> GeneTokenization:
    """Restore binary sites when Mode A collapses promoted cryptic exons into `multiway_internal`."""
    represented = {
        seg
        for site in raw_expanded.sites
        for seg in (site.choice_0.internal_segment, site.choice_1.internal_segment)
        if seg is not None
    }
    missing_cands = [cand for cand in promoted_candidates if cand.cryptic_exon not in represented]
    if not missing_cands:
        return raw_expanded

    gene_id, chrom, strand = raw_expanded.gene_id, raw_expanded.chrom, raw_expanded.strand
    site_entries = _collect_mode_b_site_entries(
        base_tokenization=base_tokenization,
        raw_expanded=raw_expanded,
        expanded_structures=expanded_structures,
        missing_cands=missing_cands,
    )
    reindexed_sites = tuple(
        SplicingSiteToken(
            site_id=f"{gene_id}:site_{i}:{site.event_type}:{site.intron_span[0]}-{site.intron_span[1]}",
            gene_id=site.gene_id,
            chrom=site.chrom,
            strand=site.strand,
            event_type=site.event_type,
            choice_0=site.choice_0,
            choice_1=site.choice_1,
            intron_span=site.intron_span,
        )
        for i, (site, _) in enumerate(site_entries)
    )
    k_g = len(expanded_structures)
    b_binary = (
        np.column_stack([np.asarray(col, dtype=np.int64) for _, col in site_entries])
        if site_entries
        else np.zeros((k_g, 0), dtype=np.int64)
    )
    b_tilde = b_binary.astype(np.float64) - 0.5
    active_site_indices, active_pairs, p_tilde, design_rank = compute_active_sites_and_pairs(
        b_binary, rank_tol=rank_tol
    )
    b_tilde_active = (
        b_tilde[:, list(active_site_indices)].copy()
        if active_site_indices
        else np.zeros((k_g, 0), dtype=np.float64)
    )
    representation_mode: Literal["site_level", "isoform_level"] = (
        "site_level" if (k_g >= 2 and len(reindexed_sites) >= 1 and design_rank == k_g) else "isoform_level"
    )
    nonbinary = tuple(
        ev
        for ev in raw_expanded.nonbinary_events
        if not (representation_mode == "site_level" and ev.event_type == "multiway_internal")
    )
    return GeneTokenization(
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,
        isoform_ids=raw_expanded.isoform_ids,
        sites=reindexed_sites,
        active_site_indices=active_site_indices,
        b_binary=b_binary,
        b_tilde=b_tilde,
        b_tilde_active=b_tilde_active,
        active_pairs=active_pairs,
        p_tilde=p_tilde,
        design_rank=design_rank,
        representation_mode=representation_mode,
        nonbinary_events=nonbinary,
        intervening_exonic_nt=None,
    )


class ModeBCrypticExpander:
    """Deterministic `SplicingTokenizer v2 Mode B` cryptic-exon graph expander with strict swap equivariance."""

    config: ModeBExpansionConfig

    def __init__(self, config: ModeBExpansionConfig | None = None) -> None:
        self.config = config if config is not None else ModeBExpansionConfig()
        self._tokenizer = SplicingTokenizer()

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
        if not annotated_structures:
            raise ValueError("annotated_structures must not be empty.")

        annotated_tuple = tuple(annotated_structures)
        base_tokenization = self._tokenizer.tokenize_gene(annotated_tuple)
        gene_id, chrom, strand = base_tokenization.gene_id, base_tokenization.chrom, base_tokenization.strand
        norm_chrom = _normalize_chrom(chrom)

        existing_ids = {tx.transcript_id for tx in annotated_tuple}
        existing_keys = {canonicalize_intron_chain(tx) for tx in annotated_tuple}
        rejected: list[tuple[int, str]] = []
        eligible: list[tuple[int, CrypticJunctionEvidence]] = []

        for idx, cand in enumerate(candidates):
            _validate_candidate_evidence(idx, cand, gene_id=gene_id, chrom=chrom, norm_chrom=norm_chrom, strand=strand)
            reason = _candidate_rejection_reason(cand, self.config)
            if reason is not None:
                rejected.append((idx, reason))
            else:
                eligible.append((idx, cand))

        eligible.sort(key=lambda item: (item[1].cryptic_exon, item[1].upstream_exon, item[1].downstream_exon, item[0]))

        promoted_structures: list[TranscriptStructure] = []
        promoted_candidates: list[CrypticJunctionEvidence] = []
        promoted_ids: list[str] = []
        seen_coord_keys: set[tuple[tuple[int, int], tuple[int, int], tuple[int, int]]] = set()

        for orig_idx, cand in eligible:
            coord_key = (cand.cryptic_exon, cand.upstream_exon, cand.downstream_exon)
            if coord_key in seen_coord_keys:
                rejected.append((orig_idx, "duplicate_cryptic_exon"))
                continue
            match = _find_flanking_template(annotated_tuple, cand.upstream_exon, cand.downstream_exon)
            if match is None:
                rejected.append((orig_idx, "no_flanking_annotated_intron"))
                continue

            template_tx, insert_idx = match
            new_exons = template_tx.exons[:insert_idx] + (cand.cryptic_exon,) + template_tx.exons[insert_idx:]
            cryptic_id = _next_cryptic_id(gene_id, cand.cryptic_exon, existing_ids)
            candidate_structure = TranscriptStructure(
                transcript_id=cryptic_id,
                gene_id=gene_id,
                chrom=chrom,
                strand=strand,
                exons=new_exons,
            )
            cand_chain_key = canonicalize_intron_chain(candidate_structure)
            if cand_chain_key in existing_keys:
                rejected.append((orig_idx, "already_annotated"))
                continue

            seen_coord_keys.add(coord_key)
            existing_ids.add(cryptic_id)
            existing_keys.add(cand_chain_key)
            promoted_structures.append(candidate_structure)
            promoted_candidates.append(cand)
            promoted_ids.append(cryptic_id)

        rejected.sort(key=lambda item: item[0])
        expanded_structures = annotated_tuple + tuple(promoted_structures)
        raw_expanded = self._tokenizer.tokenize_gene(expanded_structures)
        expanded_tokenization = _augment_mode_b_tokenization(
            base_tokenization=base_tokenization,
            raw_expanded=raw_expanded,
            expanded_structures=expanded_structures,
            promoted_candidates=promoted_candidates,
            rank_tol=self._tokenizer.rank_tol,
        )
        swap_err = _verify_swap_equivariance(self._tokenizer, expanded_tokenization)
        if swap_err >= 1e-15:
            raise RuntimeError(
                f"Mode B 0<->1 label-swap equivariance violated for {gene_id!r}: max_err={swap_err:.3e} >= 1e-15."
            )

        return ModeBExpansionResult(
            gene_id=gene_id,
            base_tokenization=base_tokenization,
            expanded_tokenization=expanded_tokenization,
            expanded_structures=expanded_structures,
            promoted_cryptic_ids=tuple(promoted_ids),
            rejected_candidates=tuple(rejected),
            swap_equivariance_max_err=swap_err,
        )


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
    monoexon_bin_nt: int = 50,
) -> IntronChainKey:
    """Extract canonical `(chrom, strand, introns)` structural identity from `TranscriptStructure`."""
    if monoexon_bin_nt <= 0:
        raise ValueError(f"monoexon_bin_nt must be positive, got {monoexon_bin_nt}.")
    _validate_structure(structure)
    chrom = _normalize_chrom(structure.chrom)
    exons = structure.exons
    if len(exons) == 1:
        start0, end0 = exons[0]
        mono_bin = (int(round(start0 / monoexon_bin_nt)), int(round(end0 / monoexon_bin_nt)))
        return IntronChainKey(
            chrom=chrom,
            strand=structure.strand,
            introns=(),
            monoexon_bin=mono_bin,
        )
    introns = tuple((int(exons[i][1]), int(exons[i + 1][0])) for i in range(len(exons) - 1))
    return IntronChainKey(
        chrom=chrom,
        strand=structure.strand,
        introns=introns,
        monoexon_bin=None,
    )


def _cluster_monoexon_entries(
    entries: Sequence[CatalogTranscriptEntry],
    end_tolerance_nt: int,
) -> list[list[CatalogTranscriptEntry]]:
    """Order-independent connected-components clustering of mono-exonic entries within `end_tolerance_nt`."""
    n = len(entries)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    coords = [e.structure.exons[0] for e in entries]
    for i in range(n):
        si, ei = coords[i]
        for j in range(i + 1, n):
            sj, ej = coords[j]
            if abs(si - sj) <= end_tolerance_nt and abs(ei - ej) <= end_tolerance_nt:
                union(i, j)

    comp_map: dict[int, list[CatalogTranscriptEntry]] = defaultdict(list)
    for i, entry in enumerate(entries):
        comp_map[find(i)].append(entry)
    return list(comp_map.values())


def harmonize_catalogs(
    entries: Sequence[CatalogTranscriptEntry],
    *,
    end_tolerance_nt: int = 50,
) -> IsoMatchIndex:
    """Group multi-catalog transcripts with identical internal intron chains into canonical `IsoMatchGroup`s."""
    if end_tolerance_nt <= 0:
        raise ValueError(f"end_tolerance_nt must be positive, got {end_tolerance_nt}.")

    multi_grouped: dict[IntronChainKey, list[CatalogTranscriptEntry]] = defaultdict(list)
    mono_by_locus: dict[tuple[str, Literal["+", "-"]], list[CatalogTranscriptEntry]] = defaultdict(list)
    seen_catalog_tx: dict[tuple[str, str], IntronChainKey] = {}

    for entry in entries:
        if not entry.catalog or not entry.catalog.strip():
            raise ValueError("CatalogTranscriptEntry.catalog must be non-empty.")
        key = canonicalize_intron_chain(entry.structure, monoexon_bin_nt=end_tolerance_nt)
        tx_key = (entry.catalog, entry.structure.transcript_id)
        if tx_key in seen_catalog_tx:
            if seen_catalog_tx[tx_key] != key:
                raise ValueError(
                    f"Conflicting intron chains for duplicate catalog transcript {tx_key!r}."
                )
            continue
        seen_catalog_tx[tx_key] = key
        if key.introns:
            multi_grouped[key].append(entry)
        else:
            mono_by_locus[(key.chrom, key.strand)].append(entry)

    grouped: dict[IntronChainKey, tuple[CatalogTranscriptEntry, ...]] = {
        key: tuple(sorted(items, key=_catalog_sort_key))
        for key, items in multi_grouped.items()
    }
    for locus_entries in mono_by_locus.values():
        for cluster in _cluster_monoexon_entries(locus_entries, end_tolerance_nt):
            members = tuple(sorted(cluster, key=_catalog_sort_key))
            rep_key = canonicalize_intron_chain(members[0].structure, monoexon_bin_nt=end_tolerance_nt)
            grouped[rep_key] = members

    sorted_keys = sorted(
        grouped.keys(),
        key=lambda k: (
            k.chrom,
            k.strand,
            k.introns,
            (-1, -1) if k.monoexon_bin is None else k.monoexon_bin,
        ),
    )

    groups: list[IsoMatchGroup] = []
    by_key: dict[IntronChainKey, IsoMatchGroup] = {}
    tx_to_canonical: dict[tuple[str, str], str] = {}

    for key in sorted_keys:
        members = grouped[key]
        canonical_id = _canonical_id_for_key(key)
        group = IsoMatchGroup(
            canonical_id=canonical_id,
            key=key,
            members=members,
            representative=members[0].structure,
        )
        groups.append(group)
        by_key[key] = group
        for member in members:
            tx_to_canonical[(member.catalog, member.structure.transcript_id)] = canonical_id

    return IsoMatchIndex(
        groups=tuple(groups),
        by_key=MappingProxyType(by_key),
        transcript_to_canonical=MappingProxyType(tx_to_canonical),
        end_tolerance_nt=int(end_tolerance_nt),
    )


def _validate_identifiability_thresholds(
    *,
    rank_rtol: float,
    kappa_warn_threshold: float,
    kappa_unidentifiable_threshold: float,
    collinearity_cos_threshold: float,
) -> None:
    """Validate numerical thresholds for `compute_design_identifiability`."""
    if not np.isfinite(rank_rtol) or rank_rtol <= 0.0 or rank_rtol >= 1.0:
        raise ValueError(f"rank_rtol must be finite and in (0, 1), got {rank_rtol!r}.")
    if not np.isfinite(kappa_warn_threshold) or kappa_warn_threshold <= 0.0:
        raise ValueError(f"kappa_warn_threshold must be finite and > 0, got {kappa_warn_threshold!r}.")
    if not np.isfinite(kappa_unidentifiable_threshold) or kappa_unidentifiable_threshold <= 0.0:
        raise ValueError(
            f"kappa_unidentifiable_threshold must be finite and > 0, got {kappa_unidentifiable_threshold!r}."
        )
    if kappa_warn_threshold >= kappa_unidentifiable_threshold:
        raise ValueError(
            f"kappa_warn_threshold ({kappa_warn_threshold}) must be strictly less than "
            f"kappa_unidentifiable_threshold ({kappa_unidentifiable_threshold})."
        )
    if not np.isfinite(collinearity_cos_threshold) or not (0.0 <= collinearity_cos_threshold <= 1.0):
        raise ValueError(
            f"collinearity_cos_threshold must be in [0, 1], got {collinearity_cos_threshold!r}."
        )


def _extract_design_array(
    likelihoods: ReadLikelihoods | sparse.spmatrix | sparse.sparray | np.ndarray,
    gene_id: str,
) -> tuple[np.ndarray, str]:
    """Validate and extract float64 2-D non-negative design array and resolved gene ID."""
    if isinstance(likelihoods, ReadLikelihoods):
        mat = likelihoods.a
        resolved_gene_id = gene_id if gene_id else likelihoods.gene_id
    else:
        mat = likelihoods
        resolved_gene_id = gene_id

    if sparse.issparse(mat):
        if mat.ndim != 2:
            raise ValueError(f"likelihoods must be 2-D, got shape {mat.shape}.")
        arr = np.asarray(mat.toarray(), dtype=np.float64)
    else:
        arr = np.asarray(mat, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"likelihoods must be 2-D, got shape {arr.shape}.")

    if arr.shape[1] == 0:
        raise ValueError("likelihoods must have at least one isoform column (K >= 1).")
    if not np.all(np.isfinite(arr)):
        raise ValueError("likelihoods contains non-finite values.")
    if np.any(arr < 0.0):
        raise ValueError("likelihoods contains negative values.")
    return arr, resolved_gene_id


def _find_collinear_pairs(
    a_norm: np.ndarray,
    col_norms: np.ndarray,
    threshold: float,
) -> tuple[tuple[int, int], ...]:
    """Return sorted `(i, j)` pairs of nonzero columns with cosine similarity > `threshold`."""
    n_reads, n_isoforms = a_norm.shape
    if n_reads == 0 or n_isoforms < 2:
        return ()
    gram = a_norm.T @ a_norm
    pairs: list[tuple[int, int]] = []
    for i in range(n_isoforms):
        if col_norms[i] == 0.0:
            continue
        for j in range(i + 1, n_isoforms):
            if col_norms[j] > 0.0 and float(gram[i, j]) > threshold:
                pairs.append((i, j))
    return tuple(pairs)


def _classify_identifiability(
    *,
    n_reads: int,
    zero_support_isoforms: tuple[int, ...],
    nullspace_dim: int,
    kappa_design: float,
    kappa_warn_threshold: float,
    kappa_unidentifiable_threshold: float,
) -> IdentifiabilityStatus:
    """Map SVD diagnostics to `IDENTIFIABLE`, `CONDITIONALLY_IDENTIFIABLE`, or `UNIDENTIFIABLE`."""
    if n_reads == 0 or zero_support_isoforms or nullspace_dim > 0 or kappa_design >= kappa_unidentifiable_threshold:
        return "UNIDENTIFIABLE"
    if kappa_design >= kappa_warn_threshold:
        return "CONDITIONALLY_IDENTIFIABLE"
    return "IDENTIFIABLE"


def compute_design_identifiability(
    likelihoods: ReadLikelihoods | sparse.spmatrix | sparse.sparray | np.ndarray,
    *,
    gene_id: str = "",
    rank_rtol: float = 1e-10,
    kappa_warn_threshold: float = 1e2,
    kappa_unidentifiable_threshold: float = 1e6,
    collinearity_cos_threshold: float = 0.995,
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
    _validate_identifiability_thresholds(
        rank_rtol=rank_rtol,
        kappa_warn_threshold=kappa_warn_threshold,
        kappa_unidentifiable_threshold=kappa_unidentifiable_threshold,
        collinearity_cos_threshold=collinearity_cos_threshold,
    )
    arr, resolved_gene_id = _extract_design_array(likelihoods, gene_id)
    n_reads, n_isoforms = int(arr.shape[0]), int(arr.shape[1])

    if n_reads == 0:
        col_max = np.zeros(n_isoforms, dtype=np.float64)
        a_norm = np.zeros_like(arr, dtype=np.float64)
        singular_values = np.zeros(0, dtype=np.float64)
    else:
        col_max = np.max(arr, axis=0).astype(np.float64)
        a_norm = np.zeros_like(arr, dtype=np.float64)
        for k in range(n_isoforms):
            if col_max[k] > 0.0:
                scaled = arr[:, k] / col_max[k]
                a_norm[:, k] = scaled / float(np.linalg.norm(scaled))
        singular_values = np.linalg.svd(a_norm, compute_uv=False).astype(np.float64)

    zero_support_isoforms = tuple(int(k) for k in range(n_isoforms) if col_max[k] == 0.0)
    if singular_values.size == 0 or singular_values[0] == 0.0:
        numerical_rank = 0
    else:
        numerical_rank = int(np.sum(singular_values > rank_rtol * singular_values[0]))
    nullspace_dim = int(n_isoforms - numerical_rank)

    full_rank_positive = (
        n_reads > 0
        and nullspace_dim == 0
        and not zero_support_isoforms
        and singular_values.size >= n_isoforms
        and singular_values[n_isoforms - 1] > 0.0
    )
    kappa_design = float(singular_values[0] / singular_values[n_isoforms - 1]) if full_rank_positive else float(np.inf)
    collinear_pairs = _find_collinear_pairs(a_norm, col_max, collinearity_cos_threshold)
    status = _classify_identifiability(
        n_reads=n_reads,
        zero_support_isoforms=zero_support_isoforms,
        nullspace_dim=nullspace_dim,
        kappa_design=kappa_design,
        kappa_warn_threshold=kappa_warn_threshold,
        kappa_unidentifiable_threshold=kappa_unidentifiable_threshold,
    )

    return DesignIdentifiabilityReport(
        gene_id=resolved_gene_id,
        n_reads=n_reads,
        n_isoforms=n_isoforms,
        numerical_rank=numerical_rank,
        nullspace_dim=nullspace_dim,
        kappa_design=kappa_design,
        singular_values=singular_values,
        collinear_pairs=collinear_pairs,
        zero_support_isoforms=zero_support_isoforms,
        status=status,
    )
