"""Independent blind contract tests for read2iso.tokenizer (interface-contract-tokenizer.md v1.1).

All expected values, synthetic genomic exon fixtures, algebraic adapters, and cohort/masking
oracles are derived strictly from the v1.1 interface contract and mathematical first principles.
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods, save_dataset, validate_dataset
from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    BINARY_EVENT_TYPES,
    CANONICAL_2X2_PATTERNS,
    CONFIRMATION_CHROMS,
    HNRNPD_GENE_ID,
    LAYER_B_CASE_STUDY_GENES,
    NONBINARY_EVENT_TYPES,
    PERM_ACTN4,
    PERM_HNRNPD,
    SAMPLE_COLUMNS_GSE245324,
    SAMPLE_REPLICATES_GSE245324,
    SAMPLE_TIMES_GSE245324,
    GeneCohortRecord,
    GeneTokenization,
    LayerACohort,
    NonBinaryEvent,
    SplicingChoicePath,
    SplicingSiteToken,
    SplicingTokenizer,
    TranscriptStructure,
    build_layer_a_cohort,
    build_m6_site_feasibility_table,
    build_reference_adapter,
    canonical_2x2_permutation,
    centered_adapter_2x2,
    compute_active_sites_and_pairs,
    is_confirmation_gene,
    load_layer_a_cohort,
    parse_gff_structures,
    phi_to_reference_logits_2x2,
    reference_logits_to_phi_2x2,
    reorder_isoform_array,
    reorder_read_likelihoods,
    save_layer_a_cohort,
)


def _tx(
    transcript_id: str,
    gene_id: str,
    chrom: str,
    strand: str,
    exons: tuple[tuple[int, int], ...],
) -> TranscriptStructure:
    return TranscriptStructure(
        transcript_id=transcript_id,
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,  # type: ignore[arg-type]
        exons=exons,
    )


def _design_matrix(b_tilde_active: np.ndarray, p_tilde: np.ndarray) -> np.ndarray:
    k_g = b_tilde_active.shape[0]
    ones = np.ones((k_g, 1), dtype=np.float64)
    return np.hstack([ones, b_tilde_active, p_tilde])


def _log_softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))


def _write_gtf_gz(path: Path, structures: list[TranscriptStructure], *, include_cds: bool = False) -> None:
    lines: list[str] = ["# synthetic GTF\n"]
    for st in structures:
        start1 = st.exons[0][0] + 1
        end1 = st.exons[-1][1]
        attrs = f'transcript_id "{st.transcript_id}"; gene_id "{st.gene_id}";'
        lines.append(f"{st.chrom}\tPacBio\ttranscript\t{start1}\t{end1}\t.\t{st.strand}\t.\t{attrs}\n")
        for exon_start0, exon_end0 in st.exons:
            lines.append(f"{st.chrom}\tPacBio\texon\t{exon_start0 + 1}\t{exon_end0}\t.\t{st.strand}\t.\t{attrs}\n")
        if include_cds:
            lines.append(f"{st.chrom}\tPacBio\tCDS\t{start1}\t{end1}\t.\t{st.strand}\t.\t{attrs}\n")
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.writelines(lines)


def _write_cohort_files(
    root: Path,
    *,
    structures: list[TranscriptStructure],
    classifications: dict[str, tuple[str, str]],
    counts: dict[str, list[float]],
    m2_splits: dict[str, str],
    count_headers: tuple[str, ...] = SAMPLE_COLUMNS_GSE245324,
    tx2gene_rows: list[tuple[str, str]] | None = None,
) -> dict[str, Path]:
    counts_path = root / "counts.csv.gz"
    classification_path = root / "classification.txt.gz"
    tx2gene_path = root / "tx2gene.tsv"
    gff_path = root / "annotation.gff.gz"
    m2_shortlist_path = root / "m2-shortlist.tsv"

    with gzip.open(counts_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["transcript_id", *count_headers])
        for tx_id, vals in counts.items():
            writer.writerow([tx_id, *[f"{v:.6g}" for v in vals]])

    with gzip.open(classification_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["isoform", "chrom", "strand", "structural_category", "filter_result"])
        by_tx = {st.transcript_id: st for st in structures}
        for tx_id, (filter_result, category) in classifications.items():
            st = by_tx[tx_id]
            writer.writerow([tx_id, st.chrom, st.strand, category, filter_result])

    if tx2gene_rows is None:
        tx2gene_rows = [(st.transcript_id, st.gene_id) for st in structures]
    with tx2gene_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["transcript_id", "gene_id"])
        writer.writerows(tx2gene_rows)

    _write_gtf_gz(gff_path, structures)

    with m2_shortlist_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(
            [
                "gene_id",
                "split",
                "n_isoforms",
                "expression_tercile",
                "mean_count",
                "min_sample_count",
                "pilot_reads",
                "pilot_ambiguous_reads",
                "ambiguous_share",
                "all_fsm",
                "ulicevic_dtu",
                "isoform_ids",
            ]
        )
        for gene_id, split in m2_splits.items():
            tx_ids = sorted(st.transcript_id for st in structures if st.gene_id == gene_id)
            writer.writerow([gene_id, split, len(tx_ids), "mid", "100.0", "50.0", "40", "20", "0.5", "true", "false", ",".join(tx_ids)])

    return {
        "counts_path": counts_path,
        "classification_path": classification_path,
        "tx2gene_path": tx2gene_path,
        "gff_path": gff_path,
        "m2_shortlist_path": m2_shortlist_path,
    }


# ---------------------------------------------------------------------------
# 1. Constants & Core Dataclass Properties
# ---------------------------------------------------------------------------


def test_module_constants_match_contract() -> None:
    assert CONFIRMATION_CHROMS == frozenset({"chr8", "8", "chr9", "9", "chr18", "18"})
    assert HNRNPD_GENE_ID == "ENSG00000138668.19"
    assert ACTN4_GENE_ID == "ENSG00000130402.12"
    assert LAYER_B_CASE_STUDY_GENES == frozenset({HNRNPD_GENE_ID, ACTN4_GENE_ID})
    assert PERM_HNRNPD == (3, 1, 0, 2)
    assert PERM_ACTN4 == (3, 2, 1, 0)
    assert CANONICAL_2X2_PATTERNS == ((0, 0), (1, 0), (0, 1), (1, 1))
    assert BINARY_EVENT_TYPES == ("cassette_exon", "mutually_exclusive_exons", "alt_5ss", "alt_3ss")
    assert NONBINARY_EVENT_TYPES == ("terminal_5utr", "terminal_3utr", "multiway_internal", "intron_retention")
    assert SAMPLE_COLUMNS_GSE245324 == (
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
    assert SAMPLE_TIMES_GSE245324 == (0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0)
    assert SAMPLE_REPLICATES_GSE245324 == (1, 2, 3, 1, 2, 3, 1, 2, 3)


def test_transcript_structure_and_choice_path_properties() -> None:
    exons = ((100, 200), (300, 360), (500, 650))
    plus = _tx("T_plus", "G1", "chr1", "+", exons)
    minus = _tx("T_minus", "G1", "chr1", "-", exons)

    assert plus.spliced_length == 100 + 60 + 150
    assert minus.spliced_length == 310
    assert plus.transcription_ordered_exons() == exons
    assert minus.transcription_ordered_exons() == ((500, 650), (300, 360), (100, 200))

    skip = SplicingChoicePath(
        upstream_donor_pos=199,
        downstream_acceptor_pos=500,
        internal_segment=None,
        upstream_intron_nt=300,
        downstream_intron_nt=300,
    )
    include = SplicingChoicePath(
        upstream_donor_pos=199,
        downstream_acceptor_pos=500,
        internal_segment=(300, 360),
        upstream_intron_nt=100,
        downstream_intron_nt=140,
    )
    assert skip.has_internal is False
    assert skip.alt_exonic_nt == 0
    assert include.has_internal is True
    assert include.alt_exonic_nt == 60


# ---------------------------------------------------------------------------
# 2. Binary Splicing Event Parsing & Strand Polarity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("strand", ["+", "-"])
def test_tokenize_cassette_exon_strand_polarity(strand: str) -> None:
    tok = SplicingTokenizer()
    t0 = _tx("T0_skip", "G_CAS", "chr1", strand, ((100, 200), (500, 600)))
    t1 = _tx("T1_incl", "G_CAS", "chr1", strand, ((100, 200), (300, 360), (500, 600)))
    res = tok.tokenize_gene([t0, t1])

    assert isinstance(res, GeneTokenization)
    assert res.gene_id == "G_CAS"
    assert res.chrom == "chr1"
    assert res.strand == strand
    assert res.isoform_ids == ("T0_skip", "T1_incl")
    assert len(res.sites) == 1
    assert res.active_site_indices == (0,)
    assert res.active_pairs == ()
    assert res.design_rank == 2
    assert res.representation_mode == "site_level"
    assert res.nonbinary_events == ()
    assert res.intervening_exonic_nt is None

    assert res.b_binary.dtype == np.int64
    assert np.array_equal(res.b_binary, np.array([[0], [1]], dtype=np.int64))
    assert res.b_tilde.dtype == np.float64
    assert np.array_equal(res.b_tilde, np.array([[-0.5], [0.5]], dtype=np.float64))
    assert np.array_equal(res.b_tilde_active, res.b_tilde)
    assert res.p_tilde.shape == (2, 0)

    site = res.sites[0]
    assert isinstance(site, SplicingSiteToken)
    assert site.event_type == "cassette_exon"
    assert site.intron_span == (200, 500)
    assert site.choice_0.internal_segment is None
    assert site.choice_0.has_internal is False
    assert site.choice_0.alt_exonic_nt == 0
    assert site.choice_1.internal_segment == (300, 360)
    assert site.choice_1.has_internal is True
    assert site.choice_1.alt_exonic_nt == 60

    if strand == "+":
        assert site.choice_0.upstream_donor_pos == 199
        assert site.choice_0.downstream_acceptor_pos == 500
        assert site.choice_1.upstream_donor_pos == 199
        assert site.choice_1.downstream_acceptor_pos == 500
        assert site.choice_0.upstream_intron_nt == 300
        assert site.choice_0.downstream_intron_nt == 300
        assert site.choice_1.upstream_intron_nt == 100
        assert site.choice_1.downstream_intron_nt == 140
    else:
        assert site.choice_0.upstream_donor_pos == 500
        assert site.choice_0.downstream_acceptor_pos == 199
        assert site.choice_1.upstream_donor_pos == 500
        assert site.choice_1.downstream_acceptor_pos == 199
        assert site.choice_0.upstream_intron_nt == 300
        assert site.choice_0.downstream_intron_nt == 300
        assert site.choice_1.upstream_intron_nt == 140
        assert site.choice_1.downstream_intron_nt == 100


@pytest.mark.parametrize("strand", ["+", "-"])
def test_tokenize_mutually_exclusive_exons_strand_polarity(strand: str) -> None:
    tok = SplicingTokenizer()
    t_low = _tx("T_low", "G_MXE", "chr2", strand, ((100, 200), (300, 350), (700, 800)))
    t_high = _tx("T_high", "G_MXE", "chr2", strand, ((100, 200), (450, 520), (700, 800)))
    res = tok.tokenize_gene([t_low, t_high])

    assert len(res.sites) == 1
    assert res.representation_mode == "site_level"
    site = res.sites[0]
    assert site.event_type == "mutually_exclusive_exons"
    assert site.intron_span == (200, 700)

    if strand == "+":
        # 5'-proximal is (300, 350) -> b=0; 3'-proximal is (450, 520) -> b=1
        assert np.array_equal(res.b_binary, np.array([[0], [1]], dtype=np.int64))
        assert site.choice_0.internal_segment == (300, 350)
        assert site.choice_0.alt_exonic_nt == 50
        assert site.choice_0.upstream_donor_pos == 199
        assert site.choice_0.downstream_acceptor_pos == 700
        assert site.choice_0.upstream_intron_nt == 100
        assert site.choice_0.downstream_intron_nt == 350

        assert site.choice_1.internal_segment == (450, 520)
        assert site.choice_1.alt_exonic_nt == 70
        assert site.choice_1.upstream_intron_nt == 250
        assert site.choice_1.downstream_intron_nt == 180
    else:
        # On '-' strand, 5'-proximal is (450, 520) -> b=0; 3'-proximal is (300, 350) -> b=1
        assert np.array_equal(res.b_binary, np.array([[1], [0]], dtype=np.int64))
        assert site.choice_0.internal_segment == (450, 520)
        assert site.choice_0.alt_exonic_nt == 70
        assert site.choice_0.upstream_donor_pos == 700
        assert site.choice_0.downstream_acceptor_pos == 199
        assert site.choice_0.upstream_intron_nt == 180
        assert site.choice_0.downstream_intron_nt == 250

        assert site.choice_1.internal_segment == (300, 350)
        assert site.choice_1.alt_exonic_nt == 50
        assert site.choice_1.upstream_intron_nt == 350
        assert site.choice_1.downstream_intron_nt == 100


@pytest.mark.parametrize(
    "strand, short_exon, long_exon, expected_type, expected_ext",
    [
        ("+", (300, 350), (300, 390), "alt_5ss", (350, 390)),
        ("+", (300, 350), (260, 350), "alt_3ss", (260, 300)),
        ("-", (300, 350), (300, 390), "alt_3ss", (350, 390)),
        ("-", (300, 350), (260, 350), "alt_5ss", (260, 300)),
    ],
)
def test_tokenize_alt_5ss_and_alt_3ss_polarity(
    strand: str,
    short_exon: tuple[int, int],
    long_exon: tuple[int, int],
    expected_type: str,
    expected_ext: tuple[int, int],
) -> None:
    tok = SplicingTokenizer()
    t_short = _tx("T_short", "G_ALT", "chr3", strand, ((100, 200), short_exon, (600, 700)))
    t_long = _tx("T_long", "G_ALT", "chr3", strand, ((100, 200), long_exon, (600, 700)))
    res = tok.tokenize_gene([t_short, t_long])

    assert len(res.sites) == 1
    assert res.representation_mode == "site_level"
    assert np.array_equal(res.b_binary, np.array([[0], [1]], dtype=np.int64))
    assert np.array_equal(res.b_tilde, np.array([[-0.5], [0.5]], dtype=np.float64))

    site = res.sites[0]
    assert site.event_type == expected_type
    assert site.choice_0.internal_segment is None
    assert site.choice_0.has_internal is False
    assert site.choice_0.alt_exonic_nt == 0
    assert site.choice_1.internal_segment == expected_ext
    assert site.choice_1.has_internal is True
    assert site.choice_1.alt_exonic_nt == expected_ext[1] - expected_ext[0]

    assert site.choice_0.upstream_intron_nt > 0
    assert site.choice_0.downstream_intron_nt > 0
    assert site.choice_1.upstream_intron_nt > 0
    assert site.choice_1.downstream_intron_nt > 0
    if expected_type == "alt_5ss":
        assert site.choice_0.downstream_intron_nt - site.choice_1.downstream_intron_nt == site.choice_1.alt_exonic_nt
    else:
        assert site.choice_0.upstream_intron_nt - site.choice_1.upstream_intron_nt == site.choice_1.alt_exonic_nt


def test_tokenize_hnrnpd_like_fixture_and_canonical_reorder() -> None:
    """Synthetic minus-strand 2-cassette HNRNPD-like gene yielding PERM_HNRNPD and 563 nt."""
    tok = SplicingTokenizer()
    e_down = (82350000, 82350200)
    c1 = (82356536, 82356683)  # 147 nt (3'-most site on '-' strand -> sites[1])
    e_mid1 = (82360000, 82360300)  # 300 nt
    e_mid2 = (82365000, 82365263)  # 263 nt -> 300 + 263 = 563 nt
    c0 = (82371527, 82371584)  # 57 nt (5'-most site on '-' strand -> sites[0])
    e_up = (82375000, 82375200)

    # Order TCONS_00088023..26 so raw patterns are (01, 10, 11, 00) -> PERM_HNRNPD = (3, 1, 0, 2)
    structures = [
        _tx("TCONS_00088023", HNRNPD_GENE_ID, "chr4", "-", (e_down, c1, e_mid1, e_mid2, e_up)),
        _tx("TCONS_00088024", HNRNPD_GENE_ID, "chr4", "-", (e_down, e_mid1, e_mid2, c0, e_up)),
        _tx("TCONS_00088025", HNRNPD_GENE_ID, "chr4", "-", (e_down, c1, e_mid1, e_mid2, c0, e_up)),
        _tx("TCONS_00088026", HNRNPD_GENE_ID, "chr4", "-", (e_down, e_mid1, e_mid2, e_up)),
    ]

    res = tok.tokenize_gene(structures)
    assert len(res.sites) == 2
    assert res.sites[0].event_type == "cassette_exon"
    assert res.sites[1].event_type == "cassette_exon"
    assert res.sites[0].choice_1.internal_segment == c0
    assert res.sites[0].choice_1.alt_exonic_nt == 57
    assert res.sites[1].choice_1.internal_segment == c1
    assert res.sites[1].choice_1.alt_exonic_nt == 147
    # 5' -> 3' along '-' strand means higher genomic span first
    assert res.sites[0].intron_span[0] >= res.sites[1].intron_span[1]
    assert res.intervening_exonic_nt == 563
    assert res.active_site_indices == (0, 1)
    assert res.active_pairs == ((0, 1),)
    assert res.design_rank == 4
    assert res.representation_mode == "site_level"
    assert canonical_2x2_permutation(res.b_binary) == PERM_HNRNPD

    reordered = tok.tokenize_gene(structures, reorder_complete_2x2=True)
    expected_ids = tuple(res.isoform_ids[i] for i in PERM_HNRNPD)
    assert reordered.isoform_ids == expected_ids
    assert np.array_equal(reordered.b_binary, np.array(CANONICAL_2X2_PATTERNS, dtype=np.int64))
    assert np.array_equal(reordered.b_tilde, reordered.b_binary - 0.5)
    assert np.array_equal(reordered.p_tilde, reordered.b_tilde[:, 0:1] * reordered.b_tilde[:, 1:2])
    assert canonical_2x2_permutation(reordered.b_binary) == (0, 1, 2, 3)


def test_tokenize_actn4_like_fixture_and_canonical_reorder() -> None:
    """Synthetic plus-strand 2-MXE ACTN4-like gene yielding PERM_ACTN4 and 1518 nt."""
    tok = SplicingTokenizer()
    e_up = (10000, 10200)
    m0_0, m0_1 = (11000, 11086), (11500, 11586)  # 86/86 nt
    e_mid1, e_mid2, e_mid3 = (12000, 12500), (13000, 13500), (14000, 14518)  # 500 + 500 + 518 = 1518 nt
    m1_0, m1_1 = (15000, 15081), (15500, 15566)  # 81/66 nt
    e_down = (16000, 16200)

    # Order TCONS_00056962..65 so raw patterns are (11, 01, 10, 00) -> PERM_ACTN4 = (3, 2, 1, 0)
    structures = [
        _tx("TCONS_00056962", ACTN4_GENE_ID, "chr19", "+", (e_up, m0_1, e_mid1, e_mid2, e_mid3, m1_1, e_down)),
        _tx("TCONS_00056963", ACTN4_GENE_ID, "chr19", "+", (e_up, m0_0, e_mid1, e_mid2, e_mid3, m1_1, e_down)),
        _tx("TCONS_00056964", ACTN4_GENE_ID, "chr19", "+", (e_up, m0_1, e_mid1, e_mid2, e_mid3, m1_0, e_down)),
        _tx("TCONS_00056965", ACTN4_GENE_ID, "chr19", "+", (e_up, m0_0, e_mid1, e_mid2, e_mid3, m1_0, e_down)),
    ]

    res = tok.tokenize_gene(structures)
    assert len(res.sites) == 2
    assert res.sites[0].event_type == "mutually_exclusive_exons"
    assert res.sites[1].event_type == "mutually_exclusive_exons"
    assert res.sites[0].intron_span[1] <= res.sites[1].intron_span[0]
    assert res.intervening_exonic_nt == 1518
    assert res.active_site_indices == (0, 1)
    assert res.active_pairs == ((0, 1),)
    assert res.design_rank == 4
    assert res.representation_mode == "site_level"
    assert canonical_2x2_permutation(res.b_binary) == PERM_ACTN4

    reordered = tok.tokenize_gene(structures, reorder_complete_2x2=True)
    expected_ids = tuple(res.isoform_ids[i] for i in PERM_ACTN4)
    assert reordered.isoform_ids == expected_ids
    assert np.array_equal(reordered.b_binary, np.array(CANONICAL_2X2_PATTERNS, dtype=np.int64))
    assert canonical_2x2_permutation(reordered.b_binary) == (0, 1, 2, 3)


def test_tokenize_nonbinary_fallbacks_and_zero_dropped_transcripts() -> None:
    tok = SplicingTokenizer()

    # 1. terminal_5utr (+ strand first exon TSS difference)
    res_5utr = tok.tokenize_gene(
        [
            _tx("T1", "G_5UTR", "chr1", "+", ((100, 200), (400, 500))),
            _tx("T2", "G_5UTR", "chr1", "+", ((140, 200), (400, 500))),
        ]
    )
    assert res_5utr.representation_mode == "isoform_level"
    assert res_5utr.isoform_ids == ("T1", "T2")
    assert any(ev.event_type == "terminal_5utr" for ev in res_5utr.nonbinary_events)
    assert all(isinstance(ev, NonBinaryEvent) for ev in res_5utr.nonbinary_events)

    # 2. terminal_3utr (+ strand last exon TTS difference)
    res_3utr = tok.tokenize_gene(
        [
            _tx("T1", "G_3UTR", "chr1", "+", ((100, 200), (400, 500))),
            _tx("T2", "G_3UTR", "chr1", "+", ((100, 200), (400, 620))),
        ]
    )
    assert res_3utr.representation_mode == "isoform_level"
    assert res_3utr.isoform_ids == ("T1", "T2")
    assert any(ev.event_type == "terminal_3utr" for ev in res_3utr.nonbinary_events)

    # 2b. Minus-strand terminal_5utr (high-coord end differs) & terminal_3utr (low-coord start differs)
    res_minus_5utr = tok.tokenize_gene(
        [
            _tx("T1", "G_M5", "chr1", "-", ((100, 200), (400, 500))),
            _tx("T2", "G_M5", "chr1", "-", ((100, 200), (400, 580))),
        ]
    )
    assert res_minus_5utr.representation_mode == "isoform_level"
    assert any(ev.event_type == "terminal_5utr" for ev in res_minus_5utr.nonbinary_events)

    res_minus_3utr = tok.tokenize_gene(
        [
            _tx("T1", "G_M3", "chr1", "-", ((100, 200), (400, 500))),
            _tx("T2", "G_M3", "chr1", "-", ((40, 200), (400, 500))),
        ]
    )
    assert res_minus_3utr.representation_mode == "isoform_level"
    assert any(ev.event_type == "terminal_3utr" for ev in res_minus_3utr.nonbinary_events)

    # 3. intron_retention (one isoform retains intron between two constitutive exons)
    res_ir = tok.tokenize_gene(
        [
            _tx("T1", "G_IR", "chr1", "+", ((100, 200), (300, 400), (600, 700))),
            _tx("T2", "G_IR", "chr1", "+", ((100, 400), (600, 700))),
        ]
    )
    assert res_ir.representation_mode == "isoform_level"
    assert res_ir.isoform_ids == ("T1", "T2")
    assert any(ev.event_type == "intron_retention" for ev in res_ir.nonbinary_events)

    # 4. multiway_internal (3 mutually exclusive internal exons at one locus)
    res_mw = tok.tokenize_gene(
        [
            _tx("T1", "G_MW", "chr1", "+", ((100, 200), (300, 350), (800, 900))),
            _tx("T2", "G_MW", "chr1", "+", ((100, 200), (420, 470), (800, 900))),
            _tx("T3", "G_MW", "chr1", "+", ((100, 200), (540, 590), (800, 900))),
        ]
    )
    assert res_mw.representation_mode == "isoform_level"
    assert res_mw.isoform_ids == ("T1", "T2", "T3")
    assert any(ev.event_type == "multiway_internal" for ev in res_mw.nonbinary_events)


def test_tokenize_mixed_binary_plus_utr_duplicate_rows_and_single_isoform() -> None:
    tok = SplicingTokenizer()

    # K_g = 3 where T2 and T3 share the cassette exon choice but differ in terminal_3utr
    res_dup = tok.tokenize_gene(
        [
            _tx("T1", "G_MIX", "chr5", "+", ((100, 200), (500, 600))),
            _tx("T2", "G_MIX", "chr5", "+", ((100, 200), (300, 360), (500, 600))),
            _tx("T3", "G_MIX", "chr5", "+", ((100, 200), (300, 360), (500, 680))),
        ]
    )
    assert res_dup.isoform_ids == ("T1", "T2", "T3")
    assert len(res_dup.sites) == 1
    assert res_dup.sites[0].event_type == "cassette_exon"
    assert res_dup.representation_mode == "isoform_level"
    assert any(ev.event_type == "terminal_3utr" for ev in res_dup.nonbinary_events)

    # K_g = 1 single-isoform gene
    res_single = tok.tokenize_gene([_tx("T_only", "G_ONE", "chr5", "+", ((100, 200), (500, 600)))])
    assert res_single.isoform_ids == ("T_only",)
    assert res_single.sites == ()
    assert res_single.b_binary.shape == (1, 0)
    assert res_single.b_tilde.shape == (1, 0)
    assert res_single.b_tilde_active.shape == (1, 0)
    assert res_single.p_tilde.shape == (1, 0)
    assert res_single.design_rank == 1
    assert res_single.representation_mode == "isoform_level"
    assert res_single.intervening_exonic_nt is None


# ---------------------------------------------------------------------------
# 3. Label-Swap Negation, Rank Masking P_g, and Adapters (M07-C3)
# ---------------------------------------------------------------------------


def test_swap_site_label_negates_site_and_pair_columns_without_mutation() -> None:
    tok = SplicingTokenizer()
    e_up, c0, e_mid, c1, e_down = (100, 200), (300, 350), (450, 600), (700, 760), (900, 1000)
    orig = tok.tokenize_gene(
        [
            _tx("T00", "G_SWAP", "chr1", "+", (e_up, e_mid, e_down)),
            _tx("T10", "G_SWAP", "chr1", "+", (e_up, c0, e_mid, e_down)),
            _tx("T01", "G_SWAP", "chr1", "+", (e_up, e_mid, c1, e_down)),
            _tx("T11", "G_SWAP", "chr1", "+", (e_up, c0, e_mid, c1, e_down)),
        ]
    )
    orig_b_copy = orig.b_tilde.copy()
    orig_p_copy = orig.p_tilde.copy()

    swapped_0 = tok.swap_site_label(orig, 0)
    # Original remains untouched
    assert np.array_equal(orig.b_tilde, orig_b_copy)
    assert np.array_equal(orig.p_tilde, orig_p_copy)

    assert np.max(np.abs(swapped_0.b_tilde[:, 0] + orig.b_tilde[:, 0])) < 1e-15
    assert np.max(np.abs(swapped_0.b_tilde[:, 1] - orig.b_tilde[:, 1])) < 1e-15
    assert np.max(np.abs(swapped_0.p_tilde + orig.p_tilde)) < 1e-15
    assert np.array_equal(swapped_0.b_binary[:, 0], 1 - orig.b_binary[:, 0])
    assert np.array_equal(swapped_0.b_binary[:, 1], orig.b_binary[:, 1])
    assert swapped_0.sites[0].choice_0 == orig.sites[0].choice_1
    assert swapped_0.sites[0].choice_1 == orig.sites[0].choice_0
    assert swapped_0.sites[1] == orig.sites[1]

    # Double swap is an exact involution
    roundtrip = tok.swap_site_label(swapped_0, 0)
    assert np.array_equal(roundtrip.b_binary, orig.b_binary)
    assert np.array_equal(roundtrip.b_tilde, orig.b_tilde)
    assert np.array_equal(roundtrip.p_tilde, orig.p_tilde)
    assert roundtrip.sites == orig.sites

    # 3-site gene: swapping site 1 negates pairs containing 1 and preserves pair (0, 2)
    e0, s0, e1, s1, e2, s2, e3 = (100, 200), (300, 340), (450, 550), (650, 690), (800, 900), (1000, 1040), (1150, 1250)
    three_site_txs = []
    for b0 in (0, 1):
        for b1 in (0, 1):
            for b2 in (0, 1):
                ex = [e0]
                if b0:
                    ex.append(s0)
                ex.append(e1)
                if b1:
                    ex.append(s1)
                ex.append(e2)
                if b2:
                    ex.append(s2)
                ex.append(e3)
                three_site_txs.append(_tx(f"T_{b0}{b1}{b2}", "G_3S", "chr1", "+", tuple(ex)))
    tok3 = tok.tokenize_gene(three_site_txs)
    assert len(tok3.sites) == 3
    assert tok3.active_pairs == ((0, 1), (0, 2), (1, 2))
    swapped3_1 = tok.swap_site_label(tok3, 1)
    for col, pair in enumerate(tok3.active_pairs):
        if 1 in pair:
            assert np.max(np.abs(swapped3_1.p_tilde[:, col] + tok3.p_tilde[:, col])) < 1e-15
        else:
            assert np.max(np.abs(swapped3_1.p_tilde[:, col] - tok3.p_tilde[:, col])) < 1e-15


def test_swap_site_label_out_of_range_raises_index_error() -> None:
    tok = SplicingTokenizer()
    res_1 = tok.tokenize_gene(
        [
            _tx("T0", "G1", "chr1", "+", ((100, 200), (500, 600))),
            _tx("T1", "G1", "chr1", "+", ((100, 200), (300, 350), (500, 600))),
        ]
    )
    for bad in (-1, -2, 1, 5):
        with pytest.raises(IndexError):
            tok.swap_site_label(res_1, bad)

    res_0 = tok.tokenize_gene([_tx("T_only", "G0", "chr1", "+", ((100, 200), (500, 600)))])
    with pytest.raises(IndexError):
        tok.swap_site_label(res_0, 0)


def test_compute_active_sites_and_pairs_complete_incomplete_collinear_and_xor() -> None:
    # Complete 2x2: K_g = 4 -> M_act = 2, P_act = 1, design_rank = 4
    b_complete = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], dtype=np.int64)
    act_sites, act_pairs, p_tilde, rank = compute_active_sites_and_pairs(b_complete)
    assert act_sites == (0, 1)
    assert act_pairs == ((0, 1),)
    assert p_tilde.shape == (4, 1)
    assert rank == 4
    assert np.linalg.matrix_rank(_design_matrix(b_complete[:, act_sites] - 0.5, p_tilde)) == rank

    # Incomplete 2x2: K_g = 3, patterns (00, 10, 01) -> active_pairs == (), design_rank = 3
    b_incomplete = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.int64)
    act_sites, act_pairs, p_tilde, rank = compute_active_sites_and_pairs(b_incomplete)
    assert act_sites == (0, 1)
    assert act_pairs == ()
    assert p_tilde.shape == (3, 0)
    assert rank == 3
    assert 1 + len(act_sites) + len(act_pairs) == rank <= 3

    # Collinear site columns (site 1 = 1 - site 0, site 2 = constant 0, site 3 independent)
    b_collinear = np.array(
        [
            [0, 1, 0, 0],
            [1, 0, 0, 0],
            [0, 1, 0, 1],
            [1, 0, 0, 1],
        ],
        dtype=np.int64,
    )
    act_sites, act_pairs, p_tilde, rank = compute_active_sites_and_pairs(b_collinear)
    assert act_sites == (0, 3)
    assert act_pairs == ((0, 3),)
    assert p_tilde.shape == (4, 1)
    assert rank == 4
    assert 1 + len(act_sites) + len(act_pairs) == rank <= 4

    # Adversarial XOR 3-site K_g = 4: b2 = b0 XOR b1 -> all 3 main effects active, pair (0,1) collinear with b2
    b_xor = np.array(
        [
            [0, 0, 0],
            [1, 0, 1],
            [0, 1, 1],
            [1, 1, 0],
        ],
        dtype=np.int64,
    )
    act_sites, act_pairs, p_tilde, rank = compute_active_sites_and_pairs(b_xor)
    assert act_sites == (0, 1, 2)
    assert act_pairs == ()
    assert p_tilde.shape == (4, 0)
    assert rank == 4
    assert 1 + len(act_sites) + len(act_pairs) == rank <= 4

    # M_g = 0
    b_empty = np.zeros((3, 0), dtype=np.int64)
    act_sites, act_pairs, p_tilde, rank = compute_active_sites_and_pairs(b_empty)
    assert act_sites == ()
    assert act_pairs == ()
    assert p_tilde.shape == (3, 0)
    assert rank == 1


def test_centered_adapter_2x2_and_exact_log_odds_recovery() -> None:
    l_tilde, l_tilde_inv = centered_adapter_2x2()
    expected_l = np.array(
        [
            [-1.0, -1.0, 0.0],
            [0.0, -1.0, -0.5],
            [-1.0, 0.0, -0.5],
        ],
        dtype=np.float64,
    )
    expected_l_inv = np.array(
        [
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [1.0, -1.0, -1.0],
        ],
        dtype=np.float64,
    )
    assert l_tilde.dtype == np.float64
    assert l_tilde_inv.dtype == np.float64
    assert np.array_equal(l_tilde, expected_l)
    assert np.array_equal(l_tilde_inv, expected_l_inv)
    assert np.max(np.abs(l_tilde @ l_tilde_inv - np.eye(3))) < 1e-15
    assert np.max(np.abs(l_tilde_inv @ l_tilde - np.eye(3))) < 1e-15

    # Exhaustive corners + random interior points across [-10, 10]^3
    rng = np.random.default_rng(42)
    corners = np.array(
        [[h1, h2, j] for h1 in (-10.0, 0.0, 10.0) for h2 in (-10.0, 0.0, 10.0) for j in (-10.0, 0.0, 10.0)],
        dtype=np.float64,
    )
    interior = rng.uniform(-10.0, 10.0, size=(100, 3))
    phis = np.vstack([corners, interior])

    z = phi_to_reference_logits_2x2(phis)
    assert isinstance(z, np.ndarray)
    assert z.shape == phis.shape
    phi_rec = reference_logits_to_phi_2x2(z)
    assert isinstance(phi_rec, np.ndarray)
    assert np.max(np.abs(phi_rec - phis)) < 1e-14

    # Single 1D vector check + direct softmax log-odds identities
    z_single = phi_to_reference_logits_2x2(phis[0])
    assert z_single.shape == (3,)
    assert np.max(np.abs(reference_logits_to_phi_2x2(z_single) - phis[0])) < 1e-14

    full_logits = np.concatenate([z, np.zeros((z.shape[0], 1), dtype=np.float64)], axis=-1)
    log_pi = _log_softmax_np(full_logits)  # order: (00, 10, 01, 11)
    h1_obs = 0.5 * (log_pi[:, 1] + log_pi[:, 3] - log_pi[:, 0] - log_pi[:, 2])
    h2_obs = 0.5 * (log_pi[:, 2] + log_pi[:, 3] - log_pi[:, 0] - log_pi[:, 1])
    j_obs = log_pi[:, 3] + log_pi[:, 0] - log_pi[:, 1] - log_pi[:, 2]
    assert np.max(np.abs(h1_obs - phis[:, 0])) < 1e-14
    assert np.max(np.abs(h2_obs - phis[:, 1])) < 1e-14
    assert np.max(np.abs(j_obs - phis[:, 2])) < 1e-14


def test_adapter_torch_tensors_and_autograd() -> None:
    l_tilde, l_tilde_inv = centered_adapter_2x2()
    phi_np = np.array([[1.25, -2.5, 0.75], [-3.0, 4.0, -1.5]], dtype=np.float64)
    phi_t = torch.tensor(phi_np, dtype=torch.float64, requires_grad=True)

    z_t = phi_to_reference_logits_2x2(phi_t)
    assert isinstance(z_t, torch.Tensor)
    assert z_t.requires_grad is True
    assert z_t.shape == (2, 3)

    phi_rec_t = reference_logits_to_phi_2x2(z_t)
    assert isinstance(phi_rec_t, torch.Tensor)
    assert torch.max(torch.abs(phi_rec_t - phi_t)).item() < 1e-14

    loss = (z_t * torch.tensor([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]], dtype=torch.float64)).sum()
    loss.backward()
    assert phi_t.grad is not None
    expected_grad = np.array([[1.0, -2.0, 0.5], [0.25, 1.5, -1.0]]) @ l_tilde
    assert np.max(np.abs(phi_t.grad.detach().numpy() - expected_grad)) < 1e-14

    jac = torch.autograd.functional.jacobian(
        lambda x: reference_logits_to_phi_2x2(x),
        torch.tensor([0.3, -0.7, 1.1], dtype=torch.float64),
    )
    assert np.max(np.abs(jac.numpy() - l_tilde_inv)) < 1e-14


def test_build_reference_adapter_complete_and_incomplete() -> None:
    # Complete 2x2 must match centered_adapter_2x2
    b_2x2 = np.array([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5], [0.5, 0.5]], dtype=np.float64)
    p_2x2 = np.array([[0.25], [-0.25], [-0.25], [0.25]], dtype=np.float64)
    l_2x2, l_inv_2x2 = build_reference_adapter(b_2x2, p_2x2)
    l_ref, l_inv_ref = centered_adapter_2x2()
    assert np.max(np.abs(l_2x2 - l_ref)) < 1e-15
    assert np.max(np.abs(l_inv_2x2 - l_inv_ref)) < 1e-15

    # Incomplete 2x2: K_g = 3, patterns (00, 10, 01), P_act = 0
    b_inc = np.array([[-0.5, -0.5], [0.5, -0.5], [-0.5, 0.5]], dtype=np.float64)
    p_inc = np.zeros((3, 0), dtype=np.float64)
    l_inc, l_inv_inc = build_reference_adapter(b_inc, p_inc)
    assert l_inc.shape == (2, 2)
    assert l_inv_inc.shape == (2, 2)
    assert np.max(np.abs(l_inv_inc @ l_inc - np.eye(2))) < 1e-14
    assert np.max(np.abs(l_inc @ l_inv_inc - np.eye(2))) < 1e-14

    # General tall case: K_g = 4, M_act = 1, P_act = 0
    b_tall = np.array([[-0.5], [0.5], [-0.5], [0.5]], dtype=np.float64)
    p_tall = np.zeros((4, 0), dtype=np.float64)
    l_tall, l_inv_tall = build_reference_adapter(b_tall, p_tall)
    assert l_tall.shape == (3, 1)
    assert l_inv_tall.shape == (1, 3)
    assert np.max(np.abs(l_inv_tall @ l_tall - np.eye(1))) < 1e-14


def test_reorder_read_likelihoods_and_isoform_array() -> None:
    dense4 = np.array(
        [
            [0.1, 0.2, 0.3, 0.4],
            [0.0, 0.5, 0.0, 0.25],
            [0.8, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    rec4 = ReadLikelihoods("G_HNRNPD", "day0_1", 0.0, 1, sparse.csr_array(dense4))
    reordered4 = reorder_read_likelihoods(rec4, PERM_HNRNPD)
    validate_dataset([reordered4], {"G_HNRNPD": 4})
    assert reordered4.a.dtype == np.float64
    assert np.array_equal(reordered4.a.toarray(), dense4[:, list(PERM_HNRNPD)])
    assert np.array_equal(rec4.a.toarray(), dense4)  # non-destructive

    # (R, 5) with trailing UNK column preserved
    dense5 = np.hstack([dense4, np.array([[0.9], [0.0], [0.15]], dtype=np.float64)])
    rec5 = ReadLikelihoods("G_ACTN4", "day3_2", 3.0, 2, sparse.csr_array(dense5))
    reordered5 = reorder_read_likelihoods(rec5, PERM_ACTN4, keep_trailing_unk=True)
    validate_dataset([reordered5], {"G_ACTN4": 5})
    expected5 = np.hstack([dense4[:, list(PERM_ACTN4)], dense5[:, 4:5]])
    assert np.array_equal(reordered5.a.toarray(), expected5)
    assert (reordered5.gene_id, reordered5.sample_id, reordered5.time, reordered5.replicate) == (
        "G_ACTN4",
        "day3_2",
        3.0,
        2,
    )

    # Empty (0, 5) CSR matrix
    rec_empty = ReadLikelihoods("G_EMPTY", "day0_1", 0.0, 1, sparse.csr_array((0, 5), dtype=np.float64))
    reordered_empty = reorder_read_likelihoods(rec_empty, PERM_HNRNPD, keep_trailing_unk=True)
    assert reordered_empty.a.shape == (0, 5)

    # Array reordering across 1D, 2D axis=-1, and 2D axis=0
    arr_1d = np.array([10.0, 20.0, 30.0, 40.0])
    assert np.array_equal(reorder_isoform_array(arr_1d, PERM_HNRNPD), arr_1d[list(PERM_HNRNPD)])

    arr_2d_unk = np.array([[1.0, 2.0, 3.0, 4.0, 99.0], [5.0, 6.0, 7.0, 8.0, 88.0]])
    got_last = reorder_isoform_array(arr_2d_unk, PERM_ACTN4, axis=-1, keep_trailing_unk=True)
    assert np.array_equal(got_last[:, :4], arr_2d_unk[:, list(PERM_ACTN4)])
    assert np.array_equal(got_last[:, 4], arr_2d_unk[:, 4])

    got_axis0 = reorder_isoform_array(arr_2d_unk.T, PERM_HNRNPD, axis=0, keep_trailing_unk=True)
    assert np.array_equal(got_axis0[:4, :], arr_2d_unk.T[list(PERM_HNRNPD), :])
    assert np.array_equal(got_axis0[4, :], arr_2d_unk.T[4, :])


# ---------------------------------------------------------------------------
# 4. Mode A Marginalization & Mode B Guard
# ---------------------------------------------------------------------------


def test_project_read_tokens_mode_a_marginalization_truncation_and_mode_b_guard() -> None:
    tok = SplicingTokenizer()
    e_up, c0, e_mid, c1, e_down = (100, 200), (300, 350), (450, 600), (700, 760), (900, 1000)
    res = tok.tokenize_gene(
        [
            _tx("T00", "G_MODEA", "chr1", "+", (e_up, e_mid, e_down)),
            _tx("T10", "G_MODEA", "chr1", "+", (e_up, c0, e_mid, e_down)),
            _tx("T01", "G_MODEA", "chr1", "+", (e_up, e_mid, c1, e_down)),
            _tx("T11", "G_MODEA", "chr1", "+", (e_up, c0, e_mid, c1, e_down)),
        ],
        reorder_complete_2x2=True,
    )
    s0 = res.sites[0].site_id
    s1 = res.sites[1].site_id

    # 1. Both sites observed -> exact sum of chosen log-likelihoods
    obs_both = {s0: (-1.2, -0.3), s1: (-0.5, -2.1)}
    got_both = tok.project_read_tokens_mode_a(obs_both, res)
    want_both = np.array([-1.2 - 0.5, -0.3 - 0.5, -1.2 - 2.1, -0.3 - 2.1], dtype=np.float64)
    assert got_both.dtype == np.float64
    assert np.max(np.abs(got_both - want_both)) < 1e-15

    # 2. Unseen Site 4 token is marginalized cleanly (0.0 offset)
    obs_with_site4 = {**obs_both, "novel_site_4_de_novo": (-4.5, -0.05)}
    got_site4 = tok.project_read_tokens_mode_a(obs_with_site4, res)
    assert np.array_equal(got_site4, got_both)

    # 3. 5'-truncated read misses s0 -> s0 contributes 0.0 across all K_g isoforms
    obs_trunc = {s1: (-0.5, -2.1)}
    span = np.array([-0.1, -0.2, -0.3, -0.4], dtype=np.float64)
    got_trunc = tok.project_read_tokens_mode_a(obs_trunc, res, span_loglik=span)
    want_trunc = span + np.array([-0.5, -0.5, -2.1, -2.1], dtype=np.float64)
    assert np.max(np.abs(got_trunc - want_trunc)) < 1e-15

    # 3b. Empty observations and M_g == 0 gene
    assert np.array_equal(tok.project_read_tokens_mode_a({}, res), np.zeros(4, dtype=np.float64))
    assert np.array_equal(tok.project_read_tokens_mode_a({}, res, span_loglik=span), span)
    res_m0 = tok.tokenize_gene([_tx("T_only", "G_M0", "chr1", "+", ((100, 200), (500, 600)))])
    assert np.array_equal(
        tok.project_read_tokens_mode_a({"unseen_site": (-1.0, -2.0)}, res_m0),
        np.zeros(1, dtype=np.float64),
    )

    # 4. Mode B raises NotImplementedError
    with pytest.raises(NotImplementedError):
        tok.project_read_tokens_mode_a(obs_both, res, mode="B")


# ---------------------------------------------------------------------------
# 5. GFF Parsing, Cohort Hygiene, UNK Decomposition, .npz IO, M6 Table
# ---------------------------------------------------------------------------


def test_parse_gff_structures_coordinates_and_filters(tmp_path: Path) -> None:
    gff = tmp_path / "test.gff.gz"
    lines = [
        "# header comment\n",
        'chr1\tPacBio\ttranscript\t101\t600\t.\t+\t.\ttranscript_id "TX1"; gene_id "G1";\n',
        'chr1\tPacBio\texon\t501\t600\t.\t+\t.\ttranscript_id "TX1"; gene_id "G1";\n',
        'chr1\tPacBio\texon\t101\t200\t.\t+\t.\ttranscript_id "TX1"; gene_id "G1";\n',
        'chr1\tPacBio\tCDS\t120\t580\t.\t+\t.\ttranscript_id "TX1"; gene_id "G1";\n',
        'chr8\tPacBio\texon\t1001\t1200\t.\t-\t.\ttranscript_id "TX2"; gene_id "G2";\n',
    ]
    with gzip.open(gff, "wt", encoding="utf-8") as fh:
        fh.writelines(lines)

    all_st = parse_gff_structures(gff)
    assert set(all_st.keys()) == {"TX1", "TX2"}
    assert all_st["TX1"].exons == ((100, 200), (500, 600))
    assert all_st["TX1"].strand == "+"
    assert all_st["TX2"].exons == ((1000, 1200),)
    assert all_st["TX2"].chrom == "chr8"
    assert all_st["TX2"].strand == "-"

    by_gene = parse_gff_structures(gff, target_genes={"G2"})
    assert set(by_gene.keys()) == {"TX2"}

    by_tx = parse_gff_structures(gff, target_transcripts={"TX1"})
    assert set(by_tx.keys()) == {"TX1"}

    assert parse_gff_structures(gff, target_genes=set()) == {}


@pytest.mark.parametrize(
    "chrom, m2_split, expected",
    [
        ("chr8", "none", True),
        ("8", "none", True),
        ("chr9", "tuning", True),
        ("9", "none", True),
        ("chr18", "none", True),
        ("18", "none", True),
        ("chr1", "reporting", True),
        ("chr19", "reporting", True),
        ("chr1", "tuning", False),
        ("chr1", "none", False),
        ("chr4", "none", False),
        ("chr80", "none", False),
        ("chr18_random", "none", False),
    ],
)
def test_is_confirmation_gene_exact_boundaries(chrom: str, m2_split: str, expected: bool) -> None:
    assert is_confirmation_gene(chrom, m2_split) is expected


def test_build_layer_a_cohort_hygiene_unk_decomposition_and_masking(tmp_path: Path) -> None:
    structures = [
        # 1. Development gene with UNK (sub-5% Isoform + Artifact + missing raw_counts tx)
        _tx("TX_DEV_A", "G_DEV_UNK", "chr1", "+", ((100, 200), (500, 600))),
        _tx("TX_DEV_B", "G_DEV_UNK", "chr1", "+", ((100, 200), (300, 350), (500, 600))),
        _tx("TX_DEV_SUB5", "G_DEV_UNK", "chr1", "+", ((100, 200), (380, 420), (500, 600))),
        _tx("TX_DEV_ART", "G_DEV_UNK", "chr1", "+", ((100, 250), (500, 600))),
        _tx("TX_DEV_MISSING", "G_DEV_UNK", "chr1", "+", ((100, 180), (500, 600))),
        # 2. Development gene without UNK (m2 tuning)
        _tx("TX_NOUNK_1", "G_DEV_NO_UNK", "chr2", "+", ((100, 200), (500, 600))),
        _tx("TX_NOUNK_2", "G_DEV_NO_UNK", "chr2", "+", ((100, 200), (300, 350), (500, 600))),
        # 3. Exact boundary 20 reads/sample -> usable
        _tx("TX_20_A", "G_EXACT_20", "chr3", "+", ((100, 200), (500, 600))),
        _tx("TX_20_B", "G_EXACT_20", "chr3", "+", ((100, 200), (300, 350), (500, 600))),
        # 4. Excluded: 19 reads in one sample (< 20)
        _tx("TX_19_A", "G_FAIL_19", "chr3", "+", ((100, 200), (500, 600))),
        _tx("TX_19_B", "G_FAIL_19", "chr3", "+", ((100, 200), (300, 350), (500, 600))),
        # 5. Excluded: only 1 token (C_g == 1)
        _tx("TX_SINGLE", "G_FAIL_1TOK", "chr3", "+", ((100, 200), (500, 600))),
        # 6. Excluded: zero known Day-0 >=5% Isoform (only Artifact dominates Day-0)
        _tx("TX_NOISO_LOW", "G_FAIL_NOISO", "chr3", "+", ((100, 200), (500, 600))),
        _tx("TX_NOISO_ART", "G_FAIL_NOISO", "chr3", "+", ((100, 200), (300, 350), (500, 600))),
        # 7. Confirmation by chr8
        _tx("TX_C8_A", "G_CONF_CHR8", "chr8", "-", ((100, 200), (500, 600))),
        _tx("TX_C8_B", "G_CONF_CHR8", "chr8", "-", ((100, 200), (300, 350), (500, 600))),
        _tx("TX_C8_ART", "G_CONF_CHR8", "chr8", "-", ((100, 250), (500, 600))),
        # 8. Confirmation by m2 reporting on chr1
        _tx("TX_REP_A", "G_CONF_REP", "chr1", "+", ((100, 200), (500, 600))),
        _tx("TX_REP_B", "G_CONF_REP", "chr1", "+", ((100, 200), (300, 350), (500, 600))),
        # 9. Layer B case study gene HNRNPD (development split, encoder_train_excluded=True)
        _tx("TX_HN_A", HNRNPD_GENE_ID, "chr4", "-", ((100, 200), (500, 600))),
        _tx("TX_HN_B", HNRNPD_GENE_ID, "chr4", "-", ((100, 200), (300, 350), (500, 600))),
    ]
    classifications = {
        "TX_DEV_A": ("Isoform", "full-splice_match"),
        "TX_DEV_B": ("Isoform", "novel_in_catalog"),
        "TX_DEV_SUB5": ("Isoform", "full-splice_match"),
        "TX_DEV_ART": ("Artifact", "intergenic"),
        "TX_DEV_MISSING": ("Isoform", "full-splice_match"),
        "TX_NOUNK_1": ("Isoform", "full-splice_match"),
        "TX_NOUNK_2": ("Isoform", "novel_in_catalog"),
        "TX_20_A": ("Isoform", "full-splice_match"),
        "TX_20_B": ("Isoform", "novel_in_catalog"),
        "TX_19_A": ("Isoform", "full-splice_match"),
        "TX_19_B": ("Isoform", "novel_in_catalog"),
        "TX_SINGLE": ("Isoform", "full-splice_match"),
        "TX_NOISO_LOW": ("Isoform", "full-splice_match"),
        "TX_NOISO_ART": ("Artifact", "genic"),
        "TX_C8_A": ("Isoform", "full-splice_match"),
        "TX_C8_B": ("Isoform", "novel_in_catalog"),
        "TX_C8_ART": ("Artifact", "genic"),
        "TX_REP_A": ("Isoform", "full-splice_match"),
        "TX_REP_B": ("Isoform", "novel_in_catalog"),
        "TX_HN_A": ("Isoform", "full-splice_match"),
        "TX_HN_B": ("Isoform", "novel_in_catalog"),
    }
    counts = {
        # G_DEV_UNK: Day-0 total = 3*(40 + 30 + 1 + 15 + 0) = 258; share_SUB5 = 3/258 < 0.05
        "TX_DEV_A": [40, 40, 40, 20, 20, 20, 10, 10, 10],
        "TX_DEV_B": [30, 30, 30, 30, 30, 30, 35, 35, 35],
        "TX_DEV_SUB5": [1, 1, 1, 15, 15, 15, 25, 25, 25],
        "TX_DEV_ART": [15, 15, 15, 10, 10, 10, 5, 5, 5],
        # TX_DEV_MISSING intentionally omitted from counts.csv.gz -> 0.0 across all 9 samples
        "TX_NOUNK_1": [30, 30, 30, 25, 25, 25, 20, 20, 20],
        "TX_NOUNK_2": [20, 20, 20, 25, 25, 25, 30, 30, 30],
        "TX_20_A": [12, 12, 12, 12, 12, 12, 10, 10, 10],
        "TX_20_B": [8, 8, 8, 8, 8, 8, 10, 10, 10],
        "TX_19_A": [12, 12, 12, 12, 12, 12, 10, 10, 10],
        "TX_19_B": [8, 8, 8, 8, 8, 8, 10, 9, 10],  # sample day5_2 total = 19 < 20
        "TX_SINGLE": [50] * 9,
        "TX_NOISO_LOW": [1, 1, 1, 10, 10, 10, 10, 10, 10],
        "TX_NOISO_ART": [50] * 9,  # 50/51 > 98% Artifact -> Isoform share < 5%
        "TX_C8_A": [25, 25, 25, 10, 10, 10, 5, 5, 5],
        "TX_C8_B": [15, 15, 15, 30, 30, 30, 35, 35, 35],
        "TX_C8_ART": [5, 5, 5, 7, 7, 7, 9, 9, 9],
        "TX_REP_A": [30] * 9,
        "TX_REP_B": [30] * 9,
        "TX_HN_A": [40] * 9,
        "TX_HN_B": [40] * 9,
    }
    m2_splits = {"G_DEV_NO_UNK": "tuning", "G_CONF_REP": "reporting"}

    paths = _write_cohort_files(
        tmp_path,
        structures=structures,
        classifications=classifications,
        counts=counts,
        m2_splits=m2_splits,
    )
    cohort = build_layer_a_cohort(**paths)

    assert isinstance(cohort, LayerACohort)
    assert cohort.sample_ids == SAMPLE_COLUMNS_GSE245324
    assert np.array_equal(cohort.sample_times, np.array(SAMPLE_TIMES_GSE245324, dtype=np.float64))
    assert np.array_equal(cohort.sample_replicates, np.array(SAMPLE_REPLICATES_GSE245324, dtype=np.int64))
    assert cohort.confirmation_targets_masked is True
    assert cohort.min_sample_reads == 20
    assert cohort.min_day0_isoform_share == 0.05

    gene_ids = [g.gene_id for g in cohort.genes]
    assert gene_ids == sorted(gene_ids)
    assert set(gene_ids) == {
        HNRNPD_GENE_ID,
        "G_CONF_CHR8",
        "G_CONF_REP",
        "G_DEV_NO_UNK",
        "G_DEV_UNK",
        "G_EXACT_20",
    }
    by_gene = {g.gene_id: g for g in cohort.genes}

    # Check G_DEV_UNK
    g_dev = by_gene["G_DEV_UNK"]
    assert isinstance(g_dev, GeneCohortRecord)
    assert g_dev.split == "development"
    assert g_dev.m2_split == "none"
    assert g_dev.is_encoder_train_excluded is False
    assert g_dev.targets_masked is False
    assert g_dev.has_unk is True
    assert g_dev.isoform_ids == ("TX_DEV_A", "TX_DEV_B")
    assert g_dev.token_names == ("TX_DEV_A", "TX_DEV_B", "UNK")
    assert g_dev.u_transcript_ids == ("TX_DEV_ART", "TX_DEV_MISSING", "TX_DEV_SUB5")
    assert g_dev.day0_oov_observed_tx_count == 2  # TX_DEV_MISSING has 0 Day-0 counts
    assert g_dev.day0_unk_artifact_count == pytest.approx(45.0, abs=1e-12)
    assert g_dev.day0_unk_isoform_count == pytest.approx(3.0, abs=1e-12)
    assert np.all(np.isfinite(g_dev.token_counts))
    assert np.allclose(g_dev.unk_artifact_counts + g_dev.unk_isoform_counts, g_dev.token_counts[:, -1], atol=1e-12)
    assert np.isclose(g_dev.token_counts[0].sum(), 86.0, atol=1e-12)
    assert np.isclose(g_dev.token_counts[6].sum(), 75.0, atol=1e-12)
    assert np.allclose(g_dev.day0_pooled_counts, np.array([120.0, 90.0, 48.0]), atol=1e-12)

    # Check G_DEV_NO_UNK
    g_nounk = by_gene["G_DEV_NO_UNK"]
    assert g_nounk.m2_split == "tuning"
    assert g_nounk.has_unk is False
    assert g_nounk.token_names == ("TX_NOUNK_1", "TX_NOUNK_2")
    assert g_nounk.u_transcript_ids == ()
    assert np.all(g_nounk.unk_artifact_counts == 0.0)
    assert np.all(g_nounk.unk_isoform_counts == 0.0)

    # Check confirmation chr8 masking
    g_c8 = by_gene["G_CONF_CHR8"]
    assert g_c8.split == "confirmation"
    assert g_c8.is_encoder_train_excluded is True
    assert g_c8.targets_masked is True
    assert np.all(np.isfinite(g_c8.token_counts[:3]))
    assert np.all(np.isnan(g_c8.token_counts[3:9]))
    assert np.all(np.isfinite(g_c8.unk_artifact_counts[:3]))
    assert np.all(np.isnan(g_c8.unk_artifact_counts[3:9]))
    assert np.all(np.isfinite(g_c8.unk_isoform_counts[:3]))
    assert np.all(np.isnan(g_c8.unk_isoform_counts[3:9]))
    assert np.all(np.isfinite(g_c8.day0_pooled_counts))
    assert g_c8.day0_unk_artifact_count == pytest.approx(15.0, abs=1e-12)

    # Check confirmation m2_split=reporting on chr1
    g_rep = by_gene["G_CONF_REP"]
    assert g_rep.split == "confirmation"
    assert g_rep.m2_split == "reporting"
    assert g_rep.is_encoder_train_excluded is True
    assert g_rep.targets_masked is True
    assert np.all(np.isnan(g_rep.token_counts[3:9]))

    # Check HNRNPD development split but encoder_train_excluded=True
    g_hn = by_gene[HNRNPD_GENE_ID]
    assert g_hn.split == "development"
    assert g_hn.is_encoder_train_excluded is True
    assert g_hn.targets_masked is False
    assert np.all(np.isfinite(g_hn.token_counts))

    # Unmasked build keeps Day-3/5 finite when explicitly requested
    unmasked = build_layer_a_cohort(**paths, mask_confirmation_targets=False)
    assert unmasked.confirmation_targets_masked is False
    c8_unmasked = next(g for g in unmasked.genes if g.gene_id == "G_CONF_CHR8")
    assert c8_unmasked.targets_masked is False
    assert np.all(np.isfinite(c8_unmasked.token_counts))


def test_save_and_load_layer_a_cohort_pickle_free_roundtrip(tmp_path: Path) -> None:
    structures = [
        _tx("T1", "G_DEV", "chr1", "+", ((100, 200), (500, 600))),
        _tx("T2", "G_DEV", "chr1", "+", ((100, 200), (300, 350), (500, 600))),
        _tx("T3", "G_DEV", "chr1", "+", ((100, 250), (500, 600))),
        _tx("T4", "G_CONF", "chr8", "-", ((100, 200), (500, 600))),
        _tx("T5", "G_CONF", "chr8", "-", ((100, 200), (300, 350), (500, 600))),
    ]
    classifications = {
        "T1": ("Isoform", "full-splice_match"),
        "T2": ("Isoform", "novel_in_catalog"),
        "T3": ("Artifact", "intergenic"),
        "T4": ("Isoform", "full-splice_match"),
        "T5": ("Isoform", "novel_in_catalog"),
    }
    counts = {
        "T1": [30.0] * 9,
        "T2": [25.0] * 9,
        "T3": [10.0] * 9,
        "T4": [20.0] * 9,
        "T5": [20.0] * 9,
    }
    paths = _write_cohort_files(
        tmp_path,
        structures=structures,
        classifications=classifications,
        counts=counts,
        m2_splits={},
    )
    cohort = build_layer_a_cohort(**paths)
    npz_path = tmp_path / "layer_a_cohort.npz"
    save_layer_a_cohort(npz_path, cohort)

    # Must load cleanly with allow_pickle=False (zero object arrays)
    with np.load(npz_path, allow_pickle=False) as raw:
        assert len(raw.files) > 0

    loaded = load_layer_a_cohort(npz_path)
    assert loaded.sample_ids == cohort.sample_ids
    assert np.array_equal(loaded.sample_times, cohort.sample_times)
    assert np.array_equal(loaded.sample_replicates, cohort.sample_replicates)
    assert loaded.confirmation_targets_masked == cohort.confirmation_targets_masked
    assert loaded.min_sample_reads == cohort.min_sample_reads
    assert loaded.min_day0_isoform_share == cohort.min_day0_isoform_share
    assert len(loaded.genes) == len(cohort.genes)

    for want, got in zip(cohort.genes, loaded.genes, strict=True):
        assert got.gene_id == want.gene_id
        assert got.chrom == want.chrom
        assert got.strand == want.strand
        assert got.split == want.split
        assert got.m2_split == want.m2_split
        assert got.is_encoder_train_excluded == want.is_encoder_train_excluded
        assert got.isoform_ids == want.isoform_ids
        assert got.has_unk == want.has_unk
        assert got.token_names == want.token_names
        assert got.u_transcript_ids == want.u_transcript_ids
        assert np.array_equal(got.token_counts, want.token_counts, equal_nan=True)
        assert np.array_equal(got.unk_artifact_counts, want.unk_artifact_counts, equal_nan=True)
        assert np.array_equal(got.unk_isoform_counts, want.unk_isoform_counts, equal_nan=True)
        assert np.array_equal(got.day0_pooled_counts, want.day0_pooled_counts)
        assert got.day0_unk_artifact_count == want.day0_unk_artifact_count
        assert got.day0_unk_isoform_count == want.day0_unk_isoform_count
        assert got.day0_oov_observed_tx_count == want.day0_oov_observed_tx_count
        assert got.targets_masked == want.targets_masked


def test_build_m6_site_feasibility_table_with_and_without_asrk(tmp_path: Path) -> None:
    structures = [
        # G1: complete 2x2 cassette gene
        _tx("G1_00", "G1", "chr1", "+", ((100, 200), (450, 550), (800, 900))),
        _tx("G1_10", "G1", "chr1", "+", ((100, 200), (300, 350), (450, 550), (800, 900))),
        _tx("G1_01", "G1", "chr1", "+", ((100, 200), (450, 550), (650, 700), (800, 900))),
        _tx("G1_11", "G1", "chr1", "+", ((100, 200), (300, 350), (450, 550), (650, 700), (800, 900))),
        # G2: single cassette gene
        _tx("G2_0", "G2", "chr2", "-", ((100, 200), (500, 600))),
        _tx("G2_1", "G2", "chr2", "-", ((100, 200), (300, 350), (500, 600))),
        # G3: isoform_level terminal_3utr gene
        _tx("G3_a", "G3", "chr8", "+", ((100, 200), (400, 500))),
        _tx("G3_b", "G3", "chr8", "+", ((100, 200), (400, 650))),
    ]
    gff_path = tmp_path / "ann.gff.gz"
    _write_gtf_gz(gff_path, structures)

    m2_path = tmp_path / "m2-shortlist.tsv"
    with m2_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(
            [
                "gene_id",
                "split",
                "n_isoforms",
                "expression_tercile",
                "mean_count",
                "min_sample_count",
                "pilot_reads",
                "pilot_ambiguous_reads",
                "ambiguous_share",
                "all_fsm",
                "ulicevic_dtu",
                "isoform_ids",
            ]
        )
        writer.writerow(["G1", "tuning", "4", "high", "200.0", "100.0", "80", "40", "0.5", "true", "false", "G1_00,G1_01,G1_10,G1_11"])

    m6_path = tmp_path / "m6-gene-set.tsv"
    with m6_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["gene_id", "source", "m2_split", "n_isoforms", "isoform_ids", "isoform_lengths", "mean_count", "min_sample_count", "ambiguous_share"])
        writer.writerow(["G1", "shortlist", "tuning", "4", "G1_00,G1_01,G1_10,G1_11", "300,350,350,400", "200.0", "100.0", "0.5"])
        writer.writerow(["G2", "panel", "none", "2", "G2_0,G2_1", "200,250", "120.0", "60.0", "0.4"])
        writer.writerow(["G3", "panel", "none", "2", "G3_a,G3_b", "200,350", "90.0", "45.0", "0.3"])

    rows_no_asrk = build_m6_site_feasibility_table(
        m6_gene_set_path=m6_path,
        gff_path=gff_path,
        m2_shortlist_path=m2_path,
        asrk_npz_path=None,
    )
    assert isinstance(rows_no_asrk, list)
    assert len(rows_no_asrk) == 3
    assert all(isinstance(r, dict) and all(isinstance(k, str) for k in r) for r in rows_no_asrk)
    assert {r["gene_id"] for r in rows_no_asrk} == {"G1", "G2", "G3"}
    assert len({frozenset(r.keys()) for r in rows_no_asrk}) == 1
    by_g = {r["gene_id"]: r for r in rows_no_asrk}
    assert by_g["G1"]["representation_mode"] == "site_level"
    assert by_g["G2"]["representation_mode"] == "site_level"
    assert by_g["G3"]["representation_mode"] == "isoform_level"

    # With synthetic ReadLikelihoods archive
    asrk_path = tmp_path / "stage2.likelihoods.npz"
    records = [
        ReadLikelihoods("G1", "s0", 0.0, 1, sparse.csr_array(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.5, 0.5, 0.0]]))),
        ReadLikelihoods("G2", "s0", 0.0, 1, sparse.csr_array(np.array([[0.8, 0.2]]))),
        ReadLikelihoods("G3", "s0", 0.0, 1, sparse.csr_array(np.array([[0.5, 0.5]]))),
    ]
    save_dataset(asrk_path, records, {"G1": 4, "G2": 2, "G3": 2})

    rows_with_asrk = build_m6_site_feasibility_table(
        m6_gene_set_path=m6_path,
        gff_path=gff_path,
        m2_shortlist_path=m2_path,
        asrk_npz_path=asrk_path,
    )
    assert len(rows_with_asrk) == 3
    assert {r["gene_id"] for r in rows_with_asrk} == {"G1", "G2", "G3"}


# ---------------------------------------------------------------------------
# 6. Error Boundaries (Contract §4)
# ---------------------------------------------------------------------------


def test_tokenize_gene_error_boundaries() -> None:
    tok = SplicingTokenizer()

    with pytest.raises(ValueError):
        tok.tokenize_gene([])

    with pytest.raises(ValueError):
        tok.tokenize_gene(
            [
                _tx("DUP", "G1", "chr1", "+", ((100, 200), (400, 500))),
                _tx("DUP", "G1", "chr1", "+", ((100, 200), (300, 350), (400, 500))),
            ]
        )

    with pytest.raises(ValueError):
        tok.tokenize_gene(
            [
                _tx("T1", "G1", "chr1", "+", ((100, 200), (400, 500))),
                _tx("T2", "G2", "chr1", "+", ((100, 200), (400, 500))),
            ]
        )

    with pytest.raises(ValueError):
        tok.tokenize_gene(
            [
                _tx("T1", "G1", "chr1", "+", ((100, 200), (400, 500))),
                _tx("T2", "G1", "chr2", "+", ((100, 200), (400, 500))),
            ]
        )

    with pytest.raises(ValueError):
        tok.tokenize_gene(
            [
                _tx("T1", "G1", "chr1", "+", ((100, 200), (400, 500))),
                _tx("T2", "G1", "chr1", "-", ((100, 200), (400, 500))),
            ]
        )

    for bad_exons in (
        (),
        ((-1, 100), (200, 300)),
        ((100, 100), (200, 300)),
        ((200, 100), (300, 400)),
        ((100, 250), (200, 350)),
        ((300, 400), (100, 200)),
    ):
        with pytest.raises(ValueError):
            tok.tokenize_gene([_tx("T_bad", "G1", "chr1", "+", bad_exons)])


def test_canonical_2x2_permutation_and_reorder_error_boundaries() -> None:
    for bad_b in (
        np.zeros((3, 2), dtype=np.int64),
        np.zeros((4, 3), dtype=np.int64),
        np.array([[0, 0], [0, 0], [0, 1], [1, 1]], dtype=np.int64),
        np.array([[0, 0], [1, 0], [0, 1], [2, 1]], dtype=np.int64),
    ):
        with pytest.raises(ValueError):
            canonical_2x2_permutation(bad_b)

    rec4 = ReadLikelihoods("G", "s", 0.0, 1, sparse.csr_array(np.ones((2, 4))))
    for bad_perm in ((0, 1, 2, 2), (0, 1, 2, 4), (-1, 0, 1, 2), (0, 1)):
        with pytest.raises(ValueError):
            reorder_read_likelihoods(rec4, bad_perm)
        with pytest.raises(ValueError):
            reorder_isoform_array(np.ones((2, 4)), bad_perm)

    rec5 = ReadLikelihoods("G", "s", 0.0, 1, sparse.csr_array(np.ones((2, 5))))
    with pytest.raises(ValueError):
        reorder_read_likelihoods(rec5, (0, 1, 2, 3), keep_trailing_unk=False)

    rec6 = ReadLikelihoods("G", "s", 0.0, 1, sparse.csr_array(np.ones((2, 6))))
    with pytest.raises(ValueError):
        reorder_read_likelihoods(rec6, (0, 1, 2, 3), keep_trailing_unk=True)

    with pytest.raises(ValueError):
        reorder_isoform_array(np.ones((2, 5)), (0, 1, 2, 3), keep_trailing_unk=False)


def test_adapter_and_mode_a_error_boundaries() -> None:
    for bad_arr in (
        np.zeros((2,), dtype=np.float64),
        np.zeros((4,), dtype=np.float64),
        np.array([1.0, np.nan, 0.0], dtype=np.float64),
        np.array([1.0, np.inf, 0.0], dtype=np.float64),
        torch.zeros((2,), dtype=torch.float64),
        torch.tensor([1.0, float("nan"), 0.0], dtype=torch.float64),
        torch.tensor([1.0, float("-inf"), 0.0], dtype=torch.float64),
    ):
        with pytest.raises(ValueError):
            phi_to_reference_logits_2x2(bad_arr)
        with pytest.raises(ValueError):
            reference_logits_to_phi_2x2(bad_arr)

    tok = SplicingTokenizer()
    res = tok.tokenize_gene(
        [
            _tx("T0", "G", "chr1", "+", ((100, 200), (500, 600))),
            _tx("T1", "G", "chr1", "+", ((100, 200), (300, 350), (500, 600))),
        ]
    )
    sid = res.sites[0].site_id

    with pytest.raises(ValueError):
        tok.project_read_tokens_mode_a({sid: (-0.5, -1.0)}, res, mode="C")  # type: ignore[arg-type]

    with pytest.raises(ValueError):
        tok.project_read_tokens_mode_a({sid: (-0.5, -1.0)}, res, span_loglik=np.zeros((3,)))

    with pytest.raises(ValueError):
        tok.project_read_tokens_mode_a({sid: (-0.5, -1.0)}, res, span_loglik=np.array([0.0, np.nan]))

    with pytest.raises(ValueError):
        tok.project_read_tokens_mode_a({sid: (np.nan, -1.0)}, res)

    with pytest.raises(ValueError):
        tok.project_read_tokens_mode_a({sid: (0.0, -np.inf)}, res)


def test_build_layer_a_cohort_error_boundaries(tmp_path: Path) -> None:
    structures = [
        _tx("T1", "G1", "chr1", "+", ((100, 200), (500, 600))),
        _tx("T2", "G1", "chr1", "+", ((100, 200), (300, 350), (500, 600))),
    ]
    classifications = {
        "T1": ("Isoform", "full-splice_match"),
        "T2": ("Isoform", "novel_in_catalog"),
    }
    counts = {"T1": [30.0] * 9, "T2": [30.0] * 9}

    # 1. Wrong sample header
    bad_hdr_dir = tmp_path / "bad_hdr"
    bad_hdr_dir.mkdir()
    paths_hdr = _write_cohort_files(
        bad_hdr_dir,
        structures=structures,
        classifications=classifications,
        counts=counts,
        m2_splits={},
        count_headers=("day0_1", "day0_2", "day0_3", "day3_1", "day3_2", "day3_3", "day5_1", "day5_2", "WRONG"),
    )
    with pytest.raises(ValueError):
        build_layer_a_cohort(**paths_hdr)

    # 2. Negative count
    bad_neg_dir = tmp_path / "bad_neg"
    bad_neg_dir.mkdir()
    paths_neg = _write_cohort_files(
        bad_neg_dir,
        structures=structures,
        classifications=classifications,
        counts={"T1": [30.0] * 8 + [-1.0], "T2": [30.0] * 9},
        m2_splits={},
    )
    with pytest.raises(ValueError):
        build_layer_a_cohort(**paths_neg)

    # 2b. Non-finite count
    bad_nan_dir = tmp_path / "bad_nan"
    bad_nan_dir.mkdir()
    paths_nan = _write_cohort_files(
        bad_nan_dir,
        structures=structures,
        classifications=classifications,
        counts={"T1": [30.0] * 8 + [float("nan")], "T2": [30.0] * 9},
        m2_splits={},
    )
    with pytest.raises(ValueError):
        build_layer_a_cohort(**paths_nan)

    # 3. Missing classification row for a transcript in tx2gene
    bad_cls_dir = tmp_path / "bad_cls"
    bad_cls_dir.mkdir()
    paths_cls = _write_cohort_files(
        bad_cls_dir,
        structures=structures,
        classifications={"T1": ("Isoform", "full-splice_match")},
        counts=counts,
        m2_splits={},
    )
    with pytest.raises(ValueError):
        build_layer_a_cohort(**paths_cls)

    # 4. Missing GFF chromosome/strand for a transcript in tx2gene
    bad_gff_dir = tmp_path / "bad_gff"
    bad_gff_dir.mkdir()
    paths_gff = _write_cohort_files(
        bad_gff_dir,
        structures=structures,
        classifications=classifications,
        counts=counts,
        m2_splits={},
        tx2gene_rows=[("T1", "G1"), ("T2", "G1"), ("T_ORPHAN", "G1")],
    )
    with pytest.raises(ValueError):
        build_layer_a_cohort(**paths_gff)
