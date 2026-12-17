"""Independent blind contract verification suite for ``read2iso.forecast.features``."""

from __future__ import annotations

import gzip
from pathlib import Path

import numpy as np
import pytest
import torch

import read2iso.forecast  # noqa: F401
from read2iso.forecast.features import (
    ANCHOR_EXONIC_BP,
    ANCHOR_INTRONIC_BP,
    ANCHOR_WINDOW_BP,
    CANONICAL_RBP_MOTIFS,
    D_ISO0B,
    D_MOTIF,
    DAY0_GENE_CONTEXT_NAMES,
    FORBIDDEN_SQANTI_COLUMNS,
    FORBIDDEN_SQANTI_PREFIXES,
    SAFE_SQANTI_FEATURE_SOURCE_COLUMNS,
    SITE_MOTIF_FEATURE_NAMES,
    TIER0A_FEATURE_NAMES,
    TIER0B_ISO_FEATURE_NAMES,
    GeneFeatureBundle,
    IndexedFasta,
    MotifScannerEncoder,
    SiteChoiceWindows,
    SitePairWindows,
    assert_no_leaked_columns,
    build_gene_feature_bundle,
    collate_site_windows,
    compute_choice_motif_vector,
    compute_day0_gene_context,
    encode_dna_onehot,
    extract_choice_windows,
    extract_site_windows,
    extract_tier0a_isoform_features,
    extract_tier0b_isoform_features,
    is_forbidden_feature_column,
    load_safe_sqanti_annotations,
    reverse_complement_dna,
)
from read2iso.tokenizer import (
    GeneCohortRecord,
    SplicingChoicePath,
    SplicingTokenizer,
    TranscriptStructure,
)

EXPECTED_FORBIDDEN_COLUMNS = frozenset(
    {
        "FL",
        "iso_exp",
        "gene_exp",
        "ratio_exp",
        "min_cov",
        "min_sample_cov",
        "min_cov_pos",
        "sd_cov",
        "ratio_TSS",
    }
)


def _safe_sqanti_row(
    isoform: str,
    *,
    length: str = "1200",
    exons: str = "3",
    structural_category: str = "full-splice_match",
    coding: str = "coding",
    cds_length: str = "600",
    cds_start: str = "101",
    cds_end: str = "700",
    predicted_nmd: str = "FALSE",
    within_cage_peak: str = "TRUE",
    within_polya_site: str = "TRUE",
    polya_motif_found: str = "TRUE",
    filter_result: str = "Isoform",
) -> dict[str, str]:
    return {
        "isoform": isoform,
        "length": length,
        "exons": exons,
        "structural_category": structural_category,
        "coding": coding,
        "CDS_length": cds_length,
        "CDS_start": cds_start,
        "CDS_end": cds_end,
        "predicted_NMD": predicted_nmd,
        "within_CAGE_peak": within_cage_peak,
        "within_polyA_site": within_polya_site,
        "polyA_motif_found": polya_motif_found,
        "filter_result": filter_result,
    }


def _write_fasta_and_fai(tmp_path: Path, contigs: dict[str, str], line_width: int = 50) -> tuple[Path, Path]:
    fa_path = tmp_path / "test_genome.fa"
    fai_path = tmp_path / "test_genome.fa.fai"
    fai_lines: list[str] = []
    byte_offset = 0
    with fa_path.open("wb") as fa_handle:
        for name, seq in contigs.items():
            header = f">{name}\n".encode("ascii")
            fa_handle.write(header)
            byte_offset += len(header)
            seq_start_offset = byte_offset
            for i in range(0, len(seq), line_width):
                chunk = (seq[i : i + line_width] + "\n").encode("ascii")
                fa_handle.write(chunk)
                byte_offset += len(chunk)
            eff_line_bases = min(line_width, len(seq)) if len(seq) > 0 else 0
            eff_line_bytes = eff_line_bases + 1 if eff_line_bases > 0 else 1
            fai_lines.append(f"{name}\t{len(seq)}\t{seq_start_offset}\t{eff_line_bases}\t{eff_line_bytes}\n")
    fai_path.write_text("".join(fai_lines), encoding="ascii")
    return fa_path, fai_path


def _make_background_dna(length: int) -> str:
    """Create deterministic motif-free background DNA ('ACGT' repeat contains zero CANONICAL_RBP_MOTIFS)."""
    pattern = "ACGT"
    return (pattern * ((length // len(pattern)) + 1))[:length]


def _set_slice(buf: list[str], start0: int, seq: str) -> None:
    for offset, base in enumerate(seq):
        buf[start0 + offset] = base


def _map_exons_to_minus(exons: tuple[tuple[int, int], ...], chrom_len: int) -> tuple[tuple[int, int], ...]:
    mapped = [(chrom_len - e0, chrom_len - s0) for s0, e0 in exons]
    mapped.sort()
    return tuple(mapped)


def _assert_site_choice_windows_close(a: SiteChoiceWindows, b: SiteChoiceWindows, atol: float = 1e-15) -> None:
    assert a.upstream_5ss.shape == (4, ANCHOR_WINDOW_BP)
    assert a.internal_3ss.shape == (4, ANCHOR_WINDOW_BP)
    assert a.internal_5ss.shape == (4, ANCHOR_WINDOW_BP)
    assert a.downstream_3ss.shape == (4, ANCHOR_WINDOW_BP)
    assert a.scalar_struct.shape == (4,)
    assert np.max(np.abs(a.upstream_5ss - b.upstream_5ss)) <= atol
    assert np.max(np.abs(a.internal_3ss - b.internal_3ss)) <= atol
    assert np.max(np.abs(a.internal_5ss - b.internal_5ss)) <= atol
    assert np.max(np.abs(a.downstream_3ss - b.downstream_3ss)) <= atol
    assert np.max(np.abs(a.scalar_struct - b.scalar_struct)) <= atol


def _make_cassette_exon_plus_pair() -> tuple[str, tuple[TranscriptStructure, ...]]:
    """Construct a synthetic '+' strand cassette-exon gene with canonical GT...AG splice sites."""
    chrom_len = 2000
    buf = list(_make_background_dna(chrom_len))
    # Exon 1: [300, 400), Exon 2 (cassette): [800, 900), Exon 3: [1300, 1400)
    # Donor after Exon 1 at pos=399 -> intronic starts at 400: GT
    _set_slice(buf, 400, "GT")
    # Acceptor before Exon 2 at pos=800 -> intronic [-2..-1] is [798, 800): AG
    _set_slice(buf, 798, "AG")
    # Donor after Exon 2 at pos=899 -> intronic starts at 900: GT
    _set_slice(buf, 900, "GT")
    # Acceptor before Exon 3 at pos=1300 -> intronic [-2..-1] is [1298, 1300): AG
    _set_slice(buf, 1298, "AG")
    seq = "".join(buf)
    t_skip = TranscriptStructure("tx_0", "g1", "chr1", "+", ((300, 400), (1300, 1400)))
    t_incl = TranscriptStructure("tx_1", "g1", "chr1", "+", ((300, 400), (800, 900), (1300, 1400)))
    return seq, (t_skip, t_incl)


def test_schema_constants_and_safeguard_s1_dimensions() -> None:
    """Verify Safeguard S1 dimensions and pinned feature schema constants."""
    assert FORBIDDEN_SQANTI_COLUMNS == EXPECTED_FORBIDDEN_COLUMNS
    assert FORBIDDEN_SQANTI_PREFIXES == ("FL.",)
    assert len(SAFE_SQANTI_FEATURE_SOURCE_COLUMNS) == 13
    assert len(TIER0A_FEATURE_NAMES) == 14
    assert len(DAY0_GENE_CONTEXT_NAMES) == 4
    assert D_ISO0B == 16
    assert len(TIER0B_ISO_FEATURE_NAMES) == D_ISO0B == 16
    assert D_MOTIF == 24
    assert len(SITE_MOTIF_FEATURE_NAMES) == D_MOTIF == 24
    assert ANCHOR_EXONIC_BP == 30
    assert ANCHOR_INTRONIC_BP == 150
    assert ANCHOR_WINDOW_BP == 180
    assert set(CANONICAL_RBP_MOTIFS.keys()) == {"RBFOX", "PTBP", "NOVA", "HNRNPD", "SRSF"}
    assert "TGCATG" in CANONICAL_RBP_MOTIFS["RBFOX"]
    assert "CTCTCT" in CANONICAL_RBP_MOTIFS["PTBP"]
    assert "TCAT" in CANONICAL_RBP_MOTIFS["NOVA"]
    assert "ATTTA" in CANONICAL_RBP_MOTIFS["HNRNPD"]
    assert "GAAGA" in CANONICAL_RBP_MOTIFS["SRSF"]


@pytest.mark.parametrize("col", sorted(EXPECTED_FORBIDDEN_COLUMNS))
def test_is_forbidden_feature_column_exact_list(col: str) -> None:
    """Every column in FORBIDDEN_SQANTI_COLUMNS (including whitespace-padded) is flagged."""
    assert is_forbidden_feature_column(col) is True
    assert is_forbidden_feature_column(f"  {col}  ") is True


@pytest.mark.parametrize("col", ["FL.day0_1", "FL.day3_2", "FL.day5_3", "FL.custom", " FL.extra "])
def test_is_forbidden_feature_column_fl_prefixes(col: str) -> None:
    """Any FL.* column triggers the leak guard."""
    assert is_forbidden_feature_column(col) is True


def test_safe_columns_pass_leak_guard() -> None:
    """Safe structural SQANTI3 columns pass both single and batch leak checks."""
    for col in SAFE_SQANTI_FEATURE_SOURCE_COLUMNS:
        assert is_forbidden_feature_column(col) is False
    assert is_forbidden_feature_column("FL_safe_tag") is False
    assert_no_leaked_columns(SAFE_SQANTI_FEATURE_SOURCE_COLUMNS)


def test_assert_no_leaked_columns_lists_all_offenders() -> None:
    """assert_no_leaked_columns raises ValueError naming every leaked column."""
    with pytest.raises(ValueError, match="iso_exp"):
        assert_no_leaked_columns(["isoform", "iso_exp", "length"])

    with pytest.raises(ValueError) as exc_info:
        assert_no_leaked_columns(["isoform", "FL.day3_2", "ratio_TSS", "sd_cov"])
    msg = str(exc_info.value)
    assert "FL.day3_2" in msg
    assert "ratio_TSS" in msg
    assert "sd_cov" in msg


def test_load_safe_sqanti_annotations_filters_safe_and_rejects_forbidden(tmp_path: Path) -> None:
    """load_safe_sqanti_annotations strips forbidden columns from disk and rejects forbidden requests."""
    header = list(SAFE_SQANTI_FEATURE_SOURCE_COLUMNS) + ["FL.day0_1", "FL.day3_2", "FL.day5_3", "iso_exp", "ratio_TSS"]
    row_a = [_safe_sqanti_row("txA")[c] for c in SAFE_SQANTI_FEATURE_SOURCE_COLUMNS] + ["10", "20", "30", "12.5", "0.9"]
    row_b = [_safe_sqanti_row("txB", coding="non_coding", cds_length="NA", cds_start="NA", cds_end="NA")[c] for c in SAFE_SQANTI_FEATURE_SOURCE_COLUMNS] + [
        "1",
        "2",
        "3",
        "1.1",
        "0.2",
    ]
    tsv_text = "\t".join(header) + "\n" + "\t".join(row_a) + "\n" + "\t".join(row_b) + "\n"

    txt_path = tmp_path / "sqanti.txt"
    txt_path.write_text(tsv_text, encoding="utf-8")
    loaded = load_safe_sqanti_annotations(txt_path)
    assert set(loaded.keys()) == {"txA", "txB"}
    assert set(loaded["txA"].keys()) == set(SAFE_SQANTI_FEATURE_SOURCE_COLUMNS)
    assert "FL.day3_2" not in loaded["txA"]
    assert "iso_exp" not in loaded["txA"]

    gz_path = tmp_path / "sqanti.txt.gz"
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz_handle:
        gz_handle.write(tsv_text)
    loaded_gz = load_safe_sqanti_annotations(gz_path)
    assert loaded_gz == loaded

    for bad_col in [*sorted(EXPECTED_FORBIDDEN_COLUMNS), "FL.day0_1", "FL.day3_2", "FL.day5_3", "FL.custom"]:
        with pytest.raises(ValueError, match=bad_col.replace(".", r"\.")):
            load_safe_sqanti_annotations(txt_path, requested_columns=("isoform", bad_col))


@pytest.mark.parametrize("bad_col", [*sorted(EXPECTED_FORBIDDEN_COLUMNS), "FL.day0_1", "FL.day3_2", "FL.day5_3", "FL.custom"])
def test_extract_tier0a_rejects_leaked_column_in_row_dicts(bad_col: str) -> None:
    """extract_tier0a_isoform_features rejects any sqanti_rows mapping containing a forbidden column."""
    row = _safe_sqanti_row("tx1")
    row[bad_col] = "42.0"
    with pytest.raises(ValueError, match=bad_col.replace(".", r"\.")):
        extract_tier0a_isoform_features(["tx1"], {"tx1": row})


def test_extract_tier0a_coding_noncoding_flags_and_centering() -> None:
    """Verify Tier 0a coding vs non-coding NA->0.0 handling, flags, categories, and zero-mean centering."""
    rows = {
        "tx_cod": _safe_sqanti_row(
            "tx_cod",
            length="1000",
            exons="4",
            structural_category="full-splice_match",
            coding="coding",
            cds_length="600",
            cds_start="101",
            cds_end="700",
            predicted_nmd="TRUE",
            within_cage_peak="TRUE",
            within_polya_site="FALSE",
            polya_motif_found="TRUE",
        ),
        "tx_nc": _safe_sqanti_row(
            "tx_nc",
            length="500",
            exons="2",
            structural_category="novel_in_catalog",
            coding="non_coding",
            cds_length="NA",
            cds_start="NA",
            cds_end="NA",
            predicted_nmd="NA",
            within_cage_peak="FALSE",
            within_polya_site="TRUE",
            polya_motif_found="NA",
        ),
        "tx_nnc": _safe_sqanti_row(
            "tx_nnc",
            length="800",
            exons="3",
            structural_category="novel_not_in_catalog",
            coding="coding",
            cds_length="800",
            cds_start="1",
            cds_end="800",
            predicted_nmd="FALSE",
            within_cage_peak="FALSE",
            within_polya_site="FALSE",
            polya_motif_found="FALSE",
        ),
    }
    raw, centered = extract_tier0a_isoform_features(["tx_cod", "tx_nc", "tx_nnc"], rows)
    assert raw.shape == (3, 14)
    assert centered.shape == (3, 14)
    assert raw.dtype == np.float64
    assert centered.dtype == np.float64
    assert np.all(np.isfinite(raw))
    assert np.max(np.abs(centered.mean(axis=0))) < 1e-15
    assert np.max(np.abs(centered - (raw - raw.mean(axis=0, keepdims=True)))) < 1e-15

    idx = {name: i for i, name in enumerate(TIER0A_FEATURE_NAMES)}
    # Coding isoform tx_cod
    assert np.isclose(raw[0, idx["log_length"]], np.log(1000.0), atol=1e-15)
    assert np.isclose(raw[0, idx["log_exons"]], np.log(4.0), atol=1e-15)
    assert raw[0, idx["is_coding"]] == 1.0
    assert np.isclose(raw[0, idx["log1p_cds_length"]], np.log1p(600.0), atol=1e-15)
    assert raw[0, idx["log1p_utr5_length"]] > 0.0
    assert raw[0, idx["log1p_utr3_length"]] > 0.0
    assert raw[0, idx["predicted_nmd"]] == 1.0
    assert raw[0, idx["cat_fsm"]] == 1.0
    assert raw[0, idx["cat_ism"]] == 0.0
    assert raw[0, idx["cat_nic"]] == 0.0
    assert raw[0, idx["cat_nnc"]] == 0.0
    assert raw[0, idx["within_cage_peak"]] == 1.0
    assert raw[0, idx["within_polya_site"]] == 0.0
    assert raw[0, idx["polya_motif_found"]] == 1.0

    # Non-coding isoform tx_nc: NA CDS/UTR/NMD map strictly to 0.0 paired with is_coding == 0.0
    assert raw[1, idx["is_coding"]] == 0.0
    assert raw[1, idx["log1p_cds_length"]] == 0.0
    assert raw[1, idx["log1p_utr5_length"]] == 0.0
    assert raw[1, idx["log1p_utr3_length"]] == 0.0
    assert raw[1, idx["predicted_nmd"]] == 0.0
    assert raw[1, idx["cat_nic"]] == 1.0
    assert raw[1, idx["within_polya_site"]] == 1.0
    assert raw[1, idx["polya_motif_found"]] == 0.0

    # Full-span coding isoform tx_nnc: zero 5'/3' UTR lengths
    assert raw[2, idx["is_coding"]] == 1.0
    assert raw[2, idx["log1p_utr5_length"]] == 0.0
    assert raw[2, idx["log1p_utr3_length"]] == 0.0
    assert raw[2, idx["cat_nnc"]] == 1.0


def test_extract_tier0b_isoform_features_mono_and_multi_exonic() -> None:
    """Verify Safeguard S1 16D Tier 0b isoform schema on mono-exonic and multi-exonic transcripts."""
    chrom_len = 1200
    buf = list(_make_background_dna(chrom_len))
    # Mono-exonic transcript on [50, 150) filled with pure AT and one RBFOX motif "TGCATG"
    _set_slice(buf, 50, "AT" * 50)
    _set_slice(buf, 80, "TGCATG")

    # Multi-exonic transcript: Exon 1 [300, 350) (pure GC), Intron 1 [350, 600) (250 nt, AT + GT..AG + PPT),
    # Exon 2 [600, 650) (pure GC), Intron 2 [650, 1000) (350 nt, AT + GC..AG + PPT), Exon 3 [1000, 1050) (pure GC)
    _set_slice(buf, 300, "GC" * 25)
    _set_slice(buf, 350, "AT" * 125)
    _set_slice(buf, 350, "GTAAGT")
    _set_slice(buf, 580, "T" * 18 + "AG")
    _set_slice(buf, 600, "GC" * 25)
    _set_slice(buf, 650, "AT" * 175)
    _set_slice(buf, 650, "GCAAGT")
    _set_slice(buf, 980, "C" * 18 + "AG")
    _set_slice(buf, 1000, "GC" * 25)

    fasta = IndexedFasta.from_dict({"chr1": "".join(buf)})
    mono = TranscriptStructure("tx_mono", "g1", "chr1", "+", ((50, 150),))
    multi = TranscriptStructure("tx_multi", "g1", "chr1", "+", ((300, 350), (600, 650), (1000, 1050)))

    raw, centered = extract_tier0b_isoform_features([mono, multi], fasta)
    assert raw.shape == (2, D_ISO0B) == (2, 16)
    assert centered.shape == (2, 16)
    assert raw.dtype == np.float64
    assert np.all(np.isfinite(raw))
    assert np.max(np.abs(centered.mean(axis=0))) < 1e-15

    idx = {name: i for i, name in enumerate(TIER0B_ISO_FEATURE_NAMES)}
    # Mono-exonic R16 invariants: has_introns == 0.0 and all intron-dependent cols == 0.0
    assert raw[0, idx["has_introns"]] == 0.0
    for col_name in (
        "mean_donor_pwm",
        "min_donor_pwm",
        "frac_canonical_gt_donor",
        "mean_acceptor_pwm",
        "min_acceptor_pwm",
        "mean_ppt_fraction",
        "proximal_intron_gc",
        "log1p_median_intron_nt",
        "log1p_max_intron_nt",
    ):
        assert raw[0, idx[col_name]] == 0.0
    assert raw[0, idx["rbp_rbfox_density"]] > 0.0

    # Multi-exonic checks: 1 of 2 donors is GT (other is GC), exact intron lengths (250 and 350), pure GC exons
    assert raw[1, idx["has_introns"]] == 1.0
    assert np.isclose(raw[1, idx["frac_canonical_gt_donor"]], 0.5, atol=1e-15)
    assert np.isclose(raw[1, idx["exon_gc"]], 1.0, atol=1e-15)
    assert raw[1, idx["min_donor_pwm"]] <= raw[1, idx["mean_donor_pwm"]]
    assert raw[1, idx["min_acceptor_pwm"]] <= raw[1, idx["mean_acceptor_pwm"]]
    assert raw[1, idx["mean_ppt_fraction"]] > 0.8
    assert np.isclose(raw[1, idx["log1p_median_intron_nt"]], np.log1p(300.0), atol=1e-15)
    assert np.isclose(raw[1, idx["log1p_max_intron_nt"]], np.log1p(350.0), atol=1e-15)


def test_extract_tier0b_plus_minus_strand_symmetry() -> None:
    """Identical transcribed multi-exonic sequences on '+' and '-' strands yield identical Tier 0b raw vectors."""
    seq_plus, (_, multi_plus) = _make_cassette_exon_plus_pair()
    seq_minus = reverse_complement_dna(seq_plus)
    multi_minus = TranscriptStructure(
        "tx_1_minus",
        "g1_minus",
        "chr1_m",
        "-",
        _map_exons_to_minus(multi_plus.exons, len(seq_plus)),
    )
    fasta = IndexedFasta.from_dict({"chr1": seq_plus, "chr1_m": seq_minus})
    raw_plus, _ = extract_tier0b_isoform_features([multi_plus], fasta)
    raw_minus, _ = extract_tier0b_isoform_features([multi_minus], fasta)
    assert np.max(np.abs(raw_plus - raw_minus)) < 1e-15


def test_compute_day0_gene_context_ignores_day3_day5_nans_and_values() -> None:
    """compute_day0_gene_context depends strictly on Day-0 fields even when token_counts[3:9] is NaN or altered."""
    token_counts_nan = np.full((9, 3), np.nan, dtype=np.float64)
    token_counts_nan[0:3, :] = np.array([[20.0, 10.0, 5.0], [20.0, 10.0, 5.0], [20.0, 10.0, 5.0]])

    token_counts_other = token_counts_nan.copy()
    token_counts_other[3:9, :] = 99999.0

    rec_a = GeneCohortRecord(
        gene_id="ENSG_CONF",
        chrom="chr8",
        strand="+",
        split="confirmation",
        m2_split="none",
        is_encoder_train_excluded=True,
        isoform_ids=("tx1", "tx2"),
        has_unk=True,
        token_names=("tx1", "tx2", "UNK"),
        u_transcript_ids=("tx3", "tx4"),
        token_counts=token_counts_nan,
        unk_artifact_counts=np.full(9, np.nan, dtype=np.float64),
        unk_isoform_counts=np.full(9, np.nan, dtype=np.float64),
        day0_pooled_counts=np.array([60.0, 30.0, 15.0], dtype=np.float64),
        day0_unk_artifact_count=12.0,
        day0_unk_isoform_count=3.0,
        day0_oov_observed_tx_count=2,
        targets_masked=True,
    )
    rec_b = GeneCohortRecord(
        **{**rec_a.__dict__, "token_counts": token_counts_other, "targets_masked": False},
    )
    ctx_a = compute_day0_gene_context(rec_a)
    ctx_b = compute_day0_gene_context(rec_b)
    assert ctx_a.shape == (4,)
    assert ctx_a.dtype == np.float64
    assert np.array_equal(ctx_a, ctx_b)

    expected = np.array(
        [np.log(105.0), np.log(2.0), np.log1p(2.0), 15.0 / 105.0],
        dtype=np.float64,
    )
    assert np.max(np.abs(ctx_a - expected)) < 1e-15

    # When has_unk is False, day0_unk_share must be 0.0
    rec_no_unk = GeneCohortRecord(
        gene_id="ENSG_NO_UNK",
        chrom="chr1",
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=("tx1", "tx2"),
        has_unk=False,
        token_names=("tx1", "tx2"),
        u_transcript_ids=(),
        token_counts=np.full((9, 2), 20.0, dtype=np.float64),
        unk_artifact_counts=np.zeros(9, dtype=np.float64),
        unk_isoform_counts=np.zeros(9, dtype=np.float64),
        day0_pooled_counts=np.array([40.0, 60.0], dtype=np.float64),
        day0_unk_artifact_count=0.0,
        day0_unk_isoform_count=0.0,
        day0_oov_observed_tx_count=0,
        targets_masked=False,
    )
    ctx_no_unk = compute_day0_gene_context(rec_no_unk)
    assert ctx_no_unk[3] == 0.0


def test_reverse_complement_and_encode_dna_onehot() -> None:
    """Verify reverse complementation and (4, L) float64 one-hot encoding for A,C,G,T,N,IUPAC,P."""
    assert reverse_complement_dna("") == ""
    assert reverse_complement_dna("GATTACA") == "TGTAATC"
    assert reverse_complement_dna("ACGTN") == "NACGT"

    seq = "AcGtNRP"
    oh = encode_dna_onehot(seq)
    assert oh.shape == (4, 7)
    assert oh.dtype == np.float64
    expected = np.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.25, 0.25, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.25, 0.25, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.25, 0.25, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.25, 0.25, 0.0],
        ],
        dtype=np.float64,
    )
    assert np.array_equal(oh, expected)

    mask = np.array([1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0], dtype=np.float64)
    oh_masked = encode_dna_onehot(seq, valid_mask=mask)
    assert np.all(oh_masked[:, 1] == 0.0)
    assert np.all(oh_masked[:, 6] == 0.0)
    assert encode_dna_onehot("").shape == (4, 0)


def test_indexed_fasta_disk_multiline_context_and_padding(tmp_path: Path) -> None:
    """Verify .fa + .fa.fai disk random access across wrapped lines, context manager, and OOB 'P' padding."""
    rng = np.random.default_rng(123)
    seq1 = "".join(rng.choice(["A", "C", "G", "T", "N"], size=237))
    seq2 = "".join(rng.choice(["A", "C", "G", "T"], size=145))
    fa_path, _ = _write_fasta_and_fai(tmp_path, {"chrA": seq1, "chrB": seq2}, line_width=50)

    with IndexedFasta(fa_path) as fasta:
        assert fasta.chrom_length("chrA") == 237
        assert fasta.chrom_length("chrB") == 145

        # Cross wrapped line boundaries (around 50, 100, 150) on '+' and '-' strands
        s_plus, m_plus = fasta.fetch_oriented("chrA", 42, 118, "+")
        assert s_plus == seq1[42:118]
        assert np.all(m_plus == 1.0)

        s_minus, m_minus = fasta.fetch_oriented("chrB", 35, 112, "-")
        assert s_minus == reverse_complement_dna(seq2[35:112])
        assert np.all(m_minus == 1.0)

        # Out-of-bounds left & right padding on '+' strand
        s_oob_p, m_oob_p = fasta.fetch_oriented("chrB", -4, 150, "+")
        assert len(s_oob_p) == 154
        assert s_oob_p[:4] == "PPPP"
        assert s_oob_p[4:149] == seq2
        assert s_oob_p[149:] == "PPPPP"
        assert np.all(m_oob_p[:4] == 0.0)
        assert np.all(m_oob_p[4:149] == 1.0)
        assert np.all(m_oob_p[149:] == 0.0)

        # Out-of-bounds padding on '-' strand flips left/right pad positions into 5'->3' order
        s_oob_m, m_oob_m = fasta.fetch_oriented("chrB", -3, 147, "-")
        assert len(s_oob_m) == 150
        assert s_oob_m[:2] == "PP"
        assert s_oob_m[2:147] == reverse_complement_dna(seq2)
        assert s_oob_m[147:] == "PPP"
        assert np.all(m_oob_m[:2] == 0.0)
        assert np.all(m_oob_m[2:147] == 1.0)
        assert np.all(m_oob_m[147:] == 0.0)


def test_safeguard_s4_minus_strand_cassette_exon_exact_identity() -> None:
    """Safeguard S4: '-' strand cassette exon produces identical 180-nt windows and GT/AG junctions to '+' strand."""
    seq_plus, structs_plus = _make_cassette_exon_plus_pair()
    chrom_len = len(seq_plus)
    seq_minus = reverse_complement_dna(seq_plus)
    structs_minus = tuple(
        TranscriptStructure(s.transcript_id, s.gene_id, "chr1_m", "-", _map_exons_to_minus(s.exons, chrom_len))
        for s in structs_plus
    )

    tokenizer = SplicingTokenizer()
    tok_plus = tokenizer.tokenize_gene(structs_plus)
    tok_minus = tokenizer.tokenize_gene(structs_minus)
    assert len(tok_plus.sites) == 1
    assert len(tok_minus.sites) == 1
    assert tok_plus.sites[0].event_type == "cassette_exon"

    fasta = IndexedFasta.from_dict({"chr1": seq_plus, "chr1_m": seq_minus})
    pw_plus = extract_site_windows(fasta, tok_plus.sites[0])
    pw_minus = extract_site_windows(fasta, tok_minus.sites[0])

    _assert_site_choice_windows_close(pw_plus.choice_0, pw_minus.choice_0, atol=1e-15)
    _assert_site_choice_windows_close(pw_plus.choice_1, pw_minus.choice_1, atol=1e-15)

    # Choice 0 skips cassette exon -> internal windows must be strictly 0.0 and scalar_struct[0] == 0.0
    assert pw_plus.choice_0.scalar_struct[0] == 0.0
    assert np.all(pw_plus.choice_0.internal_3ss == 0.0)
    assert np.all(pw_plus.choice_0.internal_5ss == 0.0)

    # Canonical GT at upstream_5ss[:, 30:32] and AG at downstream_3ss[:, 148:150]
    gt_oh = encode_dna_onehot("GT")
    ag_oh = encode_dna_onehot("AG")
    for ch in (pw_plus.choice_0, pw_plus.choice_1, pw_minus.choice_0, pw_minus.choice_1):
        assert np.array_equal(ch.upstream_5ss[:, 30:32], gt_oh)
        assert np.array_equal(ch.downstream_3ss[:, 148:150], ag_oh)

    # Choice 1 includes cassette exon -> internal_3ss[:, 148:150] == AG and internal_5ss[:, 30:32] == GT
    assert pw_plus.choice_1.scalar_struct[0] == 1.0
    assert np.array_equal(pw_minus.choice_1.internal_3ss[:, 148:150], ag_oh)
    assert np.array_equal(pw_minus.choice_1.internal_5ss[:, 30:32], gt_oh)


def test_safeguard_s4_minus_strand_alt5ss_and_mxe_exact_identity() -> None:
    """Safeguard S4: '-' strand alt_5ss and mutually_exclusive_exons match '+' strand twins to < 1e-15."""
    chrom_len = 2400
    buf = list(_make_background_dna(chrom_len))
    # Site A: alt_5ss on Exon 1 [300, 400) vs [300, 440) -> Exon 2 [900, 1000)
    _set_slice(buf, 400, "GT")
    _set_slice(buf, 440, "GT")
    _set_slice(buf, 898, "AG")
    # Site B: MXE between Exon 2 [900, 1000) and Exon 4 [1900, 2000): MXE1 [1200, 1280) vs MXE2 [1500, 1590)
    _set_slice(buf, 1000, "GT")
    _set_slice(buf, 1198, "AG")
    _set_slice(buf, 1280, "GT")
    _set_slice(buf, 1498, "AG")
    _set_slice(buf, 1590, "GT")
    _set_slice(buf, 1898, "AG")
    seq_plus = "".join(buf)
    seq_minus = reverse_complement_dna(seq_plus)

    # Test alt_5ss separately
    alt5_plus = (
        TranscriptStructure("a0", "g_alt5", "chr1", "+", ((300, 400), (900, 1000))),
        TranscriptStructure("a1", "g_alt5", "chr1", "+", ((300, 440), (900, 1000))),
    )
    alt5_minus = tuple(
        TranscriptStructure(s.transcript_id, "g_alt5_m", "chr1_m", "-", _map_exons_to_minus(s.exons, chrom_len))
        for s in alt5_plus
    )
    mxe_plus = (
        TranscriptStructure("m0", "g_mxe", "chr1", "+", ((900, 1000), (1200, 1280), (1900, 2000))),
        TranscriptStructure("m1", "g_mxe", "chr1", "+", ((900, 1000), (1500, 1590), (1900, 2000))),
    )
    mxe_minus = tuple(
        TranscriptStructure(s.transcript_id, "g_mxe_m", "chr1_m", "-", _map_exons_to_minus(s.exons, chrom_len))
        for s in mxe_plus
    )

    tokenizer = SplicingTokenizer()
    fasta = IndexedFasta.from_dict({"chr1": seq_plus, "chr1_m": seq_minus})

    tok_a_p = tokenizer.tokenize_gene(alt5_plus)
    tok_a_m = tokenizer.tokenize_gene(alt5_minus)
    assert tok_a_p.sites[0].event_type == "alt_5ss"
    pw_a_p = extract_site_windows(fasta, tok_a_p.sites[0])
    pw_a_m = extract_site_windows(fasta, tok_a_m.sites[0])
    _assert_site_choice_windows_close(pw_a_p.choice_0, pw_a_m.choice_0, atol=1e-15)
    _assert_site_choice_windows_close(pw_a_p.choice_1, pw_a_m.choice_1, atol=1e-15)

    tok_m_p = tokenizer.tokenize_gene(mxe_plus)
    tok_m_m = tokenizer.tokenize_gene(mxe_minus)
    assert tok_m_p.sites[0].event_type == "mutually_exclusive_exons"
    pw_m_p = extract_site_windows(fasta, tok_m_p.sites[0])
    pw_m_m = extract_site_windows(fasta, tok_m_m.sites[0])
    _assert_site_choice_windows_close(pw_m_p.choice_0, pw_m_m.choice_0, atol=1e-15)
    _assert_site_choice_windows_close(pw_m_p.choice_1, pw_m_m.choice_1, atol=1e-15)


def test_safeguard_s4_boundary_oob_pad_matching() -> None:
    """Safeguard S4: near-contig-boundary donor/acceptor windows produce identical padding on '+' and '-' strands."""
    seq_plus = _make_background_dna(400)
    seq_minus = reverse_complement_dna(seq_plus)
    fasta = IndexedFasta.from_dict({"chr1": seq_plus, "chr1_m": seq_minus})

    # Upstream donor at pos=10 (within 29 nt of contig start -> 5' padding), downstream acceptor at pos=385 (3' padding)
    c_plus = SplicingChoicePath(
        upstream_donor_pos=10,
        downstream_acceptor_pos=385,
        internal_segment=None,
        upstream_intron_nt=374,
        downstream_intron_nt=374,
    )
    c_minus = SplicingChoicePath(
        upstream_donor_pos=400 - 1 - 10,
        downstream_acceptor_pos=400 - 1 - 385,
        internal_segment=None,
        upstream_intron_nt=374,
        downstream_intron_nt=374,
    )
    w_plus = extract_choice_windows(fasta, "chr1", "+", c_plus)
    w_minus = extract_choice_windows(fasta, "chr1_m", "-", c_minus)
    _assert_site_choice_windows_close(w_plus, w_minus, atol=1e-15)


def test_site_pair_windows_swapped() -> None:
    """SitePairWindows.swapped() exchanges choice_0 and choice_1 cleanly."""
    seq_plus, structs_plus = _make_cassette_exon_plus_pair()
    fasta = IndexedFasta.from_dict({"chr1": seq_plus})
    site = SplicingTokenizer().tokenize_gene(structs_plus).sites[0]
    pw = extract_site_windows(fasta, site)
    pw_sw = pw.swapped()
    assert isinstance(pw_sw, SitePairWindows)
    assert pw_sw.site_id == pw.site_id
    _assert_site_choice_windows_close(pw_sw.choice_0, pw.choice_1, atol=0.0)
    _assert_site_choice_windows_close(pw_sw.choice_1, pw.choice_0, atol=0.0)


def test_compute_choice_motif_vector_planted_rbp_contrasts() -> None:
    """Planting all 5 neuronal RBP motifs into Choice 1 introns & exons produces positive contrasts at exact indices."""
    chrom_len = 2200
    buf = list(_make_background_dna(chrom_len))
    # MXE site so both Choice 0 [500, 560) and Choice 1 [1100, 1180) have internal exons
    # Upstream exon: [200, 300), Downstream exon: [1800, 1900)
    _set_slice(buf, 300, "GT")
    _set_slice(buf, 498, "AG")
    _set_slice(buf, 560, "GT")
    _set_slice(buf, 1098, "AG")
    _set_slice(buf, 1180, "GT")
    _set_slice(buf, 1798, "AG")

    # Plant RBFOX (TGCATG), PTBP (CTCTCT), NOVA (TCAT), HNRNPD (ATTTA), SRSF (GAAGA)
    # in Choice 1 upstream flanking intron ([980..1080]) and 30-nt exonic splice-site anchor windows
    # (`internal_3ss` [1100, 1130) and `internal_5ss` [1150, 1180))
    _set_slice(buf, 980, "TGCATG")
    _set_slice(buf, 995, "CTCTCT")
    _set_slice(buf, 1010, "TCAT")
    _set_slice(buf, 1025, "ATTTA")
    _set_slice(buf, 1040, "GAAGA")

    _set_slice(buf, 1102, "TGCATG")
    _set_slice(buf, 1112, "CTCTCT")
    _set_slice(buf, 1122, "TCAT")
    _set_slice(buf, 1152, "ATTTA")
    _set_slice(buf, 1162, "GAAGA")

    fasta = IndexedFasta.from_dict({"chr1": "".join(buf)})
    mxe_structs = (
        TranscriptStructure("m0", "g_rbp", "chr1", "+", ((200, 300), (500, 560), (1800, 1900))),
        TranscriptStructure("m1", "g_rbp", "chr1", "+", ((200, 300), (1100, 1180), (1800, 1900))),
    )
    site = SplicingTokenizer().tokenize_gene(mxe_structs).sites[0]
    pw = extract_site_windows(fasta, site)

    v0 = compute_choice_motif_vector(pw.choice_0)
    v1 = compute_choice_motif_vector(pw.choice_1)
    assert v0.shape == (D_MOTIF,) == (24,)
    assert v1.shape == (D_MOTIF,) == (24,)
    assert v0.dtype == np.float64
    assert np.all(np.isfinite(v0))
    assert np.all(np.isfinite(v1))

    delta = v1 - v0
    idx = {name: i for i, name in enumerate(SITE_MOTIF_FEATURE_NAMES)}
    for col in (
        "intron_rbfox_density",
        "intron_ptbp_density",
        "intron_nova_density",
        "intron_hnrnpd_density",
        "intron_srsf_density",
        "exon_rbfox_density",
        "exon_ptbp_density",
        "exon_nova_density",
        "exon_hnrnpd_density",
        "exon_srsf_density",
    ):
        assert v0[idx[col]] == 0.0
        assert delta[idx[col]] > 0.0


@pytest.mark.parametrize("seed", [0, 1, 7, 42])
def test_motif_scanner_encoder_swap_symmetry_and_autograd(seed: int) -> None:
    """M07-C3: MotifScannerEncoder achieves < 1e-15 odd delta_e, even mean_e, and healthy float64 autograd."""
    torch.manual_seed(seed)
    seq_plus, structs_plus = _make_cassette_exon_plus_pair()
    fasta = IndexedFasta.from_dict({"chr1": seq_plus})
    site = SplicingTokenizer().tokenize_gene(structs_plus).sites[0]
    pw = extract_site_windows(fasta, site)

    c0_batch, c1_batch = collate_site_windows([pw])
    c0_sw, c1_sw = collate_site_windows([pw.swapped()])

    encoder = MotifScannerEncoder(embed_dim=12, hidden_dim=20)
    assert encoder.raw_feature_dim == D_MOTIF == 24
    assert encoder.embed_dim == 12
    for param in encoder.parameters():
        assert param.dtype == torch.float64

    delta_e, mean_e = encoder(c0_batch, c1_batch)
    delta_sw, mean_sw = encoder(c0_sw, c1_sw)
    assert delta_e.shape == (1, 12)
    assert mean_e.shape == (1, 12)
    assert delta_e.dtype == torch.float64
    assert mean_e.dtype == torch.float64
    assert torch.max(torch.abs(delta_sw + delta_e)).item() < 1e-15
    assert torch.max(torch.abs(mean_sw - mean_e)).item() < 1e-15

    e0 = encoder.encode_choice(c0_batch)
    e1 = encoder.encode_choice(c1_batch)
    assert torch.max(torch.abs(delta_e - (e1 - e0))).item() < 1e-15
    assert torch.max(torch.abs(mean_e - 0.5 * (e1 + e0))).item() < 1e-15

    loss = (delta_e**2).sum() + (mean_e**2).sum()
    loss.backward()
    grad_norms = [float(p.grad.abs().sum().item()) for p in encoder.parameters() if p.requires_grad and p.grad is not None]
    assert len(grad_norms) == sum(1 for p in encoder.parameters() if p.requires_grad)
    assert all(torch.isfinite(p.grad).all().item() for p in encoder.parameters() if p.requires_grad and p.grad is not None)
    assert any(g > 0.0 for g in grad_norms)


def test_coupled_tokenizer_and_motif_scanner_swap_invariance() -> None:
    """Coupled B_tilde @ delta_e stays invariant to < 1e-15 under tokenizer.swap_site_label + site swap."""
    torch.manual_seed(11)
    chrom_len = 2200
    buf = list(_make_background_dna(chrom_len))
    # Two cassette exons on one gene
    _set_slice(buf, 300, "GT")
    _set_slice(buf, 498, "AG")
    _set_slice(buf, 550, "GT")
    _set_slice(buf, 798, "AG")
    _set_slice(buf, 900, "GT")
    _set_slice(buf, 1198, "AG")
    _set_slice(buf, 1260, "GT")
    _set_slice(buf, 1598, "AG")
    _set_slice(buf, 520, "TGCATG")
    _set_slice(buf, 1220, "CTCTCT")

    fasta = IndexedFasta.from_dict({"chr1": "".join(buf)})
    structs = (
        TranscriptStructure("t00", "g2", "chr1", "+", ((200, 300), (800, 900), (1600, 1700))),
        TranscriptStructure("t10", "g2", "chr1", "+", ((200, 300), (500, 550), (800, 900), (1600, 1700))),
        TranscriptStructure("t01", "g2", "chr1", "+", ((200, 300), (800, 900), (1200, 1260), (1600, 1700))),
        TranscriptStructure("t11", "g2", "chr1", "+", ((200, 300), (500, 550), (800, 900), (1200, 1260), (1600, 1700))),
    )
    tokenizer = SplicingTokenizer()
    tok = tokenizer.tokenize_gene(structs)
    tok_sw = tokenizer.swap_site_label(tok, 0)

    pws = [extract_site_windows(fasta, s) for s in tok.sites]
    pws_sw = [extract_site_windows(fasta, s) for s in tok_sw.sites]
    c0, c1 = collate_site_windows(pws)
    c0_sw, c1_sw = collate_site_windows(pws_sw)

    encoder = MotifScannerEncoder(embed_dim=8, hidden_dim=16)
    with torch.no_grad():
        delta_e, _ = encoder(c0, c1)
        delta_e_sw, _ = encoder(c0_sw, c1_sw)

    b_tilde = torch.tensor(tok.b_tilde, dtype=torch.float64)
    b_tilde_sw = torch.tensor(tok_sw.b_tilde, dtype=torch.float64)
    proj = b_tilde @ delta_e
    proj_sw = b_tilde_sw @ delta_e_sw
    assert torch.max(torch.abs(proj_sw - proj)).item() < 1e-15


def test_build_gene_feature_bundle_with_sites_and_m_zero() -> None:
    """Verify build_gene_feature_bundle for both multi-site genes and M_g == 0 genes."""
    seq_plus, structs_plus = _make_cassette_exon_plus_pair()
    fasta = IndexedFasta.from_dict({"chr1": seq_plus})
    tokenizer = SplicingTokenizer()
    tok = tokenizer.tokenize_gene(structs_plus)

    rec = GeneCohortRecord(
        gene_id="g1",
        chrom="chr1",
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=("tx_0", "tx_1"),
        has_unk=True,
        token_names=("tx_0", "tx_1", "UNK"),
        u_transcript_ids=("tx_u",),
        token_counts=np.full((9, 3), np.nan, dtype=np.float64),
        unk_artifact_counts=np.full(9, np.nan, dtype=np.float64),
        unk_isoform_counts=np.full(9, np.nan, dtype=np.float64),
        day0_pooled_counts=np.array([50.0, 40.0, 10.0], dtype=np.float64),
        day0_unk_artifact_count=8.0,
        day0_unk_isoform_count=2.0,
        day0_oov_observed_tx_count=1,
        targets_masked=True,
    )
    sqanti_rows = {
        "tx_0": _safe_sqanti_row("tx_0", length="200", exons="2"),
        "tx_1": _safe_sqanti_row("tx_1", length="300", exons="3", coding="non_coding", cds_length="NA", cds_start="NA", cds_end="NA"),
    }
    bundle = build_gene_feature_bundle(rec, tok, structs_plus, sqanti_rows, fasta)
    assert isinstance(bundle, GeneFeatureBundle)
    assert bundle.gene_id == "g1"
    assert bundle.tier0a_raw.shape == (2, 14)
    assert bundle.tier0a_centered.shape == (2, 14)
    assert bundle.tier0b_iso_raw.shape == (2, D_ISO0B)
    assert bundle.tier0b_iso_centered.shape == (2, D_ISO0B)
    assert bundle.gene_context.shape == (4,)
    assert len(bundle.site_windows) == 1
    assert bundle.site_motif_delta.shape == (1, D_MOTIF)
    assert bundle.site_motif_mean.shape == (1, D_MOTIF)
    assert np.max(np.abs(bundle.tier0a_centered.mean(axis=0))) < 1e-15
    assert np.max(np.abs(bundle.tier0b_iso_centered.mean(axis=0))) < 1e-15

    v0 = compute_choice_motif_vector(bundle.site_windows[0].choice_0)
    v1 = compute_choice_motif_vector(bundle.site_windows[0].choice_1)
    assert np.max(np.abs(bundle.site_motif_delta[0] - (v1 - v0))) < 1e-15
    assert np.max(np.abs(bundle.site_motif_mean[0] - 0.5 * (v1 + v0))) < 1e-15

    # M_g == 0 case (e.g. mono-exonic isoform only)
    mono_structs = (TranscriptStructure("tx_0", "g0", "chr1", "+", ((300, 400),)),)
    tok0 = tokenizer.tokenize_gene(mono_structs)
    rec0 = GeneCohortRecord(
        gene_id="g0",
        chrom="chr1",
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=("tx_0",),
        has_unk=True,
        token_names=("tx_0", "UNK"),
        u_transcript_ids=("tx_u",),
        token_counts=np.full((9, 2), 20.0, dtype=np.float64),
        unk_artifact_counts=np.full(9, 5.0, dtype=np.float64),
        unk_isoform_counts=np.full(9, 15.0, dtype=np.float64),
        day0_pooled_counts=np.array([60.0, 20.0], dtype=np.float64),
        day0_unk_artifact_count=5.0,
        day0_unk_isoform_count=15.0,
        day0_oov_observed_tx_count=1,
        targets_masked=False,
    )
    bundle0 = build_gene_feature_bundle(rec0, tok0, mono_structs, {"tx_0": _safe_sqanti_row("tx_0", length="100", exons="1")}, fasta)
    assert bundle0.site_windows == ()
    assert bundle0.site_motif_delta.shape == (0, D_MOTIF)
    assert bundle0.site_motif_mean.shape == (0, D_MOTIF)
    assert bundle0.tier0b_iso_raw.shape == (1, D_ISO0B)
    assert np.all(bundle0.tier0b_iso_centered == 0.0)


def test_indexed_fasta_error_boundaries() -> None:
    """IndexedFasta raises KeyError on unknown chrom and ValueError on invalid intervals/strands."""
    fasta = IndexedFasta.from_dict({"chr1": "ACGTACGT"})
    with pytest.raises(KeyError):
        fasta.chrom_length("chrMissing")
    with pytest.raises(KeyError):
        fasta.fetch_oriented("chrMissing", 0, 4, "+")
    with pytest.raises(ValueError):
        fasta.fetch_oriented("chr1", 5, 3, "+")
    with pytest.raises(ValueError):
        fasta.fetch_oriented("chr1", 0, 4, "*")
    with pytest.raises(ValueError):
        fasta.fetch_oriented("chr1", 0, 4, "plus")


def test_tier0a_and_bundle_error_boundaries() -> None:
    """Verify KeyError / ValueError boundaries in extract_tier0a_isoform_features and build_gene_feature_bundle."""
    with pytest.raises(KeyError):
        extract_tier0a_isoform_features(["missing_tx"], {"other": _safe_sqanti_row("other")})

    with pytest.raises(ValueError):
        extract_tier0a_isoform_features(["tx"], {"tx": _safe_sqanti_row("tx", length="0")})

    with pytest.raises(ValueError):
        extract_tier0a_isoform_features(["tx"], {"tx": _safe_sqanti_row("tx", exons="0")})

    with pytest.raises(ValueError):
        extract_tier0a_isoform_features(["tx"], {"tx": _safe_sqanti_row("tx", coding="coding", cds_start="0", cds_end="100")})

    with pytest.raises(ValueError):
        extract_tier0a_isoform_features(["tx"], {"tx": _safe_sqanti_row("tx", coding="coding", cds_start="200", cds_end="100")})

    seq_plus, structs_plus = _make_cassette_exon_plus_pair()
    fasta = IndexedFasta.from_dict({"chr1": seq_plus})
    tok = SplicingTokenizer().tokenize_gene(structs_plus)
    rec = GeneCohortRecord(
        gene_id="g1",
        chrom="chr1",
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=("tx_0", "tx_1"),
        has_unk=False,
        token_names=("tx_0", "tx_1"),
        u_transcript_ids=(),
        token_counts=np.full((9, 2), 25.0, dtype=np.float64),
        unk_artifact_counts=np.zeros(9, dtype=np.float64),
        unk_isoform_counts=np.zeros(9, dtype=np.float64),
        day0_pooled_counts=np.array([50.0, 50.0], dtype=np.float64),
        day0_unk_artifact_count=0.0,
        day0_unk_isoform_count=0.0,
        day0_oov_observed_tx_count=0,
        targets_masked=False,
    )
    sq = {"tx_0": _safe_sqanti_row("tx_0"), "tx_1": _safe_sqanti_row("tx_1")}

    rec_mismatch = GeneCohortRecord(**{**rec.__dict__, "isoform_ids": ("tx_1", "tx_0")})
    with pytest.raises(ValueError):
        build_gene_feature_bundle(rec_mismatch, tok, structs_plus, sq, fasta)

    with pytest.raises(ValueError):
        build_gene_feature_bundle(rec, tok, (structs_plus[1], structs_plus[0]), sq, fasta)


def test_safeguard_s4_minus_strand_alt3ss_exact_identity() -> None:
    """Safeguard S4: '-' strand alt_3ss matches '+' strand twin to < 1e-15 across all anchor windows."""
    chrom_len = 2000
    buf = list(_make_background_dna(chrom_len))
    # Exon 1 [300, 400), Exon 2 short [1040, 1200) vs long [1000, 1200)
    _set_slice(buf, 400, "GT")
    _set_slice(buf, 998, "AG")
    _set_slice(buf, 1038, "AG")
    seq_plus = "".join(buf)
    seq_minus = reverse_complement_dna(seq_plus)

    structs_plus = (
        TranscriptStructure("a3_0", "g_alt3", "chr1", "+", ((300, 400), (1040, 1200))),
        TranscriptStructure("a3_1", "g_alt3", "chr1", "+", ((300, 400), (1000, 1200))),
    )
    structs_minus = tuple(
        TranscriptStructure(s.transcript_id, "g_alt3_m", "chr1_m", "-", _map_exons_to_minus(s.exons, chrom_len))
        for s in structs_plus
    )

    tokenizer = SplicingTokenizer()
    tok_p = tokenizer.tokenize_gene(structs_plus)
    tok_m = tokenizer.tokenize_gene(structs_minus)
    assert tok_p.sites[0].event_type == "alt_3ss"

    fasta = IndexedFasta.from_dict({"chr1": seq_plus, "chr1_m": seq_minus})
    pw_p = extract_site_windows(fasta, tok_p.sites[0])
    pw_m = extract_site_windows(fasta, tok_m.sites[0])
    _assert_site_choice_windows_close(pw_p.choice_0, pw_m.choice_0, atol=1e-15)
    _assert_site_choice_windows_close(pw_p.choice_1, pw_m.choice_1, atol=1e-15)


def test_extract_tier0a_ism_and_single_isoform_centering() -> None:
    """Verify cat_ism, other structural categories -> 0.0, and K_g == 1 exact zero centering."""
    rows = {
        "tx_ism": _safe_sqanti_row("tx_ism", structural_category="incomplete-splice_match"),
        "tx_other": _safe_sqanti_row("tx_other", structural_category="intergenic"),
    }
    raw, centered = extract_tier0a_isoform_features(["tx_ism", "tx_other"], rows)
    idx = {name: i for i, name in enumerate(TIER0A_FEATURE_NAMES)}
    assert raw[0, idx["cat_ism"]] == 1.0
    assert raw[0, idx["cat_fsm"]] == 0.0
    assert raw[1, idx["cat_fsm"]] == 0.0
    assert raw[1, idx["cat_ism"]] == 0.0
    assert raw[1, idx["cat_nic"]] == 0.0
    assert raw[1, idx["cat_nnc"]] == 0.0
    assert np.max(np.abs(centered.mean(axis=0))) < 1e-15

    _, centered_single = extract_tier0a_isoform_features(["tx_ism"], rows)
    assert centered_single.shape == (1, 14)
    assert np.all(centered_single == 0.0)


def test_indexed_fasta_explicit_fai_path_and_close(tmp_path: Path) -> None:
    """IndexedFasta supports explicit fai_path override and explicit close()."""
    fa_path, default_fai = _write_fasta_and_fai(tmp_path, {"chrX": "AACCGGTTAACCGGTT"}, line_width=6)
    custom_fai = tmp_path / "custom.fai"
    custom_fai.write_text(default_fai.read_text(encoding="ascii"), encoding="ascii")
    default_fai.unlink()

    fasta = IndexedFasta(fa_path, fai_path=custom_fai)
    try:
        seq, mask = fasta.fetch_oriented("chrX", 2, 14, "+")
        assert seq == "CCGGTTAACCGG"
        assert np.all(mask == 1.0)
    finally:
        fasta.close()


def test_compute_choice_motif_vector_gc_donor_ppt_and_lengths() -> None:
    """Verify deterministic GC, GT/GC donor, PPT, has_internal masking, and log1p length scalars."""
    # Construct two synthetic SiteChoiceWindows directly via IndexedFasta
    chrom_len = 1600
    buf = list("A" * chrom_len)
    # Choice without internal exon: donor GT at 300, acceptor PPT (all T in 130..146) + AG at 1000
    _set_slice(buf, 270, "GC" * 15)  # 30 nt exonic GC-only
    _set_slice(buf, 300, "GT")
    _set_slice(buf, 980, "T" * 18 + "AG")
    _set_slice(buf, 1000, "GC" * 15)  # 30 nt exonic GC-only

    fasta = IndexedFasta.from_dict({"chr1": "".join(buf)})
    choice_no_int = SplicingChoicePath(
        upstream_donor_pos=299,
        downstream_acceptor_pos=1000,
        internal_segment=None,
        upstream_intron_nt=700,
        downstream_intron_nt=700,
    )
    w = extract_choice_windows(fasta, "chr1", "+", choice_no_int)
    vec = compute_choice_motif_vector(w)
    idx = {name: i for i, name in enumerate(SITE_MOTIF_FEATURE_NAMES)}
    assert vec[idx["up_5ss_gt_gc"]] == 1.0
    assert np.isclose(vec[idx["down_3ss_ppt"]], 1.0, atol=1e-15)
    assert np.isclose(vec[idx["exonic_gc"]], 1.0, atol=1e-15)
    assert vec[idx["has_internal"]] == 0.0
    assert vec[idx["int_3ss_pwm"]] == 0.0
    assert vec[idx["int_3ss_ppt"]] == 0.0
    assert vec[idx["int_5ss_pwm"]] == 0.0
    assert vec[idx["int_5ss_gt_gc"]] == 0.0
    assert vec[idx["log1p_alt_exonic_nt"]] == 0.0
    assert np.isclose(vec[idx["log1p_upstream_intron_nt"]], np.log1p(700.0), atol=1e-15)
    assert np.isclose(vec[idx["log1p_downstream_intron_nt"]], np.log1p(700.0), atol=1e-15)


def test_collate_site_windows_batch_shapes_and_dtypes() -> None:
    """collate_site_windows stacks paired windows into float64 torch.Tensors of batch size B."""
    seq_plus, structs_plus = _make_cassette_exon_plus_pair()
    fasta = IndexedFasta.from_dict({"chr1": seq_plus})
    site = SplicingTokenizer().tokenize_gene(structs_plus).sites[0]
    pw = extract_site_windows(fasta, site)

    c0_batch, c1_batch = collate_site_windows([pw, pw.swapped(), pw])
    for batch in (c0_batch, c1_batch):
        for key in ("upstream_5ss", "internal_3ss", "internal_5ss", "downstream_3ss"):
            assert batch[key].shape == (3, 4, ANCHOR_WINDOW_BP)
            assert batch[key].dtype == torch.float64
        assert batch["scalar_struct"].shape == (3, 4)
        assert batch["scalar_struct"].dtype == torch.float64


def test_encode_dna_onehot_iupac_and_lowercase_bases() -> None:
    """encode_dna_onehot handles lowercase bases identically to uppercase and maps all IUPAC codes to 0.25."""
    iupac = "RYSWKMBDHVN"
    oh_iupac = encode_dna_onehot(iupac)
    assert oh_iupac.shape == (4, len(iupac))
    assert np.all(oh_iupac == 0.25)

    oh_lower = encode_dna_onehot("acgtnry")
    oh_upper = encode_dna_onehot("ACGTNRY")
    assert np.array_equal(oh_lower, oh_upper)

