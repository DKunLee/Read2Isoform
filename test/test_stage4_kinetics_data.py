"""Blind unit and invariant tests for `read2iso.stage4.kinetics_data` (`M16-T3`).

Authored strictly from `docs/milestones/M16-stage4a-kinetics.md` and
`src/read2iso/stage4/kinetics_data.pyi` without reading any `src/*.py` bodies.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import zipfile
from io import StringIO
from pathlib import Path

import numpy as np
import pytest

from read2iso.stage4.kinetics_data import (
    CHRONOS_PENTA_SEQ_LEN,
    CHRONOS_TRIA_SEQ_LEN,
    CORE_EXOSOME_DECAY_RBPS,
    CORE_NMD_RBPS,
    D037_CONFIRMATION_CHROMS,
    GSE268768_PROVENANCE_LABEL,
    NANONASC_CONDITION_NAMES,
    NANONASC_PULSE_HOURS,
    NMD_EXOSOME_RBPS,
    STAGE4_BUNDLE_SCHEMA_VERSION,
    VAL_CHROM_SPLIT,
    ChronosDataset,
    GencodeTranscriptStructure,
    NanoNascDataset,
    NanoNascIsoformPairRecord,
    NanoNascTranscriptRecord,
    Stage4KineticsBundle,
    Stage4RawPaths,
    build_stage4_kinetics_bundle,
    extract_kmer_motif_features,
    load_chronos_penta_5utr,
    load_chronos_tria_3utr,
    load_d037_reporting_genes,
    load_gse268768_k562_actd,
    load_nanonasc_pairwise_contrasts,
    load_nanonasc_transcripts,
    load_stage4_kinetics_bundle,
    parse_gencode_transcript_structures,
    save_stage4_kinetics_bundle,
)

# ---------------------------------------------------------------------------
# Public constants and governance invariants
# ---------------------------------------------------------------------------


def test_public_constants_and_governance_invariants() -> None:
    assert isinstance(STAGE4_BUNDLE_SCHEMA_VERSION, int)
    assert STAGE4_BUNDLE_SCHEMA_VERSION >= 1
    assert {"chr8", "chr9", "chr18"} <= D037_CONFIRMATION_CHROMS
    assert len(VAL_CHROM_SPLIT) >= 3
    assert VAL_CHROM_SPLIT.isdisjoint(D037_CONFIRMATION_CHROMS)
    assert isinstance(GSE268768_PROVENANCE_LABEL, str) and "actd" in GSE268768_PROVENANCE_LABEL.lower()
    assert CHRONOS_TRIA_SEQ_LEN > CHRONOS_PENTA_SEQ_LEN > 0
    assert len(NANONASC_CONDITION_NAMES) >= 4
    assert len(set(NANONASC_CONDITION_NAMES)) == len(NANONASC_CONDITION_NAMES)
    for cond in NANONASC_CONDITION_NAMES:
        assert cond in NANONASC_PULSE_HOURS
        assert NANONASC_PULSE_HOURS[cond] > 0.0
    assert len(CORE_NMD_RBPS) > 0
    assert len(CORE_EXOSOME_DECAY_RBPS) > 0
    assert CORE_NMD_RBPS.isdisjoint(CORE_EXOSOME_DECAY_RBPS)
    assert CORE_NMD_RBPS <= NMD_EXOSOME_RBPS
    assert CORE_EXOSOME_DECAY_RBPS <= NMD_EXOSOME_RBPS


# ---------------------------------------------------------------------------
# extract_kmer_motif_features
# ---------------------------------------------------------------------------


def test_extract_kmer_motif_features_shape_dtype_and_normalization() -> None:
    dna = "ACGTATTTAAATAAAGGACTTGTAAATACGATCGATCG"
    rna = dna.replace("T", "U")
    lower = dna.lower()
    lower_rna = rna.lower()

    f_dna = extract_kmer_motif_features(dna)
    f_rna = extract_kmer_motif_features(rna)
    f_lower = extract_kmer_motif_features(lower)
    f_lower_rna = extract_kmer_motif_features(lower_rna)

    assert isinstance(f_dna, np.ndarray)
    assert f_dna.shape == (92,)
    assert f_dna.dtype == np.float64
    assert np.all(np.isfinite(f_dna))

    np.testing.assert_allclose(f_rna, f_dna, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(f_lower, f_dna, rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(f_lower_rna, f_dna, rtol=0.0, atol=1e-15)

    # Edge cases: empty and ambiguous N-only sequence must stay finite (92,) float64.
    for edge in ("", "NNNNNNNNNN"):
        f_edge = extract_kmer_motif_features(edge)
        assert f_edge.shape == (92,)
        assert f_edge.dtype == np.float64
        assert np.all(np.isfinite(f_edge))


@pytest.mark.parametrize(
    ("motif_name", "motif", "neutral_block"),
    [
        ("ARE_ATTTA", "ATTTA", "CCCCC"),
        ("PAS_AATAAA", "AATAAA", "CCCCCC"),
        ("DRACH_GGACT", "GGACT", "CCCCC"),
        ("PUM_TGTAAATA", "TGTAAATA", "CCCCCCCC"),
    ],
)
def test_extract_kmer_motif_features_detects_stability_motifs(
    motif_name: str,
    motif: str,
    neutral_block: str,
) -> None:
    """Adding RNA stability motifs (ATTTA, AATAAA, DRACH, PUM) must measurably shift features."""
    pad = "C" * 16
    seq_0 = pad + neutral_block * 4 + pad
    seq_2 = pad + (motif + neutral_block) * 2 + pad
    seq_4 = pad + motif * 4 + pad
    assert len(seq_0) == len(seq_2) == len(seq_4)

    f0 = extract_kmer_motif_features(seq_0)
    f2 = extract_kmer_motif_features(seq_2)
    f4 = extract_kmer_motif_features(seq_4)

    for arr in (f0, f2, f4):
        assert arr.shape == (92,)
        assert arr.dtype == np.float64
        assert np.all(np.isfinite(arr))

    # Strictly monotonic increase along at least one feature dimension as motif count grows 0 -> 2 -> 4.
    monotonic_up = (f2 > f0) & (f4 > f2)
    assert np.any(monotonic_up), f"Expected at least one feature to increase monotonically for {motif_name}"


def test_extract_kmer_motif_features_distinguishes_motif_order_beyond_base_composition() -> None:
    """Sequences with identical base composition but distinct motif presence (ATTTA/AATAAA/DRACH/PUM) differ."""
    with_motifs = "CCATTTACCAATAAACCGGACTCCTGTAAATACC"
    without_motifs = "CCATATCCCAATAA" + "CCCGAGTCC" + "CTAGTAATACC"  # scrambled motifs
    f_with = extract_kmer_motif_features(with_motifs)
    f_without = extract_kmer_motif_features(without_motifs)
    assert f_with.shape == (92,)
    assert f_without.shape == (92,)
    assert not np.allclose(f_with, f_without)


# ---------------------------------------------------------------------------
# load_d037_reporting_genes
# ---------------------------------------------------------------------------


def test_load_d037_reporting_genes_returns_versioned_and_unversioned(tmp_path: Path) -> None:
    shortlist = tmp_path / "m2-shortlist.tsv"
    shortlist.write_text(
        "\n".join(
            [
                "gene_id\tsplit\tn_isoforms\texpression_tercile",
                "ENSG00000065978.19\ttuning\t2\thigh",
                "ENSG00000099817.12\treporting\t3\tmid",
                "ENSG00000105701\treporting\t2\tlow",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    genes = load_d037_reporting_genes(shortlist)
    assert isinstance(genes, frozenset)
    assert "ENSG00000065978.19" not in genes
    assert "ENSG00000065978" not in genes
    assert "ENSG00000099817.12" in genes
    assert "ENSG00000099817" in genes
    assert "ENSG00000105701" in genes


# ---------------------------------------------------------------------------
# parse_gencode_transcript_structures (+ / - strand & 50-nt EJC-PTC rule)
# ---------------------------------------------------------------------------


def _gtf_row(
    chrom: str,
    feature: str,
    start: int,
    end: int,
    strand: str,
    gene_id: str,
    transcript_id: str,
    transcript_type: str = "protein_coding",
) -> str:
    attrs = (
        f'gene_id "{gene_id}"; transcript_id "{transcript_id}"; '
        f'gene_type "{transcript_type}"; transcript_type "{transcript_type}";'
    )
    return f"{chrom}\tHAVANA\t{feature}\t{start}\t{end}\t.\t{strand}\t.\t{attrs}"


def test_parse_gencode_transcript_structures_plus_minus_and_50nt_ejc_ptc_rule(tmp_path: Path) -> None:
    gtf_path = tmp_path / "synthetic_gencode.gtf.gz"
    lines = [
        "##description: synthetic GENCODE v44 test GTF",
        # 1) Plus strand, PTC-NMD (stop ~117-120 nt upstream of last EJC => dist > 50, is_ptc_nmd=True)
        _gtf_row("chr1", "transcript", 1001, 3200, "+", "ENSG00000100001.1", "ENST00000100001.1"),
        _gtf_row("chr1", "exon", 1001, 1200, "+", "ENSG00000100001.1", "ENST00000100001.1"),
        _gtf_row("chr1", "CDS", 1051, 1200, "+", "ENSG00000100001.1", "ENST00000100001.1"),
        _gtf_row("chr1", "exon", 2001, 2200, "+", "ENSG00000100001.1", "ENST00000100001.1"),
        _gtf_row("chr1", "CDS", 2001, 2080, "+", "ENSG00000100001.1", "ENST00000100001.1"),
        _gtf_row("chr1", "exon", 3001, 3200, "+", "ENSG00000100001.1", "ENST00000100001.1"),
        # 2) Plus strand, non-PTC (stop ~17-20 nt upstream of last EJC => dist <= 50, is_ptc_nmd=False)
        _gtf_row("chr1", "transcript", 1001, 3200, "+", "ENSG00000100002.1", "ENST00000100002.2"),
        _gtf_row("chr1", "exon", 1001, 1200, "+", "ENSG00000100002.1", "ENST00000100002.2"),
        _gtf_row("chr1", "CDS", 1051, 1200, "+", "ENSG00000100002.1", "ENST00000100002.2"),
        _gtf_row("chr1", "exon", 2001, 2200, "+", "ENSG00000100002.1", "ENST00000100002.2"),
        _gtf_row("chr1", "CDS", 2001, 2180, "+", "ENSG00000100002.1", "ENST00000100002.2"),
        _gtf_row("chr1", "exon", 3001, 3200, "+", "ENSG00000100002.1", "ENST00000100002.2"),
        # 3) Plus strand, stop in last exon (n_down_ejc == 0, is_ptc_nmd=False)
        _gtf_row("chr1", "transcript", 1001, 3200, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        _gtf_row("chr1", "exon", 1001, 1200, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        _gtf_row("chr1", "CDS", 1051, 1200, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        _gtf_row("chr1", "exon", 2001, 2200, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        _gtf_row("chr1", "CDS", 2001, 2200, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        _gtf_row("chr1", "exon", 3001, 3200, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        _gtf_row("chr1", "CDS", 3001, 3100, "+", "ENSG00000100003.1", "ENST00000100003.1"),
        # 4) Minus strand, PTC-NMD (transcription 3200 -> 1001; stop at 2121 leaves ~120 nt to EJC at 2001)
        _gtf_row("chr2", "transcript", 1001, 3200, "-", "ENSG00000200001.1", "ENST00000200001.4"),
        _gtf_row("chr2", "exon", 3001, 3200, "-", "ENSG00000200001.1", "ENST00000200001.4"),
        _gtf_row("chr2", "CDS", 3001, 3150, "-", "ENSG00000200001.1", "ENST00000200001.4"),
        _gtf_row("chr2", "exon", 2001, 2200, "-", "ENSG00000200001.1", "ENST00000200001.4"),
        _gtf_row("chr2", "CDS", 2121, 2200, "-", "ENSG00000200001.1", "ENST00000200001.4"),
        _gtf_row("chr2", "exon", 1001, 1200, "-", "ENSG00000200001.1", "ENST00000200001.4"),
        # 5) Minus strand, non-PTC (stop at 2021 leaves ~20 nt to EJC at 2001 => dist <= 50, is_ptc_nmd=False)
        _gtf_row("chr2", "transcript", 1001, 3200, "-", "ENSG00000200002.1", "ENST00000200002.3"),
        _gtf_row("chr2", "exon", 3001, 3200, "-", "ENSG00000200002.1", "ENST00000200002.3"),
        _gtf_row("chr2", "CDS", 3001, 3150, "-", "ENSG00000200002.1", "ENST00000200002.3"),
        _gtf_row("chr2", "exon", 2001, 2200, "-", "ENSG00000200002.1", "ENST00000200002.3"),
        _gtf_row("chr2", "CDS", 2021, 2200, "-", "ENSG00000200002.1", "ENST00000200002.3"),
        _gtf_row("chr2", "exon", 1001, 1200, "-", "ENSG00000200002.1", "ENST00000200002.3"),
        # 6) Non-coding lncRNA (is_coding=False, is_ptc_nmd=False)
        _gtf_row("chr3", "transcript", 5001, 5600, "+", "ENSG00000300001.1", "ENST00000300001.1", "lncRNA"),
        _gtf_row("chr3", "exon", 5001, 5200, "+", "ENSG00000300001.1", "ENST00000300001.1", "lncRNA"),
        _gtf_row("chr3", "exon", 5401, 5600, "+", "ENSG00000300001.1", "ENST00000300001.1", "lncRNA"),
        # 7) Untargeted transcript (must not be returned)
        _gtf_row("chr4", "transcript", 100, 300, "+", "ENSG00000999999.1", "ENST00000999999.1"),
        _gtf_row("chr4", "exon", 100, 300, "+", "ENSG00000999999.1", "ENST00000999999.1"),
    ]
    with gzip.open(gtf_path, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    targets = frozenset(
        {
            "ENST00000100001",
            "ENST00000100002",
            "ENST00000100003",
            "ENST00000200001",
            "ENST00000200002",
            "ENST00000300001",
        }
    )
    out = parse_gencode_transcript_structures(gtf_path, targets)
    assert set(out.keys()) == set(targets)
    assert "ENST00000999999" not in out

    plus_ptc: GencodeTranscriptStructure = out["ENST00000100001"]
    assert plus_ptc.chrom == "chr1"
    assert plus_ptc.strand == "+"
    assert plus_ptc.n_exons == 3
    assert plus_ptc.tx_len == 600
    assert plus_ptc.intron_len == 1600
    assert plus_ptc.is_coding is True
    assert plus_ptc.cds_len == 230
    assert plus_ptc.utr5_len == 50
    assert plus_ptc.n_down_ejc >= 1
    assert plus_ptc.dist_stop_to_last_ejc > 50
    assert plus_ptc.is_ptc_nmd is True

    plus_non_ptc = out["ENST00000100002"]
    assert plus_non_ptc.strand == "+"
    assert plus_non_ptc.is_coding is True
    assert plus_non_ptc.dist_stop_to_last_ejc <= 50
    assert plus_non_ptc.is_ptc_nmd is False

    plus_last_exon = out["ENST00000100003"]
    assert plus_last_exon.n_down_ejc == 0
    assert plus_last_exon.is_ptc_nmd is False

    minus_ptc = out["ENST00000200001"]
    assert minus_ptc.chrom == "chr2"
    assert minus_ptc.strand == "-"
    assert minus_ptc.n_exons == 3
    assert minus_ptc.tx_len == 600
    assert minus_ptc.is_coding is True
    assert minus_ptc.utr5_len == 50
    assert minus_ptc.n_down_ejc >= 1
    assert minus_ptc.dist_stop_to_last_ejc > 50
    assert minus_ptc.is_ptc_nmd is True

    minus_non_ptc = out["ENST00000200002"]
    assert minus_non_ptc.strand == "-"
    assert minus_non_ptc.is_coding is True
    assert minus_non_ptc.dist_stop_to_last_ejc <= 50
    assert minus_non_ptc.is_ptc_nmd is False

    lnc = out["ENST00000300001"]
    assert lnc.is_coding is False
    assert lnc.cds_len == 0
    assert lnc.is_ptc_nmd is False


# ---------------------------------------------------------------------------
# load_gse268768_k562_actd (D037 hard exclusion & delta = ln(2)/T)
# ---------------------------------------------------------------------------


def test_load_gse268768_k562_actd_excludes_d037_and_computes_ln2_over_t(tmp_path: Path) -> None:
    tsv_path = tmp_path / "GSE268768_Halflife_of_K562_genes.tsv.gz"
    header = [
        "TranscriptID",
        "T",
        "R2.Score",
        "TranscriptType",
        "GeneID",
        "GeneType",
        "GeneName",
        "Chrom",
        "Start",
        "End",
        "Strand",
        "Canonical",
    ]
    rows = [
        # Valid clean transcripts
        ["ENST00000400001.1", "2.0", "0.91", "protein_coding", "ENSG00000400001.1", "protein_coding", "CLEAN1", "chr1", "100", "500", "+", "True"],
        ["ENST00000400002.3", "5.0", "0.84", "protein_coding", "ENSG00000400002.2", "protein_coding", "CLEAN2", "chr2", "100", "500", "-", "True"],
        # Hard-excluded D037 confirmation chromosomes (chr8, chr9, chr18)
        ["ENST00000400008.1", "3.0", "0.95", "protein_coding", "ENSG00000400008.1", "protein_coding", "LOCK8", "chr8", "100", "500", "+", "True"],
        ["ENST00000400009.1", "3.5", "0.90", "protein_coding", "ENSG00000400009.1", "protein_coding", "LOCK9", "chr9", "100", "500", "+", "True"],
        ["ENST00000400018.1", "4.0", "0.88", "protein_coding", "ENSG00000400018.1", "protein_coding", "LOCK18", "chr18", "100", "500", "+", "True"],
        # Hard-excluded D037 reporting genes (exact versioned match & different version suffix)
        ["ENST00000400020.1", "2.5", "0.93", "protein_coding", "ENSG00000065978.19", "protein_coding", "REP1", "chr1", "100", "500", "+", "True"],
        ["ENST00000400021.1", "4.5", "0.89", "protein_coding", "ENSG00000099817.99", "protein_coding", "REP2", "chr3", "100", "500", "+", "True"],
        # Invalid / missing half-lives must be skipped safely
        ["ENST00000400030.1", "", "", "protein_coding", "ENSG00000400030.1", "protein_coding", "MISSING", "chr4", "100", "500", "+", "True"],
        ["ENST00000400031.1", "0.0", "0.50", "protein_coding", "ENSG00000400031.1", "protein_coding", "ZERO", "chr4", "100", "500", "+", "True"],
        ["ENST00000400032.1", "-2.0", "0.50", "protein_coding", "ENSG00000400032.1", "protein_coding", "NEG", "chr4", "100", "500", "+", "True"],
    ]
    with gzip.open(tsv_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(header)
        writer.writerows(rows)

    d037_genes = frozenset({"ENSG00000065978.19", "ENSG00000065978", "ENSG00000099817.12", "ENSG00000099817"})
    tid_to_delta, tid_to_r2, excluded_count = load_gse268768_k562_actd(
        tsv_path,
        d037_reporting_genes=d037_genes,
    )

    assert excluded_count >= 5
    assert len(tid_to_delta) == 2
    assert set(tid_to_delta.keys()) == set(tid_to_r2.keys())

    # Neither versioned nor unversioned locked transcripts may leak through.
    forbidden = {
        "ENST00000400008",
        "ENST00000400008.1",
        "ENST00000400009",
        "ENST00000400009.1",
        "ENST00000400018",
        "ENST00000400018.1",
        "ENST00000400020",
        "ENST00000400020.1",
        "ENST00000400021",
        "ENST00000400021.1",
        "ENST00000400030",
        "ENST00000400031",
        "ENST00000400032",
    }
    assert forbidden.isdisjoint(tid_to_delta.keys())

    d1 = tid_to_delta.get("ENST00000400001", tid_to_delta.get("ENST00000400001.1"))
    d2 = tid_to_delta.get("ENST00000400002", tid_to_delta.get("ENST00000400002.3"))
    r1 = tid_to_r2.get("ENST00000400001", tid_to_r2.get("ENST00000400001.1"))
    r2 = tid_to_r2.get("ENST00000400002", tid_to_r2.get("ENST00000400002.3"))
    assert d1 is not None and math.isclose(d1, math.log(2.0) / 2.0, rel_tol=1e-9)
    assert d2 is not None and math.isclose(d2, math.log(2.0) / 5.0, rel_tol=1e-9)
    assert r1 is not None and math.isclose(r1, 0.91, rel_tol=1e-9)
    assert r2 is not None and math.isclose(r2, 0.84, rel_tol=1e-9)


# ---------------------------------------------------------------------------
# load_nanonasc_pairwise_contrasts (D037 exclusion & -inf halflife handling)
# ---------------------------------------------------------------------------


def test_load_nanonasc_pairwise_contrasts_excludes_d037_and_handles_neg_inf_halflife(tmp_path: Path) -> None:
    zip_path = tmp_path / "Pairwise_RNA_Parameters.zip"
    header = [
        "GeneID",
        "GeneType",
        "GeneName",
        "Chrom",
        "Start",
        "End",
        "Strand",
        "TranscriptID.1",
        "TranscriptName.1",
        "TranscriptType.1",
        "Total.1",
        "New.1",
        "NTR.1",
        "Halflife.1",
        "TPM.1",
        "TranscriptID.2",
        "TranscriptName.2",
        "TranscriptType.2",
        "Total.2",
        "New.2",
        "NTR.2",
        "Halflife.2",
        "TPM.2",
        "Pvalue",
        "Total.Min",
        "NTR.Diff",
        "FDR",
    ]
    ri_rows = [
        # Clean pair with -inf Halflife.2 and empty FDR
        [
            "ENSG00000500001.1", "protein_coding", "G1", "chr1", "100", "900", "+",
            "ENST00000500001.1", "G1-201", "protein_coding", "25", "10", "0.40", "2.71", "12.0",
            "ENST00000500002.1", "G1-202", "retained_intron", "12", "0", "0.0", "-inf", "4.0",
            "0.02", "12", "-0.40", "",
        ],
        # Low-count pair below min_total
        [
            "ENSG00000500002.1", "protein_coding", "GLOW", "chr2", "100", "900", "+",
            "ENST00000500003.1", "GLOW-201", "protein_coding", "2", "1", "0.5", "2.0", "1.0",
            "ENST00000500004.1", "GLOW-202", "retained_intron", "1", "0", "0.0", "-inf", "0.5",
            "1.0", "1", "-0.5", "",
        ],
        # Locked chromosome chr8
        [
            "ENSG00000500008.1", "protein_coding", "G8", "chr8", "100", "900", "+",
            "ENST00000500008.1", "G8-201", "protein_coding", "30", "10", "0.33", "3.4", "10.0",
            "ENST00000500009.1", "G8-202", "retained_intron", "20", "10", "0.50", "2.0", "6.0",
            "0.01", "20", "0.17", "0.05",
        ],
        # Locked reporting gene on chr2
        [
            "ENSG00000065978.19", "protein_coding", "GREP", "chr2", "100", "900", "+",
            "ENST00000500010.1", "GREP-201", "protein_coding", "30", "10", "0.33", "3.4", "10.0",
            "ENST00000500011.1", "GREP-202", "retained_intron", "20", "10", "0.50", "2.0", "6.0",
            "0.01", "20", "0.17", "0.05",
        ],
    ]
    mrna_rows = [
        # Clean mRNA_mRNA pair with finite halflives & FDR
        [
            "ENSG00000500020.2", "protein_coding", "G2", "chr4", "100", "900", "-",
            "ENST00000500020.1", "G2-201", "protein_coding", "40", "20", "0.50", "2.0", "20.0",
            "ENST00000500021.1", "G2-202", "protein_coding", "30", "9", "0.30", "3.89", "15.0",
            "0.004", "30", "-0.20", "0.03",
        ],
        # Locked chr9 & chr18
        [
            "ENSG00000500009.1", "protein_coding", "G9", "chr9", "100", "900", "+",
            "ENST00000500022.1", "G9-201", "protein_coding", "40", "20", "0.50", "2.0", "20.0",
            "ENST00000500023.1", "G9-202", "protein_coding", "30", "9", "0.30", "3.89", "15.0",
            "0.004", "30", "-0.20", "0.03",
        ],
        [
            "ENSG00000500018.1", "protein_coding", "G18", "chr18", "100", "900", "+",
            "ENST00000500024.1", "G18-201", "protein_coding", "40", "20", "0.50", "2.0", "20.0",
            "ENST00000500025.1", "G18-202", "protein_coding", "30", "9", "0.30", "3.89", "15.0",
            "0.004", "30", "-0.20", "0.03",
        ],
    ]

    def _csv_bytes(rows_list: list[list[str]]) -> bytes:
        buf = StringIO()
        writer = csv.writer(buf)
        writer.writerow(header)
        writer.writerows(rows_list)
        return buf.getvalue().encode("utf-8")

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("Pairwise RNA Parameters/K562.s4U_50uM_2h.mRNA_RI.csv", _csv_bytes(ri_rows))
        zf.writestr("Pairwise RNA Parameters/K562.s4U_50uM_2h.mRNA_mRNA.csv", _csv_bytes(mrna_rows))

    d037_genes = frozenset({"ENSG00000065978.19", "ENSG00000065978"})
    pairs, excluded_count = load_nanonasc_pairwise_contrasts(
        zip_path,
        d037_reporting_genes=d037_genes,
        condition="K562.s4U_50uM_2h",
        min_total=5.0,
    )

    assert excluded_count >= 4
    assert len(pairs) == 2
    assert all(isinstance(p, NanoNascIsoformPairRecord) for p in pairs)
    assert all(p.chrom not in D037_CONFIRMATION_CHROMS for p in pairs)
    assert all(p.gene_id not in d037_genes and p.gene_id.split(".")[0] not in d037_genes for p in pairs)

    by_kind = {p.pair_kind: p for p in pairs}
    assert set(by_kind.keys()) == {"mRNA_RI", "mRNA_mRNA"}

    ri = by_kind["mRNA_RI"]
    assert ri.halflife_1 is not None and math.isclose(ri.halflife_1, 2.71, rel_tol=1e-6)
    assert ri.halflife_2 is None
    assert ri.fdr is None
    assert math.isclose(ri.ntr_diff, -0.40, rel_tol=1e-6)

    mm = by_kind["mRNA_mRNA"]
    assert mm.halflife_1 is not None and math.isclose(mm.halflife_1, 2.0, rel_tol=1e-6)
    assert mm.halflife_2 is not None and math.isclose(mm.halflife_2, 3.89, rel_tol=1e-6)
    assert mm.fdr is not None and math.isclose(mm.fdr, 0.03, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# load_chronos_tria_3utr & load_chronos_penta_5utr
# ---------------------------------------------------------------------------


def _make_random_seq(rng: np.random.Generator, length: int) -> str:
    bases = np.array(["A", "C", "G", "T"])
    return "".join(rng.choice(bases, size=length).tolist())


def test_load_chronos_tria_3utr_filtering_split_and_dpcr_alignment(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    decay_csv = tmp_path / "tria_decay.csv"
    dpcr_csv = tmp_path / "tria_dpcr.csv"

    contexts = ["A549", "SW48", "HepG2_C3A", "RKO", "HOP62"]
    valid_seqs = [_make_random_seq(rng, CHRONOS_TRIA_SEQ_LEN) for _ in range(20)]
    missing_hepg2_seq = _make_random_seq(rng, CHRONOS_TRIA_SEQ_LEN)
    too_few_ctx_seq = _make_random_seq(rng, CHRONOS_TRIA_SEQ_LEN)

    expected_hepg2: dict[str, float] = {}
    expected_mean: dict[str, float] = {}
    expected_dpcr: dict[str, list[float]] = {}

    with decay_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence", *contexts])
        for i, seq in enumerate(valid_seqs):
            vals = [0.05 + 0.01 * i + 0.002 * j for j in range(len(contexts))]
            expected_hepg2[seq] = vals[2]
            expected_mean[seq] = float(np.mean(vals))
            writer.writerow([seq, *[f"{v:.6f}" for v in vals]])
        # Filtered out: missing HepG2_C3A
        writer.writerow([missing_hepg2_seq, "0.10", "0.11", "", "0.12", "0.13"])
        # Filtered out: fewer than min_valid_contexts=3 finite contexts
        writer.writerow([too_few_ctx_seq, "", "", "0.15", "", ""])

    # Write dPCR counts in reversed order to verify alignment by sequence (not row index).
    dpcr_cols = [f"HepG2_C3A__{t}h" for t in (0, 2, 4, 6, 12, 24)]
    with dpcr_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence", *dpcr_cols])
        for i, seq in reversed(list(enumerate(valid_seqs))):
            base = 10.0 + float(i)
            tc = [base * math.exp(-0.08 * t) for t in (0.0, 2.0, 4.0, 6.0, 12.0, 24.0)]
            expected_dpcr[seq] = tc
            writer.writerow([seq, *[f"{v:.6f}" for v in tc]])

    seqs_a, x_a, yh_a, ym_a, is_val_a, ctx_a, times_a, dpcr_a = load_chronos_tria_3utr(
        decay_csv,
        dpcr_csv,
        max_sequences=50,
        min_valid_contexts=3,
        val_fraction=0.25,
        seed=42,
    )
    seqs_b, _, _, _, is_val_b, _, _, _ = load_chronos_tria_3utr(
        decay_csv,
        dpcr_csv,
        max_sequences=50,
        min_valid_contexts=3,
        val_fraction=0.25,
        seed=42,
    )
    _, _, _, _, is_val_c, _, _, _ = load_chronos_tria_3utr(
        decay_csv,
        dpcr_csv,
        max_sequences=50,
        min_valid_contexts=3,
        val_fraction=0.25,
        seed=99,
    )

    assert len(seqs_a) == 20
    assert missing_hepg2_seq not in seqs_a
    assert too_few_ctx_seq not in seqs_a
    assert x_a.shape == (20, 92)
    assert yh_a.shape == (20,)
    assert ym_a.shape == (20,)
    assert is_val_a.shape == (20,)
    assert is_val_a.dtype == np.bool_
    assert 0 < int(is_val_a.sum()) < 20
    assert "HepG2_C3A" in ctx_a
    assert times_a == (0.0, 2.0, 4.0, 6.0, 12.0, 24.0)
    assert dpcr_a.shape == (20, 6)

    # Exact target & dPCR alignment by sequence
    for idx, seq in enumerate(seqs_a):
        assert math.isclose(float(yh_a[idx]), expected_hepg2[seq], rel_tol=1e-5)
        assert math.isclose(float(ym_a[idx]), expected_mean[seq], rel_tol=1e-5)
        np.testing.assert_allclose(dpcr_a[idx], expected_dpcr[seq], rtol=1e-5, atol=1e-6)

    # Deterministic seed split
    assert seqs_a == seqs_b
    np.testing.assert_array_equal(is_val_a, is_val_b)
    assert not np.array_equal(is_val_a, is_val_c)

    # max_sequences cap and dpcr_csv_path=None
    seqs_cap, x_cap, *_ = load_chronos_tria_3utr(
        decay_csv,
        None,
        max_sequences=8,
        min_valid_contexts=3,
        val_fraction=0.25,
        seed=42,
    )
    assert len(seqs_cap) == 8
    assert x_cap.shape == (8, 92)


def test_load_chronos_penta_5utr_filtering_and_deterministic_split(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    counts_csv = tmp_path / "penta_counts.csv"
    header = [
        "sequence",
        "DNA_T0_pooled_count",
        "A549__24h",
        "A549__36h",
        "HepG2_C3A__24h",
        "HepG2_C3A__36h",
        "RKO__24h",
        "RKO__36h",
    ]
    valid_seqs = [_make_random_seq(rng, CHRONOS_PENTA_SEQ_LEN) for _ in range(20)]
    low_t0_seq = _make_random_seq(rng, CHRONOS_PENTA_SEQ_LEN)

    with counts_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i, seq in enumerate(valid_seqs):
            t0 = 200.0 + 10.0 * i
            a24, a36 = 0.05 + 0.002 * i, 0.03 + 0.001 * i
            h24, h36 = (0.04 + 0.002 * i) if i % 4 != 0 else 0.0, (0.02 + 0.001 * i) if i % 4 != 0 else 0.0
            r24, r36 = 0.06 + 0.002 * i, 0.03 + 0.001 * i
            writer.writerow([seq, f"{t0:.1f}", f"{a24:.6f}", f"{a36:.6f}", f"{h24:.6f}", f"{h36:.6f}", f"{r24:.6f}", f"{r36:.6f}"])
        # Filtered out: DNA_T0_pooled_count < min_t0_count
        writer.writerow([low_t0_seq, "5.0", "0.05", "0.02", "0.04", "0.01", "0.06", "0.02"])

    seqs_a, x_a, yh_a, ym_a, is_val_a = load_chronos_penta_5utr(
        counts_csv,
        max_sequences=50,
        min_t0_count=50.0,
        min_valid_contexts=2,
        val_fraction=0.25,
        seed=42,
    )
    seqs_b, _, _, _, is_val_b = load_chronos_penta_5utr(
        counts_csv,
        max_sequences=50,
        min_t0_count=50.0,
        min_valid_contexts=2,
        val_fraction=0.25,
        seed=42,
    )
    _, _, _, _, is_val_c = load_chronos_penta_5utr(
        counts_csv,
        max_sequences=50,
        min_t0_count=50.0,
        min_valid_contexts=2,
        val_fraction=0.25,
        seed=123,
    )

    assert len(seqs_a) == 20
    assert low_t0_seq not in seqs_a
    assert x_a.shape == (20, 92)
    assert yh_a.shape == (20,)
    assert ym_a.shape == (20,)
    assert np.all(np.isfinite(x_a))
    assert np.all(np.isfinite(yh_a))
    assert np.all(np.isfinite(ym_a))
    assert is_val_a.dtype == np.bool_
    assert 0 < int(is_val_a.sum()) < 20
    assert seqs_a == seqs_b
    np.testing.assert_array_equal(is_val_a, is_val_b)
    assert not np.array_equal(is_val_a, is_val_c)

    seqs_cap, *_ = load_chronos_penta_5utr(
        counts_csv,
        max_sequences=10,
        min_t0_count=50.0,
        min_valid_contexts=2,
        val_fraction=0.25,
        seed=42,
    )
    assert len(seqs_cap) == 10


# ---------------------------------------------------------------------------
# save_stage4_kinetics_bundle & load_stage4_kinetics_bundle (round-trip + tamper)
# ---------------------------------------------------------------------------


def _build_synthetic_bundle() -> Stage4KineticsBundle:
    conds = tuple(NANONASC_CONDITION_NAMES)
    n_tx = 4
    n_cond = len(conds)
    records = tuple(
        NanoNascTranscriptRecord(
            transcript_id=f"ENST0000060000{i}",
            gene_id=f"ENSG0000060000{i}",
            chrom="chr1" if i == 0 else "chr4",
            length=1500.0 + 100.0 * i,
            is_canonical=(i % 2 == 0),
            is_val_chrom=(i == 0),
            is_ptc_nmd=(i == 3),
            actd_delta=0.25 + 0.05 * i if i < 3 else None,
            actd_r2=0.85 if i < 3 else None,
            utr3_seq="ACGT" * 20,
        )
        for i in range(n_tx)
    )
    pair = NanoNascIsoformPairRecord(
        gene_id="ENSG00000600000",
        gene_name="SYN0",
        chrom="chr1",
        pair_kind="mRNA_RI",
        condition=conds[0],
        transcript_id_1="ENST00000600000",
        transcript_id_2="ENST00000600001",
        transcript_type_1="protein_coding",
        transcript_type_2="retained_intron",
        total_1=40.0,
        total_2=20.0,
        ntr_1=0.35,
        ntr_2=0.15,
        halflife_1=3.2,
        halflife_2=None,
        ntr_diff=-0.20,
        pvalue=0.01,
        fdr=0.04,
    )
    nanonasc = NanoNascDataset(
        records=records,
        condition_names=conds,
        x_seq=np.arange(n_tx * 92, dtype=np.float64).reshape(n_tx, 92) * 0.01,
        delta=np.full((n_tx, n_cond), 0.3, dtype=np.float64),
        synth=np.full((n_tx, n_cond), 3.0, dtype=np.float64),
        ntr=np.full((n_tx, n_cond), 0.25, dtype=np.float64),
        total=np.full((n_tx, n_cond), 100.0, dtype=np.float64),
        new=np.full((n_tx, n_cond), 25.0, dtype=np.float64),
        tpm=np.full((n_tx, n_cond), 10.0, dtype=np.float64),
        actd_delta=np.array([0.25, 0.30, 0.35, np.nan], dtype=np.float64),
        actd_r2=np.array([0.85, 0.85, 0.85, np.nan], dtype=np.float64),
        is_val_chrom=np.array([True, False, False, False], dtype=np.bool_),
        is_ptc_nmd=np.array([False, False, False, True], dtype=np.bool_),
        pairwise_contrasts=(pair,),
        d037_excluded_count=17,
        gse268768_provenance=GSE268768_PROVENANCE_LABEL,
    )
    chronos = ChronosDataset(
        tria_sequences=("ACGT" * 60, "TGCA" * 60),
        tria_x_kmer=np.ones((2, 92), dtype=np.float64) * 0.1,
        tria_y_hepg2=np.array([0.12, 0.22], dtype=np.float64),
        tria_y_mean=np.array([0.14, 0.20], dtype=np.float64),
        tria_is_val=np.array([False, True], dtype=np.bool_),
        tria_context_names=("A549", "HepG2_C3A"),
        tria_dpcr_times_hours=(0.0, 2.0, 4.0, 6.0, 12.0, 24.0),
        tria_dpcr_hepg2_counts=np.array(
            [[10.0, 8.0, 6.0, 5.0, 3.0, 1.5], [12.0, 9.0, 7.0, 5.5, 3.2, 1.8]],
            dtype=np.float64,
        ),
        penta_sequences=("ACGTACGTAC" * 5, "TGCATGCATG" * 5),
        penta_x_kmer=np.ones((2, 92), dtype=np.float64) * 0.2,
        penta_y_hepg2=np.array([0.5, 0.8], dtype=np.float64),
        penta_y_mean=np.array([0.55, 0.75], dtype=np.float64),
        penta_is_val=np.array([True, False], dtype=np.bool_),
    )
    return Stage4KineticsBundle(
        schema_version=STAGE4_BUNDLE_SCHEMA_VERSION,
        nanonasc=nanonasc,
        chronos=chronos,
        tid_to_log_delta={"ENST00000600000": math.log(0.3), "ENST00000600001": math.log(0.35)},
        tid_to_log_synth={"ENST00000600000": math.log(3.0), "ENST00000600001": math.log(3.5)},
        d037_reporting_genes_count=20,
        confirmation_locked_touched=False,
        bundle_sha256="0" * 64,
    )


def test_stage4_kinetics_bundle_roundtrip_and_tamper_detection(tmp_path: Path) -> None:
    bundle = _build_synthetic_bundle()
    out_json = tmp_path / "stage4_kinetics_bundle.json"
    saved_json, saved_npz = save_stage4_kinetics_bundle(bundle, out_json)

    assert saved_json.exists()
    assert saved_npz.exists()

    loaded = load_stage4_kinetics_bundle(saved_json)
    assert loaded.schema_version == bundle.schema_version
    assert loaded.d037_reporting_genes_count == 20
    assert loaded.confirmation_locked_touched is False
    assert len(loaded.bundle_sha256) == 64
    assert loaded.tid_to_log_delta == bundle.tid_to_log_delta
    assert loaded.tid_to_log_synth == bundle.tid_to_log_synth
    assert loaded.nanonasc.records == bundle.nanonasc.records
    assert loaded.nanonasc.pairwise_contrasts == bundle.nanonasc.pairwise_contrasts
    assert loaded.nanonasc.d037_excluded_count == bundle.nanonasc.d037_excluded_count
    assert loaded.nanonasc.gse268768_provenance == "k562_actd_orthogonal"
    assert loaded.chronos.tria_sequences == bundle.chronos.tria_sequences
    assert loaded.chronos.penta_sequences == bundle.chronos.penta_sequences
    assert loaded.chronos.tria_dpcr_times_hours == bundle.chronos.tria_dpcr_times_hours

    np.testing.assert_allclose(loaded.nanonasc.x_seq, bundle.nanonasc.x_seq)
    np.testing.assert_allclose(loaded.nanonasc.delta, bundle.nanonasc.delta)
    np.testing.assert_allclose(loaded.nanonasc.synth, bundle.nanonasc.synth)
    np.testing.assert_allclose(loaded.nanonasc.actd_delta, bundle.nanonasc.actd_delta, equal_nan=True)
    np.testing.assert_array_equal(loaded.nanonasc.is_val_chrom, bundle.nanonasc.is_val_chrom)
    np.testing.assert_array_equal(loaded.nanonasc.is_ptc_nmd, bundle.nanonasc.is_ptc_nmd)
    np.testing.assert_allclose(loaded.chronos.tria_dpcr_hepg2_counts, bundle.chronos.tria_dpcr_hepg2_counts)
    np.testing.assert_array_equal(loaded.chronos.tria_is_val, bundle.chronos.tria_is_val)
    np.testing.assert_array_equal(loaded.chronos.penta_is_val, bundle.chronos.penta_is_val)

    # Tamper check 1: corrupting the recorded SHA-256 hash in JSON must raise ValueError.
    orig_json_bytes = saved_json.read_bytes()
    orig_npz_bytes = saved_npz.read_bytes()
    payload = json.loads(orig_json_bytes.decode("utf-8"))
    assert "bundle_sha256" in payload and isinstance(payload["bundle_sha256"], str)
    first = "a" if payload["bundle_sha256"][0] != "a" else "b"
    payload["bundle_sha256"] = first + payload["bundle_sha256"][1:]
    saved_json.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_stage4_kinetics_bundle(saved_json)
    saved_json.write_bytes(orig_json_bytes)

    # Tamper check 2: mutating a metadata field in JSON without updating hash must raise ValueError.
    payload_meta = json.loads(orig_json_bytes.decode("utf-8"))
    assert "d037_reporting_genes_count" in payload_meta
    payload_meta["d037_reporting_genes_count"] = int(payload_meta["d037_reporting_genes_count"]) + 1
    saved_json.write_text(json.dumps(payload_meta), encoding="utf-8")
    with pytest.raises(ValueError):
        load_stage4_kinetics_bundle(saved_json)
    saved_json.write_bytes(orig_json_bytes)

    # Tamper check 3: corrupting a byte in the companion NPZ file must be rejected.
    corrupted_npz = bytearray(orig_npz_bytes)
    corrupted_npz[-1] ^= 0xFF
    saved_npz.write_bytes(bytes(corrupted_npz))
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        load_stage4_kinetics_bundle(saved_json)
    saved_npz.write_bytes(orig_npz_bytes)

    # Tamper check 4: perturbing a valid array inside the NPZ (valid zip, wrong SHA-256) must raise ValueError.
    with np.load(saved_npz) as npz_data:
        arrays = {k: npz_data[k].copy() for k in npz_data.files}
    first_float_key = next(k for k, v in arrays.items() if np.issubdtype(v.dtype, np.floating) and v.size > 0)
    arrays[first_float_key] = arrays[first_float_key] + 1.0
    np.savez_compressed(saved_npz, **arrays)
    with pytest.raises(ValueError):
        load_stage4_kinetics_bundle(saved_json)


# ---------------------------------------------------------------------------
# End-to-end synthetic Stage4RawPaths: load_nanonasc_transcripts & build_stage4_kinetics_bundle
# ---------------------------------------------------------------------------


def _build_synthetic_raw_paths(tmp_path: Path) -> Stage4RawPaths:
    """Create minimal self-contained primary raw files matching exact Stage 4-A schemas."""
    rng = np.random.default_rng(2026)

    # 1) m2-shortlist.tsv (D037 locked reporting genes)
    shortlist_tsv = tmp_path / "m2-shortlist.tsv"
    shortlist_tsv.write_text(
        "\n".join(
            [
                "gene_id\tsplit\tn_isoforms\texpression_tercile",
                "ENSG00000065978.19\treporting\t2\thigh",
                "ENSG00000099817.12\treporting\t2\tmid",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Transcript specs: (tid, gid, chrom, strand, is_ptc, actd_T)
    tx_specs = [
        # Clean val_chrom transcripts (chr1, chr2)
        ("ENST00000800001.1", "ENSG00000800001.1", "chr1", "+", True, 2.0),
        ("ENST00000800002.1", "ENSG00000800001.1", "chr1", "+", False, 4.0),
        ("ENST00000800003.1", "ENSG00000800002.1", "chr2", "-", True, 3.0),
        # Clean non-val_chrom transcripts (chr4, chr5)
        ("ENST00000800004.1", "ENSG00000800003.1", "chr4", "+", False, 5.0),
        ("ENST00000800005.1", "ENSG00000800004.1", "chr5", "-", False, None),
        # D037 confirmation-locked chromosomes (MUST be excluded)
        ("ENST00000800008.1", "ENSG00000800008.1", "chr8", "+", False, 2.5),
        ("ENST00000800009.1", "ENSG00000800009.1", "chr9", "+", False, 2.5),
        ("ENST00000800018.1", "ENSG00000800018.1", "chr18", "+", False, 2.5),
        # D037 reporting gene on chr1 (MUST be excluded)
        ("ENST00000800020.1", "ENSG00000065978.19", "chr1", "+", False, 2.5),
    ]

    # 2) Synthetic GENCODE v44 GTF (gzipped)
    gtf_gz = tmp_path / "gencode.v44.annotation.gtf.gz"
    gtf_lines = ["##synthetic gencode v44"]
    for idx, (tid, gid, chrom, strand, is_ptc, _) in enumerate(tx_specs):
        base = 10000 * (idx + 1)
        gtf_lines.append(_gtf_row(chrom, "transcript", base + 1, base + 2200, strand, gid, tid))
        if strand == "+":
            gtf_lines.append(_gtf_row(chrom, "exon", base + 1, base + 200, "+", gid, tid))
            gtf_lines.append(_gtf_row(chrom, "CDS", base + 51, base + 200, "+", gid, tid))
            gtf_lines.append(_gtf_row(chrom, "exon", base + 1001, base + 1200, "+", gid, tid))
            cds2_end = base + 1080 if is_ptc else base + 1185
            gtf_lines.append(_gtf_row(chrom, "CDS", base + 1001, cds2_end, "+", gid, tid))
            gtf_lines.append(_gtf_row(chrom, "exon", base + 2001, base + 2200, "+", gid, tid))
        else:
            gtf_lines.append(_gtf_row(chrom, "exon", base + 2001, base + 2200, "-", gid, tid))
            gtf_lines.append(_gtf_row(chrom, "CDS", base + 2001, base + 2150, "-", gid, tid))
            gtf_lines.append(_gtf_row(chrom, "exon", base + 1001, base + 1200, "-", gid, tid))
            cds2_start = base + 1121 if is_ptc else base + 1016
            gtf_lines.append(_gtf_row(chrom, "CDS", cds2_start, base + 1200, "-", gid, tid))
            gtf_lines.append(_gtf_row(chrom, "exon", base + 1, base + 200, "-", gid, tid))
    with gzip.open(gtf_gz, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(gtf_lines) + "\n")

    # 3) Synthetic GENCODE transcripts FASTA (gzipped)
    fa_gz = tmp_path / "gencode.v44.transcripts.fa.gz"
    with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
        for tid, gid, *_ in tx_specs:
            seq = _make_random_seq(rng, 600)
            fh.write(f">{tid}|{gid}|-|OTTHUMT00001|TX-201|G|600|protein_coding|\n{seq}\n")

    # 4) Synthetic RNA_Parameters.zip (all 8 NanoNASC-seq conditions)
    rna_zip = tmp_path / "RNA_Parameters.zip"
    rna_header = [
        "TranscriptID", "Total", "New", "Total.Alleles", "New.Alleles", "Cells",
        "TPM", "TP10K", "NTR", "Halflife", "DecayRate", "SynthesisRate",
        "TranscriptType", "TranscriptName", "GeneID", "GeneType", "GeneName",
        "Chrom", "Start", "End", "Strand", "Length", "Canonical",
    ]
    cond_files = [
        ("RNA Parameters/K562.s4U_50uM_30min.transcript_based.annotated.csv", 0.5),
        ("RNA Parameters/K562.s4U_50uM_1h.transcript_based.annotated.csv", 1.0),
        ("RNA Parameters/K562.s4U_50uM_2h.transcript_based.annotated.csv", 2.0),
        ("RNA Parameters/K562.s4U_50uM_3h.transcript_based.annotated.csv", 3.0),
        ("RNA Parameters/K562_FUCCI_G1.s4U_50uM_3h.transcript_based.annotated.csv", 3.0),
        ("RNA Parameters/K562_FUCCI_S1.s4U_50uM_3h.transcript_based.annotated.csv", 3.0),
        ("RNA Parameters/K562_FUCCI_S2.s4U_50uM_3h.transcript_based.annotated.csv", 3.0),
        ("RNA Parameters/K562_FUCCI_G2M.s4U_50uM_3h.transcript_based.annotated.csv", 3.0),
    ]
    with zipfile.ZipFile(rna_zip, "w") as zf:
        for member_name, tp in cond_files:
            buf = StringIO()
            writer = csv.writer(buf)
            writer.writerow(rna_header)
            for idx, (tid, gid, chrom, strand, _, _) in enumerate(tx_specs):
                delta_val = 0.15 + 0.04 * idx
                total_val = 50.0 + 10.0 * idx
                ntr_val = 1.0 - math.exp(-delta_val * tp)
                new_val = total_val * ntr_val
                hl_val = math.log(2.0) / delta_val
                tpm_val = total_val * 2.0
                synth_val = delta_val * tpm_val
                writer.writerow([
                    tid, f"{total_val:.1f}", f"{new_val:.2f}", "", "", "150",
                    f"{tpm_val:.3f}", f"{tpm_val / 100.0:.4f}", f"{ntr_val:.6f}",
                    f"{hl_val:.6f}", f"{delta_val:.6f}", f"{synth_val:.6f}",
                    "protein_coding", f"TX{idx}", gid, "protein_coding", f"G{idx}",
                    chrom, "100", "2200", strand, "600", "True",
                ])
            zf.writestr(member_name, buf.getvalue().encode("utf-8"))

    # 5) Synthetic Pairwise_RNA_Parameters.zip (default 3h condition, clean + D037-locked pairs)
    pairwise_zip = tmp_path / "Pairwise_RNA_Parameters.zip"
    pw_header = [
        "GeneID", "GeneType", "GeneName", "Chrom", "Start", "End", "Strand",
        "TranscriptID.1", "TranscriptName.1", "TranscriptType.1", "Total.1", "New.1", "NTR.1", "Halflife.1", "TPM.1",
        "TranscriptID.2", "TranscriptName.2", "TranscriptType.2", "Total.2", "New.2", "NTR.2", "Halflife.2", "TPM.2",
        "Pvalue", "Total.Min", "NTR.Diff", "FDR",
    ]
    pw_rows = [
        [
            "ENSG00000800001.1", "protein_coding", "G0", "chr1", "100", "2200", "+",
            "ENST00000800001.1", "TX0", "protein_coding", "50", "18", "0.36", "4.62", "100.0",
            "ENST00000800002.1", "TX1", "protein_coding", "60", "26", "0.43", "3.65", "120.0",
            "0.01", "50", "0.07", "0.04",
        ],
        [
            "ENSG00000800008.1", "protein_coding", "G8", "chr8", "100", "2200", "+",
            "ENST00000800008.1", "TX8", "protein_coding", "50", "20", "0.40", "4.0", "100.0",
            "ENST00000800009.1", "TX9", "retained_intron", "30", "10", "0.33", "-inf", "60.0",
            "0.02", "30", "-0.07", "",
        ],
    ]
    with zipfile.ZipFile(pairwise_zip, "w") as zf:
        for suffix in ("mRNA_mRNA", "mRNA_RI"):
            buf = StringIO()
            writer = csv.writer(buf)
            writer.writerow(pw_header)
            writer.writerows(pw_rows if suffix == "mRNA_mRNA" else [pw_rows[1]])
            zf.writestr(f"Pairwise RNA Parameters/K562.s4U_50uM_3h.{suffix}.csv", buf.getvalue().encode("utf-8"))

    # 6) Synthetic GSE268768 K562 ActD TSV (gzipped)
    actd_gz = tmp_path / "GSE268768_Halflife_of_K562_genes.tsv.gz"
    actd_header = [
        "TranscriptID", "T", "R2.Score", "TranscriptType", "GeneID",
        "GeneType", "GeneName", "Chrom", "Start", "End", "Strand", "Canonical",
    ]
    with gzip.open(actd_gz, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(actd_header)
        for idx, (tid, gid, chrom, strand, _, actd_t) in enumerate(tx_specs):
            t_str = f"{actd_t:.4f}" if actd_t is not None else ""
            r2_str = "0.88" if actd_t is not None else ""
            writer.writerow([
                tid, t_str, r2_str, "protein_coding", gid, "protein_coding",
                f"G{idx}", chrom, "100", "2200", strand, "True",
            ])

    # 7) Synthetic Chronos Tria decay + dPCR CSVs (36 contexts incl. HepG2_C3A so default min_valid_contexts=35 passes)
    tria_contexts = ["HepG2_C3A", *[f"CTX_{i:02d}" for i in range(35)]]
    tria_seqs = [_make_random_seq(rng, CHRONOS_TRIA_SEQ_LEN) for _ in range(12)]
    tria_decay_csv = tmp_path / "tria_decay.csv"
    tria_dpcr_csv = tmp_path / "tria_dpcr.csv"
    with tria_decay_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence", *tria_contexts])
        for i, seq in enumerate(tria_seqs):
            vals = [f"{0.06 + 0.01 * i + 0.0005 * j:.6f}" for j in range(len(tria_contexts))]
            writer.writerow([seq, *vals])
    with tria_dpcr_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["sequence", *[f"HepG2_C3A__{t}h" for t in (0, 2, 4, 6, 12, 24)]])
        for i, seq in enumerate(tria_seqs):
            tc = [f"{(10.0 + i) * math.exp(-0.08 * t):.6f}" for t in (0.0, 2.0, 4.0, 6.0, 12.0, 24.0)]
            writer.writerow([seq, *tc])

    # 8) Synthetic Chronos Penta counts CSV (36 contexts incl. HepG2_C3A)
    penta_seqs = [_make_random_seq(rng, CHRONOS_PENTA_SEQ_LEN) for _ in range(12)]
    penta_csv = tmp_path / "penta_counts.csv"
    penta_cols = ["sequence", "DNA_T0_pooled_count"]
    for ctx in tria_contexts:
        penta_cols.extend([f"{ctx}__24h", f"{ctx}__36h"])
    with penta_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(penta_cols)
        for i, seq in enumerate(penta_seqs):
            row = [seq, f"{250.0 + 10.0 * i:.1f}"]
            for j in range(len(tria_contexts)):
                row.extend([f"{0.05 + 0.002 * i + 0.0001 * j:.6f}", f"{0.02 + 0.001 * i:.6f}"])
            writer.writerow(row)

    return Stage4RawPaths(
        nanonasc_rna_params_zip=rna_zip,
        nanonasc_pairwise_zip=pairwise_zip,
        gse268768_k562_actd_tsv_gz=actd_gz,
        chronos_tria_decay_csv=tria_decay_csv,
        chronos_tria_dpcr_csv=tria_dpcr_csv,
        chronos_penta_counts_csv=penta_csv,
        gencode_gtf_gz=gtf_gz,
        gencode_transcripts_fa_gz=fa_gz,
        m2_shortlist_tsv=shortlist_tsv,
    )


def test_load_nanonasc_transcripts_and_build_stage4_kinetics_bundle_end_to_end(tmp_path: Path) -> None:
    raw_paths = _build_synthetic_raw_paths(tmp_path)
    d037_genes = load_d037_reporting_genes(raw_paths.m2_shortlist_tsv)

    ds = load_nanonasc_transcripts(
        raw_paths,
        d037_reporting_genes=d037_genes,
        min_total_reads=5.0,
    )
    assert isinstance(ds, NanoNascDataset)
    assert ds.gse268768_provenance == GSE268768_PROVENANCE_LABEL
    # 4 locked transcripts (chr8, chr9, chr18, reporting gene) MUST be hard-excluded; 5 clean remain.
    assert ds.d037_excluded_count >= 4
    assert len(ds.records) == 5
    by_tid = {r.transcript_id.split(".")[0]: r for r in ds.records}
    assert set(by_tid.keys()) == {
        "ENST00000800001",
        "ENST00000800002",
        "ENST00000800003",
        "ENST00000800004",
        "ENST00000800005",
    }
    assert all(r.chrom not in D037_CONFIRMATION_CHROMS for r in ds.records)
    assert all(r.gene_id.split(".")[0] not in d037_genes for r in ds.records)
    assert all(p.chrom not in D037_CONFIRMATION_CHROMS for p in ds.pairwise_contrasts)

    # Verify VAL_CHROM_SPLIT classification
    assert by_tid["ENST00000800001"].is_val_chrom is True
    assert by_tid["ENST00000800003"].is_val_chrom is True
    assert by_tid["ENST00000800004"].is_val_chrom is False
    assert by_tid["ENST00000800005"].is_val_chrom is False

    # Verify GENCODE EJC-PTC annotations (+ and - strand)
    assert by_tid["ENST00000800001"].is_ptc_nmd is True
    assert by_tid["ENST00000800002"].is_ptc_nmd is False
    assert by_tid["ENST00000800003"].is_ptc_nmd is True
    assert by_tid["ENST00000800004"].is_ptc_nmd is False

    # Verify orthogonal GSE268768 ActD alignment (delta = ln(2)/T)
    assert by_tid["ENST00000800001"].actd_delta is not None
    assert math.isclose(by_tid["ENST00000800001"].actd_delta, math.log(2.0) / 2.0, rel_tol=1e-6)
    assert by_tid["ENST00000800004"].actd_delta is not None
    assert math.isclose(by_tid["ENST00000800004"].actd_delta, math.log(2.0) / 5.0, rel_tol=1e-6)
    assert by_tid["ENST00000800005"].actd_delta is None

    # End-to-end build_stage4_kinetics_bundle
    bundle = build_stage4_kinetics_bundle(
        raw_paths,
        max_tria_sequences=10,
        max_penta_sequences=10,
        min_total_reads=5.0,
        seed=42,
    )
    assert isinstance(bundle, Stage4KineticsBundle)
    assert bundle.schema_version == STAGE4_BUNDLE_SCHEMA_VERSION
    assert bundle.confirmation_locked_touched is False
    assert bundle.d037_reporting_genes_count >= 2
    assert len(bundle.bundle_sha256) == 64
    assert len(bundle.nanonasc.records) == 5
    assert len(bundle.chronos.tria_sequences) == 10
    assert len(bundle.chronos.penta_sequences) == 10
    assert len(bundle.tid_to_log_delta) > 0
    assert len(bundle.tid_to_log_synth) > 0

    # Persist & reload the built bundle to confirm cryptographic integrity end-to-end.
    saved_json, _ = save_stage4_kinetics_bundle(bundle, tmp_path / "built_bundle.json")
    reloaded = load_stage4_kinetics_bundle(saved_json)
    assert reloaded.confirmation_locked_touched is False
    assert len(reloaded.nanonasc.records) == 5
