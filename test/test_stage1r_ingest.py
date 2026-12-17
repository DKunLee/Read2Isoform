"""Blind contract and adversarial tests for `read2iso.stage1r.ingest` (M12-T1 / M12-C1).

Written strictly against `src/read2iso/stage1r/ingest.pyi`,
`src/read2iso/stage1r/observation_v2.pyi`, and `docs/milestones/M12-stage1r-ingest.md`
with direct per-module imports and zero skips.
"""

from __future__ import annotations

import dataclasses
import gzip
import hashlib
import math
from pathlib import Path

import numpy as np
import pytest

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.ingest import (
    DEFAULT_EXCLUDE_FLAGS,
    DEFAULT_MIN_FREE_GIB,
    DiskGuardError,
    DiskGuardStatus,
    OarfishQuantEntry,
    RunIngestReceipt,
    RunIngestSpec,
    SpearfishV03Record,
    TranscriptMeta,
    build_sample_gene_likelihoods_from_hits,
    check_disk_guard,
    demux_crispore_barcodes,
    load_compact_likelihoods_npz,
    parse_oarfish_quant,
    parse_spearfish_v03_paf,
    parse_spearfish_v03_tsv,
    parse_spearfish_v03_tsv_records,
    parse_transcript_fasta_meta,
    run_sequential_fetch_map_delete,
    save_compact_likelihoods_npz,
)
from read2iso.stage1r.observation_v2 import SpearfishHit

SPEARFISH_V03_HEADER_15 = (
    "read\tread_len\tstrand\trank\ttranscript\tscore\tqstart\tqend\ttstart\ttend\tanchors\tanchored\tmax_disc\tflags\tqscore"
)
SPEARFISH_V03_HEADER_14 = (
    "read\tread_len\tstrand\trank\ttranscript\tscore\tqstart\tqend\ttstart\ttend\tanchors\tanchored\tmax_disc\tflags"
)


class TestDiskGuard:
    def test_defaults_and_pass_with_small_threshold(self, tmp_path: Path) -> None:
        assert DEFAULT_MIN_FREE_GIB == pytest.approx(60.0)
        assert isinstance(DEFAULT_EXCLUDE_FLAGS, frozenset)
        assert {"low_score", "low_coverage"}.issubset(DEFAULT_EXCLUDE_FLAGS)
        assert issubclass(DiskGuardError, RuntimeError)

        status = check_disk_guard(tmp_path, min_free_gib=1e-6)
        assert isinstance(status, DiskGuardStatus)
        assert status.ok is True
        assert status.free_bytes > 0
        assert status.total_bytes >= status.free_bytes
        assert status.free_gib == pytest.approx(status.free_bytes / (1024**3), rel=1e-6)
        assert status.min_free_gib == pytest.approx(1e-6)

        with pytest.raises(dataclasses.FrozenInstanceError):
            status.ok = False  # type: ignore[misc]

    def test_raises_disk_guard_error_and_supports_raise_on_fail_false(self, tmp_path: Path) -> None:
        huge_threshold_gib = 1.0e12
        with pytest.raises(DiskGuardError):
            check_disk_guard(tmp_path, min_free_gib=huge_threshold_gib, raise_on_fail=True)

        with pytest.raises(DiskGuardError):
            check_disk_guard(tmp_path, min_free_gib=huge_threshold_gib)

        status = check_disk_guard(tmp_path, min_free_gib=huge_threshold_gib, raise_on_fail=False)
        assert status.ok is False
        assert status.free_gib < huge_threshold_gib
        assert status.min_free_gib == pytest.approx(huge_threshold_gib)

    @pytest.mark.parametrize("bad_min_free", [0.0, -1.0, -60.0, float("nan"), float("inf"), float("-inf")])
    def test_rejects_invalid_min_free_gib(self, tmp_path: Path, bad_min_free: float) -> None:
        with pytest.raises(ValueError):
            check_disk_guard(tmp_path, min_free_gib=bad_min_free)


class TestSpearfishV03TsvAdapters:
    @staticmethod
    def _sample_15col_rows() -> list[str]:
        # r1 has 4 alignments:
        #   - rank 0: TX1 (score=100.0, qscore=50.0, flags='.') -> best by both score and qscore
        #   - rank 1: TX2 (score=95.0,  qscore=47.5, flags='rescued') -> retained; delta_q=-2.5, delta_s=-5.0
        #   - rank 2: TX3 (score=60.0,  qscore=20.0, flags='low_score') -> excluded by default
        #   - rank 3: TX4 (score=70.0,  qscore=30.0, flags='rescued,low_coverage') -> excluded by default
        # r2 has 2 alignments:
        #   - rank 0: TX2 (score=88.0,  qscore=40.0, flags='none') -> retained; delta=0.0
        #   - rank 1: TX1 (score=84.0,  qscore=39.0, flags='') -> retained; delta_q=-1.0, delta_s=-4.0
        return [
            "r1\t1200\t+\t0\tTX1\t100.0\t10\t1190\t50\t1230\t18\t1100\t12\t.\t50.0",
            "r1\t1200\t+\t1\tTX2\t95.0\t15\t1185\t80\t1250\t16\t1050\t15\trescued\t47.5",
            "r1\t1200\t-\t2\tTX3\t60.0\t20\t1100\t10\t1090\t8\t700\t40\tlow_score\t20.0",
            "r1\t1200\t+\t3\tTX4\t70.0\t20\t900\t10\t890\t9\t650\t35\trescued,low_coverage\t30.0",
            "r2\t850\t-\t0\tTX2\t88.0\t0\t850\t100\t950\t14\t800\t5\tnone\t40.0",
            "r2\t850\t-\t1\tTX1\t84.0\t5\t845\t120\t960\t12\t760\t8\t\t39.0",
        ]

    def test_parse_15col_headered_tsv_records_and_hits(self, tmp_path: Path) -> None:
        tsv_path = tmp_path / "spearfish_15col.tsv"
        tsv_path.write_text("\n".join([SPEARFISH_V03_HEADER_15, *self._sample_15col_rows()]) + "\n", encoding="utf-8")

        records = parse_spearfish_v03_tsv_records(tsv_path)
        assert len(records) == 6
        assert all(isinstance(r, SpearfishV03Record) for r in records)

        r0, r1, r2, r3, r4, r5 = records
        assert r0.read_name == "r1"
        assert r0.read_length == 1200
        assert r0.strand == "+"
        assert r0.rank == 0
        assert r0.transcript_id == "TX1"
        assert r0.score == pytest.approx(100.0)
        assert r0.qstart == 10 and r0.qend == 1190
        assert r0.tstart == 50 and r0.tend == 1230
        assert r0.anchors == 18 and r0.anchored == 1100 and r0.max_disc == 12
        assert r0.flags == ()
        assert r0.qscore == pytest.approx(50.0)

        assert r1.flags == ("rescued",)
        assert r2.flags == ("low_score",)
        assert set(r3.flags) == {"rescued", "low_coverage"}
        assert r4.flags == ()
        assert r5.flags == ()
        assert r4.strand == "-"

        # Default score_column="auto" selects qscore and filters low_score / low_coverage
        hits_auto = parse_spearfish_v03_tsv(tsv_path)
        assert all(isinstance(h, SpearfishHit) for h in hits_auto)
        by_key = {(h.read_name, h.transcript_id): h for h in hits_auto}
        assert set(by_key.keys()) == {("r1", "TX1"), ("r1", "TX2"), ("r2", "TX2"), ("r2", "TX1")}
        assert by_key[("r1", "TX1")].delta_score == pytest.approx(0.0)
        assert by_key[("r1", "TX2")].delta_score == pytest.approx(-2.5)
        assert by_key[("r2", "TX2")].delta_score == pytest.approx(0.0)
        assert by_key[("r2", "TX1")].delta_score == pytest.approx(-1.0)
        assert by_key[("r1", "TX1")].start == 50
        assert by_key[("r1", "TX1")].end == 1230
        assert by_key[("r1", "TX1")].read_length == 1200
        assert all(h.delta_score <= 0.0 for h in hits_auto)

        # Explicit score_column="qscore" matches "auto" on 15-col TSV
        hits_qscore = parse_spearfish_v03_tsv(tsv_path, score_column="qscore")
        assert hits_qscore == hits_auto

        # Explicit score_column="score" uses column `score` instead of `qscore`
        hits_score = parse_spearfish_v03_tsv(tsv_path, score_column="score")
        by_key_s = {(h.read_name, h.transcript_id): h for h in hits_score}
        assert by_key_s[("r1", "TX1")].delta_score == pytest.approx(0.0)
        assert by_key_s[("r1", "TX2")].delta_score == pytest.approx(-5.0)
        assert by_key_s[("r2", "TX2")].delta_score == pytest.approx(0.0)
        assert by_key_s[("r2", "TX1")].delta_score == pytest.approx(-4.0)

        # Empty exclude_flags retains low_score and low_coverage hits too
        hits_all = parse_spearfish_v03_tsv(tsv_path, exclude_flags=frozenset())
        assert len(hits_all) == 6
        assert all(h.delta_score <= 0.0 for h in hits_all)

    def test_parse_14col_without_qscore_and_qscore_request_raises(self, tmp_path: Path) -> None:
        rows_14 = []
        for row in self._sample_15col_rows():
            cols = row.split("\t")[:14]
            if not cols[13]:
                cols[13] = "."
            rows_14.append("\t".join(cols))
        tsv_14 = tmp_path / "spearfish_14col.tsv"
        tsv_14.write_text("\n".join([SPEARFISH_V03_HEADER_14, *rows_14]) + "\n", encoding="utf-8")

        records = parse_spearfish_v03_tsv_records(tsv_14)
        assert len(records) == 6
        assert all(r.qscore is None for r in records)

        # auto falls back cleanly to score
        hits_auto = parse_spearfish_v03_tsv(tsv_14, score_column="auto")
        by_key = {(h.read_name, h.transcript_id): h for h in hits_auto}
        assert set(by_key.keys()) == {("r1", "TX1"), ("r1", "TX2"), ("r2", "TX2"), ("r2", "TX1")}
        assert by_key[("r1", "TX1")].delta_score == pytest.approx(0.0)
        assert by_key[("r1", "TX2")].delta_score == pytest.approx(-5.0)

        hits_score = parse_spearfish_v03_tsv(tsv_14, score_column="score")
        assert hits_score == hits_auto

        # Requesting qscore explicitly on 14-col TSV MUST raise ValueError
        with pytest.raises(ValueError):
            parse_spearfish_v03_tsv(tsv_14, score_column="qscore")

    def test_headerless_and_gzip_tsv_support(self, tmp_path: Path) -> None:
        rows_15 = self._sample_15col_rows()
        headerless_path = tmp_path / "headerless_15.tsv"
        headerless_path.write_text("\n".join(rows_15) + "\n", encoding="utf-8")

        gz_path = tmp_path / "headered_15.tsv.gz"
        with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
            fh.write("\n".join([SPEARFISH_V03_HEADER_15, *rows_15]) + "\n")

        recs_hl = parse_spearfish_v03_tsv_records(headerless_path)
        recs_gz = parse_spearfish_v03_tsv_records(gz_path)
        assert recs_hl == recs_gz
        assert len(recs_hl) == 6

        hits_hl = parse_spearfish_v03_tsv(headerless_path)
        hits_gz = parse_spearfish_v03_tsv(gz_path)
        assert hits_hl == hits_gz

    @pytest.mark.parametrize(
        "bad_content",
        [
            # Invalid qend <= qstart
            SPEARFISH_V03_HEADER_15 + "\nr1\t500\t+\t0\tTX1\t90.0\t100\t100\t10\t200\t5\t100\t1\t.\t40.0\n",
            # Invalid tend <= tstart
            SPEARFISH_V03_HEADER_15 + "\nr1\t500\t+\t0\tTX1\t90.0\t10\t200\t300\t200\t5\t100\t1\t.\t40.0\n",
            # Non-positive read_len
            SPEARFISH_V03_HEADER_15 + "\nr1\t0\t+\t0\tTX1\t90.0\t10\t200\t10\t200\t5\t100\t1\t.\t40.0\n",
            # Non-finite score
            SPEARFISH_V03_HEADER_15 + "\nr1\t500\t+\t0\tTX1\tnan\t10\t200\t10\t200\t5\t100\t1\t.\t40.0\n",
            # Invalid strand
            SPEARFISH_V03_HEADER_15 + "\nr1\t500\t*\t0\tTX1\t90.0\t10\t200\t10\t200\t5\t100\t1\t.\t40.0\n",
            # Truncated column count
            "r1\t500\t+\t0\tTX1\n",
        ],
    )
    def test_malformed_tsv_rows_raise_value_error(self, tmp_path: Path, bad_content: str) -> None:
        bad_path = tmp_path / "bad.tsv"
        bad_path.write_text(bad_content, encoding="utf-8")
        with pytest.raises(ValueError):
            parse_spearfish_v03_tsv_records(bad_path)


class TestSpearfishV03PafAdapter:
    def test_parse_paf_tags_flags_gzip_and_score_modes(self, tmp_path: Path) -> None:
        paf_lines = [
            "r1\t1000\t10\t990\t+\tTX1\t2000\t100\t1080\t950\t980\t60\tqs:f:55.0\tsc:f:110.0\tAS:i:105\tfl:Z:.",
            "r1\t1000\t15\t985\t+\tTX2\t2000\t120\t1090\t930\t970\t50\tqs:f:52.0\tsc:f:100.0\tAS:i:95\tfl:Z:rescued",
            "r1\t1000\t20\t800\t+\tTX3\t2000\t200\t980\t700\t780\t10\tqs:f:20.0\tsc:f:50.0\tAS:i:45\tfl:Z:low_score",
            "r1\t1000\t20\t700\t+\tTX4\t2000\t200\t880\t600\t680\t10\tqs:f:25.0\tsc:f:55.0\tAS:i:50\tfl:Z:low_coverage",
            "r2\t750\t0\t750\t-\tTX2\t2000\t50\t800\t720\t750\t60\tqs:f:42.0\tsc:f:90.0\tfl:Z:rescued",
        ]
        paf_path = tmp_path / "hits.paf"
        paf_path.write_text("\n".join(paf_lines) + "\n", encoding="utf-8")

        paf_gz = tmp_path / "hits.paf.gz"
        with gzip.open(paf_gz, "wt", encoding="utf-8") as fh:
            fh.write("\n".join(paf_lines) + "\n")

        hits_auto = parse_spearfish_v03_paf(paf_path, score_column="auto")
        hits_gz = parse_spearfish_v03_paf(paf_gz, score_column="auto")
        assert hits_auto == hits_gz

        by_key = {(h.read_name, h.transcript_id): h for h in hits_auto}
        assert set(by_key.keys()) == {("r1", "TX1"), ("r1", "TX2"), ("r2", "TX2")}
        assert by_key[("r1", "TX1")].delta_score == pytest.approx(0.0)
        assert by_key[("r1", "TX2")].delta_score == pytest.approx(-3.0)
        assert by_key[("r2", "TX2")].delta_score == pytest.approx(0.0)
        assert by_key[("r1", "TX1")].start == 100
        assert by_key[("r1", "TX1")].end == 1080
        assert by_key[("r1", "TX1")].read_length == 1000
        assert by_key[("r1", "TX1")].mapq == 60
        assert all(h.delta_score <= 0.0 for h in hits_auto)

        # score_column="score" uses sc:f: (-10.0) rather than qs:f: (-3.0)
        hits_score = parse_spearfish_v03_paf(paf_path, score_column="score")
        by_key_s = {(h.read_name, h.transcript_id): h for h in hits_score}
        assert by_key_s[("r1", "TX1")].delta_score == pytest.approx(0.0)
        assert by_key_s[("r1", "TX2")].delta_score == pytest.approx(-10.0)

        # AS:i: fallback when neither qs:f: nor sc:f: is present
        paf_as = tmp_path / "hits_as_only.paf"
        paf_as.write_text(
            "\n".join(
                [
                    "r3\t600\t0\t600\t+\tTX1\t1500\t10\t610\t580\t600\t60\tAS:i:200",
                    "r3\t600\t0\t600\t+\tTX2\t1500\t20\t620\t570\t600\t55\tAS:i:192",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        hits_as = parse_spearfish_v03_paf(paf_as, score_column="auto")
        by_key_as = {(h.read_name, h.transcript_id): h for h in hits_as}
        assert by_key_as[("r3", "TX1")].delta_score == pytest.approx(0.0)
        assert by_key_as[("r3", "TX2")].delta_score == pytest.approx(-8.0)

        # Requesting qscore when qs:f: is absent MUST raise ValueError
        with pytest.raises(ValueError):
            parse_spearfish_v03_paf(paf_as, score_column="qscore")


class TestOarfishQuantParser:
    def test_parse_valid_oarfish_quant(self, tmp_path: Path) -> None:
        quant_path = tmp_path / "sample.quant"
        quant_path.write_text(
            "\n".join(
                [
                    "tname\tlen\tnum_reads",
                    "ENST00000456328.2\t1657\t42.5",
                    "ENST00000450305.2\t632\t0.0",
                    "SIRV101\t1418\t310.25",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        entries = parse_oarfish_quant(quant_path)
        assert len(entries) == 3
        assert all(isinstance(e, OarfishQuantEntry) for e in entries)
        assert entries[0] == OarfishQuantEntry(transcript_id="ENST00000456328.2", length=1657, num_reads=42.5)
        assert entries[1] == OarfishQuantEntry(transcript_id="ENST00000450305.2", length=632, num_reads=0.0)
        assert entries[2] == OarfishQuantEntry(transcript_id="SIRV101", length=1418, num_reads=310.25)

    @pytest.mark.parametrize(
        "bad_quant",
        [
            # Duplicate transcript ID
            "tname\tlen\tnum_reads\nTX1\t1000\t10.0\nTX1\t1000\t5.0\n",
            # Negative num_reads
            "tname\tlen\tnum_reads\nTX1\t1000\t-0.1\n",
            # Non-finite num_reads
            "tname\tlen\tnum_reads\nTX1\t1000\tnan\n",
            # Zero length
            "tname\tlen\tnum_reads\nTX1\t0\t10.0\n",
            # Negative length
            "tname\tlen\tnum_reads\nTX1\t-50\t10.0\n",
            # Missing required column
            "tname\tlen\nTX1\t1000\n",
        ],
    )
    def test_parse_oarfish_quant_rejects_invalid_inputs(self, tmp_path: Path, bad_quant: str) -> None:
        p = tmp_path / "bad.quant"
        p.write_text(bad_quant, encoding="utf-8")
        with pytest.raises(ValueError):
            parse_oarfish_quant(p)


class TestTranscriptFastaMeta:
    def test_parse_gencode_pipe_headers_spike_ins_mixed_catalog_and_gzip(self, tmp_path: Path) -> None:
        fasta_text = "\n".join(
            [
                ">ENST00000456328.2|ENSG00000223972.5|OTTHUMG00000000961.2|OTTHUMT00000362751.1|DDX11L1-202|DDX11L1|10|processed_transcript|",
                "GGGCCC",
                "AAAA",
                ">SIRV101 SIRV spike-in transcript",
                "ggccaaaa",
                ">ERCC-00002 ERCC control",
                "ATATATATAT",
                ">Sequin_R1_01 Sequin control",
                "GCGCGCGC",
                ">CUSTOM_TX_1",
                "ACGTACGT",
            ]
        ) + "\n"

        fa_path = tmp_path / "mixed_ref.fa"
        fa_path.write_text(fasta_text, encoding="utf-8")

        fa_gz = tmp_path / "mixed_ref.fa.gz"
        with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
            fh.write(fasta_text)

        # Mixed catalog name containing spike-in keywords MUST NOT mark GENCODE ENST as spike-in!
        meta = parse_transcript_fasta_meta(
            fa_path,
            tx_to_gene={"CUSTOM_TX_1": "GENE_CUSTOM"},
            catalog="gencode_v44_sirv_ercc_sequins",
        )
        meta_gz = parse_transcript_fasta_meta(
            fa_gz,
            tx_to_gene={"CUSTOM_TX_1": "GENE_CUSTOM"},
            catalog="gencode_v44_sirv_ercc_sequins",
        )
        assert meta == meta_gz
        assert set(meta.keys()) == {"ENST00000456328.2", "SIRV101", "ERCC-00002", "Sequin_R1_01", "CUSTOM_TX_1"}

        gc_tx = meta["ENST00000456328.2"]
        assert isinstance(gc_tx, TranscriptMeta)
        assert gc_tx.gene_id == "ENSG00000223972.5"
        assert gc_tx.length == 10
        assert gc_tx.gc_content == pytest.approx(0.60)
        assert gc_tx.is_spike_in is False

        assert meta["SIRV101"].is_spike_in is True
        assert meta["SIRV101"].length == 8
        assert meta["SIRV101"].gc_content == pytest.approx(0.50)

        assert meta["ERCC-00002"].is_spike_in is True
        assert meta["ERCC-00002"].length == 10
        assert meta["ERCC-00002"].gc_content == pytest.approx(0.0)

        assert meta["Sequin_R1_01"].is_spike_in is True
        assert meta["Sequin_R1_01"].length == 8
        assert meta["Sequin_R1_01"].gc_content == pytest.approx(1.0)

        assert meta["CUSTOM_TX_1"].gene_id == "GENE_CUSTOM"
        assert meta["CUSTOM_TX_1"].length == 8
        assert meta["CUSTOM_TX_1"].gc_content == pytest.approx(0.50)
        assert meta["CUSTOM_TX_1"].is_spike_in is False


class TestGeneLikelihoodsAndCompactNpzRoundTrip:
    @staticmethod
    def _sample_tx_meta() -> dict[str, TranscriptMeta]:
        return {
            "TX_A1": TranscriptMeta("TX_A1", "GENE_A", "chr1", "+", 1500, 0.45, False, "GENCODE"),
            "TX_A2": TranscriptMeta("TX_A2", "GENE_A", "chr1", "+", 1500, 0.55, False, "GENCODE"),
            "TX_B1": TranscriptMeta("TX_B1", "GENE_B", "chr2", "-", 1500, 0.50, False, "GENCODE"),
            "TX_B2": TranscriptMeta("TX_B2", "GENE_B", "chr2", "-", 3000, 0.60, False, "GENCODE"),
            "TX_L1": TranscriptMeta("TX_L1", "GENE_LOW", "chr3", "+", 900, 0.40, False, "GENCODE"),
        }

    def test_build_gene_likelihoods_and_compact_npz_round_trip_pickle_free(self, tmp_path: Path) -> None:
        tx_meta = self._sample_tx_meta()
        hits = (
            # Deliberately out of gene_id order to verify deterministic sorting by gene_id
            SpearfishHit("r_b1", "TX_B1", 10, 610, 0.0, 600, 60),
            SpearfishHit("r_b2", "TX_B2", 20, 620, 0.0, 600, 60),
            SpearfishHit("r_a1", "TX_A1", 10, 510, 0.0, 500, 60),
            SpearfishHit("r_a1", "TX_A2", 10, 510, -2.0, 500, 40),
            SpearfishHit("r_a2", "TX_A2", 50, 550, 0.0, 500, 60),
            SpearfishHit("r_a3", "TX_A1", 100, 600, 0.0, 500, 60),
            # Only 1 read in GENE_LOW -> filtered out when min_reads_per_gene=2
            SpearfishHit("r_low", "TX_L1", 0, 400, 0.0, 400, 60),
            # Unmapped/unknown transcript not in tx_meta -> ignored cleanly
            SpearfishHit("r_unk", "TX_UNKNOWN", 0, 400, 0.0, 400, 60),
        )

        denom = 2.0
        records, gene_to_tx = build_sample_gene_likelihoods_from_hits(
            hits,
            tx_meta,
            "S_LONGBENCH_1",
            time=1.5,
            replicate=2,
            score_prob_denom=denom,
            min_reads_per_gene=2,
        )

        assert [r.gene_id for r in records] == ["GENE_A", "GENE_B"]
        assert set(gene_to_tx.keys()) == {"GENE_A", "GENE_B"}
        assert set(gene_to_tx["GENE_A"]) == {"TX_A1", "TX_A2"}
        assert set(gene_to_tx["GENE_B"]) == {"TX_B1", "TX_B2"}

        rec_a, rec_b = records
        assert isinstance(rec_a, ReadLikelihoods)
        assert rec_a.sample_id == "S_LONGBENCH_1"
        assert rec_a.time == pytest.approx(1.5)
        assert rec_a.replicate == 2
        assert rec_a.a.shape == (3, 2)
        assert rec_b.a.shape == (2, 2)

        # Verify multi-mapping read in GENE_A has exact exp(delta / denom) ratio
        arr_a = rec_a.a.toarray()
        tx_a1_idx = gene_to_tx["GENE_A"].index("TX_A1")
        tx_a2_idx = gene_to_tx["GENE_A"].index("TX_A2")
        multi_rows = [i for i in range(arr_a.shape[0]) if arr_a[i, tx_a1_idx] > 0.0 and arr_a[i, tx_a2_idx] > 0.0]
        assert len(multi_rows) == 1
        r_idx = multi_rows[0]
        assert arr_a[r_idx, tx_a2_idx] / arr_a[r_idx, tx_a1_idx] == pytest.approx(math.exp(-2.0 / denom), rel=1e-12)

        # Persist to compact .npz and verify SHA-256, pickle-free load, and exact CSR round-trip
        npz_path = tmp_path / "S_LONGBENCH_1.npz"
        meta_in: dict[str, object] = {"cohort_id": "longbench", "platform": "ONT_CDNA", "n_runs": 1}
        digest = save_compact_likelihoods_npz(npz_path, records, gene_to_tx, metadata=meta_in)
        assert len(digest) == 64
        assert digest == hashlib.sha256(npz_path.read_bytes()).hexdigest()

        # Pickle-free verification: every array inside the .npz loads cleanly with allow_pickle=False
        with np.load(npz_path, allow_pickle=False) as archive:
            assert len(archive.files) > 0
            for key in archive.files:
                _ = archive[key]

        loaded_records, loaded_g2t, loaded_meta = load_compact_likelihoods_npz(npz_path)
        assert len(loaded_records) == len(records)
        assert loaded_g2t == gene_to_tx
        assert loaded_meta["cohort_id"] == "longbench"
        assert loaded_meta["platform"] == "ONT_CDNA"

        for orig, loaded in zip(records, loaded_records, strict=True):
            assert loaded.gene_id == orig.gene_id
            assert loaded.sample_id == orig.sample_id
            assert loaded.time == pytest.approx(orig.time)
            assert loaded.replicate == orig.replicate
            assert loaded.a.shape == orig.a.shape
            np.testing.assert_allclose(loaded.a.toarray(), orig.a.toarray(), rtol=0.0, atol=0.0)

    def test_save_compact_likelihoods_npz_validation_errors(self, tmp_path: Path) -> None:
        tx_meta = self._sample_tx_meta()
        hits = (
            SpearfishHit("r1", "TX_A1", 0, 400, 0.0, 400, 60),
            SpearfishHit("r2", "TX_A2", 0, 400, 0.0, 400, 60),
        )
        records, g2t = build_sample_gene_likelihoods_from_hits(hits, tx_meta, "S1", min_reads_per_gene=1)
        assert len(records) == 1

        # Empty records
        with pytest.raises(ValueError):
            save_compact_likelihoods_npz(tmp_path / "empty.npz", [], {})

        # Duplicate (gene_id, sample_id)
        with pytest.raises(ValueError):
            save_compact_likelihoods_npz(tmp_path / "dup.npz", [records[0], records[0]], g2t)

        # Mismatched gene_to_transcripts column count
        with pytest.raises(ValueError):
            save_compact_likelihoods_npz(tmp_path / "mismatch.npz", records, {"GENE_A": ("TX_A1",)})


class TestCrisporeBarcodeDemux:
    def test_demux_assigns_confident_singlets_and_drops_low_umi_and_doublets(self) -> None:
        grna_counts = {
            "BC_SINGLET_1": {"gSRSF1": 25, "gCTRL": 2},  # purity 12.5 -> KEEP
            "BC_SINGLET_2": {"gPTBP1": 12},  # single dominant gRNA -> KEEP
            "BC_LOW_GRNA": {"gSRSF1": 3},  # < min_grna_umi=5 -> DROP
            "BC_LOW_HTO": {"gSRSF1": 20},  # HTO too low -> DROP
            "BC_GRNA_DOUBLET": {"gSRSF1": 20, "gPTBP1": 14},  # purity 1.43 < 3.0 -> DROP
            "BC_HTO_DOUBLET": {"gSRSF1": 30},  # HTO doublet -> DROP
            "BC_GRNA_TIE": {"gSRSF1": 15, "gPTBP1": 15},  # purity 1.0 < 3.0 -> DROP
            "BC_ONLY_GRNA": {"gSRSF1": 30},  # missing HTO -> DROP
        }
        hto_counts = {
            "BC_SINGLET_1": {"HTO_MDA_1": 40, "HTO_MDA_2": 4},  # purity 10.0 -> KEEP
            "BC_SINGLET_2": {"HTO_MDA_2": 18},  # single dominant HTO -> KEEP
            "BC_LOW_GRNA": {"HTO_MDA_1": 35},
            "BC_LOW_HTO": {"HTO_MDA_1": 2},  # < min_hto_umi=5 -> DROP
            "BC_GRNA_DOUBLET": {"HTO_MDA_1": 30},
            "BC_HTO_DOUBLET": {"HTO_MDA_1": 25, "HTO_MDA_2": 20},  # purity 1.25 < 3.0 -> DROP
            "BC_GRNA_TIE": {"HTO_MDA_1": 30},
            "BC_ONLY_HTO": {"HTO_MDA_1": 30},  # missing gRNA -> DROP
        }

        assigned = demux_crispore_barcodes(
            grna_counts,
            hto_counts,
            min_grna_umi=5,
            min_hto_umi=5,
            min_purity_ratio=3.0,
        )
        assert assigned == {
            "BC_SINGLET_1": ("gSRSF1", "HTO_MDA_1"),
            "BC_SINGLET_2": ("gPTBP1", "HTO_MDA_2"),
        }


class TestSequentialFetchMapDelete:
    def test_dry_run_validates_without_network_and_enforces_disk_guard(self, tmp_path: Path) -> None:
        work_dir = tmp_path / "work"
        out_dir = tmp_path / "out"
        work_dir.mkdir()
        out_dir.mkdir()
        index_path = tmp_path / "ref.sfi"
        index_path.write_bytes(b"SPEARFISH_INDEX_PLACEHOLDER")

        tx_meta = {
            "ENST00000456328.2": TranscriptMeta("ENST00000456328.2", "ENSG00000223972.5", "chr1", "+", 1657, 0.52, False, "GENCODE"),
        }
        spec = RunIngestSpec(
            run_id="SRR_DRY_001",
            cohort_id="longbench",
            sample_id="H1975_ONT_CDNA",
            platform="ONT_CDNA",
            source_url="https://example.invalid/SRR_DRY_001.fastq.gz",
            expected_size_bytes=1024,
            expected_md5=None,
            spearfish_preset="ont",
            delete_raw_after_map=True,
        )

        # Dry run with satisfiable disk guard must succeed without network transfer
        receipt = run_sequential_fetch_map_delete(
            spec,
            work_dir=work_dir,
            index_path=index_path,
            tx_meta=tx_meta,
            out_dir=out_dir,
            min_free_gib=1e-6,
            threads=2,
            run_oarfish=False,
            dry_run=True,
        )
        assert isinstance(receipt, RunIngestReceipt)
        assert receipt.run_id == "SRR_DRY_001"
        assert receipt.cohort_id == "longbench"
        assert receipt.sample_id == "H1975_ONT_CDNA"
        assert receipt.platform == "ONT_CDNA"
        assert receipt.status in ("completed", "skipped_existing")
        assert receipt.free_gib_after > 0.0

        # Disk guard enforcement: impossibly high min_free_gib must raise DiskGuardError or return blocked_disk_guard
        try:
            blocked_receipt = run_sequential_fetch_map_delete(
                spec,
                work_dir=work_dir,
                index_path=index_path,
                tx_meta=tx_meta,
                out_dir=out_dir,
                min_free_gib=1.0e12,
                threads=2,
                run_oarfish=False,
                dry_run=True,
            )
        except DiskGuardError:
            pass
        else:
            assert isinstance(blocked_receipt, RunIngestReceipt)
            assert blocked_receipt.status == "blocked_disk_guard"
            assert blocked_receipt.run_id == spec.run_id
