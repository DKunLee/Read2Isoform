"""Tests for read2iso.observation: minimap2 transcriptome alignments to per-read likelihoods (Oarfish 0.11.0).

Expected values come from the M6 brief's specification, typed out here by hand or by the small
helpers in this file (`_spec_withheld`, `_spec_bin_probs`, `exp`), not from the module's output.
"""

import hashlib
import math
import shutil
import subprocess
from dataclasses import asdict

import numpy as np
import pytest

from read2iso.likelihoods import validate_dataset
from read2iso.observation import (
    Alignment,
    CoverageModel,
    FilterSettings,
    KeptRead,
    SamRecord,
    _evidence_bins,
    filter_read,
    gene_likelihoods,
    is_withheld,
    minimap2_match_score,
    read_bam,
    terminal_run,
    transcriptome_likelihoods,
)

needs_samtools = pytest.mark.skipif(shutil.which("samtools") is None, reason="needs samtools on PATH")

SETTINGS = FilterSettings()
NO_TAIL = 0
BODY = "CGT" * 33 + "C"  # 100 bases that do not end in A
HEADER = [
    "@HD\tVN:1.6\tSO:unsorted",
    "@SQ\tSN:T1\tLN:1000",
    "@SQ\tSN:T2\tLN:1200",
    "@SQ\tSN:T3\tLN:800",
]
MINIMAP2_PG = "@PG\tID:minimap2\tPN:minimap2\tVN:2.28\tCL:minimap2 -ax map-ont ref.fa r.fq"


def dna(n):
    """Return a DNA string of length n whose last bases are not a poly-A run."""
    return ("ACGT" * n)[:n]


def rec(*, flag=0, ref_id=0, pos=0, cigar="100M", score=100, seq_len=100, name="read"):
    """Return one SamRecord with a DNA SEQ of length seq_len."""
    return SamRecord(name=name, flag=flag, ref_id=ref_id, pos=pos, cigar=cigar, seq=dna(seq_len), score=score)


def aln(transcript, start, end, weight=1.0):
    """Return one Alignment."""
    return Alignment(transcript=transcript, start=start, end=end, weight=weight)


def assert_alignments(actual, expected):
    """Check alignments field by field; `expected` holds (transcript, start, end, weight) tuples."""
    assert len(actual) == len(expected)
    for got, (transcript, start, end, weight) in zip(actual, expected, strict=True):
        assert (got.transcript, got.start, got.end) == (transcript, start, end)
        assert got.weight == pytest.approx(weight, rel=1e-12, abs=0.0)


def _spec_withheld(name, split_seed=0):
    """Withheld rule of the brief: first 8 bytes of SHA-256("<seed>:<name>"), big-endian, divisible by 10."""
    digest = hashlib.sha256(f"{split_seed}:{name}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10 == 0


def _spec_bin_probs(counts, total_weight, growth=2.0):
    """Stage 2 rule of the brief for one transcript, typed out for the tests.

    c_b = float32(count_b + W/100); E = mean of c_b; P_b = clip(1/(1 + exp(-growth (E - c_b)/E)), 1e-8, 0.99999).
    """
    c = np.float32(np.asarray(counts, dtype=np.float64) + total_weight / 100.0).astype(np.float64)
    e_mean = c.sum() / c.size
    probs = [1.0 / (1.0 + math.exp(-growth * (e_mean - cb) / e_mean)) for cb in c]
    return np.array([min(max(p, 1e-8), 0.99999) for p in probs])


def _hand_model(n_transcripts, overrides, length=1000):
    """Coverage model with 10 bins per transcript and given bin probabilities; all other bins are 0.5."""
    probs = []
    for t in range(n_transcripts):
        p = np.full(10, 0.5)
        for b, v in overrides.get(t, {}).items():
            p[b] = v
        probs.append(p)
    return CoverageModel(lengths=np.full(n_transcripts, length, dtype=np.int64), bin_width=100, bin_probs=tuple(probs))


def _write_bam(tmp_path, name, header, lines):
    """Write SAM text with the given header and record lines, and convert it to BAM with samtools view -b."""
    sam = tmp_path / f"{name}.sam"
    sam.write_text("\n".join([*header, *lines]) + "\n")
    bam = tmp_path / f"{name}.bam"
    subprocess.run(["samtools", "view", "-b", "-o", str(bam), str(sam)], check=True)
    return bam


def _sam_line(qname, flag, rname, pos, cigar, seq, score=None):
    """Return one SAM record line. pos is 1-based; use 0 with rname `*` for unmapped reads."""
    mapq = "0" if flag & 4 else "60"
    fields = [qname, str(flag), rname, str(pos), mapq, cigar, "*", "0", "0", seq, "*"]
    if score is not None:
        fields.append(f"AS:i:{score}")
    return "\t".join(fields)


def _mixed_read_lines():
    """Eight reads, one per outcome mix in the discard-count test. Hand counts are in that test."""
    return [
        _sam_line("r1", 0, "T1", 1, "100M", dna(100), 100),
        _sam_line("r2", 0, "T1", 1, "100M", dna(100), 100),
        _sam_line("r2", 256, "T2", 1, "100M", "*", 80),
        _sam_line("r3", 0, "T2", 1, "40M", dna(40), 80),
        _sam_line("r4", 4, "*", 0, "*", dna(100)),
        _sam_line("r5", 0, "T3", 1, "100M", dna(100), 100),
        _sam_line("r5", 2048, "T1", 1, "100M", "*", 100),
        _sam_line("r6", 0, "T1", 1, "98M102S", dna(200), 100),
        _sam_line("r7", 0, "T2", 1, "100M", dna(100), 0),
        _sam_line("r8", 0, "T1", 101, "100M", dna(100), 100),
        _sam_line("r8", 256, "T3", 1, "100M", "*", 98),
    ]


def test_terminal_run_matches_brief_examples():
    """terminal_run gives the poly-A run at the end of a read when it is passed the reversed read."""
    assert terminal_run("CGTACGAAAAAAAAAAAA"[::-1]) == 12
    assert terminal_run("CGTACGAAAAAGAAAAAAAAA"[::-1]) == 15
    assert terminal_run("CGTACGTAAAAA"[::-1]) == 0
    assert terminal_run("AAAAAAAAAACGTACGTCGT"[::-1]) == 0
    assert terminal_run("TTTTTTTTTTGCA", base="T") == 10


def test_terminal_run_returns_zero_below_run_of_eight():
    """A run of 8 or more is returned; a run of 7 gives 0 (the minimum run length is 8)."""
    assert terminal_run("A" * 8) == 8
    assert terminal_run("A" * 7) == 0


def test_terminal_run_tolerates_one_error_and_stops_at_two_early_errors():
    """One non-base character is tolerated; two errors within the first 10 characters end the walk."""
    assert terminal_run("G" + "A" * 11) == 12
    assert terminal_run("A" * 8 + "GG" + "A" * 10) == 8
    assert terminal_run("A" * 7 + "GG" + "A" * 10) == 0
    assert terminal_run("GG" + "A" * 12) == 0


def test_terminal_run_error_budget_grows_with_length():
    """Errors allowed are max(n, 10) / 10, so two errors spread over 26 characters do not stop the walk."""
    assert terminal_run("A" * 10 + "G" + "A" * 9 + "G" + "A" * 5) == 26


@pytest.mark.parametrize(
    ("command_line", "expected"),
    [
        ("minimap2 -t 32 -a -N 100 ref.mmi r.fq", 2),
        ("minimap2 -ax map-hifi ref.fa r.fq", 1),
        ("minimap2 -ax splice ref.fa r.fq", 2),
        ("minimap2 -a -x map-hifi ref.fa r.fq", 1),
        ("minimap2 -x map-ont -A 3 ref.fa r.fq", 3),
        ("minimap2 -A1 ref.fa r.fq", 1),
        ("minimap2 -x map-hifi -A 5 ref.fa r.fq", 5),
        ("minimap2 -xmap-hifi ref.fa r.fq", 1),
        ("minimap2 -x lr:hq ref.fa r.fq", 1),
        ("minimap2 -x map-ont ref.fa r.fq", 2),
    ],
)
def test_minimap2_match_score_from_command_line(command_line, expected):
    """-A sets the match score; without -A, the listed presets give 1 and every other command gives 2."""
    assert minimap2_match_score(command_line) == expected


def test_drop_supplementary_record_before_best_score():
    """A supplementary record (0x800) is dropped, so its higher AS does not set the best score."""
    records = [rec(flag=0, ref_id=0, cigar="100M", score=100), rec(flag=2048, ref_id=1, cigar="100M", score=200)]
    alignments, outcome = filter_read(records, SETTINGS, NO_TAIL)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 100, 1.0)])


@pytest.mark.parametrize(("cigar", "outcome"), [("49M", "no_valid_aln"), ("50M", "kept")])
def test_min_aligned_len_drops_span_49_and_keeps_span_50(cigar, outcome):
    """A record with reference span 49 is dropped; a record with reference span 50 is kept."""
    alignments, got = filter_read([rec(cigar=cigar)], SETTINGS, NO_TAIL)
    assert got == outcome
    if outcome == "kept":
        assert_alignments(alignments, [(0, 0, 50, 1.0)])
    else:
        assert alignments == ()


@pytest.mark.parametrize(
    ("cigar", "span", "outcome"),
    [
        ("5S20M3I10D20=2X5S", 52, "kept"),
        ("40M20I", 40, "no_valid_aln"),
        ("30M30S", 30, "no_valid_aln"),
        ("30M30H", 30, "no_valid_aln"),
        ("20M30N", 50, "kept"),
        ("25=25X", 50, "kept"),
        ("20M30D", 50, "kept"),
    ],
)
def test_ref_span_counts_m_d_n_eq_x_but_not_i_s_h(cigar, span, outcome):
    """Reference span is the sum of M, D, N, = and X lengths; I, S and H do not add to it."""
    alignments, got = filter_read([rec(cigar=cigar)], SETTINGS, NO_TAIL)
    assert got == outcome
    if outcome == "kept":
        assert (alignments[0].end - alignments[0].start) == span
    else:
        assert alignments == ()


def test_only_unmapped_records_give_no_mapping():
    """A read whose records are all unmapped (0x4) gives outcome no_mapping."""
    records = [rec(flag=4, ref_id=-1, pos=-1, cigar="*", score=None)]
    assert filter_read(records, SETTINGS, NO_TAIL) == ((), "no_mapping")


@pytest.mark.parametrize("score", [0, -5])
def test_mapped_record_with_best_score_at_most_zero_gives_no_valid_aln(score):
    """A mapped read whose best adjusted score is 0 or below gives outcome no_valid_aln."""
    assert filter_read([rec(cigar="100M", score=score)], SETTINGS, NO_TAIL) == ((), "no_valid_aln")


def test_aligned_fraction_below_half_gives_aln_frac_and_half_is_kept():
    """Best alignment covering 98 of 200 bases (49%) gives aln_frac; covering 100 of 200 (50%) is kept."""
    below = [rec(cigar="98M102S", seq_len=200, score=100)]
    at_half = [rec(cigar="100M100S", seq_len=200, score=100)]
    assert filter_read(below, SETTINGS, NO_TAIL) == ((), "aln_frac")
    alignments, outcome = filter_read(at_half, SETTINGS, NO_TAIL)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 100, 1.0)])


def test_aligned_fraction_comes_from_first_record_that_reaches_best():
    """On a tie for the best score, the first record sets the aligned fraction; a later tie does not replace it."""
    wide = rec(ref_id=0, cigar="100M100S", seq_len=200, score=100)
    narrow = rec(ref_id=1, cigar="60M140S", seq_len=200, score=100)
    alignments, outcome = filter_read([wide, narrow], SETTINGS, NO_TAIL)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 100, 1.0), (1, 0, 60, 1.0)])
    assert filter_read([narrow, wide], SETTINGS, NO_TAIL) == ((), "aln_frac")


def test_score_threshold_drops_alignment_below_095_of_best():
    """An alignment with score below 0.95 times the best is dropped: 94 of 100 is dropped; 96 of 100 is kept."""
    records = [rec(ref_id=0, score=100), rec(ref_id=1, score=96), rec(ref_id=2, score=94)]
    alignments, outcome = filter_read(records, SETTINGS, NO_TAIL)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 100, math.exp(0)), (1, 0, 100, math.exp(-4 / 3))])


def test_score_exactly_at_threshold_is_kept():
    """An alignment at exactly 0.95 times the best is kept (the drop test is strict)."""
    alignments, outcome = filter_read([rec(ref_id=0, score=100), rec(ref_id=1, score=95)], SETTINGS, NO_TAIL)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 100, 1.0), (1, 0, 100, math.exp(-5 / 3))])


def test_tail_adjustment_scores_by_strand_and_clip():
    """A 12-A tail lowers the primary (200) to 176; a same-strand secondary with clip 12 keeps 190; a reverse
    secondary keeps 195, which is the best, so the weights are exp(-5/3) for 190 and 1 for 195."""
    primary = SamRecord("t", 0, 0, 0, "112M", BODY + "A" * 12, 200)
    secondary = SamRecord("t", 256, 1, 10, "88M12S", "*", 190)
    reverse = SamRecord("t", 272, 2, 20, "100M", "*", 195)
    alignments, outcome = filter_read([primary, secondary, reverse], SETTINGS, 2)
    assert outcome == "kept"
    assert_alignments(alignments, [(1, 10, 98, math.exp(-5 / 3)), (2, 20, 120, 1.0)])


def test_tail_adjusted_primary_score_is_176():
    """The primary with a 12-A tail scores 176 (not 200): a reverse record at 180 is the best, and the
    primary is kept at exp(-4/3). Unadjusted, the primary would be the best and drop the reverse record."""
    primary = SamRecord("t", 0, 0, 0, "112M", BODY + "A" * 12, 200)
    reverse = SamRecord("t", 16, 2, 0, "112M", "*", 180)
    alignments, outcome = filter_read([primary, reverse], SETTINGS, 2)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 112, math.exp(-4 / 3)), (2, 0, 112, 1.0)])


def test_seven_a_tail_gives_no_adjustment():
    """A 7-A tail is below the run minimum of 8, so the primary keeps score 200 and is the best."""
    primary = SamRecord("t", 0, 0, 0, "107M", BODY + "A" * 7, 200)
    reverse = SamRecord("t", 16, 2, 0, "107M", "*", 195)
    alignments, outcome = filter_read([primary, reverse], SETTINGS, 2)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 107, 1.0), (2, 0, 107, math.exp(-5 / 3))])


def test_match_score_zero_turns_tail_adjustment_off():
    """With match score 0, the 12-A tail is not adjusted: the primary keeps 200 and is the best."""
    primary = SamRecord("t", 0, 0, 0, "112M", BODY + "A" * 12, 200)
    reverse = SamRecord("t", 16, 2, 0, "112M", "*", 195)
    alignments, outcome = filter_read([primary, reverse], SETTINGS, 0)
    assert outcome == "kept"
    assert_alignments(alignments, [(0, 0, 112, 1.0), (2, 0, 112, math.exp(-5 / 3))])


@needs_samtools
def test_read_bam_transcripts_lengths_and_match_score_from_pg(tmp_path):
    """read_bam takes transcript names and lengths from the three @SQ lines, and match score 2 from the CL of the
    minimap2 @PG line (map-ont has no -A and is not a one-score preset)."""
    bam = _write_bam(tmp_path, "pg", HEADER + [MINIMAP2_PG], _mixed_read_lines())
    result = read_bam(bam)
    assert result.transcripts == ("T1", "T2", "T3")
    assert result.lengths.dtype == np.int64
    assert result.lengths.tolist() == [1000, 1200, 800]
    assert result.match_score == 2


@needs_samtools
def test_read_bam_discard_counts_match_hand_counts(tmp_path):
    """For 8 reads, the counts are: reads 8, no_mapping 1 (r4), no_valid_aln 2 (r3, r7), aln_frac 1 (r6),
    kept 4 (r1, r2, r5, r8); record-level supplementary 1 (r5), short 1 (r3), low_score 1 (r2)."""
    bam = _write_bam(tmp_path, "mix", HEADER + [MINIMAP2_PG], _mixed_read_lines())
    result = read_bam(bam)
    assert asdict(result.discards) == {
        "reads": 8,
        "no_mapping": 1,
        "no_valid_aln": 2,
        "aln_frac": 1,
        "kept": 4,
        "supplementary": 1,
        "short": 1,
        "low_score": 1,
    }
    d = result.discards
    assert d.reads == d.no_mapping + d.no_valid_aln + d.aln_frac + d.kept


@needs_samtools
def test_read_bam_keeps_reads_in_file_order_with_their_alignments(tmp_path):
    """Kept reads keep file order. r2 keeps only its primary (secondary at 80 is low score). r5 keeps its
    primary (supplementary is dropped). r8 keeps both records; the secondary at 98 has weight exp(-2/3)."""
    bam = _write_bam(tmp_path, "kept", HEADER + [MINIMAP2_PG], _mixed_read_lines())
    result = read_bam(bam)
    assert [r.name for r in result.reads] == ["r1", "r2", "r5", "r8"]
    by_name = {r.name: r.alignments for r in result.reads}
    assert_alignments(by_name["r1"], [(0, 0, 100, 1.0)])
    assert_alignments(by_name["r2"], [(0, 0, 100, 1.0)])
    assert_alignments(by_name["r5"], [(2, 0, 100, 1.0)])
    assert_alignments(by_name["r8"], [(0, 100, 200, 1.0), (2, 0, 100, math.exp(-2 / 3))])


@needs_samtools
def test_read_bam_tail_match_score_zero_gives_match_score_zero(tmp_path):
    """FilterSettings(tail_match_score=0) switches the tail adjustment off, so the match score is 0."""
    bam = _write_bam(tmp_path, "off", HEADER + [MINIMAP2_PG], _mixed_read_lines())
    assert read_bam(bam, FilterSettings(tail_match_score=0)).match_score == 0


@needs_samtools
def test_read_bam_without_minimap2_pg_gives_match_score_zero(tmp_path):
    """A BAM with no minimap2 @PG line has match score 0 (only samtools' own @PG is present)."""
    bam = _write_bam(tmp_path, "nopg", HEADER, _mixed_read_lines())
    assert read_bam(bam).match_score == 0


@needs_samtools
def test_read_bam_minimap2_pg_without_cl_gives_match_score_two(tmp_path):
    """A minimap2 @PG line with no CL field gives match score 2, the default for a command with no -A and no preset."""
    bam = _write_bam(tmp_path, "nocl", HEADER + ["@PG\tID:minimap2\tPN:minimap2\tVN:2.28"], _mixed_read_lines())
    assert read_bam(bam).match_score == 2


def test_is_withheld_marks_about_ten_percent_of_names():
    """is_withheld marks between 8.5% and 11.5% of the 10,000 names r0 to r9999."""
    marked = sum(is_withheld(f"r{i}") for i in range(10000))
    assert 850 <= marked <= 1150


def test_is_withheld_matches_the_sha256_rule():
    """is_withheld agrees with the brief's SHA-256 rule on 300 names, for seeds 0 and 7."""
    for i in range(300):
        name = f"r{i}"
        assert is_withheld(name) == _spec_withheld(name)
        assert is_withheld(name, split_seed=7) == _spec_withheld(name, split_seed=7)


def test_evidence_bins_drop_partly_covered_last_bin():
    """An alignment [50, 250) on L=1000 has evidence bins {0: 0.5, 1: 1.0}; the partly covered bin 2 is dropped."""
    bins = {b: f for b, f in _evidence_bins(50, 250, 1000, 100)}
    assert bins == pytest.approx({0: 0.5, 1: 1.0})
    assert {b: f for b, f in _evidence_bins(0, 100, 1000, 100)} == pytest.approx({0: 1.0})
    assert {b: f for b, f in _evidence_bins(120, 180, 1000, 100)} == pytest.approx({1: 0.6})


def test_evidence_bins_keep_last_bin_when_no_bin_is_full():
    """The last partly covered bin is kept when no overlapped bin is fully covered: [120, 170) gives {1: 0.5}."""
    assert {b: f for b, f in _evidence_bins(120, 170, 1000, 100)} == pytest.approx({1: 0.5})
    assert {b: f for b, f in _evidence_bins(0, 300, 1000, 100)} == pytest.approx({0: 1.0, 1: 1.0, 2: 1.0})


def test_fit_probabilities_follow_logistic_rule_with_pseudo_count():
    """Three alignments [0, 300) and one [500, 600) on L=1000: counts are 3,3,3,0,0,1,0,0,0,0 and W = 4.
    Each P_b is the brief's logistic of the float32 count plus W/100, with E the mean of those values."""
    reads = [
        KeptRead("a", (aln(0, 0, 300),)),
        KeptRead("b", (aln(0, 0, 300),)),
        KeptRead("c", (aln(0, 0, 300),)),
        KeptRead("d", (aln(0, 500, 600),)),
    ]
    model = CoverageModel.fit(reads, np.array([1000]))
    expected = _spec_bin_probs([3, 3, 3, 0, 0, 1, 0, 0, 0, 0], 4)
    assert len(model.bin_probs[0]) == 10
    np.testing.assert_allclose(model.bin_probs[0], expected, rtol=0, atol=1e-6)
    # Sanity on direction: a bin with many alignments is less likely than an empty bin, and c = E gives 0.5.
    assert model.bin_probs[0][0] < 0.5 < model.bin_probs[0][3]
    assert model.bin_probs[0][5] == pytest.approx(0.5, abs=1e-6)


def test_value_is_overlap_weighted_mean_over_evidence_bins():
    """value on [50, 250) is (0.5 P_0 + 1.0 P_1) / 1.5, since bin 2 is dropped. Single-bin alignments give that bin's P."""
    model = _hand_model(1, {0: {0: 0.2, 1: 0.8, 2: 0.5}})
    assert model.value(0, 50, 250) == pytest.approx((0.5 * 0.2 + 1.0 * 0.8) / 1.5)
    assert model.value(0, 0, 100) == pytest.approx(0.2)
    assert model.value(0, 120, 180) == pytest.approx(0.8)


def test_value_is_half_without_evidence_and_zero_for_untrained_transcript():
    """value is 0.5 for an alignment with no evidence bins (zero length), and 0.0 for a transcript with no training alignment."""
    model = _hand_model(1, {0: {0: 0.2}})
    assert model.value(0, 100, 100) == 0.5
    reads = [KeptRead("a", (aln(0, 0, 300),))]
    fitted = CoverageModel.fit(reads, np.array([1000, 1000]))
    assert fitted.value(1, 0, 100) == 0.0


def test_length_950_gives_ten_bins_of_width_95():
    """L = 950 gives ceil(950/100) = 10 bins of width 95, so the bin edges are multiples of 95."""
    full = _evidence_bins(0, 95, 950, 100)
    assert [b for b, _ in full] == [0]
    assert full[0][1] == pytest.approx(1.0)
    bins = _evidence_bins(90, 100, 950, 100)
    assert [b for b, _ in bins] == [0, 1]
    assert [f for _, f in bins] == pytest.approx([5 / 95, 5 / 95])
    model = CoverageModel.fit([KeptRead("a", (aln(0, 0, 950),))], np.array([950]))
    assert len(model.bin_probs[0]) == 10


@needs_samtools
def test_fit_on_training_reads_ignores_withheld_reads(tmp_path):
    """Fitting on the training reads of a mixed BAM gives the same bin_probs as fitting on a BAM with only those reads."""
    names = [f"r{i}" for i in range(400)]
    withheld = [n for n in names if _spec_withheld(n)][:3]
    training = [n for n in names if not _spec_withheld(n)][:6]
    assert all(is_withheld(n) for n in withheld)
    assert not any(is_withheld(n) for n in training)
    placements = [
        (training[0], 1),
        (withheld[0], 301),
        (training[1], 101),
        (withheld[1], 501),
        (training[2], 201),
        (withheld[2], 1),
        (training[3], 401),
        (training[4], 601),
        (training[5], 701),
    ]
    lines = [_sam_line(name, 0, "T1", pos, "150M", dna(150), 150) for name, pos in placements]
    mixed = _write_bam(tmp_path, "mixed", HEADER, lines)
    training_only = _write_bam(tmp_path, "train", HEADER, [ln for ln in lines if ln.split("\t")[0] not in withheld])

    mixed_reads = read_bam(mixed, FilterSettings(tail_match_score=0)).reads
    train_result = read_bam(training_only, FilterSettings(tail_match_score=0))
    kept_training = [r for r in mixed_reads if not is_withheld(r.name)]
    assert len(kept_training) == 6
    model_split = CoverageModel.fit(kept_training, train_result.lengths)
    model_train = CoverageModel.fit(train_result.reads, train_result.lengths)
    model_all = CoverageModel.fit(mixed_reads, train_result.lengths)
    for got, want in zip(model_split.bin_probs, model_train.bin_probs, strict=True):
        np.testing.assert_array_equal(got, want)
    assert not np.array_equal(model_all.bin_probs[0], model_train.bin_probs[0])


def test_transcriptome_likelihoods_sums_repeat_alignments_and_sorts_columns():
    """Two alignments of one read to transcript 3 sum to 0.75; columns are the sorted transcripts [1, 3, 5],
    although transcript 3 appears first in the file. Stage 2 entries are the weights times the coverage values."""
    reads = [
        KeptRead("a", (aln(3, 0, 100, 0.5), aln(3, 200, 300, 0.25), aln(1, 0, 100, 1.0))),
        KeptRead("b", (aln(5, 0, 100, 0.4),)),
    ]
    stage1, columns = transcriptome_likelihoods(reads)
    assert columns.tolist() == [1, 3, 5]
    np.testing.assert_allclose(stage1.toarray(), [[1.0, 0.75, 0.0], [0.0, 0.0, 0.4]], rtol=0, atol=1e-12)

    coverage = _hand_model(6, {1: {0: 0.2}, 3: {0: 0.6, 2: 0.7}, 5: {0: 0.5}})
    stage2, columns2 = transcriptome_likelihoods(reads, coverage)
    assert columns2.tolist() == [1, 3, 5]
    # Row a: 1.0 * 0.2 for transcript 1; 0.5 * 0.6 + 0.25 * 0.7 for transcript 3. Row b: 0.4 * 0.5 for transcript 5.
    np.testing.assert_allclose(stage2.toarray(), [[0.2, 0.475, 0.0], [0.0, 0.0, 0.2]], rtol=0, atol=1e-12)


GENE_ISOFORMS = {"G": [0, 1], "H": [3]}
TRANSCRIPT_GENE = ["G", "G", "G", "H"]  # t2 is a non-isoform of G; t3 belongs to H


def test_gene_rows_leaks_and_columns_stage1():
    """A read hitting t0 and t2 is one row of G with a same-gene leak. A read hitting t1 and t3 is a row of G and
    of H, with other-gene leaks. A read hitting only t3 is not a row of G. Columns follow gene_isoforms order."""
    reads = [
        KeptRead("R1", (aln(0, 0, 100, 0.5), aln(2, 0, 100, 0.25))),
        KeptRead("R2", (aln(1, 0, 100, 0.8), aln(3, 0, 100, 0.1))),
        KeptRead("R3", (aln(3, 0, 100, 0.7),)),
    ]
    result = gene_likelihoods(reads, GENE_ISOFORMS, TRANSCRIPT_GENE, "s1", 0.0, 0)
    assert [r.gene_id for r in result.records] == ["G", "H"]
    assert result.read_names == {"G": ["R1", "R2"], "H": ["R2", "R3"]}
    assert result.leaks["G"] == {"reads": 2, "leak_same_gene": 1, "leak_other_gene": 1, "zero_coverage": 0}
    assert result.leaks["H"] == {"reads": 2, "leak_same_gene": 0, "leak_other_gene": 1, "zero_coverage": 0}
    np.testing.assert_allclose(result.records[0].a.toarray(), [[0.5, 0.0], [0.0, 0.8]], rtol=0, atol=1e-12)
    np.testing.assert_allclose(result.records[1].a.toarray(), [[0.1], [0.7]], rtol=0, atol=1e-12)
    assert result.records[0].sample_id == "s1"
    assert result.records[0].time == 0.0
    assert result.records[0].replicate == 0


def test_gene_columns_follow_isoform_list_order():
    """With gene_isoforms G = [1, 0], column 0 is transcript 1 and column 1 is transcript 0."""
    reads = [KeptRead("R", (aln(0, 0, 100, 0.5),)), KeptRead("S", (aln(1, 0, 100, 0.25),))]
    result = gene_likelihoods(reads, {"G": [1, 0]}, TRANSCRIPT_GENE, "s1", 0.0, 0)
    np.testing.assert_allclose(result.records[0].a.toarray(), [[0.0, 0.5], [0.25, 0.0]], rtol=0, atol=1e-12)


def test_unknown_gene_transcript_counts_as_other_gene_leak():
    """A transcript with gene '' is an unknown gene: a read hitting t0 and t4 is a row of G with one other-gene leak."""
    reads = [KeptRead("R", (aln(0, 0, 100, 0.5), aln(4, 0, 100, 0.5)))]
    result = gene_likelihoods(reads, {"G": [0, 1]}, ["G", "G", "G", "H", ""], "s1", 0.0, 0)
    assert result.read_names["G"] == ["R"]
    assert result.leaks["G"] == {"reads": 1, "leak_same_gene": 0, "leak_other_gene": 1, "zero_coverage": 0}


def test_zero_coverage_counts_read_with_only_untrained_isoform_hit():
    """With stage 2, a read whose only isoform alignment is to t1 (never trained, so value 0) is not a row and counts
    as zero_coverage. A read with a trained isoform hit t0 is a row with entry weight * P_0 of t0."""
    coverage = CoverageModel.fit([KeptRead("T", (aln(0, 0, 300, 1.0),))], np.full(4, 1000, dtype=np.int64))
    assert np.all(coverage.bin_probs[1] == 0.0)
    reads = [
        KeptRead("Rz", (aln(1, 0, 100, 0.5), aln(2, 0, 100, 0.3))),
        KeptRead("Rw", (aln(0, 0, 100, 1.0), aln(2, 0, 100, 0.5))),
    ]
    result = gene_likelihoods(reads, GENE_ISOFORMS, TRANSCRIPT_GENE, "s1", 0.0, 0, coverage)
    assert result.read_names["G"] == ["Rw"]
    assert result.leaks["G"] == {"reads": 1, "leak_same_gene": 1, "leak_other_gene": 0, "zero_coverage": 1}
    expected_p0 = _spec_bin_probs([1, 1, 1, 0, 0, 0, 0, 0, 0, 0], 1)[0]
    np.testing.assert_allclose(result.records[0].a.toarray(), [[expected_p0, 0.0]], rtol=0, atol=1e-6)
    assert result.read_names["H"] == []
    assert result.leaks["H"] == {"reads": 0, "leak_same_gene": 0, "leak_other_gene": 0, "zero_coverage": 0}


def test_every_gene_record_passes_validate_dataset():
    """Every ReadLikelihoods from gene_likelihoods passes validate_dataset, including a gene with zero rows (R = 0)."""
    gene_isoforms = {"G": [0, 1], "H": [3], "Z": [4]}
    transcript_gene = ["G", "G", "G", "H", "Z"]
    reads = [
        KeptRead("R1", (aln(0, 0, 100, 0.5), aln(2, 0, 100, 0.25))),
        KeptRead("R2", (aln(1, 0, 100, 0.8), aln(3, 0, 100, 0.1))),
    ]
    stage1 = gene_likelihoods(reads, gene_isoforms, transcript_gene, "s1", 0.0, 0)
    n_isoforms = {g: len(iso) for g, iso in gene_isoforms.items()}
    validate_dataset(stage1.records, n_isoforms)
    assert [r.n_reads for r in stage1.records] == [2, 1, 0]

    coverage = _hand_model(5, {0: {0: 0.4}, 1: {0: 0.3}, 3: {0: 0.6}})
    stage2 = gene_likelihoods(reads, gene_isoforms, transcript_gene, "s1", 0.0, 0, coverage)
    validate_dataset(stage2.records, n_isoforms)


@needs_samtools
def test_read_likelihoods_from_read_bam_pass_validate_dataset(tmp_path):
    """The stage 1 records built from a real BAM pass validate_dataset when the BAM has the brief's mixed reads."""
    bam = _write_bam(tmp_path, "valid", HEADER + [MINIMAP2_PG], _mixed_read_lines())
    kept = read_bam(bam).reads
    result = gene_likelihoods(kept, {"G1": [0, 1], "G3": [2]}, ["G1", "G1", "G3"], "s1", 0.0, 0)
    validate_dataset(result.records, {"G1": 2, "G3": 1})


def test_read_with_only_non_isoform_hits_is_not_a_row_or_a_leak():
    """A read whose only alignment is to a non-isoform transcript of G is not a row of any gene and is not counted."""
    reads = [KeptRead("N", (aln(2, 0, 100, 0.5),))]
    result = gene_likelihoods(reads, GENE_ISOFORMS, TRANSCRIPT_GENE, "s1", 0.0, 0)
    assert result.read_names == {"G": [], "H": []}
    assert result.leaks["G"] == {"reads": 0, "leak_same_gene": 0, "leak_other_gene": 0, "zero_coverage": 0}
