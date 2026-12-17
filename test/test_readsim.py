"""Tests for read2iso.readsim (ONT direct-cDNA read simulator with an exact oracle likelihood).

R1-R12 are the requirements of the task brief (roadmap task 18). SC tests check behaviors that
the brief's specification context states but that no requirement lists.
Expected values come from the spec formulas, implemented by the independent helpers below,
or from hand-worked coordinates that the comments show. All genes are built in this file.
"""

import gzip
from collections import Counter

import numpy as np
import pytest

from read2iso.likelihoods import validate_dataset
from read2iso.readsim import (
    Gene,
    Isoform,
    ReadModel,
    ReadSimConfig,
    mutate,
    oracle_row,
    simulate_reads,
    write_dataset,
)

COMPLEMENT = str.maketrans("ACGT", "TGCA")
FAMILY_WEIGHTS = {"constant": 1.0, "gradual": 1.0, "rapid": 1.0, "transient": 1.0}
GENERATOR_WEIGHTS = {"A": 1.0, "B": 1.0}

# Span model: eta = 0.3, g_max = 4, truncation mean 10 (rho = 0.1), five_prime_fuzz = 2.
BASE_MODEL = dict(
    end_gap_decay=0.3,
    end_gap_max=4,
    truncation_mean=10.0,
    five_prime_fuzz=2,
    polya_min=0,
    polya_max=0,
    rc_fraction=0.0,
    sub_rate=0.0,
    ins_rate=0.0,
    del_rate=0.0,
)
# Simulation read model: short end gap, poly-A tails, non-zero error rates.
SIM_READ_MODEL = dict(
    end_gap_max=5, polya_min=3, polya_max=8, sub_rate=0.02, ins_rate=0.01, del_rate=0.02
)


def make_model(**overrides):
    return ReadModel(**{**BASE_MODEL, **overrides})


def make_config(**read_overrides):
    """Small simulation config: 3 times, 2 replicates, depth cap that does not bind."""
    return ReadSimConfig(
        times=(0.0, 1.0, 2.0),
        replicates=2,
        delta_sim=0.1,
        replicate_sd=0.3,
        outlier_fraction=0.0,
        outlier_sd_scale=2.0,
        borderline_fraction=0.0,
        families=dict(FAMILY_WEIGHTS),
        generators=dict(GENERATOR_WEIGHTS),
        depth_cap=1e6,
        read_model=make_model(**{**SIM_READ_MODEL, **read_overrides}),
    )


def random_seq(n, seed):
    rng = np.random.default_rng(seed)
    return "".join(rng.choice(list("ACGT"), size=n))


def make_isoform(transcript_id, strand, exons, seed):
    length = sum(end - start + 1 for start, end in exons)
    return Isoform(transcript_id, strand, tuple(exons), random_seq(length, seed))


def revcomp(seq):
    return seq.translate(COMPLEMENT)[::-1]


def synthetic_genes(strands):
    """One gene per strand. Isoform 0 has three exons; isoform 1 skips the middle exon."""
    genes = []
    for index, strand in enumerate(strands):
        base = 1000 * (index + 1)
        exon1 = (base, base + 99)
        exon2 = (base + 200, base + 259)
        exon3 = (base + 400, base + 479)
        iso0 = make_isoform(f"T{index}.1", strand, (exon1, exon2, exon3), seed=100 + index)
        iso1 = make_isoform(f"T{index}.2", strand, (exon1, exon3), seed=200 + index)
        genes.append(Gene(f"G{index}", "chrS", (iso0, iso1), depth=200.0))
    return genes


def write_inputs(tmp_path):
    """Return the inputs mapping for write_dataset. The file stands in for a real input."""
    path = tmp_path / "inputs.txt"
    path.write_text("synthetic genes for test_readsim\n")
    return {"gene_set": path}


# Hand formulas from the spec. They take model parameters as input and do not call the module.


def h(x, rho):
    """Spec h(x) = rho (1 - rho)^(x - 1): truncated start law for x = e - b >= 1."""
    return rho * (1 - rho) ** (x - 1)


def fuzz_mass(x, rho):
    """Spec S(x) = (1 - rho)^(x - 1): mass of the 5' fuzz term."""
    return (1 - rho) ** (x - 1)


def hand_t(b, e, model):
    """Spec t(b | e) = h(e - b) [b >= 1] + S(e) [b <= tau] / (tau + 1)."""
    rho = 1 / model.truncation_mean
    tau = model.five_prime_fuzz
    truncated = h(e - b, rho) if b >= 1 else 0.0
    fuzz = fuzz_mass(e, rho) / (tau + 1) if b <= tau else 0.0
    return truncated + fuzz


def hand_q(gap, model):
    """Spec q(g) = (1 - eta)^g / sum over g = 0..g_max."""
    weights = [(1 - model.end_gap_decay) ** g for g in range(model.end_gap_max + 1)]
    return weights[gap] / sum(weights)


def hand_span(b, e, length, model):
    """Spec q(length - e) * t(b | e) for a span inside the model range."""
    gap = length - e
    assert 0 <= gap <= model.end_gap_max and 0 <= b < e <= length
    return hand_q(gap, model) * hand_t(b, e, model)


def assert_close(actual, expected):
    assert actual == pytest.approx(expected, rel=1e-12, abs=0.0)


# ---------------------------------------------------------------- R1 start law


@pytest.mark.parametrize(("fuzz", "mean"), [(3, 10.0), (1, 4.0)])
def test_start_pmf_sums_to_one_and_matches_hand_entries(fuzz, mean):
    """R1: start_pmf(e) sums to 1 within 1e-12; entry 0 and entry e-1 match the spec formulas."""
    model = make_model(five_prime_fuzz=fuzz, truncation_mean=mean)
    rho = 1 / mean
    for e in (fuzz + 1, 100, 5000):
        pmf = model.start_pmf(e)
        assert pmf.shape == (e,)
        assert abs(pmf.sum() - 1.0) <= 1e-12, f"e={e}"
        # Entry b = 0 has no truncated term, only the fuzz term S(e) / (tau + 1).
        assert_close(pmf[0], fuzz_mass(e, rho) / (fuzz + 1))
        # Entry b = e - 1 has h(1) = rho, plus the fuzz term only when e - 1 <= tau.
        fuzz_term = fuzz_mass(e, rho) / (fuzz + 1) if e - 1 <= fuzz else 0.0
        assert_close(pmf[e - 1], h(1, rho) + fuzz_term)


def test_start_pmf_rejects_e_below_fuzz_plus_one():
    """SC: start_pmf raises ValueError for e < five_prime_fuzz + 1 and accepts e = fuzz + 1."""
    model = make_model(five_prime_fuzz=3)
    with pytest.raises(ValueError):
        model.start_pmf(3)
    assert model.start_pmf(4).shape == (4,)


# ---------------------------------------------------------------- R2 end gap law


def test_end_gap_pmf_is_normalised_geometric():
    """R2: end_gap_pmf sums to 1 and equals (1 - eta)^g / sum for g = 0..g_max (g_max = 4)."""
    model = make_model(end_gap_decay=0.3, end_gap_max=4)
    weights = [(1 - 0.3) ** g for g in range(5)]
    pmf = model.end_gap_pmf()
    assert pmf.shape == (5,)
    assert abs(pmf.sum() - 1.0) <= 1e-12
    np.testing.assert_allclose(pmf, np.array(weights) / sum(weights), rtol=1e-12, atol=0.0)


# ---------------------------------------------------------------- R3 span likelihood


def test_span_likelihood_zero_when_gap_exceeds_g_max():
    """R3: span_likelihood is 0.0 when length - e > g_max (gaps 5 and 10, g_max = 4)."""
    model = make_model()
    assert model.span_likelihood(10, 45, 50) == 0.0
    assert model.span_likelihood(0, 40, 50) == 0.0


def test_span_likelihood_zero_when_b_not_before_e():
    """R3: span_likelihood is 0.0 when b >= e (b = e and b = e + 1, e = 48, length 50)."""
    model = make_model()
    assert model.span_likelihood(48, 48, 50) == 0.0
    assert model.span_likelihood(49, 48, 50) == 0.0


def test_span_likelihood_equals_hand_product_in_range():
    """R3: span_likelihood equals q(length - e) * t(b | e) for gaps 0 to g_max (g_max = 4)."""
    model = make_model()
    # (b, e, length): gap 0; gap = g_max with b = 0; gap = g_max with b = 3; gap 2 with b = 2.
    for b, e, length in [(10, 50, 50), (0, 46, 50), (3, 46, 50), (2, 48, 50)]:
        assert_close(model.span_likelihood(b, e, length), hand_span(b, e, length, model))


# ---------------------------------------------------------------- oracle on junction genes
# Shared genomic exons (1-based inclusive): exon1 100-129, exon2 200-219, exon3 300-329.
# Isoform 0 = exon1, exon2, exon3 (length 80). Isoform 1 = exon1, exon3 (length 60).
# The end-gap bound is 100 so that every span end lies inside the model range. The brief gives
# no g_max for these cases, and a smaller bound would make both entries 0.0 for spans inside exon1.

JUNCTION_MODEL = dict(end_gap_max=100)

PLUS_CASES = [
    # (name, genomic positions in transcript order, expected (b, e) per isoform or None)
    ("a_inside_exon1", np.arange(105, 120), [(5, 20), (5, 20)]),
    ("b_exon1_exon2_junction", np.r_[np.arange(125, 130), np.arange(200, 205)], [(25, 35), None]),
    ("c_exon1_exon3_junction", np.r_[np.arange(125, 130), np.arange(300, 305)], [None, (25, 35)]),
    ("d_inside_exon2", np.arange(205, 215), [(35, 45), None]),
]

# Minus strand: transcript order is descending genomic order. Isoform 0 is exon3, exon2, exon1.
MINUS_CASES = [
    ("a_inside_exon1", np.arange(119, 104, -1), [(60, 75), (40, 55)]),
    ("b_exon2_exon1_junction", np.array([202, 201, 200, 129, 128, 127, 126]), [(47, 54), None]),
    ("c_exon3_exon1_junction", np.array([302, 301, 300, 129, 128, 127]), [None, (27, 33)]),
    ("d_inside_exon2", np.arange(215, 204, -1), [(34, 45), None]),
]


def junction_gene(strand):
    exon1, exon2, exon3 = (100, 129), (200, 219), (300, 329)
    iso0 = make_isoform("iso0", strand, (exon1, exon2, exon3), seed=11)
    iso1 = make_isoform("iso1", strand, (exon1, exon3), seed=12)
    return Gene("junction", "chr1", (iso0, iso1), depth=200.0)


def check_oracle_cases(gene, model, cases):
    """Check oracle_row against hand (b, e) per isoform. None means that entry is 0.0."""
    for name, positions, expected in cases:
        row = oracle_row(gene, positions, model)
        assert row.shape == (len(gene.isoforms),), name
        for k, (iso, span) in enumerate(zip(gene.isoforms, expected, strict=True)):
            if span is None:
                assert iso.locate(positions) is None, f"{name}: isoform {k}"
                assert row[k] == 0.0, f"{name}: isoform {k}"
            else:
                b, e = span
                assert iso.locate(positions) == (b, e), f"{name}: isoform {k}"
                assert row[k] > 0.0, f"{name}: isoform {k}"
                assert_close(row[k], hand_span(b, e, iso.length, model))


def test_junction_oracle_plus_strand():
    """R4: on a '+' gene, the four span cases give positive entries only for the isoforms that
    contain the span, each equal to q * t at that isoform's own (b, e)."""
    check_oracle_cases(junction_gene("+"), make_model(**JUNCTION_MODEL), PLUS_CASES)


def test_junction_oracle_minus_strand():
    """R5: the same four span cases on a '-' gene, with genomic coordinates descending."""
    check_oracle_cases(junction_gene("-"), make_model(**JUNCTION_MODEL), MINUS_CASES)


# ---------------------------------------------------------------- R6 end-gap incompatibility


def test_read_ending_at_short_isoform_end_gets_zero_for_longer_isoform():
    """R6: a read ending at isoform 0's 3' end gets 0.0 for isoform 1, whose last exon extends
    30 bases 3' (more than g_max = 5)."""
    model = make_model(end_gap_max=5)
    iso0 = make_isoform("short", "+", ((100, 129), (200, 219)), seed=61)  # length 50
    iso1 = make_isoform("long", "+", ((100, 129), (200, 249)), seed=62)  # length 80
    gene = Gene("ext", "chr1", (iso0, iso1), depth=200.0)
    positions = np.arange(210, 220)  # transcript 40-49: ends at iso0's 3' end (length 50)
    assert iso0.locate(positions) == (40, 50)
    assert iso1.locate(positions) == (40, 50)
    row = oracle_row(gene, positions, model)
    assert row[0] > 0.0
    assert_close(row[0], hand_span(40, 50, 50, model))
    assert row[1] == 0.0


# ---------------------------------------------------------------- R7 locate


def test_locate_returns_none_for_skipped_base_inside_exon():
    """R7: locate returns None when positions skip a base inside an exon, on both strands."""
    plus = make_isoform("p", "+", ((100, 129),), seed=7)
    minus = make_isoform("m", "-", ((100, 129),), seed=8)
    assert plus.locate(np.array([105, 106, 108, 109])) is None  # skips 107
    assert minus.locate(np.array([119, 118, 116, 115])) is None  # skips 117


def test_locate_returns_none_for_wrong_order():
    """R7: locate returns None when positions are in the wrong order for the strand."""
    plus = make_isoform("p", "+", ((100, 129),), seed=7)
    minus = make_isoform("m", "-", ((100, 129),), seed=8)
    assert plus.locate(np.array([106, 105, 104])) is None  # descending on '+'
    assert minus.locate(np.array([117, 118, 119])) is None  # ascending on '-'


def test_locate_accepts_contiguous_positions_and_junctions():
    """SC: locate returns (b, e) for contiguous positions, including across an exon junction."""
    two_exon = make_isoform("p2", "+", ((100, 129), (200, 219)), seed=9)
    minus = make_isoform("m", "-", ((100, 129),), seed=8)
    assert two_exon.locate(np.arange(105, 108)) == (5, 8)
    assert two_exon.locate(np.array([128, 129, 200, 201])) == (28, 32)
    assert minus.locate(np.array([119, 118, 117])) == (10, 13)


def test_genomic_positions_follow_strand_order():
    """SC: genomic_positions lists transcript positions b..e-1 ascending on '+' and descending
    on '-'."""
    plus = make_isoform("p", "+", ((100, 129), (200, 219)), seed=9)
    minus = make_isoform("m", "-", ((100, 129), (200, 219)), seed=8)
    assert list(plus.genomic_positions(28, 32)) == [128, 129, 200, 201]
    # Minus: transcript 0 is genomic 219; exon 2 covers t 0-19 and exon 1 covers t 20-49.
    assert list(minus.genomic_positions(18, 22)) == [201, 200, 129, 128]


def test_isoform_rejects_sequence_length_mismatch():
    """SC: Isoform raises ValueError when len(sequence) differs from the summed exon length."""
    with pytest.raises(ValueError):
        Isoform("t", "+", ((1, 10),), "A" * 9)


# ---------------------------------------------------------------- R8 simulate_reads checks


def test_simulated_reads_pass_validation_and_oracle_checks():
    """R8: each record passes validate_dataset; each read's oracle entry at its true isoform is
    > 0; rows per (gene, sample) record equal the read_table count for that pair."""
    genes = synthetic_genes(("+", "-", "+"))
    cfg = make_config()
    result = simulate_reads(cfg, genes, seed=8)
    assert len(result.records) == len(genes) * len(cfg.times) * cfg.replicates

    for rec in result.records:
        validate_dataset([rec], result.n_isoforms)

    counts = Counter((row["gene_id"], row["sample_id"]) for row in result.read_table)
    for rec in result.records:
        assert rec.n_reads == counts[(rec.gene_id, rec.sample_id)], (rec.gene_id, rec.sample_id)
    assert sum(rec.n_reads for rec in result.records) == len(result.read_table) > 0

    genes_by_id = {gene.gene_id: gene for gene in genes}
    for row in result.read_table:
        gene = genes_by_id[row["gene_id"]]
        k = row["isoform_index"]
        positions = gene.isoforms[k].genomic_positions(row["start"], row["end"])
        assert oracle_row(gene, positions, cfg.read_model)[k] > 0.0, row["read_id"]


# ---------------------------------------------------------------- R9 error-free templates


@pytest.mark.parametrize("rc_fraction", [0.0, 1.0])
def test_error_free_reads_equal_template_or_its_reverse_complement(rc_fraction):
    """R9: with all error rates 0, each FASTQ sequence equals sequence[start:end] + 'A' * polya_len,
    or its reverse complement when rc_fraction is 1. The read table's `strand` is the read
    orientation, not the gene's genomic strand, so the rule is the same for '+' and '-' genes
    (sequences are stored 5'→3'); a '-' gene is included."""
    genes = synthetic_genes(("+", "-", "+"))
    cfg = make_config(sub_rate=0.0, ins_rate=0.0, del_rate=0.0, rc_fraction=rc_fraction)
    result = simulate_reads(cfg, genes, seed=9)
    rows = {row["read_id"]: row for row in result.read_table}
    genes_by_id = {gene.gene_id: gene for gene in genes}

    n_seen = 0
    for sample, reads in result.fastq.items():
        for read_id, seq in reads:
            row = rows[read_id]
            assert row["sample_id"] == sample
            assert row["n_sub"] == row["n_ins"] == row["n_del"] == 0
            iso = genes_by_id[row["gene_id"]].isoforms[row["isoform_index"]]
            template = iso.sequence[row["start"]:row["end"]] + "A" * row["polya_len"]
            expected = revcomp(template) if rc_fraction == 1.0 else template
            assert seq == expected, read_id
            n_seen += 1
    assert n_seen == len(rows) > 0


# ---------------------------------------------------------------- R10 mutate rates


def test_mutate_rates_match_nominal_within_tolerance():
    """R10: on a 200,000-base template with fixed seed, n_sub / (length - n_del), n_ins / length
    and n_del / length are within 0.003 of sub 0.03, ins 0.02 and del 0.03."""
    model = make_model(sub_rate=0.03, ins_rate=0.02, del_rate=0.03)
    template = random_seq(200_000, 10)
    read, n_sub, n_ins, n_del = mutate(np.random.default_rng(10), template, model)
    n = len(template)
    assert abs(n_sub / (n - n_del) - 0.03) <= 0.003
    assert abs(n_ins / n - 0.02) <= 0.003
    assert abs(n_del / n - 0.03) <= 0.003
    # Spec: each template base is emitted unless deleted, and each base adds one insertion slot.
    assert len(read) == (n - n_del) + n_ins


# ---------------------------------------------------------------- R11 determinism


def test_write_dataset_same_seed_is_byte_identical_and_other_seed_changes_reads(tmp_path):
    """R11: two write_dataset runs with the same seed give byte-identical reads_*.fastq.gz,
    truth_reads.tsv.gz and likelihoods.npz; a different seed changes every FASTQ content."""
    genes = synthetic_genes(("+", "-", "+"))
    cfg = make_config()
    inputs = write_inputs(tmp_path)
    write_dataset(tmp_path / "run_a", cfg, genes, 11, inputs)
    write_dataset(tmp_path / "run_b", cfg, genes, 11, inputs)
    write_dataset(tmp_path / "run_c", cfg, genes, 12, inputs)

    run_a, run_b, run_c = tmp_path / "run_a", tmp_path / "run_b", tmp_path / "run_c"
    fastq_names = sorted(p.name for p in run_a.glob("reads_*.fastq.gz"))
    assert fastq_names
    for name in [*fastq_names, "truth_reads.tsv.gz", "likelihoods.npz"]:
        assert (run_a / name).read_bytes() == (run_b / name).read_bytes(), name
    for name in fastq_names:
        plain_a = gzip.decompress((run_a / name).read_bytes())
        plain_c = gzip.decompress((run_c / name).read_bytes())
        assert plain_a != plain_c, name


# ---------------------------------------------------------------- R12 refusals and bounds


def test_write_dataset_refuses_non_empty_directory(tmp_path):
    """R12: write_dataset raises FileExistsError when the out directory is not empty."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "stale.txt").write_text("existing file\n")
    with pytest.raises(FileExistsError):
        write_dataset(out, make_config(), synthetic_genes(("+", "-")), 1, write_inputs(tmp_path))


def test_write_dataset_accepts_empty_existing_directory(tmp_path):
    """SC: write_dataset writes into an existing empty out directory (only non-empty raises)."""
    out = tmp_path / "out"
    out.mkdir()
    write_dataset(out, make_config(), synthetic_genes(("+", "-")), 1, write_inputs(tmp_path))
    assert (out / "likelihoods.npz").is_file()


def test_read_model_rejects_zero_end_gap_decay():
    """R12: ReadModel raises ValueError for end_gap_decay = 0."""
    with pytest.raises(ValueError):
        make_model(end_gap_decay=0.0)


def test_read_model_rejects_polya_max_below_polya_min():
    """R12: ReadModel raises ValueError when polya_max < polya_min."""
    with pytest.raises(ValueError):
        make_model(polya_min=5, polya_max=4)
