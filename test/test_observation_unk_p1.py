"""Independent blind contract tests for read2iso.observation UNK pooling & Protocol P1 fallback (v1.1)."""

from __future__ import annotations

import copy
import math

import numpy as np
import pytest

from read2iso.likelihoods import ReadLikelihoods, validate_dataset
from read2iso.observation import (
    Alignment,
    CoverageModel,
    GeneLikelihoods,
    KeptRead,
    gene_likelihoods,
)

EXPECTED_LEAK_KEYS = {"reads", "leak_same_gene", "leak_other_gene", "zero_coverage"}


def _record_map(result: GeneLikelihoods) -> dict[str, ReadLikelihoods]:
    return {rec.gene_id: rec for rec in result.records}


def _assert_schema_and_validate(
    result: GeneLikelihoods,
    gene_isoforms: dict[str, list[int]],
    *,
    include_unk: bool,
) -> None:
    expected_genes = list(gene_isoforms.keys())
    assert [rec.gene_id for rec in result.records] == expected_genes
    assert set(result.read_names.keys()) == set(expected_genes)
    assert set(result.leaks.keys()) == set(expected_genes)
    assert set(result.fallback_reads.keys()) == set(expected_genes)
    assert set(result.unk_reads.keys()) == set(expected_genes)

    expected_cols = {g: len(tids) + (1 if include_unk else 0) for g, tids in gene_isoforms.items()}
    validate_dataset(result.records, expected_cols)

    for rec in result.records:
        g = rec.gene_id
        assert rec.n_isoforms == expected_cols[g]
        assert rec.a.dtype == np.float64
        assert len(result.read_names[g]) == rec.n_reads

        leak = result.leaks[g]
        assert set(leak.keys()) == EXPECTED_LEAK_KEYS
        assert leak["reads"] == rec.n_reads
        assert all(isinstance(v, int) and v >= 0 for v in leak.values())

        fb = result.fallback_reads[g]
        assert isinstance(fb, int)
        assert 0 <= fb <= leak["reads"]

        unk = result.unk_reads[g]
        assert set(unk.keys()) == {"unk_only", "unk_shared"}
        assert all(isinstance(v, int) and v >= 0 for v in unk.values())
        assert unk["unk_only"] + unk["unk_shared"] <= leak["reads"]
        if not include_unk:
            assert unk == {"unk_only": 0, "unk_shared": 0}


def _stage1_transcript_sums(read: KeptRead) -> dict[int, float]:
    sums: dict[int, float] = {}
    for aln in read.alignments:
        sums[aln.transcript] = sums.get(aln.transcript, 0.0) + aln.weight
    return sums


def _stage2_transcript_sums(read: KeptRead, cov: CoverageModel) -> dict[int, float]:
    sums: dict[int, float] = {}
    for aln in read.alignments:
        val = aln.weight * cov.value(aln.transcript, aln.start, aln.end)
        sums[aln.transcript] = sums.get(aln.transcript, 0.0) + val
    return sums


def test_has_support_fit_trained_untrained_and_zero_span() -> None:
    lengths = np.array([300, 300, 300], dtype=np.int64)
    train_reads = [
        KeptRead("tr1", (Alignment(0, 0, 150, 1.0), Alignment(2, 100, 250, 0.5))),
        KeptRead("tr2", (Alignment(0, 150, 300, 1.0),)),
    ]
    model = CoverageModel.fit(train_reads, lengths, bin_width=100, growth_rate=2.0)

    assert model.has_support(0) is True
    assert model.has_support(1) is False
    assert model.has_support(2) is True
    assert np.all(model.bin_probs[1] == 0.0)
    assert model.value(1, 50, 50) == pytest.approx(0.5, abs=1e-15)


def test_has_support_custom_bin_probs() -> None:
    model = CoverageModel(
        lengths=np.array([200, 200], dtype=np.int64),
        bin_width=100,
        bin_probs=(np.array([0.0, 0.0], dtype=np.float64), np.array([0.0, 1e-8], dtype=np.float64)),
    )
    assert model.has_support(0) is False
    assert model.has_support(1) is True


def test_has_support_bounds_raise_index_error() -> None:
    model = CoverageModel(
        lengths=np.array([200, 200, 200], dtype=np.int64),
        bin_width=100,
        bin_probs=(
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([0.2, 0.3], dtype=np.float64),
        ),
    )
    for bad_idx in (-1, -len(model.bin_probs), len(model.bin_probs), len(model.bin_probs) + 5):
        with pytest.raises(IndexError):
            model.has_support(bad_idx)

    empty_model = CoverageModel(lengths=np.array([], dtype=np.int64), bin_width=100, bin_probs=())
    for bad_idx in (-1, 0):
        with pytest.raises(IndexError):
            empty_model.has_support(bad_idx)


def test_unk_hand_oracle_section_7_1() -> None:
    transcript_gene = ["G", "G", "G", "G"]
    gene_isoforms = {"G": [0, 1]}
    unk_weights = [10.0, 20.0, 3.0, 0.0]
    reads = [
        KeptRead("R_shared", (Alignment(0, 0, 100, 0.8), Alignment(2, 0, 100, 0.4))),
        KeptRead("R_emerging", (Alignment(3, 0, 100, 0.6),)),
    ]

    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        sample_id="S0",
        time=0.0,
        replicate=0,
        coverage=None,
        include_unk=True,
        unk_weights=unk_weights,
        unk_pseudocount=1.0,
    )

    _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
    assert result.read_names["G"] == ["R_shared", "R_emerging"]
    dense = result.records[0].a.toarray()
    expected = np.array([[0.8, 0.0, 0.35], [0.0, 0.0, 0.075]], dtype=np.float64)
    np.testing.assert_allclose(dense, expected, rtol=0.0, atol=1e-15)
    assert result.unk_reads["G"] == {"unk_only": 1, "unk_shared": 1}
    assert result.leaks["G"] == {"reads": 2, "leak_same_gene": 0, "leak_other_gene": 0, "zero_coverage": 0}
    assert result.fallback_reads["G"] == 0


@pytest.mark.parametrize("use_coverage", [False, True])
@pytest.mark.parametrize("scale", [1.0, 25000.0])
def test_unk_exact_mixture_partition_invariance_hand_case(use_coverage: bool, scale: float) -> None:
    transcript_gene = ["G1", "G1", "G1", "G1", "G2", "G2", "G2", ""]
    gene_isoforms = {"G1": [0, 1], "G2": [4]}
    lengths = np.full(len(transcript_gene), 300, dtype=np.int64)
    coverage = None
    if use_coverage:
        train_reads = [
            KeptRead("tr", tuple(Alignment(t, 0, 300, 1.0) for t in range(len(transcript_gene)))),
        ]
        coverage = CoverageModel.fit(train_reads, lengths, bin_width=100)

    pi_full = np.array([0.35, 0.15, 0.30, 0.20, 0.25, 0.50, 0.25, 0.90], dtype=np.float64)
    unk_weights = scale * pi_full

    reads = [
        KeptRead("r1", (Alignment(0, 0, 120, 0.9), Alignment(2, 50, 200, 0.5), Alignment(3, 10, 110, 0.25))),
        KeptRead("r2", (Alignment(2, 20, 180, 0.7), Alignment(5, 0, 100, 0.6), Alignment(7, 0, 100, 1.0))),
        KeptRead("r3", (Alignment(4, 100, 250, 1.0), Alignment(6, 50, 150, 0.4), Alignment(6, 150, 250, 0.3))),
        KeptRead("r4_unk_only", (Alignment(3, 0, 90, 0.8),)),
    ]

    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        sample_id="S0",
        time=0.0,
        replicate=0,
        coverage=coverage,
        include_unk=True,
        unk_weights=unk_weights,
        unk_pseudocount=0.0,
    )
    _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
    rec_map = _record_map(result)
    reads_by_name = {r.name: r for r in reads}

    for g, omega_g in gene_isoforms.items():
        u_g = [t for t, tg in enumerate(transcript_gene) if tg == g and t not in omega_g]
        pi_active = pi_full[omega_g]
        pi_unk = float(np.sum(pi_full[u_g]))
        mat = rec_map[g].a.toarray()
        for row_idx, rname in enumerate(result.read_names[g]):
            read = reads_by_name[rname]
            e_t = _stage2_transcript_sums(read, coverage) if coverage is not None else _stage1_transcript_sums(read)
            full_dot = sum(pi_full[t] * e_t.get(t, 0.0) for t in (*omega_g, *u_g))
            active_dot = float(np.dot(pi_active, mat[row_idx, :-1]))
            pooled_dot = active_dot + pi_unk * float(mat[row_idx, -1])
            assert abs(pooled_dot - full_dot) <= 1e-15 * max(1.0, full_dot)


@pytest.mark.parametrize("use_coverage", [False, True])
def test_unk_exact_mixture_partition_invariance_seeded_random(use_coverage: bool) -> None:
    rng = np.random.default_rng(42)
    transcript_gene = ["G0"] * 5 + ["G1"] * 4 + ["G2"] * 3 + [""] * 2
    gene_isoforms = {"G0": [0, 2], "G1": [5, 6, 8], "G2": [9]}
    t_count = len(transcript_gene)
    lengths = rng.integers(250, 500, size=t_count, dtype=np.int64)

    coverage = None
    if use_coverage:
        train_alns = [
            Alignment(t, int(s), int(e), 1.0)
            for t in range(t_count)
            for s, e in ((0, int(lengths[t] // 2)), (int(lengths[t] // 2), int(lengths[t])))
        ]
        coverage = CoverageModel.fit([KeptRead("train", tuple(train_alns))], lengths, bin_width=100)

    pi_full = rng.uniform(0.05, 5.0, size=t_count)
    reads: list[KeptRead] = []
    for r_idx in range(40):
        n_alns = int(rng.integers(1, 6))
        chosen_ts = rng.integers(0, t_count, size=n_alns)
        alns = []
        for t_raw in chosen_ts:
            t = int(t_raw)
            start = int(rng.integers(0, int(lengths[t]) - 40))
            end = int(rng.integers(start + 10, int(lengths[t]) + 1))
            weight = float(rng.uniform(0.05, 1.0))
            alns.append(Alignment(t, start, end, weight))
        reads.append(KeptRead(f"read_{r_idx}", tuple(alns)))

    reads_by_name = {r.name: r for r in reads}

    for scale in (1.0, 25000.0):
        result = gene_likelihoods(
            reads,
            gene_isoforms,
            transcript_gene,
            sample_id="S_rand",
            time=1.0,
            replicate=2,
            coverage=coverage,
            include_unk=True,
            unk_weights=scale * pi_full,
            unk_pseudocount=0.0,
        )
        _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
        rec_map = _record_map(result)
        for g, omega_g in gene_isoforms.items():
            u_g = [t for t, tg in enumerate(transcript_gene) if tg == g and t not in omega_g]
            pi_active = pi_full[omega_g]
            pi_unk = float(np.sum(pi_full[u_g]))
            mat = rec_map[g].a.toarray()
            for row_idx, rname in enumerate(result.read_names[g]):
                read = reads_by_name[rname]
                e_t = _stage2_transcript_sums(read, coverage) if coverage is not None else _stage1_transcript_sums(read)
                full_dot = sum(pi_full[t] * e_t.get(t, 0.0) for t in (*omega_g, *u_g))
                active_dot = float(np.dot(pi_active, mat[row_idx, :-1]))
                pooled_dot = active_dot + pi_unk * float(mat[row_idx, -1])
                assert abs(pooled_dot - full_dot) <= 1e-15 * max(1.0, full_dot)


def test_unk_scale_invariance_unsmoothed_vs_read_count_scale_smoothed() -> None:
    transcript_gene = ["G", "G", "G", "G"]
    gene_isoforms = {"G": [0, 1]}
    reads = [
        KeptRead("r_t2", (Alignment(2, 0, 100, 1.0),)),
        KeptRead("r_t3", (Alignment(3, 0, 100, 1.0),)),
        KeptRead("r_mix", (Alignment(0, 0, 100, 0.8), Alignment(2, 0, 100, 0.5), Alignment(3, 0, 100, 0.5))),
    ]

    base_weights = np.array([10.0, 20.0, 300.0, 100.0], dtype=np.float64)
    res_small = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=1e-5 * base_weights,
        unk_pseudocount=0.0,
    )
    res_large = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=1e5 * base_weights,
        unk_pseudocount=0.0,
    )
    np.testing.assert_allclose(res_small.records[0].a.toarray(), res_large.records[0].a.toarray(), rtol=0.0, atol=1e-15)

    res_counts = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=np.array([0.0, 0.0, 300.0, 100.0], dtype=np.float64),
        unk_pseudocount=1.0,
    )
    counts_mat = res_counts.records[0].a.toarray()
    ratio_counts = float(counts_mat[0, 2] / counts_mat[1, 2])
    assert ratio_counts == pytest.approx(300.5 / 100.5, rel=0.0, abs=1e-14)

    res_tiny = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=np.array([0.0, 0.0, 3e-5, 1e-5], dtype=np.float64),
        unk_pseudocount=1.0,
    )
    tiny_mat = res_tiny.records[0].a.toarray()
    ratio_tiny = float(tiny_mat[0, 2] / tiny_mat[1, 2])
    assert abs(ratio_tiny - 1.0) < 1e-4


@pytest.mark.parametrize("unk_weights", [None, [50.0, 100.0, 0.0, 0.0, 0.0, 80.0]])
def test_unk_unsmoothed_zero_sum_uniform_fallback(unk_weights: list[float] | None) -> None:
    transcript_gene = ["G", "G", "G", "G", "G", "H"]
    gene_isoforms = {"G": [0, 1], "H": [5]}
    reads = [
        KeptRead("r_t2", (Alignment(2, 0, 100, 0.9),)),
        KeptRead("r_t3", (Alignment(3, 0, 100, 0.6),)),
        KeptRead("r_t4", (Alignment(4, 0, 100, 0.3),)),
    ]

    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=unk_weights,
        unk_pseudocount=0.0,
    )
    _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
    mat = _record_map(result)["G"].a.toarray()
    expected = np.array(
        [
            [0.0, 0.0, 0.9 / 3.0],
            [0.0, 0.0, 0.6 / 3.0],
            [0.0, 0.0, 0.3 / 3.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_allclose(mat, expected, rtol=0.0, atol=1e-15)


def test_unk_partial_zero_weight_at_zero_pseudocount() -> None:
    transcript_gene = ["G", "G", "G", "G"]
    gene_isoforms = {"G": [0, 1]}
    unk_weights = np.array([1.0, 1.0, 5.0, 0.0], dtype=np.float64)
    reads = [
        KeptRead("r_only_zero_unk", (Alignment(3, 0, 100, 0.9),)),
        KeptRead("r_active_and_zero_unk", (Alignment(0, 0, 100, 0.7), Alignment(3, 0, 100, 0.4))),
        KeptRead("r_pos_unk", (Alignment(2, 0, 100, 0.6),)),
    ]

    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=unk_weights,
        unk_pseudocount=0.0,
    )
    _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
    assert result.read_names["G"] == ["r_active_and_zero_unk", "r_pos_unk"]
    mat = result.records[0].a.toarray()
    np.testing.assert_allclose(mat, np.array([[0.7, 0.0, 0.0], [0.0, 0.0, 0.6]], dtype=np.float64), rtol=0.0, atol=1e-15)
    assert 2 not in result.records[0].a.indices[result.records[0].a.indptr[0] : result.records[0].a.indptr[1]]
    assert result.leaks["G"] == {"reads": 2, "leak_same_gene": 1, "leak_other_gene": 0, "zero_coverage": 0}
    assert result.unk_reads["G"] == {"unk_only": 1, "unk_shared": 0}


def test_unk_empty_pool_has_zero_unk_column_and_passes_validation() -> None:
    transcript_gene = ["G", "G", "H"]
    gene_isoforms = {"G": [0, 1], "H": [2]}
    reads = [
        KeptRead("r1", (Alignment(0, 0, 100, 0.8), Alignment(1, 0, 100, 0.2))),
        KeptRead("r2", (Alignment(1, 0, 100, 0.5),)),
    ]

    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=[10.0, 20.0, 30.0],
        unk_pseudocount=1.0,
    )
    _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
    rec_g = _record_map(result)["G"]
    assert rec_g.a.shape == (2, 3)
    assert np.all(rec_g.a.toarray()[:, 2] == 0.0)
    assert 2 not in set(rec_g.a.indices.tolist())
    assert result.unk_reads["G"] == {"unk_only": 0, "unk_shared": 0}


def test_unk_unknown_gene_empty_string_excluded() -> None:
    transcript_gene = ["G", "G", "G", "", ""]
    gene_isoforms = {"G": [0, 1]}
    unk_weights = [1.0, 1.0, 2.0, 1_000_000.0, 1_000_000.0]
    reads = [
        KeptRead("r_only_empty_gene", (Alignment(3, 0, 100, 1.0),)),
        KeptRead("r_active_and_empty_gene", (Alignment(0, 0, 100, 0.9), Alignment(3, 0, 100, 0.5))),
        KeptRead("r_ug_and_empty_gene", (Alignment(2, 0, 100, 0.4), Alignment(4, 0, 100, 0.8))),
    ]

    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=True,
        unk_weights=unk_weights,
        unk_pseudocount=1.0,
    )
    _assert_schema_and_validate(result, gene_isoforms, include_unk=True)
    assert result.read_names["G"] == ["r_active_and_empty_gene", "r_ug_and_empty_gene"]
    mat = result.records[0].a.toarray()
    np.testing.assert_allclose(mat, np.array([[0.9, 0.0, 0.0], [0.0, 0.0, 0.4]], dtype=np.float64), rtol=0.0, atol=1e-15)
    assert result.leaks["G"] == {"reads": 2, "leak_same_gene": 0, "leak_other_gene": 2, "zero_coverage": 0}
    assert result.unk_reads["G"] == {"unk_only": 1, "unk_shared": 0}


@pytest.mark.parametrize("include_unk", [False, True])
@pytest.mark.parametrize("stage1_fallback", [False, True])
def test_zero_read_gene_and_input_immutability(include_unk: bool, stage1_fallback: bool) -> None:
    transcript_gene = ["G_ZERO", "G_ZERO", "G_HIT", "G_HIT"]
    gene_isoforms = {"G_ZERO": [0], "G_HIT": [2]}
    snapshot = copy.deepcopy(gene_isoforms)
    unk_w = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    unk_w_copy = unk_w.copy()

    reads = [KeptRead("r_hit", (Alignment(2, 0, 100, 0.75),))]
    result = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        include_unk=include_unk,
        unk_weights=unk_w if include_unk else None,
        stage1_fallback=stage1_fallback,
    )
    _assert_schema_and_validate(result, gene_isoforms, include_unk=include_unk)

    rec_zero = _record_map(result)["G_ZERO"]
    assert rec_zero.a.shape == (0, 2 if include_unk else 1)
    assert result.read_names["G_ZERO"] == []
    assert result.leaks["G_ZERO"] == {"reads": 0, "leak_same_gene": 0, "leak_other_gene": 0, "zero_coverage": 0}
    assert result.fallback_reads["G_ZERO"] == 0
    assert result.unk_reads["G_ZERO"] == {"unk_only": 0, "unk_shared": 0}
    assert gene_isoforms == snapshot
    np.testing.assert_array_equal(unk_w, unk_w_copy)

    empty_res = gene_likelihoods([], gene_isoforms, transcript_gene, "S0", 0.0, 0, include_unk=include_unk, stage1_fallback=stage1_fallback)
    _assert_schema_and_validate(empty_res, gene_isoforms, include_unk=include_unk)
    assert all(rec.n_reads == 0 for rec in empty_res.records)


def test_p1_hand_oracle_section_7_2() -> None:
    transcript_gene = ["G", "G"]
    gene_isoforms = {"G": [0, 1]}
    cov = CoverageModel(
        lengths=np.array([100, 100], dtype=np.int64),
        bin_width=100,
        bin_probs=(np.array([0.4], dtype=np.float64), np.array([0.0], dtype=np.float64)),
    )
    reads = [KeptRead("R_mix", (Alignment(0, 0, 100, 1.0), Alignment(1, 0, 100, 0.5)))]

    res_no_fb = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=cov, stage1_fallback=False)
    _assert_schema_and_validate(res_no_fb, gene_isoforms, include_unk=False)
    np.testing.assert_allclose(res_no_fb.records[0].a.toarray(), np.array([[0.4, 0.0]]), rtol=0.0, atol=1e-15)
    assert res_no_fb.fallback_reads["G"] == 0

    res_fb = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=cov, stage1_fallback=True)
    _assert_schema_and_validate(res_fb, gene_isoforms, include_unk=False)
    np.testing.assert_allclose(res_fb.records[0].a.toarray(), np.array([[1.0, 0.5]]), rtol=0.0, atol=1e-15)
    assert res_fb.fallback_reads["G"] == 1
    assert res_fb.leaks["G"]["zero_coverage"] == 0


@pytest.mark.parametrize("include_unk", [False, True])
def test_p1_row_conservation_scale_consistency_and_supported_preservation(include_unk: bool) -> None:
    # t0: G1 active trained; t1: G1 active untrained; t2: G1 UNK trained; t3: G1 UNK untrained
    # t4: G2 active trained; t5: G2 UNK trained
    transcript_gene = ["G1", "G1", "G1", "G1", "G2", "G2"]
    gene_isoforms = {"G1": [0, 1], "G2": [4]}
    cov = CoverageModel(
        lengths=np.array([200, 200, 200, 200, 200, 200], dtype=np.int64),
        bin_width=100,
        bin_probs=(
            np.array([0.4, 0.6], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([0.8, 0.2], dtype=np.float64),
            np.array([0.0, 0.0], dtype=np.float64),
            np.array([0.5, 0.5], dtype=np.float64),
            np.array([0.3, 0.7], dtype=np.float64),
        ),
    )
    unk_weights = [10.0, 10.0, 3.0, 1.0, 10.0, 4.0] if include_unk else None

    reads = [
        KeptRead("r_sup_only", (Alignment(0, 0, 100, 0.9), Alignment(2, 100, 200, 0.4))),
        KeptRead("r_mix_active_unsup", (Alignment(0, 0, 100, 0.8), Alignment(1, 0, 100, 0.3))),
        KeptRead("r_mix_unk_unsup", (Alignment(0, 0, 100, 0.7), Alignment(3, 0, 100, 0.5))),
        KeptRead("r_unsup_only", (Alignment(1, 0, 100, 0.6),)),
        KeptRead("r_cross_gene", (Alignment(4, 0, 100, 1.0), Alignment(1, 0, 100, 0.5), Alignment(5, 100, 200, 0.2))),
    ]

    res_s1 = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        coverage=None,
        include_unk=include_unk,
        unk_weights=unk_weights,
        unk_pseudocount=1.0,
    )
    res_s2_nofb = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        coverage=cov,
        include_unk=include_unk,
        unk_weights=unk_weights,
        unk_pseudocount=1.0,
        stage1_fallback=False,
    )
    res_p1 = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        coverage=cov,
        include_unk=include_unk,
        unk_weights=unk_weights,
        unk_pseudocount=1.0,
        stage1_fallback=True,
    )

    _assert_schema_and_validate(res_s1, gene_isoforms, include_unk=include_unk)
    _assert_schema_and_validate(res_s2_nofb, gene_isoforms, include_unk=include_unk)
    _assert_schema_and_validate(res_p1, gene_isoforms, include_unk=include_unk)

    assert res_p1.read_names == res_s1.read_names
    assert res_p1.leaks == res_s1.leaks
    assert res_p1.unk_reads == res_s1.unk_reads
    for g in gene_isoforms:
        assert res_p1.leaks[g]["zero_coverage"] == 0

    s1_map = _record_map(res_s1)
    s2_map = _record_map(res_s2_nofb)
    p1_map = _record_map(res_p1)

    # G2 has only trained t4 and t5, so r_cross_gene does NOT fall back for G2 even though t1 (G1) is untrained.
    assert res_p1.fallback_reads["G2"] == 0
    np.testing.assert_array_equal(p1_map["G2"].a.toarray(), s2_map["G2"].a.toarray())

    # G1: r_sup_only preserves Stage-2 row exactly; r_mix_active_unsup, r_unsup_only, r_cross_gene always fall back;
    # r_mix_unk_unsup falls back iff include_unk=True (because t3 is in T_{r,G1} only when include_unk=True).
    expected_g1_fb_names = {"r_mix_active_unsup", "r_unsup_only", "r_cross_gene"}
    if include_unk:
        expected_g1_fb_names.add("r_mix_unk_unsup")
    assert res_p1.fallback_reads["G1"] == len(expected_g1_fb_names)

    g1_s1 = s1_map["G1"].a.toarray()
    g1_s2 = s2_map["G1"].a.toarray()
    g1_p1 = p1_map["G1"].a.toarray()
    s2_row_by_name = {name: idx for idx, name in enumerate(res_s2_nofb.read_names["G1"])}
    for row_idx, rname in enumerate(res_p1.read_names["G1"]):
        if rname in expected_g1_fb_names:
            np.testing.assert_array_equal(g1_p1[row_idx], g1_s1[row_idx])
        else:
            np.testing.assert_array_equal(g1_p1[row_idx], g1_s2[s2_row_by_name[rname]])


def test_p1_zero_span_untrained_alignment_triggers_fallback() -> None:
    transcript_gene = ["G", "G"]
    gene_isoforms = {"G": [0, 1]}
    cov = CoverageModel(
        lengths=np.array([100, 100], dtype=np.int64),
        bin_width=100,
        bin_probs=(np.array([0.4], dtype=np.float64), np.array([0.0], dtype=np.float64)),
    )
    reads = [
        KeptRead("R_zero_span_only", (Alignment(1, 50, 50, 0.8),)),
        KeptRead("R_zero_span_mix", (Alignment(0, 0, 100, 1.0), Alignment(1, 50, 50, 0.5))),
    ]

    res_s1 = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=None, stage1_fallback=False)
    res_p1 = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=cov, stage1_fallback=True)
    _assert_schema_and_validate(res_p1, gene_isoforms, include_unk=False)

    assert res_p1.read_names == res_s1.read_names
    assert res_p1.fallback_reads["G"] == 2
    assert res_p1.leaks["G"]["zero_coverage"] == 0
    np.testing.assert_array_equal(res_p1.records[0].a.toarray(), res_s1.records[0].a.toarray())


def test_p1_defensive_partial_zero_bin_fallback() -> None:
    transcript_gene = ["G", "G"]
    gene_isoforms = {"G": [0, 1]}
    cov = CoverageModel(
        lengths=np.array([200, 200], dtype=np.int64),
        bin_width=100,
        bin_probs=(np.array([0.4, 0.0], dtype=np.float64), np.array([0.5, 0.5], dtype=np.float64)),
    )
    assert cov.has_support(0) is True
    assert cov.has_support(1) is True

    reads = [
        KeptRead("r_partial_zero_mix", (Alignment(0, 100, 200, 1.0), Alignment(1, 0, 100, 0.6))),
        KeptRead("r_partial_zero_only", (Alignment(0, 100, 200, 0.9),)),
    ]

    res_nofb = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=cov, stage1_fallback=False)
    _assert_schema_and_validate(res_nofb, gene_isoforms, include_unk=False)
    assert res_nofb.read_names["G"] == ["r_partial_zero_mix"]
    assert res_nofb.leaks["G"]["zero_coverage"] == 1
    np.testing.assert_allclose(res_nofb.records[0].a.toarray(), np.array([[0.0, 0.3]], dtype=np.float64), rtol=0.0, atol=1e-15)

    res_p1 = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=cov, stage1_fallback=True)
    _assert_schema_and_validate(res_p1, gene_isoforms, include_unk=False)
    assert res_p1.read_names["G"] == ["r_partial_zero_mix", "r_partial_zero_only"]
    assert res_p1.fallback_reads["G"] == 2
    assert res_p1.leaks["G"]["zero_coverage"] == 0
    np.testing.assert_allclose(res_p1.records[0].a.toarray(), np.array([[1.0, 0.6], [0.9, 0.0]], dtype=np.float64), rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("include_unk", [False, True])
def test_p1_noop_when_coverage_is_none(include_unk: bool) -> None:
    transcript_gene = ["G", "G", "G"]
    gene_isoforms = {"G": [0, 1]}
    reads = [
        KeptRead("r1", (Alignment(0, 0, 100, 0.7), Alignment(2, 0, 100, 0.3))),
        KeptRead("r2", (Alignment(2, 0, 100, 0.5),)),
    ]
    unk_w = [1.0, 2.0, 4.0] if include_unk else None

    res_off = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        coverage=None,
        include_unk=include_unk,
        unk_weights=unk_w,
        stage1_fallback=False,
    )
    res_on = gene_likelihoods(
        reads,
        gene_isoforms,
        transcript_gene,
        "S0",
        0.0,
        0,
        coverage=None,
        include_unk=include_unk,
        unk_weights=unk_w,
        stage1_fallback=True,
    )

    _assert_schema_and_validate(res_off, gene_isoforms, include_unk=include_unk)
    _assert_schema_and_validate(res_on, gene_isoforms, include_unk=include_unk)
    assert res_on.read_names == res_off.read_names
    assert res_on.leaks == res_off.leaks
    assert res_on.unk_reads == res_off.unk_reads
    assert res_on.fallback_reads == {"G": 0}
    np.testing.assert_array_equal(res_on.records[0].a.toarray(), res_off.records[0].a.toarray())


def test_backward_compatible_defaults() -> None:
    transcript_gene = ["G", "G", "G"]
    gene_isoforms = {"G": [0, 1]}
    cov = CoverageModel(
        lengths=np.array([100, 100, 100], dtype=np.int64),
        bin_width=100,
        bin_probs=(np.array([0.5], dtype=np.float64), np.array([0.0], dtype=np.float64), np.array([0.5], dtype=np.float64)),
    )
    reads = [
        KeptRead("r_sup", (Alignment(0, 0, 100, 0.8), Alignment(2, 0, 100, 0.4))),
        KeptRead("r_unsup", (Alignment(1, 0, 100, 0.9),)),
    ]

    res = gene_likelihoods(reads, gene_isoforms, transcript_gene, "S0", 0.0, 0, coverage=cov)
    _assert_schema_and_validate(res, gene_isoforms, include_unk=False)
    assert res.read_names["G"] == ["r_sup"]
    assert res.leaks["G"] == {"reads": 1, "leak_same_gene": 1, "leak_other_gene": 0, "zero_coverage": 1}
    assert res.fallback_reads == {"G": 0}
    assert res.unk_reads == {"G": {"unk_only": 0, "unk_shared": 0}}
    np.testing.assert_allclose(res.records[0].a.toarray(), np.array([[0.4, 0.0]], dtype=np.float64), rtol=0.0, atol=1e-15)


def test_validation_error_guards_section_4() -> None:
    transcript_gene = ["G1", "G1", "G2", ""]
    valid_reads = [KeptRead("r1", (Alignment(0, 0, 100, 1.0),))]

    # 1. Empty gene_isoforms[g] names g
    with pytest.raises(ValueError, match="G_EMPTY"):
        gene_likelihoods(valid_reads, {"G_EMPTY": []}, transcript_gene, "S0", 0.0, 0)

    # 2. Duplicate transcript IDs in gene_isoforms[g] names g
    with pytest.raises(ValueError, match="G_DUP"):
        gene_likelihoods(valid_reads, {"G_DUP": [0, 0]}, transcript_gene, "S0", 0.0, 0)

    # 3a. Out-of-bounds transcript index in gene_isoforms
    for bad_tid in (-1, len(transcript_gene)):
        with pytest.raises(ValueError):
            gene_likelihoods(valid_reads, {"G1": [bad_tid]}, transcript_gene, "S0", 0.0, 0)

    # 3b. Out-of-bounds transcript index in read.alignments
    for bad_tid in (-1, len(transcript_gene)):
        bad_reads = [KeptRead("bad", (Alignment(bad_tid, 0, 100, 1.0),))]
        with pytest.raises(ValueError):
            gene_likelihoods(bad_reads, {"G1": [0]}, transcript_gene, "S0", 0.0, 0)

    # 4. include_unk=True when transcript_gene[t] != g names g and t
    for bad_t in (2, 3):
        with pytest.raises(ValueError) as exc_info:
            gene_likelihoods(valid_reads, {"G1": [0, bad_t]}, transcript_gene, "S0", 0.0, 0, include_unk=True)
        msg = str(exc_info.value)
        assert "G1" in msg and str(bad_t) in msg

    # 5. unk_weights provided while include_unk=False
    with pytest.raises(ValueError, match="unk_weights requires include_unk=True"):
        gene_likelihoods(valid_reads, {"G1": [0]}, transcript_gene, "S0", 0.0, 0, include_unk=False, unk_weights=[1.0, 1.0, 1.0, 1.0])

    # 6. unk_weights wrong length, wrong ndim, negative, NaN, Inf
    bad_weights_cases = [
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0, 1.0, 1.0],
        np.ones((len(transcript_gene), 1), dtype=np.float64),
        np.ones((1, len(transcript_gene)), dtype=np.float64),
        np.array(1.0, dtype=np.float64),
        [1.0, -0.1, 1.0, 1.0],
        [1.0, math.nan, 1.0, 1.0],
        [1.0, math.inf, 1.0, 1.0],
        [1.0, -math.inf, 1.0, 1.0],
    ]
    for bad_w in bad_weights_cases:
        with pytest.raises(ValueError):
            gene_likelihoods(valid_reads, {"G1": [0]}, transcript_gene, "S0", 0.0, 0, include_unk=True, unk_weights=bad_w)

    # 7. unk_pseudocount negative, non-finite, or bool
    for bad_pc in (-0.1, math.nan, math.inf, -math.inf, True, False):
        with pytest.raises(ValueError):
            gene_likelihoods(valid_reads, {"G1": [0]}, transcript_gene, "S0", 0.0, 0, include_unk=True, unk_pseudocount=bad_pc)

    # 8. coverage length mismatch
    for bad_len in (len(transcript_gene) - 1, len(transcript_gene) + 1):
        bad_cov = CoverageModel(
            lengths=np.full(bad_len, 100, dtype=np.int64),
            bin_width=100,
            bin_probs=tuple(np.array([0.5], dtype=np.float64) for _ in range(bad_len)),
        )
        with pytest.raises(ValueError):
            gene_likelihoods(valid_reads, {"G1": [0]}, transcript_gene, "S0", 0.0, 0, coverage=bad_cov)
