"""Baseline scoring: C9 second half (unidentifiable genes excluded from the baseline MAE and
counted separately), zero-read handling, and seed parsing."""

import math

import numpy as np
import pytest
from scipy import sparse

from read2iso.baseline import condition_errors, evaluate_condition, parse_seeds
from read2iso.likelihoods import ReadLikelihoods
from read2iso.simulate import SimConfig


def record(gene, sample, k, n_reads):
    return ReadLikelihoods(gene, sample, 0.0, 0, sparse.csr_array(np.ones((n_reads, k))))


def hand_truth():
    pi = np.full((3, 2, 3), np.nan)
    pi[0, 0, :2] = [0.75, 0.25]
    pi[0, 1, :2] = [0.5, 0.5]
    pi[1, 0, :3] = [0.5, 0.25, 0.25]
    pi[1, 1, :3] = [0.25, 0.25, 0.5]
    pi[2, 0, :2] = [0.875, 0.125]
    pi[2, 1, :2] = [0.125, 0.875]
    return {
        "gene_id": np.array(["g0", "g1", "g2"]),
        "sample_id": np.array(["s0", "s1"]),
        "pi_sample": pi,
        "unidentifiable": np.array([False, True, False]),
    }


def test_c9_unidentifiable_genes_are_excluded_and_counted_separately():
    truth = hand_truth()
    records = [record("g0", "s0", 2, 5), record("g0", "s1", 2, 5), record("g1", "s0", 3, 5),
               record("g1", "s1", 3, 5), record("g2", "s0", 2, 5), record("g2", "s1", 2, 0)]
    estimates = [
        np.array([0.5, 0.5]),           # AE (0.25 + 0.25)/2 = 0.25
        np.array([0.5, 0.5]),           # AE 0
        np.array([1.0, 0.0, 0.0]),      # unidentifiable: AE (0.5+0.25+0.25)/3
        np.array([0.25, 0.25, 0.5]),    # unidentifiable: AE 0
        np.array([0.625, 0.375]),       # AE 0.25
        None,                           # zero reads: no estimate
    ]
    out = condition_errors(records, truth, estimates)
    assert out["n_identifiable"] == 3
    assert out["mae_identifiable"] == pytest.approx((0.25 + 0.0 + 0.25) / 3, abs=1e-15)
    assert out["n_unidentifiable"] == 2
    assert out["mae_unidentifiable"] == pytest.approx((1.0 / 3 + 0.0) / 2, abs=1e-15)
    assert out["n_zero_read"] == 1


def test_no_unidentifiable_gene_gives_nan_not_zero():
    truth = hand_truth()
    truth["unidentifiable"] = np.array([False, False, False])
    out = condition_errors([record("g0", "s0", 2, 3)], truth, [np.array([0.75, 0.25])])
    assert out["mae_identifiable"] == 0.0
    assert out["n_unidentifiable"] == 0
    assert math.isnan(out["mae_unidentifiable"])


def test_evaluate_condition_counts_every_record():
    cfg = SimConfig(
        n_genes=12, isoform_counts=(2, 3), times=(0.0, 1.0, 3.0), replicates=2,
        delta_sim=0.1, depth=30.0, ambiguity=0.5, all_compatible_share=0.5,
        replicate_sd=0.3, outlier_fraction=0.0, outlier_sd_scale=1.0,
        unidentifiable_fraction=0.25, borderline_fraction=0.0,
        families={"constant": 1.0, "rapid": 1.0}, generators={"A": 1.0, "B": 1.0},
    )
    res = evaluate_condition(cfg, 0)
    n_records = 12 * 6
    assert res.n_identifiable + res.n_unidentifiable + res.n_zero_read == n_records
    assert res.n_fits == n_records - res.n_zero_read
    assert res.n_zero_read == 0  # depth 30: P(N = 0) = e^-30
    assert res.n_unidentifiable == 3 * 6  # 3 flagged genes × 6 samples
    assert res.n_nonconverged == 0


def test_fit_rows_agree_with_condition_summary():
    cfg = SimConfig(
        n_genes=12, isoform_counts=(2, 3), times=(0.0, 1.0, 3.0), replicates=2,
        delta_sim=0.1, depth=30.0, ambiguity=0.5, all_compatible_share=0.5,
        replicate_sd=0.3, outlier_fraction=0.0, outlier_sd_scale=1.0,
        unidentifiable_fraction=0.25, borderline_fraction=0.0,
        families={"constant": 1.0, "rapid": 1.0}, generators={"A": 1.0, "B": 1.0},
    )
    res = evaluate_condition(cfg, 0)
    assert len(res.fit_rows) == res.n_fits
    assert sum(not row["converged"] for row in res.fit_rows) == res.n_nonconverged
    assert {row["family"] for row in res.fit_rows} <= {"constant", "rapid"}
    identifiable = [row["ae"] for row in res.fit_rows if row["identifiable"]]
    assert len(identifiable) == res.n_identifiable
    assert np.mean(identifiable) == pytest.approx(res.mae_identifiable, abs=1e-15)


def test_baseline_cap_is_separate_from_m1_cap():
    from read2iso.baseline import BASELINE_MAX_ITER
    from read2iso.em import DEFAULT_MAX_ITER

    assert DEFAULT_MAX_ITER == 100_000  # M1 checks keep this cap
    assert BASELINE_MAX_ITER == 10_000_000  # M5-4


@pytest.mark.parametrize(
    "text, seeds", [("0-4", [0, 1, 2, 3, 4]), ("0,2,5", [0, 2, 5]), ("1-2,7", [1, 2, 7]),
                    ("3", [3])],
)
def test_parse_seeds(text, seeds):
    assert parse_seeds(text) == seeds


@pytest.mark.parametrize("text", ["4-0", "0-2,1", "a"])
def test_parse_seeds_rejects_bad_input(text):
    with pytest.raises(ValueError):
        parse_seeds(text)
