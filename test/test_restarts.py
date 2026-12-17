"""Multi-start joint fits (M5-1, M5-2): start list, EM-informed targets, logit setters, selection,
failure counting, the all-failed case and the λ = 0 EM residual audit."""

import numpy as np
import pytest
import torch
from scipy import sparse

from read2iso.em import fit_em, optimality_residual
from read2iso.joint import pack_gene
from read2iso.likelihoods import ReadLikelihoods
from read2iso.restarts import (
    RANDOM_SD,
    default_starts,
    em_informed_logits,
    em_residual_at,
    fit_multistart,
    random_logits,
)
from read2iso.temporal import ReplicateSharing, SplineTemporal, TemporalModel

LAM = 1.0 / (2.0 * 0.3**2)
TIMES = np.array([0.0, 1.0, 3.0, 6.0])


def gene_records(times=(0.0, 0.0, 1.0, 3.0, 6.0), seed=0):
    """One gene, K = 2 or 3, with identifiable structure and reads in every sample."""
    rng = np.random.default_rng(seed)
    records = []
    for i, t in enumerate(times):
        rows = np.array([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 2 + [[1.0, 1.0]] * 3)
        rows = rows[rng.permutation(len(rows))]
        records.append(ReadLikelihoods("g0", f"s{i}", float(t), i, sparse.csr_array(rows)))
    return records


def make_replicate_sharing(times=TIMES, k=2):
    return lambda: ReplicateSharing(times, k)


class NaNPenaltyModel(ReplicateSharing):
    """A model whose objective is not finite: the start is counted as failed."""

    def penalty(self) -> torch.Tensor:
        return torch.tensor(float("nan"), dtype=torch.float64)


# ---------------------------------------------------------------- start list

def test_default_starts_have_the_m5_order_and_names():
    packed = pack_gene(gene_records())
    em_pi = np.array([fit_em(r.a).pi for r in gene_records()])
    starts = default_starts(packed, em_pi, [0, 4])
    assert [name for name, _ in starts] == ["zero", "em", "random1", "random2", "random3"]
    assert starts[0][1] is None
    assert starts[1][1].shape == (packed.times.size, packed.n_isoforms - 1)


def test_default_starts_are_deterministic_and_per_gene():
    packed = pack_gene(gene_records())
    em_pi = np.array([fit_em(r.a).pi for r in gene_records()])
    first = default_starts(packed, em_pi, [0, 4])
    again = default_starts(packed, em_pi, [0, 4])
    other_gene = default_starts(packed, em_pi, [0, 5])
    for (_, a), (_, b) in zip(first, again, strict=True):
        if a is not None:
            assert np.array_equal(a, b)
    assert not np.array_equal(first[2][1], other_gene[2][1])  # different gene, different stream
    assert not np.array_equal(first[2][1], first[3][1])  # different start, different stream


def test_random_logits_have_the_stated_spread():
    z = random_logits([1, 2, 3], n_times=400, n_isoforms=3)
    assert z.shape == (400, 2)
    assert abs(z.std() - RANDOM_SD) < 0.02


# ---------------------------------------------------------------- EM-informed targets

def test_em_informed_logits_are_per_time_means_of_log_ratios():
    records = gene_records(times=(0.0, 0.0, 1.0))
    packed = pack_gene(records)
    em_pi = np.array([[0.8, 0.2], [0.6, 0.4], [0.1, 0.9]])
    z = em_informed_logits(packed, em_pi)
    expected_t0 = np.mean([np.log(0.8 / 0.2), np.log(0.6 / 0.4)])
    assert z[0, 0] == pytest.approx(expected_t0, abs=1e-12)
    assert z[1, 0] == pytest.approx(np.log(0.1 / 0.9), abs=1e-12)


def test_em_informed_logits_floor_zero_proportions():
    records = gene_records(times=(0.0, 1.0, 3.0))
    packed = pack_gene(records)
    em_pi = np.array([[1.0, 0.0], [0.5, 0.5], [0.5, 0.5]])
    z = em_informed_logits(packed, em_pi)
    assert np.all(np.isfinite(z))
    assert z[0, 0] == pytest.approx(np.log(1.0 / 1e-4), abs=1e-12)


def test_em_informed_logits_ignore_zero_read_samples():
    records = gene_records(times=(0.0, 1.0, 3.0))
    records[1] = ReadLikelihoods("g0", "s1", 1.0, 1, sparse.csr_array((0, 2)))
    packed = pack_gene(records)
    em_pi = np.array([[0.5, 0.5], [0.2, 0.8], [0.5, 0.5]])
    z = em_informed_logits(packed, em_pi)
    assert z[1, 0] == 0.0  # the only sample at t = 1 has no reads: zero logits


# ---------------------------------------------------------------- logit setters

def test_replicate_sharing_set_logits_round_trip():
    model = ReplicateSharing(TIMES, 3)
    z = np.arange(8, dtype=np.float64).reshape(4, 2) / 3.0
    model.set_logits(z)
    assert np.array_equal(model().detach().numpy(), z)


def test_spline_set_logits_is_exact_when_n_basis_equals_times():
    model = SplineTemporal(TIMES, 3, n_basis=TIMES.size)
    z = np.array([[0.1, -0.2], [0.5, 0.0], [-1.0, 0.7], [0.3, 0.3]])
    model.set_logits(z)
    assert np.allclose(model().detach().numpy(), z, atol=1e-12)


def test_spline_set_logits_projects_when_n_basis_is_smaller():
    times = np.array([0.0, 1.0, 3.0, 6.0, 8.0])  # cubic needs n_basis ≥ 4; 5 times leave room
    model = SplineTemporal(times, 2, n_basis=4)
    z = np.array([[0.0], [1.0], [2.0], [3.0], [-1.0]])
    model.set_logits(z)
    fitted = model().detach().numpy()
    assert fitted.shape == z.shape
    assert not np.allclose(fitted, z)  # restricted, so not the target itself


@pytest.mark.parametrize("bad", [np.zeros((3, 2)), np.full((4, 2), np.nan)])
def test_set_logits_rejects_bad_targets(bad):
    with pytest.raises(ValueError):
        ReplicateSharing(TIMES, 3).set_logits(bad)


def test_base_class_refuses_set_logits():
    class Stub(TemporalModel):
        def __init__(self):
            super().__init__()
            self.times = TIMES
            self.n_isoforms = 2

    with pytest.raises(NotImplementedError):
        Stub().set_logits(np.zeros((4, 1)))


# ---------------------------------------------------------------- selection and failures

def test_selection_takes_the_lowest_finite_objective():
    records = gene_records()
    packed = pack_gene(records)
    em_pi = np.array([fit_em(r.a).pi for r in records])
    starts = default_starts(packed, em_pi, [0, 0])
    out = fit_multistart(packed, make_replicate_sharing(), LAM, starts)
    finite = [res.objective_normalized for _, res in out.starts if res.finite]
    assert out.n_starts == 5 and out.n_failed == 0
    assert out.best.objective_normalized == min(finite)
    assert out.selected in {name for name, _ in out.starts}
    assert out.objective_range == pytest.approx(max(finite) - min(finite), abs=1e-12)
    assert out.max_abs_dpi >= 0.0


def test_failed_start_is_counted_and_kept_not_dropped():
    records = gene_records()
    packed = pack_gene(records)
    em_pi = np.array([fit_em(r.a).pi for r in records])
    starts = default_starts(packed, em_pi, [0, 0])
    bad = iter([False, False, True, False, False])  # the third start (random1) is non-finite

    def make_model():
        return NaNPenaltyModel(TIMES, 2) if next(bad) else ReplicateSharing(TIMES, 2)

    out = fit_multistart(packed, make_model, LAM, starts)
    names = [name for name, _ in out.starts]
    assert out.n_failed == 1
    assert len(out.starts) == 5
    failed = dict(out.starts)[names[2]]
    assert not failed.finite
    assert out.selected != names[2]
    assert out.best is not None and out.best.finite


def test_all_starts_failed_gives_no_estimate():
    records = gene_records()
    packed = pack_gene(records)
    starts = default_starts(packed, np.array([fit_em(r.a).pi for r in records]), [0, 0])

    out = fit_multistart(packed, lambda: NaNPenaltyModel(TIMES, 2), LAM, starts)
    assert out.best is None and out.selected is None
    assert out.n_failed == out.n_starts == 5
    assert np.isnan(out.objective_range) and np.isnan(out.max_abs_dpi)
    assert out.audit_em_residual is None


# ---------------------------------------------------------------- λ = 0 audit

def test_em_residual_at_em_fit_is_zero():
    records = gene_records()
    packed = pack_gene(records)
    em_pi = np.array([fit_em(r.a).pi for r in records])
    assert em_residual_at(packed, em_pi) < 1e-9
    assert optimality_residual(records[0].a, em_pi[0]) < 1e-9


def test_audit_is_reported_at_lambda_zero_only():
    records = gene_records()
    packed = pack_gene(records)
    starts = default_starts(packed, np.array([fit_em(r.a).pi for r in records]), [0, 0])
    at_zero = fit_multistart(packed, make_replicate_sharing(), 0.0, starts)
    at_lam = fit_multistart(packed, make_replicate_sharing(), LAM, starts)
    assert at_zero.audit_em_residual is not None and at_zero.audit_em_residual >= 0.0
    assert at_lam.audit_em_residual is None
