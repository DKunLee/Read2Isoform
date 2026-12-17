"""Temporal-model checks J5 and J6 of the frozen M4 check spec
(.harness/plans/roadmap/evidence/m4-check-spec.md, frozen 2026-10-21).

Choices the spec leaves open: J5 uses the same time sets as J6 (SMALL_TIMES for T = 3, M1_TIMES
for T = 6) and 2 replicates per time point; the reads are drawn from `default_rng((5, T, K))`.
"""

import math

import numpy as np
import pytest
import torch
from scipy import sparse

from read2iso.joint import JointObjective, pack_gene
from read2iso.likelihoods import ReadLikelihoods
from read2iso.temporal import ReplicateSharing, SplineTemporal, bspline_basis, spline_degree

M1_TIMES = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0]
SMALL_TIMES = [0.0, 3.0, 5.0]
LAMBDA = 0.7


def random_records(rng, times, n_iso, replicates=2):
    """Positive likelihoods: `replicates` samples per time point, 3–8 reads each."""
    records = []
    for i in range(replicates * len(times)):
        dense = rng.uniform(0.05, 1.0, size=(int(rng.integers(3, 9)), n_iso))
        records.append(
            ReadLikelihoods(
                gene_id="g_temporal",
                sample_id=f"s{i}",
                time=times[i // replicates],
                replicate=i % replicates,
                a=sparse.csr_array(dense),
            )
        )
    return records


# ---------------------------------------------------------------- J5 saturated spline = replicate sharing


@pytest.mark.parametrize("times", [SMALL_TIMES, M1_TIMES], ids=["t3", "t6"])
@pytest.mark.parametrize("n_iso", [3, 4])
def test_j5_saturated_spline_equals_replicate_sharing(times, n_iso):
    n_times = len(times)
    rng = np.random.default_rng((5, n_times, n_iso))
    z_random = rng.normal(size=(n_times, n_iso - 1))
    records = random_records(rng, times, n_iso)
    u = rng.normal(size=(len(records), n_iso - 1))

    replicate = ReplicateSharing(times, n_iso)
    with torch.no_grad():
        replicate.z.copy_(torch.from_numpy(z_random))
    spline = SplineTemporal(times, n_iso, n_basis=n_times)  # n_basis = T: saturated
    coef = np.linalg.solve(spline.basis.numpy(), z_random)  # C = B⁻¹ Z
    with torch.no_grad():
        spline.coef.copy_(torch.from_numpy(coef))

    z_gap = float(np.max(np.abs(spline.forward().detach().numpy() - z_random)))
    print(f"J5 t{n_times} k{n_iso}: max |B C - Z| = {z_gap:.3e}")
    assert z_gap <= 1e-10

    packed = pack_gene(records)
    objectives = []
    penalties = []
    for model in (replicate, spline):
        joint = JointObjective(packed, model, LAMBDA)
        with torch.no_grad():
            joint.u.copy_(torch.from_numpy(u))
        objectives.append(float(joint().detach()))
        penalties.append(float(joint.deviation_penalty().detach()))
    print(f"J5 t{n_times} k{n_iso}: F replicate={objectives[0]:.12f} spline={objectives[1]:.12f} lambda_term={penalties[0]:.12f}")
    assert abs(objectives[1] - objectives[0]) <= 1e-9 * max(1.0, abs(objectives[0]))
    assert penalties[1] == penalties[0]  # the λ-term depends only on u, which is identical


# ---------------------------------------------------------------- J6 spline basis


@pytest.mark.parametrize(
    "n_times, times",
    [(2, [0.0, 1.0]), (3, SMALL_TIMES), (4, [0.0, 1.0, 2.0, 4.0]), (6, M1_TIMES)],
    ids=["t2", "t3", "t4", "t6"],
)
def test_j6_degree_is_min_3_and_t_minus_1(n_times, times):
    expected = min(3, n_times - 1)
    assert spline_degree(len(times)) == expected
    assert SplineTemporal(times, 3, n_basis=expected + 1).degree == expected


@pytest.mark.parametrize(
    "times, n_basis",
    [(M1_TIMES, 4), (M1_TIMES, 5), (M1_TIMES, 6), (SMALL_TIMES, 3)],
    ids=["m1_nb4", "m1_nb5", "m1_nb6", "small_nb3"],
)
def test_j6_basis_has_full_column_rank(times, n_basis):
    basis = bspline_basis(times, n_basis)
    assert basis.shape == (len(times), n_basis)
    assert np.linalg.matrix_rank(basis) == n_basis


@pytest.mark.parametrize(
    "times, n_basis",
    [(M1_TIMES, 3), (M1_TIMES, 7), (SMALL_TIMES, 2), (SMALL_TIMES, 4)],
    ids=["m1_below", "m1_above", "small_below", "small_above"],
)
def test_j6_n_basis_outside_range_raises(times, n_basis):
    with pytest.raises(ValueError):
        bspline_basis(times, n_basis)


@pytest.mark.parametrize(
    "times, n_basis",
    [(M1_TIMES, 4), (M1_TIMES, 5), (M1_TIMES, 6), (SMALL_TIMES, 3)],
    ids=["m1_nb4", "m1_nb5", "m1_nb6", "small_nb3"],
)
def test_j6b_basis_rows_sum_to_one(times, n_basis):
    np.testing.assert_allclose(bspline_basis(times, n_basis).sum(axis=1), 1.0, rtol=0, atol=1e-14)


@pytest.mark.parametrize("times", [M1_TIMES, SMALL_TIMES, [0.0, 1.0, 2.0, 4.0]], ids=["t6", "t3", "t4"])
def test_j6b_no_interior_knot_gives_bernstein_polynomials(times):
    """With n_basis = d + 1 and clamped knots, B_i(t) = C(d, i) xⁱ (1 − x)^(d − i), x = (t − t₀)/(t_T − t₀)."""
    d = spline_degree(len(times))
    t = np.asarray(times)
    x = (t - t[0]) / (t[-1] - t[0])
    expected = np.stack([math.comb(d, i) * x**i * (1 - x) ** (d - i) for i in range(d + 1)], axis=1)
    np.testing.assert_allclose(bspline_basis(times, d + 1), expected, rtol=0, atol=1e-14)


def test_j6b_one_interior_knot_sits_at_the_median_time():
    """M1 times, d = 3, n_basis = 5: one interior knot at the median time 3.0. The first basis
    function has support [0, 3), the last (3, 12]."""
    basis = bspline_basis(M1_TIMES, 5)
    t = np.asarray(M1_TIMES)
    assert np.all(basis[t >= 3.0, 0] == 0.0) and np.all(basis[t < 3.0, 0] > 0.0)
    assert np.all(basis[t <= 3.0, -1] == 0.0) and np.all(basis[t > 3.0, -1] > 0.0)


def test_non_integer_isoform_count_raises():
    with pytest.raises(ValueError, match="integer"):
        ReplicateSharing(SMALL_TIMES, 3.7)


def test_j6_fewer_than_two_times_raises():
    with pytest.raises(ValueError):
        spline_degree(1)
    with pytest.raises(ValueError):
        bspline_basis([0.0], 1)
    with pytest.raises(ValueError):
        SplineTemporal([0.0], 2, n_basis=1)
