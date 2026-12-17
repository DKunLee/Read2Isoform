"""Trajectory generators: main-set rule, family templates and borderline rule (C10 parts that
depend only on trajectories), and valid proportions (C6) for the noise-free π(t)."""

import itertools

import numpy as np
import pytest

from read2iso.switches import count_switches, min_pairwise_gap, switch_labels
from read2iso.trajectories import (
    FAMILIES,
    GENERATORS,
    generate_borderline,
    generate_main,
)

DELTA = 0.10
TIME_GRIDS = {
    "uneven": np.array([0.0, 1.0, 2.0, 4.0, 8.0, 12.0]),
    "even": np.arange(6, dtype=np.float64),
}
MAIN_CASES = list(itertools.product((2, 3, 4), FAMILIES, GENERATORS, TIME_GRIDS, range(10)))


def assert_valid_proportions(pi):
    assert np.all(np.isfinite(pi))
    assert np.all(pi >= 0)
    assert np.max(np.abs(pi.sum(axis=1) - 1.0)) <= 1e-12


@pytest.mark.parametrize("k, family, generator, grid, seed", MAIN_CASES)
def test_main_set_trajectory_meets_rule_and_template(k, family, generator, grid, seed):
    times = TIME_GRIDS[grid]
    rng = np.random.default_rng((7, k, FAMILIES.index(family), GENERATORS.index(generator),
                                 seed))
    traj = generate_main(rng, times, k, family, generator, DELTA)
    assert (traj.family, traj.generator, traj.borderline) == (family, generator, False)
    pi = traj.at(times)
    assert pi.shape == (times.size, k)
    assert_valid_proportions(pi)
    assert_valid_proportions(traj.at(np.linspace(times[0], times[-1], 500)))

    # main-set rule: every pairwise gap ≥ δ_sim at every sampled time
    d = np.abs(pi[:, :, None] - pi[:, None, :])
    assert np.all(d[:, ~np.eye(k, dtype=bool)] >= DELTA)
    assert min_pairwise_gap(pi) >= DELTA

    n_switch = count_switches(pi, DELTA)
    if family in ("constant", "gradual"):
        assert n_switch == 0
    if family == "constant":
        assert np.array_equal(pi, np.repeat(pi[:1], times.size, axis=0))
    if family == "gradual":
        assert np.max(np.abs(pi[-1] - pi[0])) >= DELTA
    if family == "rapid":
        assert n_switch >= 1
        # all switches happen in the one interval that contains the step center
        interval = np.searchsorted(times, traj.center) - 1
        per_interval = switch_labels(pi, DELTA).any(axis=(1, 2))
        assert per_interval.tolist() == [i == interval for i in range(times.size - 1)]
    if family == "gradual-crossing":
        assert n_switch >= 1
    if family == "transient":
        assert np.max(np.abs(pi - pi[0])) >= DELTA


BORDERLINE_CASES = list(itertools.product((2, 3, 4), GENERATORS, TIME_GRIDS, range(10)))


@pytest.mark.parametrize("k, generator, grid, seed", BORDERLINE_CASES)
def test_borderline_trajectory_has_near_threshold_crossing(k, generator, grid, seed):
    times = TIME_GRIDS[grid]
    rng = np.random.default_rng((8, k, GENERATORS.index(generator), seed))
    traj = generate_borderline(rng, times, k, generator, DELTA)
    assert traj.borderline
    assert traj.family in ("gradual", "rapid")
    pi = traj.at(times)
    assert_valid_proportions(pi)
    # independent of switches.py: some pair changes sign with |gap| < δ on at least one side
    d = pi[:, :, None] - pi[:, None, :]
    crossing = d[:-1] * d[1:] < 0
    near = np.minimum(np.abs(d[:-1]), np.abs(d[1:])) < DELTA
    assert np.any(crossing & near)


def test_same_seed_same_trajectory_and_different_seed_differs():
    times = TIME_GRIDS["uneven"]
    a = generate_main(np.random.default_rng(1), times, 3, "rapid", "A", DELTA)
    b = generate_main(np.random.default_rng(1), times, 3, "rapid", "A", DELTA)
    c = generate_main(np.random.default_rng(2), times, 3, "rapid", "A", DELTA)
    assert np.array_equal(a.at(times), b.at(times))
    assert (a.center, a.width) == (b.center, b.width)
    assert not np.array_equal(a.at(times), c.at(times))


def test_impossible_template_raises_instead_of_returning():
    # gaps ≥ 0.9 at both ends with the same ranking cannot give an end-to-end change ≥ 0.9
    with pytest.raises(RuntimeError, match="accepted"):
        generate_main(np.random.default_rng(0), TIME_GRIDS["even"], 2, "gradual", "B", 0.9,
                      max_attempts=5)


@pytest.mark.parametrize("times", [[0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 1.0, 1.0], [0, np.nan, 2]])
def test_bad_times_are_rejected(times):
    with pytest.raises(ValueError, match="times"):
        generate_main(np.random.default_rng(0), times, 2, "constant", "A", DELTA)


def test_unknown_family_or_generator_is_rejected():
    times = TIME_GRIDS["even"]
    with pytest.raises(ValueError, match="family"):
        generate_main(np.random.default_rng(0), times, 2, "oscillating", "A", DELTA)
    with pytest.raises(ValueError, match="generator"):
        generate_main(np.random.default_rng(0), times, 2, "constant", "C", DELTA)
