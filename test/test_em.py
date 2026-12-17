"""EM checks C2–C5, C7, C8 from the frozen M1 check spec
(.harness/plans/roadmap/evidence/m1-check-spec.md, frozen 2026-10-09)."""

import itertools

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import minimize

from read2iso.em import fit_em, optimality_residual


def assert_valid_proportions(pi):
    """C6 on an estimate: finite, ≥ 0, |Σ − 1| ≤ 1e-12."""
    assert np.all(np.isfinite(pi))
    assert np.all(pi >= 0)
    assert abs(pi.sum() - 1.0) <= 1e-12


def random_problem(seed, k, n, boundary):
    """Random sparse a: each read comes from one isoform and is either unique to it or shared
    with a random subset, with unequal a values. With `boundary`, one isoform has true
    proportion 0 and appears only inside shared reads, which puts many optima on the boundary.
    """
    rng = np.random.default_rng(seed)
    pi_true = rng.dirichlet(np.ones(k))
    if boundary:
        pi_true[rng.integers(k)] = 0.0
        pi_true /= pi_true.sum()
    dense = np.zeros((n, k))
    for r in range(n):
        iso = rng.choice(k, p=pi_true)
        support = [iso]
        if rng.random() >= 0.4:
            others = [j for j in range(k) if j != iso]
            size = rng.integers(1, k)
            support += list(rng.choice(others, size=size, replace=False))
        dense[r, support] = rng.uniform(0.05, 1.0, size=len(support))
    return dense


def reference_loglik(dense, pi):
    with np.errstate(divide="ignore"):
        return float(np.sum(np.log(dense @ pi)))


# ---------------------------------------------------------------- C2 hand-solved K=2

@pytest.mark.parametrize(
    "n1, n2, m, c",
    [(10, 30, 50, 0.5), (1, 1, 1000, 1.0), (500, 3, 20, 0.01), (7, 7, 0, 0.3), (123, 45, 999, 2.0)],
)
def test_c2_equal_shared_reads_give_unique_read_ratio(n1, n2, m, c):
    dense = np.vstack([np.tile([1.0, 0.0], (n1, 1)), np.tile([0.0, 1.0], (n2, 1)),
                       np.tile([c, c], (m, 1))])
    fit = fit_em(sparse.csr_array(dense))
    assert fit.converged
    assert abs(fit.pi[0] - n1 / (n1 + n2)) <= 1e-6
    assert_valid_proportions(fit.pi)


def quadratic_root(n1, n2, m, p, q):
    """Root in [0, 1] of the K=2 score equation with shared reads a = (p, q).

    Score: n1/π − n2/(1−π) + m(p−q)/(q + (p−q)π) = 0. Multiplying by π(1−π)(q + dπ), d = p−q,
    gives −dNπ² + (d(n1+m) − q(n1+n2))π + n1·q = 0 with N = n1+n2+m.
    """
    d = p - q
    big_n = n1 + n2 + m
    roots = np.roots([-d * big_n, d * (n1 + m) - q * (n1 + n2), n1 * q])
    real = roots[np.isreal(roots)].real
    inside = real[(real >= 0) & (real <= 1)]
    assert inside.size == 1, roots
    return float(inside[0])


@pytest.mark.parametrize(
    "n1, n2, m, p, q",
    [(10, 30, 50, 0.9, 0.2), (1, 1, 1000, 0.3, 0.6), (500, 3, 20, 0.05, 1.0),
     (40, 40, 400, 0.51, 0.49), (3, 200, 50, 1.0, 0.1)],
)
def test_c2_unequal_shared_reads_match_quadratic_root(n1, n2, m, p, q):
    root = quadratic_root(n1, n2, m, p, q)
    score = n1 / root - n2 / (1 - root) + m * (p - q) / (q + (p - q) * root)
    assert abs(score) <= 1e-9 * (n1 + n2 + m)  # the closed form itself solves the score equation
    dense = np.vstack([np.tile([1.0, 0.0], (n1, 1)), np.tile([0.0, 1.0], (n2, 1)),
                       np.tile([p, q], (m, 1))])
    fit = fit_em(sparse.csr_array(dense))
    assert fit.converged
    assert abs(fit.pi[0] - root) <= 1e-6
    assert_valid_proportions(fit.pi)


# ---------------------------------------------------------------- C3 KKT, C5 monotone

C3_CASES = [
    (i, k, n, i % 4 == 0)
    for i, (k, n) in enumerate(
        itertools.islice(itertools.cycle(itertools.product((2, 3, 4), (20, 200, 2000))), 200)
    )
]


def assert_monotone(trace):
    """C5: ℓ never decreases, slack 1e-12·|ℓ|."""
    drops = trace[:-1] - trace[1:]
    assert np.all(drops <= 1e-12 * np.abs(trace[:-1])), drops.max()


def test_c3_problem_set_covers_spec():
    assert len(C3_CASES) == 200
    assert {k for _, k, _, _ in C3_CASES} == {2, 3, 4}
    assert {n for _, _, n, _ in C3_CASES} == {20, 200, 2000}
    assert sum(b for *_, b in C3_CASES) == 50


@pytest.mark.parametrize("idx, k, n, boundary", C3_CASES)
def test_c3_kkt_and_c5_monotone_on_random_problems(idx, k, n, boundary):
    dense = random_problem((3, idx), k, n, boundary)
    fit = fit_em(sparse.csr_array(dense), max_iter=100_000)
    assert fit.converged, (fit.residual, fit.n_iter)
    assert fit.residual < 1e-8
    # independent recomputation of the residual from the spec formula
    mix = dense @ fit.pi
    g = (dense / mix[:, None]).mean(axis=0)
    r = max(np.max(np.abs(fit.pi * (g - 1))), np.max(np.maximum(g - 1, 0)))
    assert r < 1e-8
    assert_monotone(fit.loglik_trace)
    assert_valid_proportions(fit.pi)


def test_c3_includes_boundary_optima():
    """The boundary cases must actually exercise π̂_k → 0 with g_k < 1."""
    n_boundary = 0
    for idx, k, n, boundary in C3_CASES:
        if not boundary:
            continue
        dense = random_problem((3, idx), k, n, boundary)
        fit = fit_em(sparse.csr_array(dense))
        g = (dense / (dense @ fit.pi)[:, None]).mean(axis=0)
        if np.any((fit.pi < 1e-6) & (g < 1 - 1e-6)):
            n_boundary += 1
    assert n_boundary >= 10, n_boundary


# ---------------------------------------------------------------- C4 independent reference

C4_CASES = [
    (seed, k, n, seed % 2 == 1)
    for k, n, seed in itertools.product((2, 3, 4), (50, 200, 2000), range(4))
]


def slsqp_fit(dense, x0=None):
    n, k = dense.shape

    def objective(x):
        return -np.sum(np.log(np.maximum(dense @ x, 1e-300))) / n

    def gradient(x):
        return -(dense.T @ (1.0 / np.maximum(dense @ x, 1e-300))) / n

    return minimize(
        objective,
        x0=np.full(k, 1.0 / k) if x0 is None else x0,
        jac=gradient,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * k,
        constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(k)}],
        options={"ftol": 1e-15, "maxiter": 1000},
    )


N_RANDOM_STARTS = 5


def slsqp_reference(dense, case_seed):
    """C4 reference: SLSQP from the uniform start plus N_RANDOM_STARTS seeded Dirichlet starts,
    the same for every case (decided 2026-10-09 after a single-start false success). Returns the
    successful start with the highest ℓ (None if no start succeeds) and one status line per start.
    """
    k = dense.shape[1]
    rng = np.random.default_rng((40, *case_seed))
    starts = [np.full(k, 1.0 / k)] + [rng.dirichlet(np.ones(k)) for _ in range(N_RANDOM_STARTS)]
    best, log = None, []
    for i, x0 in enumerate(starts):
        res = slsqp_fit(dense, x0)
        ll = reference_loglik(dense, res.x)
        log.append(f"start {i}: success={res.success} nit={res.nit} l={ll:.12f} msg={res.message}")
        if res.success and (best is None or ll > reference_loglik(dense, best.x)):
            best = res
    return best, log


def simplex_grid_max_loglik(dense, step_count=1000, chunk=5000):
    k = dense.shape[1]
    if k == 2:
        x = np.arange(step_count + 1) / step_count
        points = np.stack([x, 1 - x])
    else:
        i, j = np.meshgrid(np.arange(step_count + 1), np.arange(step_count + 1), indexing="ij")
        keep = i + j <= step_count
        i, j = i[keep], j[keep]
        points = np.stack([i, j, step_count - i - j]) / step_count
    best = -np.inf
    with np.errstate(divide="ignore"):
        for start in range(0, points.shape[1], chunk):
            ll = np.log(dense @ points[:, start : start + chunk]).sum(axis=0)
            best = max(best, float(ll.max()))
    return best


def test_c4_problem_set_covers_spec():
    assert {k for _, k, _, _ in C4_CASES} == {2, 3, 4}
    assert min(n for _, _, n, _ in C4_CASES) >= 50


@pytest.mark.parametrize("seed, k, n, boundary", C4_CASES)
def test_c4_matches_slsqp_and_grid(seed, k, n, boundary):
    dense = random_problem((4, seed, k, n), k, n, boundary)
    assert np.linalg.matrix_rank(dense) == k  # C4 domain: full column rank
    fit = fit_em(sparse.csr_array(dense))
    assert fit.converged
    ref, log = slsqp_reference(dense, (seed, k, n))
    print(f"C4 seed={seed} k={k} n={n} boundary={boundary}")
    print("\n".join(log))
    assert ref is not None, "no SLSQP start reported success"
    ll_em = reference_loglik(dense, fit.pi)
    assert np.max(np.abs(fit.pi - ref.x)) <= 1e-6, (fit.pi, ref.x)
    assert ll_em >= reference_loglik(dense, ref.x) - 1e-10 * n
    if k <= 3:
        assert ll_em >= simplex_grid_max_loglik(dense) - 1e-10 * n
    assert_monotone(fit.loglik_trace)


# ---------------------------------------------------------------- C7 unique reads only

@pytest.mark.parametrize("seed, k, n", [(0, 2, 20), (1, 3, 200), (2, 4, 2000), (3, 4, 7)])
def test_c7_unique_reads_give_counts_after_one_iteration(seed, k, n):
    rng = np.random.default_rng((7, seed))
    iso = rng.choice(k - 1, size=n)  # the last isoform gets no reads
    dense = np.zeros((n, k))
    dense[np.arange(n), iso] = rng.uniform(0.05, 1.0, size=n)
    fit = fit_em(sparse.csr_array(dense))
    counts = np.bincount(iso, minlength=k) / n
    assert fit.n_iter == 1
    assert fit.converged
    assert np.max(np.abs(fit.pi - counts)) <= 1e-12
    assert_valid_proportions(fit.pi)


# ---------------------------------------------------------------- C8 all-compatible reads

C8_CASES = [
    (seed, k, n, ratio, seed % 3 == 0)
    for k, n, ratio, seed in itertools.product((2, 3, 4), (20, 200, 2000), (0.5, 2.0), range(3))
]


@pytest.mark.parametrize("seed, k, n, ratio, boundary", C8_CASES)
def test_c8_adding_all_compatible_reads_leaves_estimate_unchanged(seed, k, n, ratio, boundary):
    dense = random_problem((8, seed, k, n), k, n, boundary)
    rng = np.random.default_rng((81, seed, k, n))
    m = int(ratio * n)
    extra = np.repeat(rng.uniform(0.05, 1.0, size=(m, 1)), k, axis=1)
    base = fit_em(sparse.csr_array(dense))
    augmented = fit_em(sparse.csr_array(np.vstack([dense, extra])))
    assert base.converged and augmented.converged
    assert np.max(np.abs(augmented.pi - base.pi)) <= 1e-8
    assert_valid_proportions(augmented.pi)


@pytest.mark.parametrize("seed, k, n", [(0, 2, 1), (1, 2, 50), (2, 3, 50), (3, 4, 50), (4, 3, 999)])
def test_c8_only_all_compatible_reads_return_uniform_at_iteration_zero(seed, k, n):
    rng = np.random.default_rng((82, seed))
    dense = np.repeat(rng.uniform(0.05, 1.0, size=(n, 1)), k, axis=1)
    fit = fit_em(sparse.csr_array(dense))
    assert fit.n_iter == 0
    assert fit.residual == 0.0
    assert np.array_equal(fit.pi, np.full(k, 1.0 / k))
    assert fit.converged


# ---------------------------------------------------------------- fit contract

def test_max_iter_is_reported_as_not_converged():
    dense = random_problem((99, 0), 3, 200, False)
    fit = fit_em(sparse.csr_array(dense), max_iter=2)
    assert fit.n_iter == 2
    assert not fit.converged
    assert fit.residual >= 1e-8
    assert len(fit.loglik_trace) == 3
    assert fit.residual == optimality_residual(sparse.csr_array(dense), fit.pi)


def test_keep_trace_false_keeps_only_the_final_loglik():
    dense = random_problem((99, 1), 3, 200, False)
    full = fit_em(sparse.csr_array(dense), max_iter=50)
    short = fit_em(sparse.csr_array(dense), max_iter=50, keep_trace=False)
    assert short.loglik_trace.shape == (1,)
    assert short.loglik_trace[0] == full.loglik_trace[-1]
    assert np.array_equal(short.pi, full.pi)
    assert (short.n_iter, short.residual, short.converged) == (
        full.n_iter, full.residual, full.converged)


def test_zero_reads_raise():
    with pytest.raises(ValueError, match="zero reads"):
        fit_em(sparse.csr_array((0, 3)))
