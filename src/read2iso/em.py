"""Independent per-sample EM for isoform proportions from per-read likelihoods (ROADMAP D1).

Model: ℓ(π) = Σ_r log Σ_k π_k a_rk over π on the simplex. With
g_k(π) = (1/N) Σ_r a_rk / Σ_j π_j a_rj, the EM update is π_k ← π_k g_k, and the KKT
conditions are g_k = 1 where π_k > 0 and g_k ≤ 1 where π_k = 0. The optimality residual
r = max(max_k |π_k (g_k − 1)|, max_k (g_k − 1)₊) is zero exactly at a KKT point.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

DEFAULT_TOL = 1e-12
DEFAULT_MAX_ITER = 100_000


@dataclass(frozen=True)
class EMResult:
    """Outcome of one EM fit.

    Attributes:
        pi: Estimated proportions, shape (K,), on the simplex.
        loglik_trace: ℓ at the uniform init and after each update, length n_iter + 1. With
            `keep_trace=False` it holds only the final ℓ, length 1.
        residual: Optimality residual at `pi`.
        converged: True only if `residual < tol`. Reaching `max_iter` first gives False.
        n_iter: Number of EM updates performed.
    """

    pi: np.ndarray
    loglik_trace: np.ndarray
    residual: float
    converged: bool
    n_iter: int


def _gradient_terms(a: sparse.csr_array, pi: np.ndarray) -> tuple[float, np.ndarray]:
    """Return ℓ(π) and g(π)."""
    mix = a @ pi
    loglik = float(np.sum(np.log(mix)))
    g = (a.T @ (1.0 / mix)) / a.shape[0]
    return loglik, g


def _residual(pi: np.ndarray, g: np.ndarray) -> float:
    excess = g - 1.0
    return float(max(np.max(np.abs(pi * excess)), np.max(np.maximum(excess, 0.0))))


def _as_csr(a) -> sparse.csr_array:
    if not sparse.issparse(a):
        raise TypeError(f"a must be a scipy sparse matrix or array, got {type(a).__name__}")
    a = sparse.csr_array(a, dtype=np.float64)
    if a.shape[0] == 0:
        raise ValueError("no reads: π is not estimable from zero reads")
    return a


def log_likelihood(a, pi: np.ndarray) -> float:
    """ℓ(π) = Σ_r log Σ_k π_k a_rk."""
    return _gradient_terms(_as_csr(a), np.asarray(pi, dtype=np.float64))[0]


def optimality_residual(a, pi: np.ndarray) -> float:
    """KKT residual r(π) defined in the module docstring."""
    pi = np.asarray(pi, dtype=np.float64)
    _, g = _gradient_terms(_as_csr(a), pi)
    return _residual(pi, g)


def fit_em(a, *, tol: float = DEFAULT_TOL, max_iter: int = DEFAULT_MAX_ITER,
           keep_trace: bool = True) -> EMResult:
    """Fit π by EM from the uniform init, stopping when the residual drops below `tol`.

    Args:
        a: R×K sparse likelihoods a_rk (e.g. `ReadLikelihoods.a`), R ≥ 1.
        tol: Stop when the optimality residual is strictly below this.
        max_iter: Maximum number of EM updates.
        keep_trace: False keeps only the final ℓ in `loglik_trace`, which saves memory for long fits.

    Returns:
        The fit. `converged` is False when `max_iter` updates did not reach `tol`.

    Raises:
        ValueError: `a` has no reads.
    """
    a = _as_csr(a)
    k = a.shape[1]
    pi = np.full(k, 1.0 / k)
    trace = []
    n_iter = 0
    while True:
        loglik, g = _gradient_terms(a, pi)
        if keep_trace:
            trace.append(loglik)
        residual = _residual(pi, g)
        if residual < tol or n_iter == max_iter:
            break
        pi = pi * g
        pi /= pi.sum()
        n_iter += 1
    return EMResult(
        pi=pi,
        loglik_trace=np.array(trace if keep_trace else [loglik]),
        residual=residual,
        converged=residual < tol,
        n_iter=n_iter,
    )
