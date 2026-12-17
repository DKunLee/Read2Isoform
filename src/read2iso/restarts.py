"""Multi-start joint fits for M5 (ROADMAP D11; M5-1, M5-2 in .harness/plans/roadmap/_feature.md).

One gene gets five starts, in this order: zero (z = 0), EM-informed (the per-time mean of the log-ratio
contrasts of the per-sample EM estimates, with π̂ floored at 1e-4), and three seeded random logits
(SD 0.2). Every start is fitted with the same settings. The finite fit with the lowest F_norm is
selected. Failed starts (a non-finite final point) are counted and kept in the record, never dropped.
At λ = 0 the EM optimality residual at the joint π is reported as an audit only, never as a gate.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from read2iso.joint import JointResult, PackedGene, fit_joint
from read2iso.temporal import TemporalModel

EM_FLOOR = 1e-4
RANDOM_SD = 0.2
N_RANDOM = 3


@dataclass(frozen=True)
class MultiStartResult:
    """Outcome of all starts for one gene.

    Attributes:
        best: The selected fit (lowest finite F_norm), or None when every start failed.
        selected: Name of the selected start, or None.
        starts: Every start's name and fit, in the order given, failures included.
        n_starts: Number of starts.
        n_failed: Starts whose final point is not finite.
        objective_range: max − min of F_norm over the finite starts (NaN with fewer than 1).
        max_abs_dpi: max over finite starts of max_sk |π_start − π_best| (NaN when none is finite).
        audit_em_residual: At λ = 0 only: max over samples with reads of the EM optimality residual
            at the selected π (audit, not a gate). None for λ > 0 or when no start is finite.
    """

    best: JointResult | None
    selected: str | None
    starts: tuple[tuple[str, JointResult], ...]
    n_starts: int
    n_failed: int
    objective_range: float
    max_abs_dpi: float
    audit_em_residual: float | None


def em_informed_logits(packed: PackedGene, em_pi: np.ndarray) -> np.ndarray:
    """Per-time mean of log(max(π̂_EM, 1e-4)) contrasts against isoform K, shape (T, K−1).

    `em_pi` is the per-sample EM estimate, shape (S, K); rows of zero-read samples are ignored. A
    time with no sample that has reads gets zero logits.
    """
    logpi = np.log(np.maximum(np.asarray(em_pi, dtype=np.float64), EM_FLOOR))
    contrast = logpi[:, :-1] - logpi[:, -1:]
    out = np.zeros((packed.times.size, packed.n_isoforms - 1))
    for t in range(packed.times.size):
        use = (packed.time_index == t) & (packed.n_reads > 0)
        if use.any():
            out[t] = contrast[use].mean(axis=0)
    return out


def random_logits(key: Sequence[int], n_times: int, n_isoforms: int) -> np.ndarray:
    """Normal logits with SD 0.2, shape (T, K−1), from a seeded stream named by `key`."""
    rng = np.random.default_rng(list(key))
    return rng.normal(0.0, RANDOM_SD, size=(n_times, n_isoforms - 1))


def default_starts(packed: PackedGene, em_pi: np.ndarray, seed: Sequence[int] | int,
                   n_random: int = N_RANDOM) -> list[tuple[str, np.ndarray | None]]:
    """The M5 start list: zero, EM-informed, then `n_random` seeded random starts.

    Args:
        packed: The gene.
        em_pi: Per-sample EM estimates, shape (S, K).
        seed: Seed key for this gene, e.g. `[base_seed, gene_index]`. Random start i uses the key
            `[*seed, i]`, so each gene and start has its own stream.
        n_random: Number of random starts.

    Returns:
        (name, target logits or None) per start. None means the model's own initial state (zero).
    """
    key = [int(s) for s in np.atleast_1d(seed)]
    starts: list[tuple[str, np.ndarray | None]] = [
        ("zero", None),
        ("em", em_informed_logits(packed, em_pi)),
    ]
    for i in range(1, n_random + 1):
        starts.append((f"random{i}", random_logits([*key, i], packed.times.size, packed.n_isoforms)))
    return starts


def em_residual_at(packed: PackedGene, pi: np.ndarray) -> float:
    """Max over samples with reads of the EM optimality residual r(π_s), with π the joint fit.

    Uses the per-read normalized likelihoods. Scaling each read's row by a constant does not
    change g_k, so the normalization is harmless here.
    """
    a = np.exp(packed.log_a.numpy())
    read_sample = packed.read_sample.numpy()
    worst = 0.0
    for s in range(pi.shape[0]):
        if packed.n_reads[s] == 0:
            continue
        rows = a[read_sample == s]
        mix = rows @ pi[s]
        g = (rows / mix[:, None]).sum(axis=0) / rows.shape[0]
        excess = g - 1.0
        worst = max(worst, float(np.max(np.abs(pi[s] * excess))), float(np.max(np.maximum(excess, 0.0))))
    return worst


def fit_multistart(packed: PackedGene, make_model: Callable[[], TemporalModel], lam: float,
                   starts: Sequence[tuple[str, np.ndarray | None]], **lbfgs) -> MultiStartResult:
    """Fit every start with the same settings and select the finite fit with the lowest F_norm.

    Args:
        packed: The gene, from `pack_gene`.
        make_model: Builds a fresh temporal model for each start (`fit_joint` fits it in place).
        lam: Deviation penalty strength λ ≥ 0.
        starts: (name, target logits or None) per start, e.g. from `default_starts`.
        **lbfgs: Overrides passed to `fit_joint`.

    Returns:
        The multi-start record. `best` is None when no start has a finite final point.
    """
    results: list[tuple[str, JointResult]] = []
    for name, target in starts:
        model = make_model()
        if target is not None:
            model.set_logits(target)
        results.append((name, fit_joint(packed, model, lam, **lbfgs)))

    finite = [(name, res) for name, res in results if res.finite]
    n_failed = len(results) - len(finite)
    if not finite:
        return MultiStartResult(None, None, tuple(results), len(results), n_failed,
                                float("nan"), float("nan"), None)
    selected, best = min(finite, key=lambda item: item[1].objective_normalized)
    objectives = [res.objective_normalized for _, res in finite]
    max_abs_dpi = max(float(np.max(np.abs(res.pi - best.pi))) for _, res in finite)
    audit = em_residual_at(packed, best.pi) if lam == 0 else None
    return MultiStartResult(best, selected, tuple(results), len(results), n_failed,
                            float(max(objectives) - min(objectives)), max_abs_dpi, audit)
