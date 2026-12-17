"""Isoform switch labels between consecutive sampled times (ROADMAP D2).

A pair (k, l) switches between times t_i and t_{i+1} when the sign of π_k − π_l changes and
|π_k − π_l| ≥ δ at both times. The comparison is exact (no float slack): a gap that should
equal δ but rounds below it is not a switch, so hand-made cases use binary-exact values.
The M5 switch metric, "pairwise isoform rank reversal", scores methods against these labels; the
D2 rule itself is unchanged.
"""

import numpy as np


def _pairwise_differences(pi: np.ndarray) -> np.ndarray:
    """d[t, k, l] = π_k(t) − π_l(t) for a T×K trajectory."""
    pi = np.asarray(pi, dtype=np.float64)
    if pi.ndim != 2 or pi.shape[0] < 1 or pi.shape[1] < 2:
        raise ValueError(f"pi must be T×K with T ≥ 1 and K ≥ 2, got shape {pi.shape}")
    if not np.all(np.isfinite(pi)):
        raise ValueError("pi contains non-finite values")
    return pi[:, :, None] - pi[:, None, :]


def _check_delta(delta: float) -> None:
    if not (np.isfinite(delta) and delta > 0):
        raise ValueError(f"delta must be finite and > 0, got {delta}")


def sign_changes(pi: np.ndarray) -> np.ndarray:
    """Sign changes of π_k − π_l between consecutive times, regardless of gap size.

    A zero difference has no sign, so reaching exactly 0 is not a sign change.

    Returns:
        Boolean array of shape (T−1, K, K), symmetric in (k, l), False on the diagonal.
    """
    d = _pairwise_differences(pi)
    return d[:-1] * d[1:] < 0


def switch_labels(pi: np.ndarray, delta: float) -> np.ndarray:
    """D2 switch labels between consecutive sampled times.

    Args:
        pi: T×K proportions at the sampled times, in time order.
        delta: Switch threshold δ > 0.

    Returns:
        Boolean array of shape (T−1, K, K), symmetric in (k, l); entry [i, k, l] is True when
        (k, l) switches between times i and i+1.
    """
    _check_delta(delta)
    d = _pairwise_differences(pi)
    clears = np.abs(d) >= delta
    return (d[:-1] * d[1:] < 0) & clears[:-1] & clears[1:]


def count_switches(pi: np.ndarray, delta: float) -> int:
    """Number of (interval, unordered pair) switches."""
    return int(np.sum(np.triu(switch_labels(pi, delta), k=1)))


def min_pairwise_gap(pi: np.ndarray) -> float:
    """Smallest |π_k − π_l| over all sampled times and pairs k < l."""
    d = _pairwise_differences(pi)
    k = d.shape[1]
    upper = np.triu_indices(k, k=1)
    return float(np.min(np.abs(d[:, upper[0], upper[1]])))


def replicate_average(pi: np.ndarray, time_index: np.ndarray, has_reads: np.ndarray,
                      fallback: np.ndarray) -> np.ndarray:
    """Replicate-averaged estimate π̄_t over the samples at time t that have reads.

    Samples without reads are ignored (their rows may be NaN). A time where no sample has reads takes
    `fallback[t]`: for a joint model its trajectory point softmax([z(t), 0]), for per-sample EM 1/K.

    Args:
        pi: S×K per-sample estimates.
        time_index: Length-S time index of each sample, in 0..T−1.
        has_reads: Length-S booleans, N_s > 0.
        fallback: T×K proportions for times without reads; T is taken from its first dimension.

    Returns:
        T×K replicate averages.

    Raises:
        ValueError: shapes do not match, a time index is out of range, or a used value is not finite.
    """
    pi = np.asarray(pi, dtype=np.float64)
    fallback = np.asarray(fallback, dtype=np.float64)
    time_index = np.asarray(time_index)
    has_reads = np.asarray(has_reads, dtype=bool)
    if pi.ndim != 2 or time_index.shape != (pi.shape[0],) or has_reads.shape != (pi.shape[0],):
        raise ValueError(f"pi must be S×K with length-S time_index and has_reads, got {pi.shape}, "
                         f"{time_index.shape}, {has_reads.shape}")
    if fallback.ndim != 2 or fallback.shape[1] != pi.shape[1]:
        raise ValueError(f"fallback must be T×K with K = {pi.shape[1]}, got {fallback.shape}")
    if np.any(time_index < 0) or np.any(time_index >= fallback.shape[0]):
        raise ValueError("time_index out of range for the fallback's T")
    out = fallback.copy()
    for t in range(fallback.shape[0]):
        rows = pi[(time_index == t) & has_reads]
        if rows.shape[0] > 0:
            out[t] = rows.mean(axis=0)
    if not np.all(np.isfinite(out)):
        raise ValueError("replicate average contains non-finite values")
    return out


def window_times(labels: np.ndarray) -> np.ndarray:
    """Times inside a switch window: the two endpoint times of every interval labeled for any pair.

    Args:
        labels: Boolean (T−1)×K×K interval labels (`switch_labels` or `sign_changes`).

    Returns:
        Boolean mask of length T.
    """
    labels = np.asarray(labels, dtype=bool)
    if labels.ndim != 3 or labels.shape[1] != labels.shape[2]:
        raise ValueError(f"labels must be (T−1)×K×K, got shape {labels.shape}")
    interval = labels.any(axis=(1, 2))
    mask = np.zeros(labels.shape[0] + 1, dtype=bool)
    mask[:-1] |= interval
    mask[1:] |= interval
    return mask


def switch_confusion(predicted: np.ndarray, true: np.ndarray) -> tuple[int, int, int]:
    """TP, FP and FN over intervals and unordered pairs k < l (each symmetric label counted once).

    Raises:
        ValueError: the two label arrays differ in shape or are not (T−1)×K×K.
    """
    predicted, true = np.asarray(predicted, dtype=bool), np.asarray(true, dtype=bool)
    if predicted.shape != true.shape or predicted.ndim != 3 or predicted.shape[1] != predicted.shape[2]:
        raise ValueError(f"labels must be (T−1)×K×K of equal shape, got {predicted.shape} and {true.shape}")
    upper = np.triu(np.ones(predicted.shape[1:], dtype=bool), k=1)
    p, t = predicted & upper, true & upper
    return int(np.sum(p & t)), int(np.sum(p & ~t)), int(np.sum(~p & t))


def precision_recall(tp: int, fp: int, fn: int) -> tuple[float | None, float | None]:
    """Precision TP/(TP+FP) and recall TP/(TP+FN); None where the denominator is 0 (no 0/0 convention)."""
    precision = tp / (tp + fp) if tp + fp > 0 else None
    recall = tp / (tp + fn) if tp + fn > 0 else None
    return precision, recall
