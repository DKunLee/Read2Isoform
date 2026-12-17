"""Independent-EM baseline error on simulated datasets (M1 baseline plots; G7, G21).

Error unit: for one (gene, sample) with reads, AE = mean_k |π̂_k − π_s,k| against the
per-sample truth π_s (G7). A condition's MAE is the mean AE over identifiable (gene, sample)
pairs. Unidentifiable genes (G21) are excluded from that MAE and reported separately.
Samples with zero reads have no estimate; they are counted, not filled in.
"""

import time
from dataclasses import dataclass, replace

import numpy as np

from read2iso.em import fit_em
from read2iso.likelihoods import ReadLikelihoods
from read2iso.simulate import SimConfig, simulate

# Baseline EM cap (task 08, M5-4). The M1 checks keep `em.DEFAULT_MAX_ITER`.
BASELINE_MAX_ITER = 10_000_000


@dataclass(frozen=True)
class ConditionResult:
    """EM baseline outcome for one simulated dataset.

    `fit_rows` holds one dict per fit with a sample that has reads: gene, sample, family, K,
    identifiability, converged flag, n_iter, residual and AE (against π_s).
    """

    mae_identifiable: float
    n_identifiable: int
    mae_unidentifiable: float  # NaN when the dataset has no unidentifiable gene with reads
    n_unidentifiable: int
    n_zero_read: int
    n_fits: int
    n_nonconverged: int
    em_seconds: float
    fit_rows: tuple[dict, ...] = ()


def _absolute_error(rec: ReadLikelihoods, pi_hat: np.ndarray, truth: dict, g_index: dict,
                    s_index: dict) -> float:
    """AE = mean_k |π̂_k − π_s,k| for one (gene, sample) record."""
    g = g_index[rec.gene_id]
    pi_s = truth["pi_sample"][g, s_index[rec.sample_id], : rec.n_isoforms]
    return float(np.mean(np.abs(pi_hat - pi_s)))


def condition_errors(records: list[ReadLikelihoods], truth: dict,
                     estimates: list[np.ndarray | None]) -> dict:
    """Split absolute errors into identifiable and unidentifiable groups.

    Args:
        records: Likelihood records.
        truth: Simulator truth with `gene_id`, `sample_id`, `pi_sample`, `unidentifiable`.
        estimates: π̂ per record, or None where the record has no reads.

    Returns:
        mae/n for each group and the count of records without an estimate.
    """
    g_index = {str(g): i for i, g in enumerate(truth["gene_id"])}
    s_index = {str(s): i for i, s in enumerate(truth["sample_id"])}
    groups: dict[bool, list[float]] = {False: [], True: []}
    n_missing = 0
    for rec, pi_hat in zip(records, estimates, strict=True):
        if pi_hat is None:
            n_missing += 1
            continue
        g = g_index[rec.gene_id]
        groups[bool(truth["unidentifiable"][g])].append(
            _absolute_error(rec, pi_hat, truth, g_index, s_index))

    def mean_or_nan(values):
        return float(np.mean(values)) if values else float("nan")

    return {
        "mae_identifiable": mean_or_nan(groups[False]),
        "n_identifiable": len(groups[False]),
        "mae_unidentifiable": mean_or_nan(groups[True]),
        "n_unidentifiable": len(groups[True]),
        "n_zero_read": n_missing,
    }


def evaluate_condition(cfg: SimConfig, seed: int) -> ConditionResult:
    """Simulate one dataset and score per-sample EM on it, with the baseline cap."""
    records, _, truth = simulate(cfg, seed)
    g_index = {str(g): i for i, g in enumerate(truth["gene_id"])}
    s_index = {str(s): i for i, s in enumerate(truth["sample_id"])}
    estimates: list[np.ndarray | None] = []
    fit_rows: list[dict] = []
    n_fits = n_nonconverged = 0
    start = time.perf_counter()
    for rec in records:
        if rec.n_reads == 0:
            estimates.append(None)
            continue
        fit = fit_em(rec.a, max_iter=BASELINE_MAX_ITER, keep_trace=False)
        n_fits += 1
        n_nonconverged += not fit.converged
        estimates.append(fit.pi)
        g = g_index[rec.gene_id]
        fit_rows.append({
            "gene_id": rec.gene_id,
            "sample_id": rec.sample_id,
            "family": str(truth["family"][g]),
            "n_isoforms": rec.n_isoforms,
            "identifiable": not bool(truth["unidentifiable"][g]),
            "n_reads": rec.n_reads,
            "converged": fit.converged,
            "n_iter": fit.n_iter,
            "residual": fit.residual,
            "ae": _absolute_error(rec, fit.pi, truth, g_index, s_index),
        })
    em_seconds = time.perf_counter() - start
    return ConditionResult(**condition_errors(records, truth, estimates), n_fits=n_fits,
                           n_nonconverged=n_nonconverged, em_seconds=em_seconds,
                           fit_rows=tuple(fit_rows))


def sweep_grid(cfg: SimConfig, depths: list[float], ambiguities: list[float],
               seeds: list[int]) -> tuple[list[dict], list[dict]]:
    """Every (ambiguity, depth, seed) combination around the base config.

    Returns:
        One condition row per combination, and one fit row per fit (with its condition keys).
    """
    rows, fit_rows = [], []
    for alpha in ambiguities:
        for depth in depths:
            for seed in seeds:
                res = evaluate_condition(replace(cfg, ambiguity=alpha, depth=depth), seed)
                key = {"ambiguity": alpha, "depth": depth, "seed": seed}
                rows.append({**key, **{k: v for k, v in vars(res).items() if k != "fit_rows"}})
                fit_rows += [{**key, **row} for row in res.fit_rows]
    return rows, fit_rows


def parse_seeds(text: str) -> list[int]:
    """'0-4' → [0, 1, 2, 3, 4]; '0,2,5' → [0, 2, 5]; ranges and lists can be mixed."""
    seeds: list[int] = []
    for part in text.split(","):
        lo, sep, hi = part.strip().partition("-")
        if sep:
            if int(hi) < int(lo):
                raise ValueError(f"empty seed range {part!r}")
            seeds += list(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(lo))
    if len(set(seeds)) != len(seeds):
        raise ValueError(f"duplicate seeds in {text!r}")
    return seeds
