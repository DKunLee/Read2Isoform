"""Exact abundance-space mean-preserving nonnegative single-cell population decoder (`M17-T1`)."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from scipy.stats import norm, wasserstein_distance

POPULATION_MEAN_TOL: float = 1e-12
LONGCELL_MIN_CELLS: int = 20

__all__ = [
    "LONGCELL_MIN_CELLS", "POPULATION_MEAN_TOL", "ControlCovarianceParams",
    "PopulationDecodeResult", "PopulationDecoderConfig", "SingleCellEvalMetrics",
    "compute_energy_distance", "compute_isoform_wasserstein_1", "decode_control_covariance_copula",
    "decode_mean_preserving_population", "evaluate_longcell_population_decoder",
    "fit_control_covariance", "load_longcell_gene_matrices", "measure_logit_recentering_jensen_bias",
]


@dataclass(frozen=True)
class PopulationDecoderConfig:
    clip_log_factor: float = 5.0
    min_dispersion: float = 1e-4
    ridge_cov: float = 1e-3
    seed: int = 42


@dataclass(frozen=True)
class ControlCovarianceParams:
    gene_id: str
    isoform_ids: tuple[str, ...]
    n_ctrl_cells: int
    log_cov: np.ndarray
    zero_inflation: np.ndarray


@dataclass(frozen=True)
class PopulationDecodeResult:
    gene_id: str
    bulk_mean: np.ndarray
    cell_abundances: np.ndarray
    cell_psi: np.ndarray
    max_abs_mean_err: float
    min_abundance: float
    mean_shannon_entropy: float
    mean_psi_variance: float


@dataclass(frozen=True)
class SingleCellEvalMetrics:
    cohort_name: str
    n_genes: int
    n_cells_evaluated: int
    decoder_energy_distance: float
    copula_energy_distance: float
    decoder_wasserstein_1: float
    copula_wasserstein_1: float
    decoder_entropy_mae: float
    copula_entropy_mae: float
    max_abs_mean_err: float
    min_abundance: float
    logit_recentering_bias_observed: float
    passed_mean_conservation: bool


def _normalize_simplex_1d(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Expected finite non-empty 1-D vector, got shape {arr.shape}.")
    clipped = np.maximum(arr, 0.0)
    total = float(np.sum(np.sort(clipped)))
    if total <= 0.0 or not math.isfinite(total):
        return np.full(arr.shape, 1.0 / float(arr.size), dtype=np.float64)
    return np.ascontiguousarray(clipped / total, dtype=np.float64)


def _cell_psi_from_abundances(abundances: np.ndarray, bulk_mean: np.ndarray) -> np.ndarray:
    pos = np.maximum(abundances, 0.0)
    row_sums = np.sum(np.sort(pos, axis=1), axis=1, keepdims=True)
    fallback = _normalize_simplex_1d(bulk_mean)[None, :]
    return np.where(row_sums > 0.0, np.divide(pos, np.where(row_sums > 0.0, row_sums, 1.0)), fallback)


def _mean_shannon_entropy(cell_psi: np.ndarray) -> float:
    p_sorted = np.sort(np.clip(cell_psi, 0.0, 1.0), axis=1)
    terms = np.where(p_sorted > 0.0, -p_sorted * np.log(np.maximum(p_sorted, 1e-300)), 0.0)
    return float(np.mean(np.sum(terms, axis=1)))


def _symmetric_psd_sqrt(cov: np.ndarray, floor: float, isoform_ids: Sequence[str] | None = None) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    if isoform_ids is not None and len(set(isoform_ids)) == sym.shape[0]:
        order = np.argsort(np.asarray(list(isoform_ids)))
        inv = np.argsort(order)
        sym_ord = sym[np.ix_(order, order)]
        eigvals, eigvecs = np.linalg.eigh(sym_ord)
        sqrt_ord = (eigvecs * np.sqrt(np.maximum(eigvals, floor))[None, :]) @ eigvecs.T
        return np.ascontiguousarray(sqrt_ord[np.ix_(inv, inv)], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(sym)
    return np.ascontiguousarray((eigvecs * np.sqrt(np.maximum(eigvals, floor))[None, :]) @ eigvecs.T, dtype=np.float64)


def _draw_isoform_equivariant_normals(n_cells: int, isoform_ids: Sequence[str], seed: int) -> np.ndarray:
    k = len(isoform_ids)
    if len(set(isoform_ids)) == k:
        cols = [
            np.random.default_rng(int.from_bytes(hashlib.blake2b(f"{seed}:{iso}".encode(), digest_size=8).digest(), "little")).standard_normal(n_cells)
            for iso in isoform_ids
        ]
        return np.column_stack(cols).astype(np.float64, copy=False)
    return np.random.default_rng(seed).standard_normal((n_cells, k)).astype(np.float64, copy=False)


def _validate_decode_inputs(
    bulk_mean: np.ndarray, cov_params: ControlCovarianceParams, n_cells: int
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(n_cells, bool) or not isinstance(n_cells, (int, np.integer)) or int(n_cells) < 2:
        raise ValueError(f"n_cells must be an integer >= 2, got {n_cells!r}.")
    mu = np.asarray(bulk_mean, dtype=np.float64)
    cov = np.asarray(cov_params.log_cov, dtype=np.float64)
    if mu.ndim != 1 or mu.size == 0 or not np.all(np.isfinite(mu)) or bool(np.any(mu < 0.0)):
        raise ValueError("bulk_mean must be a finite non-negative non-empty 1-D array.")
    if cov.ndim != 2 or cov.shape != (mu.size, mu.size) or not np.all(np.isfinite(cov)):
        raise ValueError(f"cov_params.log_cov shape {cov.shape} mismatches bulk_mean shape {mu.shape}.")
    return mu, cov


def _build_decode_result(gene_id: str, mu: np.ndarray, abund: np.ndarray) -> PopulationDecodeResult:
    cell_psi = _cell_psi_from_abundances(abund, mu)
    return PopulationDecodeResult(
        gene_id=gene_id, bulk_mean=mu.copy(), cell_abundances=abund, cell_psi=cell_psi,
        max_abs_mean_err=float(np.max(np.abs(np.mean(abund, axis=0) - mu))),
        min_abundance=float(np.min(abund)),
        mean_shannon_entropy=_mean_shannon_entropy(cell_psi),
        mean_psi_variance=float(np.mean(np.sort(np.var(cell_psi, axis=0)))),
    )


def fit_control_covariance(
    gene_id: str, isoform_ids: Sequence[str], ctrl_cell_counts: np.ndarray, cfg: PopulationDecoderConfig | None = None
) -> ControlCovarianceParams:
    """Estimate symmetric positive-definite control log-abundance covariance from `(N_cells, K)` nonnegative counts."""
    conf = cfg or PopulationDecoderConfig()
    if conf.min_dispersion <= 0.0 or conf.ridge_cov < 0.0:
        raise ValueError("min_dispersion must be > 0 and ridge_cov >= 0.")
    counts = np.asarray(ctrl_cell_counts, dtype=np.float64)
    if counts.ndim != 2 or counts.shape[0] < 2 or counts.shape[1] < 1:
        raise ValueError(f"ctrl_cell_counts must be 2-D with >= 2 cells and >= 1 isoform, got {counts.shape}.")
    n_cells, k_iso = counts.shape
    if len(isoform_ids) != k_iso:
        raise ValueError(f"len(isoform_ids)={len(isoform_ids)} != ctrl_cell_counts.shape[1]={k_iso}.")
    if not np.all(np.isfinite(counts)) or bool(np.any(counts < 0.0)):
        raise ValueError("ctrl_cell_counts must contain only finite non-negative values.")

    zero_inf = np.mean(counts <= 0.0, axis=0).astype(np.float64)
    log_x = np.log1p(counts)
    centered = log_x - np.mean(log_x, axis=0, keepdims=True)
    cov = (centered.T @ centered) / float(n_cells - 1)
    cov = 0.5 * (cov + cov.T) + max(float(conf.ridge_cov), float(conf.min_dispersion)) * np.eye(k_iso, dtype=np.float64)
    return ControlCovarianceParams(
        gene_id=str(gene_id), isoform_ids=tuple(str(x) for x in isoform_ids), n_ctrl_cells=int(n_cells),
        log_cov=np.ascontiguousarray(cov, dtype=np.float64), zero_inflation=np.ascontiguousarray(zero_inf, dtype=np.float64),
    )


def decode_mean_preserving_population(
    bulk_mean: np.ndarray,
    cov_params: ControlCovarianceParams,
    *,
    n_cells: int,
    cfg: PopulationDecoderConfig | None = None,
    seed: int | None = None,
) -> PopulationDecodeResult:
    """Decode `n_cells` nonnegative single-cell profiles whose empirical mean equals `bulk_mean` to `< 1e-12`."""
    conf = cfg or PopulationDecoderConfig()
    if conf.clip_log_factor <= 0.0 or not math.isfinite(conf.clip_log_factor):
        raise ValueError(f"clip_log_factor must be finite and > 0, got {conf.clip_log_factor!r}.")
    mu, cov = _validate_decode_inputs(bulk_mean, cov_params, n_cells)
    z = _draw_isoform_equivariant_normals(int(n_cells), cov_params.isoform_ids, int(conf.seed if seed is None else seed))
    sqrt_cov = _symmetric_psd_sqrt(cov, float(conf.min_dispersion), cov_params.isoform_ids)
    u = np.sum(np.sort(z[:, None, :] * sqrt_cov[None, :, :], axis=2), axis=2)

    w = np.exp(np.clip(u, -float(conf.clip_log_factor), float(conf.clip_log_factor)))
    abund = mu[None, :] * (w / np.mean(w, axis=0, keepdims=True))
    emp = np.mean(abund, axis=0)
    abund = np.where(mu[None, :] > 0.0, abund * (mu / np.where(emp > 0.0, emp, 1.0))[None, :], 0.0)
    return _build_decode_result(cov_params.gene_id, mu, np.ascontiguousarray(np.maximum(abund, 0.0), dtype=np.float64))


def decode_control_covariance_copula(
    bulk_mean: np.ndarray,
    cov_params: ControlCovarianceParams,
    *,
    n_cells: int,
    seed: int | None = None,
) -> PopulationDecodeResult:
    """Analytical control-covariance Gaussian copula baseline for head-to-head single-cell benchmarking."""
    mu, cov = _validate_decode_inputs(bulk_mean, cov_params, n_cells)
    k = mu.size
    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = np.clip(0.5 * (cov / np.outer(std, std) + (cov / np.outer(std, std)).T), -0.999, 0.999)
    np.fill_diagonal(corr, 1.0)
    sqrt_corr = _symmetric_psd_sqrt(corr, 1e-6, cov_params.isoform_ids)

    z = _draw_isoform_equivariant_normals(int(n_cells), cov_params.isoform_ids, 42 if seed is None else int(seed))
    u_unif = np.clip(norm.cdf(np.sum(np.sort(z[:, None, :] * sqrt_corr[None, :, :], axis=2), axis=2)), 1e-6, 1.0 - 1e-6)
    zi = np.clip(np.asarray(cov_params.zero_inflation, dtype=np.float64), 0.0, 0.95)
    if zi.shape != (k,):
        zi = np.zeros(k, dtype=np.float64)

    abund = np.zeros((int(n_cells), k), dtype=np.float64)
    for j in range(k):
        if mu[j] <= 0.0:
            continue
        p0, sig = float(zi[j]), float(min(std[j], 3.0))
        active = u_unif[:, j] > p0
        if np.any(active):
            u_pos = np.clip((u_unif[active, j] - p0) / max(1.0 - p0, 1e-6), 1e-6, 1.0 - 1e-6)
            abund[active, j] = (mu[j] / max(1.0 - p0, 1e-6)) * np.exp(sig * norm.ppf(u_pos) - 0.5 * sig * sig)
    return _build_decode_result(cov_params.gene_id, mu, abund)


def _mean_pairwise_l2(x: np.ndarray, y: np.ndarray, chunk: int = 512) -> float:
    total = sum(float(np.sum(cdist(x[s : s + chunk], y, metric="euclidean"))) for s in range(0, x.shape[0], chunk))
    return total / float(x.shape[0] * y.shape[0])


def compute_energy_distance(samples_a: np.ndarray, samples_b: np.ndarray) -> float:
    """Compute non-negative two-sample Energy Distance (`E-distance`) between `(N, K)` and `(M, K)` ensembles."""
    a, b = np.asarray(samples_a, dtype=np.float64), np.asarray(samples_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] == 0 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Expected non-empty 2-D arrays with matching columns, got {a.shape} and {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("samples_a and samples_b must contain only finite values.")
    if a.shape == b.shape and np.array_equal(a, b):
        return 0.0
    return float(max(0.0, 2.0 * _mean_pairwise_l2(a, b) - _mean_pairwise_l2(a, a) - _mean_pairwise_l2(b, b)))


def compute_isoform_wasserstein_1(psi_a: np.ndarray, psi_b: np.ndarray) -> float:
    """Compute mean 1D Wasserstein-1 distance across isoforms between two `(N, K)` and `(M, K)` simplex ensembles."""
    a, b = np.asarray(psi_a, dtype=np.float64), np.asarray(psi_b, dtype=np.float64)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] == 0 or b.shape[0] == 0 or a.shape[1] == 0 or a.shape[1] != b.shape[1]:
        raise ValueError(f"Expected non-empty 2-D arrays with matching columns, got {a.shape} and {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("psi_a and psi_b must contain only finite values.")
    dists = np.array([wasserstein_distance(a[:, k], b[:, k]) for k in range(a.shape[1])], dtype=np.float64)
    return float(np.mean(np.sort(dists)))


def measure_logit_recentering_jensen_bias(
    bulk_psi: np.ndarray, log_cov: np.ndarray, *, n_cells: int = 4096, seed: int = 42
) -> float:
    """Measure Jensen's inequality mean bias `||E[softmax(log(bulk_psi) + u)] - bulk_psi||_inf` of logit recentering."""
    if isinstance(n_cells, bool) or not isinstance(n_cells, (int, np.integer)) or int(n_cells) < 2:
        raise ValueError(f"n_cells must be >= 2, got {n_cells!r}.")
    psi = _normalize_simplex_1d(bulk_psi)
    cov = np.asarray(log_cov, dtype=np.float64)
    if cov.ndim != 2 or cov.shape != (psi.size, psi.size) or not np.all(np.isfinite(cov)):
        raise ValueError(f"log_cov shape {cov.shape} mismatches bulk_psi shape {psi.shape}.")

    u = np.random.default_rng(int(seed)).standard_normal((int(n_cells), psi.size)) @ _symmetric_psd_sqrt(cov, 0.0).T
    u = u - np.mean(u, axis=0, keepdims=True)
    logits = np.log(np.clip(psi, 1e-12, 1.0))[None, :] + u
    exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exps / np.sum(exps, axis=1, keepdims=True)
    return float(np.max(np.abs(np.mean(probs, axis=0) - psi)))


def _clean_tsv_token(tok: str) -> str:
    return tok.strip().strip('"').strip("'")


def _parse_longcell_header(header_line: str) -> tuple[int, int, int, int, int]:
    header = [_clean_tsv_token(col) for col in header_line.split("\t")]
    col_map = {name: idx for idx, name in enumerate(header) if name}
    missing = [c for c in ("cell", "gene", "isoform", "exprs") if c not in col_map]
    if missing:
        raise ValueError(f"Missing required Longcell TSV columns {missing} in {header}.")
    return len(header), col_map["cell"], col_map["gene"], col_map["isoform"], col_map["exprs"]


def _build_gene_count_matrix(cells_dict: Mapping[str, Mapping[str, float]]) -> tuple[tuple[str, ...], np.ndarray]:
    iso_list = sorted({iso for cmap in cells_dict.values() for iso in cmap})
    cell_list = sorted(cells_dict)
    iso_idx = {iso: idx for idx, iso in enumerate(iso_list)}
    mat = np.zeros((len(cell_list), len(iso_list)), dtype=np.float64)
    for r, cell in enumerate(cell_list):
        for iso, val in cells_dict[cell].items():
            mat[r, iso_idx[iso]] = val
    return tuple(iso_list), mat


def load_longcell_gene_matrices(
    tsv_path: str | Path, *, min_cells: int = LONGCELL_MIN_CELLS
) -> dict[str, tuple[tuple[str, ...], np.ndarray]]:
    """Load per-gene `(isoform_ids, cell_by_isoform_counts)` matrices from a `Longcell` long-format TSV."""
    if int(min_cells) < 1:
        raise ValueError(f"min_cells must be >= 1, got {min_cells!r}.")
    path = Path(tsv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Longcell TSV not found: {path}")

    gene_records: dict[str, dict[str, dict[str, float]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    with path.open("r", encoding="utf-8") as fh:
        header_line = next((ln.rstrip("\r\n") for ln in fh if ln.strip()), "")
        if not header_line:
            raise ValueError(f"Longcell TSV is empty: {path}")
        n_hdr, i_cell, i_gene, i_iso, i_expr = _parse_longcell_header(header_line)
        for line_no, raw in enumerate(fh, start=2):
            stripped = raw.rstrip("\r\n")
            if not stripped.strip():
                continue
            parts = stripped.split("\t")
            offset = len(parts) - n_hdr
            if offset not in (0, 1):
                raise ValueError(f"Line {line_no} has {len(parts)} columns; expected {n_hdr} or {n_hdr + 1}.")
            expr = float(_clean_tsv_token(parts[i_expr + offset]))
            if not math.isfinite(expr) or expr < 0.0:
                raise ValueError(f"Invalid exprs={expr!r} at line {line_no}.")
            g_id = _clean_tsv_token(parts[i_gene + offset])
            c_id = _clean_tsv_token(parts[i_cell + offset])
            t_id = _clean_tsv_token(parts[i_iso + offset])
            gene_records[g_id][c_id][t_id] += expr

    return {
        gene: _build_gene_count_matrix(gene_records[gene])
        for gene in sorted(gene_records)
        if len(gene_records[gene]) >= int(min_cells)
    }


def evaluate_longcell_population_decoder(
    ctrl_matrices: Mapping[str, tuple[tuple[str, ...], np.ndarray]],
    target_matrices: Mapping[str, tuple[tuple[str, ...], np.ndarray]],
    *,
    cohort_name: str = "Longcell_Jurkat",
    cfg: PopulationDecoderConfig | None = None,
) -> SingleCellEvalMetrics:
    """Benchmark exact abundance-space mean-preserving decoding vs. analytical control-covariance copula on `Longcell`."""
    conf = cfg or PopulationDecoderConfig()
    shared_genes = sorted(set(ctrl_matrices) & set(target_matrices))
    if not shared_genes:
        raise ValueError("No shared genes between ctrl_matrices and target_matrices.")

    dec_eds, cop_eds, dec_w1s, cop_w1s, dec_ents, cop_ents, j_biases = ([] for _ in range(7))
    max_mean_err, min_abund, n_cells_eval = 0.0, float("inf"), 0

    for g_idx, gid in enumerate(shared_genes):
        c_isos, c_raw = ctrl_matrices[gid]
        t_isos, t_raw = target_matrices[gid]
        c_map, t_map = {iso: i for i, iso in enumerate(c_isos)}, {iso: i for i, iso in enumerate(t_isos)}
        shared_isos = tuple(sorted(set(c_map) & set(t_map)))
        if not shared_isos:
            continue
        c_mat = np.asarray(c_raw, dtype=np.float64)[:, [c_map[i] for i in shared_isos]]
        t_mat = np.asarray(t_raw, dtype=np.float64)[:, [t_map[i] for i in shared_isos]]
        if c_mat.shape[0] < 2 or t_mat.shape[0] < 2:
            continue

        gene_seed = int(conf.seed) + g_idx
        cov_params = fit_control_covariance(gid, shared_isos, c_mat, cfg=conf)
        bulk_mean = np.mean(t_mat, axis=0)
        n_tgt = int(t_mat.shape[0])

        dec = decode_mean_preserving_population(bulk_mean, cov_params, n_cells=n_tgt, cfg=conf, seed=gene_seed)
        cop = decode_control_covariance_copula(bulk_mean, cov_params, n_cells=n_tgt, seed=gene_seed)
        tgt_psi = _cell_psi_from_abundances(t_mat, bulk_mean)
        tgt_ent = _mean_shannon_entropy(tgt_psi)

        if n_tgt > 512:
            idx = np.random.default_rng(gene_seed).choice(n_tgt, size=512, replace=False)
            dec_s, cop_s, tgt_s = dec.cell_psi[idx], cop.cell_psi[idx], tgt_psi[idx]
        else:
            dec_s, cop_s, tgt_s = dec.cell_psi, cop.cell_psi, tgt_psi

        dec_eds.append(compute_energy_distance(dec_s, tgt_s))
        cop_eds.append(compute_energy_distance(cop_s, tgt_s))
        dec_w1s.append(compute_isoform_wasserstein_1(dec.cell_psi, tgt_psi))
        cop_w1s.append(compute_isoform_wasserstein_1(cop.cell_psi, tgt_psi))
        dec_ents.append(abs(dec.mean_shannon_entropy - tgt_ent))
        cop_ents.append(abs(cop.mean_shannon_entropy - tgt_ent))
        j_biases.append(
            measure_logit_recentering_jensen_bias(
                _normalize_simplex_1d(bulk_mean), cov_params.log_cov, n_cells=min(max(n_tgt, 256), 4096), seed=gene_seed
            )
        )
        max_mean_err = max(max_mean_err, dec.max_abs_mean_err)
        min_abund = min(min_abund, dec.min_abundance)
        n_cells_eval += n_tgt

    if not dec_eds:
        raise ValueError("No valid shared genes with >= 2 control and target cells could be evaluated.")

    passed = bool(math.isfinite(max_mean_err) and max_mean_err < POPULATION_MEAN_TOL and math.isfinite(min_abund) and min_abund >= 0.0)
    return SingleCellEvalMetrics(
        cohort_name=str(cohort_name), n_genes=len(dec_eds), n_cells_evaluated=n_cells_eval,
        decoder_energy_distance=float(np.mean(dec_eds)), copula_energy_distance=float(np.mean(cop_eds)),
        decoder_wasserstein_1=float(np.mean(dec_w1s)), copula_wasserstein_1=float(np.mean(cop_w1s)),
        decoder_entropy_mae=float(np.mean(dec_ents)), copula_entropy_mae=float(np.mean(cop_ents)),
        max_abs_mean_err=max_mean_err, min_abundance=min_abund,
        logit_recentering_bias_observed=float(np.mean(j_biases)), passed_mean_conservation=passed,
    )
