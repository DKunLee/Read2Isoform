"""Public interface stub for `read2iso.stage4.population_decoder` (`M17-T3`, `D038`/`D045`/`D048`).

Implements the exact abundance-space mean-preserving nonnegative single-cell population decoder (`E[x_n(t)] = mu(t)`
to `< 1e-12` in CPU `float64`), explicitly rejecting logit-space recentering (which violates mean conservation via
Jensen's inequality `E[softmax(z)] != softmax(E[z])`), plus an analytical control-covariance copula baseline and
`Longcell` (`Jurkat` `5,688` + `2,846` cells) single-cell distribution validation:

  Given nonnegative bulk abundance `mu >= 0` (`[K]`) and latent zero-mean log-factors `u_n ~ N(0, Sigma_ctrl)`:
    w_{n,k} = exp(clip(u_{n,k}, -C, C)) > 0
    Z_k     = (1 / N) * sum_{n=1}^N w_{n,k} > 0
    x_{n,k} = mu_k * (w_{n,k} / Z_k) >= 0

  Guaranteed invariants:
    1. Strict nonnegativity: `x_{n,k} >= 0` for all `n, k`.
    2. Exact empirical abundance-space mean conservation: `(1 / N) * sum_n x_{n,k} == mu_k` to `< 1e-12`.
    3. Isoform permutation equivariance in CPU `float64`.

Notes on `Longcell` TSV format (`data/m12_ingest/processed/longcell/extracted/Jurkat*_iso_sig_long.tsv`):
  - Header has 5 tab-separated fields: `cell`, `gene`, `isoform`, `exprs`, `transsymbol`.
  - Data rows written by R `write.table` carry 6 tab-separated fields (leading row-index column before `cell`);
    `load_longcell_gene_matrices` supports both standard 5-column and R-indexed 6-column TSVs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

POPULATION_MEAN_TOL: float
LONGCELL_MIN_CELLS: int


@dataclass(frozen=True)
class PopulationDecoderConfig:
    """Configuration for exact abundance-space mean-preserving nonnegative single-cell decoding."""

    clip_log_factor: float = ...
    min_dispersion: float = ...
    ridge_cov: float = ...
    seed: int = ...


@dataclass(frozen=True)
class ControlCovarianceParams:
    """Control-only single-cell log-dispersion covariance and zero-inflation parameters for one gene."""

    gene_id: str
    isoform_ids: tuple[str, ...]
    n_ctrl_cells: int
    log_cov: np.ndarray
    zero_inflation: np.ndarray


@dataclass(frozen=True)
class PopulationDecodeResult:
    """Decoded single-cell abundance and isoform-fraction ensemble for one gene."""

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
    """`Longcell` single-cell distributional fidelity vs. analytical control-covariance copula baseline."""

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


def fit_control_covariance(
    gene_id: str,
    isoform_ids: Sequence[str],
    ctrl_cell_counts: np.ndarray,
    cfg: PopulationDecoderConfig | None = None,
) -> ControlCovarianceParams:
    """Estimate symmetric positive-definite control log-abundance covariance from `(N_cells, K)` nonnegative counts.

    Raises `ValueError` if `ctrl_cell_counts` is not 2D, has `< 2` cells, has negative/non-finite entries,
    or `len(isoform_ids) != ctrl_cell_counts.shape[1]`.
    """
    ...


def decode_mean_preserving_population(
    bulk_mean: np.ndarray,
    cov_params: ControlCovarianceParams,
    *,
    n_cells: int,
    cfg: PopulationDecoderConfig | None = None,
    seed: int | None = None,
) -> PopulationDecodeResult:
    """Decode `n_cells` nonnegative single-cell profiles whose empirical mean equals `bulk_mean` to `< 1e-12`.

    Raises `ValueError` if `n_cells < 2`, `bulk_mean` contains negative/non-finite entries, or shape mismatches
    `cov_params.log_cov`.
    """
    ...


def decode_control_covariance_copula(
    bulk_mean: np.ndarray,
    cov_params: ControlCovarianceParams,
    *,
    n_cells: int,
    seed: int | None = None,
) -> PopulationDecodeResult:
    """Analytical control-covariance Gaussian copula baseline for head-to-head single-cell benchmarking."""
    ...


def compute_energy_distance(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
) -> float:
    """Compute non-negative two-sample Energy Distance (`E-distance`) between `(N, K)` and `(M, K)` ensembles."""
    ...


def compute_isoform_wasserstein_1(
    psi_a: np.ndarray,
    psi_b: np.ndarray,
) -> float:
    """Compute mean 1D Wasserstein-1 distance across isoforms between two `(N, K)` and `(M, K)` simplex ensembles."""
    ...


def measure_logit_recentering_jensen_bias(
    bulk_psi: np.ndarray,
    log_cov: np.ndarray,
    *,
    n_cells: int = ...,
    seed: int = ...,
) -> float:
    """Measure Jensen's inequality mean bias `||E[softmax(log(bulk_psi) + u)] - bulk_psi||_inf` of logit recentering."""
    ...


def load_longcell_gene_matrices(
    tsv_path: str | Path,
    *,
    min_cells: int = ...,
) -> dict[str, tuple[tuple[str, ...], np.ndarray]]:
    """Load per-gene `(isoform_ids, cell_by_isoform_counts)` matrices from a `Longcell` long-format TSV."""
    ...


def evaluate_longcell_population_decoder(
    ctrl_matrices: Mapping[str, tuple[tuple[str, ...], np.ndarray]],
    target_matrices: Mapping[str, tuple[tuple[str, ...], np.ndarray]],
    *,
    cohort_name: str = ...,
    cfg: PopulationDecoderConfig | None = None,
) -> SingleCellEvalMetrics:
    """Benchmark exact abundance-space mean-preserving decoding vs. analytical control-covariance copula on `Longcell`."""
    ...
