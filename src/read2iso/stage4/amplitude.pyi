"""Public interface stub for `read2iso.stage4.amplitude` (`M16-T2`, `D037`/`D038`/`D047`/`D048`).

Implements 100% `K562`-treated-free control-only cross-context shift-amplitude calibration:
  `gamma(c, g, r) = clip(gamma_in(f_sym(r)) / (1 + alpha_wiener * d2_ctrl(c, c_ref, g)), gamma_min, gamma_max)`

Rules (non-negotiable):
  - `fit(...)` trains strictly on `ref_context` (`HepG2`) `train` contrasts ONLY (`0` `val` rows,
    `0` `K562` treated rows, `0` `test` rows). Passing any non-`ref_context` record into `fit(...)`
    raises `ValueError`.
  - Every isoform feature extractor `f_sym(r)` sorts isoform vectors first, guaranteeing exact
    site-swap and pair-reversal equivariance (`max_abs_err < 1e-12` in `CPU float64`).
  - Secondary oracle upper bound is strictly separated and tagged `ORACLE_DIAGNOSTIC_ONLY`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

AMPLITUDE_SWAP_TOL: float
ORACLE_DIAGNOSTIC_MARKER: Literal["ORACLE_DIAGNOSTIC_ONLY"]


@dataclass(frozen=True)
class ControlOnlyGeneStats:
    """Control-only basal dispersion, entropy, and coverage statistics for one `(cell_context, gene_id)`."""

    cell_context: str
    gene_id: str
    n_ctrl: int
    entropy: float
    norm_entropy: float
    ctrl_log_var: float
    basal_var: float
    mean_reads: float
    top1_prob: float


@dataclass(frozen=True)
class AmplitudeContrastRecord:
    """One contrast record for cross-context amplitude calibration and evaluation."""

    sample_id: str
    gene_id: str
    perturbation_id: str
    cell_context: str
    regime: str
    ident_weight: float
    anchor_logits: np.ndarray
    delta_eta: np.ndarray
    p_ctrl: np.ndarray
    p_ms: np.ndarray
    p_trt: np.ndarray | None = ...
    p_zo1: np.ndarray | None = ...


@dataclass(frozen=True)
class ControlOnlyAmplitudeConfig:
    """Configuration for strict `train`-only James-Stein/Wiener cross-context amplitude scaling."""

    ref_context: str = ...
    hidden_dim: int = ...
    epochs: int = ...
    lr: float = ...
    weight_decay: float = ...
    prior_lambda: float = ...
    gamma_min: float = ...
    gamma_max: float = ...
    seed: int = ...


@dataclass(frozen=True)
class AmplitudeSplitMetrics:
    """Quantitative side-by-side metrics comparing raw Stage 2D vs. calibrated predictions on one split/regime."""

    split_name: str
    n_contrasts: int
    n_genes: int
    mean_gamma: float
    raw_jsd: float
    calibrated_jsd: float
    meanshift_jsd: float
    jsd_gain_vs_raw: float
    raw_rec_vs_meanshift: float
    calibrated_rec_vs_meanshift: float
    raw_systema_pearson: float
    calibrated_systema_pearson: float
    zo1_systema_pearson: float | None
    paired_bootstrap_ci_low_vs_raw: float
    paired_bootstrap_ci_high_vs_raw: float
    paired_bootstrap_ci_low_vs_meanshift: float
    paired_bootstrap_ci_high_vs_meanshift: float


@dataclass(frozen=True)
class AmplitudeSwapAuditReport:
    """Exact `CPU float64` isoform site-swap & pair-reversal equivariance audit."""

    n_records_audited: int
    max_gamma_swap_err: float
    max_pi_swap_err: float
    max_pair_reversal_err: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class OracleAmplitudeDiagnostic:
    """Clearly labeled `ORACLE_DIAGNOSTIC_ONLY` upper bound if labeled target-context calibration were allowed."""

    diagnostic_marker: Literal["ORACLE_DIAGNOSTIC_ONLY"]
    target_context: str
    split_name: str
    oracle_scalar_gamma: float
    oracle_jsd: float
    oracle_rec_vs_meanshift: float
    oracle_systema_pearson: float
    control_only_jsd: float
    gap_to_oracle_jsd: float
    notes: str


class ControlOnlyAmplitudeCalibrator:
    """Strict `train`-only, `100%` `K562`-treated-free James-Stein/Wiener amplitude calibrator."""

    def __init__(self, config: ControlOnlyAmplitudeConfig | None = None) -> None: ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def fit_contexts_seen(self) -> frozenset[str]: ...

    @property
    def k562_treated_rows_in_fit(self) -> int: ...

    @property
    def alpha_wiener(self) -> float: ...

    def fit(
        self,
        train_records: Sequence[AmplitudeContrastRecord],
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    ) -> ControlOnlyAmplitudeCalibrator:
        """Fit strictly on `config.ref_context` (`HepG2`) `train_records` + control-only stats.

        Raises `ValueError` if any record in `train_records` has `cell_context != config.ref_context`
        or missing `p_trt`.
        """
        ...

    def predict_gamma(
        self,
        records: Sequence[AmplitudeContrastRecord],
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    ) -> dict[tuple[str, str], float]:
        """Predict strictly positive, swap-invariant amplitude factor `gamma` for each `(sample_id, gene_id)`."""
        ...

    def apply_calibration(
        self,
        records: Sequence[AmplitudeContrastRecord],
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    ) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], np.ndarray]]:
        """Return `(gammas, calibrated_pi)` where `calibrated_pi = softmax(anchor_logits + gamma * delta_eta)`."""
        ...


def compute_control_only_stats(
    control_samples: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, ControlOnlyGeneStats]]:
    """Compute control-only per-`(cell_context, gene_id)` basal stats from untreated control records ONLY.

    Refuses any sample where `is_control` is `False` (raises `ValueError`).
    """
    ...


def evaluate_amplitude_predictions(
    records: Sequence[AmplitudeContrastRecord],
    gammas: Mapping[tuple[str, str], float],
    *,
    split_name: str,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> AmplitudeSplitMetrics:
    """Compute `ident_weight`-weighted JSD, `REC vs MeanShift`, Systema `Pearson Delta_pert`, and paired gene CIs."""
    ...


def audit_amplitude_swap_equivariance(
    calibrator: ControlOnlyAmplitudeCalibrator,
    records: Sequence[AmplitudeContrastRecord],
    control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    *,
    tol: float = ...,
    seed: int = ...,
) -> AmplitudeSwapAuditReport:
    """Verify exact `CPU float64` isoform-permutation & pair-reversal equivariance (`< 1e-12`)."""
    ...


def compute_oracle_amplitude_diagnostic(
    records: Sequence[AmplitudeContrastRecord],
    control_only_jsd: float,
    *,
    target_context: str,
    split_name: str,
) -> OracleAmplitudeDiagnostic:
    """Compute secondary `ORACLE_DIAGNOSTIC_ONLY` scalar-gamma upper bound (never used in production predictions)."""
    ...
