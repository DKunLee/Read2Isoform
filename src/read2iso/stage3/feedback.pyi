"""Public interface stub for `read2iso.stage3.feedback` (`M15-T2`, `D037`/`D038`/`D044`/`D045`).

Implements three Stage 3 perturbation & calibration components:
  1. `Zo1IsoOperator`: closed-form 2-stage diagonal + reduced-rank ridge operator (`Zo-1 Eq. 7–9`)
     with `Axis C` basal-scaled cross-context transfer (`psi_ctrl * (1 - psi_ctrl)`) and `Axis P`
     Empirical-Bayes kernel-mass-shrunk (`num / (den + tau)`) PPI neighbor retrieval, supporting
     apples-to-apples side-by-side comparison of `K_iso` vs. leak-free gene `STRING v12` on both
     JSD and exact simplex-projected Systema `Pearson Delta_pert`.
  2. `Iso2StructPpiFeedbackModel`: dynamic isoform-rewired PPI feedback atop `Stage 2`
     (`IsoGemmaCisTrans` / `CellGemma`) biological predictions (`train`-only fit, `val`-only
     hyperparameter selection, `include_nuisance=False`, exact simplex projection, `< 1e-12`
     determinism and swap invariance).
  3. `SelectiveReliabilityHead`: parsimonious 5-fold cross-fit + PAVA isotonic selective-prediction
     reliability head (`||pred_res||`, `log1p(Axis-P mass)`, donor-free flag) always reporting
     single-feature `||pred_res||` alongside the cross-fit isotonic head.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage3.ppi_rewire import GeneIsoformPpiKernel

STAGE3_FEEDBACK_TOL: float


@dataclass(frozen=True)
class Zo1IsoOperatorConfig:
    """Hyperparameters for closed-form `Zo1IsoOperator` (`Zo-1 Eq. 7–11`, `D045`).

    Invariants:
        - `ridge_lambda > 0.0`, `rank_r >= 1`, `axis_p_shrinkage_tau > 0.0`.
        - `axis_c_weight >= 0.0`, `axis_p_weight >= 0.0`, `max_abs_delta > 0.0`.
    """

    ridge_lambda: float = ...
    rank_r: int = ...
    axis_p_shrinkage_tau: float = ...
    axis_c_weight: float = ...
    axis_p_weight: float = ...
    max_abs_delta: float = ...
    use_basal_scaling: bool = ...
    seed: int = ...


@dataclass(frozen=True)
class Zo1OperatorDiagnostics:
    """Side-by-side JSD and exact Systema `Pearson Delta_pert` diagnostics for one `Zo1IsoOperator` kernel."""

    kernel_name: str
    n_contrasts: int
    n_donor_free_contrasts: int
    mean_axis_p_mass: float
    mean_axis_c_mass: float
    mean_jsd: float
    perturbed_mean_jsd: float
    jsd_gain_vs_perturbed_mean: float
    systema_pearson_delta_pert: float
    perturbed_mean_systema_pearson: float


@dataclass(frozen=True)
class Iso2StructFeedbackConfig:
    """Hyperparameters for `Iso2StructPpiFeedbackModel` (`train`-fit, `val`-selected)."""

    feedback_strength_grid: tuple[float, ...] = ...
    shrinkage_tau_grid: tuple[float, ...] = ...
    ridge_alpha: float = ...
    max_abs_feedback: float = ...
    use_isoform_contrast_modulation: bool = ...
    seed: int = ...


@dataclass(frozen=True)
class ReliabilityHeadConfig:
    """Configuration for parsimonious 5-fold cross-fit + PAVA isotonic reliability head (`D045`)."""

    n_folds: int = ...
    ridge_alpha: float = ...
    abstention_floor: float = ...
    use_extended_features: bool = ...
    seed: int = ...


@dataclass(frozen=True)
class ReliabilityFeatures:
    """Per-contrast reliability features (zero treated-label leakage)."""

    sample_id: str
    gene_id: str
    perturbation_id: str
    pred_residual_norm: float
    axis_p_kernel_mass: float
    axis_c_kernel_mass: float
    is_donor_free: bool
    identifiability_weight: float = ...
    idr_risk_flag: float = ...


@dataclass(frozen=True)
class ReliabilityPrediction:
    """Calibrated selective-prediction reliability output alongside single-feature `||pred_res||`."""

    sample_id: str
    gene_id: str
    calibrated_reliability: float
    norm_only_score: float
    abstain: bool


@dataclass(frozen=True)
class SelectivePredictionCurve:
    """Selective-prediction evaluation comparing cross-fit PAVA reliability vs. `||pred_res||` alone."""

    model_name: str
    n_points: int
    spearman_rho: float
    auroc_top_half: float
    norm_only_spearman_rho: float
    norm_only_auroc_top_half: float
    top50_recovery: float
    top25_recovery: float
    full_coverage_recovery: float
    abstention_rate: float
    retained_mean_error: float
    abstained_mean_error: float


def pava_isotonic_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    sample_weight: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic Pool Adjacent Violators Algorithm (PAVA) returning non-decreasing `(x_knots, y_knots)`."""
    ...


def evaluate_pava(
    x_new: np.ndarray,
    x_knots: np.ndarray,
    y_knots: np.ndarray,
) -> np.ndarray:
    """Evaluate monotone piecewise-linear PAVA curve at `x_new` with flat endpoint clamping."""
    ...


def project_logits_to_simplex(logits: np.ndarray) -> np.ndarray:
    """Numerically stable `float64` softmax mapping finite logits onto the probability simplex."""
    ...


def compute_systema_pearson_delta_pert(
    pred_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    obs_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    ctrl_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    *,
    perturbation_by_key: Mapping[tuple[str, str], str] | None = None,
) -> float:
    """Compute exact simplex-projected Systema `Pearson Delta_pert` referenced to the perturbed mean.

    Invariants:
        - Let `delta_obs(s, g) = obs_pi - ctrl_pi` and `delta_pred(s, g) = pred_pi - ctrl_pi`.
        - Let `mu_obs(g)` be the per-gene mean of `delta_obs` across evaluation perturbations
          (the `Perturbed Mean` reference).
        - Systema `Pearson Delta_pert` is the mean per-perturbation (or pooled when `perturbation_by_key`
          is `None`) Pearson correlation between `(delta_pred - mu_obs)` and `(delta_obs - mu_obs)`.
        - Predicting `ctrl_pi + mu_obs` (`Perturbed Mean`) has zero residual variance and returns
          identically `0.0`.
    """
    ...


class Zo1IsoOperator:
    """Closed-form 2-stage diagonal + reduced-rank ridge causal splicing operator (`Zo-1`, `D045`)."""

    config: Zo1IsoOperatorConfig
    kernel_name: str
    is_fitted: bool

    def __init__(
        self,
        config: Zo1IsoOperatorConfig | None = None,
        *,
        kernel_name: str = ...,
    ) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        ppi_kernel: np.ndarray,
        gene_ids: Sequence[str],
        *,
        perturbed_mean_by_gene: Mapping[str, np.ndarray] | None = None,
    ) -> Zo1IsoOperator:
        """Fit closed-form 2-stage ridge operator strictly on `train_dataset` contrasts.

        Raises:
            ValueError: Empty `train_dataset` contrasts, non-square/mismatched `ppi_kernel`,
                or non-finite kernel entries.
        """
        ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
    ) -> tuple[BaselinePrediction, float, float]:
        """Predict `(BaselinePrediction, axis_p_mass, axis_c_mass)` strictly with `include_nuisance=False`."""
        ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
    ) -> tuple[dict[tuple[str, str], BaselinePrediction], dict[tuple[str, str], tuple[float, float]]]:
        """Predict across all samples in `dataset`, returning predictions and `(axis_p_mass, axis_c_mass)`."""
        ...


class Iso2StructPpiFeedbackModel:
    """Dynamic isoform-rewired PPI feedback atop base `Stage 2` biological predictions (`M15-C4`)."""

    model_name: str
    config: Iso2StructFeedbackConfig
    selected_feedback_strength: float
    selected_shrinkage_tau: float
    is_fitted: bool

    def __init__(
        self,
        config: Iso2StructFeedbackConfig | None = None,
        *,
        model_name: str = ...,
    ) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        base_train_predictions: Mapping[tuple[str, str], BaselinePrediction],
        ppi_kernel: GeneIsoformPpiKernel,
        *,
        use_isoform_kernel: bool = ...,
        val_dataset: Stage2Dataset | None = None,
        base_val_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    ) -> Iso2StructPpiFeedbackModel:
        """Fit residual PPI feedback strictly on `train_dataset` and select `(strength, tau)` on `val_dataset`.

        Raises:
            ValueError: Empty `train_dataset`, missing base predictions, or invalid kernel shapes.
        """
        ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        base_prediction: BaselinePrediction,
    ) -> tuple[BaselinePrediction, float]:
        """Apply learned PPI feedback to `base_prediction` and return `(BaselinePrediction, axis_p_mass)`."""
        ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        base_predictions: Mapping[tuple[str, str], BaselinePrediction],
    ) -> tuple[dict[tuple[str, str], BaselinePrediction], dict[tuple[str, str], float]]:
        """Predict across `dataset` strictly with `include_nuisance=False` and exact simplex projection."""
        ...


class SelectiveReliabilityHead:
    """Parsimonious 5-fold cross-fit + PAVA isotonic selective-prediction reliability head (`D045`)."""

    config: ReliabilityHeadConfig
    is_fitted: bool

    def __init__(self, config: ReliabilityHeadConfig | None = None) -> None: ...

    def fit(
        self,
        features: Sequence[ReliabilityFeatures],
        errors: Sequence[float],
        *,
        group_ids: Sequence[str] | None = None,
    ) -> SelectiveReliabilityHead:
        """Fit 5-fold cross-fit ridge predictor + monotone PAVA isotonic calibration onto `[0, 1]`.

        Raises:
            ValueError: Mismatched lengths, fewer than `2` samples, or non-finite values.
        """
        ...

    def predict(
        self,
        features: Sequence[ReliabilityFeatures],
    ) -> tuple[ReliabilityPrediction, ...]:
        """Predict calibrated reliability (`[0, 1]`), single-feature `||pred_res||`, and abstention flag."""
        ...

    def evaluate_curve(
        self,
        predictions: Sequence[ReliabilityPrediction],
        errors: Sequence[float],
        baseline_errors: Sequence[float],
        *,
        model_name: str,
    ) -> SelectivePredictionCurve:
        """Evaluate Spearman rho, top-half AUROC, and top-50%/top-25% recovery vs. `||pred_res||` alone."""
        ...
