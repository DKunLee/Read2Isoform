"""Public interface stub for `read2iso.stage2.baselines` (`M14-T2`, `D038`/`D040`).

Implements the five required `Gate G-S2` comparators and ablations under a unified
prediction contract (`BaselinePrediction`, strictly `include_nuisance=False`):
  1. `MeanShiftBaseline`: global mean perturbation logit shift (`J = 0`, no `cis`/`trans` specificity).
  2. `RhaisterBaseline`: Empirical-Bayes shrunk MoA/perturbation + global mean-shift baseline.
  3. `MarginalOnlyAblation`: `IsoGemmaCisTrans` with pairwise interaction identically zeroed (`Delta J = 0`).
  4. `HelixStaticCisRBPBaseline`: static additive `cis + RBP` ridge/linear baseline (`Delta J = 0`, no FiLM/2D attn).
  5. `FlashzoiStaticBaseline`: sequence-only static `cis` baseline (`z_trans = 0`, `Delta J = 0`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.features import PerturbationDescriptor
from read2iso.stage2.model import IsoGemmaCisTrans

@dataclass(frozen=True)
class BaselineConfig:
    """Hyperparameters shared by lightweight parametric `Gate G-S2` baselines.

    Invariants:
        - `ridge_alpha > 0.0`, `shrinkage_tau > 0.0`.
        - `max_abs_delta > 0.0`.
    """

    ridge_alpha: float = ...
    shrinkage_tau: float = ...
    max_abs_delta: float = ...
    seed: int = ...


@dataclass(frozen=True)
class BaselinePrediction:
    """Uniform biological prediction record emitted by `IsoGemmaCisTrans` and every `Gate G-S2` baseline.

    Invariants:
        - `biological_logits` and `pi_biological` are finite 1-D `float64` arrays of shape `(K_total,)`.
        - `pi_biological` lies on the probability simplex (`>= 0`, `abs(sum - 1.0) < 1e-9`).
        - `delta_h_tilde` has shape `(M_sites,)` and `delta_j` has shape `(len(active_pairs),)`.
    """

    sample_id: str
    gene_id: str
    model_name: str
    biological_logits: np.ndarray
    pi_biological: np.ndarray
    delta_h_tilde: np.ndarray
    delta_j: np.ndarray


def predict_isogemma_dataset(
    model: IsoGemmaCisTrans,
    dataset: Stage2Dataset,
    descriptors: Mapping[str, PerturbationDescriptor],
    *,
    model_name: str = ...,
    zero_delta_j: bool = ...,
) -> dict[tuple[str, str], BaselinePrediction]:
    """Run `IsoGemmaCisTrans` biological inference (`include_nuisance=False`) across `dataset`.

    When `zero_delta_j=True`, recomputes biological logits with pairwise `delta_j` identically
    set to `0.0` (exact `J = 0` marginal projection while preserving `delta_h_tilde` and `delta_eta_unk`).
    """
    ...


class MeanShiftBaseline:
    """Global mean-shift perturbation baseline (`Delta J = 0`, zero gene/cis specificity)."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> MeanShiftBaseline: ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None = None,
    ) -> BaselinePrediction: ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> dict[tuple[str, str], BaselinePrediction]: ...


class RhaisterBaseline:
    """Shrinkage-regularized MoA/perturbation mean-shift baseline (`Rhaister`-style comparator)."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> RhaisterBaseline: ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None = None,
    ) -> BaselinePrediction: ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> dict[tuple[str, str], BaselinePrediction]: ...


class MarginalOnlyAblation:
    """`IsoGemmaCisTrans` ablation with pairwise junction coupling identically zeroed (`Delta J = 0`)."""

    model_name: str
    model: IsoGemmaCisTrans

    def __init__(self, model: IsoGemmaCisTrans, *, model_name: str = ...) -> None: ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor,
    ) -> BaselinePrediction: ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor],
    ) -> dict[tuple[str, str], BaselinePrediction]: ...


class HelixStaticCisRBPBaseline:
    """Static additive `cis + RBP` ridge baseline without FiLM `cis x trans` gating or 2D junction attention."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor],
    ) -> HelixStaticCisRBPBaseline: ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor,
    ) -> BaselinePrediction: ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor],
    ) -> dict[tuple[str, str], BaselinePrediction]: ...


class FlashzoiStaticBaseline:
    """Sequence-only static `cis` ridge baseline (`z_trans = 0`, `Delta J = 0`) using cis features only."""

    model_name: str
    config: BaselineConfig

    def __init__(self, config: BaselineConfig | None = None) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> FlashzoiStaticBaseline: ...

    def predict_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor | None = None,
    ) -> BaselinePrediction: ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        *,
        descriptors: Mapping[str, PerturbationDescriptor] | None = None,
    ) -> dict[tuple[str, str], BaselinePrediction]: ...
