"""Public interface stub for `read2iso.stage2.train` (`M14-T2`, `D037`/`D038`/`D040`/`D041`).

Implements multi-epoch `IsoGemma-CisTrans` training with gradient accumulation, cosine LR
with linear warmup, gradient norm clipping, `val`-only checkpointing and hyperparameter
selection (strictly zero `test` access), `include_nuisance=False` at validation/inference,
and post-training `CPU float64` `< 1e-12` swap-equivariance verification.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from read2iso.stage2.data import Stage2Dataset
from read2iso.stage2.features import PerturbationDescriptor
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage2.model import (
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LayerBLossConfig,
    SwapEquivarianceReport,
)

TrainDType = Literal["float64", "float32", "bfloat16"]


@dataclass(frozen=True)
class Stage2TrainConfig:
    """Hyperparameters and runtime controls for multi-epoch `IsoGemma-CisTrans` training.

    Invariants:
        - `epochs >= 1`, `batch_size >= 1`, `grad_accum_steps >= 1`.
        - `learning_rate > 0.0`, `weight_decay >= 0.0`, `warmup_steps >= 0`, `max_grad_norm > 0.0`.
        - `eval_every_epochs >= 1`, `early_stop_patience >= 1`.
        - `swap_tol > 0.0` (default `1e-12`).
    """

    epochs: int = ...
    batch_size: int = ...
    grad_accum_steps: int = ...
    learning_rate: float = ...
    weight_decay: float = ...
    warmup_steps: int = ...
    max_grad_norm: float = ...
    loss_config: LayerBLossConfig = ...
    device: str = ...
    dtype: TrainDType = ...
    seed: int = ...
    eval_every_epochs: int = ...
    early_stop_patience: int = ...
    include_nuisance_in_train: bool = ...
    zero_delta_j: bool = ...
    checkpoint_dir: str | None = ...
    verify_swap_after_train: bool = ...
    swap_tol: float = ...


@dataclass(frozen=True)
class EpochMetrics:
    """Per-epoch training and `val`-split biological evaluation metrics (`include_nuisance=False`)."""

    epoch: int
    train_total_loss: float
    train_read_nll: float
    train_contrast_loss: float
    train_nuisance_penalty: float
    val_read_nll: float
    val_contrast_loss: float
    val_total_loss: float
    val_mean_jsd: float
    val_effective_genes: int
    lr: float
    elapsed_seconds: float
    all_finite: bool


@dataclass(frozen=True)
class ValCandidateResult:
    """Validation-only model-selection candidate record (`test` strictly untouched)."""

    candidate_id: str
    config: Stage2TrainConfig
    model_config: IsoGemmaCisTransConfig
    best_epoch: int
    best_val_total_loss: float
    best_val_read_nll: float
    best_val_mean_jsd: float
    checkpoint_path: str
    checkpoint_sha256: str
    swap_report: SwapEquivarianceReport


@dataclass(frozen=True)
class Stage2TrainRunReport:
    """Complete auditable summary of one `Stage2Trainer.fit` run."""

    run_id: str
    config: Stage2TrainConfig
    model_config: IsoGemmaCisTransConfig
    train_sample_count: int
    train_contrast_count: int
    val_sample_count: int
    val_contrast_count: int
    history: tuple[EpochMetrics, ...]
    best_epoch: int
    best_val_total_loss: float
    best_val_read_nll: float
    best_val_mean_jsd: float
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    swap_report: SwapEquivarianceReport | None
    trainable_param_count: int
    frozen_param_count: int
    device_used: str
    dtype_used: str


class Stage2Trainer:
    """Multi-epoch `Stage 2-B` trainer for `IsoGemmaCisTrans` and its `J = 0` marginal ablation.

    Guarantees:
        - Audits both `train_dataset` and `val_dataset` against `split_guard` when supplied
          (rejecting any `D037`-locked gene or empty split).
        - Optimizes strictly trainable parameters (`requires_grad == True`, preserving frozen
          base backbone weights).
        - Evaluates `val_dataset` strictly with `include_nuisance=False` (`D040`).
        - Restores the best `val_total_loss` state at completion, saves atomic `weights_only=True`
          SHA-256 checkpoint when `checkpoint_dir` is set, and audits `< 1e-12` swap equivariance
          in `CPU float64` when `verify_swap_after_train=True`.
    """

    model: IsoGemmaCisTrans
    config: Stage2TrainConfig
    split_guard: Stage2SplitGuard | None

    def __init__(
        self,
        model: IsoGemmaCisTrans,
        config: Stage2TrainConfig | None = None,
        *,
        split_guard: Stage2SplitGuard | None = None,
    ) -> None: ...

    def evaluate_split(
        self,
        dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        epoch: int = ...,
        include_nuisance: bool = ...,
    ) -> EpochMetrics:
        """Compute `Layer B` read NLL, contrast loss, and mean JSD on `dataset` (`include_nuisance=False` default)."""
        ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        val_dataset: Stage2Dataset,
        *,
        train_descriptors: Mapping[str, PerturbationDescriptor],
        val_descriptors: Mapping[str, PerturbationDescriptor],
        run_id: str = ...,
    ) -> Stage2TrainRunReport:
        """Train `self.model` across `config.epochs` with `val`-only selection and post-train swap audit."""
        ...


def select_best_val_checkpoint(
    candidates: Sequence[ValCandidateResult],
) -> ValCandidateResult:
    """Deterministically select the best `val`-split candidate passing swap equivariance & finiteness.

    Ranking key (ascending):
        `(best_val_total_loss, best_val_read_nll, best_val_mean_jsd, candidate_id)`.

    Raises:
        ValueError: Empty `candidates` or zero eligible candidates passing finiteness & `swap_report.passed`.
    """
    ...
