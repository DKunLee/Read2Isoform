"""Public interface stub for `read2iso.stage2.lora_train` (`M14.5-T2`, `D037`/`D038`/`D041`/`D042`).

Implements Stage 2-C end-to-end `google/cellgemma-e4b` (`Apache 2.0`) LoRA fine-tuning paired
with `IsoGemma-CisTrans`:
  - Contrast-balanced, RBP-stratified mini-batching (`build_contrast_balanced_batches`) so
    steady-state controls never drown out perturbation contrasts.
  - Exact `0 <-> 1` swap-invariant pairwise coordination `Delta J_{m,m'}` supervision
    (`compute_swap_invariant_delta_j_loss`) gated by `w_g(kappa_design)`.
  - Differential learning rates (`lora_learning_rate` vs. `head_learning_rate`), cosine decay
    with linear warmup, gradient accumulation, `val`-only early stopping (`include_nuisance=False`),
    matched `J = 0` marginal ablation support, atomic `weights_only=True` LoRA adapter persistence,
    post-LoRA `CachedEmbeddingStore` export, and `< 1e-12` post-training `CPU float64` swap audit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset, WithinPlatformContrastPair
from read2iso.stage2.encode_perturb import MultiAxisSplitPolicy
from read2iso.stage2.features import CachedEmbeddingStore, PerturbationDescriptor
from read2iso.stage2.guards import OpenWeightLicenseRegistry, Stage2SplitGuard
from read2iso.stage2.model import (
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    SwapEquivarianceReport,
)
from read2iso.stage2.train import TrainDType

LORA_ADAPTER_SCHEMA_VERSION: int
DEFAULT_CELLGEMMA_MODEL_ID: str
DEFAULT_LORA_TARGET_MODULES: tuple[str, ...]
GPU_TIER_ORDER: tuple[str, ...]


@dataclass(frozen=True)
class CellGemmaPromptSpec:
    """Canonical natural-language perturbation prompt pair for `google/cellgemma-e4b` LoRA encoding.

    Invariant:
        - Whenever `is_control is True`, `prompt_text == control_prompt_text` identically so
          `h_LoRA(c, p) - h_LoRA(c, p_ctrl) == 0` at control.
    """

    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    is_control: bool
    prompt_text: str
    control_prompt_text: str


@dataclass(frozen=True)
class EndToEndLoRAConfig:
    """Hyperparameters and governance controls for Stage 2-C end-to-end LoRA training.

    Invariants:
        - `allow_training_on_eval_only_outputs` MUST be `False`.
        - `epochs >= 1`, `contrasts_per_batch >= 1`, `grad_accum_steps >= 1`.
        - `lora_learning_rate > 0.0`, `head_learning_rate > 0.0`, `weight_decay >= 0.0`.
        - `warmup_steps >= 0`, `max_grad_norm > 0.0`, `contrast_weight >= 0.0`,
          `delta_j_weight >= 0.0`, `nuisance_l2_weight >= 0.0`.
        - `lora_rank >= 1`, `lora_alpha > 0.0`, `0.0 <= lora_dropout < 1.0`,
          `lora_target_modules` non-empty.
        - `eval_every_epochs >= 1`, `early_stop_patience >= 1`, `swap_tol > 0.0`.
    """

    epochs: int = ...
    contrasts_per_batch: int = ...
    grad_accum_steps: int = ...
    lora_learning_rate: float = ...
    head_learning_rate: float = ...
    weight_decay: float = ...
    warmup_steps: int = ...
    max_grad_norm: float = ...
    contrast_weight: float = ...
    delta_j_weight: float = ...
    nuisance_l2_weight: float = ...
    lora_rank: int = ...
    lora_alpha: float = ...
    lora_dropout: float = ...
    lora_target_modules: tuple[str, ...] = ...
    lora_last_n_layers: int | None = ...
    gradient_checkpointing: bool = ...
    device: str = ...
    dtype: TrainDType = ...
    seed: int = ...
    eval_every_epochs: int = ...
    early_stop_patience: int = ...
    include_nuisance_in_train: bool = ...
    zero_delta_j: bool = ...
    verify_swap_after_train: bool = ...
    swap_tol: float = ...
    checkpoint_dir: str | None = ...
    allow_training_on_eval_only_outputs: bool = ...


@dataclass(frozen=True)
class ContrastBatchPlan:
    """Deterministic RBP-balanced mini-batch schedule of paired `(treated, control)` contrasts."""

    epoch: int
    batches: tuple[tuple[WithinPlatformContrastPair, ...], ...]
    n_unique_rbps: int
    n_unique_genes: int


@dataclass(frozen=True)
class LoRAAdapterManifest:
    """Cryptographically verified manifest paired with a `weights_only=True` LoRA adapter `.pt` file."""

    schema_version: int
    base_model_id: str
    license_id: str
    lora_rank: int
    lora_alpha: float
    target_modules: tuple[str, ...]
    adapter_param_count: int
    frozen_base_param_count: int
    adapter_sha256: str
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class LoRAEpochMetrics:
    """Per-epoch training and `val`-split evaluation metrics (`include_nuisance=False`)."""

    epoch: int
    train_total_loss: float
    train_read_nll: float
    train_contrast_loss: float
    train_delta_j_loss: float
    train_nuisance_penalty: float
    val_total_loss: float
    val_read_nll: float
    val_contrast_loss: float
    val_mean_jsd: float
    val_normalized_recovery_vs_anchor: float
    val_effective_genes: int
    val_n_contrasts: int
    lora_lr: float
    head_lr: float
    elapsed_seconds: float
    all_finite: bool


@dataclass(frozen=True)
class EndToEndLoRARunReport:
    """Complete auditable summary of one Stage 2-C `EndToEndLoRATrainer.fit` run."""

    run_id: str
    config: EndToEndLoRAConfig
    model_config: IsoGemmaCisTransConfig
    gpu_tier: str
    train_contrast_count: int
    train_rbp_count: int
    val_contrast_count: int
    val_rbp_count: int
    history: tuple[LoRAEpochMetrics, ...]
    best_epoch: int
    best_val_total_loss: float
    best_val_mean_jsd: float
    best_val_normalized_recovery: float
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    adapter_path: str | None
    adapter_sha256: str | None
    swap_report: SwapEquivarianceReport | None
    lora_param_count: int
    head_param_count: int
    frozen_param_count: int
    device_used: str
    dtype_used: str


def format_cellgemma_perturbation_prompt(
    cell_context: str,
    perturbation_id: str,
    moa_family: str,
    *,
    is_control: bool = ...,
    control_label: str = ...,
) -> str:
    """Render a deterministic natural-language prompt for `google/cellgemma-e4b` encoding."""
    ...


def build_cellgemma_prompt_specs(
    samples: Sequence[GeneLayerBSample],
) -> dict[str, CellGemmaPromptSpec]:
    """Build deterministic `CellGemmaPromptSpec` entries keyed by `sample_id`."""
    ...


def build_contrast_balanced_batches(
    contrast_pairs: Sequence[WithinPlatformContrastPair],
    *,
    contrasts_per_batch: int,
    seed: int,
    epoch: int = ...,
) -> ContrastBatchPlan:
    """Construct a deterministic RBP-balanced round-robin schedule of `(treated, control)` contrast batches.

    Guarantees:
        - Every input `WithinPlatformContrastPair` appears exactly once across `plan.batches`.
        - Round-robin interleaving across normalized RBP groups ensures diverse perturbations per batch.
    """
    ...


def compute_swap_invariant_delta_j_loss(
    pred_delta_j: torch.Tensor,
    sample: GeneLayerBSample,
    *,
    eps: float = ...,
) -> torch.Tensor:
    """Compute `w_g(kappa_design)`-weighted, exact `0 <-> 1` swap-invariant pairwise `Delta J_{m,m'}` MSE loss.

    Guarantees:
        - Returns exact `0.0` scalar tensor (with zero gradient) whenever `sample.identifiability_weight == 0.0`,
          `len(sample.active_pairs) == 0`, or `sample.b_tilde.shape[0] < 4`.
        - Exact invariance (`< 1e-12` in `float64`) under arbitrary `0 <-> 1` site-label swaps because
          both `pred_delta_j` and empirical `obs_delta_j = J_emp - J_anchor` negate identically.
    """
    ...


def save_lora_adapter_weights(
    adapter_path: str | Path,
    model: nn.Module,
    *,
    base_model_id: str,
    lora_rank: int,
    lora_alpha: float,
    target_modules: Sequence[str],
    metadata: Mapping[str, object] | None = None,
    registry: OpenWeightLicenseRegistry | None = None,
) -> LoRAAdapterManifest:
    """License-check and atomically persist trainable LoRA adapter tensors (`weights_only=True` + SHA-256)."""
    ...


def load_lora_adapter_weights(
    adapter_path: str | Path,
    *,
    expected_sha256: str | None = None,
    registry: OpenWeightLicenseRegistry | None = None,
    map_location: str | torch.device = ...,
) -> tuple[dict[str, torch.Tensor], LoRAAdapterManifest]:
    """Load, license-check, and SHA-256-verify persisted `weights_only=True` LoRA adapter tensors."""
    ...


def export_lora_adapted_trans_store(
    model: IsoGemmaCisTrans,
    descriptors: Mapping[str, PerturbationDescriptor],
    *,
    output_path: str | Path | None = None,
    registry: OpenWeightLicenseRegistry | None = None,
) -> CachedEmbeddingStore:
    """Export post-LoRA adapted residual trans-states `z_trans(c, p)` into a verified `CachedEmbeddingStore`.

    Guarantees:
        - Control samples emit exact `0.0` vectors (`max |z_trans| == 0.0`).
        - License-verified against `OpenWeightLicenseRegistry` (`google/cellgemma-e4b`).
    """
    ...


class EndToEndLoRATrainer:
    """Stage 2-C end-to-end LoRA + `IsoGemma-CisTrans` trainer with contrast-balanced batching.

    Guarantees:
        - Rejects `config.allow_training_on_eval_only_outputs == True` and verifies trainable
          open-weight licensing on `model.config.trans.model_id` and `model.config.cis.model_id`.
        - Audits `train_dataset` and `val_dataset` for `D037` gene cleanliness and (when `policy`
          is provided) zero RBP overlap between `train` and `val`.
        - Uses differential learning rates (`lora_learning_rate` for `trans_backbone` trainable
          parameters; `head_learning_rate` for `cis_trunk`/heads) while keeping frozen base weights
          strictly untouched (`requires_grad == False`).
        - Evaluates `val_dataset` strictly with `include_nuisance=False` (`D040`), selects best
          checkpoint strictly on `val_total_loss`, saves atomic `weights_only=True` model & LoRA
          adapter checkpoints with SHA-256, and audits `< 1e-12` `CPU float64` swap equivariance.
    """

    model: IsoGemmaCisTrans
    config: EndToEndLoRAConfig
    split_guard: Stage2SplitGuard | None
    policy: MultiAxisSplitPolicy | None

    def __init__(
        self,
        model: IsoGemmaCisTrans,
        config: EndToEndLoRAConfig | None = None,
        *,
        split_guard: Stage2SplitGuard | None = None,
        policy: MultiAxisSplitPolicy | None = None,
        registry: OpenWeightLicenseRegistry | None = None,
    ) -> None: ...

    def evaluate_split(
        self,
        dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        epoch: int = ...,
        include_nuisance: bool = ...,
    ) -> LoRAEpochMetrics:
        """Evaluate `Layer B` read NLL, contrast loss, mean JSD, and anchor-relative recovery (`include_nuisance=False` default)."""
        ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        val_dataset: Stage2Dataset,
        *,
        train_descriptors: Mapping[str, PerturbationDescriptor],
        val_descriptors: Mapping[str, PerturbationDescriptor],
        run_id: str = ...,
        gpu_tier: str = ...,
    ) -> EndToEndLoRARunReport:
        """Train `self.model` with contrast-balanced RBP batching, `Delta J` supervision, `val`-only selection, and swap audit."""
        ...
