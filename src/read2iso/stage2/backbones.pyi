"""Public interface stub for `read2iso.stage2.backbones` (`M13-T2`, `D037`/`D038`).

Implements the two open-weight `IsoGemma-CisTrans` backbones behind strict `D037` licensing guards:
  1. `CellGemmaLoRABackbone`: wraps open-weight `google/cellgemma-e4b` (`Apache 2.0`) with
     frozen base weights and zero-initialized `B` LoRA adapters emitting residual perturbation
     trans-state `z_trans(c, p)` (identically `0` at control/initialization per `CellGemma Eq. M.2`).
     Supports `"compact_proxy"` (offline `float64` CPU & `float32` MPS architectural twin) and
     `"pretrained_hf"` (Colab GPU real `Gemma4ForCausalLM` + LoRA).
  2. `FiLMCisJunctionTrunk`: wraps open-weight `johahi/flashzoi-replicate-0` (`MIT`) /
     PyTorch-native FiLM-conditioned 2D Donor-Acceptor Junction Attention preserving exact
     odd/even site separation (`delta_e` exact odd, `mean_e`/`pair_context`/`gene_summary` exact even)
     under arbitrary `0 <-> 1` site-label swaps (`< 1e-12` in `float64`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from read2iso.stage2.guards import OpenWeightLicenseRegistry

TransBackboneMode = Literal["compact_proxy", "pretrained_hf"]
CisTrunkMode = Literal["compact_proxy", "flashzoi_hf"]


@dataclass(frozen=True)
class LoRAConfig:
    """Rank-`r` LoRA adapter hyperparameters.

    Invariants:
        - `rank >= 1`, `alpha > 0.0`, `0.0 <= dropout < 1.0`.
        - `target_modules` is non-empty.
    """

    rank: int = ...
    alpha: float = ...
    dropout: float = ...
    target_modules: tuple[str, ...] = ...


class LoRALinear(nn.Module):
    """Frozen linear projection augmented with trainable low-rank residual `(alpha / rank) * B(A(x))`.

    Guarantees:
        - `base_linear` parameters have `requires_grad == False`.
        - `lora_b` is initialized to exact zeros so `LoRALinear(x) == base_linear(x)` at init.
    """

    base_linear: nn.Linear
    lora_a: nn.Parameter
    lora_b: nn.Parameter
    scaling: float

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank: int = ...,
        alpha: float = ...,
        dropout: float = ...,
        seed: int | None = None,
    ) -> None: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class TransBackboneConfig:
    """Configuration for `CellGemmaLoRABackbone` (`google/cellgemma-e4b`, Apache 2.0)."""

    model_id: str = ...
    mode: TransBackboneMode = ...
    state_dim: int = ...
    pert_dim: int = ...
    hidden_dim: int = ...
    z_trans_dim: int = ...
    n_layers: int = ...
    lora: LoRAConfig = ...
    seed: int = ...
    allow_training_on_eval_only_outputs: bool = ...


class CellGemmaLoRABackbone(nn.Module):
    """Open-weight `CellGemma` LoRA `trans` perturbation backbone predicting residual `z_trans(c, p)`.

    Guarantees:
        - Calls `assert_trainable_backbone_allowed` on `config.model_id` during `__init__`.
        - Base backbone weights remain frozen (`requires_grad == False`); only LoRA adapters and
          residual trans projector weights are trainable.
        - `forward(c, p, control_pert_embedding=p)` returns exact zeros (`max |z_trans| == 0.0`)
          regardless of weights (exact control baseline preservation).
    """

    config: TransBackboneConfig

    def __init__(
        self,
        config: TransBackboneConfig | None = None,
        *,
        registry: OpenWeightLicenseRegistry | None = None,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(
        self,
        cell_state: torch.Tensor,
        pert_embedding: torch.Tensor,
        *,
        control_pert_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute residual perturbation trans-state `z_trans(c, p)` of shape `(..., z_trans_dim)`."""
        ...

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return tuple of trainable parameters (LoRA adapters + residual trans projector)."""
        ...

    def frozen_parameter_count(self) -> int:
        """Return total number of frozen base-model scalar parameters."""
        ...

    def trainable_parameter_count(self) -> int:
        """Return total number of trainable scalar parameters."""
        ...


class FiLMModulation(nn.Module):
    """Identity-initialized Feature-wise Linear Modulation `(1 + delta_gamma(z)) * h + beta(z)`.

    Guarantees:
        - Final projection layer is initialized to zeros so `FiLMModulation(h, z) == h` at init.
        - `FiLMModulation(h, zeros_like(z)) == h` identically when `bias=False`.
    """

    hidden_dim: int
    cond_dim: int

    def __init__(
        self,
        hidden_dim: int,
        cond_dim: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(self, h: torch.Tensor, z_trans: torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class CisTrunkConfig:
    """Configuration for `FiLMCisJunctionTrunk` (`johahi/flashzoi-replicate-0`, MIT)."""

    model_id: str = ...
    mode: CisTrunkMode = ...
    cis_in_dim: int = ...
    hidden_dim: int = ...
    n_layers: int = ...
    n_heads: int = ...
    z_trans_dim: int = ...
    seed: int = ...
    allow_training_on_eval_only_outputs: bool = ...


@dataclass(frozen=True)
class CisTrunkOutput:
    """Symmetry-decomposed site, pair, and gene representations emitted by `FiLMCisJunctionTrunk`.

    Symmetry invariants under `0 <-> 1` label swap at any subset of sites `S`:
        - `delta_e[m]` flips sign (`-> -delta_e[m]`) for `m in S` and is unchanged for `m not in S`.
        - `mean_e[m]` is invariant for all `m`.
        - `pair_context[p]` is invariant under `0 <-> 1` swaps AND symmetric under `(m, m') <-> (m', m)`.
        - `gene_summary` is invariant under all `0 <-> 1` swaps and site permutations.
    """

    delta_e: torch.Tensor
    mean_e: torch.Tensor
    pair_context: torch.Tensor
    gene_summary: torch.Tensor


class FiLMCisJunctionTrunk(nn.Module):
    """FiLM-conditioned open-weight `cis` trunk + 2D Donor-Acceptor Junction Attention.

    Guarantees:
        - Calls `assert_trainable_backbone_allowed` on `config.model_id` during `__init__`.
        - Encodes `choice0_features` and `choice1_features` with weight-tied FiLM blocks,
          routes 2D junction self-attention strictly through swap-invariant `mean_e` + symmetric
          pair-distance biases, and modulates `delta_e` exclusively via multiplicative even gates
          so `< 1e-12` swap equivariance holds identically in `float64`.
        - Handles `M_sites == 0` (isoform-only genes) cleanly without error.
    """

    config: CisTrunkConfig

    def __init__(
        self,
        config: CisTrunkConfig | None = None,
        *,
        registry: OpenWeightLicenseRegistry | None = None,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(
        self,
        choice0_features: torch.Tensor,
        choice1_features: torch.Tensor,
        z_trans: torch.Tensor,
        *,
        active_pairs: Sequence[tuple[int, int]] = ...,
        pair_distances: torch.Tensor | None = None,
    ) -> CisTrunkOutput:
        """Compute symmetry-decomposed `(delta_e, mean_e, pair_context, gene_summary)` for one gene."""
        ...
