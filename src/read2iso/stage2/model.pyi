"""Public interface stub for `read2iso.stage2.model` (`M13-T3`, `D037`/`D038`/`D039`/`D040`).

Composes `IsoGemmaCisTrans` from `CellGemmaLoRABackbone` + `FiLMCisJunctionTrunk` +
swap-equivariant residual `(Delta h_tilde, Delta J, Delta eta_UNK)` head (`Mode A` & `Mode B`
cryptic exons) + `PlatformNuisanceHead` (zeroed/frozen at biological inference per `D040`),
paired with IEEE-754 subnormal-safe `LayerBIdentifiabilityLoss` weighted by `w_g(kappa_design)`
and within-platform perturbation `Delta` contrasts, `< 1e-12` swap & finite-diff grad audits,
and `weights_only=True` SHA-256 checkpoint persistence.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import torch
from torch import nn

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage2.backbones import (
    CellGemmaLoRABackbone,
    CisTrunkConfig,
    FiLMCisJunctionTrunk,
    TransBackboneConfig,
)
from read2iso.stage2.data import GeneLayerBSample, LayerBBatch
from read2iso.stage2.guards import OpenWeightLicenseRegistry

SWAP_EQUIVARIANCE_TOL: float
STAGE2_CHECKPOINT_SCHEMA_VERSION: int


@dataclass(frozen=True)
class PlatformNuisanceConfig:
    """Configuration for lightweight learnable platform/batch capture nuisance head (`D040`)."""

    n_platforms: int = ...
    n_batches: int = ...
    embed_dim: int = ...
    nuisance_max_abs: float = ...
    l2_weight: float = ...


class PlatformNuisanceHead(nn.Module):
    """Lightweight learnable `(platform, batch)` log-capture offset zeroed/frozen at biological inference.

    Guarantees:
        - Output is zero-centered across isoforms (`mean_k nu_k == 0`) and bounded by `nuisance_max_abs`.
        - Initialized to exact `0.0`.
        - When `include_nuisance=False`, returns exact zeros detached from the gradient graph.
    """

    config: PlatformNuisanceConfig

    def __init__(
        self,
        config: PlatformNuisanceConfig | None = None,
        *,
        iso_in_dim: int = ...,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward(
        self,
        platform_idx: int,
        batch_idx: int,
        isoform_features: torch.Tensor,
        *,
        has_unk: bool = ...,
        include_nuisance: bool = ...,
    ) -> torch.Tensor:
        """Return `(K_total,)` per-isoform platform/batch nuisance log-offset (or exact zeros when disabled)."""
        ...


@dataclass(frozen=True)
class LayerBLossConfig:
    """Configuration for identifiability-gated `Layer B` read NLL + within-platform `Delta`-contrast loss."""

    contrast_weight: float = ...
    nuisance_l2_weight: float = ...
    normalize_by_reads: bool = ...
    eps: float = ...


@dataclass(frozen=True)
class LayerBLossBreakdown:
    """Scalar loss breakdown returned by `LayerBIdentifiabilityLoss.forward`."""

    total_loss: torch.Tensor
    weighted_read_nll: torch.Tensor
    contrast_loss: torch.Tensor
    nuisance_penalty: torch.Tensor
    effective_weight_sum: float
    n_identifiable_genes: int
    n_zero_weighted_genes: int


class LayerBIdentifiabilityLoss(nn.Module):
    """Identifiability-gated `Layer B` read-mixture NLL + within-platform `Delta` contrast loss (`D039`/`D040`).

    Guarantees:
        - Per-read row-max log-scaling makes `read_mixture_nll` invariant (up to machine precision)
          to arbitrary positive per-read scaling `a_r -> c_r * a_r`, preventing IEEE-754 subnormal
          overflow/underflow (`1e-300..1e+100`).
        - Genes with `w_g(kappa_design) == 0.0` contribute exact `0.0` to loss and gradients.
        - Works in `float64` on CPU and `float32` on Apple Silicon `MPS` / CUDA.
    """

    config: LayerBLossConfig

    def __init__(self, config: LayerBLossConfig | None = None) -> None: ...

    def read_mixture_nll(
        self,
        likelihoods: ReadLikelihoods,
        logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scale-invariant read-mixture negative log-likelihood for one gene's `(K_total,)` `logits`."""
        ...

    def forward(
        self,
        observed_logits_list: Sequence[torch.Tensor],
        batch: LayerBBatch,
        *,
        nuisance_tensors: Sequence[torch.Tensor] = ...,
        biological_logits_by_sample_gene: Mapping[tuple[str, str], torch.Tensor] | None = None,
    ) -> LayerBLossBreakdown:
        """Compute `w_g(kappa_design)`-weighted `Layer B` read NLL + within-platform `Delta` contrast + nuisance L2."""
        ...


@dataclass(frozen=True)
class IsoGemmaCisTransConfig:
    """Full architecture configuration for `IsoGemmaCisTrans` (`M13`, `D038`/`D040`)."""

    trans: TransBackboneConfig = ...
    cis: CisTrunkConfig = ...
    nuisance: PlatformNuisanceConfig = ...
    iso_in_dim: int = ...
    unk_in_dim: int = ...
    h_max: float = ...
    j_max: float = ...
    unk_max: float = ...
    pair_rank: int = ...


@dataclass(frozen=True)
class IsoGemmaPrediction:
    """Structured residual & probability outputs of `IsoGemmaCisTrans.forward_gene`."""

    delta_h_tilde: torch.Tensor
    delta_j: torch.Tensor
    delta_eta_iso: torch.Tensor
    delta_eta_unk: torch.Tensor | None
    nuisance_logits: torch.Tensor
    biological_logits: torch.Tensor
    observed_logits: torch.Tensor
    pi_biological: torch.Tensor
    pi_observed: torch.Tensor
    z_trans: torch.Tensor


class IsoGemmaCisTrans(nn.Module):
    """End-to-end residual `cis x trans` isoform & coordination model (`Stage 2-A`).

    Core equation (`ARCHITECTURE.md §8.2`):
        eta_bio = anchor_logits + F_psi^odd(S_g, z_trans(c, p))
        eta_obs = eta_bio + nu_platform_batch   (nu == 0 when include_nuisance=False)

    Guarantees:
        - Exact `< 1e-12` `0 <-> 1` label-swap equivariance in `float64` across `(delta_h_tilde, delta_j,
          delta_eta_unk, pi_biological)` for both `Mode A` and `Mode B` cryptic-exon genes.
        - `include_nuisance` defaults to `False` so biological inference never leaks platform/batch offsets.
        - Enforces `D037`/`D038` open-weight backbone licensing via `CellGemmaLoRABackbone` and `FiLMCisJunctionTrunk`.
    """

    config: IsoGemmaCisTransConfig
    trans_backbone: CellGemmaLoRABackbone
    cis_trunk: FiLMCisJunctionTrunk
    nuisance_head: PlatformNuisanceHead

    def __init__(
        self,
        config: IsoGemmaCisTransConfig | None = None,
        *,
        registry: OpenWeightLicenseRegistry | None = None,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward_gene(
        self,
        sample: GeneLayerBSample,
        cell_state: torch.Tensor,
        pert_embedding: torch.Tensor,
        *,
        control_pert_embedding: torch.Tensor | None = None,
        platform_idx: int = ...,
        batch_idx: int = ...,
        include_nuisance: bool = ...,
    ) -> IsoGemmaPrediction:
        """Predict swap-equivariant residual splicing/isoform logits and proportions for one gene."""
        ...

    def forward_batch(
        self,
        batch: LayerBBatch,
        cell_states: torch.Tensor,
        pert_embeddings: torch.Tensor,
        *,
        control_pert_embeddings: torch.Tensor | None = None,
        include_nuisance: bool = ...,
    ) -> tuple[IsoGemmaPrediction, ...]:
        """Run `forward_gene` across every item in a collated `LayerBBatch`."""
        ...


@dataclass(frozen=True)
class SwapEquivarianceReport:
    """Verification report from `audit_swap_equivariance` (`< 1e-12` gate)."""

    passed: bool
    max_h_tilde_err: float
    max_j_err: float
    max_unk_err: float
    max_pi_err: float
    max_overall_err: float
    tolerance: float
    n_sites_tested: int
    n_pairs_tested: int


@dataclass(frozen=True)
class GradCheckReport:
    """Finite-difference vs. autograd gradient verification report."""

    passed: bool
    max_abs_err: float
    max_rel_err: float
    n_params_checked: int
    all_finite: bool
    has_nonzero_grad: bool
    tol_rel: float


@dataclass(frozen=True)
class Stage2CheckpointManifest:
    """Verified metadata paired with a `weights_only=True` `.pt` `IsoGemmaCisTrans` checkpoint."""

    schema_version: int
    model_class: Literal["IsoGemmaCisTrans"]
    config: Mapping[str, object]
    state_sha256: str
    benchmark_source_hash: str
    trans_model_id: str
    cis_model_id: str
    metadata: Mapping[str, object]


def audit_swap_equivariance(
    model: IsoGemmaCisTrans,
    sample: GeneLayerBSample,
    cell_state: torch.Tensor,
    pert_embedding: torch.Tensor,
    *,
    tol: float = ...,
) -> SwapEquivarianceReport:
    """Audit exact `0 <-> 1` label-swap equivariance across every site (single & simultaneous swaps) and pair reversal."""
    ...


def audit_finite_diff_gradients(
    model: IsoGemmaCisTrans,
    loss_fn: LayerBIdentifiabilityLoss,
    sample: GeneLayerBSample,
    cell_state: torch.Tensor,
    pert_embedding: torch.Tensor,
    *,
    eps: float = ...,
    tol_rel: float = ...,
    max_params: int = ...,
) -> GradCheckReport:
    """Compare central finite differences against PyTorch autograd across trainable `LoRA`/`FiLM`/head parameters in `float64`."""
    ...


def save_stage2_checkpoint(
    checkpoint_path: str | Path,
    model: IsoGemmaCisTrans,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Stage2CheckpointManifest:
    """Atomically save `weights_only=True` `.pt` weights + canonical JSON manifest with SHA-256 digest."""
    ...


def load_stage2_checkpoint(
    checkpoint_path: str | Path,
    *,
    expected_sha256: str | None = None,
    map_location: str | torch.device = ...,
) -> tuple[IsoGemmaCisTrans, Stage2CheckpointManifest]:
    """Load and SHA-256 verify a `weights_only=True` `IsoGemmaCisTrans` checkpoint without pickle execution."""
    ...
