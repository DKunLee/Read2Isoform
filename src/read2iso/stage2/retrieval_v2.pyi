"""Public interface stub for `read2iso.stage2.retrieval_v2` (`M14.6-T2`, `D037`/`D045`/`D046`).

Implements Retrieval-Anchored `IsoGemma-CisTrans v2` (`Stage 2-D`):
  1. Strictly **relative perturbation shift** (`logits = anchor_logits + delta_eta_rel`) —
     never overrides unseen cell-context (`K562`, `Schubert iNeurons`) control anchors with
     `HepG2` absolute isoform levels.
  2. Exact orthogonal `{B_tilde, pair_B, P_perp}` gene geometry built strictly from structural
     sample fields (zero `likelihoods` access) preserving `< 1e-12` `CPU float64` `0 <-> 1`
     site-swap and `(m, m') <-> (m', m)` pair-reversal equivariance.
  3. `SignedDualKernelRetriever` combining:
       - **Axis C** (same-RBP cross-context donor shift scaled by basal splicing variance
         `4 * psi * (1 - psi)` per `Zo-1 Eq. 11`, powering `Transport`),
       - **Axis P (`M15` leak-free `K_iso`)** with signed `CellGemma`-cosine polarity gate
         (`k_raw` + `k_pol`) resolving unsigned PPI repressor–activator conflicts (`PTBP1`/`SFPQ`),
       - **Centered `CellGemma` cosine donor transfer** covering `STRING`-donor-free orphans,
       - Strict leave-self-out masking on `train` contrasts.
  4. `IsoGemmaCisTransV2(nn.Module)` pairing the signed-gate retrieval anchor with slot-level
     **Evidence Dropout** (`p_kiso`, `p_cg`, `p_axis_c`), **KD-efficacy scaling**, and low-rank
     bilinear `cis x trans` odd `delta_h_tilde`, odd-odd `delta_j`, and orthogonal even
     `delta_eta_iso` residual heads — plus exact zero-at-control identity and fair `zero_delta_j`
     (`J = 0`) marginal ablation.
  5. `Stage2DTrainer` training directly on `JSD + KL + assay-split L2-regularized Delta J` with
     atomic `weights_only=True` SHA-256 checkpoints and `< 1e-12` `CPU float64` swap audits.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch import nn

from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.features import PerturbationDescriptor
from read2iso.stage2.model import SwapEquivarianceReport
from read2iso.stage2.rebuild_corpus import KdEfficacyRecord

STAGE2D_CHECKPOINT_SCHEMA_VERSION: int
V2_SWAP_TOL: float


@dataclass(frozen=True)
class GeneSplicingGeometry:
    """Exact orthogonal `{B_tilde, pair_B, P_perp}` splicing geometry for one `(gene_id, transcript_ids)` tuple.

    Invariants:
        - Constructed purely from structural fields (`b_tilde`, `active_pairs`, `site_choice{0,1}_features`,
          `pair_distances`, `isoform_features`, `has_unk`) — zero `likelihoods` reads.
        - `p_perp` is symmetric idempotent (`P_perp @ P_perp == P_perp`) orthogonal to `[1, B, pair_B]`.
    """

    gene_id: str
    transcript_ids: tuple[str, ...]
    k_total: int
    k_known: int
    m_sites: int
    n_pairs: int
    b_full: np.ndarray
    pair_b: np.ndarray
    pinv_h: np.ndarray
    pinv_j: np.ndarray
    p_perp: np.ndarray
    delta_e: np.ndarray
    mean_e: np.ndarray
    pair_mean_e: np.ndarray
    pair_dist: np.ndarray
    pair_idx: np.ndarray
    iso_feat: np.ndarray


@dataclass(frozen=True)
class SignedDualKernelConfig:
    """Hyperparameters for `SignedDualKernelRetriever` (`Axis C` + signed `Axis P K_iso` + `CellGemma` cosine).

    Invariants:
        - `tau_gene > 0.0`, `tau_kiso > 0.0`, `tau_cg > 0.0`, `tau_axis_c > 0.0`.
        - `cg_power >= 1.0`, `eps_smooth in (0.0, 0.5)`, `max_abs_delta > 0.0`.
    """

    tau_gene: float = ...
    tau_kiso: float = ...
    tau_cg: float = ...
    tau_axis_c: float = ...
    cg_power: float = ...
    eps_smooth: float = ...
    use_basal_scaling: bool = ...
    max_abs_delta: float = ...
    seed: int = ...


@dataclass(frozen=True)
class DonorRetrievalFeatures:
    """Per-sample relative-shift donor anchors and kernel support masses (strictly `float64`).

    Invariants:
        - Every shift vector has shape `(K_total,)` and is zero-centered (`abs(mean) < 1e-10`).
        - `axis_c_mass >= 0.0`, `kiso_mass >= 0.0`, `cg_mass >= 0.0`.
        - Control samples have identically zero shift vectors and zero masses.
    """

    sample_id: str
    gene_id: str
    delta_mu: np.ndarray
    delta_axis_c: np.ndarray
    delta_kiso_raw: np.ndarray
    delta_kiso_signed: np.ndarray
    delta_cg: np.ndarray
    axis_c_mass: float
    kiso_mass: float
    cg_mass: float
    mean_polarity_cos: float


class SignedDualKernelRetriever:
    """Leak-free relative-shift donor retriever (`Axis C` + signed `Axis P K_iso` + centered `CellGemma` cosine)."""

    config: SignedDualKernelConfig
    is_fitted: bool

    def __init__(self, config: SignedDualKernelConfig | None = None) -> None: ...

    def fit(
        self,
        train_dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        ppi_kernel: np.ndarray | None = None,
        ppi_gene_ids: Sequence[str] = ...,
        train_emp_pi: Mapping[tuple[str, str], np.ndarray] | None = None,
    ) -> SignedDualKernelRetriever:
        """Fit per-gene relative mean shifts and per-(perturbation, gene) relative residuals strictly on `train`."""
        ...

    def retrieve_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor,
        *,
        exclude_self_pert: bool = ...,
        exclude_same_context_for_axis_c: bool = ...,
    ) -> DonorRetrievalFeatures:
        """Retrieve zero-centered relative donor shifts and kernel support masses for one sample."""
        ...

    def retrieve_dataset(
        self,
        dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        *,
        exclude_self_pert: bool = ...,
        exclude_same_context_for_axis_c: bool = ...,
    ) -> dict[tuple[str, str], DonorRetrievalFeatures]:
        """Retrieve `DonorRetrievalFeatures` across all samples in `dataset`."""
        ...


@dataclass(frozen=True)
class IsoGemmaV2Config:
    """Architecture configuration for `IsoGemmaCisTransV2` (`Stage 2-D`).

    Invariants:
        - Positive dimensions (`d_cis`, `d_iso`, `d_trans`, `d_hidden`, `rank_h`, `rank_j`, `rank_iso`).
        - Evidence dropout probabilities in `[0.0, 1.0)`.
        - Bounds `h_max > 0.0`, `j_max > 0.0`, `iso_max > 0.0`.
    """

    d_cis: int = ...
    d_iso: int = ...
    d_trans: int = ...
    d_hidden: int = ...
    rank_h: int = ...
    rank_j: int = ...
    rank_iso: int = ...
    p_drop_kiso: float = ...
    p_drop_cg: float = ...
    p_drop_axis_c: float = ...
    h_max: float = ...
    j_max: float = ...
    iso_max: float = ...
    allow_training_on_eval_only_outputs: bool = ...


@dataclass(frozen=True)
class IsoGemmaV2Prediction:
    """Structured relative-shift biological prediction from `IsoGemmaCisTransV2`."""

    biological_logits: torch.Tensor
    pi_biological: torch.Tensor
    delta_h_tilde: torch.Tensor
    delta_j: torch.Tensor
    delta_eta_iso: torch.Tensor
    delta_eta_total: torch.Tensor
    donor_gates: torch.Tensor


class IsoGemmaCisTransV2(nn.Module):
    """Retrieval-anchored, swap-equivariant relative-shift `IsoGemma-CisTrans v2` (`Stage 2-D`).

    Guarantees:
        - Exact zero-at-control identity (`is_control == True` -> `delta_h == 0`, `delta_j == 0`,
          `delta_eta_iso == 0`, `biological_logits == anchor_logits`).
        - Exact `< 1e-12` `CPU float64` `0 <-> 1` site-swap and `(m, m') <-> (m', m)` pair-reversal
          equivariance across `(delta_h_tilde, delta_j, delta_eta_iso, pi_biological)`.
        - Strictly relative shift (`logits = anchor_logits + B @ delta_h + pair_B @ delta_j + delta_eta_iso`),
          preserving unseen cell-context (`K562`, `Schubert`) control baselines.
        - Fair `zero_delta_j=True` mode zeroes `delta_j` identically while retaining identical
          `delta_h_tilde` and `delta_eta_iso`.
    """

    config: IsoGemmaV2Config

    def __init__(
        self,
        config: IsoGemmaV2Config | None = None,
        *,
        dtype: torch.dtype | None = None,
    ) -> None: ...

    def forward_sample(
        self,
        sample: GeneLayerBSample,
        descriptor: PerturbationDescriptor,
        donor: DonorRetrievalFeatures,
        *,
        kd_record: KdEfficacyRecord | None = None,
        geometry: GeneSplicingGeometry | None = None,
        zero_delta_j: bool = ...,
        apply_evidence_dropout: bool = ...,
    ) -> IsoGemmaV2Prediction:
        """Predict swap-equivariant relative splicing shifts for one `GeneLayerBSample`."""
        ...

    def predict_dataset(
        self,
        dataset: Stage2Dataset,
        descriptors: Mapping[str, PerturbationDescriptor],
        donors: Mapping[tuple[str, str], DonorRetrievalFeatures],
        *,
        kd_records: Mapping[str, KdEfficacyRecord] | None = None,
        model_name: str = ...,
        zero_delta_j: bool = ...,
    ) -> dict[tuple[str, str], BaselinePrediction]:
        """Run biological inference (`include_nuisance=False`) in `CPU float64` across `dataset`."""
        ...


@dataclass(frozen=True)
class Stage2DTrainConfig:
    """Training hyperparameters for `Stage2DTrainer` (`M14.6`)."""

    epochs: int = ...
    batch_size: int = ...
    learning_rate: float = ...
    weight_decay: float = ...
    jsd_weight: float = ...
    kl_weight: float = ...
    delta_j_l2_weight: float = ...
    delta_j_supervision_weight: float = ...
    max_grad_norm: float = ...
    early_stop_patience: int = ...
    zero_delta_j: bool = ...
    device: str = ...
    dtype: Literal["float32", "float64", "bfloat16"] = ...
    seed: int = ...
    verify_swap_after_train: bool = ...
    swap_tol: float = ...
    allow_training_on_eval_only_outputs: bool = ...


@dataclass(frozen=True)
class Stage2DEpochMetrics:
    """Per-epoch training & `val` metrics (`include_nuisance=False`)."""

    epoch: int
    train_loss: float
    val_loss: float
    val_contrast_jsd: float
    val_rec_vs_anchor: float
    all_finite: bool
    elapsed_seconds: float


@dataclass(frozen=True)
class Stage2DCheckpointManifest:
    """Cryptographically verified manifest paired with a `weights_only=True` `Stage 2-D` checkpoint."""

    schema_version: int
    model_name: str
    config_json: str
    state_sha256: str
    retriever_sha256: str
    vocab_sha256: str
    zero_delta_j: bool
    metadata: Mapping[str, object]


@dataclass(frozen=True)
class Stage2DRunReport:
    """Auditable training summary emitted by `Stage2DTrainer.fit`."""

    run_id: str
    best_epoch: int
    best_val_contrast_jsd: float
    epoch_history: tuple[Stage2DEpochMetrics, ...]
    swap_audit: SwapEquivarianceReport | None
    checkpoint_path: str | None
    checkpoint_sha256: str | None


def build_gene_splicing_geometry(
    sample: GeneLayerBSample,
    *,
    active_pairs_override: tuple[tuple[int, int], ...] | None = None,
) -> GeneSplicingGeometry:
    """Construct exact `{B_tilde, pair_B, P_perp}` geometry strictly from structural `sample` fields."""
    ...


def audit_v2_swap_equivariance(
    model: IsoGemmaCisTransV2,
    samples: Sequence[GeneLayerBSample],
    descriptors: Mapping[str, PerturbationDescriptor],
    donors: Mapping[tuple[str, str], DonorRetrievalFeatures],
    *,
    kd_records: Mapping[str, KdEfficacyRecord] | None = None,
    tol: float = ...,
    max_genes: int = ...,
) -> SwapEquivarianceReport:
    """Verify `< tol` (`1e-12`) `CPU float64` `0 <-> 1` site-swap and pair-reversal equivariance."""
    ...


def save_stage2d_checkpoint(
    path: str | Path,
    model: IsoGemmaCisTransV2,
    *,
    retriever_sha256: str = ...,
    vocab_sha256: str = ...,
    zero_delta_j: bool = ...,
    metadata: Mapping[str, object] | None = None,
) -> Stage2DCheckpointManifest:
    """Atomically save `IsoGemmaCisTransV2` state dict (`weights_only=True`) and SHA-256 manifest."""
    ...


def load_stage2d_checkpoint(
    path: str | Path,
    *,
    map_location: str = ...,
) -> tuple[IsoGemmaCisTransV2, Stage2DCheckpointManifest]:
    """Load and SHA-256-verify a `Stage 2-D` checkpoint strictly with `weights_only=True`."""
    ...


class Stage2DTrainer:
    """Trains `IsoGemmaCisTransV2` (and matched `J = 0` ablation) with Evidence Dropout and `val` early stopping."""

    config: Stage2DTrainConfig

    def __init__(self, config: Stage2DTrainConfig | None = None) -> None: ...

    def fit(
        self,
        model: IsoGemmaCisTransV2,
        train_dataset: Stage2Dataset,
        val_dataset: Stage2Dataset,
        train_descriptors: Mapping[str, PerturbationDescriptor],
        val_descriptors: Mapping[str, PerturbationDescriptor],
        train_donors: Mapping[tuple[str, str], DonorRetrievalFeatures],
        val_donors: Mapping[tuple[str, str], DonorRetrievalFeatures],
        *,
        train_kd_records: Mapping[str, KdEfficacyRecord] | None = None,
        val_kd_records: Mapping[str, KdEfficacyRecord] | None = None,
        train_emp_pi: Mapping[tuple[str, str], np.ndarray] | None = None,
        val_emp_pi: Mapping[tuple[str, str], np.ndarray] | None = None,
        checkpoint_path: str | Path | None = None,
        retriever_sha256: str = ...,
        vocab_sha256: str = ...,
        run_id: str = ...,
    ) -> Stage2DRunReport:
        """Train `model` strictly on `train_dataset`, early-stop on `val_dataset`, and verify swap equivariance."""
        ...
