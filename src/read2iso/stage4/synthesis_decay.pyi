"""Public interface stub for `read2iso.stage4.synthesis_decay` (`M16-T2`, `D037`/`D038`/`D045`/`D048`).

Implements:
  - Eq. 3 mass-action ODE trajectory `du/dt = alpha * psi - delta * u` and exact 4sU NTR steady-state inversion.
  - Plausible intermediate-path constraint audit (zero overshoot/negativity across `t >= 0`).
  - `ChronosPositionalCNN`: raw-sequence multi-scale 1D-CNN + k-mer residual skip for 240-nt 3'-UTRs (`Tria`)
    and 50-nt 5'-UTRs (`Penta`) on local Apple Silicon MPS/CPU.
  - `ResidualKineticMLP` & `Stage4KineticModel`: held-out `3h` and `FUCCI G2M` synthesis vs. decay recovery,
    orthogonal `GSE268768` ActD validation, within-gene pairwise contrast concordance, and de novo `val_chrom`
    prediction with `Chronos` 3'-UTR neural transfer.
  - `NmdExosomeDecayHead`: out-of-sample NMD/RNA-exosome perturbation direction refinement.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from read2iso.stage4.kinetics_data import ChronosDataset, NanoNascDataset

@dataclass(frozen=True)
class Eq3AnalyticalParams:
    """Parameters of Eq. 3 first-order isoform mass-action kinetics `du/dt = synth - delta * u`."""

    u0: float
    synth_rate: float
    decay_rate: float


@dataclass(frozen=True)
class PlausiblePathAuditReport:
    """Audit result verifying exact Eq. 3 positivity and monotone intermediate-path bounds."""

    n_trajectories: int
    n_timepoints: int
    violation_count: int
    max_bound_violation: float
    min_predicted_abundance: float
    passed: bool


@dataclass(frozen=True)
class ChronosCnnConfig:
    """Hyperparameters for `ChronosPositionalCNN` (local MPS/CPU, `0` cloud cost)."""

    seq_len: int
    kmer_dim: int = ...
    channels: int = ...
    kernel_sizes: tuple[int, ...] = ...
    hidden_dim: int = ...
    dropout: float = ...
    epochs: int = ...
    batch_size: int = ...
    lr: float = ...
    weight_decay: float = ...
    n_seeds: int = ...
    seed: int = ...
    prefer_mps: bool = ...


@dataclass(frozen=True)
class ChronosEvalSummary:
    """Held-out evaluation summary for `Chronos` `Tria` (3'-UTR) and `Penta` (5'-UTR) models."""

    tria_n_train: int
    tria_n_val: int
    tria_val_spearman_hepg2: float
    tria_val_spearman_mean47: float
    tria_dpcr_monotonicity_audit: PlausiblePathAuditReport
    penta_n_train: int
    penta_n_val: int
    penta_val_spearman_mean47: float
    penta_val_spearman_hepg2_all: float
    penta_val_spearman_hepg2_expressed: float
    penta_hepg2_nonzero_fraction: float
    device_used: str


@dataclass(frozen=True)
class ResidualKineticConfig:
    """Hyperparameters for `ResidualKineticMLP` synthesis/decay ensemble."""

    hidden_dim: int = ...
    depth: int = ...
    dropout: float = ...
    epochs: int = ...
    batch_size: int = ...
    lr: float = ...
    weight_decay: float = ...
    n_seeds: int = ...
    seed: int = ...


@dataclass(frozen=True)
class KineticEvalSummary:
    """Held-out `NanoNASC-seq`, `GSE268768` ActD, pairwise contrast, and de novo `val_chrom` metrics."""

    n_transcripts: int
    n_val_chrom: int
    r_delta_3h: float
    r_synth_3h: float
    r_delta_g2m: float
    r_synth_g2m: float
    r_delta_actd_orthogonal: float
    n_actd_evaluated: int
    r_delta_denovo_val_chrom: float
    r_synth_denovo_seq_only_val_chrom: float
    r_synth_denovo_steady_state_val_chrom: float
    pairwise_direction_accuracy: float
    pairwise_spearman_ntr_diff: float
    n_pairwise_evaluated: int
    plausible_path_audit: PlausiblePathAuditReport


@dataclass(frozen=True)
class NmdExosomeConfig:
    """Hyperparameters for `NmdExosomeDecayHead`."""

    hidden_dim: int = ...
    dropout: float = ...
    epochs: int = ...
    lr: float = ...
    weight_decay: float = ...
    seed: int = ...


@dataclass(frozen=True)
class NmdDirectionEvalSummary:
    """Out-of-sample NMD and RNA-exosome perturbation isoform-shift direction evaluation."""

    split_label: str
    n_contrasts_all: int
    n_contrasts_core_nmd: int
    n_contrasts_core_exosome: int
    raw_dir_acc_all: float
    stage4_dir_acc_all: float
    raw_dir_acc_core_nmd: float
    stage4_dir_acc_core_nmd: float
    raw_dir_acc_core_exosome: float
    stage4_dir_acc_core_exosome: float
    mean_jsd_raw: float
    mean_jsd_stage4: float


class ChronosPositionalCNN(nn.Module):
    """Multi-scale 1D-CNN on raw UTR sequences (4 one-hot + 1 positional channel) + k-mer residual skip."""

    def __init__(
        self,
        seq_len: int,
        kmer_dim: int,
        out_dim: int,
        *,
        channels: int = ...,
        kernel_sizes: tuple[int, ...] = ...,
        hidden_dim: int = ...,
        dropout: float = ...,
    ) -> None: ...

    def forward_features(self, x_seq_oh: torch.Tensor, x_kmer: torch.Tensor) -> torch.Tensor:
        """Return fused penultimate latent features of shape `(B, hidden_dim)`."""
        ...

    def forward(self, x_seq_oh: torch.Tensor, x_kmer: torch.Tensor) -> torch.Tensor:
        """Return predicted stability/decay targets of shape `(B, out_dim)`."""
        ...


class ResidualKineticMLP(nn.Module):
    """Compact residual MLP with LayerNorm, GELU, Dropout, and linear skip connection."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        depth: int = ...,
        dropout: float = ...,
    ) -> None: ...

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate hidden representation of shape `(B, hidden_dim)`."""
        ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return residual output plus direct linear skip of shape `(B, out_dim)`."""
        ...


class NmdExosomeDecayHead(nn.Module):
    """Per-isoform PyTorch residual head modulating Stage 2D shift logits for NMD/exosome perturbations."""

    def __init__(self, in_dim: int, *, hidden_dim: int = ..., dropout: float = ...) -> None: ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-isoform residual shift adjustment of shape `(..., K)`."""
        ...


class Stage4KineticModel:
    """Unified `Stage 4-A` kinetic predictor coupling `ChronosPositionalCNN` -> `ResidualKineticMLP`."""

    def __init__(
        self,
        *,
        tria_cfg: ChronosCnnConfig | None = None,
        penta_cfg: ChronosCnnConfig | None = None,
        kinetic_cfg: ResidualKineticConfig | None = None,
    ) -> None: ...

    def fit_and_evaluate(
        self,
        nanonasc: NanoNascDataset,
        chronos: ChronosDataset,
    ) -> tuple[ChronosEvalSummary, KineticEvalSummary, dict[str, np.ndarray]]:
        """Fit `Chronos` 3'/5'-UTR CNNs and `NanoNASC-seq` kinetic ensembles and return held-out audits."""
        ...


def eq3_trajectory(
    u0: np.ndarray | float,
    synth_rate: np.ndarray | float,
    decay_rate: np.ndarray | float,
    times: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Evaluate exact analytical Eq. 3 trajectory `u(t) = u_inf + (u0 - u_inf) * exp(-delta * t)`."""
    ...


def invert_4su_ntr_steady_state(
    ntr: np.ndarray | float,
    total_abundance: np.ndarray | float,
    pulse_hours: float,
    *,
    eps: float = ...,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert steady-state 4sU labeling: `delta = -ln(1 - NTR) / t_p`, `synth = delta * total_abundance`."""
    ...


def audit_plausible_intermediate_paths(
    u0: np.ndarray,
    synth_rate: np.ndarray,
    decay_rate: np.ndarray,
    times: np.ndarray | Sequence[float],
    *,
    tol: float = ...,
) -> PlausiblePathAuditReport:
    """Verify Eq. 3 trajectories satisfy `u(t) >= 0` and `min(u0, u_inf) <= u(t) <= max(u0, u_inf)`."""
    ...


def encode_utr_one_hot_positional(
    sequences: Sequence[str],
    seq_len: int,
    *,
    align_right: bool = ...,
) -> np.ndarray:
    """Encode DNA/RNA strings into float32 array of shape `(N, 5, seq_len)` (4 one-hot bases + position ramp)."""
    ...


def fit_eval_chronos_utr_models(
    chronos: ChronosDataset,
    *,
    tria_cfg: ChronosCnnConfig | None = None,
    penta_cfg: ChronosCnnConfig | None = None,
) -> tuple[ChronosEvalSummary, tuple[ChronosPositionalCNN, ...], np.ndarray, np.ndarray]:
    """Train & evaluate `ChronosPositionalCNN` on `Tria` (3'-UTR) and `Penta` (5'-UTR) held-out splits.

    Returns `(summary, tria_models, tria_kmer_mu, tria_kmer_sd)` for downstream `NanoNASC-seq` transfer.
    """
    ...


def fit_eval_nanonasc_kinetics(
    nanonasc: NanoNascDataset,
    *,
    tria_transfer_preds: np.ndarray | None = None,
    tria_transfer_latents: np.ndarray | None = None,
    cfg: ResidualKineticConfig | None = None,
) -> tuple[KineticEvalSummary, dict[str, np.ndarray]]:
    """Train & evaluate `ResidualKineticMLP` on held-out `3h`, `FUCCI G2M`, `ActD`, `Pairwise`, and `val_chrom`."""
    ...


def fit_predict_nmd_exosome_direction(
    train_records: Sequence[Mapping[str, object]],
    eval_records: Sequence[Mapping[str, object]],
    *,
    cfg: NmdExosomeConfig | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Fit `NmdExosomeDecayHead` on `train_records` and return refined `delta_eta` arrays for `eval_records`."""
    ...
