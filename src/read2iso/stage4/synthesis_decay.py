"""Stage 4-A synthesis vs. decay kinetics, Chronos positional 1D-CNN, and NMD/exosome decay head (`M16-T2`).

Implements `read2iso.stage4.synthesis_decay` matching `src/read2iso/stage4/synthesis_decay.pyi`
(`D037`/`D038`/`D045`/`D048`):
  - Exact Eq. 3 first-order mass-action ODE trajectory `du/dt = alpha * psi - delta * u`,
    exact 4sU NTR steady-state inversion, and plausible intermediate-path constraint audit.
  - `ChronosPositionalCNN`: raw-sequence multi-scale 1D-CNN (4 one-hot bases + positional ramp)
    with k-mer residual skip trained on local Apple Silicon MPS/CPU (`0` cloud cost).
  - `ResidualKineticMLP` & `Stage4KineticModel`: held-out `3h` and `FUCCI G2M` synthesis vs. decay
    recovery, orthogonal `GSE268768` ActD validation, within-gene pairwise contrast concordance,
    and de novo `val_chrom` prediction with `Chronos` 3'-UTR neural transfer.
  - `NmdExosomeDecayHead`: per-isoform residual head modulating Stage 2D shift logits for
    NMD and RNA-exosome perturbations.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import rankdata, spearmanr

if TYPE_CHECKING:
    from read2iso.stage4.kinetics_data import ChronosDataset, NanoNascDataset

_DEFAULT_TRIA_SEQ_LEN: int = 240
_DEFAULT_PENTA_SEQ_LEN: int = 50
_DEFAULT_AUDIT_TIMES: tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0)
_DEFAULT_DPCR_TIMES: tuple[float, ...] = (0.0, 2.0, 4.0, 8.0, 12.0, 24.0)

_BASE_LUT = np.full(256, -1, dtype=np.int8)
_BASE_LUT[ord("A")] = 0
_BASE_LUT[ord("a")] = 0
_BASE_LUT[ord("C")] = 1
_BASE_LUT[ord("c")] = 1
_BASE_LUT[ord("G")] = 2
_BASE_LUT[ord("g")] = 2
_BASE_LUT[ord("T")] = 3
_BASE_LUT[ord("t")] = 3
_BASE_LUT[ord("U")] = 3
_BASE_LUT[ord("u")] = 3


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
    kmer_dim: int = 92
    channels: int = 64
    kernel_sizes: tuple[int, ...] = (5, 7, 9)
    hidden_dim: int = 128
    dropout: float = 0.25
    epochs: int = 35
    batch_size: int = 256
    lr: float = 1.5e-3
    weight_decay: float = 0.03
    n_seeds: int = 2
    seed: int = 100
    prefer_mps: bool = True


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

    hidden_dim: int = 96
    depth: int = 2
    dropout: float = 0.30
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1.5e-3
    weight_decay: float = 0.06
    n_seeds: int = 3
    seed: int = 100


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

    hidden_dim: int = 32
    dropout: float = 0.2
    epochs: int = 25
    lr: float = 3e-3
    weight_decay: float = 0.05
    seed: int = 0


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


def _best_group_count(channels: int, max_groups: int = 8) -> int:
    for g in range(min(channels, max_groups), 0, -1):
        if channels % g == 0:
            return g
    return 1


def _select_cnn_device(prefer_mps: bool) -> torch.device:
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    mask = np.isfinite(x_arr) & np.isfinite(y_arr)
    if int(np.sum(mask)) < 2:
        return 0.0
    xv = x_arr[mask]
    yv = y_arr[mask]
    if float(np.std(xv)) <= 0.0 or float(np.std(yv)) <= 0.0:
        return 0.0
    r, _ = spearmanr(xv, yv)
    return float(r) if np.isfinite(r) else 0.0


def _safe_spearman_sum(pred: np.ndarray, target: np.ndarray) -> float:
    total = 0.0
    for j in range(target.shape[1]):
        total += _safe_spearman(pred[:, j], target[:, j])
    return total


def _rank_normalize_columns(y: np.ndarray) -> np.ndarray:
    n = y.shape[0]
    if n <= 1:
        return np.zeros_like(y, dtype=np.float64)
    return np.stack(
        [((rankdata(y[:, j]) - 0.5) / float(n) - 0.5) / 0.2886751345948129 for j in range(y.shape[1])],
        axis=1,
    )


def _strip_version(tid: str) -> str:
    return tid.split(".", 1)[0]


def eq3_trajectory(
    u0: np.ndarray | float,
    synth_rate: np.ndarray | float,
    decay_rate: np.ndarray | float,
    times: np.ndarray | Sequence[float],
) -> np.ndarray:
    """Evaluate exact analytical Eq. 3 trajectory `u(t) = u_inf + (u0 - u_inf) * exp(-delta * t)`."""
    t_arr = np.asarray(times, dtype=np.float64)
    if t_arr.ndim != 1 or t_arr.size == 0:
        raise ValueError(f"times must be a non-empty 1-D sequence, got shape {t_arr.shape}.")
    if not np.all(np.isfinite(t_arr)) or bool(np.any(t_arr < 0.0)):
        raise ValueError("times must contain only finite non-negative values.")

    u0_arr = np.asarray(u0, dtype=np.float64)
    synth_arr = np.asarray(synth_rate, dtype=np.float64)
    decay_arr = np.asarray(decay_rate, dtype=np.float64)
    u0_b, synth_b, decay_b = np.broadcast_arrays(u0_arr, synth_arr, decay_arr)

    if u0_b.size == 0:
        raise ValueError("u0, synth_rate, and decay_rate must be non-empty.")
    if not (np.all(np.isfinite(u0_b)) and np.all(np.isfinite(synth_b)) and np.all(np.isfinite(decay_b))):
        raise ValueError("u0, synth_rate, and decay_rate must contain only finite values.")
    if bool(np.any(u0_b < 0.0)):
        raise ValueError("u0 must be non-negative (>= 0).")
    if bool(np.any(synth_b < 0.0)):
        raise ValueError("synth_rate must be non-negative (>= 0).")
    if bool(np.any(decay_b <= 0.0)):
        raise ValueError("decay_rate must be strictly positive (> 0).")

    u_inf = synth_b / decay_b
    dt = decay_b[..., None] * t_arr
    decay_factor = np.exp(-dt)
    one_minus_decay = -np.expm1(-dt)
    u0_e = u0_b[..., None]
    u_inf_e = u_inf[..., None]
    traj = np.where(u0_e == u_inf_e, u_inf_e, u0_e * decay_factor + u_inf_e * one_minus_decay)
    return np.ascontiguousarray(traj, dtype=np.float64)


def invert_4su_ntr_steady_state(
    ntr: np.ndarray | float,
    total_abundance: np.ndarray | float,
    pulse_hours: float,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert steady-state 4sU labeling: `delta = -ln(1 - NTR) / t_p`, `synth = delta * total_abundance`."""
    t_p = float(pulse_hours)
    if not math.isfinite(t_p) or t_p <= 0.0:
        raise ValueError(f"pulse_hours must be finite and strictly positive, got {pulse_hours!r}.")
    eps_f = float(eps)
    if not math.isfinite(eps_f) or eps_f <= 0.0 or eps_f >= 0.5:
        raise ValueError(f"eps must be finite and in (0, 0.5), got {eps!r}.")

    ntr_arr = np.asarray(ntr, dtype=np.float64)
    tot_arr = np.asarray(total_abundance, dtype=np.float64)
    ntr_b, tot_b = np.broadcast_arrays(ntr_arr, tot_arr)

    if ntr_b.size == 0:
        raise ValueError("ntr and total_abundance must be non-empty.")
    if not np.all(np.isfinite(ntr_b)) or bool(np.any((ntr_b < 0.0) | (ntr_b > 1.0))):
        raise ValueError("ntr must be finite and within [0, 1].")
    if not np.all(np.isfinite(tot_b)) or bool(np.any(tot_b <= 0.0)):
        raise ValueError("total_abundance must be finite and strictly positive (> 0).")

    ntr_clipped = np.clip(ntr_b, eps_f, 1.0 - eps_f)
    delta = np.asarray(-np.log1p(-ntr_clipped) / t_p, dtype=np.float64)
    synth = np.asarray(delta * tot_b, dtype=np.float64)
    return delta, synth


def audit_plausible_intermediate_paths(
    u0: np.ndarray,
    synth_rate: np.ndarray,
    decay_rate: np.ndarray,
    times: np.ndarray | Sequence[float],
    *,
    tol: float = 1e-9,
) -> PlausiblePathAuditReport:
    """Verify Eq. 3 trajectories satisfy `u(t) >= 0` and `min(u0, u_inf) <= u(t) <= max(u0, u_inf)`."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f < 0.0:
        raise ValueError(f"tol must be finite and non-negative, got {tol!r}.")

    traj = eq3_trajectory(u0, synth_rate, decay_rate, times)
    u0_b, synth_b, decay_b = np.broadcast_arrays(
        np.asarray(u0, dtype=np.float64),
        np.asarray(synth_rate, dtype=np.float64),
        np.asarray(decay_rate, dtype=np.float64),
    )
    u_inf_flat = (synth_b / decay_b).reshape(-1)
    u0_flat = u0_b.reshape(-1)
    n_time = int(traj.shape[-1])
    traj_2d = traj.reshape(-1, n_time)
    n_traj = int(traj_2d.shape[0])

    lo = np.minimum(u0_flat, u_inf_flat)[:, None]
    hi = np.maximum(u0_flat, u_inf_flat)[:, None]

    neg_viol = np.maximum(0.0, -traj_2d)
    lo_viol = np.maximum(0.0, lo - traj_2d)
    hi_viol = np.maximum(0.0, traj_2d - hi)
    bound_viol = np.maximum(np.maximum(neg_viol, lo_viol), hi_viol)

    viol_mask = (traj_2d < -tol_f) | (traj_2d < lo - tol_f) | (traj_2d > hi + tol_f)
    violation_count = int(np.sum(viol_mask))
    max_bound_violation = float(np.max(bound_viol)) if bound_viol.size > 0 else 0.0
    min_predicted_abundance = float(np.min(traj_2d)) if traj_2d.size > 0 else 0.0
    passed = (violation_count == 0) and (min_predicted_abundance >= -tol_f)

    return PlausiblePathAuditReport(
        n_trajectories=n_traj,
        n_timepoints=n_time,
        violation_count=violation_count,
        max_bound_violation=max_bound_violation,
        min_predicted_abundance=min_predicted_abundance,
        passed=passed,
    )


def encode_utr_one_hot_positional(
    sequences: Sequence[str],
    seq_len: int,
    *,
    align_right: bool = True,
) -> np.ndarray:
    """Encode DNA/RNA strings into float32 array of shape `(N, 5, seq_len)` (4 one-hot bases + position ramp)."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be strictly positive, got {seq_len}.")

    n_seq = len(sequences)
    out = np.zeros((n_seq, 5, seq_len), dtype=np.float32)
    if n_seq == 0:
        return out

    pos_ramp = np.linspace(0.0, 1.0, seq_len, dtype=np.float32)
    out[:, 4, :] = pos_ramp[None, :]

    for i, raw_seq in enumerate(sequences):
        if not raw_seq:
            continue
        sub = raw_seq[-seq_len:] if align_right else raw_seq[:seq_len]
        raw_bytes = np.frombuffer(sub.encode("ascii", errors="ignore"), dtype=np.uint8)
        if raw_bytes.size == 0:
            continue
        if raw_bytes.size > seq_len:
            raw_bytes = raw_bytes[-seq_len:] if align_right else raw_bytes[:seq_len]
        codes = _BASE_LUT[raw_bytes]
        offset = seq_len - raw_bytes.size if align_right else 0
        valid = codes >= 0
        if np.any(valid):
            pos_idx = np.nonzero(valid)[0] + offset
            out[i, codes[valid], pos_idx] = 1.0

    return out


class ChronosPositionalCNN(nn.Module):
    """Multi-scale 1D-CNN on raw UTR sequences (4 one-hot + 1 positional channel) + k-mer residual skip."""

    def __init__(
        self,
        seq_len: int,
        kmer_dim: int,
        out_dim: int,
        *,
        channels: int = 64,
        kernel_sizes: tuple[int, ...] = (5, 7, 9),
        hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if seq_len <= 0:
            raise ValueError(f"seq_len must be > 0, got {seq_len}.")
        if kmer_dim < 0:
            raise ValueError(f"kmer_dim must be >= 0, got {kmer_dim}.")
        if out_dim <= 0:
            raise ValueError(f"out_dim must be > 0, got {out_dim}.")
        if channels <= 0 or hidden_dim <= 0:
            raise ValueError(f"channels and hidden_dim must be > 0, got {channels}, {hidden_dim}.")
        if not kernel_sizes or any(k <= 0 for k in kernel_sizes):
            raise ValueError(f"kernel_sizes must be a non-empty tuple of positive ints, got {kernel_sizes}.")

        self.seq_len = int(seq_len)
        self.kmer_dim = int(kmer_dim)
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)

        num_groups = _best_group_count(channels)
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv1d(5, channels, kernel_size=k, padding=k // 2),
                    nn.GroupNorm(num_groups, channels),
                    nn.GELU(),
                    nn.Conv1d(channels, channels, kernel_size=3, padding=1),
                    nn.GroupNorm(num_groups, channels),
                    nn.GELU(),
                )
                for k in kernel_sizes
            ]
        )

        fused_in = 2 * channels * len(kernel_sizes) + kmer_dim
        self.fuse_in = nn.Sequential(
            nn.Linear(fused_in, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fuse_res = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, out_dim)
        self.kmer_skip: nn.Linear | None = nn.Linear(kmer_dim, out_dim) if kmer_dim > 0 else None

    def forward_features(self, x_seq_oh: torch.Tensor, x_kmer: torch.Tensor) -> torch.Tensor:
        """Return fused penultimate latent features of shape `(B, hidden_dim)`."""
        pooled: list[torch.Tensor] = []
        for branch in self.branches:
            feat = branch(x_seq_oh)
            pooled.append(feat.max(dim=-1).values)
            pooled.append(feat.mean(dim=-1))
        if self.kmer_dim > 0:
            pooled.append(x_kmer)
        fused = torch.cat(pooled, dim=-1)
        h0 = self.fuse_in(fused)
        return self.act(h0 + self.fuse_res(h0))

    def forward(self, x_seq_oh: torch.Tensor, x_kmer: torch.Tensor) -> torch.Tensor:
        """Return predicted stability/decay targets of shape `(B, out_dim)`."""
        out = self.head(self.forward_features(x_seq_oh, x_kmer))
        if self.kmer_skip is not None:
            out = out + self.kmer_skip(x_kmer)
        return out


class ResidualKineticMLP(nn.Module):
    """Compact residual MLP with LayerNorm, GELU, Dropout, and linear skip connection."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        depth: int = 2,
        dropout: float = 0.30,
    ) -> None:
        super().__init__()
        if in_dim <= 0 or hidden_dim <= 0 or out_dim <= 0:
            raise ValueError(f"in_dim, hidden_dim, out_dim must be > 0, got {(in_dim, hidden_dim, out_dim)}.")
        if depth < 0:
            raise ValueError(f"depth must be >= 0, got {depth}.")

        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)

        self.inp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                )
                for _ in range(depth)
            ]
        )
        self.act = nn.GELU()
        self.head = nn.Linear(hidden_dim, out_dim)
        self.skip = nn.Linear(in_dim, out_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return penultimate hidden representation of shape `(B, hidden_dim)`."""
        h = self.inp(x)
        for blk in self.blocks:
            h = self.act(h + blk(h))
        return h

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return residual output plus direct linear skip of shape `(B, out_dim)`."""
        return self.head(self.forward_features(x)) + self.skip(x)


class NmdExosomeDecayHead(nn.Module):
    """Per-isoform PyTorch residual head modulating Stage 2D shift logits for NMD/exosome perturbations."""

    def __init__(self, in_dim: int, *, hidden_dim: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        if in_dim <= 0 or hidden_dim <= 0:
            raise ValueError(f"in_dim and hidden_dim must be > 0, got {(in_dim, hidden_dim)}.")
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-isoform residual shift adjustment of shape `(..., K)`."""
        return self.net(x).squeeze(-1)


def _predict_cnn_batched(
    model: ChronosPositionalCNN,
    x_oh: np.ndarray,
    x_kmer: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 512,
    aux_head: nn.Linear | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    if aux_head is not None:
        aux_head.eval()
    n = x_oh.shape[0]
    if n == 0:
        return (
            np.zeros((0, model.out_dim), dtype=np.float64),
            np.zeros((0, model.hidden_dim), dtype=np.float64),
        )
    preds_parts: list[np.ndarray] = []
    feats_parts: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb_oh = torch.tensor(x_oh[start:end], dtype=torch.float32, device=device)
            xb_km = torch.tensor(x_kmer[start:end], dtype=torch.float32, device=device)
            h = model.forward_features(xb_oh, xb_km)
            out = model.head(h)
            if model.kmer_skip is not None:
                out = out + model.kmer_skip(xb_km)
            out_np = out.detach().cpu().numpy().astype(np.float64)
            if aux_head is not None:
                p_pos = torch.sigmoid(aux_head(h)).detach().cpu().numpy().ravel().astype(np.float64)
                out_np[:, 0] = 0.65 * out_np[:, 0] + 0.35 * p_pos
            preds_parts.append(out_np)
            feats_parts.append(h.detach().cpu().numpy().astype(np.float64))
    return np.concatenate(preds_parts, axis=0), np.concatenate(feats_parts, axis=0)


def _train_single_chronos_cnn(
    x_oh_tr: np.ndarray,
    x_km_norm_tr: np.ndarray,
    y_tr_raw: np.ndarray,
    x_oh_tr_t: torch.Tensor,
    x_km_tr_t: torch.Tensor,
    y_tr_t: torch.Tensor,
    y_bin_tr_t: torch.Tensor | None,
    x_oh_va: np.ndarray,
    x_km_norm_va: np.ndarray,
    cfg: ChronosCnnConfig,
    *,
    kmer_dim: int,
    seed: int,
    device: torch.device,
    zero_inflated_col0: bool,
) -> tuple[np.ndarray, ChronosPositionalCNN]:
    n_tr_total = int(x_oh_tr.shape[0])
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_tr_total)
    if n_tr_total >= 4:
        n_iv = min(max(int(round(0.10 * n_tr_total)), 1), max(1, n_tr_total // 3))
        iv_local, fit_local = perm[:n_iv], perm[n_iv:]
    else:
        iv_local, fit_local = perm, perm

    model = ChronosPositionalCNN(
        seq_len=cfg.seq_len,
        kmer_dim=kmer_dim,
        out_dim=2,
        channels=cfg.channels,
        kernel_sizes=cfg.kernel_sizes,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
    ).to(device)
    aux_head = nn.Linear(cfg.hidden_dim, 1).to(device) if zero_inflated_col0 else None
    params = list(model.parameters()) + (list(aux_head.parameters()) if aux_head is not None else [])
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    crit = nn.HuberLoss(delta=1.0)
    bce = nn.BCEWithLogitsLoss()

    fit_idx_t = torch.as_tensor(fit_local, dtype=torch.long, device=device)
    x_oh_fit_t, x_km_fit_t, y_fit_t = x_oh_tr_t[fit_idx_t], x_km_tr_t[fit_idx_t], y_tr_t[fit_idx_t]
    y_bin_fit_t = y_bin_tr_t[fit_idx_t] if y_bin_tr_t is not None else None
    x_oh_iv, x_km_iv, y_iv_raw = x_oh_tr[iv_local], x_km_norm_tr[iv_local], y_tr_raw[iv_local]

    best_score = -1e9
    best_state: dict[str, torch.Tensor] | None = None
    best_aux_state: dict[str, torch.Tensor] | None = None
    n_fit = fit_local.size
    batch_sz = max(1, min(cfg.batch_size, n_fit))
    eval_every = max(1, min(5, max(cfg.epochs // 4, 1)))

    for ep in range(max(cfg.epochs, 1)):
        model.train()
        if aux_head is not None:
            aux_head.train()
        order = torch.as_tensor(rng.permutation(n_fit), dtype=torch.long, device=device)
        for start in range(0, n_fit, batch_sz):
            b_idx = order[start : start + batch_sz]
            xb_oh, xb_km, yb = x_oh_fit_t[b_idx], x_km_fit_t[b_idx], y_fit_t[b_idx]
            opt.zero_grad(set_to_none=True)
            h = model.forward_features(xb_oh, xb_km)
            out = model.head(h) + (model.kmer_skip(xb_km) if model.kmer_skip is not None else 0.0)
            loss = crit(out, yb)
            if aux_head is not None and y_bin_fit_t is not None:
                loss = loss + 0.3 * bce(aux_head(h), y_bin_fit_t[b_idx])
            loss.backward()
            opt.step()
        sched.step()

        if (ep + 1) % eval_every == 0 or ep == cfg.epochs - 1:
            piv, _ = _predict_cnn_batched(
                model, x_oh_iv, x_km_iv, device=device, batch_size=max(batch_sz, 256), aux_head=aux_head
            )
            score = _safe_spearman_sum(piv, y_iv_raw)
            if score >= best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if aux_head is not None:
                    best_aux_state = {k: v.detach().cpu().clone() for k, v in aux_head.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    if aux_head is not None and best_aux_state is not None:
        aux_head.load_state_dict(best_aux_state)

    pva, _ = _predict_cnn_batched(
        model, x_oh_va, x_km_norm_va, device=device, batch_size=max(batch_sz, 256), aux_head=aux_head
    )
    return pva, model.to(torch.device("cpu")).eval()


def _fit_chronos_cnn_ensemble(
    sequences: Sequence[str],
    x_kmer: np.ndarray,
    y_hepg2: np.ndarray,
    y_mean: np.ndarray,
    is_val: np.ndarray,
    cfg: ChronosCnnConfig,
    *,
    align_right: bool,
    zero_inflated_col0: bool,
) -> tuple[np.ndarray, tuple[ChronosPositionalCNN, ...], np.ndarray, np.ndarray, str]:
    x_km_all = np.asarray(x_kmer, dtype=np.float64)
    y_hg_all = np.asarray(y_hepg2, dtype=np.float64).ravel()
    y_mn_all = np.asarray(y_mean, dtype=np.float64).ravel()
    val_mask = np.asarray(is_val, dtype=bool).ravel()

    finite_y = np.isfinite(y_hg_all) & np.isfinite(y_mn_all)
    tr_idx_all = np.nonzero((~val_mask) & finite_y)[0]
    va_idx_all = np.nonzero(val_mask & finite_y)[0]
    if tr_idx_all.size == 0:
        raise ValueError("Chronos training split has zero finite rows.")

    x_oh_all = encode_utr_one_hot_positional(sequences, cfg.seq_len, align_right=align_right)
    x_km_tr_raw = x_km_all[tr_idx_all]
    kmer_mu = np.mean(x_km_tr_raw, axis=0)
    kmer_sd_raw = np.std(x_km_tr_raw, axis=0)
    kmer_sd = np.where(kmer_sd_raw > 1e-8, kmer_sd_raw, 1.0)

    x_km_norm_tr = ((x_km_tr_raw - kmer_mu[None, :]) / kmer_sd[None, :]).astype(np.float32)
    x_km_norm_va = (
        ((x_km_all[va_idx_all] - kmer_mu[None, :]) / kmer_sd[None, :]).astype(np.float32)
        if va_idx_all.size > 0
        else np.zeros((0, x_km_all.shape[1]), dtype=np.float32)
    )
    x_oh_tr, x_oh_va = x_oh_all[tr_idx_all], x_oh_all[va_idx_all]
    y_tr_raw = np.stack([y_hg_all[tr_idx_all], y_mn_all[tr_idx_all]], axis=1)
    y_tr_norm = _rank_normalize_columns(y_tr_raw).astype(np.float32)
    is_pos_col0 = (y_tr_raw[:, 0] > 0.0).astype(np.float32) if zero_inflated_col0 else None

    device = _select_cnn_device(cfg.prefer_mps)
    x_oh_tr_t = torch.from_numpy(x_oh_tr).to(device=device, dtype=torch.float32)
    x_km_tr_t = torch.from_numpy(x_km_norm_tr).to(device=device, dtype=torch.float32)
    y_tr_t = torch.from_numpy(y_tr_norm).to(device=device, dtype=torch.float32)
    y_bin_tr_t = (
        torch.from_numpy(is_pos_col0[:, None]).to(device=device, dtype=torch.float32)
        if is_pos_col0 is not None
        else None
    )

    models: list[ChronosPositionalCNN] = []
    val_preds: list[np.ndarray] = []
    for seed_offset in range(max(cfg.n_seeds, 1)):
        pva, model = _train_single_chronos_cnn(
            x_oh_tr,
            x_km_norm_tr,
            y_tr_raw,
            x_oh_tr_t,
            x_km_tr_t,
            y_tr_t,
            y_bin_tr_t,
            x_oh_va,
            x_km_norm_va,
            cfg,
            kmer_dim=int(x_km_all.shape[1]),
            seed=cfg.seed + seed_offset,
            device=device,
            zero_inflated_col0=zero_inflated_col0,
        )
        val_preds.append(pva)
        models.append(model)

    mean_val_pred = np.mean(val_preds, axis=0) if val_preds else np.zeros((va_idx_all.size, 2), dtype=np.float64)
    return mean_val_pred, tuple(models), kmer_mu, kmer_sd, device.type


def fit_eval_chronos_utr_models(
    chronos: ChronosDataset,
    *,
    tria_cfg: ChronosCnnConfig | None = None,
    penta_cfg: ChronosCnnConfig | None = None,
) -> tuple[ChronosEvalSummary, tuple[ChronosPositionalCNN, ...], np.ndarray, np.ndarray]:
    """Train & evaluate `ChronosPositionalCNN` on `Tria` (3'-UTR) and `Penta` (5'-UTR) held-out splits.

    Returns `(summary, tria_models, tria_kmer_mu, tria_kmer_sd)` for downstream `NanoNASC-seq` transfer.
    """
    tria_x_kmer = np.asarray(chronos.tria_x_kmer, dtype=np.float64)
    penta_x_kmer = np.asarray(chronos.penta_x_kmer, dtype=np.float64)

    eff_tria_cfg = tria_cfg or ChronosCnnConfig(
        seq_len=_DEFAULT_TRIA_SEQ_LEN,
        kmer_dim=int(tria_x_kmer.shape[1]),
    )
    eff_penta_cfg = penta_cfg or ChronosCnnConfig(
        seq_len=_DEFAULT_PENTA_SEQ_LEN,
        kmer_dim=int(penta_x_kmer.shape[1]),
    )

    pred_tria_val, tria_models, tria_kmer_mu, tria_kmer_sd, tria_dev = _fit_chronos_cnn_ensemble(
        chronos.tria_sequences,
        tria_x_kmer,
        chronos.tria_y_hepg2,
        chronos.tria_y_mean,
        chronos.tria_is_val,
        eff_tria_cfg,
        align_right=True,
        zero_inflated_col0=False,
    )

    pred_penta_val, _, _, _, penta_dev = _fit_chronos_cnn_ensemble(
        chronos.penta_sequences,
        penta_x_kmer,
        chronos.penta_y_hepg2,
        chronos.penta_y_mean,
        chronos.penta_is_val,
        eff_penta_cfg,
        align_right=False,
        zero_inflated_col0=True,
    )

    tria_val_mask = np.asarray(chronos.tria_is_val, dtype=bool).ravel()
    tria_y_hg = np.asarray(chronos.tria_y_hepg2, dtype=np.float64).ravel()
    tria_y_mn = np.asarray(chronos.tria_y_mean, dtype=np.float64).ravel()
    tria_fin = np.isfinite(tria_y_hg) & np.isfinite(tria_y_mn)
    tria_va_fin = tria_val_mask & tria_fin
    tria_tr_fin = (~tria_val_mask) & tria_fin

    tria_r_hg = _safe_spearman(pred_tria_val[:, 0], tria_y_hg[tria_va_fin]) if pred_tria_val.shape[0] > 0 else 0.0
    tria_r_mn = _safe_spearman(pred_tria_val[:, 1], tria_y_mn[tria_va_fin]) if pred_tria_val.shape[0] > 0 else 0.0

    # Audit Tria dPCR Eq. 3 intermediate-path monotonicity
    dpcr_times = (
        np.asarray(chronos.tria_dpcr_times_hours, dtype=np.float64)
        if len(chronos.tria_dpcr_times_hours) > 0
        else np.asarray(_DEFAULT_DPCR_TIMES, dtype=np.float64)
    )
    dpcr_times = dpcr_times[np.isfinite(dpcr_times) & (dpcr_times >= 0.0)]
    if dpcr_times.size == 0:
        dpcr_times = np.asarray(_DEFAULT_DPCR_TIMES, dtype=np.float64)

    dpcr_counts = np.asarray(chronos.tria_dpcr_hepg2_counts, dtype=np.float64)
    n_tria = tria_y_hg.size
    if dpcr_counts.ndim == 2 and dpcr_counts.shape[0] == n_tria and dpcr_counts.shape[1] >= 1:
        c0 = dpcr_counts[:, 0]
        u0_dpcr = np.where(np.isfinite(c0) & (c0 >= 0.0), c0, 1.0)
    else:
        u0_dpcr = np.ones(n_tria, dtype=np.float64)

    finite_hg = np.isfinite(tria_y_hg)
    if np.any(finite_hg):
        y_for_delta = tria_y_hg[finite_hg]
        delta_dpcr = np.where(y_for_delta > 1e-4, y_for_delta, np.exp(np.clip(y_for_delta, -10.0, 2.0)))
        u0_audit = u0_dpcr[finite_hg]
    else:
        delta_dpcr = np.ones(1, dtype=np.float64)
        u0_audit = np.ones(1, dtype=np.float64)
    synth_audit = np.zeros_like(u0_audit, dtype=np.float64)
    dpcr_audit = audit_plausible_intermediate_paths(u0_audit, synth_audit, delta_dpcr, dpcr_times)

    penta_val_mask = np.asarray(chronos.penta_is_val, dtype=bool).ravel()
    penta_y_hg = np.asarray(chronos.penta_y_hepg2, dtype=np.float64).ravel()
    penta_y_mn = np.asarray(chronos.penta_y_mean, dtype=np.float64).ravel()
    penta_fin = np.isfinite(penta_y_hg) & np.isfinite(penta_y_mn)
    penta_va_fin = penta_val_mask & penta_fin
    penta_tr_fin = (~penta_val_mask) & penta_fin

    penta_hg_va = penta_y_hg[penta_va_fin]
    penta_mn_va = penta_y_mn[penta_va_fin]
    penta_r_mn = _safe_spearman(pred_penta_val[:, 1], penta_mn_va) if pred_penta_val.shape[0] > 0 else 0.0
    penta_r_hg_all = _safe_spearman(pred_penta_val[:, 0], penta_hg_va) if pred_penta_val.shape[0] > 0 else 0.0
    expr_mask = penta_hg_va > 0.0
    penta_nonzero_frac = float(np.mean(expr_mask)) if penta_hg_va.size > 0 else 0.0
    penta_r_hg_expr = (
        _safe_spearman(pred_penta_val[expr_mask, 0], penta_hg_va[expr_mask])
        if int(np.sum(expr_mask)) >= 2
        else 0.0
    )

    device_used = "mps" if (tria_dev == "mps" or penta_dev == "mps") else "cpu"

    summary = ChronosEvalSummary(
        tria_n_train=int(np.sum(tria_tr_fin)),
        tria_n_val=int(np.sum(tria_va_fin)),
        tria_val_spearman_hepg2=tria_r_hg,
        tria_val_spearman_mean47=tria_r_mn,
        tria_dpcr_monotonicity_audit=dpcr_audit,
        penta_n_train=int(np.sum(penta_tr_fin)),
        penta_n_val=int(np.sum(penta_va_fin)),
        penta_val_spearman_mean47=penta_r_mn,
        penta_val_spearman_hepg2_all=penta_r_hg_all,
        penta_val_spearman_hepg2_expressed=penta_r_hg_expr,
        penta_hepg2_nonzero_fraction=penta_nonzero_frac,
        device_used=device_used,
    )
    return summary, tria_models, tria_kmer_mu, tria_kmer_sd


def _fit_resmlp_ensemble(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_eval: np.ndarray,
    *,
    hidden_dim: int = 96,
    depth: int = 2,
    dropout: float = 0.30,
    epochs: int = 50,
    lr: float = 1.5e-3,
    weight_decay: float = 0.06,
    batch_size: int = 256,
    n_seeds: int = 3,
    base_seed: int = 100,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cpu")
    n_tr = x_tr.shape[0]
    if n_tr == 0:
        raise ValueError("Cannot train ResidualKineticMLP on empty training set.")

    mu = np.mean(x_tr, axis=0, keepdims=True)
    sd_raw = np.std(x_tr, axis=0, keepdims=True)
    sd = np.where(sd_raw > 1e-8, sd_raw, 1.0)
    z_all = (x_tr - mu) / sd
    z_ev = torch.tensor((x_eval - mu) / sd, dtype=torch.float32, device=device)

    ymu = np.mean(y_tr, axis=0, keepdims=True)
    ysd_raw = np.std(y_tr, axis=0, keepdims=True)
    ysd = np.where(ysd_raw > 1e-8, ysd_raw, 1.0)
    y_norm = (y_tr - ymu) / ysd

    preds_ev: list[np.ndarray] = []
    feats_ev: list[np.ndarray] = []
    eval_every = max(1, min(5, max(epochs // 4, 1)))

    for seed_offset in range(max(n_seeds, 1)):
        seed = base_seed + seed_offset
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_tr)

        if n_tr >= 6:
            n_iv = min(max(int(round(0.15 * n_tr)), 1), max(1, n_tr // 3))
            iv_idx, fit_idx = perm[:n_iv], perm[n_iv:]
        else:
            iv_idx, fit_idx = perm, perm

        z_fit = torch.tensor(z_all[fit_idx], dtype=torch.float32, device=device)
        y_fit = torch.tensor(y_norm[fit_idx], dtype=torch.float32, device=device)
        z_iv = torch.tensor(z_all[iv_idx], dtype=torch.float32, device=device)
        y_iv_raw = y_tr[iv_idx]

        model = ResidualKineticMLP(
            in_dim=x_tr.shape[1],
            hidden_dim=hidden_dim,
            out_dim=y_tr.shape[1],
            depth=depth,
            dropout=dropout,
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        crit = nn.HuberLoss(delta=1.0)

        best_score = -1e9
        best_state: dict[str, torch.Tensor] | None = None
        n_fit = len(fit_idx)
        bs = max(1, min(batch_size, n_fit))

        for ep in range(max(epochs, 1)):
            model.train()
            p = torch.randperm(n_fit, device=device)
            for i in range(0, n_fit, bs):
                idx = p[i : i + bs]
                opt.zero_grad()
                loss = crit(model(z_fit[idx]), y_fit[idx])
                loss.backward()
                opt.step()
            sched.step()

            if (ep + 1) % eval_every == 0 or ep == epochs - 1:
                model.eval()
                with torch.no_grad():
                    piv = model(z_iv).cpu().numpy()
                score = _safe_spearman_sum(piv, y_iv_raw)
                if score >= best_score:
                    best_score = score
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            hev = model.forward_features(z_ev)
            pev = (model.head(hev) + model.skip(z_ev)).cpu().numpy().astype(np.float64) * ysd + ymu
            feats_ev.append(hev.cpu().numpy().astype(np.float64))
            preds_ev.append(pev)

    return np.mean(preds_ev, axis=0), np.mean(feats_ev, axis=0)


_COND_WEIGHT_TABLE: tuple[tuple[str, float, float], ...] = (
    ("30m", 1.3, 0.7),
    ("0.5h", 1.3, 0.7),
    ("1h", 1.5, 0.8),
    ("2h", 1.8, 1.0),
    ("g1", 1.0, 1.5),
    ("s1", 1.0, 1.8),
    ("s2", 1.0, 2.2),
)


def _condition_prior_weights(norm_name: str) -> tuple[float, float]:
    for token, w_3h, w_g2m in _COND_WEIGHT_TABLE:
        if token in norm_name:
            return w_3h, w_g2m
    return 1.0, 1.0


def _locate_nanonasc_conditions(
    condition_names: Sequence[str],
) -> tuple[int, int, list[int], np.ndarray, np.ndarray]:
    n_cond = len(condition_names)
    if n_cond < 3:
        raise ValueError(f"NanoNascDataset requires at least 3 conditions, got {n_cond}: {condition_names!r}.")

    norm_names = [c.lower().strip() for c in condition_names]
    idx_3h = next((i for i, n in enumerate(norm_names) if n in {"pulse_3h", "3h", "3_h", "pulse3h"} or "3h" in n), None)
    idx_g2m = next((i for i, n in enumerate(norm_names) if n in {"fucci_g2m", "g2m", "g2_m", "g2/m"} or "g2m" in n), None)

    if idx_3h is None:
        idx_3h = min(3, n_cond - 2)
    if idx_g2m is None or idx_g2m == idx_3h:
        idx_g2m = n_cond - 1 if (n_cond - 1) != idx_3h else n_cond - 2

    train_idxs = [i for i in range(n_cond) if i not in {idx_3h, idx_g2m}]
    pairs = [_condition_prior_weights(norm_names[i]) for i in train_idxs]
    w3h = np.asarray([p[0] for p in pairs], dtype=np.float64)[None, :]
    wg2m = np.asarray([p[1] for p in pairs], dtype=np.float64)[None, :]
    return idx_3h, idx_g2m, train_idxs, w3h, wg2m


def _build_kinetic_feature_matrix(
    ld_base: np.ndarray,
    ls_base: np.ndarray,
    fin: np.ndarray,
    ld: np.ndarray,
    ls: np.ndarray,
    ntr_c: np.ndarray,
    tot_c: np.ndarray,
    ltpm_tgt: np.ndarray,
    has_tpm_tgt: np.ndarray,
    x_denovo: np.ndarray,
) -> np.ndarray:
    ld_imp = np.where(fin, ld, ld_base[:, None])
    ls_imp = np.where(fin, ls, ls_base[:, None])
    ntr_imp = np.where(fin, np.nan_to_num(ntr_c, nan=0.3), 0.3)
    lt_imp = np.where(np.isfinite(tot_c), np.log1p(np.clip(tot_c, 0.0, None)), 0.0)
    ls_from_tpm = np.where(has_tpm_tgt > 0.0, ld_base + ltpm_tgt, ls_base)
    ld_from_tpm = np.where(has_tpm_tgt > 0.0, ls_base - ltpm_tgt, ld_base)
    return np.concatenate(
        [
            ld_imp,
            ls_imp,
            fin.astype(np.float64),
            ntr_imp,
            lt_imp,
            ld_base[:, None],
            ls_base[:, None],
            ltpm_tgt[:, None],
            has_tpm_tgt[:, None],
            ld_from_tpm[:, None],
            ls_from_tpm[:, None],
            x_denovo,
        ],
        axis=1,
    )


def _assemble_denovo_features(
    x_seq: np.ndarray,
    is_ptc: np.ndarray,
    tria_transfer_preds: np.ndarray | None,
    tria_transfer_latents: np.ndarray | None,
) -> np.ndarray:
    n_tx = int(x_seq.shape[0])
    parts: list[np.ndarray] = [x_seq, is_ptc]
    for name, arr in (("tria_transfer_preds", tria_transfer_preds), ("tria_transfer_latents", tria_transfer_latents)):
        if arr is None:
            continue
        mat = np.asarray(arr, dtype=np.float64)
        if mat.ndim == 1:
            mat = mat[:, None]
        if mat.shape[0] != n_tx:
            raise ValueError(f"{name} rows ({mat.shape[0]}) != n_transcripts ({n_tx}).")
        parts.append(np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0))
    return np.concatenate(parts, axis=1)


def _evaluate_pairwise_contrasts(
    nanonasc: NanoNascDataset,
    pred_ld_3h: np.ndarray,
) -> tuple[float, float, int]:
    tid_to_ld: dict[str, float] = {}
    for i, rec in enumerate(nanonasc.records):
        val_ld = float(pred_ld_3h[i])
        tid_to_ld[rec.transcript_id] = val_ld
        tid_to_ld.setdefault(_strip_version(rec.transcript_id), val_ld)

    pred_diffs: list[float] = []
    obs_diffs: list[float] = []
    for pair in nanonasc.pairwise_contrasts:
        ld1 = tid_to_ld.get(pair.transcript_id_1)
        ld1 = tid_to_ld.get(_strip_version(pair.transcript_id_1)) if ld1 is None else ld1
        ld2 = tid_to_ld.get(pair.transcript_id_2)
        ld2 = tid_to_ld.get(_strip_version(pair.transcript_id_2)) if ld2 is None else ld2
        if ld1 is None or ld2 is None or not (math.isfinite(pair.ntr_1) and math.isfinite(pair.ntr_2)):
            continue
        pred_diffs.append(ld1 - ld2)
        obs_diffs.append(float(pair.ntr_1) - float(pair.ntr_2))

    n_eval = len(pred_diffs)
    if n_eval == 0:
        return 0.0, 0.0, 0
    if n_eval == 1:
        return (1.0 if (pred_diffs[0] * obs_diffs[0]) > 0.0 else 0.0), 0.0, 1

    p_arr = np.asarray(pred_diffs, dtype=np.float64)
    o_arr = np.asarray(obs_diffs, dtype=np.float64)
    spearman = _safe_spearman(p_arr, o_arr)
    sig_mask = np.abs(o_arr) > 0.05
    if not np.any(sig_mask):
        sig_mask = np.abs(o_arr) > 0.0
    dir_acc = float(np.mean((p_arr[sig_mask] * o_arr[sig_mask]) > 0.0)) if np.any(sig_mask) else 0.0
    return dir_acc, spearman, n_eval


def fit_eval_nanonasc_kinetics(
    nanonasc: NanoNascDataset,
    *,
    tria_transfer_preds: np.ndarray | None = None,
    tria_transfer_latents: np.ndarray | None = None,
    cfg: ResidualKineticConfig | None = None,
) -> tuple[KineticEvalSummary, dict[str, np.ndarray]]:
    """Train & evaluate `ResidualKineticMLP` on held-out `3h`, `FUCCI G2M`, `ActD`, `Pairwise`, and `val_chrom`."""
    eff_cfg = cfg or ResidualKineticConfig()
    x_seq = np.asarray(nanonasc.x_seq, dtype=np.float64)
    n_tx = int(x_seq.shape[0])
    if n_tx == 0:
        raise ValueError("NanoNascDataset has zero transcripts.")

    is_ptc = np.asarray(nanonasc.is_ptc_nmd, dtype=np.float64).reshape(n_tx, 1)
    is_val_chrom = np.asarray(nanonasc.is_val_chrom, dtype=bool).reshape(n_tx)
    x_denovo = _assemble_denovo_features(x_seq, is_ptc, tria_transfer_preds, tria_transfer_latents)

    idx_3h, idx_g2m, train_cond_idxs, w_3h_vec, w_g2m_vec = _locate_nanonasc_conditions(nanonasc.condition_names)
    delta_all = np.asarray(nanonasc.delta, dtype=np.float64)
    synth_all = np.asarray(nanonasc.synth, dtype=np.float64)
    tot_all = np.asarray(nanonasc.total, dtype=np.float64)
    ntr_all = np.asarray(nanonasc.ntr, dtype=np.float64)
    tpm_all = np.asarray(nanonasc.tpm, dtype=np.float64)

    delta_3h, synth_3h = delta_all[:, idx_3h], synth_all[:, idx_3h]
    valid_3h = np.isfinite(delta_3h) & (delta_3h > 0.0) & np.isfinite(synth_3h) & (synth_3h > 0.0)
    log_d3 = np.where(valid_3h, np.log(np.clip(delta_3h, 1e-12, None)), np.nan)
    log_s3 = np.where(valid_3h, np.log(np.clip(synth_3h, 1e-12, None)), np.nan)

    tc_mask = (~is_val_chrom) & valid_3h
    if not np.any(tc_mask):
        raise ValueError("No finite non-val_chrom training transcripts with valid 3h kinetics.")

    pred_denovo, _ = _fit_resmlp_ensemble(
        x_denovo[tc_mask],
        np.stack([log_d3[tc_mask], log_s3[tc_mask]], axis=1),
        x_denovo,
        hidden_dim=eff_cfg.hidden_dim,
        depth=eff_cfg.depth,
        dropout=min(eff_cfg.dropout + 0.10, 0.5),
        epochs=eff_cfg.epochs,
        lr=eff_cfg.lr,
        weight_decay=max(eff_cfg.weight_decay, 0.08),
        batch_size=eff_cfg.batch_size,
        n_seeds=eff_cfg.n_seeds,
        base_seed=eff_cfg.seed,
    )
    pred_ld_denovo = np.clip(pred_denovo[:, 0], -10.0, 4.0)
    pred_ls_denovo = np.clip(pred_denovo[:, 1], -12.0, 6.0)

    d_c, s_c = delta_all[:, train_cond_idxs], synth_all[:, train_cond_idxs]
    tot_c, ntr_c = tot_all[:, train_cond_idxs], ntr_all[:, train_cond_idxs]
    fin = np.isfinite(d_c) & (d_c > 0.0) & np.isfinite(s_c) & (s_c > 0.0)
    ld, ls = np.log(np.clip(d_c, 1e-6, None)), np.log(np.clip(s_c, 1e-6, None))
    w_tot = np.where(fin, np.sqrt(np.clip(np.nan_to_num(tot_c, nan=1.0), 0.0, None)), 0.0)
    has_any = fin.sum(axis=1) > 0

    w_3h = w_tot * w_3h_vec
    w_3h_raw_sum = w_3h.sum(axis=1)
    has_w_3h = has_any & (w_3h_raw_sum > 0.0)
    w_3h_sum = np.maximum(w_3h_raw_sum, 1e-6)
    ld_base_3h = np.where(has_w_3h, (np.where(fin, ld, 0.0) * w_3h).sum(axis=1) / w_3h_sum, pred_ld_denovo)
    ls_base_3h = np.where(has_w_3h, (np.where(fin, ls, 0.0) * w_3h).sum(axis=1) / w_3h_sum, pred_ls_denovo)

    w_g2m = w_tot * w_g2m_vec
    w_g2m_raw_sum = w_g2m.sum(axis=1)
    has_w_g2m = has_any & (w_g2m_raw_sum > 0.0)
    w_g2m_sum = np.maximum(w_g2m_raw_sum, 1e-6)
    ld_base_g2m = np.where(has_w_g2m, (np.where(fin, ld, 0.0) * w_g2m).sum(axis=1) / w_g2m_sum, pred_ld_denovo)
    ls_base_g2m = np.where(has_w_g2m, (np.where(fin, ls, 0.0) * w_g2m).sum(axis=1) / w_g2m_sum, pred_ls_denovo)

    tpm_3h, tpm_g2m = tpm_all[:, idx_3h], tpm_all[:, idx_g2m]
    has_tpm_3h = (np.isfinite(tpm_3h) & (tpm_3h > 0.0)).astype(np.float64)
    has_tpm_g2m = (np.isfinite(tpm_g2m) & (tpm_g2m > 0.0)).astype(np.float64)
    ltpm_3h = np.where(has_tpm_3h > 0.0, np.log(np.clip(tpm_3h, 1e-6, None)), 0.0)
    ltpm_g2m = np.where(has_tpm_g2m > 0.0, np.log(np.clip(tpm_g2m, 1e-6, None)), 0.0)

    fk_3h = _build_kinetic_feature_matrix(ld_base_3h, ls_base_3h, fin, ld, ls, ntr_c, tot_c, ltpm_3h, has_tpm_3h, x_denovo)
    fk_g2m = _build_kinetic_feature_matrix(ld_base_g2m, ls_base_g2m, fin, ld, ls, ntr_c, tot_c, ltpm_g2m, has_tpm_g2m, x_denovo)

    res_target_3h = np.stack([log_d3[tc_mask] - ld_base_3h[tc_mask], log_s3[tc_mask] - ls_base_3h[tc_mask]], axis=1)
    res_hidden = max(32, eff_cfg.hidden_dim * 2 // 3)
    res_seeds = max(1, min(eff_cfg.n_seeds, 2))
    res_epochs = max(1, min(eff_cfg.epochs, 40))

    res_3h, _ = _fit_resmlp_ensemble(
        fk_3h[tc_mask], res_target_3h, fk_3h, hidden_dim=res_hidden, depth=eff_cfg.depth,
        dropout=eff_cfg.dropout, epochs=res_epochs, lr=eff_cfg.lr, weight_decay=eff_cfg.weight_decay,
        batch_size=eff_cfg.batch_size, n_seeds=res_seeds, base_seed=eff_cfg.seed + 17,
    )
    res_g2m, _ = _fit_resmlp_ensemble(
        fk_3h[tc_mask], res_target_3h, fk_g2m, hidden_dim=res_hidden, depth=eff_cfg.depth,
        dropout=eff_cfg.dropout, epochs=res_epochs, lr=eff_cfg.lr, weight_decay=eff_cfg.weight_decay,
        batch_size=eff_cfg.batch_size, n_seeds=res_seeds, base_seed=eff_cfg.seed + 31,
    )

    pred_ld_3h = np.clip(ld_base_3h + res_3h[:, 0], -10.0, 4.0)
    pred_ls_3h = np.clip(ls_base_3h + res_3h[:, 1], -12.0, 6.0)
    pred_ld_g2m = np.clip(ld_base_g2m + 0.5 * res_g2m[:, 0], -10.0, 4.0)
    pred_ls_g2m_raw = ls_base_g2m + 0.5 * res_g2m[:, 1]
    pred_ls_g2m = np.clip(
        np.where(has_tpm_g2m > 0.0, 0.5 * pred_ls_g2m_raw + 0.5 * (pred_ld_g2m + ltpm_g2m), pred_ls_g2m_raw),
        -12.0,
        6.0,
    )

    val_mask_3h = is_val_chrom & valid_3h
    eval_3h_mask = val_mask_3h if int(np.sum(val_mask_3h)) >= 3 else valid_3h
    delta_g2m, synth_g2m = delta_all[:, idx_g2m], synth_all[:, idx_g2m]
    valid_g2m = np.isfinite(delta_g2m) & (delta_g2m > 0.0) & np.isfinite(synth_g2m) & (synth_g2m > 0.0)

    actd_delta = np.asarray(nanonasc.actd_delta, dtype=np.float64).ravel()
    actd_r2 = np.asarray(nanonasc.actd_r2, dtype=np.float64).ravel()
    actd_base_mask = np.isfinite(actd_delta) & (actd_delta > 0.0)
    actd_hq_mask = valid_3h & actd_base_mask & np.isfinite(actd_r2) & (actd_r2 >= 0.7)
    actd_mask = actd_hq_mask if int(np.sum(actd_hq_mask)) >= 3 else actd_base_mask
    pred_ls_denovo_ss = np.where(has_tpm_3h > 0.0, pred_ld_denovo + ltpm_3h, pred_ls_denovo)
    val_ss_mask = val_mask_3h & (has_tpm_3h > 0.0)

    pair_dir_acc, pair_spearman, n_pair_eval = _evaluate_pairwise_contrasts(nanonasc, pred_ld_3h)
    pred_delta_3h, pred_synth_3h = np.exp(pred_ld_3h), np.exp(pred_ls_3h)
    u0_audit = np.where(has_tpm_3h > 0.0, tpm_3h, pred_synth_3h / pred_delta_3h)
    path_audit = audit_plausible_intermediate_paths(u0_audit, pred_synth_3h, pred_delta_3h, _DEFAULT_AUDIT_TIMES)

    summary = KineticEvalSummary(
        n_transcripts=n_tx,
        n_val_chrom=int(np.sum(is_val_chrom)),
        r_delta_3h=_safe_spearman(pred_ld_3h[eval_3h_mask], log_d3[eval_3h_mask]),
        r_synth_3h=_safe_spearman(pred_ls_3h[eval_3h_mask], log_s3[eval_3h_mask]),
        r_delta_g2m=_safe_spearman(pred_ld_g2m[valid_g2m], np.log(np.clip(delta_g2m[valid_g2m], 1e-12, None))),
        r_synth_g2m=_safe_spearman(pred_ls_g2m[valid_g2m], np.log(np.clip(synth_g2m[valid_g2m], 1e-12, None))),
        r_delta_actd_orthogonal=_safe_spearman(pred_ld_3h[actd_mask], np.log(np.clip(actd_delta[actd_mask], 1e-12, None))),
        n_actd_evaluated=int(np.sum(actd_mask)),
        r_delta_denovo_val_chrom=_safe_spearman(pred_ld_denovo[val_mask_3h], log_d3[val_mask_3h]),
        r_synth_denovo_seq_only_val_chrom=_safe_spearman(pred_ls_denovo[val_mask_3h], log_s3[val_mask_3h]),
        r_synth_denovo_steady_state_val_chrom=_safe_spearman(pred_ls_denovo_ss[val_ss_mask], log_s3[val_ss_mask]),
        pairwise_direction_accuracy=pair_dir_acc,
        pairwise_spearman_ntr_diff=pair_spearman,
        n_pairwise_evaluated=n_pair_eval,
        plausible_path_audit=path_audit,
    )
    predictions: dict[str, np.ndarray] = {
        "pred_log_delta_3h": pred_ld_3h,
        "pred_log_synth_3h": pred_ls_3h,
        "pred_log_delta_g2m": pred_ld_g2m,
        "pred_log_synth_g2m": pred_ls_g2m,
        "pred_log_delta_denovo_val_chrom": pred_ld_denovo,
        "pred_log_synth_denovo_val_chrom": pred_ls_denovo,
        "pred_log_synth_denovo_steady_state_val_chrom": pred_ls_denovo_ss,
    }
    return summary, predictions


class Stage4KineticModel:
    """Unified `Stage 4-A` kinetic predictor coupling `ChronosPositionalCNN` -> `ResidualKineticMLP`."""

    def __init__(
        self,
        *,
        tria_cfg: ChronosCnnConfig | None = None,
        penta_cfg: ChronosCnnConfig | None = None,
        kinetic_cfg: ResidualKineticConfig | None = None,
    ) -> None:
        self.tria_cfg = tria_cfg
        self.penta_cfg = penta_cfg
        self.kinetic_cfg = kinetic_cfg

    def fit_and_evaluate(
        self,
        nanonasc: NanoNascDataset,
        chronos: ChronosDataset,
    ) -> tuple[ChronosEvalSummary, KineticEvalSummary, dict[str, np.ndarray]]:
        """Fit `Chronos` 3'/5'-UTR CNNs and `NanoNASC-seq` kinetic ensembles and return held-out audits."""
        chronos_summary, tria_models, tria_kmer_mu, tria_kmer_sd = fit_eval_chronos_utr_models(
            chronos,
            tria_cfg=self.tria_cfg,
            penta_cfg=self.penta_cfg,
        )

        # Transfer Chronos 3'-UTR predictions + top-8 SVD latents onto NanoNASC-seq transcripts
        seq_len = tria_models[0].seq_len
        kmer_dim = int(tria_kmer_mu.shape[-1])
        utr3_seqs = [rec.utr3_seq for rec in nanonasc.records]
        x_oh_nano = encode_utr_one_hot_positional(utr3_seqs, seq_len, align_right=True)

        x_seq_raw = np.asarray(nanonasc.x_seq, dtype=np.float64)
        if x_seq_raw.shape[1] >= kmer_dim:
            x_km_nano_raw = x_seq_raw[:, :kmer_dim]
        else:
            x_km_nano_raw = np.zeros((x_seq_raw.shape[0], kmer_dim), dtype=np.float64)
            x_km_nano_raw[:, : x_seq_raw.shape[1]] = x_seq_raw
        x_km_nano = ((x_km_nano_raw - tria_kmer_mu[None, :]) / tria_kmer_sd[None, :]).astype(np.float32)

        cpu_dev = torch.device("cpu")
        pred_parts: list[np.ndarray] = []
        feat_parts: list[np.ndarray] = []
        for model in tria_models:
            p_m, f_m = _predict_cnn_batched(model, x_oh_nano, x_km_nano, device=cpu_dev, batch_size=512)
            pred_parts.append(p_m)
            feat_parts.append(f_m)

        tria_transfer_preds = np.mean(pred_parts, axis=0)
        tria_feats = np.mean(feat_parts, axis=0)

        n_tx = tria_feats.shape[0]
        k_svd = min(8, n_tx, tria_feats.shape[1])
        if k_svd > 0:
            centered = tria_feats - np.mean(tria_feats, axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(centered, full_matrices=False)
            tria_transfer_latents = centered @ vt[:k_svd].T
        else:
            tria_transfer_latents = np.zeros((n_tx, 0), dtype=np.float64)

        kinetic_summary, predictions = fit_eval_nanonasc_kinetics(
            nanonasc,
            tria_transfer_preds=tria_transfer_preds,
            tria_transfer_latents=tria_transfer_latents,
            cfg=self.kinetic_cfg,
        )
        return chronos_summary, kinetic_summary, predictions


def _extract_nmd_record_features(rec: Mapping[str, object]) -> np.ndarray:
    """Build per-isoform kinetic/PTC/exosome feature matrix of shape `(K, 13)`."""
    anc = np.asarray(rec["anchor_logits"], dtype=np.float32)
    de = np.asarray(rec["delta_eta"], dtype=np.float32)
    pc = np.asarray(rec["p_ctrl"], dtype=np.float32)
    k_len = int(de.shape[0])

    ptc_raw = rec.get("ptc_vec")
    ptc = np.asarray(ptc_raw, dtype=np.float32) if ptc_raw is not None else np.zeros(k_len, dtype=np.float32)

    ldv_raw = rec.get("log_delta_vec")
    lsv_raw = rec.get("log_synth_vec")
    if ldv_raw is None:
        ldv_list: list[object] = [None] * k_len
    else:
        ldv_list = list(ldv_raw)  # type: ignore[arg-type]
    if lsv_raw is None:
        lsv_list: list[object] = [None] * k_len
    else:
        lsv_list = list(lsv_raw)  # type: ignore[arg-type]

    ldv = np.asarray(
        [float(x) if (x is not None and math.isfinite(float(x))) else -2.5 for x in ldv_list],
        dtype=np.float32,
    )
    lsv = np.asarray(
        [float(x) if (x is not None and math.isfinite(float(x))) else -3.5 for x in lsv_list],
        dtype=np.float32,
    )
    has_k = np.asarray(
        [1.0 if (x is not None and math.isfinite(float(x))) else 0.0 for x in ldv_list],
        dtype=np.float32,
    )
    c_nmd = np.full(k_len, float(bool(rec.get("is_core_nmd", False))), dtype=np.float32)
    c_exo = np.full(k_len, float(bool(rec.get("is_core_exosome", False))), dtype=np.float32)
    kd_raw = rec.get("kd_eff", 1.0)
    kd_val = float(kd_raw) if (kd_raw is not None and math.isfinite(float(kd_raw))) else 1.0  # type: ignore[arg-type]
    kd = np.full(k_len, kd_val, dtype=np.float32)
    anc_c = anc - float(np.mean(anc))

    return np.stack(
        [de, pc, anc_c, ptc, c_nmd, c_exo, c_nmd * ptc, kd, ldv, lsv, has_k, de * c_nmd, de * c_exo],
        axis=1,
    )


def fit_predict_nmd_exosome_direction(
    train_records: Sequence[Mapping[str, object]],
    eval_records: Sequence[Mapping[str, object]],
    *,
    cfg: NmdExosomeConfig | None = None,
) -> dict[tuple[str, str], np.ndarray]:
    """Fit `NmdExosomeDecayHead` on `train_records` and return refined `delta_eta` arrays for `eval_records`."""
    if not train_records:
        raise ValueError("train_records must be non-empty.")

    eff_cfg = cfg or NmdExosomeConfig()
    device = torch.device("cpu")

    x_tr_list = [_extract_nmd_record_features(r) for r in train_records]
    x_cat = np.concatenate(x_tr_list, axis=0)
    mu = np.mean(x_cat, axis=0, keepdims=True)
    sd_raw = np.std(x_cat, axis=0, keepdims=True)
    sd = np.where(sd_raw > 1e-6, sd_raw, 1.0)

    by_k: dict[int, list[int]] = defaultdict(list)
    for i, r in enumerate(train_records):
        de_i = np.asarray(r["delta_eta"], dtype=np.float32)
        by_k[int(de_i.shape[0])].append(i)

    batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for _, idxs in sorted(by_k.items()):
        xb = torch.tensor(np.stack([(x_tr_list[i] - mu) / sd for i in idxs]), dtype=torch.float32, device=device)
        ab = torch.tensor(
            np.stack([np.asarray(train_records[i]["anchor_logits"], dtype=np.float32) for i in idxs]),
            dtype=torch.float32,
            device=device,
        )
        db = torch.tensor(
            np.stack([np.asarray(train_records[i]["delta_eta"], dtype=np.float32) for i in idxs]),
            dtype=torch.float32,
            device=device,
        )
        pb = torch.tensor(
            np.stack([np.asarray(train_records[i]["p_trt"], dtype=np.float32) for i in idxs]),
            dtype=torch.float32,
            device=device,
        )
        batches.append((xb, ab, db, pb))

    torch.manual_seed(eff_cfg.seed)
    head = NmdExosomeDecayHead(
        in_dim=int(x_cat.shape[1]),
        hidden_dim=eff_cfg.hidden_dim,
        dropout=eff_cfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=eff_cfg.lr, weight_decay=eff_cfg.weight_decay)

    for _ in range(max(eff_cfg.epochs, 0)):
        head.train()
        for xb, ab, db, pb in batches:
            opt.zero_grad()
            res = head(xb)
            log_p = torch.log_softmax(ab + db + res, dim=-1)
            loss = -(pb * log_p).sum(dim=-1).mean() + 0.05 * torch.mean(res * res)
            loss.backward()
            opt.step()

    head.eval()
    preds: dict[tuple[str, str], np.ndarray] = {}
    with torch.no_grad():
        for r in eval_records:
            xr = torch.tensor((_extract_nmd_record_features(r) - mu) / sd, dtype=torch.float32, device=device)
            de = np.asarray(r["delta_eta"], dtype=np.float64)
            res_np = head(xr).cpu().numpy().astype(np.float64)
            preds[(str(r["sample_id"]), str(r["gene_id"]))] = de + res_np
    return preds
