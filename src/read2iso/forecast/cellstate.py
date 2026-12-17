"""Training-fold cell-state PCA projection and shared 2D Cell-State Neural ODE (M08).

Defines the public surface specified in
`docs/m08-contractive-cellstate-ode/interface-contract-cellstate.md` (v1.1, Safeguard M8-S3):
- Leak-guarded streaming gene-count aggregation strictly restricted to inner-training-fold
  genes (`load_training_fold_gene_counts`), skipping excluded confirmation and held-out rows
  before parsing post-Day-0 numeric cells.
- CPM-`log1p` 2D PCA (`fit_training_fold_cellstate_pca`) centered at Day-0 origin (`c0 = [0, 0]`),
  unit-scaled to `t_max`, enforcing `forbidden_gene_ids` across all 325 D037 confirmation genes
  (including 16 off-`chr8,9,18` M02 `reporting` genes), held-out fold genes, inner-val genes, and
  `LAYER_B_CASE_STUDY_GENES`, with deterministic sign orientation for both `M >= 3` and `M == 2`
  unique timepoints (`Safeguard M8-S3`).
- Shared autonomous 2D `CellStateNODE` (`2 -> 16 -> 2`, `tanh`, `torch.float64`) integrated via
  adaptive `dopri5` simultaneously with path energy `int_0^{t_max} ||f_{theta_c}(c(t))||_2^2 dt`
  and audited against tight `(1e-9, 1e-11)` solver tolerances (`Gate G3`).
"""

from __future__ import annotations

import csv
import gzip
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np
import torch
from torch import nn
from torchdiffeq import odeint

from read2iso.tokenizer import (
    CONFIRMATION_CHROMS,
    LAYER_B_CASE_STUDY_GENES,
    SAMPLE_COLUMNS_GSE245324,
)

DEFAULT_ODE_RTOL: float = 1e-6
DEFAULT_ODE_ATOL: float = 1e-8
TIGHT_ODE_RTOL: float = 1e-9
TIGHT_ODE_ATOL: float = 1e-11
GATE_G3_SHARE_TOL: float = 1e-3

_SIGN_TIE_TOL: float = 1e-12
_SPAN_SCALE_MIN: float = 1e-12
_INIT_OUTPUT_BIAS: tuple[float, float] = (0.2, 0.05)

__all__ = [
    "CellStateConfig",
    "CellStateNODE",
    "CellStatePCAResult",
    "CellStateTrajectory",
    "DEFAULT_ODE_ATOL",
    "DEFAULT_ODE_RTOL",
    "GATE_G3_SHARE_TOL",
    "SolverToleranceAudit",
    "TIGHT_ODE_ATOL",
    "TIGHT_ODE_RTOL",
    "fit_training_fold_cellstate_pca",
    "load_training_fold_gene_counts",
]


@dataclass(frozen=True)
class CellStatePCAResult:
    """Training-fold-only 2D gene-expression cell-state coordinates and geometry diagnostics."""

    sample_ids: tuple[str, ...]
    sample_times: np.ndarray
    c_hat: np.ndarray
    c0: np.ndarray
    day_means: dict[float, np.ndarray]
    components: np.ndarray
    gene_ids: tuple[str, ...]
    explained_variance_ratio: np.ndarray
    between_day_variance_share: float
    bend_angle_deg: float | None
    within_day_rms: float
    span_scale: float


@dataclass(frozen=True)
class CellStateConfig:
    """Hyperparameters and adaptive solver tolerances for `CellStateNODE`."""

    state_dim: int = 2
    hidden_dim: int = 16
    alpha_align: float = 1.0
    beta_path: float = 1e-2
    rtol: float = DEFAULT_ODE_RTOL
    atol: float = DEFAULT_ODE_ATOL
    max_num_steps: int = 2000


@dataclass(frozen=True)
class CellStateTrajectory:
    """Integrated 2D cell-state trajectory `c(t)` and exact `dopri5` path energy `E(t_max)`."""

    times: torch.Tensor
    c: torch.Tensor
    delta_c: torch.Tensor
    path_energy: torch.Tensor
    nfe: int


@dataclass(frozen=True)
class SolverToleranceAudit:
    """Comparison of standard `(1e-6, 1e-8)` vs. tight `(1e-9, 1e-11)` `dopri5` solves (`Gate G3`)."""

    max_c_abs_diff: float
    max_energy_abs_diff: float
    nfe_standard: int
    nfe_tight: int
    passed: bool


_DEFAULT_CELLSTATE_CONFIG = CellStateConfig()
_EMPTY_STR_FROZENSET: frozenset[str] = frozenset()


def _open_text_maybe_gzip(path: Path) -> IO[str]:
    """Open a UTF-8 text file transparently handling `.gz` compression."""
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(mode="r", encoding="utf-8", newline="")


def _first_nonzero_sign(vec: np.ndarray, tol: float = _SIGN_TIE_TOL) -> float:
    """Return the sign (`-1.0` or `+1.0`) of the first entry in `vec` with `|v| > tol`."""
    for val in vec:
        if abs(float(val)) > tol:
            return -1.0 if float(val) < 0.0 else 1.0
    return 1.0


def _validate_positive_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def _validate_positive_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    return fval


def _validate_nonnegative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    return fval


def load_training_fold_gene_counts(
    counts_csv_path: str | Path,
    tx2gene_path: str | Path,
    allowed_train_gene_ids: frozenset[str] | set[str],
    *,
    sample_columns: Sequence[str] = SAMPLE_COLUMNS_GSE245324,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Aggregate transcript counts to `(G_train, S)` float64 gene counts for training genes.

    Streams `counts_csv_path` (`.csv` or `.csv.gz`) and `tx2gene_path` and skips any row whose
    `tx2gene.get(transcript_id)` is not in `allowed_train_gene_ids` before parsing sample count
    columns so excluded confirmation or held-out fold rows are never parsed (`D037`, `M8-S3`).
    """
    allowed_set = frozenset(allowed_train_gene_ids)
    if not allowed_set:
        raise ValueError("allowed_train_gene_ids must be non-empty.")

    sample_cols = tuple(sample_columns)
    if not sample_cols:
        raise ValueError("sample_columns must be non-empty.")
    if len(set(sample_cols)) != len(sample_cols):
        raise ValueError("sample_columns must not contain duplicate column names.")

    tx_to_allowed_gene: dict[str, str] = {}
    with _open_text_maybe_gzip(Path(tx2gene_path)) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "transcript_id" not in reader.fieldnames or "gene_id" not in reader.fieldnames:
            raise ValueError(
                f"tx2gene_path {tx2gene_path!r} must be a TSV with 'transcript_id' and 'gene_id' columns, "
                f"got {reader.fieldnames!r}."
            )
        for row in reader:
            gid = row["gene_id"]
            if gid in allowed_set:
                tx_to_allowed_gene[row["transcript_id"]] = gid

    gene_ids_sorted = tuple(sorted(allowed_set))
    gene_to_idx = {gid: idx for idx, gid in enumerate(gene_ids_sorted)}
    counts = np.zeros((len(gene_ids_sorted), len(sample_cols)), dtype=np.float64)
    seen_genes: set[str] = set()

    with _open_text_maybe_gzip(Path(counts_csv_path)) as fh:
        csv_reader = csv.reader(fh)
        header = next(csv_reader, None)
        if not header or header[0] != "transcript_id":
            raise ValueError(
                f"counts_csv_path {counts_csv_path!r} must have 'transcript_id' in column 0, got header {header!r}."
            )
        header_index = {name: idx for idx, name in enumerate(header)}
        missing_cols = [col for col in sample_cols if col not in header_index]
        if missing_cols:
            raise ValueError(f"Requested sample_columns missing from counts header: {missing_cols!r}.")
        col_indices = tuple(header_index[col] for col in sample_cols)
        max_col_idx = max(col_indices)

        for row in csv_reader:
            if not row:
                continue
            # Strict leak guard (D037, M8-S3): check gene membership before parsing any numeric cell.
            gid = tx_to_allowed_gene.get(row[0])
            if gid is None:
                continue
            if len(row) <= max_col_idx:
                raise ValueError(f"Truncated counts row for transcript {row[0]!r}: expected > {max_col_idx} columns.")
            g_idx = gene_to_idx[gid]
            for s_idx, c_idx in enumerate(col_indices):
                val = float(row[c_idx])
                if not math.isfinite(val) or val < 0.0:
                    raise ValueError(
                        f"Invalid negative or non-finite count {row[c_idx]!r} for gene {gid!r}, "
                        f"transcript {row[0]!r}, sample {sample_cols[s_idx]!r}."
                    )
                counts[g_idx, s_idx] += val
            seen_genes.add(gid)

    missing_genes = allowed_set - seen_genes
    if missing_genes:
        sample_missing = sorted(missing_genes)[:5]
        raise ValueError(
            f"{len(missing_genes)} allowed training genes were missing from tx2gene/counts "
            f"(e.g. {sample_missing!r})."
        )

    return gene_ids_sorted, counts


def fit_training_fold_cellstate_pca(
    gene_counts: np.ndarray,
    sample_times: Sequence[float] | np.ndarray,
    *,
    gene_ids: Sequence[str],
    sample_ids: Sequence[str],
    gene_chroms: Mapping[str, str] | None = None,
    forbidden_gene_ids: frozenset[str] | set[str] = _EMPTY_STR_FROZENSET,
) -> CellStatePCAResult:
    """Fit leak-guarded CPM-log1p 2D PCA on training-fold genes (`Safeguard M8-S3`).

    Centers origin at the Day-0 sample mean (`c0 == [0.0, 0.0]`), normalizes Euclidean span of the
    `t_max` sample mean to `1.0`, rejects any gene in `forbidden_gene_ids` (covering all 325 D037
    confirmation genes, outer held-out fold genes, inner-val genes, and `LAYER_B_CASE_STUDY_GENES`)
    or `CONFIRMATION_CHROMS`, and pins SVD axis signs deterministically across both `M >= 3` and
    `M == 2` unique sorted timepoints (`bend_angle_deg = None` and first `|v| > 1e-12` loading of
    `components[1, :]` strictly positive when `M == 2`).
    """
    counts = np.asarray(gene_counts, dtype=np.float64)
    if counts.ndim != 2:
        raise ValueError(f"gene_counts must be 2D (G_train, S), got shape {counts.shape}.")
    g_train, n_samples = counts.shape
    if g_train < 3:
        raise ValueError(f"gene_counts must have at least 3 genes (G_train >= 3), got {g_train}.")
    if n_samples < 2:
        raise ValueError(f"gene_counts must have at least 2 samples (S >= 2), got {n_samples}.")
    if not np.isfinite(counts).all() or (counts < 0.0).any():
        raise ValueError("gene_counts must be finite and non-negative (>= 0.0).")

    gene_ids_list = list(gene_ids)
    sample_ids_tuple = tuple(sample_ids)
    if len(gene_ids_list) != g_train:
        raise ValueError(f"len(gene_ids)={len(gene_ids_list)} does not match gene_counts.shape[0]={g_train}.")
    if len(sample_ids_tuple) != n_samples:
        raise ValueError(f"len(sample_ids)={len(sample_ids_tuple)} does not match gene_counts.shape[1]={n_samples}.")
    if len(set(gene_ids_list)) != g_train:
        raise ValueError("gene_ids must not contain duplicates.")
    if len(set(sample_ids_tuple)) != n_samples:
        raise ValueError("sample_ids must not contain duplicates.")

    times_arr = np.asarray(sample_times, dtype=np.float64)
    if times_arr.ndim != 1 or times_arr.shape[0] != n_samples:
        raise ValueError(
            f"sample_times must be 1D with length {n_samples}, got shape {times_arr.shape}."
        )
    if not np.isfinite(times_arr).all() or (times_arr < 0.0).any():
        raise ValueError("sample_times must be finite and non-negative (>= 0.0).")

    unique_times = np.unique(times_arr)
    if not np.any(times_arr == 0.0):
        raise ValueError("sample_times must include 0.0 (Day-0 anchor).")
    if unique_times.shape[0] < 2 or float(unique_times[-1]) <= 0.0:
        raise ValueError("sample_times must include at least 2 distinct times with t_max > 0.0.")

    blocked_genes = set(forbidden_gene_ids) | set(LAYER_B_CASE_STUDY_GENES)
    forbidden_overlap = blocked_genes.intersection(gene_ids_list)
    if forbidden_overlap:
        raise ValueError(
            f"Forbidden or Layer-B case-study genes passed to PCA (M8-S3): {sorted(forbidden_overlap)[:5]!r}."
        )

    if gene_chroms is not None:
        for gid in gene_ids_list:
            if gid not in gene_chroms:
                raise ValueError(f"Gene {gid!r} is missing from gene_chroms mapping.")
            chrom = gene_chroms[gid]
            if chrom in CONFIRMATION_CHROMS:
                raise ValueError(
                    f"Confirmation-chromosome gene {gid!r} (chrom={chrom!r}) is forbidden in PCA (D037, M8-S3)."
                )

    # Canonical sorted gene ordering for bit-exact permutation-invariant library sums, SVD, and sign pinning.
    order = sorted(range(g_train), key=gene_ids_list.__getitem__)
    sorted_gene_ids = tuple(gene_ids_list[i] for i in order)
    counts_sorted = counts[order, :]

    lib_sizes = counts_sorted.sum(axis=0)
    if not np.isfinite(lib_sizes).all() or (lib_sizes <= 0.0).any():
        raise ValueError("Every sample column must have strictly positive total counts (R16 zero-denominator guard).")

    # CPM-log2(1 + CPM) with shape (S, G_train).
    cpm = (1e6 * counts_sorted / lib_sizes[np.newaxis, :]).T
    x_log = np.log2(1.0 + cpm)
    x_centered = x_log - x_log.mean(axis=0, keepdims=True)

    _, s_vals, vt = np.linalg.svd(x_centered, full_matrices=False)
    components = vt[:2, :].astype(np.float64, copy=True)
    raw_scores = x_centered @ components.T

    day0_mask = times_arr == 0.0
    u0_mean = raw_scores[day0_mask].mean(axis=0)
    u_shifted = raw_scores - u0_mean[np.newaxis, :]

    t_max = float(unique_times[-1])
    tmax_mask = times_arr == t_max
    u_tmax_mean = u_shifted[tmax_mask].mean(axis=0)
    span_scale = float(np.linalg.norm(u_tmax_mean))
    if not math.isfinite(span_scale) or span_scale <= _SPAN_SCALE_MIN:
        raise ValueError(
            f"Degenerate span_scale={span_scale!r} <= {_SPAN_SCALE_MIN}: Day-0 and t_max means coincide."
        )

    c_hat = (u_shifted / span_scale).astype(np.float64, copy=True)

    # Safeguard M8-S3 deterministic SVD sign pinning.
    mean_tmax_0 = float(c_hat[tmax_mask, 0].mean())
    if mean_tmax_0 < -_SIGN_TIE_TOL or (
        abs(mean_tmax_0) <= _SIGN_TIE_TOL and _first_nonzero_sign(components[0]) < 0.0
    ):
        c_hat[:, 0] *= -1.0
        components[0, :] *= -1.0

    m_unique = int(unique_times.shape[0])
    if m_unique >= 3:
        t_mid = float(unique_times[m_unique // 2])
        tmid_mask = times_arr == t_mid
        mean_tmid_1 = float(c_hat[tmid_mask, 1].mean())
        if mean_tmid_1 < -_SIGN_TIE_TOL or (
            abs(mean_tmid_1) <= _SIGN_TIE_TOL and _first_nonzero_sign(components[1]) < 0.0
        ):
            c_hat[:, 1] *= -1.0
            components[1, :] *= -1.0
    else:
        if _first_nonzero_sign(components[1]) < 0.0:
            c_hat[:, 1] *= -1.0
            components[1, :] *= -1.0

    c0 = np.zeros(2, dtype=np.float64)
    day_means: dict[float, np.ndarray] = {
        float(t): c_hat[times_arr == t].mean(axis=0).astype(np.float64, copy=True) for t in unique_times
    }

    total_svd_ss = float(np.sum(s_vals * s_vals))
    if total_svd_ss > 0.0:
        explained_variance_ratio = ((s_vals[:2] * s_vals[:2]) / total_svd_ss).astype(np.float64, copy=False)
    else:
        explained_variance_ratio = np.zeros(2, dtype=np.float64)

    grand_mean = c_hat.mean(axis=0)
    assigned_means = np.stack([day_means[float(t)] for t in times_arr], axis=0)
    total_2d_ss = float(np.sum((c_hat - grand_mean[np.newaxis, :]) ** 2))
    between_2d_ss = float(np.sum((assigned_means - grand_mean[np.newaxis, :]) ** 2))
    within_2d_ss = float(np.sum((c_hat - assigned_means) ** 2))
    between_day_variance_share = (
        float(np.clip(between_2d_ss / total_2d_ss, 0.0, 1.0)) if total_2d_ss > 0.0 else 0.0
    )
    within_day_rms = float(math.sqrt(within_2d_ss / n_samples))

    if m_unique >= 3:
        t_mid = float(unique_times[m_unique // 2])
        v1 = day_means[t_mid] - c0
        v2 = day_means[t_max] - day_means[t_mid]
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 > 1e-15 and n2 > 1e-15:
            cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            bend_angle_deg: float | None = float(math.degrees(math.acos(cos_theta)))
        else:
            bend_angle_deg = 0.0
    else:
        bend_angle_deg = None

    return CellStatePCAResult(
        sample_ids=sample_ids_tuple,
        sample_times=times_arr.copy(),
        c_hat=c_hat,
        c0=c0,
        day_means=day_means,
        components=components,
        gene_ids=sorted_gene_ids,
        explained_variance_ratio=explained_variance_ratio,
        between_day_variance_share=between_day_variance_share,
        bend_angle_deg=bend_angle_deg,
        within_day_rms=within_day_rms,
        span_scale=span_scale,
    )


class _AugmentedCellStateRHS(nn.Module):
    """Call-local augmented 3D ODE RHS `[dc_1/dt, dc_2/dt, ||f(c)||_2^2]` with exact NFE counter."""

    def __init__(self, node: CellStateNODE) -> None:
        super().__init__()
        self.node = node
        self.nfe: int = 0

    def forward(self, _t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        c_state = y[:2]
        dc_dt = self.node.vector_field(c_state)
        d_energy = torch.sum(dc_dt * dc_dt, dim=-1, keepdim=True)
        return torch.cat([dc_dt, d_energy], dim=-1)


class CellStateNODE(nn.Module):
    """Shared autonomous 2D Cell-State Neural ODE `dc/dt = f_{theta_c}(c)` (`2 -> 16 -> 2`, `tanh`)."""

    def __init__(self, cfg: CellStateConfig = _DEFAULT_CELLSTATE_CONFIG, *, seed: int = 0) -> None:
        super().__init__()
        if isinstance(cfg.state_dim, bool) or cfg.state_dim != 2:
            raise ValueError(f"CellStateConfig.state_dim must be 2, got {cfg.state_dim!r}.")
        _validate_positive_int("CellStateConfig.hidden_dim", cfg.hidden_dim)
        _validate_nonnegative_float("CellStateConfig.alpha_align", cfg.alpha_align)
        _validate_nonnegative_float("CellStateConfig.beta_path", cfg.beta_path)
        _validate_positive_float("CellStateConfig.rtol", cfg.rtol)
        _validate_positive_float("CellStateConfig.atol", cfg.atol)
        _validate_positive_int("CellStateConfig.max_num_steps", cfg.max_num_steps)

        self.cfg = cfg
        self.seed = int(seed)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            in_layer = nn.Linear(cfg.state_dim, cfg.hidden_dim, dtype=torch.float64)
            out_layer = nn.Linear(cfg.hidden_dim, cfg.state_dim, dtype=torch.float64)
            with torch.no_grad():
                out_layer.bias.copy_(torch.tensor(_INIT_OUTPUT_BIAS, dtype=torch.float64))

        self.net = nn.Sequential(in_layer, nn.Tanh(), out_layer)

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def vector_field(self, c: torch.Tensor) -> torch.Tensor:
        """Evaluate autonomous 2D `float64` vector field `f_{theta_c}(c)`."""
        if not isinstance(c, torch.Tensor):
            raise TypeError(f"c must be a torch.Tensor, got {type(c).__name__}.")
        if c.ndim < 1 or c.shape[-1] != self.cfg.state_dim:
            raise ValueError(
                f"c must have shape (..., {self.cfg.state_dim}), got {tuple(c.shape)}."
            )
        c_f64 = c.to(dtype=torch.float64, device=self._device())
        return self.net(c_f64)

    def integrate(
        self,
        times: Sequence[float] | np.ndarray | torch.Tensor,
        *,
        c0: torch.Tensor | None = None,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> CellStateTrajectory:
        """Integrate simultaneous 3D state `[c_1(t), c_2(t), E(t)]` via adaptive `dopri5`."""
        device = self._device()
        if isinstance(times, torch.Tensor):
            t_tensor = times.to(dtype=torch.float64, device=device)
        else:
            t_tensor = torch.as_tensor(np.asarray(times, dtype=np.float64), dtype=torch.float64, device=device)

        if t_tensor.ndim != 1 or t_tensor.numel() == 0:
            raise ValueError(f"times must be a non-empty 1D sequence, got shape {tuple(t_tensor.shape)}.")
        if not torch.isfinite(t_tensor).all():
            raise ValueError("times must contain only finite values.")
        if float(t_tensor[0].item()) != 0.0:
            raise ValueError(f"times[0] must equal 0.0, got {float(t_tensor[0].item())!r}.")
        if t_tensor.numel() >= 2 and bool((torch.diff(t_tensor) <= 0.0).any().item()):
            raise ValueError("times must be strictly increasing (diff > 0).")

        use_rtol = self.cfg.rtol if rtol is None else _validate_positive_float("rtol", rtol)
        use_atol = self.cfg.atol if atol is None else _validate_positive_float("atol", atol)

        if c0 is None:
            c0_tensor = torch.zeros(self.cfg.state_dim, dtype=torch.float64, device=device)
        else:
            if not isinstance(c0, torch.Tensor):
                raise TypeError(f"c0 must be a torch.Tensor or None, got {type(c0).__name__}.")
            c0_tensor = c0.to(dtype=torch.float64, device=device)
            if c0_tensor.shape != (self.cfg.state_dim,):
                raise ValueError(f"c0 must have shape ({self.cfg.state_dim},), got {tuple(c0_tensor.shape)}.")
            if not torch.isfinite(c0_tensor).all():
                raise ValueError("c0 must contain only finite values.")

        if t_tensor.numel() == 1:
            c_traj = c0_tensor.unsqueeze(0)
            delta_c = c_traj - c_traj[0:1]
            path_energy = torch.zeros((), dtype=torch.float64, device=device)
            return CellStateTrajectory(
                times=t_tensor,
                c=c_traj,
                delta_c=delta_c,
                path_energy=path_energy,
                nfe=0,
            )

        y0 = torch.cat([c0_tensor, torch.zeros(1, dtype=torch.float64, device=device)], dim=0)
        rhs = _AugmentedCellStateRHS(self)
        y_traj = odeint(
            rhs,
            y0,
            t_tensor,
            method="dopri5",
            rtol=use_rtol,
            atol=use_atol,
            options={"max_num_steps": self.cfg.max_num_steps},
        )
        c_traj = y_traj[:, : self.cfg.state_dim]
        delta_c = c_traj - c_traj[0:1]
        path_energy = y_traj[-1, self.cfg.state_dim]
        return CellStateTrajectory(
            times=t_tensor,
            c=c_traj,
            delta_c=delta_c,
            path_energy=path_energy,
            nfe=rhs.nfe,
        )

    def regularization_loss(
        self,
        sample_times: Sequence[float] | np.ndarray | torch.Tensor,
        c_hat: np.ndarray | torch.Tensor,
        *,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> tuple[torch.Tensor, CellStateTrajectory]:
        """Compute cell-state PCA alignment + continuous path-energy regularization loss."""
        device = self._device()
        if isinstance(sample_times, torch.Tensor):
            st_tensor = sample_times.to(dtype=torch.float64, device=device)
        else:
            st_tensor = torch.as_tensor(
                np.asarray(sample_times, dtype=np.float64), dtype=torch.float64, device=device
            )

        if st_tensor.ndim != 1 or st_tensor.numel() == 0:
            raise ValueError(
                f"sample_times must be a non-empty 1D sequence, got shape {tuple(st_tensor.shape)}."
            )
        if not torch.isfinite(st_tensor).all() or bool((st_tensor < 0.0).any().item()):
            raise ValueError("sample_times must be finite and non-negative (>= 0.0).")

        unique_times, inverse_idx = torch.unique(st_tensor, sorted=True, return_inverse=True)
        if float(unique_times[0].item()) != 0.0 or unique_times.numel() < 2:
            raise ValueError(
                "sample_times must include 0.0 and at least one strictly positive timepoint."
            )

        if isinstance(c_hat, torch.Tensor):
            c_hat_tensor = c_hat.to(dtype=torch.float64, device=device)
        else:
            c_hat_tensor = torch.as_tensor(
                np.asarray(c_hat, dtype=np.float64), dtype=torch.float64, device=device
            )

        expected_shape = (int(st_tensor.numel()), self.cfg.state_dim)
        if c_hat_tensor.shape != expected_shape:
            raise ValueError(f"c_hat must have shape {expected_shape}, got {tuple(c_hat_tensor.shape)}.")
        if not torch.isfinite(c_hat_tensor).all():
            raise ValueError("c_hat must contain only finite values.")

        traj = self.integrate(unique_times, c0=None, rtol=rtol, atol=atol)
        c_pred = traj.c[inverse_idx]
        align_mse = torch.mean(torch.sum((c_pred - c_hat_tensor) ** 2, dim=-1))
        loss = self.cfg.alpha_align * align_mse + self.cfg.beta_path * traj.path_energy
        return loss, traj

    def audit_solver_tolerance(
        self,
        times: Sequence[float] | np.ndarray | torch.Tensor,
        *,
        c0: torch.Tensor | None = None,
    ) -> SolverToleranceAudit:
        """Compare standard `(1e-6, 1e-8)` vs. tight `(1e-9, 1e-11)` `dopri5` trajectories (`Gate G3`)."""
        with torch.no_grad():
            traj_std = self.integrate(times, c0=c0, rtol=DEFAULT_ODE_RTOL, atol=DEFAULT_ODE_ATOL)
            traj_tight = self.integrate(times, c0=c0, rtol=TIGHT_ODE_RTOL, atol=TIGHT_ODE_ATOL)
            is_finite = bool(
                torch.isfinite(traj_std.c).all().item()
                and torch.isfinite(traj_tight.c).all().item()
                and torch.isfinite(traj_std.path_energy).all().item()
                and torch.isfinite(traj_tight.path_energy).all().item()
            )
            max_c_abs_diff = float(torch.max(torch.abs(traj_std.c - traj_tight.c)).item())
            max_energy_abs_diff = float(torch.abs(traj_std.path_energy - traj_tight.path_energy).item())
            passed = bool(is_finite and math.isfinite(max_c_abs_diff) and max_c_abs_diff <= GATE_G3_SHARE_TOL)
        return SolverToleranceAudit(
            max_c_abs_diff=max_c_abs_diff,
            max_energy_abs_diff=max_energy_abs_diff,
            nfe_standard=traj_std.nfe,
            nfe_tight=traj_tight.nfe,
            passed=passed,
        )

    def fit_standalone(
        self,
        pca_result: CellStatePCAResult,
        *,
        lr: float = 1e-2,
        max_epochs: int = 300,
        seed: int = 0,
    ) -> SolverToleranceAudit:
        """Fit `CellStateNODE` directly to `pca_result` and return `SolverToleranceAudit`."""
        lr_val = _validate_positive_float("lr", lr)
        _validate_positive_int("max_epochs", max_epochs)

        device = self._device()
        sample_times = torch.as_tensor(pca_result.sample_times, dtype=torch.float64, device=device)
        c_hat = torch.as_tensor(pca_result.c_hat, dtype=torch.float64, device=device)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            optimizer = torch.optim.Adam(self.parameters(), lr=lr_val)
            for _ in range(max_epochs):
                optimizer.zero_grad()
                loss, _ = self.regularization_loss(sample_times, c_hat)
                loss.backward()
                optimizer.step()

        unique_times = torch.unique(sample_times, sorted=True)
        return self.audit_solver_tolerance(unique_times)
