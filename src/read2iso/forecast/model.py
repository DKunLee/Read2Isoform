"""Contractive `(h_tilde, J)` splicing/isoform Neural ODE and centered Layer B joint solver (M08).

Defines the public surface specified in
`docs/m08-contractive-cellstate-ode/interface-contract-model.md` (v1.1, Safeguards M8-S2 & M8-S5):
- `SeqCoordODE`: Cross-gene shared 2D `CellStateNODE` driving bounded odd/even symmetry-preserving
  `(h_tilde, J)` + isoform/`UNK` trajectories from a shrunk Day-0 anchor (`eta_g(0)`) with exact
  displacement state `u_g(0) = 0` and time-invariant sequence sensitivities precomputed outside
  `torchdiffeq.odeint` (`Safeguard M8-S2`). Enforces `use_feature_prior=False` on `"A1_no_features"`
  (zero `Tier 0a` leak into `A1`), the 4-variant input matrix (`"A1_no_features"`, `"tier0a_only"`,
  `"full"`, `"A2_shuffled"`), and `compute_pair_distance_nt` across `M_g == 2` and `M_g >= 3` genes.
- `SingleGeneCoordModel`, `CenteredJointObjective`, and `fit_centered_joint`: Canonical `2x2`
  `(00, 10, 01, 11)` trajectory model with exact analytical piecewise-linear damping fast path
  (`phi_trajectory`) verified against `dopri5` (`phi_trajectory_dopri5`) to `< 1e-8`, centered
  sample deviations `u_s = L_tilde @ delta_phi_s`, and safe zero-parameter handling when
  `len(list(objective.parameters())) == 0` (`Safeguard M8-S5`).
- `layer_b_read_mixture_loglik`, `site2_only_centered_score`, and `verify_gate_g3` (`Gate G3`).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torchdiffeq import odeint

from read2iso.benchmark import source_hash
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    ShrunkPersistenceBaseline,
)
from read2iso.forecast.cellstate import (
    DEFAULT_ODE_ATOL,
    DEFAULT_ODE_RTOL,
    GATE_G3_SHARE_TOL,
    TIGHT_ODE_ATOL,
    TIGHT_ODE_RTOL,
    CellStateConfig,
    CellStateNODE,
    CellStatePCAResult,
)
from read2iso.forecast.features import (
    D_ISO0B,
    D_MOTIF,
    GeneFeatureBundle,
    MotifScannerEncoder,
    SitePairWindows,
    collate_site_windows,
    compute_choice_motif_vector,
)
from read2iso.joint import DEFAULT_LBFGS, GRAD_PER_READ_TOL, PackedGene, run_lbfgs
from read2iso.tokenizer import (
    GeneCohortRecord,
    GeneTokenization,
    SplicingTokenizer,
    centered_adapter_2x2,
)

H_MAX_DEFAULT: float = 6.0
J_MAX_DEFAULT: float = 6.0
KAPPA_MIN_DEFAULT: float = 0.1
KAPPA_MAX_DEFAULT: float = 5.0
SWAP_INVARIANCE_TOL: float = 1e-15
CHECKPOINT_SCHEMA_VERSION: int = 1

_CONTRACTION_TOL: float = 1e-12
_VALID_VARIANTS: frozenset[str] = frozenset(
    {"full", "tier0a_only", "tier0b_lean", "A1_no_features", "A2_shuffled", "A2_shuffled_lean"}
)
_VALID_DYNAMICS_MODES: frozenset[str] = frozenset({"finite_kappa", "instantaneous"})
_VALID_SINGLE_GENE_MODES: frozenset[str] = frozenset(
    {"coord_3d", "constant_marginal_1d", "independent_choice", "constant_association"}
)
_VALID_DEVIATION_MODES: frozenset[str] = frozenset(
    {"shared_J", "constant_marginal_r1a", "constant_marginal_r1b", "heterogeneous_r4", "full_contrast"}
)

ModelVariant = Literal[
    "full",
    "tier0a_only",
    "tier0b_lean",
    "A1_no_features",
    "A2_shuffled",
    "A2_shuffled_lean",
]
DynamicsMode = Literal["finite_kappa", "instantaneous"]
SingleGeneMode = Literal[
    "coord_3d",
    "constant_marginal_1d",
    "independent_choice",
    "constant_association",
]
DeviationMode = Literal[
    "shared_J",
    "constant_marginal_r1a",
    "constant_marginal_r1b",
    "heterogeneous_r4",
    "full_contrast",
]

__all__ = [
    "CHECKPOINT_SCHEMA_VERSION",
    "CenteredJointObjective",
    "CenteredJointResult",
    "CheckpointManifest",
    "DeviationMode",
    "DynamicsMode",
    "GateG3Report",
    "H_MAX_DEFAULT",
    "J_MAX_DEFAULT",
    "KAPPA_MAX_DEFAULT",
    "KAPPA_MIN_DEFAULT",
    "ModelVariant",
    "MultiDayGeneRecordProtocol",
    "SWAP_INVARIANCE_TOL",
    "SeqCoordODE",
    "SeqCoordODEConfig",
    "SingleGeneCoordModel",
    "SingleGeneMode",
    "compute_pair_distance_nt",
    "fit_centered_joint",
    "fit_shrunk_persistence_multiday",
    "layer_b_read_mixture_loglik",
    "load_seq_coord_ode_checkpoint",
    "save_seq_coord_ode_checkpoint",
    "site2_only_centered_score",
    "verify_gate_g3",
]


@dataclass(frozen=True)
class SeqCoordODEConfig:
    """Configuration for cross-gene `SeqCoordODE` (`Layer A` & `Layer B` Phase 1/2)."""

    variant: ModelVariant = "full"
    dynamics_mode: DynamicsMode = "finite_kappa"
    tier0a_dim: int = 14
    tier0b_iso_dim: int = D_ISO0B
    gene_context_dim: int = 4
    embed_dim: int = 16
    hidden_dim: int = 24
    cell_hidden_dim: int = 16
    h_max: float = H_MAX_DEFAULT
    j_max: float = J_MAX_DEFAULT
    kappa_min: float = KAPPA_MIN_DEFAULT
    kappa_max: float = KAPPA_MAX_DEFAULT
    alpha_cell_align: float = 1.0
    beta_cell_path: float = 1e-2
    lr: float = 3e-3
    weight_decay: float = 1e-3
    site_weight_decay: float = 1e-2
    max_epochs: int = 200
    patience: int = 25
    batch_genes: int = 256
    vocab_dropout_prob: float = 0.20
    rtol: float = DEFAULT_ODE_RTOL
    atol: float = DEFAULT_ODE_ATOL
    seed: int = 20261122
    lean_pair_rank: int = 2
    lean_site_weight_decay: float = 1e-1


@dataclass(frozen=True)
class CheckpointManifest:
    """Verified metadata paired with a weights-only `.pt` `SeqCoordODE` checkpoint (`M9-S5`)."""

    schema_version: int
    model_class: Literal["SeqCoordODE"]
    config: Mapping[str, object]
    state_sha256: str
    benchmark_source_hash: str
    dm_concentration: float
    fold: int | None
    excluded_confirmation_gene_count: int
    metadata: Mapping[str, object]


class MultiDayGeneRecordProtocol(Protocol):
    """Duck-typed gene count record satisfied by both `GeneCohortRecord` and `FiveDayGeneRecord`."""

    gene_id: str
    chrom: str
    split: str
    targets_masked: bool
    is_encoder_train_excluded: bool
    isoform_ids: tuple[str, ...]
    has_unk: bool
    token_names: tuple[str, ...]
    token_counts: np.ndarray
    day0_pooled_counts: np.ndarray
    day0_oov_observed_tx_count: int


@dataclass(frozen=True)
class GateG3Report:
    """Numerical solver, contraction, label-swap, and partial-read gradient audit (`Gate G3`)."""

    passed: bool
    max_share_drift_vs_tight: float
    max_label_swap_discrepancy: float
    contraction_verified: bool
    max_contraction_ratio_excess: float
    site2_only_grad_j_abs: float
    nfe_standard: int
    nfe_tight: int


@dataclass(frozen=True)
class CenteredJointResult:
    """Outcome of a single-gene `Layer B` fit under `CenteredJointObjective` (`u_s = L_tilde @ delta_phi_s`)."""

    gene_id: str
    sample_ids: tuple[str, ...]
    times: np.ndarray
    pi: np.ndarray
    phi_traj: np.ndarray
    delta_phi_sample: np.ndarray
    u: np.ndarray
    loglik_per_sample: np.ndarray
    objective: float
    objective_normalized: float
    grad_max: float
    n_reads_total: int
    converged: bool
    finite: bool
    nonfinite_seen: bool
    n_iter: int
    n_evals: int


_DEFAULT_SEQ_COORD_ODE_CONFIG = SeqCoordODEConfig()
_DEFAULT_BASELINE_FIT_CONFIG = BaselineFitConfig()


# ---------------------------------------------------------------------------
# Private validation helpers
# ---------------------------------------------------------------------------


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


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


def _zero_last_linear(seq: nn.Sequential) -> None:
    last = seq[-1]
    if isinstance(last, nn.Linear):
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)


def _validate_eval_times(
    eval_times: Sequence[float] | np.ndarray | torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, bool]:
    """Validate strictly increasing non-negative 1D times; return `(t_grid_with_0, prepended_zero)`."""
    if isinstance(eval_times, torch.Tensor):
        t_raw = eval_times.to(dtype=torch.float64, device=device)
    else:
        t_raw = torch.as_tensor(np.asarray(eval_times, dtype=np.float64), dtype=torch.float64, device=device)
    if t_raw.ndim != 1 or t_raw.numel() == 0:
        raise ValueError(f"eval_times must be a non-empty 1D sequence, got shape {tuple(t_raw.shape)}.")
    if not torch.isfinite(t_raw).all() or bool((t_raw < 0.0).any().item()):
        raise ValueError("eval_times must contain only finite non-negative values.")
    if t_raw.numel() >= 2 and bool((torch.diff(t_raw) <= 0.0).any().item()):
        raise ValueError("eval_times must be strictly increasing.")
    if float(t_raw[0].item()) > 0.0:
        zero = torch.zeros((1,), dtype=torch.float64, device=device)
        return torch.cat([zero, t_raw], dim=0), True
    return t_raw, False


# ---------------------------------------------------------------------------
# Pair Distance Helper (`Safeguard M8-S2`)
# ---------------------------------------------------------------------------


def compute_pair_distance_nt(
    tokenization: GeneTokenization,
    site_m: int,
    site_mp: int,
) -> float:
    """Return non-negative inter-site genomic separation in nt (`Safeguard M8-S2`).

    Uses `float(max(0, tokenization.intervening_exonic_nt))` when `len(tokenization.sites) == 2`
    and `intervening_exonic_nt is not None`, and symmetric `intron_span` gap
    `float(max(0, max(span_m[0], span_mp[0]) - min(span_m[1], span_mp[1])))` when
    `len(tokenization.sites) >= 3` or `intervening_exonic_nt is None`.
    """
    n_sites = len(tokenization.sites)
    if (
        isinstance(site_m, bool)
        or isinstance(site_mp, bool)
        or not isinstance(site_m, (int, np.integer))
        or not isinstance(site_mp, (int, np.integer))
    ):
        raise IndexError(f"Site indices must be integers in [0, {n_sites}), got ({site_m!r}, {site_mp!r}).")

    m_idx = int(site_m)
    mp_idx = int(site_mp)
    if m_idx < 0 or m_idx >= n_sites or mp_idx < 0 or mp_idx >= n_sites:
        raise IndexError(f"Site indices ({m_idx}, {mp_idx}) out of bounds for {n_sites} sites.")
    if m_idx == mp_idx:
        raise ValueError(f"site_m and site_mp must be distinct, got ({m_idx}, {mp_idx}).")

    if n_sites == 2 and tokenization.intervening_exonic_nt is not None:
        return float(max(0, int(tokenization.intervening_exonic_nt)))

    span_m = tokenization.sites[m_idx].intron_span
    span_mp = tokenization.sites[mp_idx].intron_span
    gap = max(int(span_m[0]), int(span_mp[0])) - min(int(span_m[1]), int(span_mp[1]))
    return float(max(0, gap))


# ---------------------------------------------------------------------------
# Cross-Gene `SeqCoordODE` (`Safeguard M8-S2`)
# ---------------------------------------------------------------------------


class _CombinedContractiveRHS(nn.Module):
    """Joint ODE RHS `[dc/dt, dE/dt, du/dt]` with precomputed sensitivities and NFE counter."""

    def __init__(
        self,
        cell_ode: CellStateNODE,
        c0: torch.Tensor,
        w_all: torch.Tensor,
        kappa_all: torch.Tensor,
        bounds_all: torch.Tensor,
    ) -> None:
        super().__init__()
        self.cell_ode = cell_ode
        self.c0 = c0
        self.w_all = w_all
        self.kappa_all = kappa_all
        self.bounds_all = bounds_all
        self.nfe: int = 0

    def forward(self, _t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        self.nfe += 1
        c_state = y[:2]
        dc_dt = self.cell_ode.vector_field(c_state)
        d_energy = torch.sum(dc_dt * dc_dt, dim=-1, keepdim=True)
        if self.w_all.shape[0] == 0:
            return torch.cat([dc_dt, d_energy], dim=-1)
        u_state = y[3:]
        delta_c = c_state - self.c0
        u_star = self.bounds_all * torch.tanh((self.w_all @ delta_c) / self.bounds_all)
        du_dt = -self.kappa_all * (u_state - u_star)
        return torch.cat([dc_dt, d_energy, du_dt], dim=-1)


def _extract_site_windows_raw_pair(
    wins: Sequence[SitePairWindows],
    *,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract deterministic `(M, D_MOTIF)` raw motif vectors directly from `SitePairWindows` (`M9-D2`)."""
    if not wins:
        empty = torch.zeros((0, D_MOTIF), dtype=torch.float64, device=device)
        return empty, empty
    raw0 = np.stack([compute_choice_motif_vector(w.choice_0) for w in wins], axis=0).astype(np.float64, copy=False)
    raw1 = np.stack([compute_choice_motif_vector(w.choice_1) for w in wins], axis=0).astype(np.float64, copy=False)
    return (
        torch.as_tensor(raw0, dtype=torch.float64, device=device),
        torch.as_tensor(raw1, dtype=torch.float64, device=device),
    )


def _validate_multiday_sample_times(
    sample_times: Sequence[float] | np.ndarray,
    records: Sequence[MultiDayGeneRecordProtocol],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Validate 1D finite non-negative `sample_times` (`S >= 2`, has `0.0` and `> 0.0`) against records.

    Returns `(times_arr, target_mask, unique_pos_times, target_time_index)`.
    """
    raw = np.asarray(sample_times)
    if raw.dtype == np.bool_ or raw.ndim != 1 or raw.shape[0] < 2:
        raise ValueError(f"sample_times must be a 1D sequence with length >= 2, got shape {raw.shape} dtype {raw.dtype}.")
    times_arr = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(times_arr).all() or bool((times_arr < 0.0).any()):
        raise ValueError("sample_times must contain only finite non-negative values.")
    day0_mask = times_arr == 0.0
    target_mask = times_arr > 0.0
    if not bool(day0_mask.any()):
        raise ValueError("sample_times must contain at least one 0.0 sample.")
    if not bool(target_mask.any()):
        raise ValueError("sample_times must contain at least one strictly positive sample time.")

    n_samples = int(times_arr.shape[0])
    for rec in records:
        tc = np.asarray(rec.token_counts)
        if tc.ndim != 2 or tc.shape[0] != n_samples:
            raise ValueError(
                f"Gene {rec.gene_id!r} token_counts shape {tc.shape} does not match len(sample_times)={n_samples}."
            )
        if tc.shape[1] != len(rec.token_names):
            raise ValueError(
                f"Gene {rec.gene_id!r} token_counts columns ({tc.shape[1]}) != len(token_names) ({len(rec.token_names)})."
            )

    target_times = times_arr[target_mask]
    unique_pos_times = np.unique(target_times)
    target_time_index = np.searchsorted(unique_pos_times, target_times).astype(np.int64, copy=False)
    return times_arr, target_mask, unique_pos_times, target_time_index


@dataclass
class _PackedODEStepBatch:
    """Pre-packed `torch.float64` batch tensors for vectorized `SeqCoordODE` training/validation."""

    n_genes: int
    c_max: int
    day0_pad: torch.Tensor
    n0_totals: torch.Tensor
    tok_mask: torch.Tensor
    has_unk_rows: torch.Tensor
    has_unk_cols: torch.Tensor
    target_pad: torch.Tensor
    target_row_totals: torch.Tensor
    total_target_reads: float
    t0a_flat: torch.Tensor
    t0b_iso_flat: torch.Tensor
    iso_gene_idx: torch.Tensor
    iso_col_idx: torch.Tensor
    iso_counts_inv: torch.Tensor
    ctx_std_mat: torch.Tensor
    # Active site-level tensors (empty when variant has no site head or no site_level genes)
    site_raw_0: torch.Tensor
    site_raw_1: torch.Tensor
    site_edge_iso_idx: torch.Tensor
    site_edge_site_idx: torch.Tensor
    site_edge_b_val: torch.Tensor
    # Active pair-level tensors (empty when no active_pairs)
    pair_left_site_idx: torch.Tensor
    pair_right_site_idx: torch.Tensor
    pair_scaled_dist: torch.Tensor
    pair_edge_iso_idx: torch.Tensor
    pair_edge_pair_idx: torch.Tensor
    pair_edge_p_val: torch.Tensor
    # Multi-horizon schedule tensors (defaults match M08 Day-3/Day-5 3+3 schedule)
    unique_pos_times: torch.Tensor
    target_time_index: torch.Tensor


class SeqCoordODE(nn.Module):
    """Cross-gene shared 2D Cell-State Neural ODE + contractive `(h_tilde, J)` + isoform/`UNK` forecaster.

    Enforces `Safeguard M8-S2` variant isolation (`ShrunkPersistenceBaseline(use_feature_prior=False)`
    and disabled `iso_head` / `MotifScannerEncoder` / `W_psi` on `"A1_no_features"`, `15D` `iso_head`
    only on `"tier0a_only"`, `31D` `iso_head` + `152`-param odd-symmetric linear/low-rank bilinear
    pathway on `"tier0b_lean"` / `"A2_shuffled_lean"` (`M9-S2`, `M9-D2`), and full `31D` `iso_head` +
    active sites + active pairs `P_g` on `"full"` and `"A2_shuffled"`), precomputing time-invariant
    sequence embeddings, sensitivities, and bounded damping rates `kappa in [kappa_min, kappa_max]`
    outside `odeint` from exact `u_g(0) = 0`.
    """

    def __init__(self, cfg: SeqCoordODEConfig = _DEFAULT_SEQ_COORD_ODE_CONFIG) -> None:
        super().__init__()
        if cfg.variant not in _VALID_VARIANTS:
            raise ValueError(f"Unsupported variant {cfg.variant!r}; expected one of {sorted(_VALID_VARIANTS)}.")
        if cfg.dynamics_mode not in _VALID_DYNAMICS_MODES:
            raise ValueError(
                f"Unsupported dynamics_mode {cfg.dynamics_mode!r}; expected one of {sorted(_VALID_DYNAMICS_MODES)}."
            )

        _validate_positive_int("tier0a_dim", cfg.tier0a_dim)
        _validate_positive_int("tier0b_iso_dim", cfg.tier0b_iso_dim)
        _validate_positive_int("gene_context_dim", cfg.gene_context_dim)
        _validate_positive_int("embed_dim", cfg.embed_dim)
        _validate_positive_int("hidden_dim", cfg.hidden_dim)
        _validate_positive_int("cell_hidden_dim", cfg.cell_hidden_dim)
        _validate_positive_int("max_epochs", cfg.max_epochs)
        _validate_positive_int("patience", cfg.patience)
        _validate_positive_int("batch_genes", cfg.batch_genes)

        h_max = _validate_positive_float("h_max", cfg.h_max)
        j_max = _validate_positive_float("j_max", cfg.j_max)
        kappa_min = _validate_positive_float("kappa_min", cfg.kappa_min)
        kappa_max = _validate_positive_float("kappa_max", cfg.kappa_max)
        if kappa_max <= kappa_min:
            raise ValueError(f"kappa_max ({kappa_max}) must be strictly greater than kappa_min ({kappa_min}).")

        _validate_nonnegative_float("alpha_cell_align", cfg.alpha_cell_align)
        _validate_nonnegative_float("beta_cell_path", cfg.beta_cell_path)
        _validate_positive_float("lr", cfg.lr)
        _validate_nonnegative_float("weight_decay", cfg.weight_decay)
        _validate_nonnegative_float("site_weight_decay", cfg.site_weight_decay)
        _validate_positive_float("rtol", cfg.rtol)
        _validate_positive_float("atol", cfg.atol)

        vdrop = _validate_nonnegative_float("vocab_dropout_prob", cfg.vocab_dropout_prob)
        if vdrop >= 1.0:
            raise ValueError(f"vocab_dropout_prob must be in [0.0, 1.0), got {cfg.vocab_dropout_prob!r}.")
        _validate_positive_int("lean_pair_rank", cfg.lean_pair_rank)
        _validate_nonnegative_float("lean_site_weight_decay", cfg.lean_site_weight_decay)

        self.cfg = cfg
        self._h_max = h_max
        self._j_max = j_max
        self._kappa_min = kappa_min
        self._kappa_max = kappa_max
        self._is_lean_variant: bool = cfg.variant in {"tier0b_lean", "A2_shuffled_lean"}
        self._uses_tier0b_iso: bool = cfg.variant in {"full", "A2_shuffled", "tier0b_lean", "A2_shuffled_lean"}

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg.seed))

            self.anchor = ShrunkPersistenceBaseline(
                use_feature_prior=(cfg.variant != "A1_no_features"),
                iso_feature_dim=cfg.tier0a_dim,
            )
            self.register_buffer("_ctx_mean", torch.zeros((cfg.gene_context_dim,), dtype=torch.float64))
            self.register_buffer("_ctx_std", torch.ones((cfg.gene_context_dim,), dtype=torch.float64))
            self.register_buffer("_motif_delta_rms", torch.ones((D_MOTIF,), dtype=torch.float64))

            self.cell_ode = CellStateNODE(
                CellStateConfig(
                    hidden_dim=cfg.cell_hidden_dim,
                    alpha_align=cfg.alpha_cell_align,
                    beta_path=cfg.beta_cell_path,
                    rtol=cfg.rtol,
                    atol=cfg.atol,
                ),
                seed=cfg.seed,
            )

            self.unk_head = nn.Sequential(
                nn.Linear(cfg.gene_context_dim, cfg.hidden_dim, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(cfg.hidden_dim, 2, dtype=torch.float64),
            )
            _zero_last_linear(self.unk_head)
            self.unk_kappa_head = nn.Sequential(
                nn.Linear(cfg.gene_context_dim, cfg.hidden_dim, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(cfg.hidden_dim, 1, dtype=torch.float64),
            )

            if cfg.variant == "A1_no_features":
                self.iso_head: nn.Sequential | None = None
                self.iso_kappa_head: nn.Sequential | None = None
            else:
                iso_in_dim = cfg.tier0a_dim + 1 + (cfg.tier0b_iso_dim if self._uses_tier0b_iso else 0)
                self.iso_head = nn.Sequential(
                    nn.Linear(iso_in_dim, cfg.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(cfg.hidden_dim, 2, dtype=torch.float64),
                )
                _zero_last_linear(self.iso_head)
                self.iso_kappa_head = nn.Sequential(
                    nn.Linear(iso_in_dim, cfg.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(cfg.hidden_dim, 1, dtype=torch.float64),
                )

            if cfg.variant in {"full", "A2_shuffled"}:
                self.motif_encoder: MotifScannerEncoder | None = MotifScannerEncoder(
                    embed_dim=cfg.embed_dim,
                    hidden_dim=cfg.hidden_dim,
                )
                self.site_head: nn.Sequential | None = nn.Sequential(
                    nn.Linear(2 * cfg.embed_dim, cfg.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(cfg.hidden_dim, 2, dtype=torch.float64),
                )
                _zero_last_linear(self.site_head)
                self.site_kappa_head: nn.Sequential | None = nn.Sequential(
                    nn.Linear(2 * cfg.embed_dim, cfg.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(cfg.hidden_dim, 1, dtype=torch.float64),
                )
                self.pair_head: nn.Sequential | None = nn.Sequential(
                    nn.Linear(2 * cfg.embed_dim + 1, cfg.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(cfg.hidden_dim, 2 * cfg.embed_dim * cfg.embed_dim, dtype=torch.float64),
                )
                _zero_last_linear(self.pair_head)
                self.pair_kappa_head: nn.Sequential | None = nn.Sequential(
                    nn.Linear(3 * cfg.embed_dim + 1, cfg.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(cfg.hidden_dim, 1, dtype=torch.float64),
                )
                self.lean_site_linear: nn.Linear | None = None
                self.lean_pair_u: nn.Parameter | None = None
                self.lean_pair_s: nn.Parameter | None = None
                self.lean_pair_raw_gamma: nn.Parameter | None = None
                self.lean_site_raw_kappa: nn.Parameter | None = None
                self.lean_pair_raw_kappa: nn.Parameter | None = None
            elif self._is_lean_variant:
                self.motif_encoder = None
                self.site_head = None
                self.site_kappa_head = None
                self.pair_head = None
                self.pair_kappa_head = None
                self.lean_site_linear = nn.Linear(D_MOTIF, 2, bias=False, dtype=torch.float64)
                nn.init.zeros_(self.lean_site_linear.weight)
                self.lean_pair_u = nn.Parameter(self._make_lean_pair_u_init(device="cpu"))
                self.lean_pair_s = nn.Parameter(torch.zeros((2, cfg.lean_pair_rank), dtype=torch.float64))
                self.lean_pair_raw_gamma = nn.Parameter(torch.zeros((2,), dtype=torch.float64))
                self.lean_site_raw_kappa = nn.Parameter(torch.zeros((), dtype=torch.float64))
                self.lean_pair_raw_kappa = nn.Parameter(torch.zeros((), dtype=torch.float64))
            else:
                self.motif_encoder = None
                self.site_head = None
                self.site_kappa_head = None
                self.pair_head = None
                self.pair_kappa_head = None
                self.lean_site_linear = None
                self.lean_pair_u = None
                self.lean_pair_s = None
                self.lean_pair_raw_gamma = None
                self.lean_site_raw_kappa = None
                self.lean_pair_raw_kappa = None

    def _make_lean_pair_u_init(self, *, device: torch.device | str = "cpu") -> torch.Tensor:
        """Deterministic nonzero L2-normalized `(2, R, 24)` factor scaled by `1/sqrt(24)` (`M9-S2`, `M9-D2`)."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(self.cfg.seed) + 7919)
            u_raw = torch.randn((2, self.cfg.lean_pair_rank, D_MOTIF), dtype=torch.float64)
        norms = torch.clamp(torch.linalg.norm(u_raw, dim=-1, keepdim=True), min=1e-12)
        u_unit = u_raw / norms
        return (u_unit / math.sqrt(float(D_MOTIF))).to(dtype=torch.float64, device=device)

    def _update_motif_delta_rms(
        self,
        pre_train_raw: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        """Update persistent `_motif_delta_rms` buffer strictly from active training-fold sites (`M9-D2`)."""
        if not self._is_lean_variant:
            return
        deltas = [raw1 - raw0 for raw0, raw1 in pre_train_raw.values() if raw0.shape[0] > 0]
        if not deltas:
            self._motif_delta_rms.fill_(1.0)
            return
        all_delta = torch.cat(deltas, dim=0).to(dtype=torch.float64, device=self._motif_delta_rms.device)
        rms = torch.sqrt(torch.mean(all_delta * all_delta, dim=0))
        self._motif_delta_rms.copy_(torch.clamp(rms, min=1e-6))

    def _lean_site_sensitivities_and_kappas(
        self,
        delta_r_tilde: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute odd-symmetric linear `W_h` `(M, 2)` and scalar `kappa_h` `(M,)` (`M9-S2`)."""
        assert self.lean_site_linear is not None and self.lean_site_raw_kappa is not None
        w_h = self.lean_site_linear(delta_r_tilde)
        kappa_h = self._bound_kappa(self.lean_site_raw_kappa).expand(delta_r_tilde.shape[0])
        return w_h, kappa_h

    def _lean_pair_sensitivities_and_kappas(
        self,
        delta_r_m: torch.Tensor,
        delta_r_mp: torch.Tensor,
        scaled_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute low-rank symmetric bilinear `w_J` `(P, 2)` and scalar `kappa_J` `(P,)` (`M9-S2`)."""
        assert (
            self.lean_pair_u is not None
            and self.lean_pair_s is not None
            and self.lean_pair_raw_gamma is not None
            and self.lean_pair_raw_kappa is not None
        )
        proj_m = torch.einsum("drf,pf->pdr", self.lean_pair_u, delta_r_m)
        proj_mp = torch.einsum("drf,pf->pdr", self.lean_pair_u, delta_r_mp)
        bilinear = torch.sum(self.lean_pair_s.unsqueeze(0) * (proj_m * proj_mp), dim=-1)
        gamma = F.softplus(self.lean_pair_raw_gamma)
        decay = torch.exp(-scaled_dist.unsqueeze(-1) * gamma.unsqueeze(0))
        w_j = decay * bilinear
        kappa_j = self._bound_kappa(self.lean_pair_raw_kappa).expand(delta_r_m.shape[0])
        return w_j, kappa_j

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _bound_kappa(self, raw_logit: torch.Tensor) -> torch.Tensor:
        """Map unconstrained scalar logits strictly into `[kappa_min, kappa_max]`."""
        return self._kappa_min + (self._kappa_max - self._kappa_min) * torch.sigmoid(raw_logit)

    def _site_sensitivities_and_kappas(
        self,
        delta_e: torch.Tensor,
        mean_e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute odd-symmetric `W_h` `(M, 2)` and even-symmetric `kappa_h` `(M,)`."""
        assert self.site_head is not None and self.site_kappa_head is not None
        h_pos = self.site_head(torch.cat([delta_e, mean_e], dim=-1))
        h_neg = self.site_head(torch.cat([-delta_e, mean_e], dim=-1))
        w_h = 0.5 * (h_pos - h_neg)
        k_in = torch.cat([delta_e * delta_e, mean_e], dim=-1)
        kappa_h = self._bound_kappa(self.site_kappa_head(k_in).squeeze(-1))
        return w_h, kappa_h

    def _pair_sensitivities_and_kappas(
        self,
        delta_e_m: torch.Tensor,
        delta_e_mp: torch.Tensor,
        mean_e_m: torch.Tensor,
        mean_e_mp: torch.Tensor,
        scaled_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute symmetric bilinear odd-in-each-`delta_e` `w_J` `(P, 2)` and even `kappa_J` `(P,)`."""
        assert self.pair_head is not None and self.pair_kappa_head is not None
        p_count = delta_e_m.shape[0]
        e_dim = self.cfg.embed_dim
        mean_avg = 0.5 * (mean_e_m + mean_e_mp)
        mean_abs_diff = torch.abs(mean_e_m - mean_e_mp)
        dist_col = scaled_dist.unsqueeze(-1)

        pair_ctx = torch.cat([mean_avg, mean_abs_diff, dist_col], dim=-1)  # (P, 2E + 1)
        mat_raw = self.pair_head(pair_ctx).view(p_count, 2, e_dim, e_dim)
        mat_sym = 0.5 * (mat_raw + mat_raw.transpose(-1, -2))  # (P, 2, E, E)
        w_j = torch.einsum("pi,pdij,pj->pd", delta_e_m, mat_sym, delta_e_mp)  # (P, 2)

        de_sq_sum = delta_e_m * delta_e_m + delta_e_mp * delta_e_mp
        k_ctx = torch.cat([de_sq_sum, mean_avg, mean_abs_diff, dist_col], dim=-1)  # (P, 3E + 1)
        kappa_j = self._bound_kappa(self.pair_kappa_head(k_ctx).squeeze(-1))  # (P,)
        return w_j, kappa_j

    def _precompute_single_gene_ode_terms(
        self,
        record: MultiDayGeneRecordProtocol,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, tuple[int, int]],
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Precompute time-invariant `(eta0, w_all, kappa_all, bounds_all, slices, b_act, p_tilde)`."""
        device = self._device()
        k_g = len(record.isoform_ids)
        if features.gene_context.shape != (self.cfg.gene_context_dim,):
            raise ValueError(
                f"Expected gene_context shape {(self.cfg.gene_context_dim,)}, got {features.gene_context.shape}."
            )
        if self.cfg.variant != "A1_no_features" and features.tier0a_centered.shape != (k_g, self.cfg.tier0a_dim):
            raise ValueError(
                f"Expected tier0a_centered shape {(k_g, self.cfg.tier0a_dim)}, got {features.tier0a_centered.shape}."
            )
        if self._uses_tier0b_iso and features.tier0b_iso_centered.shape != (
            k_g,
            self.cfg.tier0b_iso_dim,
        ):
            raise ValueError(
                f"Expected tier0b_iso_centered shape {(k_g, self.cfg.tier0b_iso_dim)}, "
                f"got {features.tier0b_iso_centered.shape}."
            )

        pi0_shrunk = self.anchor.shrunk_day0_probs_tensor(record, features).to(dtype=torch.float64, device=device)  # type: ignore[arg-type]
        eta0 = torch.log(torch.clamp(pi0_shrunk, min=1e-300))

        w_parts: list[torch.Tensor] = []
        k_parts: list[torch.Tensor] = []
        b_parts: list[torch.Tensor] = []
        slices: dict[str, tuple[int, int]] = {}
        cursor = 0

        # 1. UNK head (active in all variants when record.has_unk)
        if record.has_unk:
            ctx = torch.as_tensor(features.gene_context, dtype=torch.float64, device=device)
            ctx_std = (ctx - self._ctx_mean) / self._ctx_std
            w_unk = self.unk_head(ctx_std).unsqueeze(0)  # (1, 2)
            k_unk = self._bound_kappa(self.unk_kappa_head(ctx_std)).reshape(1)  # (1,)
            w_parts.append(w_unk)
            k_parts.append(k_unk)
            b_parts.append(torch.full((1,), self._h_max, dtype=torch.float64, device=device))
            slices["unk"] = (cursor, cursor + 1)
            cursor += 1
        else:
            slices["unk"] = (cursor, cursor)

        # 2. Isoform head (disabled on A1_no_features)
        if self.iso_head is not None and self.iso_kappa_head is not None:
            eta0_known = eta0[:k_g]
            eta0_known_c = eta0_known - eta0_known.mean()
            t0a = torch.as_tensor(features.tier0a_centered, dtype=torch.float64, device=device)
            iso_inputs = [t0a, eta0_known_c.unsqueeze(1)]
            if self._uses_tier0b_iso:
                t0b = torch.as_tensor(features.tier0b_iso_centered, dtype=torch.float64, device=device)
                iso_inputs.insert(1, t0b)
            iso_feat = torch.cat(iso_inputs, dim=1)
            w_iso = self.iso_head(iso_feat)  # (K_g, 2)
            k_iso = self._bound_kappa(self.iso_kappa_head(iso_feat).squeeze(-1))  # (K_g,)
            w_parts.append(w_iso)
            k_parts.append(k_iso)
            b_parts.append(torch.full((k_g,), self._h_max, dtype=torch.float64, device=device))
            slices["iso"] = (cursor, cursor + k_g)
            cursor += k_g
        else:
            slices["iso"] = (cursor, cursor)

        # 3. Site and pair heads (active on full / A2_shuffled and tier0b_lean / A2_shuffled_lean for site_level genes)
        b_act_t: torch.Tensor | None = None
        p_tilde_t: torch.Tensor | None = None
        if (
            self.motif_encoder is not None
            and tokenization.representation_mode == "site_level"
            and len(tokenization.active_site_indices) > 0
        ):
            active_sites = tokenization.active_site_indices
            m_act = len(active_sites)
            active_wins = [features.site_windows[m] for m in active_sites]
            c0_b, c1_b = collate_site_windows(active_wins, device=device)
            delta_e, mean_e = self.motif_encoder(c0_b, c1_b)  # (M_act, E)

            w_h, k_h = self._site_sensitivities_and_kappas(delta_e, mean_e)
            w_parts.append(w_h)
            k_parts.append(k_h)
            b_parts.append(torch.full((m_act,), self._h_max, dtype=torch.float64, device=device))
            slices["site"] = (cursor, cursor + m_act)
            cursor += m_act
            b_act_t = torch.as_tensor(tokenization.b_tilde_active, dtype=torch.float64, device=device)

            if len(tokenization.active_pairs) > 0:
                site_pos = {orig_m: pos for pos, orig_m in enumerate(active_sites)}
                left_idx = [site_pos[m_a] for m_a, _ in tokenization.active_pairs]
                right_idx = [site_pos[m_b] for _, m_b in tokenization.active_pairs]
                dists = [
                    math.log1p(compute_pair_distance_nt(tokenization, m_a, m_b)) / 10.0
                    for m_a, m_b in tokenization.active_pairs
                ]
                dist_t = torch.tensor(dists, dtype=torch.float64, device=device)
                w_j, k_j = self._pair_sensitivities_and_kappas(
                    delta_e[left_idx],
                    delta_e[right_idx],
                    mean_e[left_idx],
                    mean_e[right_idx],
                    dist_t,
                )
                p_cnt = len(tokenization.active_pairs)
                w_parts.append(w_j)
                k_parts.append(k_j)
                b_parts.append(torch.full((p_cnt,), self._j_max, dtype=torch.float64, device=device))
                slices["pair"] = (cursor, cursor + p_cnt)
                cursor += p_cnt
                p_tilde_t = torch.as_tensor(tokenization.p_tilde, dtype=torch.float64, device=device)
            else:
                slices["pair"] = (cursor, cursor)
        elif (
            self._is_lean_variant
            and tokenization.representation_mode == "site_level"
            and len(tokenization.active_site_indices) > 0
        ):
            active_sites = tokenization.active_site_indices
            m_act = len(active_sites)
            active_wins = [features.site_windows[m] for m in active_sites]
            raw0, raw1 = _extract_site_windows_raw_pair(active_wins, device=device)
            delta_r_tilde = (raw1 - raw0) / self._motif_delta_rms.unsqueeze(0)

            w_h, k_h = self._lean_site_sensitivities_and_kappas(delta_r_tilde)
            w_parts.append(w_h)
            k_parts.append(k_h)
            b_parts.append(torch.full((m_act,), self._h_max, dtype=torch.float64, device=device))
            slices["site"] = (cursor, cursor + m_act)
            cursor += m_act
            b_act_t = torch.as_tensor(tokenization.b_tilde_active, dtype=torch.float64, device=device)

            if len(tokenization.active_pairs) > 0:
                site_pos = {orig_m: pos for pos, orig_m in enumerate(active_sites)}
                left_idx = [site_pos[m_a] for m_a, _ in tokenization.active_pairs]
                right_idx = [site_pos[m_b] for _, m_b in tokenization.active_pairs]
                dists = [
                    math.log1p(compute_pair_distance_nt(tokenization, m_a, m_b)) / 10.0
                    for m_a, m_b in tokenization.active_pairs
                ]
                dist_t = torch.tensor(dists, dtype=torch.float64, device=device)
                w_j, k_j = self._lean_pair_sensitivities_and_kappas(
                    delta_r_tilde[left_idx],
                    delta_r_tilde[right_idx],
                    dist_t,
                )
                p_cnt = len(tokenization.active_pairs)
                w_parts.append(w_j)
                k_parts.append(k_j)
                b_parts.append(torch.full((p_cnt,), self._j_max, dtype=torch.float64, device=device))
                slices["pair"] = (cursor, cursor + p_cnt)
                cursor += p_cnt
                p_tilde_t = torch.as_tensor(tokenization.p_tilde, dtype=torch.float64, device=device)
            else:
                slices["pair"] = (cursor, cursor)
        else:
            slices["site"] = (cursor, cursor)
            slices["pair"] = (cursor, cursor)

        if w_parts:
            w_all = torch.cat(w_parts, dim=0)
            kappa_all = torch.cat(k_parts, dim=0)
            bounds_all = torch.cat(b_parts, dim=0)
        else:
            w_all = torch.zeros((0, 2), dtype=torch.float64, device=device)
            kappa_all = torch.zeros((0,), dtype=torch.float64, device=device)
            bounds_all = torch.zeros((0,), dtype=torch.float64, device=device)

        return eta0, w_all, kappa_all, bounds_all, slices, b_act_t, p_tilde_t

    def _integrate_gene_trajectory_with_nfe(
        self,
        record: MultiDayGeneRecordProtocol,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
        eval_times: Sequence[float] | np.ndarray | torch.Tensor,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        u0_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        """Return `(pi_traj (T, C_g), u_traj (T, D_u), nfe)` with optional initial state `u0_override`."""
        device = self._device()
        t_grid, prepended_zero = _validate_eval_times(eval_times, device)
        use_rtol = self.cfg.rtol if rtol is None else _validate_positive_float("rtol", rtol)
        use_atol = self.cfg.atol if atol is None else _validate_positive_float("atol", atol)

        eta0, w_all, kappa_all, bounds_all, slices, b_act_t, p_tilde_t = self._precompute_single_gene_ode_terms(
            record, tokenization, features
        )
        d_u = int(w_all.shape[0])
        c0 = torch.zeros((2,), dtype=torch.float64, device=device)

        if t_grid.numel() == 1:
            u_traj = (
                u0_override.to(dtype=torch.float64, device=device).unsqueeze(0)
                if u0_override is not None
                else torch.zeros((1, d_u), dtype=torch.float64, device=device)
            )
            nfe = 0
        elif self.cfg.dynamics_mode == "instantaneous":
            c_traj = self.cell_ode.integrate(t_grid, c0=c0, rtol=use_rtol, atol=use_atol)
            nfe = c_traj.nfe
            if d_u == 0:
                u_traj = torch.zeros((t_grid.numel(), 0), dtype=torch.float64, device=device)
            else:
                u_traj = bounds_all.unsqueeze(0) * torch.tanh(
                    (c_traj.delta_c @ w_all.T) / bounds_all.unsqueeze(0)
                )
        else:
            u0 = (
                u0_override.to(dtype=torch.float64, device=device)
                if u0_override is not None
                else torch.zeros((d_u,), dtype=torch.float64, device=device)
            )
            y0 = torch.cat([c0, torch.zeros((1,), dtype=torch.float64, device=device), u0], dim=0)
            rhs = _CombinedContractiveRHS(self.cell_ode, c0, w_all, kappa_all, bounds_all)
            y_traj = odeint(
                rhs,
                y0,
                t_grid,
                method="dopri5",
                rtol=use_rtol,
                atol=use_atol,
                options={"max_num_steps": self.cell_ode.cfg.max_num_steps},
            )
            u_traj = y_traj[:, 3:]
            nfe = rhs.nfe

        if prepended_zero:
            u_traj = u_traj[1:]

        t_len = u_traj.shape[0]
        k_g = len(record.isoform_ids)
        known_shift = torch.zeros((t_len, k_g), dtype=torch.float64, device=device)

        iso_s, iso_e = slices["iso"]
        if iso_e > iso_s:
            u_iso = u_traj[:, iso_s:iso_e]
            known_shift = known_shift + (u_iso - u_iso.mean(dim=1, keepdim=True))

        site_s, site_e = slices["site"]
        if site_e > site_s and b_act_t is not None:
            u_site = u_traj[:, site_s:site_e]  # (T, M_act)
            raw_site = u_site @ b_act_t.T  # (T, K_g)
            known_shift = known_shift + (raw_site - raw_site.mean(dim=1, keepdim=True))

        pair_s, pair_e = slices["pair"]
        if pair_e > pair_s and p_tilde_t is not None:
            u_pair = u_traj[:, pair_s:pair_e]  # (T, P)
            raw_pair = u_pair @ p_tilde_t.T  # (T, K_g)
            known_shift = known_shift + (raw_pair - raw_pair.mean(dim=1, keepdim=True))

        if record.has_unk:
            unk_s, unk_e = slices["unk"]
            u_unk = u_traj[:, unk_s:unk_e]  # (T, 1)
            shift_all = torch.cat([known_shift, u_unk], dim=1)
        else:
            shift_all = known_shift

        logits = eta0.unsqueeze(0) + shift_all
        pi_traj = torch.softmax(logits, dim=-1)
        return pi_traj, u_traj, nfe

    def forward_gene_trajectory(
        self,
        record: MultiDayGeneRecordProtocol,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
        eval_times: Sequence[float] | np.ndarray | torch.Tensor,
        *,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> torch.Tensor:
        """Integrate and return `(T, C_g)` simplex share trajectory on `eval_times`."""
        pi_traj, _, _ = self._integrate_gene_trajectory_with_nfe(
            record, tokenization, features, eval_times, rtol=rtol, atol=atol
        )
        return pi_traj

    def forward_gene(
        self,
        record: MultiDayGeneRecordProtocol,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(pi_day3, pi_day5)` simplex tensors of shape `(C_g,)` on `(0.0, 3.0, 5.0)`."""
        traj = self.forward_gene_trajectory(record, tokenization, features, (0.0, 3.0, 5.0))
        return traj[1], traj[2]

    def _precompute_site_raw(
        self,
        records: Sequence[MultiDayGeneRecordProtocol],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        """Extract deterministic `(M_act, D_MOTIF)` raw motif features once per `site_level` gene."""
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.motif_encoder is None and not self._is_lean_variant:
            return out

        all_wins: list[SitePairWindows] = []
        slices: list[tuple[str, int, int]] = []
        offset = 0
        for rec in records:
            tok = tokenizations[rec.gene_id]
            if tok.representation_mode != "site_level" or not tok.active_site_indices:
                continue
            feat = features[rec.gene_id]
            m_act = len(tok.active_site_indices)
            for m in tok.active_site_indices:
                all_wins.append(feat.site_windows[m])
            slices.append((rec.gene_id, offset, offset + m_act))
            offset += m_act

        if all_wins:
            if self.motif_encoder is not None:
                c0_b, c1_b = collate_site_windows(all_wins, device="cpu")
                with torch.no_grad():
                    raw0 = self.motif_encoder.extract_raw_features(c0_b)
                    raw1 = self.motif_encoder.extract_raw_features(c1_b)
            else:
                raw0, raw1 = _extract_site_windows_raw_pair(all_wins, device="cpu")
            for gid, s0, s1 in slices:
                out[gid] = (raw0[s0:s1], raw1[s0:s1])
        return out

    def _pack_batch(
        self,
        records: Sequence[MultiDayGeneRecordProtocol],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        precomputed_site_raw: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        *,
        vocab_dropout_rng: np.random.Generator | None = None,
        target_mask: np.ndarray | None = None,
        unique_pos_times: np.ndarray | None = None,
        target_time_index: np.ndarray | None = None,
    ) -> _PackedODEStepBatch:
        """Pre-pack variable-size genes into contiguous `float64` tensors (optional vocab dropout)."""
        n_genes = len(records)
        use_vdrop = vocab_dropout_rng is not None and self.cfg.vocab_dropout_prob > 0.0
        # Reserve an extra UNK column if vocabulary dropout may create UNK on a non-UNK gene.
        c_max = max(len(rec.token_names) + (1 if (use_vdrop and not rec.has_unk and len(rec.isoform_ids) >= 2) else 0) for rec in records)

        if target_mask is None:
            n_target_samples = 6
            pos_times_t = torch.tensor([3.0, 5.0], dtype=torch.float64)
            targ_t_idx_t = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
        else:
            assert unique_pos_times is not None and target_time_index is not None
            n_target_samples = int(np.sum(target_mask))
            pos_times_t = torch.as_tensor(unique_pos_times, dtype=torch.float64)
            targ_t_idx_t = torch.as_tensor(target_time_index, dtype=torch.long)

        day0_pad = torch.zeros((n_genes, c_max), dtype=torch.float64)
        tok_mask = torch.zeros((n_genes, c_max), dtype=torch.bool)
        has_unk_arr = torch.zeros((n_genes,), dtype=torch.bool)
        unk_col_idx = torch.full((n_genes,), -1, dtype=torch.long)
        target_pad = torch.zeros((n_genes, n_target_samples, c_max), dtype=torch.float64)

        t0a_chunks: list[torch.Tensor] = []
        t0b_chunks: list[torch.Tensor] = []
        iso_gene_chunks: list[torch.Tensor] = []
        iso_col_chunks: list[torch.Tensor] = []
        iso_counts_inv = torch.zeros((n_genes, 1), dtype=torch.float64)
        ctx_std_mat = torch.zeros((n_genes, self.cfg.gene_context_dim), dtype=torch.float64)

        pre_raw0_chunks: list[torch.Tensor] = []
        pre_raw1_chunks: list[torch.Tensor] = []
        site_edge_iso_chunks: list[torch.Tensor] = []
        site_edge_site_chunks: list[torch.Tensor] = []
        site_edge_b_chunks: list[torch.Tensor] = []

        pair_left_chunks: list[int] = []
        pair_right_chunks: list[int] = []
        pair_dist_chunks: list[float] = []
        pair_edge_iso_chunks: list[torch.Tensor] = []
        pair_edge_pair_chunks: list[torch.Tensor] = []
        pair_edge_p_chunks: list[torch.Tensor] = []

        iso_offset = 0
        site_offset = 0
        pair_offset = 0

        for b_idx, rec in enumerate(records):
            k_g = len(rec.isoform_ids)
            c_g = len(rec.token_names)
            feat = features[rec.gene_id]
            tok = tokenizations[rec.gene_id]

            day0_np = rec.day0_pooled_counts.astype(np.float64, copy=True)
            if target_mask is None:
                targ_np = rec.token_counts[3:9, :].astype(np.float64, copy=True)
            else:
                targ_np = rec.token_counts[target_mask, :].astype(np.float64, copy=True)
            ctx_np = feat.gene_context.astype(np.float64, copy=True)

            drop_k: int | None = None
            if use_vdrop and k_g >= 2 and float(vocab_dropout_rng.random()) < self.cfg.vocab_dropout_prob:
                drop_k = int(vocab_dropout_rng.integers(0, k_g))

            if drop_k is None:
                kept_indices = list(range(k_g))
                day0_pad[b_idx, :c_g] = torch.from_numpy(day0_np)
                tok_mask[b_idx, :c_g] = True
                if rec.has_unk:
                    has_unk_arr[b_idx] = True
                    unk_col_idx[b_idx] = k_g
                target_pad[b_idx, :, :c_g] = torch.from_numpy(targ_np)
            else:
                kept_indices = [i for i in range(k_g) if i != drop_k]
                k_new = len(kept_indices)
                unk_d0 = (float(day0_np[k_g]) if rec.has_unk else 0.0) + float(day0_np[drop_k])
                unk_targ = (
                    targ_np[:, k_g] if rec.has_unk else np.zeros((n_target_samples,), dtype=np.float64)
                ) + targ_np[:, drop_k]

                day0_pad[b_idx, :k_new] = torch.from_numpy(day0_np[kept_indices])
                day0_pad[b_idx, k_new] = unk_d0
                tok_mask[b_idx, : k_new + 1] = True
                has_unk_arr[b_idx] = True
                unk_col_idx[b_idx] = k_new

                target_pad[b_idx, :, :k_new] = torch.from_numpy(targ_np[:, kept_indices])
                target_pad[b_idx, :, k_new] = torch.from_numpy(unk_targ)

                # Update Day-0 gene context consistently without mutating caller inputs.
                n_g0 = float(day0_np.sum())
                ctx_np[1] = math.log(float(k_new))
                oov_new = float(rec.day0_oov_observed_tx_count) + (1.0 if float(day0_np[drop_k]) > 0.0 else 0.0)
                ctx_np[2] = math.log1p(oov_new)
                ctx_np[3] = unk_d0 / max(1.0, n_g0)

            k_eff = len(kept_indices)
            ctx_t = torch.from_numpy(ctx_np)
            ctx_std_mat[b_idx] = (ctx_t - self._ctx_mean) / self._ctx_std

            if self.cfg.variant != "A1_no_features":
                t0a_np = feat.tier0a_centered[kept_indices, :].astype(np.float64, copy=True)
                if drop_k is not None:
                    t0a_np -= t0a_np.mean(axis=0, keepdims=True)
                t0a_chunks.append(torch.from_numpy(t0a_np))
                if self._uses_tier0b_iso:
                    t0b_np = feat.tier0b_iso_centered[kept_indices, :].astype(np.float64, copy=True)
                    if drop_k is not None:
                        t0b_np -= t0b_np.mean(axis=0, keepdims=True)
                    t0b_chunks.append(torch.from_numpy(t0b_np))
                else:
                    t0b_chunks.append(torch.zeros((k_eff, 0), dtype=torch.float64))
            else:
                t0a_chunks.append(torch.zeros((k_eff, 0), dtype=torch.float64))
                t0b_chunks.append(torch.zeros((k_eff, 0), dtype=torch.float64))

            iso_gene_chunks.append(torch.full((k_eff,), b_idx, dtype=torch.long))
            iso_col_chunks.append(torch.arange(k_eff, dtype=torch.long))
            iso_counts_inv[b_idx, 0] = 1.0 / float(k_eff)

            if (
                (self.motif_encoder is not None or self._is_lean_variant)
                and tok.representation_mode == "site_level"
                and len(tok.active_site_indices) > 0
                and drop_k is None
            ):
                m_act = len(tok.active_site_indices)
                if precomputed_site_raw is not None and rec.gene_id in precomputed_site_raw:
                    r0, r1 = precomputed_site_raw[rec.gene_id]
                else:
                    wins = [feat.site_windows[m] for m in tok.active_site_indices]
                    if self.motif_encoder is not None:
                        c0_b, c1_b = collate_site_windows(wins, device="cpu")
                        with torch.no_grad():
                            r0 = self.motif_encoder.extract_raw_features(c0_b)
                            r1 = self.motif_encoder.extract_raw_features(c1_b)
                    else:
                        r0, r1 = _extract_site_windows_raw_pair(wins, device="cpu")
                pre_raw0_chunks.append(r0)
                pre_raw1_chunks.append(r1)

                b_act = torch.from_numpy(tok.b_tilde_active.astype(np.float64, copy=False))
                k_grid = torch.arange(iso_offset, iso_offset + k_eff, dtype=torch.long).unsqueeze(1).expand(k_eff, m_act)
                s_grid = torch.arange(site_offset, site_offset + m_act, dtype=torch.long).unsqueeze(0).expand(k_eff, m_act)
                site_edge_iso_chunks.append(k_grid.reshape(-1))
                site_edge_site_chunks.append(s_grid.reshape(-1))
                site_edge_b_chunks.append(b_act.reshape(-1))

                if len(tok.active_pairs) > 0:
                    p_cnt = len(tok.active_pairs)
                    site_pos = {orig_m: site_offset + pos for pos, orig_m in enumerate(tok.active_site_indices)}
                    for m_a, m_b in tok.active_pairs:
                        pair_left_chunks.append(site_pos[m_a])
                        pair_right_chunks.append(site_pos[m_b])
                        pair_dist_chunks.append(math.log1p(compute_pair_distance_nt(tok, m_a, m_b)) / 10.0)
                    p_tilde = torch.from_numpy(tok.p_tilde.astype(np.float64, copy=False))
                    kp_grid = (
                        torch.arange(iso_offset, iso_offset + k_eff, dtype=torch.long).unsqueeze(1).expand(k_eff, p_cnt)
                    )
                    pp_grid = (
                        torch.arange(pair_offset, pair_offset + p_cnt, dtype=torch.long).unsqueeze(0).expand(k_eff, p_cnt)
                    )
                    pair_edge_iso_chunks.append(kp_grid.reshape(-1))
                    pair_edge_pair_chunks.append(pp_grid.reshape(-1))
                    pair_edge_p_chunks.append(p_tilde.reshape(-1))
                    pair_offset += p_cnt

                site_offset += m_act

            iso_offset += k_eff

        n0_totals = day0_pad.sum(dim=1, keepdim=True)
        has_unk_rows = torch.nonzero(has_unk_arr, as_tuple=False).squeeze(1)
        has_unk_cols = unk_col_idx[has_unk_rows]
        target_row_totals = target_pad.sum(dim=2)
        total_target_reads = float(target_row_totals.sum().item())

        d_motif = self.motif_encoder.raw_feature_dim if self.motif_encoder is not None else D_MOTIF
        if pre_raw0_chunks:
            site_raw_0 = torch.cat(pre_raw0_chunks, dim=0)
            site_raw_1 = torch.cat(pre_raw1_chunks, dim=0)
            site_edge_iso_idx = torch.cat(site_edge_iso_chunks, dim=0)
            site_edge_site_idx = torch.cat(site_edge_site_chunks, dim=0)
            site_edge_b_val = torch.cat(site_edge_b_chunks, dim=0)
        else:
            site_raw_0 = torch.zeros((0, d_motif), dtype=torch.float64)
            site_raw_1 = torch.zeros((0, d_motif), dtype=torch.float64)
            site_edge_iso_idx = torch.zeros((0,), dtype=torch.long)
            site_edge_site_idx = torch.zeros((0,), dtype=torch.long)
            site_edge_b_val = torch.zeros((0,), dtype=torch.float64)

        if pair_left_chunks:
            pair_left_site_idx = torch.tensor(pair_left_chunks, dtype=torch.long)
            pair_right_site_idx = torch.tensor(pair_right_chunks, dtype=torch.long)
            pair_scaled_dist = torch.tensor(pair_dist_chunks, dtype=torch.float64)
            pair_edge_iso_idx = torch.cat(pair_edge_iso_chunks, dim=0)
            pair_edge_pair_idx = torch.cat(pair_edge_pair_chunks, dim=0)
            pair_edge_p_val = torch.cat(pair_edge_p_chunks, dim=0)
        else:
            pair_left_site_idx = torch.zeros((0,), dtype=torch.long)
            pair_right_site_idx = torch.zeros((0,), dtype=torch.long)
            pair_scaled_dist = torch.zeros((0,), dtype=torch.float64)
            pair_edge_iso_idx = torch.zeros((0,), dtype=torch.long)
            pair_edge_pair_idx = torch.zeros((0,), dtype=torch.long)
            pair_edge_p_val = torch.zeros((0,), dtype=torch.float64)

        return _PackedODEStepBatch(
            n_genes=n_genes,
            c_max=c_max,
            day0_pad=day0_pad,
            n0_totals=n0_totals,
            tok_mask=tok_mask,
            has_unk_rows=has_unk_rows,
            has_unk_cols=has_unk_cols,
            target_pad=target_pad,
            target_row_totals=target_row_totals,
            total_target_reads=total_target_reads,
            t0a_flat=torch.cat(t0a_chunks, dim=0),
            t0b_iso_flat=torch.cat(t0b_chunks, dim=0),
            iso_gene_idx=torch.cat(iso_gene_chunks, dim=0),
            iso_col_idx=torch.cat(iso_col_chunks, dim=0),
            iso_counts_inv=iso_counts_inv,
            ctx_std_mat=ctx_std_mat,
            site_raw_0=site_raw_0,
            site_raw_1=site_raw_1,
            site_edge_iso_idx=site_edge_iso_idx,
            site_edge_site_idx=site_edge_site_idx,
            site_edge_b_val=site_edge_b_val,
            pair_left_site_idx=pair_left_site_idx,
            pair_right_site_idx=pair_right_site_idx,
            pair_scaled_dist=pair_scaled_dist,
            pair_edge_iso_idx=pair_edge_iso_idx,
            pair_edge_pair_idx=pair_edge_pair_idx,
            pair_edge_p_val=pair_edge_p_val,
            unique_pos_times=pos_times_t,
            target_time_index=targ_t_idx_t,
        )

    def _batched_dm_nll_loss(self, packed: _PackedODEStepBatch, phi_dm: float) -> torch.Tensor:
        """Compute batched target-horizon DM NLL per read in one vectorized ODE solve."""
        device = self._device()
        b_size = packed.n_genes
        k_sum = int(packed.iso_gene_idx.shape[0])
        n_horizons = int(packed.unique_pos_times.shape[0])
        n_target_samples = int(packed.target_time_index.shape[0])

        # 1. Anchor Day-0 log-probabilities
        if self.anchor.use_feature_prior:
            assert self.anchor.iso_prior_linear is not None and self.anchor.unk_prior_linear is not None
            prior_logits = torch.full((b_size, packed.c_max), -torch.inf, dtype=torch.float64, device=device)
            a_known = self.anchor.iso_prior_linear(packed.t0a_flat).squeeze(-1)
            prior_logits[packed.iso_gene_idx, packed.iso_col_idx] = a_known
            if packed.has_unk_rows.numel() > 0:
                a_unk = self.anchor.unk_prior_linear(packed.ctx_std_mat[packed.has_unk_rows]).squeeze(-1)
                prior_logits[packed.has_unk_rows, packed.has_unk_cols] = a_unk
            p0_pad = torch.softmax(prior_logits, dim=1)
        else:
            c_lens = packed.tok_mask.sum(dim=1, keepdim=True).to(dtype=torch.float64)
            p0_pad = torch.where(packed.tok_mask, 1.0 / c_lens, 0.0)

        kappa0 = self.anchor.kappa_0_tensor
        pi0_pad = (packed.day0_pad + kappa0 * p0_pad) / (packed.n0_totals + kappa0)
        eta0_pad = torch.where(packed.tok_mask, torch.log(torch.clamp(pi0_pad, min=1e-300)), -torch.inf)

        # 2. Precompute all time-invariant sensitivities and kappas
        w_parts: list[torch.Tensor] = []
        k_parts: list[torch.Tensor] = []
        b_parts: list[torch.Tensor] = []
        cursor = 0

        # UNK sensitivities (only for genes with UNK)
        n_unk = int(packed.has_unk_rows.numel())
        unk_slice = (cursor, cursor + n_unk)
        if n_unk > 0:
            ctx_unk = packed.ctx_std_mat[packed.has_unk_rows]
            w_parts.append(self.unk_head(ctx_unk))
            k_parts.append(self._bound_kappa(self.unk_kappa_head(ctx_unk).squeeze(-1)))
            b_parts.append(torch.full((n_unk,), self._h_max, dtype=torch.float64, device=device))
            cursor += n_unk

        # Isoform sensitivities
        if self.iso_head is not None and self.iso_kappa_head is not None:
            eta0_known = eta0_pad[packed.iso_gene_idx, packed.iso_col_idx]
            eta0_means = torch.zeros((b_size,), dtype=torch.float64, device=device)
            eta0_means.index_add_(0, packed.iso_gene_idx, eta0_known)
            eta0_means = eta0_means * packed.iso_counts_inv.squeeze(1)
            eta0_known_c = eta0_known - eta0_means[packed.iso_gene_idx]

            iso_inputs = [packed.t0a_flat, eta0_known_c.unsqueeze(1)]
            if self._uses_tier0b_iso:
                iso_inputs.insert(1, packed.t0b_iso_flat)
            iso_feat = torch.cat(iso_inputs, dim=1)
            w_parts.append(self.iso_head(iso_feat))
            k_parts.append(self._bound_kappa(self.iso_kappa_head(iso_feat).squeeze(-1)))
            b_parts.append(torch.full((k_sum,), self._h_max, dtype=torch.float64, device=device))
            iso_slice = (cursor, cursor + k_sum)
            cursor += k_sum
        else:
            iso_slice = (cursor, cursor)

        # Site and pair sensitivities
        n_sites = int(packed.site_raw_0.shape[0])
        n_pairs = int(packed.pair_left_site_idx.shape[0])
        site_slice = (cursor, cursor)
        pair_slice = (cursor, cursor)
        if self.motif_encoder is not None and n_sites > 0:
            e0 = self.motif_encoder.net(packed.site_raw_0)
            e1 = self.motif_encoder.net(packed.site_raw_1)
            de = e1 - e0
            me = 0.5 * (e1 + e0)
            w_h, k_h = self._site_sensitivities_and_kappas(de, me)
            w_parts.append(w_h)
            k_parts.append(k_h)
            b_parts.append(torch.full((n_sites,), self._h_max, dtype=torch.float64, device=device))
            site_slice = (cursor, cursor + n_sites)
            cursor += n_sites

            if n_pairs > 0:
                w_j, k_j = self._pair_sensitivities_and_kappas(
                    de[packed.pair_left_site_idx],
                    de[packed.pair_right_site_idx],
                    me[packed.pair_left_site_idx],
                    me[packed.pair_right_site_idx],
                    packed.pair_scaled_dist,
                )
                w_parts.append(w_j)
                k_parts.append(k_j)
                b_parts.append(torch.full((n_pairs,), self._j_max, dtype=torch.float64, device=device))
                pair_slice = (cursor, cursor + n_pairs)
                cursor += n_pairs
        elif self._is_lean_variant and n_sites > 0:
            delta_r_tilde = (packed.site_raw_1 - packed.site_raw_0) / self._motif_delta_rms.unsqueeze(0)
            w_h, k_h = self._lean_site_sensitivities_and_kappas(delta_r_tilde)
            w_parts.append(w_h)
            k_parts.append(k_h)
            b_parts.append(torch.full((n_sites,), self._h_max, dtype=torch.float64, device=device))
            site_slice = (cursor, cursor + n_sites)
            cursor += n_sites

            if n_pairs > 0:
                w_j, k_j = self._lean_pair_sensitivities_and_kappas(
                    delta_r_tilde[packed.pair_left_site_idx],
                    delta_r_tilde[packed.pair_right_site_idx],
                    packed.pair_scaled_dist,
                )
                w_parts.append(w_j)
                k_parts.append(k_j)
                b_parts.append(torch.full((n_pairs,), self._j_max, dtype=torch.float64, device=device))
                pair_slice = (cursor, cursor + n_pairs)
                cursor += n_pairs

        if w_parts:
            w_all = torch.cat(w_parts, dim=0)
            kappa_all = torch.cat(k_parts, dim=0)
            bounds_all = torch.cat(b_parts, dim=0)
        else:
            w_all = torch.zeros((0, 2), dtype=torch.float64, device=device)
            kappa_all = torch.zeros((0,), dtype=torch.float64, device=device)
            bounds_all = torch.zeros((0,), dtype=torch.float64, device=device)

        # 3. Single vectorized ODE solve over [0.0, *unique_pos_times]
        t_eval = torch.cat(
            [torch.zeros((1,), dtype=torch.float64, device=device), packed.unique_pos_times.to(dtype=torch.float64, device=device)],
            dim=0,
        )
        c0 = torch.zeros((2,), dtype=torch.float64, device=device)
        d_u = int(w_all.shape[0])

        if self.cfg.dynamics_mode == "instantaneous":
            c_traj = self.cell_ode.integrate(t_eval, c0=c0, rtol=self.cfg.rtol, atol=self.cfg.atol)
            if d_u == 0:
                u_h = torch.zeros((n_horizons, 0), dtype=torch.float64, device=device)
            else:
                dc_h = c_traj.delta_c[1:]  # (H, 2)
                u_h = bounds_all.unsqueeze(0) * torch.tanh((dc_h @ w_all.T) / bounds_all.unsqueeze(0))
        else:
            y0 = torch.cat([c0, torch.zeros((1 + d_u,), dtype=torch.float64, device=device)], dim=0)
            rhs = _CombinedContractiveRHS(self.cell_ode, c0, w_all, kappa_all, bounds_all)
            y_traj = odeint(
                rhs,
                y0,
                t_eval,
                method="dopri5",
                rtol=self.cfg.rtol,
                atol=self.cfg.atol,
                options={"max_num_steps": self.cell_ode.cfg.max_num_steps},
            )
            u_h = y_traj[1:, 3:]  # (H, D_u)

        # 4. Assemble per-gene target-horizon logit shifts
        known_delta = torch.zeros((k_sum, n_horizons), dtype=torch.float64, device=device)

        if iso_slice[1] > iso_slice[0]:
            raw_iso = u_h[:, iso_slice[0] : iso_slice[1]].T  # (K_sum, H)
            iso_means = torch.zeros((b_size, n_horizons), dtype=torch.float64, device=device)
            iso_means.index_add_(0, packed.iso_gene_idx, raw_iso)
            iso_means = iso_means * packed.iso_counts_inv
            known_delta = known_delta + (raw_iso - iso_means[packed.iso_gene_idx])

        if site_slice[1] > site_slice[0]:
            u_site = u_h[:, site_slice[0] : site_slice[1]].T  # (M_sum, H)
            edge_contrib = packed.site_edge_b_val.unsqueeze(1) * u_site[packed.site_edge_site_idx]
            raw_site = torch.zeros((k_sum, n_horizons), dtype=torch.float64, device=device)
            raw_site.index_add_(0, packed.site_edge_iso_idx, edge_contrib)
            site_means = torch.zeros((b_size, n_horizons), dtype=torch.float64, device=device)
            site_means.index_add_(0, packed.iso_gene_idx, raw_site)
            site_means = site_means * packed.iso_counts_inv
            known_delta = known_delta + (raw_site - site_means[packed.iso_gene_idx])

        if pair_slice[1] > pair_slice[0]:
            u_pair = u_h[:, pair_slice[0] : pair_slice[1]].T  # (P_sum, H)
            edge_p_contrib = packed.pair_edge_p_val.unsqueeze(1) * u_pair[packed.pair_edge_pair_idx]
            raw_pair = torch.zeros((k_sum, n_horizons), dtype=torch.float64, device=device)
            raw_pair.index_add_(0, packed.pair_edge_iso_idx, edge_p_contrib)
            pair_means = torch.zeros((b_size, n_horizons), dtype=torch.float64, device=device)
            pair_means.index_add_(0, packed.iso_gene_idx, raw_pair)
            pair_means = pair_means * packed.iso_counts_inv
            known_delta = known_delta + (raw_pair - pair_means[packed.iso_gene_idx])

        delta_pad = torch.zeros((b_size, n_horizons, packed.c_max), dtype=torch.float64, device=device)
        delta_pad[packed.iso_gene_idx, :, packed.iso_col_idx] = known_delta
        if n_unk > 0:
            u_unk = u_h[:, unk_slice[0] : unk_slice[1]].T  # (N_unk, H)
            delta_pad[packed.has_unk_rows, :, packed.has_unk_cols] = u_unk

        logits_pad = eta0_pad.unsqueeze(1) + delta_pad  # (B, H, C_max)
        pi_h = torch.softmax(logits_pad, dim=2)  # (B, H, C_max)

        t_idx_dev = packed.target_time_index.to(device=device)
        pi_reps = pi_h[:, t_idx_dev, :]  # (B, S_targ, C_max)
        safe_mask = packed.tok_mask.unsqueeze(1).expand(b_size, n_target_samples, packed.c_max)
        pi_safe = torch.where(safe_mask, pi_reps, 1.0)
        alpha = phi_dm * pi_safe
        phi_t = torch.tensor(phi_dm, dtype=torch.float64, device=device)
        lgamma_phi = torch.lgamma(phi_t)
        dm_ll = (
            (lgamma_phi - torch.lgamma(packed.target_row_totals + phi_t)).sum()
            + (torch.lgamma(packed.target_pad + alpha) - torch.lgamma(alpha)).sum()
        )
        return -dm_ll / packed.total_target_reads

    def _reset_output_heads_for_fit(self) -> None:
        """Re-zero output heads for epoch-0 B1 equivalence while preserving nonzero `lean_pair_u` (`M9-D2`)."""
        _zero_last_linear(self.unk_head)
        if self.iso_head is not None:
            _zero_last_linear(self.iso_head)
        if self.site_head is not None:
            _zero_last_linear(self.site_head)
        if self.pair_head is not None:
            _zero_last_linear(self.pair_head)
        if self.lean_site_linear is not None:
            nn.init.zeros_(self.lean_site_linear.weight)
        if self.lean_pair_s is not None:
            nn.init.zeros_(self.lean_pair_s)
        if self.lean_pair_u is not None:
            with torch.no_grad():
                self.lean_pair_u.copy_(self._make_lean_pair_u_init(device=self.lean_pair_u.device))

    def _build_optimizer_param_groups(self) -> list[dict[str, object]]:
        """Partition parameters into weight-decay groups (enforcing `M9-S2` lean site decay)."""
        site_decay_prefixes = ("motif_encoder.", "site_head.", "site_kappa_head.", "pair_head.", "pair_kappa_head.")
        lean_site_decay_names = {"lean_site_linear.weight", "lean_pair_u", "lean_pair_s"}
        lean_no_decay_names = {"lean_site_raw_kappa", "lean_pair_raw_kappa", "lean_pair_raw_gamma"}

        lean_site_weight_params: list[nn.Parameter] = []
        site_weight_params: list[nn.Parameter] = []
        other_weight_params: list[nn.Parameter] = []
        no_decay_params: list[nn.Parameter] = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if (
                name.startswith("cell_ode.")
                or name == "anchor.raw_kappa"
                or name.endswith(".bias")
                or name in lean_no_decay_names
            ):
                no_decay_params.append(param)
            elif name in lean_site_decay_names:
                lean_site_weight_params.append(param)
            elif name.startswith(site_decay_prefixes):
                site_weight_params.append(param)
            else:
                other_weight_params.append(param)

        param_groups: list[dict[str, object]] = []
        if lean_site_weight_params:
            param_groups.append({"params": lean_site_weight_params, "weight_decay": self.cfg.lean_site_weight_decay})
        if site_weight_params:
            param_groups.append({"params": site_weight_params, "weight_decay": self.cfg.site_weight_decay})
        if other_weight_params:
            param_groups.append({"params": other_weight_params, "weight_decay": self.cfg.weight_decay})
        if no_decay_params:
            param_groups.append({"params": no_decay_params, "weight_decay": 0.0})
        return param_groups

    def fit_fold(
        self,
        train_records: Sequence[GeneCohortRecord],
        val_records: Sequence[GeneCohortRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        cellstate_pca: CellStatePCAResult,
        *,
        dm_concentration: float,
        seed: int | None = None,
    ) -> dict[str, object]:
        """Train `SeqCoordODE` on one CV fold with inner-chromosome early stopping."""
        if not train_records:
            raise ValueError("train_records must not be empty.")
        phi_dm = _validate_positive_float("dm_concentration", dm_concentration)
        use_seed = int(self.cfg.seed if seed is None else seed)

        for rec in list(train_records) + list(val_records):
            if rec.split == "confirmation" or rec.targets_masked or rec.is_encoder_train_excluded:
                raise ValueError(
                    f"Gene {rec.gene_id!r} (split={rec.split!r}, targets_masked={rec.targets_masked}, "
                    f"is_encoder_train_excluded={rec.is_encoder_train_excluded}) cannot enter SeqCoordODE.fit_fold."
                )
            if np.isnan(rec.token_counts[3:, :]).any() or not np.isfinite(rec.token_counts[3:, :]).all():
                raise ValueError(f"Gene {rec.gene_id!r} contains NaN or non-finite Day-3/5 target counts.")
            if rec.gene_id not in tokenizations:
                raise ValueError(f"Missing GeneTokenization for gene {rec.gene_id!r}.")
            if rec.gene_id not in features:
                raise ValueError(f"Missing GeneFeatureBundle for gene {rec.gene_id!r}.")

        anchor_cfg = BaselineFitConfig(seed=use_seed, weight_decay=self.cfg.weight_decay)
        self.anchor.fit_fold(train_records, features, anchor_cfg)
        self._ctx_mean.copy_(self.anchor._ctx_mean)
        self._ctx_std.copy_(self.anchor._ctx_std)

        self._reset_output_heads_for_fit()

        pre_train_raw = self._precompute_site_raw(train_records, tokenizations, features)
        self._update_motif_delta_rms(pre_train_raw)
        pre_val_raw = self._precompute_site_raw(val_records, tokenizations, features) if val_records else {}
        packed_train = self._pack_batch(train_records, tokenizations, features, pre_train_raw)
        packed_val = self._pack_batch(val_records, tokenizations, features, pre_val_raw) if val_records else None

        device = self._device()
        pca_times_t = torch.as_tensor(cellstate_pca.sample_times, dtype=torch.float64, device=device)
        pca_c_hat_t = torch.as_tensor(cellstate_pca.c_hat, dtype=torch.float64, device=device)

        def eval_nll(packed_data: _PackedODEStepBatch) -> float:
            with torch.no_grad():
                return float(self._batched_dm_nll_loss(packed_data, phi_dm).item())

        eval_target = packed_val if packed_val is not None else packed_train
        best_val_nll = eval_nll(eval_target)
        best_epoch = 0
        best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
        epochs_no_improve = 0

        param_groups = self._build_optimizer_param_groups()

        n_tr = len(train_records)
        use_minibatch = n_tr > self.cfg.batch_genes

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(use_seed)
            rng = np.random.default_rng(use_seed)
            optimizer = torch.optim.AdamW(param_groups, lr=self.cfg.lr)

            for epoch in range(1, self.cfg.max_epochs + 1):
                if not use_minibatch:
                    batch_packed = (
                        self._pack_batch(
                            train_records, tokenizations, features, pre_train_raw, vocab_dropout_rng=rng
                        )
                        if self.cfg.vocab_dropout_prob > 0.0
                        else packed_train
                    )
                    optimizer.zero_grad(set_to_none=True)
                    cell_loss, _ = self.cell_ode.regularization_loss(pca_times_t, pca_c_hat_t)
                    dm_loss = self._batched_dm_nll_loss(batch_packed, phi_dm)
                    loss = dm_loss + cell_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
                    optimizer.step()
                else:
                    perm = rng.permutation(n_tr)
                    for start in range(0, n_tr, self.cfg.batch_genes):
                        batch_idx = perm[start : start + self.cfg.batch_genes]
                        batch_recs = [train_records[int(i)] for i in batch_idx]
                        batch_packed = self._pack_batch(
                            batch_recs,
                            tokenizations,
                            features,
                            pre_train_raw,
                            vocab_dropout_rng=rng if self.cfg.vocab_dropout_prob > 0.0 else None,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        cell_loss, _ = self.cell_ode.regularization_loss(pca_times_t, pca_c_hat_t)
                        dm_loss = self._batched_dm_nll_loss(batch_packed, phi_dm)
                        loss = dm_loss + cell_loss
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
                        optimizer.step()

                val_nll = eval_nll(eval_target)
                if math.isfinite(val_nll) and val_nll < best_val_nll - 1e-12:
                    best_val_nll = val_nll
                    best_epoch = epoch
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.cfg.patience:
                        break

        self.load_state_dict(best_state)
        final_train_nll = eval_nll(packed_train)
        return {
            "best_epoch": best_epoch,
            "best_val_nll": float(best_val_nll),
            "train_nll": float(final_train_nll),
            "kappa_0": float(self.anchor.kappa_0_value),
            "dm_concentration": float(phi_dm),
            "variant": self.cfg.variant,
            "dynamics_mode": self.cfg.dynamics_mode,
            "n_train_genes": len(train_records),
            "n_val_genes": len(val_records),
        }

    def fit_fold_multiday(
        self,
        train_records: Sequence[MultiDayGeneRecordProtocol],
        val_records: Sequence[MultiDayGeneRecordProtocol],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        cellstate_pca: CellStatePCAResult,
        *,
        sample_times: Sequence[float] | np.ndarray,
        dm_concentration: float,
        seed: int | None = None,
    ) -> dict[str, object]:
        """Train `SeqCoordODE` on arbitrary sorted multi-day sample schedules with uneven replicates (`M9-D1`)."""
        if not train_records:
            raise ValueError("train_records must not be empty.")
        phi_dm = _validate_positive_float("dm_concentration", dm_concentration)
        use_seed = int(self.cfg.seed if seed is None else seed)

        all_records = list(train_records) + list(val_records)
        times_arr, target_mask, unique_pos_times, target_time_index = _validate_multiday_sample_times(
            sample_times, all_records
        )

        for rec in all_records:
            if rec.split == "confirmation" or rec.targets_masked or rec.is_encoder_train_excluded:
                raise ValueError(
                    f"Gene {rec.gene_id!r} (split={rec.split!r}, targets_masked={rec.targets_masked}, "
                    f"is_encoder_train_excluded={rec.is_encoder_train_excluded}) cannot enter SeqCoordODE.fit_fold_multiday."
                )
            targ_slice = np.asarray(rec.token_counts[target_mask, :], dtype=np.float64)
            if np.isnan(targ_slice).any() or not np.isfinite(targ_slice).all() or (targ_slice < 0.0).any():
                raise ValueError(f"Gene {rec.gene_id!r} contains NaN, non-finite, or negative target counts.")
            day0_slice = np.asarray(rec.day0_pooled_counts, dtype=np.float64)
            if np.isnan(day0_slice).any() or not np.isfinite(day0_slice).all() or (day0_slice < 0.0).any():
                raise ValueError(f"Gene {rec.gene_id!r} contains NaN, non-finite, or negative Day-0 counts.")
            if rec.gene_id not in tokenizations:
                raise ValueError(f"Missing GeneTokenization for gene {rec.gene_id!r}.")
            if rec.gene_id not in features:
                raise ValueError(f"Missing GeneFeatureBundle for gene {rec.gene_id!r}.")

        anchor_cfg = BaselineFitConfig(seed=use_seed, weight_decay=self.cfg.weight_decay)
        fit_shrunk_persistence_multiday(
            self.anchor,
            train_records,
            features,
            sample_times=times_arr,
            dm_concentration=phi_dm,
            cfg=anchor_cfg,
        )
        self._ctx_mean.copy_(self.anchor._ctx_mean)
        self._ctx_std.copy_(self.anchor._ctx_std)

        self._reset_output_heads_for_fit()

        pre_train_raw = self._precompute_site_raw(train_records, tokenizations, features)
        self._update_motif_delta_rms(pre_train_raw)
        pre_val_raw = self._precompute_site_raw(val_records, tokenizations, features) if val_records else {}
        packed_train = self._pack_batch(
            train_records,
            tokenizations,
            features,
            pre_train_raw,
            target_mask=target_mask,
            unique_pos_times=unique_pos_times,
            target_time_index=target_time_index,
        )
        if packed_train.total_target_reads <= 0.0:
            raise ValueError("train_records has zero total positive-time target reads.")
        packed_val = (
            self._pack_batch(
                val_records,
                tokenizations,
                features,
                pre_val_raw,
                target_mask=target_mask,
                unique_pos_times=unique_pos_times,
                target_time_index=target_time_index,
            )
            if val_records
            else None
        )
        if packed_val is not None and packed_val.total_target_reads <= 0.0:
            raise ValueError("val_records has zero total positive-time target reads.")

        device = self._device()
        pca_times_t = torch.as_tensor(cellstate_pca.sample_times, dtype=torch.float64, device=device)
        pca_c_hat_t = torch.as_tensor(cellstate_pca.c_hat, dtype=torch.float64, device=device)

        def eval_nll(packed_data: _PackedODEStepBatch) -> float:
            with torch.no_grad():
                return float(self._batched_dm_nll_loss(packed_data, phi_dm).item())

        eval_target = packed_val if packed_val is not None else packed_train
        best_val_nll = eval_nll(eval_target)
        best_epoch = 0
        best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
        epochs_no_improve = 0

        param_groups = self._build_optimizer_param_groups()

        n_tr = len(train_records)
        use_minibatch = n_tr > self.cfg.batch_genes

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(use_seed)
            rng = np.random.default_rng(use_seed)
            optimizer = torch.optim.AdamW(param_groups, lr=self.cfg.lr)

            for epoch in range(1, self.cfg.max_epochs + 1):
                if not use_minibatch:
                    batch_packed = (
                        self._pack_batch(
                            train_records,
                            tokenizations,
                            features,
                            pre_train_raw,
                            vocab_dropout_rng=rng,
                            target_mask=target_mask,
                            unique_pos_times=unique_pos_times,
                            target_time_index=target_time_index,
                        )
                        if self.cfg.vocab_dropout_prob > 0.0
                        else packed_train
                    )
                    optimizer.zero_grad(set_to_none=True)
                    cell_loss, _ = self.cell_ode.regularization_loss(pca_times_t, pca_c_hat_t)
                    dm_loss = self._batched_dm_nll_loss(batch_packed, phi_dm)
                    loss = dm_loss + cell_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
                    optimizer.step()
                else:
                    perm = rng.permutation(n_tr)
                    for start in range(0, n_tr, self.cfg.batch_genes):
                        batch_idx = perm[start : start + self.cfg.batch_genes]
                        batch_recs = [train_records[int(i)] for i in batch_idx]
                        batch_packed = self._pack_batch(
                            batch_recs,
                            tokenizations,
                            features,
                            pre_train_raw,
                            vocab_dropout_rng=rng if self.cfg.vocab_dropout_prob > 0.0 else None,
                            target_mask=target_mask,
                            unique_pos_times=unique_pos_times,
                            target_time_index=target_time_index,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        cell_loss, _ = self.cell_ode.regularization_loss(pca_times_t, pca_c_hat_t)
                        dm_loss = self._batched_dm_nll_loss(batch_packed, phi_dm)
                        loss = dm_loss + cell_loss
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=10.0)
                        optimizer.step()

                val_nll = eval_nll(eval_target)
                if math.isfinite(val_nll) and val_nll < best_val_nll - 1e-12:
                    best_val_nll = val_nll
                    best_epoch = epoch
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= self.cfg.patience:
                        break

        self.load_state_dict(best_state)
        final_train_nll = eval_nll(packed_train)
        return {
            "best_epoch": best_epoch,
            "best_val_nll": float(best_val_nll),
            "train_nll": float(final_train_nll),
            "kappa_0": float(self.anchor.kappa_0_value),
            "dm_concentration": float(phi_dm),
            "variant": self.cfg.variant,
            "dynamics_mode": self.cfg.dynamics_mode,
            "n_train_genes": len(train_records),
            "n_val_genes": len(val_records),
            "unique_target_times": [float(t) for t in unique_pos_times],
            "n_target_samples": int(np.sum(target_mask)),
        }

    def predict_gene(
        self,
        record: MultiDayGeneRecordProtocol,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
        *,
        fold: int = 0,
    ) -> GeneForecastPrediction:
        """Predict out-of-fold Day-3 and Day-5 simplex shares from Day-0 inputs only."""
        with torch.no_grad():
            pi3_t, pi5_t = self.forward_gene(record, tokenization, features)
            pi3 = pi3_t.cpu().numpy().astype(np.float64, copy=True)
            pi5 = pi5_t.cpu().numpy().astype(np.float64, copy=True)
            pi3 /= pi3.sum()
            pi5 /= pi5.sum()
        return GeneForecastPrediction(
            gene_id=record.gene_id,
            fold=int(fold),
            pi_day3=pi3,
            pi_day5=pi5,
        )

    def predict_gene_times(
        self,
        record: MultiDayGeneRecordProtocol,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
        eval_times: Sequence[float] | np.ndarray,
    ) -> np.ndarray:
        """Predict `(T, C_g)` float64 simplex shares across arbitrary sorted `eval_times`."""
        with torch.no_grad():
            traj = self.forward_gene_trajectory(record, tokenization, features, eval_times)
            arr = traj.cpu().numpy().astype(np.float64, copy=True)
            arr /= arr.sum(axis=-1, keepdims=True)
        return arr


# ---------------------------------------------------------------------------
# M09 Multi-Day Anchor & Pickle-Free Checkpoint Persistence (`M9-D1`, `M9-S5`)
# ---------------------------------------------------------------------------


def _sanitize_json_value(obj: object) -> object:
    """Convert numpy/Path types to RFC-compliant JSON primitives (raising ValueError on NaN/Inf)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float {obj!r} is not allowed in checkpoint manifest JSON.")
        return obj
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float {val!r} is not allowed in checkpoint manifest JSON.")
        return val
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json_value(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_value(v) for v in obj]
    raise TypeError(f"Unsupported value type {type(obj).__name__} in checkpoint manifest metadata.")


def fit_shrunk_persistence_multiday(
    anchor: ShrunkPersistenceBaseline,
    train_records: Sequence[MultiDayGeneRecordProtocol],
    train_features: Mapping[str, GeneFeatureBundle],
    *,
    sample_times: Sequence[float] | np.ndarray,
    dm_concentration: float,
    cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
) -> ShrunkPersistenceBaseline:
    """Fit `ShrunkPersistenceBaseline` over `target_mask = (sample_times > 0.0)` without calling frozen `baselines.py:659` `[3:9]` slice (`M9-D1`)."""
    if not isinstance(anchor, ShrunkPersistenceBaseline):
        raise TypeError(f"anchor must be a ShrunkPersistenceBaseline, got {type(anchor).__name__}.")
    if not train_records:
        raise ValueError("train_records must not be empty.")
    phi_dm = _validate_positive_float("dm_concentration", dm_concentration)
    _, target_mask, _, _ = _validate_multiday_sample_times(sample_times, train_records)

    for rec in train_records:
        if rec.split == "confirmation" or rec.targets_masked or rec.is_encoder_train_excluded:
            raise ValueError(
                f"Gene {rec.gene_id!r} (split={rec.split!r}, targets_masked={rec.targets_masked}, "
                f"is_encoder_train_excluded={rec.is_encoder_train_excluded}) cannot enter fit_shrunk_persistence_multiday."
            )
        if rec.gene_id not in train_features:
            raise ValueError(f"Missing GeneFeatureBundle for gene {rec.gene_id!r}.")
        targ_slice = np.asarray(rec.token_counts[target_mask, :], dtype=np.float64)
        if np.isnan(targ_slice).any() or not np.isfinite(targ_slice).all() or (targ_slice < 0.0).any():
            raise ValueError(f"Gene {rec.gene_id!r} contains NaN, non-finite, or negative target counts.")
        day0_slice = np.asarray(rec.day0_pooled_counts, dtype=np.float64)
        if np.isnan(day0_slice).any() or not np.isfinite(day0_slice).all() or (day0_slice < 0.0).any():
            raise ValueError(f"Gene {rec.gene_id!r} contains NaN, non-finite, or negative Day-0 counts.")

    anchor.dm_concentration_ = float(phi_dm)
    ctx_mat = np.stack([train_features[rec.gene_id].gene_context for rec in train_records], axis=0).astype(np.float64)
    mean_np = ctx_mat.mean(axis=0)
    raw_std = ctx_mat.std(axis=0)
    std_np = np.where(raw_std < 1e-6, 1.0, raw_std)

    device = anchor.raw_kappa.device
    anchor._ctx_mean.copy_(torch.from_numpy(mean_np).to(dtype=torch.float64, device=device))
    anchor._ctx_std.copy_(torch.from_numpy(std_np).to(dtype=torch.float64, device=device))

    with torch.no_grad():
        anchor.raw_kappa.zero_()
        if anchor.use_feature_prior:
            assert anchor.iso_prior_linear is not None and anchor.unk_prior_linear is not None
            nn.init.zeros_(anchor.iso_prior_linear.weight)
            nn.init.zeros_(anchor.unk_prior_linear.weight)
            nn.init.zeros_(anchor.unk_prior_linear.bias)

    n_genes = len(train_records)
    k_list = [len(rec.isoform_ids) for rec in train_records]
    c_list = [len(rec.token_names) for rec in train_records]
    c_max = max(c_list)
    n_target_samples = int(np.sum(target_mask))

    day0_pad = torch.zeros((n_genes, c_max), dtype=torch.float64, device=device)
    tok_mask = torch.zeros((n_genes, c_max), dtype=torch.bool, device=device)
    unk_col_idx = torch.full((n_genes,), -1, dtype=torch.long, device=device)
    has_unk_arr = torch.zeros((n_genes,), dtype=torch.bool, device=device)
    target_pad = torch.zeros((n_genes, n_target_samples, c_max), dtype=torch.float64, device=device)

    t0a_chunks: list[torch.Tensor] = []
    iso_gene_idx_chunks: list[torch.Tensor] = []
    iso_col_idx_chunks: list[torch.Tensor] = []
    ctx_std_mat = torch.zeros((n_genes, 4), dtype=torch.float64, device=device)

    for b_idx, rec in enumerate(train_records):
        k_g = k_list[b_idx]
        c_g = c_list[b_idx]
        feat = train_features[rec.gene_id]
        day0_pad[b_idx, :c_g] = torch.from_numpy(rec.day0_pooled_counts.astype(np.float64, copy=False)).to(device=device)
        tok_mask[b_idx, :c_g] = True
        if rec.has_unk:
            has_unk_arr[b_idx] = True
            unk_col_idx[b_idx] = k_g
        target_pad[b_idx, :, :c_g] = torch.from_numpy(
            rec.token_counts[target_mask, :].astype(np.float64, copy=False)
        ).to(device=device)

        t0a_chunks.append(torch.from_numpy(feat.tier0a_centered.astype(np.float64, copy=False)).to(device=device))
        iso_gene_idx_chunks.append(torch.full((k_g,), b_idx, dtype=torch.long, device=device))
        iso_col_idx_chunks.append(torch.arange(k_g, dtype=torch.long, device=device))
        ctx = torch.from_numpy(feat.gene_context.astype(np.float64, copy=False)).to(device=device)
        ctx_std_mat[b_idx] = (ctx - anchor._ctx_mean) / anchor._ctx_std

    n0_totals = day0_pad.sum(dim=1, keepdim=True)
    day0_shares_pad = day0_pad / torch.clamp(n0_totals, min=1.0)
    target_row_totals = target_pad.sum(dim=2)  # (G, S_targ)
    total_target_reads = float(target_row_totals.sum().item())
    if total_target_reads <= 0.0:
        raise ValueError("train_records has zero total positive-time target reads.")

    t0a_flat = torch.cat(t0a_chunks, dim=0)
    iso_gene_idx = torch.cat(iso_gene_idx_chunks, dim=0)
    iso_col_idx = torch.cat(iso_col_idx_chunks, dim=0)
    has_unk_rows = torch.nonzero(has_unk_arr, as_tuple=False).squeeze(1)
    has_unk_cols = unk_col_idx[has_unk_rows]

    phi_t = torch.tensor(anchor.dm_concentration_, dtype=torch.float64, device=device)
    lgamma_phi = torch.lgamma(phi_t)

    if anchor.use_feature_prior:
        assert anchor.iso_prior_linear is not None and anchor.unk_prior_linear is not None
        opt_params = [
            {"params": [anchor.raw_kappa], "weight_decay": 0.0},
            {
                "params": [anchor.iso_prior_linear.weight, anchor.unk_prior_linear.weight],
                "weight_decay": cfg.weight_decay,
            },
            {"params": [anchor.unk_prior_linear.bias], "weight_decay": 0.0},
        ]
    else:
        opt_params = [{"params": [anchor.raw_kappa], "weight_decay": 0.0}]

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        optimizer = torch.optim.AdamW(opt_params, lr=0.05)

        for _ in range(300):
            optimizer.zero_grad(set_to_none=True)
            if anchor.use_feature_prior:
                assert anchor.iso_prior_linear is not None and anchor.unk_prior_linear is not None
                logits_pad = torch.full((n_genes, c_max), -torch.inf, dtype=torch.float64, device=device)
                a_known = anchor.iso_prior_linear(t0a_flat).squeeze(-1)
                logits_pad[iso_gene_idx, iso_col_idx] = a_known
                if has_unk_rows.numel() > 0:
                    a_unk = anchor.unk_prior_linear(ctx_std_mat[has_unk_rows]).squeeze(-1)
                    logits_pad[has_unk_rows, has_unk_cols] = a_unk
                p0_pad = torch.softmax(logits_pad, dim=1)
            else:
                c_lens = tok_mask.sum(dim=1, keepdim=True).to(dtype=torch.float64)
                p0_pad = torch.where(tok_mask, 1.0 / c_lens, 0.0)

            kappa0 = anchor.kappa_0_tensor
            pi_pad = (day0_pad + kappa0 * p0_pad) / (n0_totals + kappa0)
            pi_safe = torch.where(tok_mask, pi_pad, 1.0).unsqueeze(1)  # (G, 1, C_max)
            alpha = phi_t * pi_safe
            dm_ll = (
                (lgamma_phi - torch.lgamma(target_row_totals + phi_t)).sum()
                + (torch.lgamma(target_pad + alpha) - torch.lgamma(alpha)).sum()
            )
            loss = -dm_ll / total_target_reads

            if anchor.use_feature_prior:
                log_p0_safe = torch.where(tok_mask, torch.log(torch.clamp(p0_pad, min=1e-30)), 0.0)
                aux_day0_ce = -(day0_shares_pad * log_p0_safe).sum(dim=1).mean()
                loss = loss + 0.1 * aux_day0_ce

            loss.backward()
            optimizer.step()

    return anchor


def save_seq_coord_ode_checkpoint(
    model: SeqCoordODE,
    pt_path: str | Path,
    *,
    dm_concentration: float,
    fold: int | None = None,
    excluded_confirmation_gene_count: int = 325,
    metadata: Mapping[str, object] | None = None,
) -> CheckpointManifest:
    """Save weights-only `.pt` tensor dict + `<pt_path>.json` SHA-256 manifest (`M9-S5`)."""
    if not isinstance(model, SeqCoordODE):
        raise TypeError(f"model must be a SeqCoordODE instance, got {type(model).__name__}.")
    phi_dm = _validate_positive_float("dm_concentration", dm_concentration)
    if fold is not None:
        if isinstance(fold, bool) or not isinstance(fold, (int, np.integer)) or int(fold) < 0:
            raise ValueError(f"fold must be a non-negative integer or None, got {fold!r}.")
        fold_int: int | None = int(fold)
    else:
        fold_int = None
    if (
        isinstance(excluded_confirmation_gene_count, bool)
        or not isinstance(excluded_confirmation_gene_count, (int, np.integer))
        or int(excluded_confirmation_gene_count) < 0
    ):
        raise ValueError(
            f"excluded_confirmation_gene_count must be a non-negative integer, got {excluded_confirmation_gene_count!r}."
        )
    excl_count = int(excluded_confirmation_gene_count)

    pt_file = Path(pt_path)
    sidecar_file = Path(f"{pt_file}.json")
    pt_file.parent.mkdir(parents=True, exist_ok=True)

    state_dict: dict[str, torch.Tensor] = {
        str(k): v.detach().to(device="cpu", dtype=v.dtype).clone() for k, v in model.state_dict().items()
    }

    tmp_pt: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=pt_file.parent,
            prefix=f".{pt_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_pt = Path(fh.name)
            torch.save(state_dict, fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_pt, pt_file)
        tmp_pt = None
    finally:
        if tmp_pt is not None and tmp_pt.exists():
            tmp_pt.unlink()

    state_sha256 = hashlib.sha256(pt_file.read_bytes()).hexdigest()
    cfg_dict = _sanitize_json_value(dataclasses.asdict(model.cfg))
    meta_dict = _sanitize_json_value(dict(metadata) if metadata is not None else {})
    assert isinstance(cfg_dict, dict) and isinstance(meta_dict, dict)

    manifest = CheckpointManifest(
        schema_version=CHECKPOINT_SCHEMA_VERSION,
        model_class="SeqCoordODE",
        config=cfg_dict,
        state_sha256=state_sha256,
        benchmark_source_hash=source_hash(),
        dm_concentration=float(phi_dm),
        fold=fold_int,
        excluded_confirmation_gene_count=excl_count,
        metadata=meta_dict,
    )
    payload = {
        "schema_version": manifest.schema_version,
        "model_class": manifest.model_class,
        "config": manifest.config,
        "state_sha256": manifest.state_sha256,
        "benchmark_source_hash": manifest.benchmark_source_hash,
        "dm_concentration": manifest.dm_concentration,
        "fold": manifest.fold,
        "excluded_confirmation_gene_count": manifest.excluded_confirmation_gene_count,
        "metadata": manifest.metadata,
    }
    json_bytes = (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    tmp_json: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=sidecar_file.parent,
            prefix=f".{sidecar_file.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_json = Path(fh.name)
            fh.write(json_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_json, sidecar_file)
        tmp_json = None
    finally:
        if tmp_json is not None and tmp_json.exists():
            tmp_json.unlink()

    return manifest


def load_seq_coord_ode_checkpoint(
    pt_path: str | Path,
    *,
    verify_sha256: bool = True,
) -> tuple[SeqCoordODE, CheckpointManifest]:
    """Verify manifest SHA-256, load via `torch.load(..., weights_only=True)`, and return `(model, manifest)`."""
    pt_file = Path(pt_path)
    sidecar_file = Path(f"{pt_file}.json")
    if not pt_file.exists():
        raise FileNotFoundError(f"Checkpoint weights file not found: {pt_file}")
    if not sidecar_file.exists():
        raise FileNotFoundError(f"Checkpoint sidecar manifest not found: {sidecar_file}")

    try:
        raw = json.loads(sidecar_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in checkpoint sidecar {sidecar_file}: {exc}") from exc

    if not isinstance(raw, dict):
        raise ValueError(f"Checkpoint sidecar {sidecar_file} must be a JSON object.")

    schema_ver = raw.get("schema_version")
    if isinstance(schema_ver, bool) or not isinstance(schema_ver, int) or schema_ver != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported checkpoint schema_version {schema_ver!r}; expected {CHECKPOINT_SCHEMA_VERSION}."
        )

    model_cls = raw.get("model_class")
    if model_cls != "SeqCoordODE":
        raise ValueError(f"Unsupported checkpoint model_class {model_cls!r}; expected 'SeqCoordODE'.")

    required_keys = (
        "config",
        "state_sha256",
        "benchmark_source_hash",
        "dm_concentration",
        "fold",
        "excluded_confirmation_gene_count",
        "metadata",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise ValueError(f"Checkpoint sidecar {sidecar_file} missing required keys: {missing}.")

    expected_sha = raw["state_sha256"]
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ValueError(f"Invalid state_sha256 in checkpoint sidecar {sidecar_file}: {expected_sha!r}.")

    if verify_sha256:
        actual_sha = hashlib.sha256(pt_file.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"SHA-256 mismatch for {pt_file}: expected {expected_sha}, got {actual_sha}."
            )

    phi_dm = _validate_positive_float("dm_concentration", raw["dm_concentration"])
    raw_fold = raw["fold"]
    if raw_fold is not None and (isinstance(raw_fold, bool) or not isinstance(raw_fold, int) or raw_fold < 0):
        raise ValueError(f"Invalid fold in checkpoint sidecar {sidecar_file}: {raw_fold!r}.")
    raw_excl = raw["excluded_confirmation_gene_count"]
    if isinstance(raw_excl, bool) or not isinstance(raw_excl, int) or raw_excl < 0:
        raise ValueError(f"Invalid excluded_confirmation_gene_count: {raw_excl!r}.")
    raw_cfg = raw["config"]
    if not isinstance(raw_cfg, dict):
        raise ValueError(f"Checkpoint config must be a mapping, got {type(raw_cfg).__name__}.")
    raw_meta = raw["metadata"]
    if not isinstance(raw_meta, dict):
        raise ValueError(f"Checkpoint metadata must be a mapping, got {type(raw_meta).__name__}.")
    raw_src_hash = raw["benchmark_source_hash"]
    if not isinstance(raw_src_hash, str):
        raise ValueError(f"Checkpoint benchmark_source_hash must be a string, got {raw_src_hash!r}.")

    try:
        cfg = SeqCoordODEConfig(**raw_cfg)
        model = SeqCoordODE(cfg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid SeqCoordODEConfig in checkpoint sidecar {sidecar_file}: {exc}") from exc

    try:
        state = torch.load(pt_file, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load weights-only checkpoint {pt_file}: {exc}") from exc

    if not isinstance(state, Mapping) or not all(
        isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()
    ):
        raise ValueError(f"Checkpoint {pt_file} must store a plain dict[str, torch.Tensor].")

    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint state_dict mismatch for {pt_file}: {exc}") from exc

    model.anchor.dm_concentration_ = float(phi_dm)
    manifest = CheckpointManifest(
        schema_version=schema_ver,
        model_class="SeqCoordODE",
        config=dict(raw_cfg),
        state_sha256=expected_sha,
        benchmark_source_hash=raw_src_hash,
        dm_concentration=float(phi_dm),
        fold=raw_fold,
        excluded_confirmation_gene_count=raw_excl,
        metadata=dict(raw_meta),
    )
    return model, manifest


# ---------------------------------------------------------------------------
# Layer B Read-Mixture Log-Likelihood & Partial-Read Centered Score
# ---------------------------------------------------------------------------


def layer_b_read_mixture_loglik(
    packed: PackedGene,
    log_pi: torch.Tensor,
    *,
    restore_offset: bool = True,
) -> torch.Tensor:
    """Return per-sample read-mixture log-likelihood `(S,)` in normalized or original units."""
    if not isinstance(log_pi, torch.Tensor):
        raise TypeError(f"log_pi must be a torch.Tensor, got {type(log_pi).__name__}.")
    n_samples = len(packed.sample_ids)
    if log_pi.shape != (n_samples, packed.n_isoforms):
        raise ValueError(
            f"log_pi must have shape {(n_samples, packed.n_isoforms)}, got {tuple(log_pi.shape)}."
        )

    log_pi_f64 = log_pi.to(dtype=torch.float64)
    device = log_pi_f64.device
    log_a = packed.log_a.to(dtype=torch.float64, device=device)
    read_sample = packed.read_sample.to(dtype=torch.long, device=device)

    per_read = torch.logsumexp(log_a + log_pi_f64[read_sample], dim=1)
    ll_norm = torch.zeros((n_samples,), dtype=torch.float64, device=device).index_add(0, read_sample, per_read)
    if not restore_offset:
        return ll_norm

    log_a_max = packed.log_a_max.to(dtype=torch.float64, device=device)
    offset = torch.zeros((n_samples,), dtype=torch.float64, device=device).index_add(0, read_sample, log_a_max)
    return ll_norm + offset


def site2_only_centered_score(
    phi_centered: np.ndarray | torch.Tensor,
    *,
    b2_choice: Literal[0, 1] = 1,
) -> np.ndarray | torch.Tensor:
    """Return single-read centered score `(d ell / d h_tilde_1, d ell / d h_tilde_2, d ell / d J)`."""
    if isinstance(b2_choice, bool) or b2_choice not in (0, 1):
        raise ValueError(f"b2_choice must be 0 or 1, got {b2_choice!r}.")

    l_tilde_np, _ = centered_adapter_2x2()

    if isinstance(phi_centered, torch.Tensor):
        if phi_centered.ndim < 1 or phi_centered.shape[-1] != 3:
            raise ValueError(f"phi_centered last dimension must be 3, got shape {tuple(phi_centered.shape)}.")
        phi_t = phi_centered.to(dtype=torch.float64)
        if not torch.isfinite(phi_t).all():
            raise ValueError("phi_centered contains non-finite values.")
        l_tilde_t = torch.as_tensor(l_tilde_np, dtype=torch.float64, device=phi_t.device)
        z = torch.matmul(phi_t, l_tilde_t.T)
        zeros = torch.zeros(z.shape[:-1] + (1,), dtype=torch.float64, device=phi_t.device)
        pi = torch.softmax(torch.cat([z, zeros], dim=-1), dim=-1)
        psi1 = pi[..., 1] + pi[..., 3]
        psi2 = pi[..., 2] + pi[..., 3]
        conc = pi[..., 0] + pi[..., 3]

        h1 = phi_t[..., 0]
        j_val = phi_t[..., 2]
        if b2_choice == 1:
            p_b1_given_r = torch.sigmoid(h1 + 0.5 * j_val)
            d_h1 = p_b1_given_r - psi1
            d_h2 = 1.0 - psi2
            d_j = 0.5 * (p_b1_given_r - conc)
        else:
            p_b1_given_r = torch.sigmoid(h1 - 0.5 * j_val)
            p_eq_given_r = torch.sigmoid(-h1 + 0.5 * j_val)
            d_h1 = p_b1_given_r - psi1
            d_h2 = -psi2
            d_j = 0.5 * (p_eq_given_r - conc)
        return torch.stack([d_h1, d_h2, d_j], dim=-1)

    phi_np = np.asarray(phi_centered, dtype=np.float64)
    if phi_np.ndim < 1 or phi_np.shape[-1] != 3:
        raise ValueError(f"phi_centered last dimension must be 3, got shape {phi_np.shape}.")
    if not np.isfinite(phi_np).all():
        raise ValueError("phi_centered contains non-finite values.")

    z_np = phi_np @ l_tilde_np.T
    logits = np.concatenate([z_np, np.zeros(z_np.shape[:-1] + (1,), dtype=np.float64)], axis=-1)
    logits_shift = logits - np.max(logits, axis=-1, keepdims=True)
    exp_l = np.exp(logits_shift)
    pi_np = exp_l / np.sum(exp_l, axis=-1, keepdims=True)

    psi1_np = pi_np[..., 1] + pi_np[..., 3]
    psi2_np = pi_np[..., 2] + pi_np[..., 3]
    conc_np = pi_np[..., 0] + pi_np[..., 3]

    h1_np = phi_np[..., 0]
    j_np = phi_np[..., 2]

    def _np_sigmoid(x: np.ndarray) -> np.ndarray:
        return np.where(x >= 0.0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

    if b2_choice == 1:
        p_b1_r = _np_sigmoid(h1_np + 0.5 * j_np)
        d_h1_np = p_b1_r - psi1_np
        d_h2_np = 1.0 - psi2_np
        d_j_np = 0.5 * (p_b1_r - conc_np)
    else:
        p_b1_r = _np_sigmoid(h1_np - 0.5 * j_np)
        p_eq_r = _np_sigmoid(-h1_np + 0.5 * j_np)
        d_h1_np = p_b1_r - psi1_np
        d_h2_np = -psi2_np
        d_j_np = 0.5 * (p_eq_r - conc_np)
    return np.stack([d_h1_np, d_h2_np, d_j_np], axis=-1).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# Single-Gene Canonical `2x2` Model & Centered Joint Objective (`Safeguard M8-S5`)
# ---------------------------------------------------------------------------


class _PiecewiseLinearSegmentRHS(nn.Module):
    """Exact linear-damping ODE RHS `dphi/dt = -kappa * (phi - y(t))` on `[t0, t1]`."""

    def __init__(self, kappa: float, t0: float, dt: float, y0: torch.Tensor, dy: torch.Tensor) -> None:
        super().__init__()
        self.kappa = kappa
        self.t0 = t0
        self.dt = dt
        self.y0 = y0
        self.dy = dy

    def forward(self, t: torch.Tensor, phi: torch.Tensor) -> torch.Tensor:
        frac = (t - self.t0) / self.dt
        y_t = self.y0 + frac * self.dy
        return -self.kappa * (phi - y_t)


class SingleGeneCoordModel(nn.Module):
    """Canonical `2x2` `(00, 10, 01, 11)` contractive/null trajectory model (`Safeguard M8-S5`).

    Evaluates exact analytical closed-form piecewise-linear damping across sample time knots in
    `phi_trajectory()` (and direct knot evaluation when `math.isinf(kappa)`), verified against
    adaptive `dopri5` (`1e-9, 1e-11`) in `phi_trajectory_dopri5()` to `< 1e-8`.
    """

    def __init__(
        self,
        times: Sequence[float] | np.ndarray,
        *,
        mode: SingleGeneMode = "coord_3d",
        kappa: float = 1.0,
        h_max: float = H_MAX_DEFAULT,
        j_max: float = J_MAX_DEFAULT,
        prior_phi_star: np.ndarray | torch.Tensor | None = None,
        lam_prior: float = 0.0,
        freeze_trajectory: bool = False,
        rtol: float = DEFAULT_ODE_RTOL,
        atol: float = DEFAULT_ODE_ATOL,
    ) -> None:
        super().__init__()
        times_arr = np.asarray(times, dtype=np.float64)
        if times_arr.ndim != 1 or times_arr.shape[0] < 2:
            raise ValueError(f"times must be a 1D sequence with length >= 2, got shape {times_arr.shape}.")
        if not np.isfinite(times_arr).all() or not np.all(np.diff(times_arr) > 0.0):
            raise ValueError("times must be finite and strictly increasing.")

        if mode not in _VALID_SINGLE_GENE_MODES:
            raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(_VALID_SINGLE_GENE_MODES)}.")

        if isinstance(kappa, bool):
            raise ValueError(f"kappa must be > 0 or +inf, got {kappa!r}.")
        kappa_val = float(kappa)
        if math.isnan(kappa_val) or kappa_val <= 0.0:
            raise ValueError(f"kappa must be > 0 or +inf, got {kappa!r}.")

        h_max_val = _validate_positive_float("h_max", h_max)
        j_max_val = _validate_positive_float("j_max", j_max)
        lam_prior_val = _validate_nonnegative_float("lam_prior", lam_prior)
        rtol_val = _validate_positive_float("rtol", rtol)
        atol_val = _validate_positive_float("atol", atol)

        self.times: np.ndarray = times_arr.copy()
        self.n_isoforms: int = 4
        self.mode: SingleGeneMode = mode
        self.kappa: float = kappa_val
        self.h_max: float = h_max_val
        self.j_max: float = j_max_val
        self.lam_prior: float = lam_prior_val
        self.freeze_trajectory: bool = bool(freeze_trajectory)
        self.rtol: float = rtol_val
        self.atol: float = atol_val

        t_len = int(times_arr.shape[0])
        l_tilde_np, _ = centered_adapter_2x2()
        self.register_buffer("_times_t", torch.from_numpy(self.times.copy()))
        self.register_buffer("_l_tilde", torch.from_numpy(l_tilde_np.copy()))
        self.register_buffer("_bounds", torch.tensor([h_max_val, h_max_val, j_max_val], dtype=torch.float64))

        if prior_phi_star is not None:
            if isinstance(prior_phi_star, torch.Tensor):
                prior_t = prior_phi_star.detach().to(dtype=torch.float64, device="cpu").clone()
            else:
                prior_t = torch.as_tensor(np.asarray(prior_phi_star, dtype=np.float64), dtype=torch.float64)
            if prior_t.shape == (3,):
                prior_t = prior_t.unsqueeze(0).expand(t_len, 3).clone()
            elif prior_t.shape != (t_len, 3):
                raise ValueError(f"prior_phi_star must have shape (3,) or {(t_len, 3)}, got {tuple(prior_t.shape)}.")
            if not torch.isfinite(prior_t).all():
                raise ValueError("prior_phi_star must contain only finite values.")
            self.register_buffer("_prior_phi_star", prior_t)
            self._has_prior = True
            init_targets = torch.clamp(prior_t, min=-self._bounds, max=self._bounds)
        else:
            self.register_buffer("_prior_phi_star", torch.zeros((t_len, 3), dtype=torch.float64))
            self._has_prior = False
            init_targets = torch.zeros((t_len, 3), dtype=torch.float64)

        self._raw_h: nn.Parameter | None = None
        self._raw_j: nn.Parameter | None = None
        self._raw_j0: nn.Parameter | None = None

        if self.freeze_trajectory:
            self.register_buffer("_frozen_targets", init_targets)
        else:
            self.register_buffer("_frozen_targets", torch.zeros((t_len, 3), dtype=torch.float64))
            eps_ratio = 1.0 - 1e-6
            scaled = torch.clamp(init_targets / self._bounds, min=-eps_ratio, max=eps_ratio)
            raw_init = torch.atanh(scaled)
            if mode == "coord_3d":
                self._raw_h = nn.Parameter(raw_init[:, :2].clone())
                self._raw_j = nn.Parameter(raw_init[:, 2:3].clone())
            elif mode == "constant_marginal_1d":
                self._raw_j = nn.Parameter(raw_init[:, 2:3].clone())
            elif mode == "independent_choice":
                self._raw_h = nn.Parameter(raw_init[:, :2].clone())
            elif mode == "constant_association":
                self._raw_h = nn.Parameter(raw_init[:, :2].clone())
                self._raw_j0 = nn.Parameter(raw_init[0:1, 2:3].clone())

    def _knot_targets(self) -> torch.Tensor:
        """Return bounded `(T, 3)` knot targets `y_i` respecting `SingleGeneMode` algebraically."""
        t_len = int(self._times_t.shape[0])
        device = self._times_t.device
        zeros_h = torch.zeros((t_len, 2), dtype=torch.float64, device=device)
        zeros_j = torch.zeros((t_len, 1), dtype=torch.float64, device=device)

        if self.freeze_trajectory:
            base = self._frozen_targets
            if self.mode == "coord_3d":
                return base
            if self.mode == "constant_marginal_1d":
                return torch.cat([zeros_h, base[:, 2:3]], dim=1)
            if self.mode == "independent_choice":
                return torch.cat([base[:, :2], zeros_j], dim=1)
            return torch.cat([base[:, :2], base[0:1, 2:3].expand(t_len, 1)], dim=1)

        if self.mode == "coord_3d":
            assert self._raw_h is not None and self._raw_j is not None
            y_h = self.h_max * torch.tanh(self._raw_h)
            y_j = self.j_max * torch.tanh(self._raw_j)
            return torch.cat([y_h, y_j], dim=1)
        if self.mode == "constant_marginal_1d":
            assert self._raw_j is not None
            y_j = self.j_max * torch.tanh(self._raw_j)
            return torch.cat([zeros_h, y_j], dim=1)
        if self.mode == "independent_choice":
            assert self._raw_h is not None
            y_h = self.h_max * torch.tanh(self._raw_h)
            return torch.cat([y_h, zeros_j], dim=1)
        assert self._raw_h is not None and self._raw_j0 is not None
        y_h = self.h_max * torch.tanh(self._raw_h)
        y_j = (self.j_max * torch.tanh(self._raw_j0)).expand(t_len, 1)
        return torch.cat([y_h, y_j], dim=1)

    def phi_trajectory(self) -> torch.Tensor:
        """Return `(T, 3)` centered `(h_tilde_1, h_tilde_2, J)` via exact analytical damping."""
        y = self._knot_targets()
        if math.isinf(self.kappa):
            return y

        t_len = int(self._times_t.shape[0])
        phi_steps: list[torch.Tensor] = [y[0]]
        for idx in range(t_len - 1):
            dt = self._times_t[idx + 1] - self._times_t[idx]
            z_i = self.kappa * dt
            e_i = torch.exp(-z_i)
            phi1 = -torch.expm1(-z_i) / z_i
            phi_next = y[idx + 1] + e_i * (phi_steps[-1] - y[idx]) - phi1 * (y[idx + 1] - y[idx])
            phi_steps.append(phi_next)
        return torch.stack(phi_steps, dim=0)

    def phi_trajectory_dopri5(self, *, rtol: float = 1e-9, atol: float = 1e-11) -> torch.Tensor:
        """Return `(T, 3)` centered trajectory via reference numerical `dopri5` integration."""
        use_rtol = _validate_positive_float("rtol", rtol)
        use_atol = _validate_positive_float("atol", atol)
        y = self._knot_targets()
        if math.isinf(self.kappa):
            return y

        t_len = int(self._times_t.shape[0])
        phi_steps: list[torch.Tensor] = [y[0]]
        for idx in range(t_len - 1):
            t0_f = float(self._times_t[idx].item())
            t1_f = float(self._times_t[idx + 1].item())
            dt_f = t1_f - t0_f
            rhs = _PiecewiseLinearSegmentRHS(self.kappa, t0_f, dt_f, y[idx], y[idx + 1] - y[idx])
            seg_t = self._times_t[idx : idx + 2]
            sol = odeint(rhs, phi_steps[-1], seg_t, method="dopri5", rtol=use_rtol, atol=use_atol)
            phi_steps.append(sol[-1])
        return torch.stack(phi_steps, dim=0)

    def forward(self) -> torch.Tensor:
        """Map `phi_trajectory()` to `(T, 3)` reference-anchored logits `z = phi @ L_tilde^T`."""
        phi = self.phi_trajectory()
        return torch.matmul(phi, self._l_tilde.T)

    def penalty(self) -> torch.Tensor:
        """Return scalar `float64` sequence-prior or smoothness penalty."""
        if self.lam_prior == 0.0 or not self._has_prior:
            return torch.zeros((), dtype=torch.float64, device=self._times_t.device)
        diff = self._knot_targets() - self._prior_phi_star
        return 0.5 * self.lam_prior * torch.sum(diff * diff)


class CenteredJointObjective(nn.Module):
    """`Layer B` joint objective parameterizing sample deviations as `u_s = L_tilde @ delta_phi_s`."""

    def __init__(
        self,
        packed: PackedGene,
        model: SingleGeneCoordModel,
        *,
        deviation_mode: DeviationMode = "shared_J",
        lam_marg: float = 5.5556,
        lam_j: float = 5.5556,
    ) -> None:
        super().__init__()
        if deviation_mode not in _VALID_DEVIATION_MODES:
            raise ValueError(
                f"Unsupported deviation_mode {deviation_mode!r}; expected one of {sorted(_VALID_DEVIATION_MODES)}."
            )
        if packed.n_isoforms != 4:
            raise ValueError(f"CenteredJointObjective requires packed.n_isoforms == 4, got {packed.n_isoforms}.")
        if model.n_isoforms != 4:
            raise ValueError(f"CenteredJointObjective requires model.n_isoforms == 4, got {model.n_isoforms}.")
        if not np.array_equal(model.times, packed.times):
            raise ValueError("model.times must match packed.times exactly.")

        lam_m_val = _validate_nonnegative_float("lam_marg", lam_marg)
        lam_j_val = _validate_nonnegative_float("lam_j", lam_j)

        if any(p.dtype != torch.float64 for p in model.parameters()):
            raise ValueError("SingleGeneCoordModel parameters must be torch.float64.")

        self.packed = packed
        self.model = model
        self.deviation_mode: DeviationMode = deviation_mode
        self.lam_marg: float = lam_m_val
        self.lam_j: float = lam_j_val

        n_samples = len(packed.sample_ids)
        self._n_samples = n_samples

        l_tilde_np, l_tilde_inv_np = centered_adapter_2x2()
        self.register_buffer("_l_tilde", torch.from_numpy(l_tilde_np.copy()))
        self.register_buffer("_l_tilde_inv", torch.from_numpy(l_tilde_inv_np.copy()))
        self.register_buffer("time_index", torch.from_numpy(packed.time_index.astype(np.int64, copy=True)))
        self.register_buffer(
            "_nonzero_mask",
            torch.from_numpy((packed.n_reads > 0).astype(np.float64)).unsqueeze(1),
        )

        read_sample = packed.read_sample.to(dtype=torch.long)
        log_a_max = packed.log_a_max.to(dtype=torch.float64)
        loglik_offset = torch.zeros((n_samples,), dtype=torch.float64).index_add(0, read_sample, log_a_max)
        self.register_buffer("loglik_offset", loglik_offset)
        self.objective_offset: float = -float(loglik_offset.sum().item())

        self._raw_delta_h: nn.Parameter | None = None
        self._raw_delta_j: nn.Parameter | None = None
        self._raw_u: nn.Parameter | None = None

        if deviation_mode == "constant_marginal_r1b":
            self._raw_delta_j = nn.Parameter(torch.zeros((n_samples, 1), dtype=torch.float64))
        elif deviation_mode == "shared_J":
            self._raw_delta_h = nn.Parameter(torch.zeros((n_samples, 2), dtype=torch.float64))
        elif deviation_mode == "heterogeneous_r4":
            self._raw_delta_h = nn.Parameter(torch.zeros((n_samples, 2), dtype=torch.float64))
            self._raw_delta_j = nn.Parameter(torch.zeros((n_samples, 1), dtype=torch.float64))
        elif deviation_mode == "full_contrast":
            self._raw_u = nn.Parameter(torch.zeros((n_samples, 3), dtype=torch.float64))

    def delta_phi(self) -> torch.Tensor:
        """Return `(S, 3)` sample centered deviations respecting `deviation_mode` masks."""
        device = self._l_tilde.device
        zeros_h = torch.zeros((self._n_samples, 2), dtype=torch.float64, device=device)
        zeros_j = torch.zeros((self._n_samples, 1), dtype=torch.float64, device=device)

        if self.deviation_mode == "constant_marginal_r1a":
            return torch.zeros((self._n_samples, 3), dtype=torch.float64, device=device)
        if self.deviation_mode == "constant_marginal_r1b":
            assert self._raw_delta_j is not None
            return torch.cat([zeros_h, self._raw_delta_j * self._nonzero_mask], dim=1)
        if self.deviation_mode == "shared_J":
            assert self._raw_delta_h is not None
            return torch.cat([self._raw_delta_h * self._nonzero_mask, zeros_j], dim=1)
        if self.deviation_mode == "heterogeneous_r4":
            assert self._raw_delta_h is not None and self._raw_delta_j is not None
            return torch.cat(
                [self._raw_delta_h * self._nonzero_mask, self._raw_delta_j * self._nonzero_mask],
                dim=1,
            )
        assert self._raw_u is not None
        return torch.matmul(self._raw_u * self._nonzero_mask, self._l_tilde_inv.T)

    def u_logits(self) -> torch.Tensor:
        """Return `(S, 3)` reference-anchored logit deviations `delta_phi() @ L_tilde^T`."""
        if self.deviation_mode == "full_contrast":
            assert self._raw_u is not None
            return self._raw_u * self._nonzero_mask
        return torch.matmul(self.delta_phi(), self._l_tilde.T)

    def log_pi(self) -> torch.Tensor:
        """Return `(S, 4)` log-simplex isoform shares."""
        eta = self.model()[self.time_index] + self.u_logits()
        zeros = torch.zeros((eta.shape[0], 1), dtype=torch.float64, device=eta.device)
        return torch.log_softmax(torch.cat([eta, zeros], dim=1), dim=1)

    def loglik_per_sample(self) -> torch.Tensor:
        """Return `(S,)` normalized per-sample read-mixture log-likelihoods."""
        return layer_b_read_mixture_loglik(self.packed, self.log_pi(), restore_offset=False)

    def deviation_penalty(self) -> torch.Tensor:
        """Return scalar `float64` centered sample-deviation penalty."""
        device = self._l_tilde.device
        if self.deviation_mode == "constant_marginal_r1a":
            return torch.zeros((), dtype=torch.float64, device=device)
        if self.deviation_mode == "constant_marginal_r1b":
            assert self._raw_delta_j is not None
            dj = self._raw_delta_j * self._nonzero_mask
            return 0.5 * self.lam_j * torch.sum(dj * dj)
        if self.deviation_mode == "shared_J":
            assert self._raw_delta_h is not None
            dh = self._raw_delta_h * self._nonzero_mask
            return 0.5 * self.lam_marg * torch.sum(dh * dh)
        if self.deviation_mode == "heterogeneous_r4":
            assert self._raw_delta_h is not None and self._raw_delta_j is not None
            dh = self._raw_delta_h * self._nonzero_mask
            dj = self._raw_delta_j * self._nonzero_mask
            return 0.5 * self.lam_marg * torch.sum(dh * dh) + 0.5 * self.lam_j * torch.sum(dj * dj)
        assert self._raw_u is not None
        u_eff = self._raw_u * self._nonzero_mask
        w = torch.cat([u_eff, torch.zeros((self._n_samples, 1), dtype=torch.float64, device=device)], dim=1)
        return self.lam_marg * torch.sum((w - w.mean(dim=1, keepdim=True)) ** 2)

    def components(self) -> dict[str, torch.Tensor]:
        """Return dictionary of normalized NLL, deviation penalty, and model penalty tensors."""
        return {
            "neg_loglik_norm": -self.loglik_per_sample().sum(),
            "deviation_penalty": self.deviation_penalty(),
            "model_penalty": self.model.penalty(),
        }

    def forward(self) -> torch.Tensor:
        """Return scalar `float64` normalized total objective to minimize."""
        comp = self.components()
        return comp["neg_loglik_norm"] + comp["deviation_penalty"] + comp["model_penalty"]


def fit_centered_joint(
    packed: PackedGene,
    model: SingleGeneCoordModel,
    *,
    deviation_mode: DeviationMode = "shared_J",
    lam_marg: float = 5.5556,
    lam_j: float = 5.5556,
    **lbfgs: object,
) -> CenteredJointResult:
    """Fit `CenteredJointObjective` via `joint.run_lbfgs` with zero-parameter guard (`M8-S5`).

    When `len(list(objective.parameters())) == 0` (e.g., `freeze_trajectory=True` and
    `deviation_mode="constant_marginal_r1a"`), skips `joint.run_lbfgs` safely, evaluates the
    objective once without autograd failure, and returns `n_iter=0, n_evals=1`.
    """
    unknown = set(lbfgs) - set(DEFAULT_LBFGS)
    if unknown:
        raise ValueError(f"unknown L-BFGS settings: {sorted(unknown)}")

    objective = CenteredJointObjective(
        packed,
        model,
        deviation_mode=deviation_mode,
        lam_marg=lam_marg,
        lam_j=lam_j,
    )
    params = list(objective.parameters())
    n_reads_total = int(packed.n_reads.sum())

    if len(params) == 0:
        with torch.no_grad():
            obj_norm = float(objective().item())
        finite = bool(math.isfinite(obj_norm))
        grad_max = 0.0 if finite else float("nan")
        converged = finite
        nonfinite_seen = not finite
        n_iter = 0
        n_evals = 1
    else:
        run = run_lbfgs(objective, **lbfgs)
        obj_norm = run.value
        grad_max = run.grad_max
        finite = run.finite
        nonfinite_seen = run.nonfinite_seen
        n_iter = run.n_iter
        n_evals = run.n_evals
        converged = bool(run.finite and run.grad_max <= GRAD_PER_READ_TOL * max(1, n_reads_total))

    with torch.no_grad():
        pi = objective.log_pi().exp().cpu().numpy().astype(np.float64, copy=True)
        phi_traj = model.phi_trajectory().cpu().numpy().astype(np.float64, copy=True)
        delta_phi_sample = objective.delta_phi().cpu().numpy().astype(np.float64, copy=True)
        u = objective.u_logits().cpu().numpy().astype(np.float64, copy=True)
        loglik = (objective.loglik_per_sample() + objective.loglik_offset).cpu().numpy().astype(np.float64, copy=True)

    return CenteredJointResult(
        gene_id=packed.gene_id,
        sample_ids=packed.sample_ids,
        times=packed.times.astype(np.float64, copy=True),
        pi=pi,
        phi_traj=phi_traj,
        delta_phi_sample=delta_phi_sample,
        u=u,
        loglik_per_sample=loglik,
        objective=float(obj_norm + objective.objective_offset),
        objective_normalized=float(obj_norm),
        grad_max=float(grad_max),
        n_reads_total=n_reads_total,
        converged=converged,
        finite=finite,
        nonfinite_seen=nonfinite_seen,
        n_iter=n_iter,
        n_evals=n_evals,
    )


# ---------------------------------------------------------------------------
# Prespecified `Gate G3` Verifier
# ---------------------------------------------------------------------------


def _swap_feature_site_window(features: GeneFeatureBundle, site_index: int) -> GeneFeatureBundle:
    """Return a copy of `features` with `choice_0 <-> choice_1` swapped at `site_index`."""
    new_wins = list(features.site_windows)
    old_win = new_wins[site_index]
    new_wins[site_index] = SitePairWindows(
        site_id=old_win.site_id,
        choice_0=old_win.choice_1,
        choice_1=old_win.choice_0,
    )
    new_delta = features.site_motif_delta.copy()
    if site_index < new_delta.shape[0]:
        new_delta[site_index] = -new_delta[site_index]
    return GeneFeatureBundle(
        gene_id=features.gene_id,
        tier0a_raw=features.tier0a_raw,
        tier0a_centered=features.tier0a_centered,
        tier0b_iso_raw=features.tier0b_iso_raw,
        tier0b_iso_centered=features.tier0b_iso_centered,
        gene_context=features.gene_context,
        site_windows=tuple(new_wins),
        site_motif_delta=new_delta,
        site_motif_mean=features.site_motif_mean,
    )


def verify_gate_g3(
    model: SeqCoordODE,
    records: Sequence[MultiDayGeneRecordProtocol],
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    eval_times: Sequence[float] = (0.0, 3.0, 5.0),
) -> GateG3Report:
    """Verify `Gate G3` tight-solver drift, Euclidean contraction, swap invariance, and partial-read score."""
    if not records:
        raise ValueError("records must not be empty for verify_gate_g3.")

    device = model._device()
    t_grid, prepended_zero = _validate_eval_times(eval_times, device)
    t_out = t_grid[1:] if prepended_zero else t_grid
    t0_val = float(t_grid[0].item())

    tokenizer = SplicingTokenizer()
    rng = np.random.default_rng(int(model.cfg.seed) + 991)

    max_share_drift = 0.0
    max_swap_disc = 0.0
    max_contraction_excess = -math.inf
    contraction_checked = False
    nfe_std_total = 0
    nfe_tight_total = 0

    with torch.no_grad():
        for rec in records:
            tok = tokenizations[rec.gene_id]
            feat = features[rec.gene_id]

            # (i) Standard vs. tight dopri5 share agreement
            pi_std, u_std, nfe_std = model._integrate_gene_trajectory_with_nfe(
                rec, tok, feat, eval_times, rtol=model.cfg.rtol, atol=model.cfg.atol
            )
            pi_tight, _, nfe_tight = model._integrate_gene_trajectory_with_nfe(
                rec, tok, feat, eval_times, rtol=TIGHT_ODE_RTOL, atol=TIGHT_ODE_ATOL
            )
            nfe_std_total += nfe_std
            nfe_tight_total += nfe_tight

            if not (torch.isfinite(pi_std).all() and torch.isfinite(pi_tight).all()):
                max_share_drift = float("inf")
            else:
                drift = float(torch.max(torch.abs(pi_std - pi_tight)).item())
                if drift > max_share_drift:
                    max_share_drift = drift

            # (ii) Euclidean contraction check under perturbed initial shift states u^(1)(0), u^(2)(0)
            d_u = int(u_std.shape[1])
            if d_u > 0:
                u1_0 = torch.from_numpy(rng.normal(0.0, 0.5, size=(d_u,))).to(dtype=torch.float64, device=device)
                u2_0 = torch.from_numpy(rng.normal(0.0, 0.5, size=(d_u,))).to(dtype=torch.float64, device=device)
                norm0 = float(torch.linalg.norm(u1_0 - u2_0).item())
                if norm0 > 1e-12:
                    _, u1_traj, _ = model._integrate_gene_trajectory_with_nfe(
                        rec, tok, feat, eval_times, rtol=TIGHT_ODE_RTOL, atol=TIGHT_ODE_ATOL, u0_override=u1_0
                    )
                    _, u2_traj, _ = model._integrate_gene_trajectory_with_nfe(
                        rec, tok, feat, eval_times, rtol=TIGHT_ODE_RTOL, atol=TIGHT_ODE_ATOL, u0_override=u2_0
                    )
                    for t_idx in range(int(t_out.shape[0])):
                        dt = float(t_out[t_idx].item()) - t0_val
                        if dt <= 0.0:
                            continue
                        norm_t = float(torch.linalg.norm(u1_traj[t_idx] - u2_traj[t_idx]).item())
                        bound = math.exp(-model.cfg.kappa_min * dt)
                        excess = (norm_t / norm0) - bound
                        if excess > max_contraction_excess:
                            max_contraction_excess = excess
                        contraction_checked = True

            # (iii) Exact 0 <-> 1 label-swap invariance on site_level genes
            if tok.representation_mode == "site_level" and len(tok.sites) > 0:
                for site_idx in range(len(tok.sites)):
                    tok_swapped = tokenizer.swap_site_label(tok, site_idx)
                    feat_swapped = _swap_feature_site_window(feat, site_idx)
                    pi_swapped = model.forward_gene_trajectory(
                        rec, tok_swapped, feat_swapped, eval_times, rtol=model.cfg.rtol, atol=model.cfg.atol
                    )
                    swap_diff = float(torch.max(torch.abs(pi_swapped - pi_std)).item())
                    if swap_diff > max_swap_disc:
                        max_swap_disc = swap_diff

    if not contraction_checked:
        max_contraction_excess = 0.0
    contraction_verified = bool(math.isfinite(max_contraction_excess) and max_contraction_excess <= _CONTRACTION_TOL)

    # (iv) Site-2-only partial-read centered score on constant-marginal surface (h1=h2=0, J=2.5)
    score_val = site2_only_centered_score(np.array([0.0, 0.0, 2.5], dtype=np.float64), b2_choice=1)
    site2_grad_j_abs = abs(float(score_val[2]))

    passed = bool(
        math.isfinite(max_share_drift)
        and max_share_drift <= GATE_G3_SHARE_TOL
        and contraction_verified
        and math.isfinite(max_swap_disc)
        and max_swap_disc < SWAP_INVARIANCE_TOL
        and math.isfinite(site2_grad_j_abs)
        and site2_grad_j_abs < SWAP_INVARIANCE_TOL
    )

    return GateG3Report(
        passed=passed,
        max_share_drift_vs_tight=float(max_share_drift),
        max_label_swap_discrepancy=float(max_swap_disc),
        contraction_verified=contraction_verified,
        max_contraction_ratio_excess=float(max_contraction_excess),
        site2_only_grad_j_abs=float(site2_grad_j_abs),
        nfe_standard=int(nfe_std_total),
        nfe_tight=int(nfe_tight_total),
    )
