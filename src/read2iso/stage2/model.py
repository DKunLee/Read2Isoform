"""End-to-end `IsoGemma-CisTrans` model, platform nuisance head, `Layer B` loss, audits, and checkpoints (`M13-T3`).

Implements `read2iso.stage2.model` per `docs/milestones/M13-stage2a-isogemma.md` and `src/read2iso/stage2/model.pyi`
(`D037`/`D038`/`D039`/`D040`):
- `PlatformNuisanceHead`: lightweight learnable `(platform, batch)` log-capture offset initialized to exact
  `0.0`, zero-centered across isoforms, bounded by `nuisance_max_abs`, and strictly zeroed/detached when
  `include_nuisance=False` (default at biological inference).
- `LayerBIdentifiabilityLoss`: IEEE-754 subnormal-safe row-max normalized `Layer B` read-mixture NLL
  (invariant to per-read positive scaling across `1e-300..1e+100`), gated by `w_g(kappa_design)` with exact
  `0.0` loss and gradient on `UNIDENTIFIABLE` genes, combined with within-platform perturbation `Delta`
  contrast loss and L2 nuisance regularization.
- `IsoGemmaCisTrans`: residual `cis x trans` splicing & isoform model composing `CellGemmaLoRABackbone` +
  `FiLMCisJunctionTrunk` + swap-equivariant residual `(delta_h_tilde, delta_j, delta_eta_iso, delta_eta_unk)`
  readout heads (`Mode A` and `Mode B` cryptic exons) with `< 1e-12` `float64` `0 <-> 1` label-swap
  equivariance and `(m <-> m')` pair symmetry.
- `audit_swap_equivariance`, `audit_finite_diff_gradients`, `save_stage2_checkpoint`, `load_stage2_checkpoint`.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import io
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from read2iso.benchmark import source_hash
from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage2.backbones import (
    CellGemmaLoRABackbone,
    CisTrunkConfig,
    FiLMCisJunctionTrunk,
    LoRAConfig,
    TransBackboneConfig,
)
from read2iso.stage2.data import GeneLayerBSample, LayerBBatch
from read2iso.stage2.guards import OpenWeightLicenseRegistry

SWAP_EQUIVARIANCE_TOL: float = 1e-12
STAGE2_CHECKPOINT_SCHEMA_VERSION: int = 1

_LOG_A_CHUNK_ELEMENTS: int = 2_000_000
_GRAD_ZERO_TOL: float = 1e-12
_GRAD_STRONG_TOL: float = 1e-8

__all__ = [
    "STAGE2_CHECKPOINT_SCHEMA_VERSION",
    "SWAP_EQUIVARIANCE_TOL",
    "GradCheckReport",
    "IsoGemmaCisTrans",
    "IsoGemmaCisTransConfig",
    "IsoGemmaPrediction",
    "LayerBIdentifiabilityLoss",
    "LayerBLossBreakdown",
    "LayerBLossConfig",
    "PlatformNuisanceConfig",
    "PlatformNuisanceHead",
    "Stage2CheckpointManifest",
    "SwapEquivarianceReport",
    "audit_finite_diff_gradients",
    "audit_swap_equivariance",
    "load_stage2_checkpoint",
    "save_stage2_checkpoint",
]


# ---------------------------------------------------------------------------
# Private validation & numerical helpers
# ---------------------------------------------------------------------------


def _validate_positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_index(name: str, value: object, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer in [0, {upper}), got {value!r}.")
    idx = int(value)
    if idx < 0 or idx >= upper:
        raise ValueError(f"{name} must be in [0, {upper}), got {idx}.")
    return idx


def _validate_positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    return fval


def _validate_nonnegative_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    return fval


def _numpy_to_tensor(arr: np.ndarray, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Convert numpy array to `(dtype, device)` safely on CPU, CUDA, and Apple Silicon MPS."""
    raw = np.asarray(arr)
    if not np.all(np.isfinite(raw)):
        raise ValueError("Input array contains non-finite values.")
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    return torch.from_numpy(np.ascontiguousarray(raw, dtype=np_dtype)).to(device=device, dtype=dtype)


def _prepare_1d_vector(
    tensor: torch.Tensor,
    expected_dim: int,
    name: str,
    *,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}.")
    if tensor.ndim == 2 and tensor.shape[0] == 1:
        vec = tensor.squeeze(0)
    elif tensor.ndim == 1:
        vec = tensor
    else:
        raise ValueError(f"{name} must have shape ({expected_dim},) or (1, {expected_dim}), got {tuple(tensor.shape)}.")
    if vec.shape[0] != expected_dim:
        raise ValueError(f"{name} last dimension must be {expected_dim}, got {vec.shape[0]}.")
    out = vec.to(device=device, dtype=dtype)
    if not bool(torch.isfinite(out).all().item()):
        raise ValueError(f"{name} contains non-finite values.")
    return out


def _validate_2d_batch_tensor(tensor: object, n_rows: int, name: str) -> torch.Tensor:
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2 or tensor.shape[0] != n_rows:
        shape_desc = tuple(tensor.shape) if isinstance(tensor, torch.Tensor) else type(tensor).__name__
        raise ValueError(f"{name} must be a 2D tensor with {n_rows} rows, got {shape_desc}.")
    return tensor


def _empirical_centered_log_props(likelihoods: ReadLikelihoods, *, eps: float) -> np.ndarray:
    """Compute row-scale-invariant empirical centered log-proportions from canonical CSR `ReadLikelihoods`."""
    a_csr = likelihoods.a
    n_reads, n_iso = a_csr.shape
    if n_reads == 0:
        return np.zeros((n_iso,), dtype=np.float64)
    row_nnz = np.diff(a_csr.indptr)
    row_max = np.maximum.reduceat(a_csr.data, a_csr.indptr[:-1])
    a_norm = a_csr.data / np.repeat(row_max, row_nnz)
    row_sums = np.add.reduceat(a_norm, a_csr.indptr[:-1])
    frac = a_norm / np.repeat(row_sums, row_nnz)
    counts = np.bincount(a_csr.indices, weights=frac, minlength=n_iso).astype(np.float64, copy=False)
    alpha = 0.5
    probs = (counts + alpha) / (float(np.sum(counts)) + alpha * float(n_iso))
    log_p = np.log(np.maximum(probs, eps))
    return (log_p - float(np.mean(log_p))).astype(np.float64, copy=False)


def _sanitize_json_value(value: object) -> object:
    """Convert Python/NumPy/Path values to strict JSON-serializable objects (no NaN/Inf)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, (float, np.floating)):
        fval = float(value)
        if not math.isfinite(fval):
            raise ValueError(f"Non-finite float {fval!r} cannot be serialized to strict JSON.")
        return fval
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _sanitize_json_value(value.tolist())
    if isinstance(value, Mapping):
        return {str(k): _sanitize_json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_value(v) for v in value]
    raise TypeError(f"Unsupported value type for JSON serialization: {type(value).__name__}.")


# ---------------------------------------------------------------------------
# Platform / Batch Nuisance Head (`D040`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlatformNuisanceConfig:
    """Configuration for lightweight learnable platform/batch capture nuisance head (`D040`)."""

    n_platforms: int = 8
    n_batches: int = 256
    embed_dim: int = 8
    nuisance_max_abs: float = 1.5
    l2_weight: float = 1e-2

    def __post_init__(self) -> None:
        _validate_positive_int("n_platforms", self.n_platforms)
        _validate_positive_int("n_batches", self.n_batches)
        _validate_positive_int("embed_dim", self.embed_dim)
        _validate_positive_float("nuisance_max_abs", self.nuisance_max_abs)
        _validate_nonnegative_float("l2_weight", self.l2_weight)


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
        iso_in_dim: int = 16,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else PlatformNuisanceConfig()
        if not isinstance(cfg, PlatformNuisanceConfig):
            raise TypeError(f"config must be PlatformNuisanceConfig or None, got {type(cfg).__name__}.")
        iso_dim = _validate_positive_int("iso_in_dim", iso_in_dim)
        resolved_dtype = dtype if dtype is not None else torch.get_default_dtype()

        self.config = cfg
        self._iso_in_dim = iso_dim

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261204)
            self.platform_embed = nn.Embedding(cfg.n_platforms, cfg.embed_dim, dtype=resolved_dtype)
            self.batch_embed = nn.Embedding(cfg.n_batches, cfg.embed_dim, dtype=resolved_dtype)
            self.iso_proj = nn.Linear(iso_dim, cfg.embed_dim, bias=True, dtype=resolved_dtype)
            self.unk_embed = nn.Parameter(
                torch.randn((cfg.embed_dim,), dtype=resolved_dtype) * (0.25 / math.sqrt(float(cfg.embed_dim)))
            )
            nn.init.zeros_(self.platform_embed.weight)
            nn.init.zeros_(self.batch_embed.weight)

    def forward(
        self,
        platform_idx: int,
        batch_idx: int,
        isoform_features: torch.Tensor,
        *,
        has_unk: bool = False,
        include_nuisance: bool = False,
    ) -> torch.Tensor:
        """Return `(K_total,)` per-isoform platform/batch nuisance log-offset (or exact zeros when disabled)."""
        if not isinstance(isoform_features, torch.Tensor):
            raise TypeError(f"isoform_features must be a torch.Tensor, got {type(isoform_features).__name__}.")
        if isoform_features.ndim != 2 or isoform_features.shape[0] < 1 or isoform_features.shape[1] != self._iso_in_dim:
            raise ValueError(
                f"isoform_features must have shape (K_known >= 1, {self._iso_in_dim}), got {tuple(isoform_features.shape)}."
            )
        if not bool(torch.isfinite(isoform_features).all().item()):
            raise ValueError("isoform_features contains non-finite values.")

        k_total = int(isoform_features.shape[0]) + (1 if has_unk else 0)
        param_dtype = self.platform_embed.weight.dtype
        param_device = self.platform_embed.weight.device

        if not include_nuisance:
            out_dtype = isoform_features.dtype if isoform_features.is_floating_point() else param_dtype
            return torch.zeros((k_total,), dtype=out_dtype, device=isoform_features.device)

        p_idx = _validate_index("platform_idx", platform_idx, self.config.n_platforms)
        b_idx = _validate_index("batch_idx", batch_idx, self.config.n_batches)
        p_t = torch.tensor(p_idx, dtype=torch.long, device=param_device)
        b_t = torch.tensor(b_idx, dtype=torch.long, device=param_device)
        cond = self.platform_embed(p_t) + self.batch_embed(b_t)

        iso_h = torch.tanh(self.iso_proj(isoform_features.to(device=param_device, dtype=param_dtype)))
        raw_known = torch.matmul(iso_h, cond)
        raw = torch.cat([raw_known, torch.sum(self.unk_embed * cond).unsqueeze(0)], dim=0) if has_unk else raw_known
        # Bounding by 0.5 * nuisance_max_abs before centering guarantees mean(nu) == 0 and max(|nu|) < nuisance_max_abs.
        bounded = 0.5 * self.config.nuisance_max_abs * torch.tanh(raw)
        return bounded - bounded.mean()


# ---------------------------------------------------------------------------
# Identifiability-Gated Layer B Loss (`D039`/`D040`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerBLossConfig:
    """Configuration for identifiability-gated `Layer B` read NLL + within-platform `Delta`-contrast loss."""

    contrast_weight: float = 0.25
    nuisance_l2_weight: float = 1e-2
    normalize_by_reads: bool = True
    eps: float = 1e-30

    def __post_init__(self) -> None:
        _validate_nonnegative_float("contrast_weight", self.contrast_weight)
        _validate_nonnegative_float("nuisance_l2_weight", self.nuisance_l2_weight)
        if not isinstance(self.normalize_by_reads, bool):
            raise ValueError(f"normalize_by_reads must be bool, got {self.normalize_by_reads!r}.")
        _validate_positive_float("eps", self.eps)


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

    def __init__(self, config: LayerBLossConfig | None = None) -> None:
        super().__init__()
        cfg = config if config is not None else LayerBLossConfig()
        if not isinstance(cfg, LayerBLossConfig):
            raise TypeError(f"config must be LayerBLossConfig or None, got {type(cfg).__name__}.")
        self.config = cfg

    def read_mixture_nll(self, likelihoods: ReadLikelihoods, logits: torch.Tensor) -> torch.Tensor:
        """Compute scale-invariant read-mixture negative log-likelihood for one gene's `(K_total,)` `logits`."""
        if not isinstance(likelihoods, ReadLikelihoods):
            raise TypeError(f"likelihoods must be ReadLikelihoods, got {type(likelihoods).__name__}.")
        if not isinstance(logits, torch.Tensor):
            raise TypeError(f"logits must be a torch.Tensor, got {type(logits).__name__}.")
        if logits.ndim != 1 or logits.shape[0] != likelihoods.n_isoforms:
            raise ValueError(f"logits must have shape ({likelihoods.n_isoforms},), got {tuple(logits.shape)}.")
        if not bool(torch.isfinite(logits).all().item()):
            raise ValueError("logits contains non-finite values.")

        n_reads = likelihoods.n_reads
        n_isoforms = likelihoods.n_isoforms
        if n_reads == 0:
            return logits.sum() * 0.0

        a_csr = likelihoods.a
        row_nnz = np.diff(a_csr.indptr)
        # Compute log(a_{r,k}) - log(max_k a_{r,k}) directly in float64 log-space BEFORE moving to torch
        # so both extreme row scaling (1e-300..1e+100) and wide intra-row dynamic range ([1e200, 1e-200])
        # avoid division-before-log underflow and float32/MPS subnormal flush-to-zero.
        row_max = np.maximum.reduceat(a_csr.data, a_csr.indptr[:-1])
        log_row_max = np.log(row_max)
        log_row_max_rep = np.repeat(log_row_max, row_nnz)
        log_a_data = np.full(a_csr.data.shape, -np.inf, dtype=np.float64)
        pos_mask = a_csr.data > 0.0
        log_a_data[pos_mask] = np.log(a_csr.data[pos_mask]) - log_row_max_rep[pos_mask]

        log_pi = F.log_softmax(logits, dim=-1)
        device, dtype = logits.device, logits.dtype
        np_dtype = np.float64 if dtype == torch.float64 else np.float32
        chunk_rows = max(1, _LOG_A_CHUNK_ELEMENTS // max(1, n_isoforms))
        ll_sum = torch.zeros((), dtype=dtype, device=device)

        for start in range(0, n_reads, chunk_rows):
            end = min(n_reads, start + chunk_rows)
            n_chunk = end - start
            ptr_s, ptr_e = int(a_csr.indptr[start]), int(a_csr.indptr[end])
            chunk_dense = np.full((n_chunk, n_isoforms), -np.inf, dtype=np_dtype)
            local_rows = np.repeat(np.arange(n_chunk, dtype=np.int64), row_nnz[start:end])
            chunk_dense[local_rows, a_csr.indices[ptr_s:ptr_e]] = log_a_data[ptr_s:ptr_e].astype(np_dtype, copy=False)
            log_a_chunk = torch.from_numpy(chunk_dense).to(device=device, dtype=dtype)
            ll_sum = ll_sum + torch.logsumexp(log_a_chunk + log_pi.unsqueeze(0), dim=-1).sum()

        nll = -ll_sum
        return (nll / float(n_reads)) if self.config.normalize_by_reads else nll

    def _compute_weighted_read_nll(
        self,
        observed_logits_list: Sequence[torch.Tensor],
        batch: LayerBBatch,
        weights_arr: np.ndarray,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, float, int, int, dict[tuple[str, str], torch.Tensor]]:
        weighted_terms: list[torch.Tensor] = []
        effective_weight_sum = 0.0
        n_identifiable = 0
        n_zero = 0
        obs_by_key: dict[tuple[str, str], torch.Tensor] = {}

        for sample, obs_logits, w_raw in zip(batch.samples, observed_logits_list, weights_arr, strict=True):
            w = float(w_raw)
            if not math.isfinite(w) or w < 0.0 or w > 1.0:
                raise ValueError(f"identifiability weight must be finite in [0.0, 1.0], got {w!r}.")
            obs_by_key[(sample.sample_id, sample.gene_id)] = obs_logits
            if w == 0.0:
                n_zero += 1
                continue
            n_identifiable += 1
            effective_weight_sum += w
            weighted_terms.append(self.read_mixture_nll(sample.likelihoods, obs_logits) * w)

        if weighted_terms:
            nll = torch.stack(weighted_terms).sum() / float(len(batch.samples))
        else:
            # Keep graph-connected 0.0 so .backward() works on all-zero-weight batches with exact 0.0 grads.
            nll = sum(
                (t.sum().to(dtype=dtype, device=device) for t in observed_logits_list),
                torch.zeros((), dtype=dtype, device=device),
            ) * 0.0
        return nll, effective_weight_sum, n_identifiable, n_zero, obs_by_key

    def _compute_contrast_loss(
        self,
        batch: LayerBBatch,
        contrast_source: Mapping[tuple[str, str], torch.Tensor],
        weights_by_key: Mapping[tuple[str, str], float],
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if self.config.contrast_weight == 0.0 or not batch.contrast_pairs:
            return torch.zeros((), dtype=dtype, device=device)

        pair_losses: list[torch.Tensor] = []
        for pair in batch.contrast_pairs:
            key_t = (pair.treated.sample_id, pair.treated.gene_id)
            key_c = (pair.control.sample_id, pair.control.gene_id)
            if key_t not in contrast_source:
                raise KeyError(f"Contrast pair treated key {key_t!r} missing from contrast logits mapping.")
            if key_c not in contrast_source:
                raise KeyError(f"Contrast pair control key {key_c!r} missing from contrast logits mapping.")
            w_t = weights_by_key.get(key_t, float(pair.treated.identifiability_weight))
            w_c = weights_by_key.get(key_c, float(pair.control.identifiability_weight))
            w_pair = min(w_t, w_c)
            if w_pair <= 0.0 or pair.treated.likelihoods.n_reads == 0 or pair.control.likelihoods.n_reads == 0:
                continue
            eta_t, eta_c = contrast_source[key_t], contrast_source[key_c]
            if eta_t.shape != eta_c.shape or eta_t.ndim != 1:
                raise ValueError(f"Contrast pair logits mismatch for {pair.gene_id!r}: {tuple(eta_t.shape)} vs {tuple(eta_c.shape)}.")
            raw_diff = eta_t - eta_c
            pred_delta = raw_diff - raw_diff.mean()
            emp_t = _empirical_centered_log_props(pair.treated.likelihoods, eps=self.config.eps)
            emp_c = _empirical_centered_log_props(pair.control.likelihoods, eps=self.config.eps)
            target_delta = _numpy_to_tensor(emp_t - emp_c, dtype=dtype, device=device)
            pair_losses.append(torch.mean((pred_delta - target_delta) ** 2) * w_pair)

        if not pair_losses:
            return torch.zeros((), dtype=dtype, device=device)
        return self.config.contrast_weight * (torch.stack(pair_losses).sum() / float(len(pair_losses)))

    def _compute_nuisance_penalty(
        self,
        nuisance_tensors: Sequence[torch.Tensor],
        weights_arr: np.ndarray,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        if self.config.nuisance_l2_weight == 0.0 or not nuisance_tensors:
            return torch.zeros((), dtype=dtype, device=device)
        per_sample_gated = len(nuisance_tensors) == int(weights_arr.shape[0])
        nuis_terms: list[torch.Tensor] = []
        for idx, nu in enumerate(nuisance_tensors):
            if not isinstance(nu, torch.Tensor):
                raise TypeError(f"nuisance_tensors items must be torch.Tensor, got {type(nu).__name__}.")
            if per_sample_gated and float(weights_arr[idx]) <= 0.0:
                continue
            if nu.numel() > 0:
                nuis_terms.append(torch.mean(nu * nu))
        if not nuis_terms:
            return sum(
                (t.sum().to(dtype=dtype, device=device) for t in nuisance_tensors if t.numel() > 0),
                torch.zeros((), dtype=dtype, device=device),
            ) * 0.0
        return 0.5 * self.config.nuisance_l2_weight * (torch.stack(nuis_terms).sum() / float(len(nuis_terms)))

    def forward(
        self,
        observed_logits_list: Sequence[torch.Tensor],
        batch: LayerBBatch,
        *,
        nuisance_tensors: Sequence[torch.Tensor] = (),
        biological_logits_by_sample_gene: Mapping[tuple[str, str], torch.Tensor] | None = None,
    ) -> LayerBLossBreakdown:
        """Compute `w_g(kappa_design)`-weighted `Layer B` read NLL + within-platform `Delta` contrast + nuisance L2."""
        n_samples = len(batch.samples)
        if n_samples == 0:
            raise ValueError("batch.samples must not be empty.")
        if len(observed_logits_list) != n_samples:
            raise ValueError(f"observed_logits_list length ({len(observed_logits_list)}) != len(batch.samples) ({n_samples}).")
        weights_arr = np.asarray(batch.identifiability_weights, dtype=np.float64)
        if weights_arr.shape != (n_samples,):
            raise ValueError(f"batch.identifiability_weights must have shape ({n_samples},), got {weights_arr.shape}.")

        ref_tensor = observed_logits_list[0]
        if not isinstance(ref_tensor, torch.Tensor):
            raise TypeError(f"observed_logits_list items must be torch.Tensor, got {type(ref_tensor).__name__}.")
        dtype, device = ref_tensor.dtype, ref_tensor.device

        weighted_read_nll, eff_sum, n_id, n_zero, obs_by_key = self._compute_weighted_read_nll(
            observed_logits_list, batch, weights_arr, dtype, device
        )
        weights_by_key = {
            (sample.sample_id, sample.gene_id): float(w)
            for sample, w in zip(batch.samples, weights_arr, strict=True)
        }
        contrast_source = biological_logits_by_sample_gene if biological_logits_by_sample_gene is not None else obs_by_key
        contrast_loss = self._compute_contrast_loss(batch, contrast_source, weights_by_key, dtype, device)
        nuisance_penalty = self._compute_nuisance_penalty(nuisance_tensors, weights_arr, dtype, device)

        return LayerBLossBreakdown(
            total_loss=weighted_read_nll + contrast_loss + nuisance_penalty,
            weighted_read_nll=weighted_read_nll,
            contrast_loss=contrast_loss,
            nuisance_penalty=nuisance_penalty,
            effective_weight_sum=float(eff_sum),
            n_identifiable_genes=int(n_id),
            n_zero_weighted_genes=int(n_zero),
        )


# ---------------------------------------------------------------------------
# End-to-End `IsoGemmaCisTrans` Model (`Stage 2-A`, `D038`/`D040`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class IsoGemmaCisTransConfig:
    """Full architecture configuration for `IsoGemmaCisTrans` (`M13`, `D038`/`D040`)."""

    trans: TransBackboneConfig = field(default_factory=TransBackboneConfig)
    cis: CisTrunkConfig = field(default_factory=CisTrunkConfig)
    nuisance: PlatformNuisanceConfig = field(default_factory=PlatformNuisanceConfig)
    iso_in_dim: int = 16
    unk_in_dim: int = 8
    h_max: float = 6.0
    j_max: float = 6.0
    unk_max: float = 6.0
    pair_rank: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.trans, TransBackboneConfig):
            raise TypeError(f"trans must be TransBackboneConfig, got {type(self.trans).__name__}.")
        if not isinstance(self.cis, CisTrunkConfig):
            raise TypeError(f"cis must be CisTrunkConfig, got {type(self.cis).__name__}.")
        if not isinstance(self.nuisance, PlatformNuisanceConfig):
            raise TypeError(f"nuisance must be PlatformNuisanceConfig, got {type(self.nuisance).__name__}.")
        if self.trans.z_trans_dim != self.cis.z_trans_dim:
            raise ValueError(f"trans.z_trans_dim ({self.trans.z_trans_dim}) != cis.z_trans_dim ({self.cis.z_trans_dim}).")
        _validate_positive_int("iso_in_dim", self.iso_in_dim)
        _validate_positive_int("unk_in_dim", self.unk_in_dim)
        _validate_positive_float("h_max", self.h_max)
        _validate_positive_float("j_max", self.j_max)
        _validate_positive_float("unk_max", self.unk_max)
        _validate_positive_int("pair_rank", self.pair_rank)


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


@dataclass(frozen=True)
class _UnpackedGeneTensors:
    k_known: int
    m_sites: int
    n_pairs: int
    anchor_t: torch.Tensor
    b_tilde_t: torch.Tensor
    c0_t: torch.Tensor
    c1_t: torch.Tensor
    pair_dist_t: torch.Tensor
    iso_feat_t: torch.Tensor
    unk_feat_t: torch.Tensor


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
    ) -> None:
        super().__init__()
        cfg = config if config is not None else IsoGemmaCisTransConfig()
        if not isinstance(cfg, IsoGemmaCisTransConfig):
            raise TypeError(f"config must be IsoGemmaCisTransConfig or None, got {type(cfg).__name__}.")
        resolved_dtype = dtype if dtype is not None else torch.get_default_dtype()

        self.config = cfg
        self.trans_backbone = CellGemmaLoRABackbone(cfg.trans, registry=registry, dtype=resolved_dtype)
        self.cis_trunk = FiLMCisJunctionTrunk(cfg.cis, registry=registry, dtype=resolved_dtype)
        self.nuisance_head = PlatformNuisanceHead(cfg.nuisance, iso_in_dim=cfg.iso_in_dim, dtype=resolved_dtype)

        d_cis, d_z = cfg.cis.hidden_dim, cfg.trans.z_trans_dim
        d_iso, d_unk, r_pair = cfg.iso_in_dim, cfg.unk_in_dim, cfg.pair_rank

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(cfg.cis.seed) + 1303)
            self.site_odd_proj = nn.Linear(d_cis, d_cis, bias=False, dtype=resolved_dtype)
            self.site_ctx_proj = nn.Sequential(
                nn.Linear(d_cis + d_z, d_cis, dtype=resolved_dtype),
                nn.Tanh(),
                nn.Linear(d_cis, d_cis, dtype=resolved_dtype),
            )
            self.site_out = nn.Linear(d_cis, 1, bias=False, dtype=resolved_dtype)

            self.pair_odd_proj = nn.Linear(d_cis, r_pair, bias=False, dtype=resolved_dtype)
            self.pair_ctx_proj = nn.Sequential(
                nn.Linear(d_cis + d_z, d_cis, dtype=resolved_dtype),
                nn.Tanh(),
                nn.Linear(d_cis, r_pair, dtype=resolved_dtype),
            )

            self.iso_head = nn.Sequential(
                nn.Linear(d_iso + d_cis + d_z, d_cis, dtype=resolved_dtype),
                nn.Tanh(),
                nn.Linear(d_cis, 1, dtype=resolved_dtype),
            )
            self.unk_head = nn.Sequential(
                nn.Linear(d_unk + d_cis + d_z, d_cis, dtype=resolved_dtype),
                nn.Tanh(),
                nn.Linear(d_cis, 1, dtype=resolved_dtype),
            )

            std_out = 0.1 / math.sqrt(float(d_cis))
            nn.init.normal_(self.site_out.weight, mean=0.0, std=std_out)
            for head_seq in (self.pair_ctx_proj, self.iso_head, self.unk_head):
                last = head_seq[-1]
                assert isinstance(last, nn.Linear)
                nn.init.normal_(last.weight, mean=0.0, std=std_out)
                nn.init.zeros_(last.bias)

    def _unpack_sample(
        self,
        sample: GeneLayerBSample,
        active_pairs: tuple[tuple[int, int], ...],
        dtype: torch.dtype,
        device: torch.device,
    ) -> _UnpackedGeneTensors:
        k_total = sample.likelihoods.n_isoforms
        if k_total < 2 or len(sample.transcript_ids) != k_total:
            raise ValueError(f"Sample {sample.gene_id!r} requires K_total == len(transcript_ids) >= 2.")
        k_known = k_total - 1 if sample.has_unk else k_total
        if k_known < 1:
            raise ValueError(f"Sample {sample.gene_id!r} must have at least 1 known isoform.")

        anchor_t = _numpy_to_tensor(sample.anchor_logits, dtype=dtype, device=device)
        b_tilde_t = _numpy_to_tensor(sample.b_tilde, dtype=dtype, device=device)
        if anchor_t.shape != (k_total,) or b_tilde_t.ndim != 2 or b_tilde_t.shape[0] != k_known:
            raise ValueError(f"Invalid anchor_logits/b_tilde shapes for {sample.gene_id!r}.")

        m_sites = int(b_tilde_t.shape[1])
        d_cis_in = self.config.cis.cis_in_dim
        c0_t = _numpy_to_tensor(sample.site_choice0_features, dtype=dtype, device=device)
        c1_t = _numpy_to_tensor(sample.site_choice1_features, dtype=dtype, device=device)
        if c0_t.shape != (m_sites, d_cis_in) or c1_t.shape != (m_sites, d_cis_in):
            raise ValueError(f"site_choice features must have shape ({m_sites}, {d_cis_in}).")

        n_pairs = len(active_pairs)
        pair_dist_t = _numpy_to_tensor(sample.pair_distances, dtype=dtype, device=device)
        if pair_dist_t.shape != (n_pairs,):
            raise ValueError(f"pair_distances must have shape ({n_pairs},), got {tuple(pair_dist_t.shape)}.")
        for m_idx, mp_idx in active_pairs:
            if m_idx < 0 or m_idx >= m_sites or mp_idx < 0 or mp_idx >= m_sites or m_idx == mp_idx:
                raise ValueError(f"Invalid active pair ({m_idx}, {mp_idx}) for M_sites={m_sites}.")

        iso_feat_t = _numpy_to_tensor(sample.isoform_features, dtype=dtype, device=device)
        unk_feat_t = _numpy_to_tensor(sample.unk_features, dtype=dtype, device=device)
        if iso_feat_t.shape != (k_known, self.config.iso_in_dim) or unk_feat_t.shape != (self.config.unk_in_dim,):
            raise ValueError(f"Invalid isoform/unk feature shapes for {sample.gene_id!r}.")

        return _UnpackedGeneTensors(
            k_known=k_known,
            m_sites=m_sites,
            n_pairs=n_pairs,
            anchor_t=anchor_t,
            b_tilde_t=b_tilde_t,
            c0_t=c0_t,
            c1_t=c1_t,
            pair_dist_t=pair_dist_t,
            iso_feat_t=iso_feat_t,
            unk_feat_t=unk_feat_t,
        )

    def _compute_site_and_pair_residuals(
        self,
        unpacked: _UnpackedGeneTensors,
        gene_id: str,
        active_pairs: tuple[tuple[int, int], ...],
        z_trans: torch.Tensor,
        dtype: torch.dtype,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        d_cis, d_z = self.config.cis.hidden_dim, self.config.trans.z_trans_dim
        cis_out = self.cis_trunk(
            unpacked.c0_t,
            unpacked.c1_t,
            z_trans,
            active_pairs=active_pairs,
            pair_distances=unpacked.pair_dist_t,
        )
        gene_summary = cis_out.gene_summary.reshape(-1)
        if (
            cis_out.delta_e.shape != (unpacked.m_sites, d_cis)
            or cis_out.mean_e.shape != (unpacked.m_sites, d_cis)
            or cis_out.pair_context.shape != (unpacked.n_pairs, d_cis)
            or gene_summary.shape != (d_cis,)
        ):
            raise ValueError(f"cis_trunk emitted mismatched shapes for gene {gene_id!r}.")

        if unpacked.m_sites > 0:
            z_site = z_trans.unsqueeze(0).expand(unpacked.m_sites, d_z)
            odd_h = torch.tanh(self.site_odd_proj(cis_out.delta_e))
            even_gate = 1.0 + self.site_ctx_proj(torch.cat([cis_out.mean_e, z_site], dim=-1))
            raw_h = self.site_out(odd_h * even_gate).squeeze(-1)
            delta_h_tilde = self.config.h_max * torch.tanh(raw_h / self.config.h_max)
        else:
            delta_h_tilde = torch.zeros((0,), dtype=dtype, device=device)

        if unpacked.n_pairs > 0:
            m_idx_t = torch.tensor([p[0] for p in active_pairs], dtype=torch.long, device=device)
            mp_idx_t = torch.tensor([p[1] for p in active_pairs], dtype=torch.long, device=device)
            u_m = self.pair_odd_proj(cis_out.delta_e[m_idx_t])
            u_mp = self.pair_odd_proj(cis_out.delta_e[mp_idx_t])
            z_pair = z_trans.unsqueeze(0).expand(unpacked.n_pairs, d_z)
            pair_w = self.pair_ctx_proj(torch.cat([cis_out.pair_context, z_pair], dim=-1))
            raw_j = torch.sum(pair_w * (u_m * u_mp), dim=-1)
            delta_j = self.config.j_max * torch.tanh(raw_j / self.config.j_max)
            pair_b = unpacked.b_tilde_t[:, m_idx_t] * unpacked.b_tilde_t[:, mp_idx_t]
            pair_contrib = torch.matmul(pair_b, delta_j)
        else:
            delta_j = torch.zeros((0,), dtype=dtype, device=device)
            pair_contrib = torch.zeros((unpacked.k_known,), dtype=dtype, device=device)

        return delta_h_tilde, delta_j, pair_contrib, gene_summary

    def _forward_gene_impl(
        self,
        sample: GeneLayerBSample,
        cell_state: torch.Tensor,
        pert_embedding: torch.Tensor,
        *,
        control_pert_embedding: torch.Tensor | None = None,
        platform_idx: int = 0,
        batch_idx: int = 0,
        include_nuisance: bool = False,
        active_pairs_override: Sequence[tuple[int, int]] | None = None,
    ) -> IsoGemmaPrediction:
        dtype, device = self.site_out.weight.dtype, self.site_out.weight.device
        active_pairs = tuple(active_pairs_override) if active_pairs_override is not None else sample.active_pairs
        unpacked = self._unpack_sample(sample, active_pairs, dtype, device)

        cell_t = _prepare_1d_vector(cell_state, self.config.trans.state_dim, "cell_state", dtype=dtype, device=device)
        pert_t = _prepare_1d_vector(pert_embedding, self.config.trans.pert_dim, "pert_embedding", dtype=dtype, device=device)
        ctrl_t = (
            _prepare_1d_vector(control_pert_embedding, self.config.trans.pert_dim, "control_pert_embedding", dtype=dtype, device=device)
            if control_pert_embedding is not None
            else None
        )

        z_trans = self.trans_backbone(cell_t, pert_t, control_pert_embedding=ctrl_t).reshape(-1)
        if z_trans.shape != (self.config.trans.z_trans_dim,):
            raise ValueError(f"trans_backbone output size mismatch: got {tuple(z_trans.shape)}.")

        delta_h_tilde, delta_j, pair_contrib, gene_summary = self._compute_site_and_pair_residuals(
            unpacked, sample.gene_id, active_pairs, z_trans, dtype, device
        )

        g_iso = gene_summary.unsqueeze(0).expand(unpacked.k_known, self.config.cis.hidden_dim)
        z_iso = z_trans.unsqueeze(0).expand(unpacked.k_known, self.config.trans.z_trans_dim)
        raw_iso = self.iso_head(torch.cat([unpacked.iso_feat_t, g_iso, z_iso], dim=-1)).squeeze(-1)
        bounded_iso = 0.5 * self.config.h_max * torch.tanh(raw_iso / self.config.h_max)
        delta_eta_iso = bounded_iso - bounded_iso.mean()

        delta_eta_unk: torch.Tensor | None = None
        if sample.has_unk:
            raw_unk = self.unk_head(torch.cat([unpacked.unk_feat_t, gene_summary, z_trans], dim=-1)).squeeze(-1)
            delta_eta_unk = self.config.unk_max * torch.tanh(raw_unk / self.config.unk_max)

        known_delta = delta_eta_iso + pair_contrib
        if unpacked.m_sites > 0:
            known_delta = known_delta + torch.matmul(unpacked.b_tilde_t, delta_h_tilde)
        total_delta = torch.cat([known_delta, delta_eta_unk.reshape(1)], dim=0) if delta_eta_unk is not None else known_delta

        biological_logits = unpacked.anchor_t + total_delta
        pi_biological = torch.softmax(biological_logits, dim=-1)
        nuisance_logits = self.nuisance_head(
            platform_idx, batch_idx, unpacked.iso_feat_t, has_unk=sample.has_unk, include_nuisance=include_nuisance
        )
        observed_logits = biological_logits + nuisance_logits
        pi_observed = torch.softmax(observed_logits, dim=-1) if include_nuisance else pi_biological

        return IsoGemmaPrediction(
            delta_h_tilde=delta_h_tilde,
            delta_j=delta_j,
            delta_eta_iso=delta_eta_iso,
            delta_eta_unk=delta_eta_unk,
            nuisance_logits=nuisance_logits,
            biological_logits=biological_logits,
            observed_logits=observed_logits,
            pi_biological=pi_biological,
            pi_observed=pi_observed,
            z_trans=z_trans,
        )

    def forward_gene(
        self,
        sample: GeneLayerBSample,
        cell_state: torch.Tensor,
        pert_embedding: torch.Tensor,
        *,
        control_pert_embedding: torch.Tensor | None = None,
        platform_idx: int = 0,
        batch_idx: int = 0,
        include_nuisance: bool = False,
    ) -> IsoGemmaPrediction:
        """Predict swap-equivariant residual splicing/isoform logits and proportions for one gene."""
        return self._forward_gene_impl(
            sample,
            cell_state,
            pert_embedding,
            control_pert_embedding=control_pert_embedding,
            platform_idx=platform_idx,
            batch_idx=batch_idx,
            include_nuisance=include_nuisance,
            active_pairs_override=None,
        )

    def forward_batch(
        self,
        batch: LayerBBatch,
        cell_states: torch.Tensor,
        pert_embeddings: torch.Tensor,
        *,
        control_pert_embeddings: torch.Tensor | None = None,
        include_nuisance: bool = False,
    ) -> tuple[IsoGemmaPrediction, ...]:
        """Run `forward_gene` across every item in a collated `LayerBBatch`."""
        n_samples = len(batch.samples)
        if n_samples == 0:
            raise ValueError("batch.samples must not be empty.")
        _validate_2d_batch_tensor(cell_states, n_samples, "cell_states")
        _validate_2d_batch_tensor(pert_embeddings, n_samples, "pert_embeddings")
        if control_pert_embeddings is not None:
            _validate_2d_batch_tensor(control_pert_embeddings, n_samples, "control_pert_embeddings")

        plat_idx = np.asarray(batch.platform_indices)
        batch_idx = np.asarray(batch.batch_indices)
        if plat_idx.shape != (n_samples,) or batch_idx.shape != (n_samples,):
            raise ValueError(f"batch platform_indices/batch_indices must have shape ({n_samples},).")

        return tuple(
            self.forward_gene(
                sample,
                cell_states[idx],
                pert_embeddings[idx],
                control_pert_embedding=control_pert_embeddings[idx] if control_pert_embeddings is not None else None,
                platform_idx=int(plat_idx[idx]),
                batch_idx=int(batch_idx[idx]),
                include_nuisance=include_nuisance,
            )
            for idx, sample in enumerate(batch.samples)
        )


# ---------------------------------------------------------------------------
# Swap Equivariance & Finite-Difference Gradient Audits (`M13-C3`)
# ---------------------------------------------------------------------------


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


def _swap_sample_sites(sample: GeneLayerBSample, swap_sites: frozenset[int]) -> GeneLayerBSample:
    new_b = np.array(sample.b_tilde, dtype=np.float64, copy=True)
    new_c0 = np.array(sample.site_choice0_features, dtype=np.float64, copy=True)
    new_c1 = np.array(sample.site_choice1_features, dtype=np.float64, copy=True)
    for m in swap_sites:
        new_b[:, m] = -new_b[:, m]
        tmp = new_c0[m].copy()
        new_c0[m] = new_c1[m]
        new_c1[m] = tmp
    return dataclasses.replace(sample, b_tilde=new_b, site_choice0_features=new_c0, site_choice1_features=new_c1)


def _nan_propagating_max(a: float, b: float) -> float:
    """Return `max(a, b)` while propagating `NaN` (unlike Python's `max(0.0, nan) == 0.0`)."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _pred_is_finite(pred: IsoGemmaPrediction) -> bool:
    tensors = [
        pred.delta_h_tilde,
        pred.delta_j,
        pred.delta_eta_iso,
        pred.biological_logits,
        pred.pi_biological,
        pred.z_trans,
    ]
    if pred.delta_eta_unk is not None:
        tensors.append(pred.delta_eta_unk)
    return all(bool(torch.isfinite(t).all().item()) for t in tensors)


def _compare_predictions_under_signs(
    base_pred: IsoGemmaPrediction,
    test_pred: IsoGemmaPrediction,
    swap_sites: frozenset[int],
    active_pairs: tuple[tuple[int, int], ...],
) -> tuple[float, float, float, float]:
    if not (_pred_is_finite(base_pred) and _pred_is_finite(test_pred)):
        nan = float("nan")
        return nan, nan, nan, nan

    err_h = 0.0
    if base_pred.delta_h_tilde.numel() > 0:
        expected_h = base_pred.delta_h_tilde.clone()
        for m in swap_sites:
            expected_h[m] = -expected_h[m]
        err_h = float(torch.max(torch.abs(test_pred.delta_h_tilde - expected_h)).item())

    err_j = 0.0
    if active_pairs:
        signs = torch.tensor(
            [(-1.0 if a in swap_sites else 1.0) * (-1.0 if b in swap_sites else 1.0) for a, b in active_pairs],
            dtype=torch.float64,
        )
        err_j = float(torch.max(torch.abs(test_pred.delta_j - base_pred.delta_j * signs)).item())

    err_unk = 0.0
    if base_pred.delta_eta_unk is not None and test_pred.delta_eta_unk is not None:
        err_unk = float(torch.abs(test_pred.delta_eta_unk - base_pred.delta_eta_unk).item())

    err_pi = float(torch.max(torch.abs(test_pred.pi_biological - base_pred.pi_biological)).item())
    return err_h, err_j, err_unk, err_pi


def audit_swap_equivariance(
    model: IsoGemmaCisTrans,
    sample: GeneLayerBSample,
    cell_state: torch.Tensor,
    pert_embedding: torch.Tensor,
    *,
    tol: float = SWAP_EQUIVARIANCE_TOL,
) -> SwapEquivarianceReport:
    """Audit exact `0 <-> 1` label-swap equivariance across every site (single & simultaneous swaps) and pair reversal."""
    if not isinstance(model, IsoGemmaCisTrans):
        raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
    tol_val = _validate_positive_float("tol", tol)

    model_f64 = copy.deepcopy(model).to(device="cpu", dtype=torch.float64)
    model_f64.eval()
    cell_f64 = cell_state.detach().to(device="cpu", dtype=torch.float64).clone()
    pert_f64 = pert_embedding.detach().to(device="cpu", dtype=torch.float64).clone()

    m_sites = int(np.asarray(sample.b_tilde).shape[1])
    n_pairs = len(sample.active_pairs)
    errs = [0.0, 0.0, 0.0, 0.0]

    swap_sets: list[frozenset[int]] = [frozenset({m}) for m in range(m_sites)]
    if m_sites >= 2:
        swap_sets.append(frozenset(range(m_sites)))
    if m_sites >= 3:
        swap_sets.append(frozenset(m for m in range(m_sites) if m % 2 == 0))

    with torch.no_grad():
        base_pred = model_f64.forward_gene(sample, cell_f64, pert_f64, include_nuisance=False)
        if not _pred_is_finite(base_pred):
            errs = [float("nan")] * 4
        else:
            for swap_set in swap_sets:
                swapped_pred = model_f64.forward_gene(
                    _swap_sample_sites(sample, swap_set), cell_f64, pert_f64, include_nuisance=False
                )
                cur = _compare_predictions_under_signs(base_pred, swapped_pred, swap_set, sample.active_pairs)
                errs = [_nan_propagating_max(prev, val) for prev, val in zip(errs, cur, strict=True)]

            if n_pairs > 0:
                rev_pairs = tuple((mp, m) for m, mp in sample.active_pairs)
                rev_pred = model_f64._forward_gene_impl(
                    sample,
                    cell_f64,
                    pert_f64,
                    include_nuisance=False,
                    active_pairs_override=rev_pairs,
                )
                cur_rev = _compare_predictions_under_signs(base_pred, rev_pred, frozenset(), sample.active_pairs)
                errs = [_nan_propagating_max(prev, val) for prev, val in zip(errs, cur_rev, strict=True)]

    max_overall = errs[0]
    for err in errs[1:]:
        max_overall = _nan_propagating_max(max_overall, err)
    return SwapEquivarianceReport(
        passed=bool(math.isfinite(max_overall) and max_overall < tol_val),
        max_h_tilde_err=float(errs[0]),
        max_j_err=float(errs[1]),
        max_unk_err=float(errs[2]),
        max_pi_err=float(errs[3]),
        max_overall_err=float(max_overall),
        tolerance=float(tol_val),
        n_sites_tested=m_sites,
        n_pairs_tested=n_pairs,
    )


def _unblock_zero_init_gates(model_f64: IsoGemmaCisTrans) -> None:
    """Break second-order-zero degeneracy on cloned `model_f64` only so LoRA/FiLM/Head gradients are nonzero."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(model_f64.config.cis.seed) + 4242)
        with torch.no_grad():
            for name, param in model_f64.named_parameters():
                if not param.requires_grad or name.startswith("nuisance_head.") or param.numel() == 0:
                    continue
                if float(torch.max(torch.abs(param)).item()) == 0.0:
                    param.normal_(mean=0.0, std=1e-1)


def _select_stratified_grad_coords(
    model_f64: IsoGemmaCisTrans, max_params: int
) -> list[tuple[nn.Parameter, int, float]]:
    """Select up to `max_params` coordinates stratified across LoRA/trans, FiLM/cis, and heads."""
    groups: dict[str, list[tuple[nn.Parameter, int, float]]] = {"trans": [], "cis": [], "head": []}
    fallback: list[tuple[nn.Parameter, int, float]] = []

    for name, param in model_f64.named_parameters():
        if not param.requires_grad or param.grad is None or param.numel() == 0 or name.startswith("nuisance_head."):
            continue
        grad_flat = param.grad.detach().reshape(-1)
        best_idx = int(torch.argmax(torch.abs(grad_flat)).item())
        best_grad = float(grad_flat[best_idx].item())
        group_key = "trans" if name.startswith("trans_backbone.") else ("cis" if name.startswith("cis_trunk.") else "head")
        if math.isfinite(best_grad) and abs(best_grad) > _GRAD_STRONG_TOL:
            groups[group_key].append((param, best_idx, best_grad))
        else:
            fallback.append((param, best_idx, best_grad))

    for items in groups.values():
        items.sort(key=lambda item: abs(item[2]), reverse=True)
    fallback.sort(key=lambda item: abs(item[2]), reverse=True)

    selected: list[tuple[nn.Parameter, int, float]] = []
    cursors = {"trans": 0, "cis": 0, "head": 0}
    while len(selected) < max_params:
        progressed = False
        for key in ("trans", "cis", "head"):
            if len(selected) < max_params and cursors[key] < len(groups[key]):
                selected.append(groups[key][cursors[key]])
                cursors[key] += 1
                progressed = True
        if not progressed:
            break
    selected.extend(fallback[: max(0, max_params - len(selected))])
    return selected


def audit_finite_diff_gradients(
    model: IsoGemmaCisTrans,
    loss_fn: LayerBIdentifiabilityLoss,
    sample: GeneLayerBSample,
    cell_state: torch.Tensor,
    pert_embedding: torch.Tensor,
    *,
    eps: float = 1e-6,
    tol_rel: float = 1e-5,
    max_params: int = 24,
) -> GradCheckReport:
    """Compare central finite differences against PyTorch autograd across trainable `LoRA`/`FiLM`/head parameters in `float64`."""
    if not isinstance(model, IsoGemmaCisTrans):
        raise TypeError(f"model must be IsoGemmaCisTrans, got {type(model).__name__}.")
    if not isinstance(loss_fn, LayerBIdentifiabilityLoss):
        raise TypeError(f"loss_fn must be LayerBIdentifiabilityLoss, got {type(loss_fn).__name__}.")
    eps_val = _validate_positive_float("eps", eps)
    tol_val = _validate_positive_float("tol_rel", tol_rel)
    max_p = _validate_positive_int("max_params", max_params)

    model_f64 = copy.deepcopy(model).to(device="cpu", dtype=torch.float64)
    model_f64.eval()
    _unblock_zero_init_gates(model_f64)
    cell_f64 = cell_state.detach().to(device="cpu", dtype=torch.float64).clone()
    pert_f64 = pert_embedding.detach().to(device="cpu", dtype=torch.float64).clone()

    def _eval_loss() -> torch.Tensor:
        pred = model_f64.forward_gene(sample, cell_f64, pert_f64, include_nuisance=False)
        return loss_fn.read_mixture_nll(sample.likelihoods, pred.biological_logits)

    model_f64.zero_grad(set_to_none=True)
    loss_val = _eval_loss()
    loss_val.backward()

    coords = _select_stratified_grad_coords(model_f64, max_p)
    max_abs_err = 0.0
    max_rel_err = 0.0
    all_finite = bool(math.isfinite(float(loss_val.item())))
    has_nonzero_grad = False

    with torch.no_grad():
        for param, flat_idx, g_auto in coords:
            if not math.isfinite(g_auto):
                all_finite = False
                continue
            has_nonzero_grad = has_nonzero_grad or abs(g_auto) > _GRAD_ZERO_TOL

            flat = param.reshape(-1)
            orig = float(flat[flat_idx].item())
            flat[flat_idx] = orig + eps_val
            loss_plus = float(_eval_loss().item())
            flat[flat_idx] = orig - eps_val
            loss_minus = float(_eval_loss().item())
            flat[flat_idx] = orig

            g_fd = (loss_plus - loss_minus) / (2.0 * eps_val)
            if not (math.isfinite(loss_plus) and math.isfinite(loss_minus) and math.isfinite(g_fd)):
                all_finite = False
                continue

            abs_err = abs(g_auto - g_fd)
            rel_err = abs_err / max(abs(g_auto), abs(g_fd), 1e-12)
            max_abs_err = max(max_abs_err, abs_err)
            max_rel_err = max(max_rel_err, rel_err)

    n_checked = len(coords)
    passed = bool(all_finite and has_nonzero_grad and n_checked > 0 and math.isfinite(max_rel_err) and max_rel_err < tol_val)
    return GradCheckReport(
        passed=passed,
        max_abs_err=float(max_abs_err),
        max_rel_err=float(max_rel_err),
        n_params_checked=n_checked,
        all_finite=all_finite,
        has_nonzero_grad=has_nonzero_grad,
        tol_rel=float(tol_val),
    )


# ---------------------------------------------------------------------------
# Weights-Only SHA-256 Checkpointing (`M13-C3`)
# ---------------------------------------------------------------------------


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


def _reconstruct_config(raw_cfg: Mapping[str, object]) -> IsoGemmaCisTransConfig:
    if not isinstance(raw_cfg, Mapping):
        raise ValueError(f"Checkpoint config must be a mapping, got {type(raw_cfg).__name__}.")
    trans_obj, cis_obj, nuis_obj = raw_cfg.get("trans"), raw_cfg.get("cis"), raw_cfg.get("nuisance")
    if not isinstance(trans_obj, Mapping) or not isinstance(cis_obj, Mapping) or not isinstance(nuis_obj, Mapping):
        raise ValueError("Checkpoint config must contain 'trans', 'cis', and 'nuisance' mappings.")

    trans_kwargs = dict(trans_obj)
    lora_obj = trans_kwargs.get("lora")
    if not isinstance(lora_obj, Mapping):
        raise ValueError("Checkpoint trans config must contain a 'lora' mapping.")
    lora_kwargs = dict(lora_obj)
    if isinstance(lora_kwargs.get("target_modules"), list):
        lora_kwargs["target_modules"] = tuple(str(x) for x in lora_kwargs["target_modules"])
    trans_kwargs["lora"] = LoRAConfig(**lora_kwargs)

    top_kwargs = {k: v for k, v in raw_cfg.items() if k not in {"trans", "cis", "nuisance"}}
    return IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(**trans_kwargs),
        cis=CisTrunkConfig(**dict(cis_obj)),
        nuisance=PlatformNuisanceConfig(**dict(nuis_obj)),
        **top_kwargs,
    )


def _require_nonempty_str(raw: Mapping[str, object], key: str) -> str:
    val = raw.get(key)
    if not isinstance(val, str) or not val:
        raise ValueError(f"Checkpoint manifest field {key!r} must be a non-empty string, got {val!r}.")
    return val


def _load_and_verify_manifest(
    pt_file: Path,
    sidecar_file: Path,
    pt_bytes: bytes,
    expected_sha256: str | None,
) -> tuple[Stage2CheckpointManifest, IsoGemmaCisTransConfig]:
    try:
        raw = json.loads(sidecar_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in checkpoint sidecar {sidecar_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Checkpoint sidecar {sidecar_file} must be a JSON object.")

    schema_ver = raw.get("schema_version")
    if isinstance(schema_ver, bool) or not isinstance(schema_ver, int) or schema_ver != STAGE2_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema_version {schema_ver!r}; expected {STAGE2_CHECKPOINT_SCHEMA_VERSION}.")
    if raw.get("model_class") != "IsoGemmaCisTrans":
        raise ValueError(f"Unsupported checkpoint model_class {raw.get('model_class')!r}; expected 'IsoGemmaCisTrans'.")

    manifest_sha = _require_nonempty_str(raw, "state_sha256")
    if len(manifest_sha) != 64:
        raise ValueError(f"Invalid state_sha256 in {sidecar_file}: {manifest_sha!r}.")
    actual_sha = hashlib.sha256(pt_bytes).hexdigest()
    if actual_sha != manifest_sha:
        raise ValueError(f"SHA-256 mismatch for {pt_file}: manifest expects {manifest_sha}, got {actual_sha}.")
    if expected_sha256 is not None and (not isinstance(expected_sha256, str) or actual_sha != expected_sha256):
        raise ValueError(f"SHA-256 mismatch against expected_sha256 for {pt_file}: expected {expected_sha256!r}, got {actual_sha!r}.")

    raw_cfg, raw_meta = raw.get("config"), raw.get("metadata")
    if not isinstance(raw_cfg, dict) or not isinstance(raw_meta, dict):
        raise ValueError(f"Checkpoint config and metadata in {sidecar_file} must be JSON objects.")

    raw_src_hash = _require_nonempty_str(raw, "benchmark_source_hash")
    raw_trans_id = _require_nonempty_str(raw, "trans_model_id")
    raw_cis_id = _require_nonempty_str(raw, "cis_model_id")

    try:
        cfg = _reconstruct_config(raw_cfg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid IsoGemmaCisTransConfig in {sidecar_file}: {exc}") from exc
    if cfg.trans.model_id != raw_trans_id or cfg.cis.model_id != raw_cis_id:
        raise ValueError(f"Manifest model IDs ({raw_trans_id!r}, {raw_cis_id!r}) mismatch config.")

    manifest = Stage2CheckpointManifest(
        schema_version=schema_ver,
        model_class="IsoGemmaCisTrans",
        config=dict(raw_cfg),
        state_sha256=actual_sha,
        benchmark_source_hash=raw_src_hash,
        trans_model_id=raw_trans_id,
        cis_model_id=raw_cis_id,
        metadata=dict(raw_meta),
    )
    return manifest, cfg


def _load_weights_only_state(pt_file: Path, pt_bytes: bytes) -> tuple[dict[str, torch.Tensor], torch.dtype]:
    try:
        state = torch.load(io.BytesIO(pt_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load weights_only=True checkpoint {pt_file}: {exc}") from exc
    if not isinstance(state, Mapping) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError(f"Checkpoint {pt_file} must store a plain dict[str, torch.Tensor].")
    ckpt_dtype = next((t.dtype for t in state.values() if t.is_floating_point()), torch.float32)
    return dict(state), ckpt_dtype


def save_stage2_checkpoint(
    checkpoint_path: str | Path,
    model: IsoGemmaCisTrans,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Stage2CheckpointManifest:
    """Atomically save `weights_only=True` `.pt` weights + canonical JSON manifest with SHA-256 digest."""
    if not isinstance(model, IsoGemmaCisTrans):
        raise TypeError(f"model must be an IsoGemmaCisTrans instance, got {type(model).__name__}.")

    # Validate & serialize config, metadata, weights, and manifest in memory BEFORE modifying disk
    # so any validation/serialization error leaves any existing checkpoint completely untouched.
    cfg_dict = _sanitize_json_value(dataclasses.asdict(model.config))
    meta_dict = _sanitize_json_value(dict(metadata) if metadata is not None else {})
    assert isinstance(cfg_dict, dict) and isinstance(meta_dict, dict)

    state_dict: dict[str, torch.Tensor] = {
        str(k): v.detach().to(device="cpu", dtype=v.dtype).clone() for k, v in model.state_dict().items()
    }
    buf = io.BytesIO()
    torch.save(state_dict, buf)
    pt_bytes = buf.getvalue()
    state_sha256 = hashlib.sha256(pt_bytes).hexdigest()

    manifest = Stage2CheckpointManifest(
        schema_version=STAGE2_CHECKPOINT_SCHEMA_VERSION,
        model_class="IsoGemmaCisTrans",
        config=cfg_dict,
        state_sha256=state_sha256,
        benchmark_source_hash=source_hash(),
        trans_model_id=model.config.trans.model_id,
        cis_model_id=model.config.cis.model_id,
        metadata=meta_dict,
    )
    json_bytes = (json.dumps(dataclasses.asdict(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")

    pt_file = Path(checkpoint_path)
    sidecar_file = Path(f"{pt_file}.json")
    pt_file.parent.mkdir(parents=True, exist_ok=True)

    tmp_pt: Path | None = None
    tmp_json: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=pt_file.parent, prefix=f".{pt_file.name}.", suffix=".tmp", delete=False
        ) as fh_pt:
            tmp_pt = Path(fh_pt.name)
            fh_pt.write(pt_bytes)
            fh_pt.flush()
            os.fsync(fh_pt.fileno())
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=sidecar_file.parent, prefix=f".{sidecar_file.name}.", suffix=".tmp", delete=False
        ) as fh_json:
            tmp_json = Path(fh_json.name)
            fh_json.write(json_bytes)
            fh_json.flush()
            os.fsync(fh_json.fileno())
        os.replace(tmp_pt, pt_file)
        tmp_pt = None
        os.replace(tmp_json, sidecar_file)
        tmp_json = None
    finally:
        if tmp_pt is not None and tmp_pt.exists():
            tmp_pt.unlink()
        if tmp_json is not None and tmp_json.exists():
            tmp_json.unlink()

    return manifest


def load_stage2_checkpoint(
    checkpoint_path: str | Path,
    *,
    expected_sha256: str | None = None,
    map_location: str | torch.device = "cpu",
) -> tuple[IsoGemmaCisTrans, Stage2CheckpointManifest]:
    """Load and SHA-256 verify a `weights_only=True` `IsoGemmaCisTrans` checkpoint without pickle execution."""
    pt_file = Path(checkpoint_path)
    sidecar_file = Path(f"{pt_file}.json")
    if not pt_file.exists():
        raise FileNotFoundError(f"Checkpoint weights file not found: {pt_file}")
    if not sidecar_file.exists():
        raise FileNotFoundError(f"Checkpoint sidecar manifest not found: {sidecar_file}")

    # Single read eliminates TOCTOU between SHA-256 verification and torch.load(weights_only=True).
    pt_bytes = pt_file.read_bytes()
    manifest, cfg = _load_and_verify_manifest(pt_file, sidecar_file, pt_bytes, expected_sha256)
    state, ckpt_dtype = _load_weights_only_state(pt_file, pt_bytes)

    try:
        model = IsoGemmaCisTrans(cfg, dtype=ckpt_dtype)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Failed to instantiate IsoGemmaCisTrans from checkpoint {sidecar_file}: {exc}") from exc
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Checkpoint state_dict mismatch for {pt_file}: {exc}") from exc

    target_device = torch.device(map_location)
    if target_device.type != "cpu":
        if target_device.type == "mps" and ckpt_dtype == torch.float64:
            model = model.to(device=target_device, dtype=torch.float32)
        else:
            model = model.to(device=target_device)
    return model, manifest
