"""Retrieval-anchored, strictly relative-shift `IsoGemma-CisTrans v2` (`Stage 2-D`, `M14.6-T2`, `D037`/`D045`/`D046`).

Implements `read2iso.stage2.retrieval_v2` strictly matching `src/read2iso/stage2/retrieval_v2.pyi`:
  1. Exact orthogonal `{B_tilde, pair_B, P_perp}` gene geometry built purely from structural fields (zero `likelihoods` access).
  2. `SignedDualKernelRetriever`: strictly relative-shift donor retrieval (`delta_mu`, basal-scaled `Axis C`,
     `Axis P` leak-free `K_iso` with signed `CellGemma`-cosine polarity gate, and centered `CellGemma` cosine donor).
  3. `IsoGemmaCisTransV2`: strictly relative-shift (`logits = anchor_logits + delta_eta_rel`), train-only Evidence Dropout,
     bounded KD-efficacy scaling (`0 -> 0`), swap-equivariant low-rank bilinear `cis x trans` heads, and fair `zero_delta_j` ablation.
  4. `Stage2DTrainer`: vectorized shape-bucketed `JSD + KL + L2(delta_j) + masked Delta J` training, `val` early stopping,
     `< 1e-12` `CPU float64` swap audit, and atomic `weights_only=True` SHA-256 checkpointing.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import hmac
import io
import json
import math
import os
import re
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.eval_gs2 import (
    _empirical_isoform_proportions,
    _jensen_shannon_divergence,
    _pairwise_log_odds,
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _softmax_f64,
)
from read2iso.stage2.features import PerturbationDescriptor
from read2iso.stage2.model import (
    SwapEquivarianceReport,
    _nan_propagating_max,
    _numpy_to_tensor,
    _sanitize_json_value,
    _swap_sample_sites,
)
from read2iso.stage2.train import _resolve_device_and_dtype

if TYPE_CHECKING:
    from read2iso.stage2.rebuild_corpus import KdEfficacyRecord

STAGE2D_CHECKPOINT_SCHEMA_VERSION: int = 1
V2_SWAP_TOL: float = 1e-12

_VALID_TRAIN_DTYPES: frozenset[str] = frozenset({"float32", "float64", "bfloat16"})
_LONG_READ_PLATFORMS: frozenset[str] = frozenset({"ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX", "PACBIO_MASSEQ"})
_PERT_SUFFIX_RE = re.compile(r"(?:_|-)(?:kd|ko|oe|crispri|crispra|crispr|shrna|sirna|aso|pert|knockdown|knockout|overexpression)$", flags=re.IGNORECASE)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_MEAN_ZERO_TOL, _DEGEN_NORM_TOL, _CORNER_MIN_PROB = 1e-10, 1e-12, 1e-3
_SHORT_READ_DJ_WEIGHT, _LONG_READ_DJ_WEIGHT, _MIN_LR_RATIO = 0.25, 1.0, 0.05

__all__ = [
    "STAGE2D_CHECKPOINT_SCHEMA_VERSION", "V2_SWAP_TOL", "DonorRetrievalFeatures", "GeneSplicingGeometry",
    "IsoGemmaCisTransV2", "IsoGemmaV2Config", "IsoGemmaV2Prediction", "SignedDualKernelConfig",
    "SignedDualKernelRetriever", "Stage2DCheckpointManifest", "Stage2DEpochMetrics", "Stage2DRunReport",
    "Stage2DTrainConfig", "Stage2DTrainer", "audit_v2_swap_equivariance", "build_gene_splicing_geometry",
    "load_stage2d_checkpoint", "save_stage2d_checkpoint",
]


def _set_attrs(obj: object, **kwargs: object) -> None:
    for key, val in kwargs.items():
        object.__setattr__(obj, key, val)


def _req_str_any(value: object, name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a str, got {type(value).__name__}.")
    return value


def _center_vector(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.size <= 1:
        return np.zeros_like(arr, dtype=np.float64)
    c = arr - float(np.mean(arr))
    return np.ascontiguousarray(c - float(np.mean(c)), dtype=np.float64)


def _clip_and_center(vec: np.ndarray, max_abs: float) -> np.ndarray:
    return _center_vector(np.clip(_center_vector(vec), -max_abs, max_abs))


def _smoothed_centered_log_pi(pi: np.ndarray, eps_smooth: float) -> np.ndarray:
    arr = np.asarray(pi, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"pi must be a finite non-empty 1-D array, got shape={arr.shape}.")
    clipped = np.maximum(arr, 0.0)
    total = float(np.sum(clipped))
    if not math.isfinite(total) or total <= 0.0:
        return np.zeros((arr.size,), dtype=np.float64)
    return _center_vector(np.log((clipped / total + eps_smooth) / (1.0 + float(arr.size) * eps_smooth)))


def _build_gene_lookup(gene_ids: Sequence[str]) -> tuple[dict[str, int], dict[str, int]]:
    exact: dict[str, int] = {}
    counts: dict[str, int] = defaultdict(int)
    first: dict[str, int] = {}
    for idx, gid in enumerate(gene_ids):
        cleaned = _require_non_empty_str(gid, "ppi_gene_ids item").strip()
        if cleaned in exact:
            raise ValueError(f"Duplicate gene_id {cleaned!r} in ppi_gene_ids.")
        exact[cleaned] = idx
        base = strip_ensembl_version(cleaned)
        for key in {cleaned.upper(), base, base.upper()}:
            counts[key] += 1
            first[key] = idx
    return exact, {k: v for k, v in first.items() if counts[k] == 1}


def _resolve_perturbation_to_gene_index(pert_id: str, exact: Mapping[str, int], unique_norm: Mapping[str, int]) -> int | None:
    cleaned = pert_id.strip()
    if not cleaned:
        return None
    cands = [cleaned, _PERT_SUFFIX_RE.sub("", cleaned).strip()]
    cands.extend(cleaned.split(sep, 1)[0].strip() for sep in ("_", "-") if sep in cleaned)
    for cand in cands:
        if not cand:
            continue
        if cand in exact:
            return exact[cand]
        base = strip_ensembl_version(cand)
        for norm in (cand.upper(), base, base.upper()):
            if norm in unique_norm:
                return unique_norm[norm]
    return None


def _extract_kd_fields(kd_record: KdEfficacyRecord | None) -> tuple[bool, float]:
    if kd_record is None:
        return False, 1.0
    if not (hasattr(kd_record, "is_control") and hasattr(kd_record, "kd_efficacy_score")):
        raise TypeError(f"kd_record must expose is_control and kd_efficacy_score, got {type(kd_record).__name__}.")
    if _require_bool(kd_record.is_control, "kd_record.is_control"):
        return True, 0.0
    return False, _require_finite_float(kd_record.kd_efficacy_score, "kd_record.kd_efficacy_score", min_value=0.0, max_value=1.0)


def _sample_geometry_cache_key(sample: GeneLayerBSample) -> tuple[object, ...]:
    return (
        sample.gene_id, sample.transcript_ids, sample.has_unk, sample.active_pairs, sample.b_tilde.tobytes(),
        sample.site_choice0_features.tobytes(), sample.site_choice1_features.tobytes(),
        sample.pair_distances.tobytes(), sample.isoform_features.tobytes(), sample.isoform_features.shape,
    )


def _get_cached_geometry(cache: dict[tuple[object, ...], GeneSplicingGeometry], sample: GeneLayerBSample) -> GeneSplicingGeometry:
    g_key = _sample_geometry_cache_key(sample)
    if g_key not in cache:
        cache[g_key] = build_gene_splicing_geometry(sample)
    return cache[g_key]


def _has_emp_pi_or_reads(sample: GeneLayerBSample, emp_pi_map: Mapping[tuple[str, str], np.ndarray] | None) -> bool:
    return (emp_pi_map is not None and (sample.sample_id, sample.gene_id) in emp_pi_map) or sample.likelihoods.n_reads > 0


# Orthogonal `{B_tilde, pair_B, P_perp}` Gene Splicing Geometry


@dataclass(frozen=True)
class GeneSplicingGeometry:
    """Exact orthogonal `{B_tilde, pair_B, P_perp}` splicing geometry for one `(gene_id, transcript_ids)` tuple."""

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


def _parse_pair_indices(pairs: tuple[tuple[int, int], ...], m_sites: int) -> np.ndarray:
    pair_idx = np.zeros((len(pairs), 2), dtype=np.int64)
    for p_i, pair in enumerate(pairs):
        if len(pair) != 2 or not (0 <= int(pair[0]) < m_sites and 0 <= int(pair[1]) < m_sites and int(pair[0]) != int(pair[1])):
            raise ValueError(f"Invalid active pair {pair!r} for m_sites={m_sites}.")
        pair_idx[p_i, 0], pair_idx[p_i, 1] = int(pair[0]), int(pair[1])
    return pair_idx


def _validate_geometry_arrays(
    sample: GeneLayerBSample, k_known: int, active_pairs_override: tuple[tuple[int, int], ...] | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    b_tilde = np.asarray(sample.b_tilde, dtype=np.float64)
    if b_tilde.ndim != 2 or b_tilde.shape[0] != k_known or not np.all(np.isfinite(b_tilde)):
        raise ValueError(f"b_tilde must be finite with shape ({k_known}, M_sites), got {b_tilde.shape}.")
    m_sites = int(b_tilde.shape[1])
    pairs = tuple(active_pairs_override) if active_pairs_override is not None else tuple(sample.active_pairs)
    pair_idx = _parse_pair_indices(pairs, m_sites)
    c0, c1 = np.asarray(sample.site_choice0_features, dtype=np.float64), np.asarray(sample.site_choice1_features, dtype=np.float64)
    if c0.ndim != 2 or c1.ndim != 2 or c0.shape != c1.shape or c0.shape[0] != m_sites:
        raise ValueError(f"site_choice features must both have shape ({m_sites}, d_cis), got {c0.shape} and {c1.shape}.")
    pair_dist = np.asarray(sample.pair_distances, dtype=np.float64).copy()
    if pair_dist.ndim != 1 or pair_dist.shape != (len(pairs),) or (len(pairs) > 0 and (not np.all(np.isfinite(pair_dist)) or np.any(pair_dist < 0.0))):
        raise ValueError(f"pair_distances must be finite non-negative of shape ({len(pairs)},), got {pair_dist.shape}.")
    iso_known = np.asarray(sample.isoform_features, dtype=np.float64)
    if iso_known.ndim != 2 or iso_known.shape[0] != k_known or iso_known.shape[1] < 1 or not np.all(np.isfinite(iso_known)):
        raise ValueError(f"isoform_features must be finite with shape ({k_known}, d_iso >= 1), got {iso_known.shape}.")
    return b_tilde, pair_idx, c0, c1, pair_dist, iso_known


def _svd_orthonormal_and_pinv(mat: np.ndarray, *, rcond: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    k_rows, n_cols = int(mat.shape[0]), int(mat.shape[1])
    if n_cols == 0:
        return np.zeros((k_rows, 0), dtype=np.float64), np.zeros((0, k_rows), dtype=np.float64)
    u_mat, s_vals, vt_mat = np.linalg.svd(mat, full_matrices=False)
    cutoff = rcond * max(1.0, float(s_vals[0]) if s_vals.size > 0 else 1.0)
    keep = s_vals > cutoff
    if not np.any(keep):
        return np.zeros((k_rows, 0), dtype=np.float64), np.zeros((n_cols, k_rows), dtype=np.float64)
    q_basis = np.ascontiguousarray(u_mat[:, keep], dtype=np.float64)
    pinv_mat = np.ascontiguousarray((vt_mat[keep, :].T / s_vals[keep]) @ q_basis.T, dtype=np.float64)
    return q_basis, pinv_mat


def _compute_orthogonal_operators(k_total: int, b_full: np.ndarray, pair_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Hierarchical orthogonal decomposition: span(1_K) -> centered B -> pair_B perp [1_K, B] -> P_perp.
    # Single consistent SVD tolerance ensures symmetric, idempotent, mutually orthogonal projectors
    # summing to I_K with zero leakage into span(1_K) even for unbalanced or rank-deficient genes.
    rcond = 1e-10
    p_const = np.full((k_total, k_total), 1.0 / float(k_total), dtype=np.float64)
    center = np.eye(k_total, dtype=np.float64) - p_const
    b_centered = center @ b_full if int(b_full.shape[1]) > 0 else np.zeros((k_total, 0), dtype=np.float64)
    q_b, pinv_h = _svd_orthonormal_and_pinv(b_centered, rcond=rcond)
    p_b = q_b @ q_b.T if q_b.shape[1] > 0 else np.zeros((k_total, k_total), dtype=np.float64)

    if int(pair_b.shape[1]) > 0:
        pair_centered = center @ pair_b
        pair_orth = pair_centered - (p_b @ pair_centered)
        q_pair, pinv_j = _svd_orthonormal_and_pinv(pair_orth, rcond=rcond)
        p_pair = q_pair @ q_pair.T if q_pair.shape[1] > 0 else np.zeros((k_total, k_total), dtype=np.float64)
    else:
        pinv_j = np.zeros((0, k_total), dtype=np.float64)
        p_pair = np.zeros((k_total, k_total), dtype=np.float64)

    p_perp = center - p_b - p_pair
    p_perp = np.ascontiguousarray(0.5 * (p_perp + p_perp.T), dtype=np.float64)
    return pinv_h, pinv_j, p_perp


def build_gene_splicing_geometry(sample: GeneLayerBSample, *, active_pairs_override: tuple[tuple[int, int], ...] | None = None) -> GeneSplicingGeometry:
    """Construct exact `{B_tilde, pair_B, P_perp}` geometry strictly from structural `sample` fields."""
    if not isinstance(sample, GeneLayerBSample):
        raise TypeError(f"sample must be GeneLayerBSample, got {type(sample).__name__}.")
    k_total, k_known = len(sample.transcript_ids), len(sample.transcript_ids) - (1 if sample.has_unk else 0)
    if k_total < 2 or k_known < 1:
        raise ValueError(f"Invalid transcript counts: k_total={k_total}, k_known={k_known}.")
    b_tilde, pair_idx, c0, c1, pair_dist, iso_known = _validate_geometry_arrays(sample, k_known, active_pairs_override)
    m_sites, n_pairs, d_cis, d_iso = int(b_tilde.shape[1]), int(pair_idx.shape[0]), int(c0.shape[1]), int(iso_known.shape[1])
    b_full, pair_b = np.zeros((k_total, m_sites), dtype=np.float64), np.zeros((k_total, n_pairs), dtype=np.float64)
    if m_sites > 0:
        b_full[:k_known, :] = b_tilde
    if n_pairs > 0:
        pair_b[:k_known, :] = b_tilde[:, pair_idx[:, 0]] * b_tilde[:, pair_idx[:, 1]]
    pinv_h, pinv_j, p_perp = _compute_orthogonal_operators(k_total, b_full, pair_b)
    mean_e = np.ascontiguousarray(0.5 * (c0 + c1), dtype=np.float64)
    pair_mean_e = np.ascontiguousarray(0.5 * (mean_e[pair_idx[:, 0]] + mean_e[pair_idx[:, 1]]), dtype=np.float64) if n_pairs > 0 else np.zeros((0, d_cis))
    iso_feat = np.zeros((k_total, d_iso), dtype=np.float64)
    iso_feat[:k_known, :] = iso_known
    return GeneSplicingGeometry(
        sample.gene_id, sample.transcript_ids, k_total, k_known, m_sites, n_pairs, np.ascontiguousarray(b_full),
        np.ascontiguousarray(pair_b), pinv_h, pinv_j, p_perp, np.ascontiguousarray(c1 - c0), mean_e, pair_mean_e,
        np.ascontiguousarray(pair_dist), np.ascontiguousarray(pair_idx, dtype=np.int64), np.ascontiguousarray(iso_feat),
    )


# Signed Dual-Kernel Relative-Shift Retriever (`Axis C` + `K_iso` + `CellGemma`)


@dataclass(frozen=True)
class SignedDualKernelConfig:
    """Hyperparameters for `SignedDualKernelRetriever` (`Axis C` + signed `Axis P K_iso` + `CellGemma` cosine)."""

    tau_gene: float = 2.0
    tau_kiso: float = 1.0
    tau_cg: float = 0.5
    tau_axis_c: float = 1.0
    cg_power: float = 2.0
    eps_smooth: float = 1e-3
    use_basal_scaling: bool = True
    max_abs_delta: float = 6.0
    seed: int = 0

    def __post_init__(self) -> None:
        _set_attrs(
            self, tau_gene=_require_finite_float(self.tau_gene, "tau_gene", min_value=0.0, min_exclusive=True),
            tau_kiso=_require_finite_float(self.tau_kiso, "tau_kiso", min_value=0.0, min_exclusive=True),
            tau_cg=_require_finite_float(self.tau_cg, "tau_cg", min_value=0.0, min_exclusive=True),
            tau_axis_c=_require_finite_float(self.tau_axis_c, "tau_axis_c", min_value=0.0, min_exclusive=True),
            cg_power=_require_finite_float(self.cg_power, "cg_power", min_value=1.0),
            eps_smooth=_require_finite_float(self.eps_smooth, "eps_smooth", min_value=0.0, min_exclusive=True, max_value=0.5, max_exclusive=True),
            use_basal_scaling=_require_bool(self.use_basal_scaling, "use_basal_scaling"),
            max_abs_delta=_require_finite_float(self.max_abs_delta, "max_abs_delta", min_value=0.0, min_exclusive=True),
            seed=_require_int(self.seed, "seed"),
        )


def _validate_centered_shift(raw: object, name: str, expected_len: int | None = None) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(raw, dtype=np.float64)).copy()
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must be a finite non-empty 1-D float64 array, got shape={arr.shape}.")
    if expected_len is not None and arr.shape[0] != expected_len:
        raise ValueError(f"{name} must have length {expected_len}, got {arr.shape[0]}.")
    if abs(float(np.mean(arr))) >= _MEAN_ZERO_TOL:
        raise ValueError(f"{name} must be zero-centered (|mean| < {_MEAN_ZERO_TOL}), got {float(np.mean(arr)):.3e}.")
    return arr


@dataclass(frozen=True)
class DonorRetrievalFeatures:
    """Per-sample relative-shift donor anchors and kernel support masses (strictly `float64`)."""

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

    def __post_init__(self) -> None:
        sid, gid = _require_non_empty_str(self.sample_id, "sample_id"), _require_non_empty_str(self.gene_id, "gene_id")
        d_mu = _validate_centered_shift(self.delta_mu, "delta_mu")
        k_len = int(d_mu.shape[0])
        _set_attrs(
            self, sample_id=sid, gene_id=gid, delta_mu=d_mu,
            delta_axis_c=_validate_centered_shift(self.delta_axis_c, "delta_axis_c", k_len),
            delta_kiso_raw=_validate_centered_shift(self.delta_kiso_raw, "delta_kiso_raw", k_len),
            delta_kiso_signed=_validate_centered_shift(self.delta_kiso_signed, "delta_kiso_signed", k_len),
            delta_cg=_validate_centered_shift(self.delta_cg, "delta_cg", k_len),
            axis_c_mass=_require_finite_float(self.axis_c_mass, "axis_c_mass", min_value=0.0),
            kiso_mass=_require_finite_float(self.kiso_mass, "kiso_mass", min_value=0.0),
            cg_mass=_require_finite_float(self.cg_mass, "cg_mass", min_value=0.0),
            mean_polarity_cos=_require_finite_float(self.mean_polarity_cos, "mean_polarity_cos", min_value=-1.0, max_value=1.0),
        )

    @property
    def is_donor_free(self) -> bool:
        """Return `True` iff all retrieval channels have zero support mass."""
        return self.axis_c_mass <= 0.0 and self.kiso_mass <= 0.0 and self.cg_mass <= 0.0


def _resolve_sample_emp_pi(sample: GeneLayerBSample, emp_pi_map: Mapping[tuple[str, str], np.ndarray] | None) -> np.ndarray:
    key, k_total = (sample.sample_id, sample.gene_id), len(sample.transcript_ids)
    if emp_pi_map is not None and key in emp_pi_map:
        arr = np.asarray(emp_pi_map[key], dtype=np.float64)
        if arr.ndim != 1 or arr.shape[0] != k_total or not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError(f"emp_pi[{key!r}] must be finite non-negative of shape ({k_total},).")
        total = float(np.sum(arr))
        return np.ascontiguousarray(arr / total, dtype=np.float64) if total > 0.0 else np.full((k_total,), 1.0 / float(k_total), dtype=np.float64)
    return _empirical_isoform_proportions(sample.likelihoods)


def _extract_retriever_observations(
    train_dataset: Stage2Dataset, eps_smooth: float, train_emp_pi: Mapping[tuple[str, str], np.ndarray] | None
) -> tuple[list[tuple[str, str, str, np.ndarray, float]], dict[str, int]]:
    observations: list[tuple[str, str, str, np.ndarray, float]] = []
    gene_k_dim: dict[str, int] = {}

    def _record(pert: str, ctx: str, gid: str, delta_y: np.ndarray, w: float) -> None:
        if gid in gene_k_dim and gene_k_dim[gid] != delta_y.shape[0]:
            raise ValueError(f"Inconsistent isoform dimension for gene {gid!r} in train_dataset.")
        gene_k_dim[gid] = int(delta_y.shape[0])
        observations.append((pert, ctx, gid, delta_y, w))

    if train_dataset.contrast_pairs:
        for pair in train_dataset.contrast_pairs:
            w = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
            if w <= 0.0 or not (_has_emp_pi_or_reads(pair.treated, train_emp_pi) and _has_emp_pi_or_reads(pair.control, train_emp_pi)):
                continue
            log_t = _smoothed_centered_log_pi(_resolve_sample_emp_pi(pair.treated, train_emp_pi), eps_smooth)
            log_c = _smoothed_centered_log_pi(_resolve_sample_emp_pi(pair.control, train_emp_pi), eps_smooth)
            _record(pair.treated.perturbation_id, pair.cell_context, pair.gene_id, _center_vector(log_t - log_c), w)
    else:
        for sample in train_dataset.samples:
            w = float(sample.identifiability_weight)
            if sample.is_control or w <= 0.0 or not _has_emp_pi_or_reads(sample, train_emp_pi):
                continue
            log_t = _smoothed_centered_log_pi(_resolve_sample_emp_pi(sample, train_emp_pi), eps_smooth)
            _record(sample.perturbation_id, sample.cell_context, sample.gene_id, _center_vector(log_t - _center_vector(sample.anchor_logits)), w)

    if not observations:
        raise ValueError("train_dataset contains no identifiable non-control observations with reads.")
    return observations, gene_k_dim


class SignedDualKernelRetriever:
    """Leak-free relative-shift donor retriever (`Axis C` + signed `Axis P K_iso` + centered `CellGemma` cosine)."""

    config: SignedDualKernelConfig
    is_fitted: bool

    def __init__(self, config: SignedDualKernelConfig | None = None) -> None:
        cfg = SignedDualKernelConfig() if config is None else config
        if not isinstance(cfg, SignedDualKernelConfig):
            raise TypeError(f"config must be SignedDualKernelConfig or None, got {type(cfg).__name__}.")
        self.config, self.is_fitted = cfg, False
        self._gene_k_dim: dict[str, int] = {}
        self._gene_raw_num, self._gene_raw_den = {}, {}
        self._pg_raw_num, self._pg_raw_den, self._res_by_pg = {}, {}, {}
        self._pcg_res_num, self._pcg_res_den = {}, {}
        self._contexts_by_pg, self._perts_by_gene = {}, {}
        self._ppi_kernel: np.ndarray | None = None
        self._ppi_exact_idx, self._ppi_norm_idx, self._pert_to_ppi_idx = {}, {}, {}
        self._cg_mean, self._cg_dim, self._cg_unit_by_pert = None, None, {}

    def _fit_ppi_index(self, ppi_kernel: np.ndarray | None, ppi_gene_ids: Sequence[str], all_perts: Sequence[str]) -> None:
        if ppi_kernel is None:
            self._ppi_kernel, self._ppi_exact_idx, self._ppi_norm_idx, self._pert_to_ppi_idx = None, {}, {}, {}
            return
        if isinstance(ppi_gene_ids, (str, bytes)) or not ppi_gene_ids:
            raise ValueError("ppi_gene_ids must be a non-empty sequence of unique gene IDs when ppi_kernel is provided.")
        gids = tuple(_require_non_empty_str(g, "ppi_gene_ids item") for g in ppi_gene_ids)
        exact_idx, norm_idx = _build_gene_lookup(gids)
        k_mat = np.asarray(ppi_kernel, dtype=np.float64)
        if k_mat.ndim != 2 or k_mat.shape != (len(gids), len(gids)) or not np.all(np.isfinite(k_mat)) or float(np.min(k_mat)) < 0.0:
            raise ValueError(f"ppi_kernel must be a finite non-negative ({len(gids)}, {len(gids)}) matrix, got {k_mat.shape}.")
        k_clean = np.ascontiguousarray(0.5 * (k_mat + k_mat.T), dtype=np.float64)
        np.fill_diagonal(k_clean, 0.0)
        self._ppi_kernel, self._ppi_exact_idx, self._ppi_norm_idx = k_clean, exact_idx, norm_idx
        self._pert_to_ppi_idx = {p: _resolve_perturbation_to_gene_index(p, exact_idx, norm_idx) for p in all_perts}

    def _fit_cg_embeddings(self, train_dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor], all_perts: set[str]) -> None:
        raw_vecs_by_pert: dict[str, list[np.ndarray]] = defaultdict(list)
        cg_dim: int | None = None
        for sample in train_dataset.samples:
            desc = descriptors.get(sample.sample_id)
            if sample.is_control or sample.perturbation_id not in all_perts or desc is None or desc.is_control:
                continue
            diff = np.asarray(desc.pert_vector, dtype=np.float64) - np.asarray(desc.control_pert_vector, dtype=np.float64)
            cg_dim = int(diff.shape[0]) if cg_dim is None else cg_dim
            if int(diff.shape[0]) != cg_dim:
                raise ValueError(f"Inconsistent perturbation embedding dim: got {diff.shape[0]}, expected {cg_dim}.")
            raw_vecs_by_pert[sample.perturbation_id].append(diff)
        mean_by_pert = {p: np.mean(np.stack(vs, axis=0), axis=0, dtype=np.float64) for p, vs in sorted(raw_vecs_by_pert.items())}
        self._cg_dim, self._cg_mean, self._cg_unit_by_pert = cg_dim, None, {}
        if not mean_by_pert:
            return
        if len(mean_by_pert) >= 3:
            cand_mean = np.mean(np.stack(list(mean_by_pert.values()), axis=0), axis=0, dtype=np.float64)
            if max((float(np.linalg.norm(v - cand_mean)) for v in mean_by_pert.values()), default=0.0) > _DEGEN_NORM_TOL:
                self._cg_mean = np.ascontiguousarray(cand_mean, dtype=np.float64)
        for pert, vec in mean_by_pert.items():
            adj = (vec - self._cg_mean) if self._cg_mean is not None else vec
            norm = float(np.linalg.norm(adj))
            if norm > _DEGEN_NORM_TOL:
                self._cg_unit_by_pert[pert] = np.ascontiguousarray(adj / norm, dtype=np.float64)

    def _query_cg_unit(self, descriptor: PerturbationDescriptor) -> np.ndarray | None:
        if self._cg_dim is None:
            return None
        diff = np.asarray(descriptor.pert_vector, dtype=np.float64) - np.asarray(descriptor.control_pert_vector, dtype=np.float64)
        if diff.shape != (self._cg_dim,):
            raise ValueError(f"descriptor pert_vector dim {diff.shape} mismatches fitted CellGemma dim ({self._cg_dim},).")
        adj = (diff - self._cg_mean) if self._cg_mean is not None else diff
        norm = float(np.linalg.norm(adj))
        return np.ascontiguousarray(adj / norm, dtype=np.float64) if norm > _DEGEN_NORM_TOL else None

    def _store_residual_tables(self, observations: Sequence[tuple[str, str, str, np.ndarray, float]], gene_k_dim: dict[str, int]) -> set[str]:
        g_num, g_den, pg_num, pg_den = {}, defaultdict(float), {}, defaultdict(float)
        all_perts: set[str] = set()
        for pert, _ctx, gid, delta_y, w in observations:
            all_perts.add(pert)
            z = np.zeros((gene_k_dim[gid],), dtype=np.float64)
            g_num[gid], g_den[gid] = g_num.get(gid, z) + w * delta_y, g_den[gid] + w
            pg_num[(pert, gid)], pg_den[(pert, gid)] = pg_num.get((pert, gid), z) + w * delta_y, pg_den[(pert, gid)] + w
        mu_full = {gid: _center_vector(g_num[gid] / (g_den[gid] + self.config.tau_gene)) for gid in g_num}
        pgr_num, pgr_den, pcgr_num, pcgr_den = {}, defaultdict(float), {}, defaultdict(float)
        ctx_by_pg, perts_by_g = defaultdict(set), defaultdict(set)
        for pert, ctx, gid, delta_y, w in observations:
            z, res = np.zeros((gene_k_dim[gid],), dtype=np.float64), _center_vector(delta_y - mu_full[gid])
            pg, pcg = (pert, gid), (pert, ctx, gid)
            pgr_num[pg], pgr_den[pg] = pgr_num.get(pg, z) + w * res, pgr_den[pg] + w
            pcgr_num[pcg], pcgr_den[pcg] = pcgr_num.get(pcg, z) + w * res, pcgr_den[pcg] + w
            ctx_by_pg[pg].add(ctx)
            perts_by_g[gid].add(pert)
        self._gene_k_dim, self._gene_raw_num, self._gene_raw_den = gene_k_dim, g_num, dict(g_den)
        self._pg_raw_num, self._pg_raw_den = pg_num, dict(pg_den)
        self._res_by_pg = {k: _center_vector(v / pgr_den[k]) for k, v in pgr_num.items() if pgr_den[k] > 0.0}
        self._pcg_res_num, self._pcg_res_den = pcgr_num, dict(pcgr_den)
        self._contexts_by_pg = {k: tuple(sorted(v)) for k, v in ctx_by_pg.items()}
        self._perts_by_gene = {k: tuple(sorted(v)) for k, v in perts_by_g.items()}
        return all_perts

    def fit(
        self, train_dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor], *,
        ppi_kernel: np.ndarray | None = None, ppi_gene_ids: Sequence[str] = (),
        train_emp_pi: Mapping[tuple[str, str], np.ndarray] | None = None,
    ) -> SignedDualKernelRetriever:
        """Fit per-gene relative mean shifts and per-(perturbation, gene) relative residuals strictly on `train`."""
        if not isinstance(train_dataset, Stage2Dataset) or len(train_dataset) == 0:
            raise ValueError("train_dataset must be a non-empty Stage2Dataset.")
        if not isinstance(descriptors, Mapping):
            raise TypeError(f"descriptors must be a Mapping, got {type(descriptors).__name__}.")
        observations, gene_k_dim = _extract_retriever_observations(train_dataset, self.config.eps_smooth, train_emp_pi)
        all_perts = self._store_residual_tables(observations, gene_k_dim)
        self._fit_ppi_index(ppi_kernel, ppi_gene_ids, sorted(all_perts))
        self._fit_cg_embeddings(train_dataset, descriptors, all_perts)
        self.is_fitted = True
        return self

    def _retrieve_delta_mu(self, gid: str, pert: str, k_total: int, excl_self: bool) -> np.ndarray:
        if gid not in self._gene_raw_num or self._gene_k_dim.get(gid) != k_total:
            return np.zeros((k_total,), dtype=np.float64)
        num_g, den_g = self._gene_raw_num[gid].copy(), float(self._gene_raw_den[gid])
        if excl_self and (pert, gid) in self._pg_raw_num:
            num_g, den_g = num_g - self._pg_raw_num[(pert, gid)], den_g - float(self._pg_raw_den[(pert, gid)])
        return _clip_and_center(num_g / (den_g + self.config.tau_gene), self.config.max_abs_delta) if den_g > _DEGEN_NORM_TOL else np.zeros((k_total,))

    def _retrieve_axis_c(self, sample: GeneLayerBSample, k_total: int, excl_self: bool, excl_ctx: bool) -> tuple[np.ndarray, float]:
        zeros = np.zeros((k_total,), dtype=np.float64)
        gid, pert, ctx = sample.gene_id, sample.perturbation_id, sample.cell_context
        if (excl_self and not excl_ctx) or self._gene_k_dim.get(gid) != k_total:
            return zeros, 0.0
        c_num, c_den = np.zeros((k_total,), dtype=np.float64), 0.0
        for ctx_tr in self._contexts_by_pg.get((pert, gid), ()):
            if excl_ctx and ctx_tr == ctx:
                continue
            pcg_key = (pert, ctx_tr, gid)
            c_num += self._pcg_res_num[pcg_key]
            c_den += float(self._pcg_res_den[pcg_key])
        if c_den <= _DEGEN_NORM_TOL:
            return zeros, 0.0
        pi_basal = _softmax_f64(np.asarray(sample.anchor_logits, dtype=np.float64))
        basal_scale = np.clip(4.0 * pi_basal * (1.0 - pi_basal), 0.1, 1.0) if self.config.use_basal_scaling else np.ones((k_total,), dtype=np.float64)
        return _clip_and_center((c_num / (c_den + self.config.tau_axis_c)) * basal_scale, self.config.max_abs_delta), float(c_den)

    def _retrieve_kiso(
        self, gid: str, pert: str, k_total: int, u_query: np.ndarray | None, candidate_perts: tuple[str, ...], excl_self: bool
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        zeros = np.zeros((k_total,), dtype=np.float64)
        if self._ppi_kernel is None or not candidate_perts:
            return zeros, zeros.copy(), 0.0, 0.0
        idx_p = _resolve_perturbation_to_gene_index(pert, self._ppi_exact_idx, self._ppi_norm_idx)
        if idx_p is None:
            return zeros, zeros.copy(), 0.0, 0.0
        raw_num, signed_num, kiso_mass, pol_cos_num = np.zeros((k_total,), dtype=np.float64), np.zeros((k_total,), dtype=np.float64), 0.0, 0.0
        for q_pert in candidate_perts:
            idx_q = None if (excl_self and q_pert == pert) else self._pert_to_ppi_idx.get(q_pert)
            if idx_q is None or idx_q == idx_p:
                continue
            k_pq = float(self._ppi_kernel[idx_p, idx_q])
            if k_pq <= 0.0:
                continue
            res_qg, u_q = self._res_by_pg[(q_pert, gid)], self._cg_unit_by_pert.get(q_pert)
            cos_pq = float(np.clip(np.dot(u_query, u_q), -1.0, 1.0)) if (u_query is not None and u_q is not None) else 0.0
            raw_num, signed_num = raw_num + k_pq * res_qg, signed_num + (k_pq * cos_pq) * res_qg
            kiso_mass, pol_cos_num = kiso_mass + k_pq, pol_cos_num + k_pq * cos_pq
        if kiso_mass <= 0.0:
            return zeros, zeros.copy(), 0.0, 0.0
        denom = kiso_mass + self.config.tau_kiso
        return (
            _clip_and_center(raw_num / denom, self.config.max_abs_delta), _clip_and_center(signed_num / denom, self.config.max_abs_delta),
            float(kiso_mass), float(np.clip(pol_cos_num / kiso_mass, -1.0, 1.0)),
        )

    def _retrieve_cg(
        self, gid: str, pert: str, k_total: int, u_query: np.ndarray | None, candidate_perts: tuple[str, ...], excl_self: bool
    ) -> tuple[np.ndarray, float]:
        zeros = np.zeros((k_total,), dtype=np.float64)
        if u_query is None or not candidate_perts:
            return zeros, 0.0
        cg_num, cg_mass = np.zeros((k_total,), dtype=np.float64), 0.0
        for q_pert in candidate_perts:
            u_q = None if (excl_self and q_pert == pert) else self._cg_unit_by_pert.get(q_pert)
            if u_q is None:
                continue
            cos_pq = float(np.clip(np.dot(u_query, u_q), -1.0, 1.0))
            w_abs = abs(cos_pq) ** self.config.cg_power
            if w_abs > 0.0:
                cg_num += math.copysign(w_abs, cos_pq) * self._res_by_pg[(q_pert, gid)]
                cg_mass += w_abs
        return (_clip_and_center(cg_num / (cg_mass + self.config.tau_cg), self.config.max_abs_delta), float(cg_mass)) if cg_mass > 0.0 else (zeros, 0.0)

    def retrieve_sample(
        self, sample: GeneLayerBSample, descriptor: PerturbationDescriptor, *,
        exclude_self_pert: bool = False, exclude_same_context_for_axis_c: bool = False,
    ) -> DonorRetrievalFeatures:
        """Retrieve zero-centered relative donor shifts and kernel support masses for one sample."""
        if not self.is_fitted:
            raise RuntimeError("SignedDualKernelRetriever must be fitted before calling retrieve_sample.")
        if not isinstance(sample, GeneLayerBSample) or not isinstance(descriptor, PerturbationDescriptor):
            raise TypeError("sample must be GeneLayerBSample and descriptor must be PerturbationDescriptor.")
        excl_self = _require_bool(exclude_self_pert, "exclude_self_pert")
        excl_ctx = _require_bool(exclude_same_context_for_axis_c, "exclude_same_context_for_axis_c")
        k_total = int(sample.anchor_logits.shape[0])
        if sample.is_control or descriptor.is_control:
            z = np.zeros((k_total,), dtype=np.float64)
            return DonorRetrievalFeatures(sample.sample_id, sample.gene_id, z.copy(), z.copy(), z.copy(), z.copy(), z.copy(), 0.0, 0.0, 0.0, 0.0)
        gid, pert = sample.gene_id, sample.perturbation_id
        cand_perts = self._perts_by_gene.get(gid, ()) if self._gene_k_dim.get(gid) == k_total else ()
        u_query = self._query_cg_unit(descriptor)
        d_mu = self._retrieve_delta_mu(gid, pert, k_total, excl_self)
        d_c, m_c = self._retrieve_axis_c(sample, k_total, excl_self, excl_ctx)
        d_kr, d_ks, m_k, pol = self._retrieve_kiso(gid, pert, k_total, u_query, cand_perts, excl_self)
        d_cg, m_cg = self._retrieve_cg(gid, pert, k_total, u_query, cand_perts, excl_self)
        return DonorRetrievalFeatures(sample.sample_id, gid, d_mu, d_c, d_kr, d_ks, d_cg, m_c, m_k, m_cg, pol)

    def retrieve_dataset(
        self, dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor], *,
        exclude_self_pert: bool = False, exclude_same_context_for_axis_c: bool = False,
    ) -> dict[tuple[str, str], DonorRetrievalFeatures]:
        """Retrieve `DonorRetrievalFeatures` across all samples in `dataset`."""
        if not self.is_fitted:
            raise RuntimeError("SignedDualKernelRetriever must be fitted before calling retrieve_dataset.")
        if not isinstance(dataset, Stage2Dataset) or not isinstance(descriptors, Mapping):
            raise TypeError("dataset must be Stage2Dataset and descriptors must be a Mapping.")
        out: dict[tuple[str, str], DonorRetrievalFeatures] = {}
        for sample in dataset.samples:
            if sample.sample_id not in descriptors:
                raise KeyError(f"Missing PerturbationDescriptor for sample_id={sample.sample_id!r}.")
            out[(sample.sample_id, sample.gene_id)] = self.retrieve_sample(
                sample, descriptors[sample.sample_id],
                exclude_self_pert=exclude_self_pert, exclude_same_context_for_axis_c=exclude_same_context_for_axis_c,
            )
        return out


# Retrieval-Anchored `IsoGemma-CisTrans v2` (`Stage 2-D`)


@dataclass(frozen=True)
class IsoGemmaV2Config:
    """Architecture configuration for `IsoGemmaCisTransV2` (`Stage 2-D`)."""

    d_cis: int = 16
    d_iso: int = 8
    d_trans: int = 16
    d_hidden: int = 64
    rank_h: int = 16
    rank_j: int = 8
    rank_iso: int = 16
    p_drop_kiso: float = 0.25
    p_drop_cg: float = 0.25
    p_drop_axis_c: float = 0.25
    h_max: float = 6.0
    j_max: float = 4.0
    iso_max: float = 6.0
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        if _require_bool(self.allow_training_on_eval_only_outputs, "allow_training_on_eval_only_outputs"):
            raise ValueError("allow_training_on_eval_only_outputs=True is strictly forbidden under D037/D038.")
        _set_attrs(
            self,
            d_cis=_require_int(self.d_cis, "d_cis", min_value=1), d_iso=_require_int(self.d_iso, "d_iso", min_value=1),
            d_trans=_require_int(self.d_trans, "d_trans", min_value=1), d_hidden=_require_int(self.d_hidden, "d_hidden", min_value=1),
            rank_h=_require_int(self.rank_h, "rank_h", min_value=1), rank_j=_require_int(self.rank_j, "rank_j", min_value=1),
            rank_iso=_require_int(self.rank_iso, "rank_iso", min_value=1),
            p_drop_kiso=_require_finite_float(self.p_drop_kiso, "p_drop_kiso", min_value=0.0, max_value=1.0, max_exclusive=True),
            p_drop_cg=_require_finite_float(self.p_drop_cg, "p_drop_cg", min_value=0.0, max_value=1.0, max_exclusive=True),
            p_drop_axis_c=_require_finite_float(self.p_drop_axis_c, "p_drop_axis_c", min_value=0.0, max_value=1.0, max_exclusive=True),
            h_max=_require_finite_float(self.h_max, "h_max", min_value=0.0, min_exclusive=True),
            j_max=_require_finite_float(self.j_max, "j_max", min_value=0.0, min_exclusive=True),
            iso_max=_require_finite_float(self.iso_max, "iso_max", min_value=0.0, min_exclusive=True),
            allow_training_on_eval_only_outputs=False,
        )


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


@dataclass(frozen=True)
class _BatchedV2Inputs:
    anchor: torch.Tensor
    pert_diff: torch.Tensor
    donor_shifts: torch.Tensor
    donor_masses: torch.Tensor
    pol_cos: torch.Tensor
    kd_eff: torch.Tensor
    is_ctrl: torch.Tensor
    b_full: torch.Tensor
    pair_b: torch.Tensor
    pinv_h: torch.Tensor
    pinv_j: torch.Tensor
    p_perp: torch.Tensor
    delta_e: torch.Tensor
    mean_e: torch.Tensor
    pair_mean_e: torch.Tensor
    pair_dist: torch.Tensor
    pair_idx: torch.Tensor
    iso_feat: torch.Tensor


class IsoGemmaCisTransV2(nn.Module):
    """Retrieval-anchored, swap-equivariant relative-shift `IsoGemma-CisTrans v2` (`Stage 2-D`)."""

    config: IsoGemmaV2Config

    def __init__(self, config: IsoGemmaV2Config | None = None, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        cfg = IsoGemmaV2Config() if config is None else config
        if not isinstance(cfg, IsoGemmaV2Config):
            raise TypeError(f"config must be IsoGemmaV2Config or None, got {type(cfg).__name__}.")
        dt = dtype if dtype is not None else torch.get_default_dtype()
        self.config = cfg

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261205)
            self.trans_proj_1 = nn.Linear(cfg.d_trans, cfg.d_hidden, bias=False, dtype=dt)
            self.trans_proj_2 = nn.Linear(cfg.d_hidden, cfg.d_hidden, bias=False, dtype=dt)
            self.donor_gate_net = nn.Sequential(nn.Linear(6 + cfg.d_hidden, cfg.d_hidden, dtype=dt), nn.Tanh(), nn.Linear(cfg.d_hidden, 5, dtype=dt))
            self.kd_gain, self.kd_bias = nn.Parameter(torch.zeros((), dtype=dt)), nn.Parameter(torch.zeros((), dtype=dt))
            self.h_odd_proj, self.h_even_proj = nn.Linear(cfg.d_cis, cfg.rank_h, bias=False, dtype=dt), nn.Linear(cfg.d_cis, cfg.rank_h, dtype=dt)
            self.h_trans_proj = nn.Linear(cfg.d_hidden, cfg.rank_h, bias=False, dtype=dt)
            self.j_odd_proj, self.j_even_proj = nn.Linear(cfg.d_cis, cfg.rank_j, bias=False, dtype=dt), nn.Linear(cfg.d_cis + 1, cfg.rank_j, dtype=dt)
            self.j_trans_proj = nn.Linear(cfg.d_hidden, cfg.rank_j, bias=False, dtype=dt)
            self.iso_cis_proj = nn.Linear(cfg.d_iso + cfg.d_cis, cfg.rank_iso, dtype=dt)
            self.iso_trans_proj = nn.Linear(cfg.d_hidden, cfg.rank_iso, bias=False, dtype=dt)
            std_t = 0.1 / math.sqrt(float(cfg.d_hidden))
            for layer in (self.h_trans_proj, self.j_trans_proj, self.iso_trans_proj):
                nn.init.normal_(layer.weight, mean=0.0, std=std_t)
            last_gate = self.donor_gate_net[-1]
            assert isinstance(last_gate, nn.Linear)
            nn.init.normal_(last_gate.weight, mean=0.0, std=0.05 / math.sqrt(float(cfg.d_hidden)))
            nn.init.zeros_(last_gate.bias)

    @property
    def _param_dtype_device(self) -> tuple[torch.dtype, torch.device]:
        return self.trans_proj_1.weight.dtype, self.trans_proj_1.weight.device

    def _apply_evidence_dropout(
        self, donor_shifts: torch.Tensor, donor_masses: torch.Tensor, pol_cos: torch.Tensor, *, apply_dropout: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not (self.training and apply_dropout):
            return donor_shifts, donor_masses, pol_cos
        b_sz, dt, dev = donor_shifts.shape[0], donor_shifts.dtype, donor_shifts.device
        ones_b = torch.ones((b_sz, 1), dtype=dt, device=dev)
        keep_c = (torch.rand((b_sz, 1), device=dev) >= self.config.p_drop_axis_c).to(dt) if self.config.p_drop_axis_c > 0.0 else ones_b
        keep_k = (torch.rand((b_sz, 1), device=dev) >= self.config.p_drop_kiso).to(dt) if self.config.p_drop_kiso > 0.0 else ones_b
        keep_cg = (torch.rand((b_sz, 1), device=dev) >= self.config.p_drop_cg).to(dt) if self.config.p_drop_cg > 0.0 else ones_b
        slot_mask = torch.cat([ones_b, keep_c, keep_k, keep_k, keep_cg], dim=-1)
        return donor_shifts * slot_mask.unsqueeze(-1), donor_masses * torch.cat([keep_c, keep_k, keep_cg], dim=-1), pol_cos * keep_k

    def _compute_donor_gates(self, eff_masses: torch.Tensor, eff_pol: torch.Tensor, z_trans: torch.Tensor, is_ctrl_t: torch.Tensor) -> torch.Tensor:
        batch_size, dtype, device = eff_masses.shape[0], eff_masses.dtype, eff_masses.device
        m_c, m_k, m_cg = eff_masses[:, 0:1], eff_masses[:, 1:2], eff_masses[:, 2:3]
        avail_c, avail_k, avail_cg = (m_c > 0.0).to(dtype=dtype), (m_k > 0.0).to(dtype=dtype), (m_cg > 0.0).to(dtype=dtype)
        avail_mask = torch.cat([torch.ones((batch_size, 1), dtype=dtype, device=device), avail_c, avail_k, avail_k, avail_cg], dim=-1)
        gate_in = torch.cat([torch.log1p(m_c), torch.log1p(m_k), torch.log1p(m_cg), eff_pol, avail_k, avail_cg, z_trans], dim=-1)
        return (2.0 * torch.sigmoid(self.donor_gate_net(gate_in))) * avail_mask * (~is_ctrl_t).to(dtype=dtype).unsqueeze(-1)

    def _forward_batched(self, inp: _BatchedV2Inputs, *, zero_delta_j: bool, apply_evidence_dropout: bool) -> IsoGemmaV2Prediction:
        batch_size, k_total = inp.anchor.shape
        m_sites, n_pairs = int(inp.b_full.shape[2]), int(inp.pair_b.shape[2])
        dtype, device = inp.anchor.dtype, inp.anchor.device

        z_trans = self.trans_proj_2(torch.tanh(self.trans_proj_1(inp.pert_diff)))
        eff_shifts, eff_masses, eff_pol = self._apply_evidence_dropout(
            inp.donor_shifts, inp.donor_masses, inp.pol_cos, apply_dropout=apply_evidence_dropout
        )
        donor_gates = self._compute_donor_gates(eff_masses, eff_pol, z_trans, inp.is_ctrl)
        delta_donor = torch.einsum("bc,bck->bk", donor_gates, eff_shifts)
        kd_scale = (~inp.is_ctrl).to(dtype=dtype) * inp.kd_eff * (0.25 + 1.5 * torch.sigmoid(self.kd_gain * (inp.kd_eff - 0.5) + self.kd_bias))

        if m_sites > 0:
            donor_h = torch.einsum("bmk,bk->bm", inp.pinv_h, delta_donor)
            odd_even = torch.tanh(self.h_odd_proj(inp.delta_e)) * (1.0 + torch.tanh(self.h_even_proj(inp.mean_e)))
            neural_h = torch.sum(odd_even * self.h_trans_proj(z_trans).unsqueeze(1), dim=-1)
            delta_h_tilde = self.config.h_max * torch.tanh((kd_scale.unsqueeze(-1) * (donor_h + neural_h)) / self.config.h_max)
        else:
            delta_h_tilde = torch.zeros((batch_size, 0), dtype=dtype, device=device)

        if n_pairs > 0 and not zero_delta_j:
            donor_j = torch.einsum("bpk,bk->bp", inp.pinv_j, delta_donor)
            b_idx = torch.arange(batch_size, device=device).unsqueeze(1).expand(batch_size, n_pairs)
            u_m = torch.tanh(self.j_odd_proj(inp.delta_e[b_idx, inp.pair_idx[:, :, 0]]))
            u_mp = torch.tanh(self.j_odd_proj(inp.delta_e[b_idx, inp.pair_idx[:, :, 1]]))
            g_pair = 1.0 + torch.tanh(self.j_even_proj(torch.cat([inp.pair_mean_e, torch.log1p(inp.pair_dist).unsqueeze(-1)], dim=-1)))
            neural_j = torch.sum((u_m * u_mp) * g_pair * self.j_trans_proj(z_trans).unsqueeze(1), dim=-1)
            delta_j = self.config.j_max * torch.tanh((kd_scale.unsqueeze(-1) * (donor_j + neural_j)) / self.config.j_max)
        else:
            delta_j = torch.zeros((batch_size, n_pairs), dtype=dtype, device=device)

        donor_iso = torch.einsum("bkj,bj->bk", inp.p_perp, delta_donor)
        gene_even = torch.mean(inp.mean_e, dim=1) if m_sites > 0 else torch.zeros((batch_size, self.config.d_cis), dtype=dtype, device=device)
        iso_in = torch.cat([inp.iso_feat, gene_even.unsqueeze(1).expand(batch_size, k_total, self.config.d_cis)], dim=-1)
        neural_iso_raw = torch.sum(torch.tanh(self.iso_cis_proj(iso_in)) * self.iso_trans_proj(z_trans).unsqueeze(1), dim=-1)
        raw_iso = kd_scale.unsqueeze(-1) * (donor_iso + torch.einsum("bkj,bj->bk", inp.p_perp, neural_iso_raw))
        delta_eta_iso = torch.einsum("bkj,bj->bk", inp.p_perp, self.config.iso_max * torch.tanh(raw_iso / self.config.iso_max))

        delta_eta_total = delta_eta_iso
        if m_sites > 0:
            delta_eta_total = delta_eta_total + torch.einsum("bkm,bm->bk", inp.b_full, delta_h_tilde)
        if n_pairs > 0 and not zero_delta_j:
            delta_eta_total = delta_eta_total + torch.einsum("bkp,bp->bk", inp.pair_b, delta_j)
        bio_logits = inp.anchor + delta_eta_total
        return IsoGemmaV2Prediction(bio_logits, torch.softmax(bio_logits, dim=-1), delta_h_tilde, delta_j, delta_eta_iso, delta_eta_total, donor_gates)

    def forward_sample(
        self, sample: GeneLayerBSample, descriptor: PerturbationDescriptor, donor: DonorRetrievalFeatures, *,
        kd_record: KdEfficacyRecord | None = None, geometry: GeneSplicingGeometry | None = None,
        zero_delta_j: bool = False, apply_evidence_dropout: bool = False,
    ) -> IsoGemmaV2Prediction:
        """Predict swap-equivariant relative splicing shifts for one `GeneLayerBSample`."""
        if not (isinstance(sample, GeneLayerBSample) and isinstance(descriptor, PerturbationDescriptor) and isinstance(donor, DonorRetrievalFeatures)):
            raise TypeError("sample, descriptor, and donor must be GeneLayerBSample, PerturbationDescriptor, and DonorRetrievalFeatures.")
        zero_j, apply_drop = _require_bool(zero_delta_j, "zero_delta_j"), _require_bool(apply_evidence_dropout, "apply_evidence_dropout")
        geom = geometry if geometry is not None else build_gene_splicing_geometry(sample)
        if not isinstance(geom, GeneSplicingGeometry):
            raise TypeError(f"geometry must be GeneSplicingGeometry or None, got {type(geom).__name__}.")
        pert_diff = np.asarray(descriptor.pert_vector, dtype=np.float64) - np.asarray(descriptor.control_pert_vector, dtype=np.float64)
        if geom.delta_e.shape[1] != self.config.d_cis or geom.iso_feat.shape[1] != self.config.d_iso or pert_diff.shape != (self.config.d_trans,):
            raise ValueError("Sample/descriptor feature dimensions mismatch IsoGemmaV2Config.")
        if donor.delta_mu.shape != (geom.k_total,):
            raise ValueError(f"donor shift dim {donor.delta_mu.shape} != geometry.k_total ({geom.k_total},).")
        kd_is_ctrl, kd_eff_val = _extract_kd_fields(kd_record)
        dtype, device = self._param_dtype_device
        def _u(arr: np.ndarray) -> torch.Tensor:
            return _numpy_to_tensor(arr, dtype=dtype, device=device).unsqueeze(0)
        inp = _BatchedV2Inputs(
            _u(sample.anchor_logits), _u(pert_diff),
            _u(np.stack([donor.delta_mu, donor.delta_axis_c, donor.delta_kiso_raw, donor.delta_kiso_signed, donor.delta_cg], axis=0)),
            _u(np.array([donor.axis_c_mass, donor.kiso_mass, donor.cg_mass], dtype=np.float64)), _u(np.array([donor.mean_polarity_cos], dtype=np.float64)),
            torch.tensor([kd_eff_val], dtype=dtype, device=device),
            torch.tensor([bool(sample.is_control or descriptor.is_control or kd_is_ctrl)], dtype=torch.bool, device=device),
            _u(geom.b_full), _u(geom.pair_b), _u(geom.pinv_h), _u(geom.pinv_j), _u(geom.p_perp), _u(geom.delta_e), _u(geom.mean_e), _u(geom.pair_mean_e),
            _u(geom.pair_dist), torch.from_numpy(np.ascontiguousarray(geom.pair_idx, dtype=np.int64)).to(device=device).unsqueeze(0), _u(geom.iso_feat),
        )
        batched = self._forward_batched(inp, zero_delta_j=zero_j, apply_evidence_dropout=apply_drop)
        return IsoGemmaV2Prediction(
            batched.biological_logits.squeeze(0), batched.pi_biological.squeeze(0), batched.delta_h_tilde.squeeze(0),
            batched.delta_j.squeeze(0), batched.delta_eta_iso.squeeze(0), batched.delta_eta_total.squeeze(0), batched.donor_gates.squeeze(0),
        )

    def predict_dataset(
        self, dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor],
        donors: Mapping[tuple[str, str], DonorRetrievalFeatures], *,
        kd_records: Mapping[str, KdEfficacyRecord] | None = None, model_name: str = "IsoGemmaCisTransV2", zero_delta_j: bool = False,
    ) -> dict[tuple[str, str], BaselinePrediction]:
        """Run biological inference (`include_nuisance=False`) in `CPU float64` across `dataset`."""
        if not isinstance(dataset, Stage2Dataset) or not isinstance(descriptors, Mapping) or not isinstance(donors, Mapping):
            raise TypeError("dataset must be Stage2Dataset, descriptors and donors must be Mappings.")
        mname, zero_j = _require_non_empty_str(model_name, "model_name"), _require_bool(zero_delta_j, "zero_delta_j")

        cur_dtype, cur_device = self._param_dtype_device
        is_cpu_f64 = cur_device.type == "cpu" and cur_dtype == torch.float64
        eval_model, was_training = (self, self.training) if is_cpu_f64 else (copy.deepcopy(self).to(device="cpu", dtype=torch.float64), False)
        eval_model.eval()
        geom_cache: dict[tuple[object, ...], GeneSplicingGeometry] = {}
        results: dict[tuple[str, str], BaselinePrediction] = {}
        try:
            with torch.no_grad():
                for sample in dataset.samples:
                    key = (sample.sample_id, sample.gene_id)
                    if sample.sample_id not in descriptors or key not in donors:
                        raise KeyError(f"Missing descriptor or donor for {key!r}.")
                    geom = _get_cached_geometry(geom_cache, sample)
                    kd_rec = kd_records.get(sample.sample_id) if kd_records is not None else None
                    pred = eval_model.forward_sample(sample, descriptors[sample.sample_id], donors[key], kd_record=kd_rec, geometry=geom, zero_delta_j=zero_j)
                    bio_logits = pred.biological_logits.detach().cpu().to(dtype=torch.float64).numpy().copy()
                    results[key] = BaselinePrediction(
                        sample.sample_id, sample.gene_id, mname, bio_logits, _softmax_f64(bio_logits),
                        pred.delta_h_tilde.detach().cpu().to(dtype=torch.float64).numpy().copy(),
                        pred.delta_j.detach().cpu().to(dtype=torch.float64).numpy().copy(),
                    )
        finally:
            if eval_model is self:
                self.train(was_training)
        return results


# Swap Equivariance Audit (`< 1e-12` CPU float64)


def _v2_pred_is_finite(pred: IsoGemmaV2Prediction) -> bool:
    tensors = (pred.biological_logits, pred.pi_biological, pred.delta_h_tilde, pred.delta_j, pred.delta_eta_iso, pred.delta_eta_total, pred.donor_gates)
    return all(bool(torch.isfinite(t).all().item()) for t in tensors)


def _compare_v2_predictions(
    base_pred: IsoGemmaV2Prediction, test_pred: IsoGemmaV2Prediction, swap_sites: frozenset[int], active_pairs: tuple[tuple[int, int], ...]
) -> tuple[float, float, float, float]:
    if not (_v2_pred_is_finite(base_pred) and _v2_pred_is_finite(test_pred)):
        return float("nan"), float("nan"), float("nan"), float("nan")
    err_h = 0.0
    if base_pred.delta_h_tilde.numel() > 0:
        expected_h = base_pred.delta_h_tilde.clone()
        for m in swap_sites:
            expected_h[m] = -expected_h[m]
        err_h = float(torch.max(torch.abs(test_pred.delta_h_tilde - expected_h)).item())
    err_j = 0.0
    if active_pairs:
        signs = torch.tensor([(-1.0 if a in swap_sites else 1.0) * (-1.0 if b in swap_sites else 1.0) for a, b in active_pairs], dtype=torch.float64)
        err_j = float(torch.max(torch.abs(test_pred.delta_j - base_pred.delta_j * signs)).item())
    err_iso = float(torch.max(torch.abs(test_pred.delta_eta_iso - base_pred.delta_eta_iso)).item())
    err_pi = max(
        float(torch.max(torch.abs(test_pred.pi_biological - base_pred.pi_biological)).item()),
        float(torch.max(torch.abs(test_pred.biological_logits - base_pred.biological_logits)).item()),
    )
    return err_h, err_j, err_iso, err_pi


def _select_audit_samples(samples: Sequence[GeneLayerBSample], max_genes: int) -> list[GeneLayerBSample]:
    ranked = sorted(samples, key=lambda s: (1 if s.is_control else 0, -len(s.active_pairs), -int(np.asarray(s.b_tilde).shape[1]), s.gene_id, s.sample_id))
    selected, seen = [], set()
    for sample in ranked:
        if sample.gene_id not in seen:
            seen.add(sample.gene_id)
            selected.append(sample)
            if len(selected) >= max_genes:
                break
    return selected if selected else list(ranked[:max_genes])


def _audit_single_sample(
    model_f64: IsoGemmaCisTransV2, sample: GeneLayerBSample, desc: PerturbationDescriptor, donor: DonorRetrievalFeatures, kd_rec: KdEfficacyRecord | None
) -> tuple[list[float], int, int]:
    m_sites, n_pairs = int(np.asarray(sample.b_tilde).shape[1]), len(sample.active_pairs)
    base_pred = model_f64.forward_sample(sample, desc, donor, kd_record=kd_rec, apply_evidence_dropout=False)
    if not _v2_pred_is_finite(base_pred):
        return [float("nan")] * 4, m_sites, n_pairs
    swap_sets = [frozenset({m}) for m in range(m_sites)]
    if m_sites >= 2:
        swap_sets.append(frozenset(range(m_sites)))
    if m_sites >= 3:
        swap_sets.append(frozenset(m for m in range(m_sites) if m % 2 == 0))
    errs = [0.0, 0.0, 0.0, 0.0]
    for swap_set in swap_sets:
        swapped = model_f64.forward_sample(_swap_sample_sites(sample, swap_set), desc, donor, kd_record=kd_rec, apply_evidence_dropout=False)
        errs = [_nan_propagating_max(p, v) for p, v in zip(errs, _compare_v2_predictions(base_pred, swapped, swap_set, sample.active_pairs), strict=True)]
    if n_pairs > 0:
        rev_geom = build_gene_splicing_geometry(sample, active_pairs_override=tuple((mp, m) for m, mp in sample.active_pairs))
        rev_pred = model_f64.forward_sample(sample, desc, donor, kd_record=kd_rec, geometry=rev_geom, apply_evidence_dropout=False)
        errs = [_nan_propagating_max(p, v) for p, v in zip(errs, _compare_v2_predictions(base_pred, rev_pred, frozenset(), sample.active_pairs), strict=True)]
    return errs, m_sites, n_pairs


def audit_v2_swap_equivariance(
    model: IsoGemmaCisTransV2, samples: Sequence[GeneLayerBSample], descriptors: Mapping[str, PerturbationDescriptor],
    donors: Mapping[tuple[str, str], DonorRetrievalFeatures], *,
    kd_records: Mapping[str, KdEfficacyRecord] | None = None, tol: float = V2_SWAP_TOL, max_genes: int = 32,
) -> SwapEquivarianceReport:
    """Verify `< tol` (`1e-12`) `CPU float64` `0 <-> 1` site-swap and pair-reversal equivariance."""
    if not isinstance(model, IsoGemmaCisTransV2):
        raise TypeError(f"model must be IsoGemmaCisTransV2, got {type(model).__name__}.")
    if len(samples) == 0:
        raise ValueError("samples must not be empty.")
    tol_val = _require_finite_float(tol, "tol", min_value=0.0, min_exclusive=True)
    selected = _select_audit_samples(samples, _require_int(max_genes, "max_genes", min_value=1))

    model_f64 = copy.deepcopy(model).to(device="cpu", dtype=torch.float64)
    model_f64.eval()
    errs, n_sites_tested, n_pairs_tested = [0.0, 0.0, 0.0, 0.0], 0, 0
    with torch.no_grad():
        for sample in selected:
            key = (sample.sample_id, sample.gene_id)
            if sample.sample_id not in descriptors or key not in donors:
                raise KeyError(f"Missing descriptor or donor for {key!r}.")
            kd_rec = kd_records.get(sample.sample_id) if kd_records is not None else None
            s_errs, m_s, n_p = _audit_single_sample(model_f64, sample, descriptors[sample.sample_id], donors[key], kd_rec)
            errs = [_nan_propagating_max(prev, val) for prev, val in zip(errs, s_errs, strict=True)]
            n_sites_tested += m_s
            n_pairs_tested += n_p

    max_overall = errs[0]
    for err in errs[1:]:
        max_overall = _nan_propagating_max(max_overall, err)
    return SwapEquivarianceReport(
        passed=bool(math.isfinite(max_overall) and max_overall < tol_val),
        max_h_tilde_err=float(errs[0]), max_j_err=float(errs[1]), max_unk_err=float(errs[2]), max_pi_err=float(errs[3]),
        max_overall_err=float(max_overall), tolerance=float(tol_val), n_sites_tested=n_sites_tested, n_pairs_tested=n_pairs_tested,
    )


# Weights-Only SHA-256 Checkpointing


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

    def __post_init__(self) -> None:
        sha = _require_non_empty_str(self.state_sha256, "state_sha256").strip().lower()
        if _SHA256_RE.match(sha) is None:
            raise ValueError(f"state_sha256 must be a 64-char hex SHA-256 digest, got {sha!r}.")
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"metadata must be a Mapping, got {type(self.metadata).__name__}.")
        _set_attrs(
            self, schema_version=_require_int(self.schema_version, "schema_version", min_value=1),
            model_name=_require_non_empty_str(self.model_name, "model_name"),
            config_json=_require_non_empty_str(self.config_json, "config_json"),
            state_sha256=sha, retriever_sha256=_req_str_any(self.retriever_sha256, "retriever_sha256"),
            vocab_sha256=_req_str_any(self.vocab_sha256, "vocab_sha256"),
            zero_delta_j=_require_bool(self.zero_delta_j, "zero_delta_j"), metadata=MappingProxyType(dict(self.metadata)),
        )


def _write_tmp_bytes(target: Path, payload: bytes) -> Path:
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=target.parent, prefix=f".{target.name}.", suffix=".tmp", delete=False) as fh:
            tmp = Path(fh.name)
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        return tmp
    except BaseException:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
        raise


def _atomic_write_pair(pt_file: Path, pt_bytes: bytes, sidecar_file: Path, json_bytes: bytes) -> None:
    pt_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt, tmp_json = None, None
    try:
        tmp_pt, tmp_json = _write_tmp_bytes(pt_file, pt_bytes), _write_tmp_bytes(sidecar_file, json_bytes)
        os.replace(tmp_pt, pt_file)
        tmp_pt = None
        os.replace(tmp_json, sidecar_file)
        tmp_json = None
    finally:
        for leftover in (tmp_pt, tmp_json):
            if leftover is not None:
                leftover.unlink(missing_ok=True)


def save_stage2d_checkpoint(
    path: str | Path, model: IsoGemmaCisTransV2, *,
    retriever_sha256: str = "", vocab_sha256: str = "", zero_delta_j: bool = False, metadata: Mapping[str, object] | None = None,
) -> Stage2DCheckpointManifest:
    """Atomically save `IsoGemmaCisTransV2` state dict (`weights_only=True`) and SHA-256 manifest."""
    if not isinstance(model, IsoGemmaCisTransV2):
        raise TypeError(f"model must be IsoGemmaCisTransV2, got {type(model).__name__}.")
    ret_sha, voc_sha = _req_str_any(retriever_sha256, "retriever_sha256"), _req_str_any(vocab_sha256, "vocab_sha256")
    zero_j = _require_bool(zero_delta_j, "zero_delta_j")
    meta_dict = _sanitize_json_value(dict(metadata) if metadata is not None else {})
    assert isinstance(meta_dict, dict)
    config_json = json.dumps(_sanitize_json_value(dataclasses.asdict(model.config)), sort_keys=True, separators=(",", ":"), allow_nan=False)
    buf = io.BytesIO()
    torch.save({str(k): v.detach().to(device="cpu", dtype=v.dtype).clone() for k, v in model.state_dict().items()}, buf)
    pt_bytes = buf.getvalue()
    manifest = Stage2DCheckpointManifest(
        STAGE2D_CHECKPOINT_SCHEMA_VERSION, "IsoGemmaCisTransV2", config_json,
        hashlib.sha256(pt_bytes).hexdigest(), ret_sha, voc_sha, zero_j, meta_dict,
    )
    payload = {f.name: (dict(getattr(manifest, f.name)) if f.name == "metadata" else getattr(manifest, f.name)) for f in dataclasses.fields(manifest)}
    pt_file = Path(path)
    _atomic_write_pair(pt_file, pt_bytes, Path(f"{pt_file}.json"), (json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8"))
    return manifest


def _verify_stage2d_manifest(pt_file: Path, sidecar_file: Path, actual_sha: str) -> tuple[Stage2DCheckpointManifest, IsoGemmaV2Config]:
    try:
        raw = json.loads(sidecar_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in checkpoint manifest {sidecar_file}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Checkpoint manifest {sidecar_file} must be a JSON object.")
    schema_ver = _require_int(raw.get("schema_version"), "schema_version", min_value=1)
    if schema_ver != STAGE2D_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {schema_ver}; expected {STAGE2D_CHECKPOINT_SCHEMA_VERSION}.")
    manifest_sha = _require_non_empty_str(raw.get("state_sha256"), "state_sha256").strip().lower()
    if _SHA256_RE.match(manifest_sha) is None or not hmac.compare_digest(actual_sha, manifest_sha):
        raise ValueError(f"SHA-256 mismatch for {pt_file}: manifest expects {manifest_sha}, actual is {actual_sha}.")
    config_json = _require_non_empty_str(raw.get("config_json"), "config_json")
    try:
        cfg_raw = json.loads(config_json)
        cfg = IsoGemmaV2Config(**cfg_raw) if isinstance(cfg_raw, dict) else None
    except (json.JSONDecodeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid IsoGemmaV2Config in {sidecar_file}: {exc}") from exc
    if cfg is None:
        raise ValueError(f"config_json in {sidecar_file} must decode to a JSON object.")
    manifest = Stage2DCheckpointManifest(
        schema_version=schema_ver, model_name=_require_non_empty_str(raw.get("model_name"), "model_name"), config_json=config_json,
        state_sha256=actual_sha, retriever_sha256=_req_str_any(raw.get("retriever_sha256", ""), "retriever_sha256"),
        vocab_sha256=_req_str_any(raw.get("vocab_sha256", ""), "vocab_sha256"),
        zero_delta_j=_require_bool(raw.get("zero_delta_j", False), "zero_delta_j"), metadata=raw.get("metadata", {}),
    )
    return manifest, cfg


def _load_stage2d_weights(pt_file: Path, pt_bytes: bytes) -> tuple[dict[str, torch.Tensor], torch.dtype]:
    try:
        state = torch.load(io.BytesIO(pt_bytes), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise ValueError(f"Failed to load weights_only=True Stage 2-D checkpoint {pt_file}: {exc}") from exc
    if not isinstance(state, Mapping) or not all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError(f"Stage 2-D checkpoint {pt_file} must store a plain dict[str, torch.Tensor].")
    return dict(state), next((t.dtype for t in state.values() if t.is_floating_point()), torch.float32)


def load_stage2d_checkpoint(path: str | Path, *, map_location: str = "cpu") -> tuple[IsoGemmaCisTransV2, Stage2DCheckpointManifest]:
    """Load and SHA-256-verify a `Stage 2-D` checkpoint strictly with `weights_only=True`."""
    pt_file, sidecar_file = Path(path), Path(f"{Path(path)}.json")
    if not pt_file.is_file() or not sidecar_file.is_file():
        raise FileNotFoundError(f"Stage 2-D checkpoint or sidecar manifest missing: {pt_file}")
    pt_bytes = pt_file.read_bytes()
    manifest, cfg = _verify_stage2d_manifest(pt_file, sidecar_file, hashlib.sha256(pt_bytes).hexdigest())
    state, ckpt_dtype = _load_stage2d_weights(pt_file, pt_bytes)
    model = IsoGemmaCisTransV2(cfg, dtype=ckpt_dtype)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Stage 2-D state_dict mismatch for {pt_file}: {exc}") from exc
    target_device = torch.device(map_location)
    if target_device.type != "cpu":
        model = model.to(device=target_device, dtype=(torch.float32 if target_device.type == "mps" and ckpt_dtype == torch.float64 else ckpt_dtype))
    return model, manifest


# Stage 2-D Vectorized Trainer (`JSD + KL + L2(Delta J) + Masked Delta J`)


@dataclass(frozen=True)
class Stage2DTrainConfig:
    """Training hyperparameters for `Stage2DTrainer` (`M14.6`)."""

    epochs: int = 30
    batch_size: int = 64
    learning_rate: float = 3e-3
    weight_decay: float = 1e-4
    jsd_weight: float = 1.0
    kl_weight: float = 0.25
    delta_j_l2_weight: float = 1e-2
    delta_j_supervision_weight: float = 0.1
    max_grad_norm: float = 5.0
    early_stop_patience: int = 8
    zero_delta_j: bool = False
    device: str = "auto"
    dtype: Literal["float32", "float64", "bfloat16"] = "float32"
    seed: int = 0
    verify_swap_after_train: bool = True
    swap_tol: float = V2_SWAP_TOL
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        if _require_bool(self.allow_training_on_eval_only_outputs, "allow_training_on_eval_only_outputs"):
            raise ValueError("allow_training_on_eval_only_outputs=True is strictly forbidden under D037/D038.")
        jsd_w, kl_w = _require_finite_float(self.jsd_weight, "jsd_weight", min_value=0.0), _require_finite_float(self.kl_weight, "kl_weight", min_value=0.0)
        if jsd_w + kl_w <= 0.0:
            raise ValueError("jsd_weight + kl_weight must be strictly positive.")
        if self.dtype not in _VALID_TRAIN_DTYPES:
            raise ValueError(f"dtype must be one of {sorted(_VALID_TRAIN_DTYPES)}, got {self.dtype!r}.")
        _set_attrs(
            self, epochs=_require_int(self.epochs, "epochs", min_value=1), batch_size=_require_int(self.batch_size, "batch_size", min_value=1),
            learning_rate=_require_finite_float(self.learning_rate, "learning_rate", min_value=0.0, min_exclusive=True),
            weight_decay=_require_finite_float(self.weight_decay, "weight_decay", min_value=0.0), jsd_weight=jsd_w, kl_weight=kl_w,
            delta_j_l2_weight=_require_finite_float(self.delta_j_l2_weight, "delta_j_l2_weight", min_value=0.0),
            delta_j_supervision_weight=_require_finite_float(self.delta_j_supervision_weight, "delta_j_supervision_weight", min_value=0.0),
            max_grad_norm=_require_finite_float(self.max_grad_norm, "max_grad_norm", min_value=0.0, min_exclusive=True),
            early_stop_patience=_require_int(self.early_stop_patience, "early_stop_patience", min_value=1),
            zero_delta_j=_require_bool(self.zero_delta_j, "zero_delta_j"), device=_require_non_empty_str(self.device, "device"),
            seed=_require_int(self.seed, "seed"), verify_swap_after_train=_require_bool(self.verify_swap_after_train, "verify_swap_after_train"),
            swap_tol=_require_finite_float(self.swap_tol, "swap_tol", min_value=0.0, min_exclusive=True), allow_training_on_eval_only_outputs=False,
        )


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
class Stage2DRunReport:
    """Auditable training summary emitted by `Stage2DTrainer.fit`."""

    run_id: str
    best_epoch: int
    best_val_contrast_jsd: float
    epoch_history: tuple[Stage2DEpochMetrics, ...]
    swap_audit: SwapEquivarianceReport | None
    checkpoint_path: str | None
    checkpoint_sha256: str | None


@dataclass(frozen=True)
class _PreparedItem:
    shape_key: tuple[int, int, int]
    anchor: np.ndarray
    pert_diff: np.ndarray
    donor_shifts: np.ndarray
    donor_masses: np.ndarray
    pol_cos: np.ndarray
    kd_eff: float
    is_ctrl: bool
    geom: GeneSplicingGeometry
    target_pi: np.ndarray
    weight: float
    anchor_jsd: float
    target_dj: np.ndarray
    dj_mask: np.ndarray


def _compute_masked_empirical_delta_j(
    sample: GeneLayerBSample, target_pi: np.ndarray, ctrl_pi: np.ndarray, geom: GeneSplicingGeometry
) -> tuple[np.ndarray, np.ndarray]:
    n_pairs = geom.n_pairs
    target_dj, dj_mask = np.zeros((n_pairs,), dtype=np.float64), np.zeros((n_pairs,), dtype=np.float64)
    if n_pairs == 0 or sample.is_control:
        return target_dj, dj_mask
    assay_w = _LONG_READ_DJ_WEIGHT if sample.platform in _LONG_READ_PLATFORMS else _SHORT_READ_DJ_WEIGHT
    pi_t, pi_c, b_tilde = target_pi[: geom.k_known], ctrl_pi[: geom.k_known], geom.b_full[: geom.k_known, :]
    for p_i in range(n_pairs):
        m_i, mp_i = int(geom.pair_idx[p_i, 0]), int(geom.pair_idx[p_i, 1])
        bm, bmp = b_tilde[:, m_i], b_tilde[:, mp_i]
        masks = ((bm < 0) & (bmp < 0), (bm < 0) & (bmp > 0), (bm > 0) & (bmp < 0), (bm > 0) & (bmp > 0))
        if not all(bool(np.any(mk)) for mk in masks):
            continue
        if min(float(np.sum(pi_t[mk])) for mk in masks) <= _CORNER_MIN_PROB or min(float(np.sum(pi_c[mk])) for mk in masks) <= _CORNER_MIN_PROB:
            continue
        lor_t, lor_c = _pairwise_log_odds(pi_t, b_tilde, m_i, mp_i), _pairwise_log_odds(pi_c, b_tilde, m_i, mp_i)
        if lor_t is not None and lor_c is not None and math.isfinite(lor_t - lor_c):
            target_dj[p_i], dj_mask[p_i] = float(np.clip(lor_t - lor_c, -6.0, 6.0)), assay_w
    return target_dj, dj_mask


def _prepare_dataset_items(
    dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor], donors: Mapping[tuple[str, str], DonorRetrievalFeatures],
    *, kd_records: Mapping[str, KdEfficacyRecord] | None, emp_pi_map: Mapping[tuple[str, str], np.ndarray] | None, model_cfg: IsoGemmaV2Config,
) -> list[_PreparedItem]:
    ctrl_pi_by_key: dict[tuple[str, str], np.ndarray] = {}
    pair_w_by_key: dict[tuple[str, str], float] = {}
    pair_ctrl_ok: dict[tuple[str, str], bool] = {}
    for pair in dataset.contrast_pairs:
        t_key = (pair.treated.sample_id, pair.treated.gene_id)
        pair_w_by_key[t_key] = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
        ctrl_ok = _has_emp_pi_or_reads(pair.control, emp_pi_map)
        pair_ctrl_ok[t_key] = ctrl_ok
        if ctrl_ok:
            ctrl_pi_by_key[t_key] = _resolve_sample_emp_pi(pair.control, emp_pi_map)

    candidates = [pair.treated for pair in dataset.contrast_pairs] if dataset.contrast_pairs else (
        [s for s in dataset.samples if not s.is_control] or list(dataset.samples)
    )
    geom_cache: dict[tuple[object, ...], GeneSplicingGeometry] = {}
    items: list[_PreparedItem] = []
    for sample in candidates:
        key = (sample.sample_id, sample.gene_id)
        w = pair_w_by_key.get(key, float(sample.identifiability_weight))
        if w <= 0.0 or not pair_ctrl_ok.get(key, True) or not _has_emp_pi_or_reads(sample, emp_pi_map):
            continue
        if sample.sample_id not in descriptors or key not in donors:
            raise KeyError(f"Missing descriptor or donor for {key!r}.")

        desc, donor = descriptors[sample.sample_id], donors[key]
        kd_is_ctrl, kd_eff_val = _extract_kd_fields(kd_records.get(sample.sample_id) if kd_records is not None else None)
        geom = _get_cached_geometry(geom_cache, sample)
        pert_diff = np.asarray(desc.pert_vector, dtype=np.float64) - np.asarray(desc.control_pert_vector, dtype=np.float64)
        if geom.delta_e.shape[1] != model_cfg.d_cis or geom.iso_feat.shape[1] != model_cfg.d_iso or pert_diff.shape != (model_cfg.d_trans,):
            raise ValueError(f"Sample {key!r} feature dims mismatch model config.")

        target_pi, anchor = _resolve_sample_emp_pi(sample, emp_pi_map), np.asarray(sample.anchor_logits, dtype=np.float64)
        anchor_pi = _softmax_f64(anchor)
        target_dj, dj_mask = _compute_masked_empirical_delta_j(sample, target_pi, ctrl_pi_by_key.get(key, anchor_pi), geom)
        d_shifts = np.stack([donor.delta_mu, donor.delta_axis_c, donor.delta_kiso_raw, donor.delta_kiso_signed, donor.delta_cg], axis=0)
        d_masses = np.array([donor.axis_c_mass, donor.kiso_mass, donor.cg_mass], dtype=np.float64)
        items.append(_PreparedItem(
            (geom.k_total, geom.m_sites, geom.n_pairs), anchor, pert_diff, d_shifts, d_masses,
            np.array([donor.mean_polarity_cos], dtype=np.float64), kd_eff_val,
            bool(sample.is_control or desc.is_control or kd_is_ctrl), geom, target_pi,
            float(w), float(_jensen_shannon_divergence(anchor_pi, target_pi)), target_dj, dj_mask,
        ))
    return items


def _collate_bucket_inputs(bucket_items: Sequence[_PreparedItem], *, device: torch.device, dtype: torch.dtype) -> _BatchedV2Inputs:
    def _t(arrs: Sequence[np.ndarray]) -> torch.Tensor:
        return _numpy_to_tensor(np.stack(arrs, axis=0), dtype=dtype, device=device)

    p_idx = torch.from_numpy(np.ascontiguousarray(np.stack([it.geom.pair_idx for it in bucket_items], axis=0), dtype=np.int64)).to(device=device)
    return _BatchedV2Inputs(
        _t([i.anchor for i in bucket_items]), _t([i.pert_diff for i in bucket_items]), _t([i.donor_shifts for i in bucket_items]),
        _t([i.donor_masses for i in bucket_items]), _t([i.pol_cos for i in bucket_items]),
        torch.tensor([i.kd_eff for i in bucket_items], dtype=dtype, device=device),
        torch.tensor([i.is_ctrl for i in bucket_items], dtype=torch.bool, device=device),
        _t([i.geom.b_full for i in bucket_items]), _t([i.geom.pair_b for i in bucket_items]), _t([i.geom.pinv_h for i in bucket_items]),
        _t([i.geom.pinv_j for i in bucket_items]), _t([i.geom.p_perp for i in bucket_items]), _t([i.geom.delta_e for i in bucket_items]),
        _t([i.geom.mean_e for i in bucket_items]), _t([i.geom.pair_mean_e for i in bucket_items]), _t([i.geom.pair_dist for i in bucket_items]),
        p_idx, _t([i.geom.iso_feat for i in bucket_items]),
    )


def _compute_bucket_loss(
    model: IsoGemmaCisTransV2, bucket_items: Sequence[_PreparedItem], *,
    config: Stage2DTrainConfig, device: torch.device, dtype: torch.dtype, apply_evidence_dropout: bool,
) -> tuple[torch.Tensor, float, float, float]:
    loss_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    eps = 1e-12 if loss_dtype == torch.float64 else 1e-7
    inp = _collate_bucket_inputs(bucket_items, device=device, dtype=dtype)
    pred = model._forward_batched(inp, zero_delta_j=config.zero_delta_j, apply_evidence_dropout=apply_evidence_dropout)

    log_p = F.log_softmax(pred.biological_logits.to(dtype=loss_dtype), dim=-1)
    p = torch.exp(log_p)
    q = torch.clamp(_numpy_to_tensor(np.stack([it.target_pi for it in bucket_items], axis=0), dtype=loss_dtype, device=device), min=0.0)
    q = q / torch.clamp(q.sum(dim=-1, keepdim=True), min=eps)
    q_safe = torch.clamp(q, min=eps)
    log_m = torch.log(torch.clamp(0.5 * (p + q), min=eps))

    kl_per = torch.sum(torch.where(q > 0.0, q * (torch.log(q_safe) - log_p), torch.zeros_like(q)), dim=-1)
    kl_pm = torch.sum(p * (log_p - log_m), dim=-1)
    kl_qm = torch.sum(torch.where(q > 0.0, q * (torch.log(q_safe) - log_m), torch.zeros_like(q)), dim=-1)
    jsd_per = torch.clamp(0.5 * (kl_pm + kl_qm), min=0.0)
    per_sample = config.jsd_weight * jsd_per + config.kl_weight * kl_per

    if bucket_items[0].geom.n_pairs > 0 and not config.zero_delta_j:
        dj_f = pred.delta_j.to(dtype=loss_dtype)
        if config.delta_j_l2_weight > 0.0:
            per_sample = per_sample + config.delta_j_l2_weight * torch.mean(dj_f * dj_f, dim=-1)
        if config.delta_j_supervision_weight > 0.0:
            t_dj = _numpy_to_tensor(np.stack([it.target_dj for it in bucket_items], axis=0), dtype=loss_dtype, device=device)
            dj_m = _numpy_to_tensor(np.stack([it.dj_mask for it in bucket_items], axis=0), dtype=loss_dtype, device=device)
            m_sum = torch.sum(dj_m, dim=-1)
            active_cnt = torch.sum((dj_m > 0.0).to(dtype=loss_dtype), dim=-1).clamp(min=1.0)
            dj_sq = torch.sum(dj_m * ((dj_f - t_dj) ** 2), dim=-1) / active_cnt
            per_sample = per_sample + config.delta_j_supervision_weight * torch.where(m_sum > 0.0, dj_sq, torch.zeros_like(dj_sq))

    w_t = torch.tensor([it.weight for it in bucket_items], dtype=loss_dtype, device=device)
    return (
        torch.sum(w_t * per_sample), float(sum(it.weight for it in bucket_items)),
        float(torch.sum(w_t * jsd_per.detach()).item()), float(sum(it.weight * it.anchor_jsd for it in bucket_items)),
    )


def _compute_cosine_lr(epoch_idx: int, total_epochs: int, base_lr: float) -> float:
    if total_epochs <= 1:
        return base_lr
    progress = min(1.0, max(0.0, float(epoch_idx) / float(total_epochs - 1)))
    return base_lr * (_MIN_LR_RATIO + (1.0 - _MIN_LR_RATIO) * 0.5 * (1.0 + math.cos(math.pi * progress)))


def _run_train_epoch(
    model: IsoGemmaCisTransV2, train_items: Sequence[_PreparedItem], optimizer: torch.optim.Optimizer, rng: np.random.Generator,
    *, cfg: Stage2DTrainConfig, device: torch.device, dtype: torch.dtype,
) -> float:
    model.train()
    perm, loss_dtype, loss_num, w_den = rng.permutation(len(train_items)), (torch.float64 if dtype == torch.float64 else torch.float32), 0.0, 0.0
    for start in range(0, len(train_items), cfg.batch_size):
        by_shape: dict[tuple[int, int, int], list[_PreparedItem]] = defaultdict(list)
        for idx in perm[start : start + cfg.batch_size]:
            by_shape[train_items[int(idx)].shape_key].append(train_items[int(idx)])
        optimizer.zero_grad(set_to_none=True)
        batch_loss_sum, batch_w_sum = torch.zeros((), dtype=loss_dtype, device=device), 0.0
        for bucket in by_shape.values():
            b_loss, b_w, _, _ = _compute_bucket_loss(model, bucket, config=cfg, device=device, dtype=dtype, apply_evidence_dropout=True)
            batch_loss_sum, batch_w_sum = batch_loss_sum + b_loss, batch_w_sum + b_w
        if batch_w_sum > 0.0:
            (batch_loss_sum / batch_w_sum).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.max_grad_norm)
            optimizer.step()
            loss_num, w_den = loss_num + float(batch_loss_sum.detach().item()), w_den + batch_w_sum
    return loss_num / w_den if w_den > 0.0 else 0.0


def _eval_val_epoch(
    model: IsoGemmaCisTransV2, val_buckets: Mapping[tuple[int, int, int], Sequence[_PreparedItem]],
    *, cfg: Stage2DTrainConfig, device: torch.device, dtype: torch.dtype,
) -> tuple[float, float, float]:
    model.eval()
    v_loss, v_jsd, v_ajsd, v_w = 0.0, 0.0, 0.0, 0.0
    with torch.no_grad():
        for bucket in val_buckets.values():
            for start in range(0, len(bucket), cfg.batch_size):
                vl, vw, vj, va = _compute_bucket_loss(
                    model, bucket[start : start + cfg.batch_size], config=cfg, device=device, dtype=dtype, apply_evidence_dropout=False
                )
                v_loss, v_jsd, v_ajsd, v_w = v_loss + float(vl.detach().item()), v_jsd + vj, v_ajsd + va, v_w + vw
    if v_w <= 0.0:
        return 0.0, 0.0, 0.0
    mean_jsd, mean_ajsd = v_jsd / v_w, v_ajsd / v_w
    return v_loss / v_w, mean_jsd, ((1.0 - mean_jsd / mean_ajsd) if mean_ajsd > _DEGEN_NORM_TOL else 0.0)


class Stage2DTrainer:
    """Trains `IsoGemmaCisTransV2` (and matched `J = 0` ablation) with Evidence Dropout and `val` early stopping."""

    config: Stage2DTrainConfig

    def __init__(self, config: Stage2DTrainConfig | None = None) -> None:
        cfg = Stage2DTrainConfig() if config is None else config
        if not isinstance(cfg, Stage2DTrainConfig):
            raise TypeError(f"config must be Stage2DTrainConfig or None, got {type(cfg).__name__}.")
        self.config = cfg

    def _finalize_fit(
        self, model: IsoGemmaCisTransV2, val_dataset: Stage2Dataset, val_descriptors: Mapping[str, PerturbationDescriptor],
        val_donors: Mapping[tuple[str, str], DonorRetrievalFeatures], val_kd_records: Mapping[str, KdEfficacyRecord] | None,
        *, clean_run_id: str, best_epoch: int, best_val_jsd: float, history: list[Stage2DEpochMetrics],
        checkpoint_path: str | Path | None, retriever_sha256: str, vocab_sha256: str,
    ) -> Stage2DRunReport:
        cfg = self.config
        swap_audit = (
            audit_v2_swap_equivariance(model, val_dataset.samples, val_descriptors, val_donors, kd_records=val_kd_records, tol=cfg.swap_tol)
            if cfg.verify_swap_after_train else None
        )
        ckpt_path_str, ckpt_sha = None, None
        if checkpoint_path is not None:
            meta = {"run_id": clean_run_id, "best_epoch": best_epoch, "best_val_contrast_jsd": best_val_jsd if math.isfinite(best_val_jsd) else 0.0}
            manifest = save_stage2d_checkpoint(
                checkpoint_path, model, retriever_sha256=retriever_sha256, vocab_sha256=vocab_sha256, zero_delta_j=cfg.zero_delta_j, metadata=meta
            )
            ckpt_path_str, ckpt_sha = str(checkpoint_path), manifest.state_sha256
        best_jsd_out = best_val_jsd if math.isfinite(best_val_jsd) else float("nan")
        return Stage2DRunReport(clean_run_id, best_epoch, best_jsd_out, tuple(history), swap_audit, ckpt_path_str, ckpt_sha)

    def fit(
        self, model: IsoGemmaCisTransV2, train_dataset: Stage2Dataset, val_dataset: Stage2Dataset,
        train_descriptors: Mapping[str, PerturbationDescriptor], val_descriptors: Mapping[str, PerturbationDescriptor],
        train_donors: Mapping[tuple[str, str], DonorRetrievalFeatures], val_donors: Mapping[tuple[str, str], DonorRetrievalFeatures], *,
        train_kd_records: Mapping[str, KdEfficacyRecord] | None = None, val_kd_records: Mapping[str, KdEfficacyRecord] | None = None,
        train_emp_pi: Mapping[tuple[str, str], np.ndarray] | None = None, val_emp_pi: Mapping[tuple[str, str], np.ndarray] | None = None,
        checkpoint_path: str | Path | None = None, retriever_sha256: str = "", vocab_sha256: str = "", run_id: str = "stage2d_run",
    ) -> Stage2DRunReport:
        """Train `model` strictly on `train_dataset`, early-stop on `val_dataset`, and verify swap equivariance."""
        if not isinstance(model, IsoGemmaCisTransV2):
            raise TypeError(f"model must be IsoGemmaCisTransV2, got {type(model).__name__}.")
        if not isinstance(train_dataset, Stage2Dataset) or not train_dataset or not isinstance(val_dataset, Stage2Dataset) or not val_dataset:
            raise ValueError("train_dataset and val_dataset must be non-empty Stage2Dataset instances.")
        clean_run_id, cfg = _require_non_empty_str(run_id, "run_id"), self.config
        device, dtype, _ = _resolve_device_and_dtype(cfg.device, cfg.dtype)
        model.to(device=device, dtype=dtype)
        train_items = _prepare_dataset_items(
            train_dataset, train_descriptors, train_donors, kd_records=train_kd_records, emp_pi_map=train_emp_pi, model_cfg=model.config
        )
        val_items = _prepare_dataset_items(
            val_dataset, val_descriptors, val_donors, kd_records=val_kd_records, emp_pi_map=val_emp_pi, model_cfg=model.config
        )
        if not train_items or not val_items:
            raise ValueError("train_dataset and val_dataset must contain identifiable items with reads.")
        val_buckets: dict[tuple[int, int, int], list[_PreparedItem]] = defaultdict(list)
        for item in val_items:
            val_buckets[item.shape_key].append(item)

        optimizer, rng = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay), np.random.default_rng(cfg.seed)
        torch.manual_seed(cfg.seed)
        best_val_jsd, best_epoch, epochs_no_improve = math.inf, 1, 0
        best_state = {k: v.detach().to(device="cpu", dtype=v.dtype).clone() for k, v in model.state_dict().items()}
        history: list[Stage2DEpochMetrics] = []
        for epoch in range(1, cfg.epochs + 1):
            t0 = time.perf_counter()
            lr_now = _compute_cosine_lr(epoch - 1, cfg.epochs, cfg.learning_rate)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            train_loss = _run_train_epoch(model, train_items, optimizer, rng, cfg=cfg, device=device, dtype=dtype)
            val_loss, val_jsd, val_rec = _eval_val_epoch(model, val_buckets, cfg=cfg, device=device, dtype=dtype)
            all_finite = bool(
                all(math.isfinite(x) for x in (train_loss, val_loss, val_jsd, val_rec))
                and all(bool(torch.isfinite(p.detach()).all().item()) for p in model.parameters())
            )
            dt_s = max(0.0, time.perf_counter() - t0)
            history.append(Stage2DEpochMetrics(epoch, float(train_loss), float(val_loss), float(val_jsd), float(val_rec), all_finite, dt_s))
            if all_finite and val_jsd + 1e-12 < best_val_jsd:
                best_val_jsd, best_epoch, epochs_no_improve = float(val_jsd), epoch, 0
                best_state = {k: v.detach().to(device="cpu", dtype=v.dtype).clone() for k, v in model.state_dict().items()}
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= cfg.early_stop_patience:
                    break
        model.load_state_dict({k: v.to(device=device, dtype=dtype) for k, v in best_state.items()}, strict=True)
        model.eval()
        return self._finalize_fit(
            model, val_dataset, val_descriptors, val_donors, val_kd_records, clean_run_id=clean_run_id, best_epoch=best_epoch,
            best_val_jsd=best_val_jsd, history=history, checkpoint_path=checkpoint_path, retriever_sha256=retriever_sha256, vocab_sha256=vocab_sha256,
        )
