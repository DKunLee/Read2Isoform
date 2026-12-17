"""Stage 2 `IsoPerturbBench v1` `Layer B` data loader, identifiability weighting, and contrast pairing (`M13-T1`, `D037`/`D038`/`D040`).

Loads split-isolated `IsoPerturbBench v1` `Layer B` read-likelihood shards (`a_srk`),
applies persisted `M12.5` `HierarchicalCaptureCalibrator` weights (`capture_v2.py`),
computes `w_g(kappa_design)` identifiability weights (`tokenizer_v2.py`) so unidentifiable
loci do not corrupt gradients, and assembles within-platform `(treated, control)` perturbation
`Delta` contrast pairs.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import get_args

import numpy as np

from read2iso.likelihoods import ReadLikelihoods, load_dataset
from read2iso.stage1r.bench import PerturbationSample, SplitRole
from read2iso.stage1r.capture_v2 import (
    HierarchicalCaptureCalibrator,
    TranscriptNuisanceFeatures,
    strip_ensembl_version,
)
from read2iso.stage1r.ingest import load_compact_likelihoods_npz
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage1r.tokenizer_v2 import (
    DesignIdentifiabilityReport,
    compute_design_identifiability,
)
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

_VALID_PLATFORMS: frozenset[str] = frozenset(get_args(PlatformType))
_VALID_SPLIT_ROLES: frozenset[str] = frozenset({"train", "val", "test", "confirmation_locked"})
_VALID_GUARD_MODES: frozenset[str] = frozenset({"train", "val", "eval_test"})
_MAX_BINARY_SITES: int = 4

__all__ = [
    "GeneLayerBSample",
    "IdentifiabilityWeightConfig",
    "LayerBBatch",
    "Stage2DataConfig",
    "Stage2Dataset",
    "WithinPlatformContrastPair",
    "build_within_platform_contrasts",
    "collate_layer_b_batch",
    "compute_kappa_weight",
    "load_stage2_split_dataset",
]


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_exclusive and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not min_exclusive and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None:
        if max_exclusive and out >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {out}")
        if not max_exclusive and out > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_platform(value: object, name: str) -> PlatformType:
    if not isinstance(value, str) or value not in _VALID_PLATFORMS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_PLATFORMS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _normalize_chromosome(chrom: str) -> str:
    cleaned = chrom.strip()
    body = cleaned[3:] if cleaned.lower().startswith("chr") else cleaned
    return f"chr{body.lower()}"


@dataclass(frozen=True)
class IdentifiabilityWeightConfig:
    """Hyperparameters mapping `DesignIdentifiabilityReport` (`kappa_design`, `ker G`) to `w_g in [0, 1]`.

    Invariants:
        - `1.0 <= kappa_good < kappa_bad`.
        - `0.0 <= unidentifiable_weight < 1.0` (default `0.0`).
        - `decay_power > 0.0` (default `1.0`).
    """

    kappa_good: float = 100.0
    kappa_bad: float = 1e6
    unidentifiable_weight: float = 0.0
    decay_power: float = 1.0

    def __post_init__(self) -> None:
        kg = _require_float(self.kappa_good, "kappa_good", min_value=1.0)
        kb = _require_float(self.kappa_bad, "kappa_bad", min_value=kg, min_exclusive=True)
        uw = _require_float(
            self.unidentifiable_weight,
            "unidentifiable_weight",
            min_value=0.0,
            max_value=1.0,
            max_exclusive=True,
        )
        dp = _require_float(self.decay_power, "decay_power", min_value=0.0, min_exclusive=True)
        object.__setattr__(self, "kappa_good", kg)
        object.__setattr__(self, "kappa_bad", kb)
        object.__setattr__(self, "unidentifiable_weight", uw)
        object.__setattr__(self, "decay_power", dp)


def compute_kappa_weight(
    report: DesignIdentifiabilityReport,
    config: IdentifiabilityWeightConfig | None = None,
) -> float:
    """Compute monotone bounded gene-level supervision weight `w_g(kappa_design) in [unidentifiable_weight, 1.0]`.

    Rules:
        - Returns `config.unidentifiable_weight` (default `0.0`) whenever
          `report.status == "UNIDENTIFIABLE"`, `report.nullspace_dim > 0`,
          `not np.isfinite(report.kappa_design)`, or `report.kappa_design >= config.kappa_bad`.
        - Returns `1.0` whenever full-rank and `report.kappa_design <= config.kappa_good`.
        - Smoothly decays via `unidentifiable_weight + (1 - unidentifiable_weight) * (1 - t) ** decay_power`
          for `t = (log(kappa_design) - log(kappa_good)) / (log(kappa_bad) - log(kappa_good))` in `(0, 1)`.
    """
    if not isinstance(report, DesignIdentifiabilityReport):
        raise ValueError(f"report must be a DesignIdentifiabilityReport, got {type(report).__name__}")
    cfg = config if config is not None else IdentifiabilityWeightConfig()
    if not isinstance(cfg, IdentifiabilityWeightConfig):
        raise ValueError(f"config must be an IdentifiabilityWeightConfig, got {type(cfg).__name__}")

    if (
        report.status == "UNIDENTIFIABLE"
        or report.nullspace_dim > 0
        or report.n_reads <= 0
        or len(report.zero_support_isoforms) > 0
        or not np.isfinite(report.kappa_design)
        or report.kappa_design >= cfg.kappa_bad
    ):
        return float(cfg.unidentifiable_weight)

    if report.kappa_design <= cfg.kappa_good:
        return 1.0

    t = (math.log(report.kappa_design) - math.log(cfg.kappa_good)) / (
        math.log(cfg.kappa_bad) - math.log(cfg.kappa_good)
    )
    t = min(max(t, 0.0), 1.0)
    weight = cfg.unidentifiable_weight + (1.0 - cfg.unidentifiable_weight) * ((1.0 - t) ** cfg.decay_power)
    return float(min(max(weight, cfg.unidentifiable_weight), 1.0))


@dataclass(frozen=True)
class Stage2DataConfig:
    """Configuration for loading `Stage 2` `Layer B` datasets from `data/isoperturbbench_v1/`."""

    allowed_roles: frozenset[SplitRole] = frozenset({"train"})
    mode: SplitGuardMode = "train"
    max_genes_per_shard: int | None = None
    max_reads_per_gene: int | None = None
    min_reads_per_gene: int = 1
    apply_capture_calibration: bool = True
    allow_level2_calibration: bool = True
    cis_in_dim: int = 16
    iso_in_dim: int = 8
    unk_in_dim: int = 8
    identifiability_config: IdentifiabilityWeightConfig = field(
        default_factory=IdentifiabilityWeightConfig
    )
    seed: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.allowed_roles, (str, bytes)) or not self.allowed_roles:
            raise ValueError("allowed_roles must be a non-empty frozenset[SplitRole]")
        roles = frozenset(self.allowed_roles)
        invalid = sorted(r for r in roles if not isinstance(r, str) or r not in _VALID_SPLIT_ROLES)
        if invalid:
            raise ValueError(f"Invalid role(s) in allowed_roles: {invalid}")
        if self.mode not in _VALID_GUARD_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_GUARD_MODES)}, got {self.mode!r}")

        max_genes = (
            None
            if self.max_genes_per_shard is None
            else _require_int(self.max_genes_per_shard, "max_genes_per_shard", min_value=1)
        )
        max_reads = (
            None
            if self.max_reads_per_gene is None
            else _require_int(self.max_reads_per_gene, "max_reads_per_gene", min_value=1)
        )
        min_reads = _require_int(self.min_reads_per_gene, "min_reads_per_gene", min_value=1)
        if max_reads is not None and max_reads < min_reads:
            raise ValueError(
                f"max_reads_per_gene ({max_reads}) must be >= min_reads_per_gene ({min_reads})"
            )
        apply_cal = _require_bool(self.apply_capture_calibration, "apply_capture_calibration")
        allow_l2 = _require_bool(self.allow_level2_calibration, "allow_level2_calibration")
        cis_dim = _require_int(self.cis_in_dim, "cis_in_dim", min_value=1)
        iso_dim = _require_int(self.iso_in_dim, "iso_in_dim", min_value=1)
        unk_dim = _require_int(self.unk_in_dim, "unk_in_dim", min_value=1)
        if not isinstance(self.identifiability_config, IdentifiabilityWeightConfig):
            raise ValueError(
                f"identifiability_config must be IdentifiabilityWeightConfig, got {type(self.identifiability_config).__name__}"
            )
        seed_val = _require_int(self.seed, "seed")

        object.__setattr__(self, "allowed_roles", roles)
        object.__setattr__(self, "max_genes_per_shard", max_genes)
        object.__setattr__(self, "max_reads_per_gene", max_reads)
        object.__setattr__(self, "min_reads_per_gene", min_reads)
        object.__setattr__(self, "apply_capture_calibration", apply_cal)
        object.__setattr__(self, "allow_level2_calibration", allow_l2)
        object.__setattr__(self, "cis_in_dim", cis_dim)
        object.__setattr__(self, "iso_in_dim", iso_dim)
        object.__setattr__(self, "unk_in_dim", unk_dim)
        object.__setattr__(self, "seed", seed_val)


def _validate_anchor_logits(raw: object, k_total: int) -> np.ndarray:
    anchor = np.asarray(raw, dtype=np.float64).copy()
    if anchor.ndim != 1 or anchor.shape != (k_total,):
        raise ValueError(f"anchor_logits must have shape ({k_total},), got {anchor.shape}")
    if not np.all(np.isfinite(anchor)):
        raise ValueError("anchor_logits must contain finite values")
    if abs(float(np.mean(anchor))) >= 1e-10:
        raise ValueError(f"anchor_logits must be zero-centered (|mean| < 1e-10), got {float(np.mean(anchor))}")
    return anchor


def _validate_b_tilde(raw: object, k_known: int) -> np.ndarray:
    b_mat = np.asarray(raw, dtype=np.float64).copy()
    if b_mat.ndim != 2 or b_mat.shape[0] != k_known:
        raise ValueError(f"b_tilde must have shape ({k_known}, M_sites), got {b_mat.shape}")
    if b_mat.size > 0 and (
        not np.all(np.isfinite(b_mat)) or not np.all(np.isclose(np.abs(b_mat), 0.5, atol=1e-12, rtol=0.0))
    ):
        raise ValueError("b_tilde entries must be in {-0.5, +0.5}")
    return b_mat


def _validate_active_pairs(raw_pairs: Sequence[tuple[int, int]], m_sites: int) -> tuple[tuple[int, int], ...]:
    pairs_norm: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()
    for pair in raw_pairs:
        if len(pair) != 2:
            raise ValueError(f"active_pairs entries must be 2-tuples, got {pair!r}")
        m = _require_int(pair[0], "active_pair[0]", min_value=0)
        mp = _require_int(pair[1], "active_pair[1]", min_value=0)
        if not (0 <= m < mp < m_sites):
            raise ValueError(f"active_pair {(m, mp)} violates 0 <= m < mp < {m_sites}")
        if (m, mp) in seen_pairs:
            raise ValueError(f"Duplicate pair {(m, mp)} in active_pairs")
        seen_pairs.add((m, mp))
        pairs_norm.append((m, mp))
    return tuple(pairs_norm)


def _validate_site_and_pair_arrays(
    raw_c0: object,
    raw_c1: object,
    raw_pdist: object,
    m_sites: int,
    n_pairs: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    c0 = np.asarray(raw_c0, dtype=np.float64).copy()
    c1 = np.asarray(raw_c1, dtype=np.float64).copy()
    if c0.ndim != 2 or c1.ndim != 2 or c0.shape != c1.shape or c0.shape[0] != m_sites:
        raise ValueError(
            f"site_choice0_features and site_choice1_features must both have shape ({m_sites}, D_cis_in); "
            f"got {c0.shape} and {c1.shape}"
        )
    if c0.shape[1] < 1:
        raise ValueError(f"site_choice features must have D_cis_in >= 1, got {c0.shape[1]}")
    if not (np.all(np.isfinite(c0)) and np.all(np.isfinite(c1))):
        raise ValueError("site_choice0_features and site_choice1_features must be finite")

    pdist = np.asarray(raw_pdist, dtype=np.float64).copy()
    if pdist.ndim != 1 or pdist.shape != (n_pairs,):
        raise ValueError(f"pair_distances must have shape ({n_pairs},), got {pdist.shape}")
    if pdist.size > 0 and (not np.all(np.isfinite(pdist)) or np.any(pdist < 0.0)):
        raise ValueError("pair_distances must be finite and non-negative")
    return c0, c1, pdist


def _validate_iso_and_unk_arrays(
    raw_iso: object,
    raw_unk: object,
    k_known: int,
) -> tuple[np.ndarray, np.ndarray]:
    iso_feat = np.asarray(raw_iso, dtype=np.float64).copy()
    if iso_feat.ndim != 2 or iso_feat.shape[0] != k_known or iso_feat.shape[1] < 1:
        raise ValueError(f"isoform_features must have shape ({k_known}, D_iso_in >= 1), got {iso_feat.shape}")
    if not np.all(np.isfinite(iso_feat)):
        raise ValueError("isoform_features must contain finite values")
    if k_known > 1 and not np.allclose(iso_feat.mean(axis=0), 0.0, atol=1e-8, rtol=0.0):
        raise ValueError("isoform_features must be within-gene centered when K_known > 1")

    unk_feat = np.asarray(raw_unk, dtype=np.float64).copy()
    if unk_feat.ndim != 1 or unk_feat.shape[0] < 1:
        raise ValueError(f"unk_features must have shape (D_unk_in >= 1,), got {unk_feat.shape}")
    if not np.all(np.isfinite(unk_feat)):
        raise ValueError("unk_features must contain finite values")
    return iso_feat, unk_feat


@dataclass(frozen=True)
class GeneLayerBSample:
    """One `D037`-clean `(sample, gene)` `Layer B` observation paired with centered site/isoform inputs.

    Shape invariants:
        - `K_total = likelihoods.n_isoforms == len(transcript_ids) >= 2`.
        - `K_known = K_total - 1` if `has_unk` else `K_total` (`K_known >= 1`).
        - `anchor_logits` has shape `(K_total,)`, finite float64, zero-centered (`abs(mean) < 1e-10`).
        - `b_tilde` has shape `(K_known, M_sites)` with entries in `{-0.5, +0.5}` (`M_sites >= 0`).
        - `active_pairs` contains pairs `(m, mp)` with `0 <= m < mp < M_sites`.
        - `site_choice0_features` and `site_choice1_features` have shape `(M_sites, D_cis_in)`.
        - `pair_distances` has shape `(len(active_pairs),)` with finite non-negative values.
        - `isoform_features` has shape `(K_known, D_iso_in)` and is within-gene centered when `K_known > 1`.
        - `unk_features` has shape `(D_unk_in,)`.
        - `0.0 <= identifiability_weight <= 1.0`.
    """

    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    platform: PlatformType
    batch_id: str
    is_control: bool
    gene_id: str
    transcript_ids: tuple[str, ...]
    has_unk: bool
    likelihoods: ReadLikelihoods
    identifiability: DesignIdentifiabilityReport
    identifiability_weight: float
    anchor_logits: np.ndarray
    b_tilde: np.ndarray
    active_pairs: tuple[tuple[int, int], ...]
    site_choice0_features: np.ndarray
    site_choice1_features: np.ndarray
    pair_distances: np.ndarray
    isoform_features: np.ndarray
    unk_features: np.ndarray
    is_mode_b_expanded: bool = False

    def __post_init__(self) -> None:
        for field_name, val in (
            ("sample_id", self.sample_id),
            ("cohort_id", self.cohort_id),
            ("cell_context", self.cell_context),
            ("perturbation_id", self.perturbation_id),
            ("moa_family", self.moa_family),
            ("batch_id", self.batch_id),
            ("gene_id", self.gene_id),
        ):
            _require_non_empty_str(val, field_name)
        plat = _require_platform(self.platform, "platform")
        is_ctrl = _require_bool(self.is_control, "is_control")
        has_unk = _require_bool(self.has_unk, "has_unk")
        is_mode_b = _require_bool(self.is_mode_b_expanded, "is_mode_b_expanded")

        if not isinstance(self.likelihoods, ReadLikelihoods):
            raise ValueError(f"likelihoods must be ReadLikelihoods, got {type(self.likelihoods).__name__}")
        if not isinstance(self.identifiability, DesignIdentifiabilityReport):
            raise ValueError(
                f"identifiability must be DesignIdentifiabilityReport, got {type(self.identifiability).__name__}"
            )
        w_id = _require_float(self.identifiability_weight, "identifiability_weight", min_value=0.0, max_value=1.0)

        if isinstance(self.transcript_ids, (str, bytes)):
            raise ValueError("transcript_ids must be a tuple of strings, not a bare string")
        tx_ids = tuple(_require_non_empty_str(t, "transcript_id") for t in self.transcript_ids)
        k_total = self.likelihoods.n_isoforms
        if k_total < 2 or len(tx_ids) != k_total:
            raise ValueError(
                f"K_total must satisfy likelihoods.n_isoforms == len(transcript_ids) >= 2; "
                f"got n_isoforms={k_total}, len(transcript_ids)={len(tx_ids)}"
            )
        k_known = k_total - 1 if has_unk else k_total
        if k_known < 1:
            raise ValueError(f"K_known must be >= 1, got {k_known}")

        anchor = _validate_anchor_logits(self.anchor_logits, k_total)
        b_mat = _validate_b_tilde(self.b_tilde, k_known)
        m_sites = int(b_mat.shape[1])
        pairs_tuple = _validate_active_pairs(self.active_pairs, m_sites)
        c0, c1, pdist = _validate_site_and_pair_arrays(
            self.site_choice0_features,
            self.site_choice1_features,
            self.pair_distances,
            m_sites,
            len(pairs_tuple),
        )
        iso_feat, unk_feat = _validate_iso_and_unk_arrays(self.isoform_features, self.unk_features, k_known)

        object.__setattr__(self, "platform", plat)
        object.__setattr__(self, "is_control", is_ctrl)
        object.__setattr__(self, "transcript_ids", tx_ids)
        object.__setattr__(self, "has_unk", has_unk)
        object.__setattr__(self, "identifiability_weight", w_id)
        object.__setattr__(self, "anchor_logits", anchor)
        object.__setattr__(self, "b_tilde", b_mat)
        object.__setattr__(self, "active_pairs", pairs_tuple)
        object.__setattr__(self, "site_choice0_features", c0)
        object.__setattr__(self, "site_choice1_features", c1)
        object.__setattr__(self, "pair_distances", pdist)
        object.__setattr__(self, "isoform_features", iso_feat)
        object.__setattr__(self, "unk_features", unk_feat)
        object.__setattr__(self, "is_mode_b_expanded", is_mode_b)


@dataclass(frozen=True)
class WithinPlatformContrastPair:
    """Matched within-platform `(treated, control)` gene pair canceling residual platform/lab capture bias (`D040`).

    Invariants:
        - `treated.cohort_id == control.cohort_id`
        - `treated.cell_context == control.cell_context`
        - `treated.platform == control.platform`
        - `treated.gene_id == control.gene_id`
        - `treated.transcript_ids == control.transcript_ids`
        - `control.is_control` is `True` and `treated.is_control` is `False`.
    """

    cohort_id: str
    cell_context: str
    platform: PlatformType
    gene_id: str
    treated: GeneLayerBSample
    control: GeneLayerBSample

    def __post_init__(self) -> None:
        _require_non_empty_str(self.cohort_id, "cohort_id")
        _require_non_empty_str(self.cell_context, "cell_context")
        plat = _require_platform(self.platform, "platform")
        _require_non_empty_str(self.gene_id, "gene_id")
        if not isinstance(self.treated, GeneLayerBSample):
            raise ValueError(f"treated must be GeneLayerBSample, got {type(self.treated).__name__}")
        if not isinstance(self.control, GeneLayerBSample):
            raise ValueError(f"control must be GeneLayerBSample, got {type(self.control).__name__}")
        if self.treated.is_control:
            raise ValueError("treated.is_control must be False")
        if not self.control.is_control:
            raise ValueError("control.is_control must be True")
        if not (self.treated.cohort_id == self.control.cohort_id == self.cohort_id):
            raise ValueError(
                f"Mismatched cohort_id: pair={self.cohort_id!r}, "
                f"treated={self.treated.cohort_id!r}, control={self.control.cohort_id!r}"
            )
        if not (self.treated.cell_context == self.control.cell_context == self.cell_context):
            raise ValueError(
                f"Mismatched cell_context: pair={self.cell_context!r}, "
                f"treated={self.treated.cell_context!r}, control={self.control.cell_context!r}"
            )
        if not (self.treated.platform == self.control.platform == plat):
            raise ValueError(
                f"Cross-platform contrast pair forbidden: pair={plat!r}, "
                f"treated={self.treated.platform!r}, control={self.control.platform!r}"
            )
        if not (self.treated.gene_id == self.control.gene_id == self.gene_id):
            raise ValueError(
                f"Mismatched gene_id: pair={self.gene_id!r}, "
                f"treated={self.treated.gene_id!r}, control={self.control.gene_id!r}"
            )
        if self.treated.transcript_ids != self.control.transcript_ids:
            raise ValueError(
                f"Mismatched transcript_ids between treated and control for gene {self.gene_id!r}"
            )
        object.__setattr__(self, "platform", plat)


@dataclass(frozen=True)
class LayerBBatch:
    """Collated mini-batch of `GeneLayerBSample` records and matched within-platform `Delta` contrast pairs."""

    samples: tuple[GeneLayerBSample, ...]
    contrast_pairs: tuple[WithinPlatformContrastPair, ...]
    platform_indices: np.ndarray
    batch_indices: np.ndarray
    identifiability_weights: np.ndarray

    def __post_init__(self) -> None:
        samples_t = tuple(self.samples)
        if not samples_t:
            raise ValueError("LayerBBatch.samples must be non-empty")
        for item in samples_t:
            if not isinstance(item, GeneLayerBSample):
                raise ValueError(f"Expected GeneLayerBSample, got {type(item).__name__}")
        pairs_t = tuple(self.contrast_pairs)
        for pair in pairs_t:
            if not isinstance(pair, WithinPlatformContrastPair):
                raise ValueError(f"Expected WithinPlatformContrastPair, got {type(pair).__name__}")

        n = len(samples_t)
        p_idx = np.asarray(self.platform_indices, dtype=np.int64).copy()
        b_idx = np.asarray(self.batch_indices, dtype=np.int64).copy()
        w_arr = np.asarray(self.identifiability_weights, dtype=np.float64).copy()
        if p_idx.shape != (n,) or np.any(p_idx < 0):
            raise ValueError(f"platform_indices must be non-negative int64 of shape ({n},), got {p_idx.shape}")
        if b_idx.shape != (n,) or np.any(b_idx < 0):
            raise ValueError(f"batch_indices must be non-negative int64 of shape ({n},), got {b_idx.shape}")
        if w_arr.shape != (n,) or not np.all(np.isfinite(w_arr)) or np.any((w_arr < 0.0) | (w_arr > 1.0)):
            raise ValueError(f"identifiability_weights must be finite floats in [0, 1] of shape ({n},)")

        object.__setattr__(self, "samples", samples_t)
        object.__setattr__(self, "contrast_pairs", pairs_t)
        object.__setattr__(self, "platform_indices", p_idx)
        object.__setattr__(self, "batch_indices", b_idx)
        object.__setattr__(self, "identifiability_weights", w_arr)


class Stage2Dataset:
    """Immutable, `D037`-audited collection of `GeneLayerBSample` records and within-platform contrast pairs."""

    samples: tuple[GeneLayerBSample, ...]
    contrast_pairs: tuple[WithinPlatformContrastPair, ...]

    def __init__(
        self,
        samples: Sequence[GeneLayerBSample],
        contrast_pairs: Sequence[WithinPlatformContrastPair] = (),
    ) -> None:
        samples_t = tuple(samples)
        for item in samples_t:
            if not isinstance(item, GeneLayerBSample):
                raise ValueError(f"Expected GeneLayerBSample, got {type(item).__name__}")
        pairs_t = tuple(contrast_pairs)
        for pair in pairs_t:
            if not isinstance(pair, WithinPlatformContrastPair):
                raise ValueError(f"Expected WithinPlatformContrastPair, got {type(pair).__name__}")
        self.samples = samples_t
        self.contrast_pairs = pairs_t

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> GeneLayerBSample:
        return self.samples[index]

    def gene_ids(self) -> frozenset[str]:
        """Return unique gene IDs present in `samples`."""
        return frozenset(sample.gene_id for sample in self.samples)

    def platform_vocab(self) -> tuple[PlatformType, ...]:
        """Return sorted unique `PlatformType` values present in `samples`."""
        return tuple(sorted({sample.platform for sample in self.samples}))

    def batch_vocab(self) -> tuple[str, ...]:
        """Return sorted unique `batch_id` strings present in `samples`."""
        return tuple(sorted({sample.batch_id for sample in self.samples}))


def build_within_platform_contrasts(
    samples: Sequence[GeneLayerBSample],
) -> tuple[WithinPlatformContrastPair, ...]:
    """Deterministically pair non-control samples with matching controls on `(cohort_id, cell_context, platform, gene_id)`."""
    controls_by_key: dict[tuple[str, str, PlatformType, str, tuple[str, ...]], list[GeneLayerBSample]] = defaultdict(list)
    treated_list: list[GeneLayerBSample] = []

    for sample in samples:
        if not isinstance(sample, GeneLayerBSample):
            raise ValueError(f"Expected GeneLayerBSample, got {type(sample).__name__}")
        if sample.is_control:
            key = (
                sample.cohort_id,
                sample.cell_context,
                sample.platform,
                sample.gene_id,
                sample.transcript_ids,
            )
            controls_by_key[key].append(sample)
        else:
            treated_list.append(sample)

    for candidates in controls_by_key.values():
        candidates.sort(key=lambda s: (-s.likelihoods.n_reads, s.batch_id, s.sample_id))

    pairs: list[WithinPlatformContrastPair] = []
    for treated in treated_list:
        key = (
            treated.cohort_id,
            treated.cell_context,
            treated.platform,
            treated.gene_id,
            treated.transcript_ids,
        )
        candidates = controls_by_key.get(key)
        if not candidates:
            continue
        same_batch = [c for c in candidates if c.batch_id == treated.batch_id]
        chosen_control = same_batch[0] if same_batch else candidates[0]
        pairs.append(
            WithinPlatformContrastPair(
                cohort_id=treated.cohort_id,
                cell_context=treated.cell_context,
                platform=treated.platform,
                gene_id=treated.gene_id,
                treated=treated,
                control=chosen_control,
            )
        )

    pairs.sort(
        key=lambda p: (
            p.cohort_id,
            p.cell_context,
            p.platform,
            p.gene_id,
            p.treated.sample_id,
            p.control.sample_id,
        )
    )
    return tuple(pairs)


def _deterministic_hash_vector(tag: str, dim: int) -> np.ndarray:
    """Produce a deterministic, platform-independent float64 vector in `[-0.5, +0.5]` from SHA-256."""
    out = np.empty(dim, dtype=np.float64)
    counter = 0
    pos = 0
    while pos < dim:
        digest = hashlib.sha256(f"{tag}|{counter}".encode()).digest()
        for idx in range(0, len(digest), 4):
            if pos >= dim:
                break
            val = int.from_bytes(digest[idx : idx + 4], byteorder="big", signed=False)
            out[pos] = (val / float(0xFFFFFFFF)) - 0.5
            pos += 1
        counter += 1
    return out


def _compute_subnormal_safe_anchor_logits(record: ReadLikelihoods) -> np.ndarray:
    """Compute zero-centered float64 empirical read-support anchor logits invariant to subnormal scaling."""
    k_total = record.n_isoforms
    a = record.a
    if a.shape[0] == 0 or a.nnz == 0:
        return np.zeros(k_total, dtype=np.float64)

    row_counts = np.diff(a.indptr)
    row_starts = a.indptr[:-1]
    row_max = np.maximum.reduceat(a.data, row_starts)
    scaled = a.data / np.repeat(row_max, row_counts)
    row_sums = np.add.reduceat(scaled, row_starts)
    responsibilities = scaled / np.repeat(row_sums, row_counts)
    soft_counts = np.bincount(a.indices, weights=responsibilities, minlength=k_total).astype(np.float64)

    alpha = 0.5
    probs = (soft_counts + alpha) / (float(np.sum(soft_counts)) + alpha * float(k_total))
    logits = np.log(probs)
    logits -= float(np.mean(logits))
    return logits


def _tx_feature_vector(
    tx_id: str,
    dim: int,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
) -> np.ndarray:
    vec = _deterministic_hash_vector(f"tx|{tx_id}", dim)
    feat = features_by_transcript.get(tx_id) if features_by_transcript is not None else None
    if feat is None and features_by_transcript is not None:
        feat = features_by_transcript.get(strip_ensembl_version(tx_id))
    if feat is not None:
        bio_vals = (
            (math.log(float(feat.length)) - 7.0) / 2.0,
            float(feat.gc) - 0.5,
            float(feat.gc5) - 0.5,
            float(feat.gc3) - 0.5,
            float(feat.gc5 - feat.gc3),
            float(feat.internal_polya_density),
        )
        n_copy = min(dim, len(bio_vals))
        for i in range(n_copy):
            vec[i] = bio_vals[i]
    return vec


def _build_binary_site_topology(k_known: int) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    m_sites = min(int(math.ceil(math.log2(k_known))), _MAX_BINARY_SITES)
    b_tilde = np.empty((k_known, m_sites), dtype=np.float64)
    for k in range(k_known):
        for m in range(m_sites):
            b_tilde[k, m] = 0.5 if ((k >> m) & 1) else -0.5

    pair_list: list[tuple[int, int]] = []
    for m in range(m_sites):
        for mp in range(m + 1, m_sites):
            corners = {(float(b_tilde[k, m]), float(b_tilde[k, mp])) for k in range(k_known)}
            if len(corners) == 4:
                pair_list.append((m, mp))
    return b_tilde, tuple(pair_list)


def _mean_choice_feature(
    tx_group: Sequence[str],
    fallback_tag: str,
    dim: int,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
) -> np.ndarray:
    if not tx_group:
        return _deterministic_hash_vector(fallback_tag, dim)
    return np.mean([_tx_feature_vector(tx, dim, features_by_transcript) for tx in tx_group], axis=0)


def _build_site_and_isoform_features(
    gene_id: str,
    transcript_ids: tuple[str, ...],
    has_unk: bool,
    is_mode_b_expanded: bool,
    cis_in_dim: int,
    iso_in_dim: int,
    unk_in_dim: int,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
) -> tuple[
    np.ndarray,
    tuple[tuple[int, int], ...],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    k_total = len(transcript_ids)
    k_known = k_total - 1 if has_unk else k_total
    known_tx = transcript_ids[:k_known]

    iso_feat = np.vstack(
        [_tx_feature_vector(tx_id, iso_in_dim, features_by_transcript) for tx_id in known_tx]
    ).astype(np.float64)
    if k_known > 1:
        iso_feat = iso_feat - np.mean(iso_feat, axis=0, keepdims=True)

    if k_known < 2:
        b_tilde = np.zeros((k_known, 0), dtype=np.float64)
        active_pairs: tuple[tuple[int, int], ...] = ()
        c0 = np.zeros((0, cis_in_dim), dtype=np.float64)
        c1 = np.zeros((0, cis_in_dim), dtype=np.float64)
        pair_distances = np.zeros(0, dtype=np.float64)
    else:
        b_tilde, active_pairs = _build_binary_site_topology(k_known)
        m_sites = int(b_tilde.shape[1])
        c0 = np.empty((m_sites, cis_in_dim), dtype=np.float64)
        c1 = np.empty((m_sites, cis_in_dim), dtype=np.float64)
        for m in range(m_sites):
            tx0 = [known_tx[k] for k in range(k_known) if b_tilde[k, m] < 0.0]
            tx1 = [known_tx[k] for k in range(k_known) if b_tilde[k, m] > 0.0]
            c0[m] = _mean_choice_feature(tx0, f"site0|{gene_id}|{m}", cis_in_dim, features_by_transcript)
            c1[m] = _mean_choice_feature(tx1, f"site1|{gene_id}|{m}", cis_in_dim, features_by_transcript)
        pair_distances = np.array([float(mp - m) for m, mp in active_pairs], dtype=np.float64)

    unk_feat = _deterministic_hash_vector(f"unk|{gene_id}", unk_in_dim)
    unk_summary = (
        math.log1p(float(k_known)),
        1.0 if has_unk else 0.0,
        1.0 if is_mode_b_expanded else 0.0,
    )
    for i in range(min(unk_in_dim, len(unk_summary))):
        unk_feat[i] = unk_summary[i]

    return b_tilde, active_pairs, c0, c1, pair_distances, iso_feat, unk_feat


def _load_shard_likelihoods(
    shard_path: Path,
) -> tuple[tuple[ReadLikelihoods, ...], dict[str, tuple[str, ...]], dict[str, object]]:
    with np.load(shard_path, allow_pickle=False) as archive:
        keys = set(archive.files)
    if "manifest_utf8" in keys:
        return load_compact_likelihoods_npz(shard_path)
    if "gene_names" in keys:
        recs_list, n_isoforms = load_dataset(shard_path)
        g2t = {
            gene_id: tuple(f"{gene_id}:tx{k}" for k in range(k_count))
            for gene_id, k_count in n_isoforms.items()
        }
        return tuple(recs_list), g2t, {}
    raise ValueError(f"Unsupported likelihoods_npz schema in {shard_path}: keys={sorted(keys)}")


def _detect_has_unk(transcript_ids: tuple[str, ...]) -> bool:
    if len(transcript_ids) < 2:
        return False
    last_upper = transcript_ids[-1].strip().upper()
    return last_upper == "UNK" or last_upper.endswith(":UNK") or last_upper.startswith("UNK_")


def _detect_mode_b_expanded(transcript_ids: tuple[str, ...], npz_meta: Mapping[str, object]) -> bool:
    if npz_meta.get("is_mode_b_expanded") is True:
        return True
    return any("CRYPTIC" in tx.upper() or tx.upper().startswith("MODEB_") for tx in transcript_ids)


def _subsample_reads(record: ReadLikelihoods, max_reads: int, *, seed: int, shard_id: str) -> ReadLikelihoods:
    if record.n_reads <= max_reads:
        return record
    digest = hashlib.sha256(f"{seed}|{shard_id}|{record.gene_id}|{record.sample_id}".encode()).digest()
    sub_seed = int.from_bytes(digest[:8], byteorder="big", signed=False)
    rng = np.random.default_rng(sub_seed)
    idx = np.sort(rng.choice(record.n_reads, size=max_reads, replace=False))
    return ReadLikelihoods(
        gene_id=record.gene_id,
        sample_id=record.sample_id,
        time=record.time,
        replicate=record.replicate,
        a=record.a[idx, :],
    )


def _is_transcript_chrom_forbidden(
    transcript_ids: Sequence[str],
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
    conf_chroms: frozenset[str],
) -> bool:
    if not features_by_transcript or not conf_chroms:
        return False
    for tx_id in transcript_ids:
        feat = features_by_transcript.get(tx_id)
        if feat is None:
            feat = features_by_transcript.get(strip_ensembl_version(tx_id))
        if feat is not None and feat.chromosome.strip():
            if _normalize_chromosome(feat.chromosome) in conf_chroms:
                return True
    return False


@dataclass(frozen=True)
class _ShardContext:
    shard_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    platform: PlatformType
    batch_id: str
    is_control: bool


def _build_gene_layer_b_sample(
    rec: ReadLikelihoods,
    tx_ids: tuple[str, ...],
    ctx: _ShardContext,
    npz_meta: Mapping[str, object],
    cal: HierarchicalCaptureCalibrator | None,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
    cfg: Stage2DataConfig,
) -> GeneLayerBSample:
    rec_use = (
        _subsample_reads(rec, cfg.max_reads_per_gene, seed=cfg.seed, shard_id=ctx.shard_id)
        if cfg.max_reads_per_gene is not None
        else rec
    )
    has_unk = _detect_has_unk(tx_ids)
    is_mode_b = _detect_mode_b_expanded(tx_ids, npz_meta)

    if cal is not None:
        allow_l2 = cfg.allow_level2_calibration and not is_mode_b
        rec_cal = cal.calibrate_likelihoods(
            rec_use,
            tx_ids,
            features_by_transcript=features_by_transcript,
            allow_level2=allow_l2,
        )
    else:
        rec_cal = rec_use

    ident_report = compute_design_identifiability(rec_cal, gene_id=rec_cal.gene_id)
    ident_weight = compute_kappa_weight(ident_report, cfg.identifiability_config)
    anchor_logits = _compute_subnormal_safe_anchor_logits(rec_cal)
    b_tilde, active_pairs, site_c0, site_c1, pair_distances, iso_feat, unk_feat = _build_site_and_isoform_features(
        gene_id=rec_cal.gene_id,
        transcript_ids=tx_ids,
        has_unk=has_unk,
        is_mode_b_expanded=is_mode_b,
        cis_in_dim=cfg.cis_in_dim,
        iso_in_dim=cfg.iso_in_dim,
        unk_in_dim=cfg.unk_in_dim,
        features_by_transcript=features_by_transcript,
    )
    return GeneLayerBSample(
        sample_id=rec_cal.sample_id,
        cohort_id=ctx.cohort_id,
        cell_context=ctx.cell_context,
        perturbation_id=ctx.perturbation_id,
        moa_family=ctx.moa_family,
        platform=ctx.platform,
        batch_id=ctx.batch_id,
        is_control=ctx.is_control,
        gene_id=rec_cal.gene_id,
        transcript_ids=tx_ids,
        has_unk=has_unk,
        likelihoods=rec_cal,
        identifiability=ident_report,
        identifiability_weight=ident_weight,
        anchor_logits=anchor_logits,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=site_c0,
        site_choice1_features=site_c1,
        pair_distances=pair_distances,
        isoform_features=iso_feat,
        unk_features=unk_feat,
        is_mode_b_expanded=is_mode_b,
    )


def _resolve_record_context(
    rec_sample_id: str,
    shard_sample_id: str,
    shard_ctx: _ShardContext,
    unique_rec_sample_count: int,
    manifest_samples: Mapping[str, PerturbationSample],
    manifest_assignments: Mapping[str, SplitRole],
    split_guard: Stage2SplitGuard,
    cfg: Stage2DataConfig,
) -> _ShardContext:
    """Validate per-record split assignment and resolve sample metadata strictly from manifest."""
    if rec_sample_id in manifest_assignments or rec_sample_id in manifest_samples:
        if rec_sample_id not in manifest_assignments or rec_sample_id not in manifest_samples:
            raise ValueError(
                f"Record sample_id {rec_sample_id!r} in shard {shard_ctx.shard_id!r} is incomplete in manifest"
            )
        rec_role = manifest_assignments[rec_sample_id]
        split_guard.assert_roles_allowed(frozenset({rec_role}), mode=cfg.mode)
        if rec_role not in cfg.allowed_roles:
            raise ValueError(
                f"Record sample_id {rec_sample_id!r} in shard {shard_ctx.shard_id!r} has disallowed role "
                f"{rec_role!r} (allowed_roles={sorted(cfg.allowed_roles)}, mode={cfg.mode!r})"
            )
        msample = manifest_samples[rec_sample_id]
        return _ShardContext(
            shard_id=shard_ctx.shard_id,
            cohort_id=msample.cohort_id,
            cell_context=msample.cell_context,
            perturbation_id=msample.perturbation_id,
            moa_family=msample.moa_family,
            platform=shard_ctx.platform,
            batch_id=shard_ctx.batch_id,
            is_control=msample.is_control,
        )

    if unique_rec_sample_count == 1 and shard_sample_id in manifest_samples:
        return shard_ctx

    raise ValueError(
        f"Record sample_id {rec_sample_id!r} in shard {shard_ctx.shard_id!r} is missing from manifest.samples "
        f"(shard.sample_id={shard_sample_id!r})"
    )


def _load_one_shard_samples(
    shard_path: Path,
    shard_sample_id: str,
    ctx: _ShardContext,
    split_guard: Stage2SplitGuard,
    manifest_samples: Mapping[str, PerturbationSample],
    manifest_assignments: Mapping[str, SplitRole],
    conf_chroms: frozenset[str],
    cal: HierarchicalCaptureCalibrator | None,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
    cfg: Stage2DataConfig,
) -> list[GeneLayerBSample]:
    records, gene_to_transcripts, npz_meta = _load_shard_likelihoods(shard_path)
    raw_batch = npz_meta.get("batch_id")
    if isinstance(raw_batch, str) and raw_batch.strip():
        ctx = _ShardContext(
            shard_id=ctx.shard_id,
            cohort_id=ctx.cohort_id,
            cell_context=ctx.cell_context,
            perturbation_id=ctx.perturbation_id,
            moa_family=ctx.moa_family,
            platform=ctx.platform,
            batch_id=raw_batch.strip(),
            is_control=ctx.is_control,
        )

    unique_rec_sample_ids = {rec.sample_id for rec in records}
    unique_count = len(unique_rec_sample_ids)
    rec_ctx_by_id = {
        rec_sid: _resolve_record_context(
            rec_sid,
            shard_sample_id,
            ctx,
            unique_count,
            manifest_samples,
            manifest_assignments,
            split_guard,
            cfg,
        )
        for rec_sid in sorted(unique_rec_sample_ids)
    }

    out: list[GeneLayerBSample] = []
    for rec in sorted(records, key=lambda r: (r.gene_id, r.sample_id)):
        if cfg.max_genes_per_shard is not None and len(out) >= cfg.max_genes_per_shard:
            break
        if split_guard.is_gene_forbidden(rec.gene_id):
            continue
        if rec.n_isoforms < 2 or rec.n_reads < cfg.min_reads_per_gene:
            continue
        tx_ids = tuple(gene_to_transcripts[rec.gene_id])
        if len(tx_ids) != rec.n_isoforms:
            raise ValueError(
                f"Transcript count mismatch in shard {ctx.shard_id!r} for gene {rec.gene_id!r}: "
                f"len(tx_ids)={len(tx_ids)} != n_isoforms={rec.n_isoforms}"
            )
        if _is_transcript_chrom_forbidden(tx_ids, features_by_transcript, conf_chroms):
            continue
        rec_ctx = rec_ctx_by_id[rec.sample_id]
        out.append(_build_gene_layer_b_sample(rec, tx_ids, rec_ctx, npz_meta, cal, features_by_transcript, cfg))
    return out


def load_stage2_split_dataset(
    store_root: str | Path,
    split_guard: Stage2SplitGuard,
    *,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator] | None = None,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
    config: Stage2DataConfig | None = None,
) -> Stage2Dataset:
    """Load split-isolated `Layer B` shards from `store_root`, enforce `D037` gene filtering, calibrate `a_srk`, and compute `w_g(kappa_design)`.

    Raises:
        ValueError: Invalid `config`, disallowed split roles, or `D037` leakage violation.
    """
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    cfg = config if config is not None else Stage2DataConfig()
    if not isinstance(cfg, Stage2DataConfig):
        raise ValueError(f"config must be Stage2DataConfig, got {type(cfg).__name__}")

    shards = split_guard.allowed_shards(
        store_root,
        allowed_roles=cfg.allowed_roles,
        mode=cfg.mode,
    )
    npz_shards = sorted(
        (s for s in shards if s.kind == "likelihoods_npz"),
        key=lambda s: s.shard_id,
    )

    root_path = Path(store_root)
    manifest_samples = {s.sample_id: s for s in split_guard.manifest.samples}
    manifest_assignments = {a.sample_id: a.role for a in split_guard.manifest.assignments}
    conf_chroms = frozenset(
        _normalize_chromosome(c) for c in split_guard.manifest.policy.confirmation_chromosomes
    )

    loaded_samples: list[GeneLayerBSample] = []
    for shard in npz_shards:
        platform = _require_platform(shard.platform, f"shard.platform[{shard.shard_id}]")
        shard_path = root_path / shard.relative_path
        if not shard_path.is_file():
            raise ValueError(f"Missing likelihoods_npz shard file on disk: {shard_path}")
        if shard.sample_id not in manifest_samples or shard.sample_id not in manifest_assignments:
            raise ValueError(
                f"Shard {shard.shard_id!r} references unknown sample_id {shard.sample_id!r} not in manifest"
            )
        msample = manifest_samples[shard.sample_id]
        ctx = _ShardContext(
            shard_id=shard.shard_id,
            cohort_id=shard.cohort_id,
            cell_context=msample.cell_context,
            perturbation_id=msample.perturbation_id,
            moa_family=msample.moa_family,
            platform=platform,
            batch_id=f"{shard.cohort_id}:{platform}",
            is_control=msample.is_control,
        )
        cal = (
            calibrators.get(platform)
            if (cfg.apply_capture_calibration and calibrators is not None)
            else None
        )
        loaded_samples.extend(
            _load_one_shard_samples(
                shard_path,
                shard.sample_id,
                ctx,
                split_guard,
                manifest_samples,
                manifest_assignments,
                conf_chroms,
                cal,
                features_by_transcript,
                cfg,
            )
        )

    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in loaded_samples])
    if leaked:
        raise ValueError(f"D037 gene leakage detected in loaded Stage 2 dataset: {leaked[:10]}")

    contrast_pairs = build_within_platform_contrasts(loaded_samples)
    return Stage2Dataset(samples=loaded_samples, contrast_pairs=contrast_pairs)


def collate_layer_b_batch(
    samples: Sequence[GeneLayerBSample],
    *,
    platform_to_index: Mapping[PlatformType, int] | None = None,
    batch_to_index: Mapping[str, int] | None = None,
    contrast_pairs: Sequence[WithinPlatformContrastPair] = (),
) -> LayerBBatch:
    """Collate `samples` into a `LayerBBatch` with deterministic platform/batch indices and `w_g` weights.

    Raises:
        ValueError: Empty `samples` or unknown platform/batch when explicit vocabularies are provided.
    """
    samples_t = tuple(samples)
    if not samples_t:
        raise ValueError("samples must be non-empty")
    for item in samples_t:
        if not isinstance(item, GeneLayerBSample):
            raise ValueError(f"Expected GeneLayerBSample, got {type(item).__name__}")

    if platform_to_index is None:
        plat_vocab = sorted({s.platform for s in samples_t})
        plat_map: Mapping[PlatformType, int] = {p: idx for idx, p in enumerate(plat_vocab)}
    else:
        plat_map = platform_to_index

    if batch_to_index is None:
        batch_vocab = sorted({s.batch_id for s in samples_t})
        batch_map: Mapping[str, int] = {b: idx for idx, b in enumerate(batch_vocab)}
    else:
        batch_map = batch_to_index

    plat_indices: list[int] = []
    batch_indices: list[int] = []
    weights: list[float] = []

    for sample in samples_t:
        if sample.platform not in plat_map:
            raise ValueError(f"Unknown platform {sample.platform!r} not found in platform_to_index")
        if sample.batch_id not in batch_map:
            raise ValueError(f"Unknown batch_id {sample.batch_id!r} not found in batch_to_index")
        plat_indices.append(_require_int(plat_map[sample.platform], "platform_index", min_value=0))
        batch_indices.append(_require_int(batch_map[sample.batch_id], "batch_index", min_value=0))
        weights.append(sample.identifiability_weight)

    return LayerBBatch(
        samples=samples_t,
        contrast_pairs=tuple(contrast_pairs),
        platform_indices=np.array(plat_indices, dtype=np.int64),
        batch_indices=np.array(batch_indices, dtype=np.int64),
        identifiability_weights=np.array(weights, dtype=np.float64),
    )
