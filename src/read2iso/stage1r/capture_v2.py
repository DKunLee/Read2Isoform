"""Hierarchical Empirical-Bayes platform capture calibration (`M12.5-T1`, `D038`/`D040`).

Implements hierarchical Empirical-Bayes platform capture calibration for `Stage 1R-C`:
  - Level 1: Sequence-feature ridge prior over `(log_length, short_hinge_lt700,
    long_hinge_gt4000, gc, gc5_minus_gc3, internal_polya_density)` for graceful fallback on
    unseen/novel `Mode B` transcripts and `D037`-locked genes.
  - Level 2: Empirical-Bayes shrunk per-transcript log-capture residual `u_t = (n_t / (n_t + tau)) * r_bar_t`
    fitted strictly on `train`-split multi-platform cohorts with `D037`-locked genes
    (`chr8/9/18` + `20` `M02` reporting genes) unconditionally excluded.

Strictly additive to `M11` (`observation_v2.py`) and `M12` (`calibration_eval.py`);
zero modifications to frozen `src/read2iso/*.py` or existing `.pyi` contracts.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, TextIO, get_args

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.calibration_eval import CrossPlatformPairResult
from read2iso.stage1r.observation_v2 import (
    PlatformType,
    RegularizedEMConfig,
    fit_regularized_phase2_em,
)

CAPTURE_V2_SCHEMA_VERSION: str = "1.0.0"
NUISANCE_FEATURE_NAMES: tuple[str, ...] = (
    "log_length",
    "short_hinge_lt700",
    "long_hinge_gt4000",
    "gc",
    "gc5_minus_gc3",
    "internal_polya_density",
)

_VALID_PLATFORMS: frozenset[str] = frozenset(get_args(PlatformType))
_STD_EPS: float = 1e-12

__all__ = [
    "CAPTURE_V2_SCHEMA_VERSION",
    "NUISANCE_FEATURE_NAMES",
    "HierarchicalCaptureCalibrator",
    "HierarchicalCaptureConfig",
    "TranscriptNuisanceFeatures",
    "evaluate_hierarchical_cross_platform_pair",
    "extract_transcript_nuisance_features",
    "fit_hierarchical_calibrators",
    "load_hierarchical_calibrator",
    "resolve_d037_forbidden_genes",
    "save_hierarchical_calibrator",
    "strip_ensembl_version",
]


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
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
    cleaned = _require_non_empty_str(chrom, "chromosome").strip()
    body = cleaned[3:] if cleaned.lower().startswith("chr") else cleaned
    if not body:
        raise ValueError(f"invalid chromosome: {chrom!r}")
    return f"chr{body.lower()}"


def _open_text_maybe_gz(path: Path) -> TextIO:
    with path.open("rb") as raw:
        magic = raw.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def strip_ensembl_version(identifier: str) -> str:
    """Return `identifier` with any trailing Ensembl `.version` suffix removed (e.g. `ENSG000001.12` -> `ENSG000001`)."""
    if not isinstance(identifier, str):
        raise ValueError(f"identifier must be a string, got {type(identifier).__name__}")
    cleaned = identifier.strip()
    if cleaned.startswith("ENS") and "." in cleaned:
        prefix, suffix = cleaned.rsplit(".", 1)
        if prefix and suffix.isdigit():
            return prefix
    return cleaned


def _normalize_forbidden_gene_ids(gene_ids: Sequence[str] | frozenset[str]) -> frozenset[str]:
    if isinstance(gene_ids, (str, bytes)):
        raise ValueError("forbidden_gene_ids must be a sequence or frozenset of gene ID strings, not a bare string")
    out: set[str] = set()
    for gid in gene_ids:
        cleaned = _require_non_empty_str(gid, "forbidden_gene_ids item").strip()
        out.add(cleaned)
        out.add(strip_ensembl_version(cleaned))
    return frozenset(out)


def _is_forbidden_gene(gene_id: str, normalized_forbidden: frozenset[str]) -> bool:
    if not normalized_forbidden:
        return False
    cleaned = gene_id.strip()
    return gene_id in normalized_forbidden or cleaned in normalized_forbidden or strip_ensembl_version(cleaned) in normalized_forbidden


def resolve_d037_forbidden_genes(
    confirmation_chromosomes: Sequence[str],
    reporting_gene_ids: Sequence[str],
    gene_chromosomes: Mapping[str, str],
) -> frozenset[str]:
    """Resolve exact and version-stripped `D037`-locked gene IDs on confirmation chromosomes or in M02 reporting genes."""
    if isinstance(confirmation_chromosomes, (str, bytes)):
        raise ValueError("confirmation_chromosomes must be a sequence of chromosome strings")
    if isinstance(reporting_gene_ids, (str, bytes)):
        raise ValueError("reporting_gene_ids must be a sequence of gene ID strings")
    if not isinstance(gene_chromosomes, Mapping):
        raise ValueError("gene_chromosomes must be a Mapping[str, str]")

    conf_chroms = frozenset(_normalize_chromosome(chrom) for chrom in confirmation_chromosomes)
    forbidden: set[str] = set()

    for gid, chrom in gene_chromosomes.items():
        cleaned_gid = _require_non_empty_str(gid, "gene_chromosomes key").strip()
        if not isinstance(chrom, str):
            raise ValueError(f"gene_chromosomes[{gid!r}] must be a string, got {type(chrom).__name__}")
        if not chrom.strip():
            continue
        if _normalize_chromosome(chrom) in conf_chroms:
            forbidden.add(cleaned_gid)
            forbidden.add(strip_ensembl_version(cleaned_gid))

    for gid in reporting_gene_ids:
        cleaned_gid = _require_non_empty_str(gid, "reporting_gene_ids item").strip()
        forbidden.add(cleaned_gid)
        forbidden.add(strip_ensembl_version(cleaned_gid))

    return frozenset(forbidden)


@dataclass(frozen=True)
class TranscriptNuisanceFeatures:
    """Sequence-derived technical capture nuisance features for one transcript.

    Invariants:
        - `transcript_id` and `gene_id` are non-empty strings.
        - `length > 0`.
        - `gc`, `gc5`, and `gc3` are finite floats in `[0.0, 1.0]`.
        - `internal_polya_density` is a finite float in `[0.0, 1.0]`.
    """

    transcript_id: str
    gene_id: str
    length: int
    gc: float
    gc5: float
    gc3: float
    internal_polya_density: float
    chromosome: str = ""

    def __post_init__(self) -> None:
        tx_id = _require_non_empty_str(self.transcript_id, "transcript_id")
        gid = _require_non_empty_str(self.gene_id, "gene_id")
        length = _require_int(self.length, "length", min_value=1)
        gc = _require_float(self.gc, "gc", min_value=0.0, max_value=1.0)
        gc5 = _require_float(self.gc5, "gc5", min_value=0.0, max_value=1.0)
        gc3 = _require_float(self.gc3, "gc3", min_value=0.0, max_value=1.0)
        polya = _require_float(self.internal_polya_density, "internal_polya_density", min_value=0.0, max_value=1.0)
        if not isinstance(self.chromosome, str):
            raise ValueError(f"chromosome must be a string, got {type(self.chromosome).__name__}")
        object.__setattr__(self, "transcript_id", tx_id)
        object.__setattr__(self, "gene_id", gid)
        object.__setattr__(self, "length", length)
        object.__setattr__(self, "gc", gc)
        object.__setattr__(self, "gc5", gc5)
        object.__setattr__(self, "gc3", gc3)
        object.__setattr__(self, "internal_polya_density", polya)


@dataclass(frozen=True)
class HierarchicalCaptureConfig:
    """Hyperparameters for hierarchical Empirical-Bayes capture calibration (`M12.5`).

    Invariants:
        - `0 < short_hinge_nt < long_hinge_nt`.
        - `ridge_lambda >= 0.0`, `eb_tau > 0.0`.
        - `0.0 < min_expr_prop < 1.0`, `min_gene_reads > 0.0`, `log_eps > 0.0`.
        - `0.0 < min_weight < max_weight`.
        - `max_isoforms_per_gene >= 2`.
        - `terminal_window_nt >= 1`, `polya_window_nt >= 1`, `0.0 < polya_min_a_fraction <= 1.0`.
    """

    short_hinge_nt: float = 700.0
    long_hinge_nt: float = 4000.0
    ridge_lambda: float = 1e-2
    eb_tau: float = 0.5
    min_expr_prop: float = 0.02
    min_gene_reads: float = 100.0
    log_eps: float = 1e-3
    min_weight: float = 0.1
    max_weight: float = 10.0
    max_isoforms_per_gene: int = 25
    terminal_window_nt: int = 250
    polya_window_nt: int = 20
    polya_min_a_fraction: float = 0.75

    def __post_init__(self) -> None:
        short_hinge = _require_float(self.short_hinge_nt, "short_hinge_nt", min_value=0.0, min_exclusive=True)
        long_hinge = _require_float(self.long_hinge_nt, "long_hinge_nt", min_value=short_hinge, min_exclusive=True)
        ridge = _require_float(self.ridge_lambda, "ridge_lambda", min_value=0.0)
        eb_tau = _require_float(self.eb_tau, "eb_tau", min_value=0.0, min_exclusive=True)
        min_expr = _require_float(
            self.min_expr_prop,
            "min_expr_prop",
            min_value=0.0,
            min_exclusive=True,
            max_value=1.0,
            max_exclusive=True,
        )
        min_reads = _require_float(self.min_gene_reads, "min_gene_reads", min_value=0.0, min_exclusive=True)
        log_eps = _require_float(self.log_eps, "log_eps", min_value=0.0, min_exclusive=True)
        min_w = _require_float(self.min_weight, "min_weight", min_value=0.0, min_exclusive=True)
        max_w = _require_float(self.max_weight, "max_weight", min_value=min_w, min_exclusive=True)
        max_iso = _require_int(self.max_isoforms_per_gene, "max_isoforms_per_gene", min_value=2)
        term_win = _require_int(self.terminal_window_nt, "terminal_window_nt", min_value=1)
        polya_win = _require_int(self.polya_window_nt, "polya_window_nt", min_value=1)
        polya_frac = _require_float(
            self.polya_min_a_fraction,
            "polya_min_a_fraction",
            min_value=0.0,
            min_exclusive=True,
            max_value=1.0,
        )
        object.__setattr__(self, "short_hinge_nt", short_hinge)
        object.__setattr__(self, "long_hinge_nt", long_hinge)
        object.__setattr__(self, "ridge_lambda", ridge)
        object.__setattr__(self, "eb_tau", eb_tau)
        object.__setattr__(self, "min_expr_prop", min_expr)
        object.__setattr__(self, "min_gene_reads", min_reads)
        object.__setattr__(self, "log_eps", log_eps)
        object.__setattr__(self, "min_weight", min_w)
        object.__setattr__(self, "max_weight", max_w)
        object.__setattr__(self, "max_isoforms_per_gene", max_iso)
        object.__setattr__(self, "terminal_window_nt", term_win)
        object.__setattr__(self, "polya_window_nt", polya_win)
        object.__setattr__(self, "polya_min_a_fraction", polya_frac)


def _build_feature_matrix(
    features: Sequence[TranscriptNuisanceFeatures],
    config: HierarchicalCaptureConfig,
) -> np.ndarray:
    n = len(features)
    mat = np.empty((n, len(NUISANCE_FEATURE_NAMES)), dtype=np.float64)
    if n == 0:
        return mat
    log_short = math.log(config.short_hinge_nt)
    log_long = math.log(config.long_hinge_nt)
    for idx, feat in enumerate(features):
        if not isinstance(feat, TranscriptNuisanceFeatures):
            raise ValueError(f"features[{idx}] must be TranscriptNuisanceFeatures, got {type(feat).__name__}")
        log_l = math.log(float(feat.length))
        mat[idx, 0] = log_l
        mat[idx, 1] = max(0.0, log_short - log_l)
        mat[idx, 2] = max(0.0, log_l - log_long)
        mat[idx, 3] = feat.gc
        mat[idx, 4] = feat.gc5 - feat.gc3
        mat[idx, 5] = feat.internal_polya_density
    return mat


def _validate_1d_array(
    arr: object,
    name: str,
    expected_len: int,
    *,
    strictly_positive: bool = False,
) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.ndim != 1 or raw.shape[0] != expected_len:
        raise ValueError(
            f"{name} must be a 1-D numeric array of shape ({expected_len},), got {raw.shape} ({raw.dtype})"
        )
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    if strictly_positive and np.any(out <= 0.0):
        raise ValueError(f"{name} must contain strictly positive values")
    return out


@dataclass(frozen=True)
class HierarchicalCaptureCalibrator:
    """Fitted hierarchical Empirical-Bayes platform capture efficiency model `w_t^(p) > 0`.

    Combines a Level-1 ridge prior over `NUISANCE_FEATURE_NAMES` with a Level-2 Empirical-Bayes
    shrunk per-transcript residual `u_t`. For unseen/novel transcripts (`n_t == 0`) or genes in
    `excluded_gene_ids` (`D037` locked genes), `u_t = 0.0` so prediction falls back cleanly to Level 1.
    """

    platform: PlatformType
    config: HierarchicalCaptureConfig
    feature_names: tuple[str, ...]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    level1_coef: np.ndarray
    level1_intercept: float
    level2_log_residuals: Mapping[str, float]
    level2_obs_counts: Mapping[str, int]
    excluded_gene_ids: frozenset[str]
    training_sample_ids: tuple[str, ...]

    def __post_init__(self) -> None:
        plat = _require_platform(self.platform, "platform")
        if not isinstance(self.config, HierarchicalCaptureConfig):
            raise ValueError(f"config must be HierarchicalCaptureConfig, got {type(self.config).__name__}")
        fnames = tuple(_require_non_empty_str(fn, "feature_names item") for fn in self.feature_names)
        if fnames != NUISANCE_FEATURE_NAMES:
            raise ValueError(f"feature_names must equal {NUISANCE_FEATURE_NAMES!r}, got {fnames!r}")
        p = len(fnames)
        fmean = _validate_1d_array(self.feature_mean, "feature_mean", p)
        fstd = _validate_1d_array(self.feature_std, "feature_std", p, strictly_positive=True)
        coef = _validate_1d_array(self.level1_coef, "level1_coef", p)
        intercept = _require_float(self.level1_intercept, "level1_intercept")

        if not isinstance(self.level2_log_residuals, Mapping):
            raise ValueError("level2_log_residuals must be a Mapping[str, float]")
        if not isinstance(self.level2_obs_counts, Mapping):
            raise ValueError("level2_obs_counts must be a Mapping[str, int]")
        clean_res: dict[str, float] = {}
        for k, v in sorted(self.level2_log_residuals.items()):
            clean_res[_require_non_empty_str(k, "level2_log_residuals key")] = _require_float(
                v, f"level2_log_residuals[{k!r}]"
            )
        clean_cnt: dict[str, int] = {}
        for k, v in sorted(self.level2_obs_counts.items()):
            clean_cnt[_require_non_empty_str(k, "level2_obs_counts key")] = _require_int(
                v, f"level2_obs_counts[{k!r}]", min_value=1
            )
        if set(clean_res.keys()) != set(clean_cnt.keys()):
            raise ValueError("level2_log_residuals and level2_obs_counts must have identical transcript keys")

        if isinstance(self.excluded_gene_ids, (str, bytes)):
            raise ValueError("excluded_gene_ids must be a collection of gene ID strings, not a bare string")
        clean_excl = frozenset(_require_non_empty_str(g, "excluded_gene_ids item").strip() for g in self.excluded_gene_ids)

        if isinstance(self.training_sample_ids, (str, bytes)):
            raise ValueError("training_sample_ids must be a tuple of sample ID strings, not a bare string")
        clean_train = tuple(_require_non_empty_str(s, "training_sample_ids item") for s in self.training_sample_ids)

        object.__setattr__(self, "platform", plat)
        object.__setattr__(self, "feature_names", fnames)
        object.__setattr__(self, "feature_mean", fmean)
        object.__setattr__(self, "feature_std", fstd)
        object.__setattr__(self, "level1_coef", coef)
        object.__setattr__(self, "level1_intercept", intercept)
        object.__setattr__(self, "level2_log_residuals", MappingProxyType(clean_res))
        object.__setattr__(self, "level2_obs_counts", MappingProxyType(clean_cnt))
        object.__setattr__(self, "excluded_gene_ids", clean_excl)
        object.__setattr__(self, "training_sample_ids", clean_train)

    def _normalized_excluded(self) -> frozenset[str]:
        if not self.excluded_gene_ids:
            return frozenset()
        return _normalize_forbidden_gene_ids(self.excluded_gene_ids)

    def level1_log_weights(
        self,
        features: Sequence[TranscriptNuisanceFeatures],
    ) -> np.ndarray:
        """Predict unclipped Level-1 sequence-feature prior log-weights `mu_t` for `features`."""
        if len(features) == 0:
            return np.zeros(0, dtype=np.float64)
        x = _build_feature_matrix(features, self.config)
        z = (x - self.feature_mean) / self.feature_std
        return np.asarray(self.level1_intercept + z @ self.level1_coef, dtype=np.float64)

    def capture_weights(
        self,
        transcript_ids: Sequence[str],
        features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
        *,
        gene_ids: Sequence[str] | None = None,
        allow_level2: bool = True,
    ) -> np.ndarray:
        """Predict strictly positive finite capture weights `w_t in [min_weight, max_weight]`.

        Sign convention matches `PlatformCaptureCalibrator`: `w_t = observed / reference`, so
        multiplying `ReadLikelihoods` column `k` by `w_k` makes EM infer `pi_k proportional to c_k / w_k`.
        When `allow_level2=False`, or `transcript_id` is unseen, or its `gene_id` (exact or
        version-stripped) is in `excluded_gene_ids`, Level-2 residual is forced to `0.0`.
        """
        allow_l2 = _require_bool(allow_level2, "allow_level2")
        n = len(transcript_ids)
        if gene_ids is not None and len(gene_ids) != n:
            raise ValueError(f"gene_ids length ({len(gene_ids)}) must match transcript_ids length ({n})")
        if n == 0:
            return np.zeros(0, dtype=np.float64)

        excluded_norm = self._normalized_excluded()
        mu = np.zeros(n, dtype=np.float64)
        u = np.zeros(n, dtype=np.float64)

        feat_indices: list[int] = []
        feat_items: list[TranscriptNuisanceFeatures] = []

        for idx, tx_id in enumerate(transcript_ids):
            tx = _require_non_empty_str(tx_id, f"transcript_ids[{idx}]")
            feat = features_by_transcript.get(tx) if features_by_transcript is not None else None
            if feat is not None:
                if not isinstance(feat, TranscriptNuisanceFeatures):
                    raise ValueError(
                        f"features_by_transcript[{tx!r}] must be TranscriptNuisanceFeatures, got {type(feat).__name__}"
                    )
                feat_indices.append(idx)
                feat_items.append(feat)

            blocked = not allow_l2
            if not blocked and gene_ids is not None:
                gid = _require_non_empty_str(gene_ids[idx], f"gene_ids[{idx}]")
                if _is_forbidden_gene(gid, excluded_norm):
                    blocked = True
            if not blocked and feat is not None and _is_forbidden_gene(feat.gene_id, excluded_norm):
                blocked = True
            if not blocked:
                u[idx] = float(self.level2_log_residuals.get(tx, 0.0))

        if feat_items:
            mu[feat_indices] = self.level1_log_weights(feat_items)

        log_w = mu + u
        log_min = math.log(self.config.min_weight)
        log_max = math.log(self.config.max_weight)
        weights = np.exp(np.clip(log_w, log_min, log_max))
        return np.clip(weights, self.config.min_weight, self.config.max_weight)

    def calibrate_likelihoods(
        self,
        record: ReadLikelihoods,
        transcript_ids: Sequence[str],
        features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
        *,
        allow_level2: bool = True,
    ) -> ReadLikelihoods:
        """Return a new `ReadLikelihoods` with columns scaled by `capture_weights(...)` (canonical CSR).

        Raises:
            ValueError: If `len(transcript_ids) != record.n_isoforms`.
        """
        if len(transcript_ids) != record.n_isoforms:
            raise ValueError(
                f"transcript_ids length ({len(transcript_ids)}) must match record.n_isoforms ({record.n_isoforms})"
            )
        gene_ids = (record.gene_id,) * record.n_isoforms
        weights = self.capture_weights(
            transcript_ids,
            features_by_transcript,
            gene_ids=gene_ids,
            allow_level2=allow_level2,
        )
        scaled = record.a.copy()
        if scaled.nnz > 0:
            scaled.data = scaled.data * weights[scaled.indices]
        return ReadLikelihoods(
            gene_id=record.gene_id,
            sample_id=record.sample_id,
            time=record.time,
            replicate=record.replicate,
            a=scaled,
        )

    def audit_no_forbidden_genes(
        self,
        transcript_to_gene: Mapping[str, str],
        forbidden_gene_ids: Sequence[str] | frozenset[str] | None = None,
    ) -> tuple[str, ...]:
        """Return sorted tuple of any `level2_log_residuals` transcripts belonging to forbidden genes (empty == clean)."""
        if not isinstance(transcript_to_gene, Mapping):
            raise ValueError("transcript_to_gene must be a Mapping[str, str]")
        target_forbidden = (
            self._normalized_excluded()
            if forbidden_gene_ids is None
            else _normalize_forbidden_gene_ids(forbidden_gene_ids)
        )
        if not target_forbidden or not self.level2_log_residuals:
            return ()

        violations: list[str] = []
        for tx_id in sorted(self.level2_log_residuals.keys()):
            gid = transcript_to_gene.get(tx_id)
            if gid is None:
                gid = transcript_to_gene.get(strip_ensembl_version(tx_id))
            if gid is not None and _is_forbidden_gene(gid, target_forbidden):
                violations.append(tx_id)
        return tuple(violations)


def _compute_internal_polya_density(seq: str, polya_window_nt: int, polya_min_a_fraction: float) -> float:
    if len(seq) <= polya_window_nt:
        return 0.0
    body = seq[:-polya_window_nt]
    if len(body) < polya_window_nt:
        return 0.0
    arr = np.frombuffer(body.encode("ascii", errors="replace"), dtype=np.uint8)
    is_a = (arr == ord("A")).astype(np.int32)
    csum = np.empty(is_a.size + 1, dtype=np.int32)
    csum[0] = 0
    np.cumsum(is_a, out=csum[1:])
    window_a_counts = csum[polya_window_nt:] - csum[:-polya_window_nt]
    hits = int(np.count_nonzero((window_a_counts / float(polya_window_nt)) >= polya_min_a_fraction))
    return float(hits) / float(window_a_counts.size)


def _parse_fasta_header_ids(header_line: str) -> tuple[str, str]:
    body = header_line[1:].strip()
    if not body:
        raise ValueError("empty FASTA header")
    tokens = body.split()
    pipe_parts = tokens[0].split("|")
    tx_id = pipe_parts[0].strip()
    if not tx_id:
        raise ValueError(f"empty transcript_id in FASTA header: {header_line!r}")
    if len(pipe_parts) >= 2 and pipe_parts[1].strip():
        return tx_id, pipe_parts[1].strip()
    for tok in tokens[1:]:
        if "=" in tok or ":" in tok:
            sep = "=" if "=" in tok else ":"
            k, v = tok.split(sep, 1)
            if k.strip().lower() in ("gene", "gene_id") and v.strip():
                return tx_id, v.strip()
    return tx_id, tx_id


def extract_transcript_nuisance_features(
    fasta_path: str | Path,
    *,
    terminal_window_nt: int = 250,
    polya_window_nt: int = 20,
    polya_min_a_fraction: float = 0.75,
    gene_chromosomes: Mapping[str, str] | None = None,
) -> dict[str, TranscriptNuisanceFeatures]:
    """Parse plain or gzipped transcript FASTA and extract `TranscriptNuisanceFeatures` per transcript ID.

    Supports GENCODE pipe headers (`tid|gid|...`) and single-token spike-in headers (`tid`).
    Internal poly(A) density excludes the terminal 3' `polya_window_nt` bases to avoid conflating
    canonical 3' poly(A) tails with internal A-rich priming tracts.
    """
    term_win = _require_int(terminal_window_nt, "terminal_window_nt", min_value=1)
    polya_win = _require_int(polya_window_nt, "polya_window_nt", min_value=1)
    polya_frac = _require_float(
        polya_min_a_fraction,
        "polya_min_a_fraction",
        min_value=0.0,
        min_exclusive=True,
        max_value=1.0,
    )

    chrom_exact: dict[str, str] = {}
    chrom_stripped: dict[str, str] = {}
    if gene_chromosomes is not None:
        if not isinstance(gene_chromosomes, Mapping):
            raise ValueError("gene_chromosomes must be a Mapping[str, str] or None")
        for gid, chrom in gene_chromosomes.items():
            cleaned_gid = _require_non_empty_str(gid, "gene_chromosomes key").strip()
            if not isinstance(chrom, str):
                raise ValueError(f"gene_chromosomes[{gid!r}] must be a string, got {type(chrom).__name__}")
            cleaned_chrom = chrom.strip()
            chrom_exact[cleaned_gid] = cleaned_chrom
            chrom_stripped.setdefault(strip_ensembl_version(cleaned_gid), cleaned_chrom)

    fa_path = Path(fasta_path)
    features_by_tx: dict[str, TranscriptNuisanceFeatures] = {}
    current_ids: tuple[str, str] | None = None
    seq_chunks: list[str] = []

    def _flush() -> None:
        if current_ids is None:
            return
        tx_id, gene_id = current_ids
        seq = "".join(seq_chunks).upper()
        if not seq:
            raise ValueError(f"FASTA record {tx_id!r} in {fa_path} has empty sequence")
        if tx_id in features_by_tx:
            raise ValueError(f"duplicate transcript_id {tx_id!r} in FASTA {fa_path}")
        length = len(seq)
        gc = float(seq.count("G") + seq.count("C")) / float(length)
        w5 = seq[:term_win]
        w3 = seq[-term_win:]
        gc5 = float(w5.count("G") + w5.count("C")) / float(len(w5))
        gc3 = float(w3.count("G") + w3.count("C")) / float(len(w3))
        polya_density = _compute_internal_polya_density(seq, polya_win, polya_frac)

        chrom = chrom_exact.get(gene_id, "")
        if not chrom:
            stripped_gid = strip_ensembl_version(gene_id)
            chrom = chrom_exact.get(stripped_gid, chrom_stripped.get(stripped_gid, ""))

        features_by_tx[tx_id] = TranscriptNuisanceFeatures(
            transcript_id=tx_id,
            gene_id=gene_id,
            length=length,
            gc=gc,
            gc5=gc5,
            gc3=gc3,
            internal_polya_density=polya_density,
            chromosome=chrom,
        )

    with _open_text_maybe_gz(fa_path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                try:
                    current_ids = _parse_fasta_header_ids(line)
                except ValueError as exc:
                    raise ValueError(f"malformed FASTA header at {fa_path}:{lineno}: {exc}") from exc
                seq_chunks = []
            else:
                if current_ids is None:
                    raise ValueError(f"malformed FASTA at {fa_path}:{lineno}: sequence before first header")
                seq_chunks.append("".join(line.split()))
        _flush()

    if not features_by_tx:
        raise ValueError(f"empty transcript FASTA: {fa_path}")
    return features_by_tx


def _validate_train_split_roles(
    counts_by_context: Mapping[str, Mapping[PlatformType, Mapping[str, Mapping[str, float]]]],
    sample_split_roles: Mapping[str, SplitRole],
    sample_id_map: Mapping[tuple[str, PlatformType], str] | None,
) -> dict[PlatformType, set[str]]:
    if not isinstance(sample_split_roles, Mapping):
        raise ValueError("sample_split_roles must be a Mapping[str, SplitRole]")
    sample_ids_by_platform: dict[PlatformType, set[str]] = {}

    for ctx, plat_map in counts_by_context.items():
        ctx_clean = _require_non_empty_str(ctx, "context_id")
        if not isinstance(plat_map, Mapping):
            raise ValueError(f"counts_by_context[{ctx_clean!r}] must be a mapping by platform")

        if not plat_map:
            if ctx_clean not in sample_split_roles:
                raise ValueError(f"split-leakage guard: context {ctx_clean!r} is missing from sample_split_roles")
            role = sample_split_roles[ctx_clean]
            if role != "train":
                raise ValueError(
                    f"split-leakage guard: context {ctx_clean!r} has non-train role {role!r}; "
                    "calibrators may only be fitted on 'train' samples"
                )
            continue

        for plat_raw, gene_map in plat_map.items():
            plat = _require_platform(plat_raw, "platform")
            if sample_id_map is not None and (ctx_clean, plat) in sample_id_map:
                sid = _require_non_empty_str(sample_id_map[(ctx_clean, plat)], f"sample_id_map[({ctx_clean!r}, {plat!r})]")
                if ctx_clean in sample_split_roles and sample_split_roles[ctx_clean] != "train":
                    raise ValueError(
                        f"split-leakage guard: context {ctx_clean!r} has non-train role {sample_split_roles[ctx_clean]!r}; "
                        "calibrators may only be fitted on 'train' samples"
                    )
            else:
                sid = ctx_clean

            if sid not in sample_split_roles:
                raise ValueError(f"split-leakage guard: sample {sid!r} is missing from sample_split_roles")
            role = sample_split_roles[sid]
            if role != "train":
                raise ValueError(
                    f"split-leakage guard: sample {sid!r} has non-train role {role!r}; "
                    "calibrators may only be fitted on 'train' samples"
                )
            sample_ids_by_platform.setdefault(plat, set()).add(sid)

            if not isinstance(gene_map, Mapping):
                raise ValueError(f"counts_by_context[{ctx_clean!r}][{plat!r}] must be a mapping by gene")
            for gid, tx_map in gene_map.items():
                _require_non_empty_str(gid, "gene_id")
                if not isinstance(tx_map, Mapping):
                    raise ValueError(f"counts for gene {gid!r} in ({ctx_clean!r}, {plat!r}) must be a mapping")
                for tx_id, count in tx_map.items():
                    _require_non_empty_str(tx_id, "transcript_id")
                    _require_float(count, f"count[{ctx_clean!r}][{plat!r}][{gid!r}][{tx_id!r}]", min_value=0.0)

    return sample_ids_by_platform


def _fit_level1_ridge(
    x: np.ndarray,
    y: np.ndarray,
    ridge_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    p = len(NUISANCE_FEATURE_NAMES)
    if x.shape[0] < 4:
        return (
            np.zeros(p, dtype=np.float64),
            np.ones(p, dtype=np.float64),
            np.zeros(p, dtype=np.float64),
            0.0,
        )
    feature_mean = np.mean(x, axis=0)
    raw_std = np.std(x, axis=0)
    feature_std = np.where(raw_std > _STD_EPS, raw_std, 1.0)
    z = (x - feature_mean) / feature_std

    y_mean = float(np.mean(y))
    z_mean = np.mean(z, axis=0)
    z_c = z - z_mean
    y_c = y - y_mean
    gram = z_c.T @ z_c + ridge_lambda * np.eye(p, dtype=np.float64)
    rhs = z_c.T @ y_c
    if ridge_lambda > 0.0:
        coef = np.linalg.solve(gram, rhs)
    else:
        coef, _, _, _ = np.linalg.lstsq(gram, rhs, rcond=None)
    intercept = float(y_mean - float(z_mean @ coef))
    return feature_mean, feature_std, np.asarray(coef, dtype=np.float64), intercept


def _extract_gene_paired_obs(
    plat_map: Mapping[PlatformType, Mapping[str, Mapping[str, float]]],
    platforms: Sequence[PlatformType],
    gene_id: str,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
    excluded_genes: frozenset[str],
    cfg: HierarchicalCaptureConfig,
) -> list[tuple[PlatformType, str, float]] | None:
    if _is_forbidden_gene(gene_id, excluded_genes):
        return None
    tx_union: set[str] = set()
    for p in platforms:
        tx_union.update(plat_map[p][gene_id].keys())
    tx_ids = sorted(tx_union)
    k = len(tx_ids)
    if k < 2 or k > cfg.max_isoforms_per_gene:
        return None
    if features_by_transcript is not None and any(
        (tx in features_by_transcript and _is_forbidden_gene(features_by_transcript[tx].gene_id, excluded_genes))
        for tx in tx_ids
    ):
        return None

    counts_mat = np.empty((len(platforms), k), dtype=np.float64)
    for p_idx, p in enumerate(platforms):
        g_counts = plat_map[p][gene_id]
        row = np.array([float(g_counts.get(tx, 0.0)) for tx in tx_ids], dtype=np.float64)
        total = float(np.sum(row))
        if total < cfg.min_gene_reads:
            return None
        counts_mat[p_idx] = row / total

    log_p = np.log(counts_mat + cfg.log_eps)
    log_ref = np.mean(log_p, axis=0)
    expr_indices = np.flatnonzero(np.max(counts_mat, axis=0) >= cfg.min_expr_prop)
    if expr_indices.size == 0:
        return None

    out: list[tuple[PlatformType, str, float]] = []
    for p_idx, p in enumerate(platforms):
        for tx_idx in expr_indices:
            out.append((p, tx_ids[int(tx_idx)], float(log_p[p_idx, tx_idx] - log_ref[tx_idx])))
    return out


def _collect_paired_log_capture_obs(
    counts_by_context: Mapping[str, Mapping[PlatformType, Mapping[str, Mapping[str, float]]]],
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
    excluded_genes: frozenset[str],
    cfg: HierarchicalCaptureConfig,
) -> tuple[dict[PlatformType, list[tuple[str, float]]], int]:
    obs_by_platform: dict[PlatformType, list[tuple[str, float]]] = {}
    eligible_shared_genes = 0

    for ctx in sorted(counts_by_context.keys()):
        plat_map = counts_by_context[ctx]
        platforms = sorted(plat_map.keys())
        if len(platforms) < 2:
            continue
        shared_gene_keys = sorted(set.intersection(*(set(plat_map[p].keys()) for p in platforms)))
        for gene_id in shared_gene_keys:
            gene_obs = _extract_gene_paired_obs(plat_map, platforms, gene_id, features_by_transcript, excluded_genes, cfg)
            if gene_obs is None:
                continue
            eligible_shared_genes += 1
            for p, tx_id, y_val in gene_obs:
                obs_by_platform.setdefault(p, []).append((tx_id, y_val))

    return obs_by_platform, eligible_shared_genes


def _fit_platform_calibrator(
    plat: PlatformType,
    p_obs: Sequence[tuple[str, float]],
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None,
    excluded_genes: frozenset[str],
    training_sample_ids: tuple[str, ...],
    cfg: HierarchicalCaptureConfig,
) -> HierarchicalCaptureCalibrator:
    feat_rows: list[TranscriptNuisanceFeatures] = []
    y_feat_list: list[float] = []
    if features_by_transcript is not None:
        for tx_id, y_val in p_obs:
            feat = features_by_transcript.get(tx_id)
            if feat is not None:
                if not isinstance(feat, TranscriptNuisanceFeatures):
                    raise ValueError(
                        f"features_by_transcript[{tx_id!r}] must be TranscriptNuisanceFeatures, "
                        f"got {type(feat).__name__}"
                    )
                feat_rows.append(feat)
                y_feat_list.append(y_val)

    x_mat = _build_feature_matrix(feat_rows, cfg)
    y_arr = np.asarray(y_feat_list, dtype=np.float64)
    feature_mean, feature_std, level1_coef, level1_intercept = _fit_level1_ridge(x_mat, y_arr, cfg.ridge_lambda)

    grouped_y: dict[str, list[float]] = {}
    for tx_id, y_val in p_obs:
        grouped_y.setdefault(tx_id, []).append(y_val)

    sorted_txs = sorted(grouped_y.keys())
    mu_by_tx: dict[str, float] = {}
    if features_by_transcript is not None:
        present_txs = [tx for tx in sorted_txs if tx in features_by_transcript]
        if present_txs:
            x_tx = _build_feature_matrix([features_by_transcript[tx] for tx in present_txs], cfg)
            z_tx = (x_tx - feature_mean) / feature_std
            mu_vals = level1_intercept + z_tx @ level1_coef
            for tx, mu_val in zip(present_txs, mu_vals, strict=True):
                mu_by_tx[tx] = float(mu_val)

    level2_residuals: dict[str, float] = {}
    level2_counts: dict[str, int] = {}
    for tx_id in sorted_txs:
        ys = grouped_y[tx_id]
        n_t = len(ys)
        r_bar = float(np.mean(ys)) - mu_by_tx.get(tx_id, 0.0)
        level2_residuals[tx_id] = float((float(n_t) / (float(n_t) + cfg.eb_tau)) * r_bar)
        level2_counts[tx_id] = n_t

    return HierarchicalCaptureCalibrator(
        platform=plat,
        config=cfg,
        feature_names=NUISANCE_FEATURE_NAMES,
        feature_mean=feature_mean,
        feature_std=feature_std,
        level1_coef=level1_coef,
        level1_intercept=level1_intercept,
        level2_log_residuals=level2_residuals,
        level2_obs_counts=level2_counts,
        excluded_gene_ids=excluded_genes,
        training_sample_ids=training_sample_ids,
    )


def fit_hierarchical_calibrators(
    counts_by_context: Mapping[str, Mapping[PlatformType, Mapping[str, Mapping[str, float]]]],
    *,
    sample_split_roles: Mapping[str, SplitRole],
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
    forbidden_gene_ids: Sequence[str] | frozenset[str] = (),
    sample_id_map: Mapping[tuple[str, PlatformType], str] | None = None,
    config: HierarchicalCaptureConfig | None = None,
) -> dict[PlatformType, HierarchicalCaptureCalibrator]:
    """Fit per-platform `HierarchicalCaptureCalibrator` models strictly on `train`-split contexts.

    Args:
        counts_by_context: Nested mapping `context_id -> platform -> gene_id -> transcript_id -> count`.
        sample_split_roles: Authoritative split roles; every training context (and mapped sample ID
            if `sample_id_map` is provided) must have role `"train"`.
        features_by_transcript: Optional sequence-feature map for Level-1 ridge prior.
        forbidden_gene_ids: Gene IDs (exact or Ensembl base) excluded from BOTH Level-1 and Level-2 fitting.
        sample_id_map: Optional `(context_id, platform) -> manifest sample_id` map checked against `sample_split_roles`.
        config: Optional `HierarchicalCaptureConfig`.

    Raises:
        ValueError: Empty `counts_by_context`, any non-`"train"` or missing split role (leakage guard),
            invalid platform key, negative/non-finite counts, or zero eligible shared training genes.
    """
    if not isinstance(counts_by_context, Mapping) or not counts_by_context:
        raise ValueError("counts_by_context must be a non-empty mapping")
    cfg = config if config is not None else HierarchicalCaptureConfig()
    if not isinstance(cfg, HierarchicalCaptureConfig):
        raise ValueError(f"config must be HierarchicalCaptureConfig, got {type(cfg).__name__}")

    sample_ids_by_platform = _validate_train_split_roles(counts_by_context, sample_split_roles, sample_id_map)
    excluded_genes = _normalize_forbidden_gene_ids(forbidden_gene_ids)
    obs_by_platform, eligible_shared_genes = _collect_paired_log_capture_obs(
        counts_by_context, features_by_transcript, excluded_genes, cfg
    )
    if eligible_shared_genes == 0 or not obs_by_platform:
        raise ValueError(
            "zero eligible shared training genes across multi-platform training contexts "
            f"(min_gene_reads={cfg.min_gene_reads}, min_expr_prop={cfg.min_expr_prop}, "
            f"max_isoforms_per_gene={cfg.max_isoforms_per_gene})"
        )

    return {
        plat: _fit_platform_calibrator(
            plat,
            obs_by_platform[plat],
            features_by_transcript,
            excluded_genes,
            tuple(sorted(sample_ids_by_platform.get(plat, set()))),
            cfg,
        )
        for plat in sorted(obs_by_platform.keys())
    }


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 1.0 if bool(np.allclose(x, y)) else 0.0
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx == 0.0 or ny == 0.0:
        return 1.0 if bool(np.allclose(x, y)) else 0.0
    return float(np.clip(float(np.dot(xc, yc) / (nx * ny)), -1.0, 1.0))


def evaluate_hierarchical_cross_platform_pair(
    split_name: str,
    platform_a: PlatformType,
    platform_b: PlatformType,
    records_a: Mapping[str, ReadLikelihoods],
    records_b: Mapping[str, ReadLikelihoods],
    gene_to_transcripts_a: Mapping[str, Sequence[str]],
    gene_to_transcripts_b: Mapping[str, Sequence[str]],
    calibrator_a: HierarchicalCaptureCalibrator | None,
    calibrator_b: HierarchicalCaptureCalibrator | None,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
    *,
    allow_level2: bool = True,
    em_config: RegularizedEMConfig | None = None,
    max_mae: float = 0.02,
) -> CrossPlatformPairResult:
    """Compare regularized-EM isoform proportions across two platforms before/after hierarchical calibration.

    Raises:
        ValueError: No shared genes with matching ordered transcript IDs, or `max_mae <= 0`.
    """
    split_clean = _require_non_empty_str(split_name, "split_name")
    plat_a = _require_platform(platform_a, "platform_a")
    plat_b = _require_platform(platform_b, "platform_b")
    allow_l2 = _require_bool(allow_level2, "allow_level2")
    max_mae_f = _require_float(max_mae, "max_mae", min_value=0.0, min_exclusive=True)

    if calibrator_a is not None:
        if not isinstance(calibrator_a, HierarchicalCaptureCalibrator):
            raise ValueError(f"calibrator_a must be HierarchicalCaptureCalibrator or None, got {type(calibrator_a).__name__}")
        if calibrator_a.platform != plat_a:
            raise ValueError(f"calibrator_a.platform ({calibrator_a.platform!r}) != platform_a ({plat_a!r})")
    if calibrator_b is not None:
        if not isinstance(calibrator_b, HierarchicalCaptureCalibrator):
            raise ValueError(f"calibrator_b must be HierarchicalCaptureCalibrator or None, got {type(calibrator_b).__name__}")
        if calibrator_b.platform != plat_b:
            raise ValueError(f"calibrator_b.platform ({calibrator_b.platform!r}) != platform_b ({plat_b!r})")

    shared_genes: list[tuple[str, tuple[str, ...]]] = []
    for gene_id in sorted(set(records_a.keys()) & set(records_b.keys())):
        if gene_id not in gene_to_transcripts_a or gene_id not in gene_to_transcripts_b:
            continue
        rec_a = records_a[gene_id]
        rec_b = records_b[gene_id]
        txs_a = tuple(gene_to_transcripts_a[gene_id])
        txs_b = tuple(gene_to_transcripts_b[gene_id])
        if len(txs_a) != rec_a.n_isoforms:
            raise ValueError(
                f"gene_to_transcripts_a[{gene_id!r}] length ({len(txs_a)}) != records_a[{gene_id!r}].n_isoforms ({rec_a.n_isoforms})"
            )
        if len(txs_b) != rec_b.n_isoforms:
            raise ValueError(
                f"gene_to_transcripts_b[{gene_id!r}] length ({len(txs_b)}) != records_b[{gene_id!r}].n_isoforms ({rec_b.n_isoforms})"
            )
        if txs_a == txs_b and rec_a.n_isoforms == rec_b.n_isoforms:
            shared_genes.append((gene_id, txs_a))

    if not shared_genes:
        raise ValueError(
            f"no shared genes with matching ordered transcript IDs between {plat_a} and {plat_b} in split {split_clean!r}"
        )

    raw_a_parts: list[np.ndarray] = []
    raw_b_parts: list[np.ndarray] = []
    cal_a_parts: list[np.ndarray] = []
    cal_b_parts: list[np.ndarray] = []
    n_isoforms_evaluated = 0

    for gene_id, txs in shared_genes:
        rec_a = records_a[gene_id]
        rec_b = records_b[gene_id]
        k = len(txs)
        gene_ids_vec = (gene_id,) * k

        raw_res_a = fit_regularized_phase2_em(rec_a, config=em_config)
        raw_res_b = fit_regularized_phase2_em(rec_b, config=em_config)
        raw_a_parts.append(raw_res_a.pi)
        raw_b_parts.append(raw_res_b.pi)

        if calibrator_a is not None:
            weights_a = calibrator_a.capture_weights(
                txs,
                features_by_transcript,
                gene_ids=gene_ids_vec,
                allow_level2=allow_l2,
            )
            cal_res_a = fit_regularized_phase2_em(rec_a, config=em_config, capture_weights=weights_a)
        else:
            cal_res_a = raw_res_a

        if calibrator_b is not None:
            weights_b = calibrator_b.capture_weights(
                txs,
                features_by_transcript,
                gene_ids=gene_ids_vec,
                allow_level2=allow_l2,
            )
            cal_res_b = fit_regularized_phase2_em(rec_b, config=em_config, capture_weights=weights_b)
        else:
            cal_res_b = raw_res_b

        cal_a_parts.append(cal_res_a.pi)
        cal_b_parts.append(cal_res_b.pi)
        n_isoforms_evaluated += k

    raw_a_all = np.concatenate(raw_a_parts)
    raw_b_all = np.concatenate(raw_b_parts)
    cal_a_all = np.concatenate(cal_a_parts)
    cal_b_all = np.concatenate(cal_b_parts)

    raw_mae = float(np.mean(np.abs(raw_a_all - raw_b_all)))
    calibrated_mae = float(np.mean(np.abs(cal_a_all - cal_b_all)))
    raw_pearson_r = _pearson_r(raw_a_all, raw_b_all)
    calibrated_pearson_r = _pearson_r(cal_a_all, cal_b_all)

    return CrossPlatformPairResult(
        split_name=split_clean,
        platform_a=plat_a,
        platform_b=plat_b,
        n_genes=len(shared_genes),
        n_isoforms_evaluated=n_isoforms_evaluated,
        raw_mae=raw_mae,
        calibrated_mae=calibrated_mae,
        raw_pearson_r=raw_pearson_r,
        calibrated_pearson_r=calibrated_pearson_r,
        passed=bool(calibrated_mae < max_mae_f),
    )


def _config_to_dict(cfg: HierarchicalCaptureConfig) -> dict[str, Any]:
    return {
        "short_hinge_nt": cfg.short_hinge_nt,
        "long_hinge_nt": cfg.long_hinge_nt,
        "ridge_lambda": cfg.ridge_lambda,
        "eb_tau": cfg.eb_tau,
        "min_expr_prop": cfg.min_expr_prop,
        "min_gene_reads": cfg.min_gene_reads,
        "log_eps": cfg.log_eps,
        "min_weight": cfg.min_weight,
        "max_weight": cfg.max_weight,
        "max_isoforms_per_gene": cfg.max_isoforms_per_gene,
        "terminal_window_nt": cfg.terminal_window_nt,
        "polya_window_nt": cfg.polya_window_nt,
        "polya_min_a_fraction": cfg.polya_min_a_fraction,
    }


def _calibrator_to_dict(cal: HierarchicalCaptureCalibrator) -> dict[str, Any]:
    return {
        "platform": cal.platform,
        "config": _config_to_dict(cal.config),
        "feature_names": list(cal.feature_names),
        "feature_mean": [float(v) for v in cal.feature_mean.tolist()],
        "feature_std": [float(v) for v in cal.feature_std.tolist()],
        "level1_coef": [float(v) for v in cal.level1_coef.tolist()],
        "level1_intercept": float(cal.level1_intercept),
        "level2_log_residuals": {k: float(v) for k, v in sorted(cal.level2_log_residuals.items())},
        "level2_obs_counts": {k: int(v) for k, v in sorted(cal.level2_obs_counts.items())},
        "excluded_gene_ids": sorted(cal.excluded_gene_ids),
        "training_sample_ids": list(cal.training_sample_ids),
    }


def save_hierarchical_calibrator(
    path: str | Path,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator],
) -> str:
    """Persist a platform map of `HierarchicalCaptureCalibrator` objects as canonical UTF-8 JSON; return SHA-256 digest."""
    if not isinstance(calibrators, Mapping) or not calibrators:
        raise ValueError("calibrators must be a non-empty Mapping[PlatformType, HierarchicalCaptureCalibrator]")

    serialized_calibrators: dict[str, dict[str, Any]] = {}
    for plat_key in sorted(calibrators.keys()):
        plat = _require_platform(plat_key, "platform")
        cal = calibrators[plat_key]
        if not isinstance(cal, HierarchicalCaptureCalibrator):
            raise ValueError(
                f"calibrators[{plat!r}] must be HierarchicalCaptureCalibrator, got {type(cal).__name__}"
            )
        if cal.platform != plat:
            raise ValueError(f"calibrators[{plat!r}].platform ({cal.platform!r}) does not match key {plat!r}")
        serialized_calibrators[plat] = _calibrator_to_dict(cal)

    payload = {
        "schema_version": CAPTURE_V2_SCHEMA_VERSION,
        "calibrators": serialized_calibrators,
    }
    serialized = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    encoded = serialized.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(encoded)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise

    return digest


def _require_json_mapping(obj: object, name: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return obj


def _require_json_list(obj: object, name: str) -> list[Any]:
    if not isinstance(obj, list):
        raise ValueError(f"{name} must be a JSON list")
    return obj


def _require_key(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ValueError(f"missing required key {key!r} in {context}")
    return mapping[key]


def _parse_float_list(raw: object, name: str) -> np.ndarray:
    items = _require_json_list(raw, name)
    vals = [_require_float(v, f"{name}[{i}]") for i, v in enumerate(items)]
    return np.asarray(vals, dtype=np.float64)


def load_hierarchical_calibrator(
    path: str | Path,
) -> dict[PlatformType, HierarchicalCaptureCalibrator]:
    """Load and validate a persisted `HierarchicalCaptureCalibrator` JSON bundle."""
    in_path = Path(path)
    raw_text = in_path.read_text(encoding="utf-8")
    try:
        raw_obj = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"failed to parse HierarchicalCaptureCalibrator JSON at {in_path}: {exc}") from exc

    root = _require_json_mapping(raw_obj, "root")
    schema_version = _require_non_empty_str(_require_key(root, "schema_version", "root"), "schema_version")
    if schema_version != CAPTURE_V2_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported HierarchicalCaptureCalibrator schema_version {schema_version!r}; "
            f"expected {CAPTURE_V2_SCHEMA_VERSION!r}"
        )

    cal_map = _require_json_mapping(_require_key(root, "calibrators", "root"), "calibrators")
    if not cal_map:
        raise ValueError("calibrators JSON object must be non-empty")

    loaded: dict[PlatformType, HierarchicalCaptureCalibrator] = {}
    for plat_key, raw_entry in cal_map.items():
        plat = _require_platform(plat_key, "platform")
        ctx = f"calibrators[{plat!r}]"
        entry = _require_json_mapping(raw_entry, ctx)
        entry_plat = _require_platform(_require_key(entry, "platform", ctx), f"{ctx}.platform")
        if entry_plat != plat:
            raise ValueError(f"{ctx}.platform ({entry_plat!r}) does not match key {plat!r}")

        cfg_map = _require_json_mapping(_require_key(entry, "config", ctx), f"{ctx}.config")
        cfg = HierarchicalCaptureConfig(
            short_hinge_nt=_require_key(cfg_map, "short_hinge_nt", f"{ctx}.config"),
            long_hinge_nt=_require_key(cfg_map, "long_hinge_nt", f"{ctx}.config"),
            ridge_lambda=_require_key(cfg_map, "ridge_lambda", f"{ctx}.config"),
            eb_tau=_require_key(cfg_map, "eb_tau", f"{ctx}.config"),
            min_expr_prop=_require_key(cfg_map, "min_expr_prop", f"{ctx}.config"),
            min_gene_reads=_require_key(cfg_map, "min_gene_reads", f"{ctx}.config"),
            log_eps=_require_key(cfg_map, "log_eps", f"{ctx}.config"),
            min_weight=_require_key(cfg_map, "min_weight", f"{ctx}.config"),
            max_weight=_require_key(cfg_map, "max_weight", f"{ctx}.config"),
            max_isoforms_per_gene=_require_key(cfg_map, "max_isoforms_per_gene", f"{ctx}.config"),
            terminal_window_nt=_require_key(cfg_map, "terminal_window_nt", f"{ctx}.config"),
            polya_window_nt=_require_key(cfg_map, "polya_window_nt", f"{ctx}.config"),
            polya_min_a_fraction=_require_key(cfg_map, "polya_min_a_fraction", f"{ctx}.config"),
        )

        fnames_raw = _require_json_list(_require_key(entry, "feature_names", ctx), f"{ctx}.feature_names")
        fnames = tuple(_require_non_empty_str(v, f"{ctx}.feature_names[{i}]") for i, v in enumerate(fnames_raw))
        fmean = _parse_float_list(_require_key(entry, "feature_mean", ctx), f"{ctx}.feature_mean")
        fstd = _parse_float_list(_require_key(entry, "feature_std", ctx), f"{ctx}.feature_std")
        coef = _parse_float_list(_require_key(entry, "level1_coef", ctx), f"{ctx}.level1_coef")
        intercept = _require_float(_require_key(entry, "level1_intercept", ctx), f"{ctx}.level1_intercept")

        l2_res_raw = _require_json_mapping(
            _require_key(entry, "level2_log_residuals", ctx), f"{ctx}.level2_log_residuals"
        )
        l2_cnt_raw = _require_json_mapping(_require_key(entry, "level2_obs_counts", ctx), f"{ctx}.level2_obs_counts")
        l2_res = {
            _require_non_empty_str(k, f"{ctx}.level2_log_residuals key"): _require_float(
                v, f"{ctx}.level2_log_residuals[{k!r}]"
            )
            for k, v in l2_res_raw.items()
        }
        l2_cnt = {
            _require_non_empty_str(k, f"{ctx}.level2_obs_counts key"): _require_int(
                v, f"{ctx}.level2_obs_counts[{k!r}]", min_value=1
            )
            for k, v in l2_cnt_raw.items()
        }

        excl_raw = _require_json_list(_require_key(entry, "excluded_gene_ids", ctx), f"{ctx}.excluded_gene_ids")
        excl = frozenset(_require_non_empty_str(g, f"{ctx}.excluded_gene_ids[{i}]") for i, g in enumerate(excl_raw))

        train_raw = _require_json_list(_require_key(entry, "training_sample_ids", ctx), f"{ctx}.training_sample_ids")
        train_ids = tuple(
            _require_non_empty_str(s, f"{ctx}.training_sample_ids[{i}]") for i, s in enumerate(train_raw)
        )

        loaded[plat] = HierarchicalCaptureCalibrator(
            platform=plat,
            config=cfg,
            feature_names=fnames,
            feature_mean=fmean,
            feature_std=fstd,
            level1_coef=coef,
            level1_intercept=intercept,
            level2_log_residuals=l2_res,
            level2_obs_counts=l2_cnt,
            excluded_gene_ids=excl,
            training_sample_ids=train_ids,
        )

    return loaded
