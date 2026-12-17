"""Rigorous `Gate G-S2` evaluation, swap-invariant `Delta J`, and eval-only `AlphaGenome` guard (`M14-T3`, `D037`/`D038`/`D040`).

Implements `read2iso.stage2.eval_gs2` matching `src/read2iso/stage2/eval_gs2.pyi`:
  - `Normalized Recovery = 1 - E_cand / E_base` (`w_g`-weighted over shared keys) with clean
    degenerate-baseline handling.
  - Swap-invariant pairwise coordination `Delta J_{m,m'}` metrics (`mean_abs_delta_j`,
    symmetrized swap-invariant correlation, MAE, and paired gene-level bootstrap CI vs. `J = 0`
    marginal ablation).
  - Deterministic paired gene-level nonparametric percentile bootstrap `95%` confidence intervals
    (`np.random.default_rng(seed)`).
  - Strictly evaluation-only `AlphaGenome` API & `AlphaGenome Atlas` AVI guard
    (`usage_policy == "EVAL_ONLY_NEVER_TRAIN"`, `allow_training_on_eval_only_outputs == False`,
    `mode == "eval_test"` only).
  - Single-touch `test` evaluation (`evaluate_gate_gs2`) emitting a cryptographic
    `SingleTouchTestReceipt` (canonical JSON SHA-256) and `R03`-honest `GateGS2Report` without
    threshold relaxation.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard
from read2iso.stage2.model import LayerBIdentifiabilityLoss

if TYPE_CHECKING:
    from read2iso.stage2.baselines import BaselinePrediction

GATE_GS2_SCHEMA_VERSION: int = 1
EVAL_ONLY_CACHE_MARKER: Literal["EVAL_ONLY_NEVER_TRAIN"] = "EVAL_ONLY_NEVER_TRAIN"

GateStatus = Literal["PASS", "FAIL", "NOT_AVAILABLE"]
ExpectedDirection = Literal["inclusion_up", "inclusion_down", "cryptic_activation"]
AlphaGenomeSource = Literal["alphagenome_api", "alphagenome_atlas_avi"]

_VALID_GATE_STATUSES: frozenset[str] = frozenset({"PASS", "FAIL", "NOT_AVAILABLE"})
_VALID_EXPECTED_DIRECTIONS: frozenset[str] = frozenset(
    {"inclusion_up", "inclusion_down", "cryptic_activation"}
)
_VALID_ALPHAGENOME_SOURCES: frozenset[str] = frozenset(
    {"alphagenome_api", "alphagenome_atlas_avi"}
)
_VALID_RECORD_STATUSES: frozenset[str] = frozenset({"OK", "NOT_AVAILABLE", "ERROR"})
_REQUIRED_SUBGATES: tuple[str, ...] = (
    "beat_meanshift_ci",
    "beat_rhaister_ci",
    "beat_marginal_delta_j_ci",
    "beat_static_baselines_ci",
)
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NORM_MODEL_RE = re.compile(r"[^a-z0-9]+")
_SHA_FIELD_NAMES: tuple[str, ...] = ("payload_sha256", "content_sha256", "records_sha256", "sha256")
_EM_MAX_ITERS: int = 100
_EM_TOL: float = 1e-10
_CORNER_EPS: float = 1e-9
_BOOT_MAX_ELEMS: int = 4_000_000

__all__ = [
    "EVAL_ONLY_CACHE_MARKER",
    "GATE_GS2_SCHEMA_VERSION",
    "AlphaGenomeEvalRecord",
    "AlphaGenomeSource",
    "CrypticExonLocusSpec",
    "DeltaJMetricResult",
    "EvalOnlyAlphaGenomeGuard",
    "ExpectedDirection",
    "GateGS2Report",
    "GateStatus",
    "NormalizedRecoveryResult",
    "PairedBootstrapCI",
    "SingleTouchTestReceipt",
    "SplitEvalSummary",
    "compute_delta_j_metrics",
    "compute_normalized_recovery",
    "evaluate_gate_gs2",
    "load_eval_only_alphagenome_cache",
    "paired_gene_bootstrap_ci",
]


# ---------------------------------------------------------------------------
# Private validation & canonical hashing helpers
# ---------------------------------------------------------------------------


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


def _require_finite_float(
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


def _require_optional_finite_float(value: object, name: str) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, name)


def _canonical_json_sha256(obj: object) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_model_key(name: str) -> str:
    return _NORM_MODEL_RE.sub("", name.strip().lower())


# ---------------------------------------------------------------------------
# Public dataclasses & Eval-Only AlphaGenome Guard
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CrypticExonLocusSpec:
    """Reference genomic specification for one state-gated double-hit cryptic-exon benchmark locus."""

    locus_id: str
    gene_symbol: str
    gene_id: str
    perturbation_id: str
    chrom: str
    pos_1based: int
    ref: str
    alt: str
    window_start_1based: int
    window_end_1based: int
    expected_direction: ExpectedDirection
    tissue_ontology: str
    is_d037_confirmation_chrom: bool = False
    notes: str = ""

    def __post_init__(self) -> None:
        for fname, val in (
            ("locus_id", self.locus_id),
            ("gene_symbol", self.gene_symbol),
            ("gene_id", self.gene_id),
            ("perturbation_id", self.perturbation_id),
            ("chrom", self.chrom),
            ("ref", self.ref),
            ("alt", self.alt),
            ("tissue_ontology", self.tissue_ontology),
        ):
            _require_non_empty_str(val, fname)
        pos = _require_int(self.pos_1based, "pos_1based", min_value=1)
        w_start = _require_int(self.window_start_1based, "window_start_1based", min_value=1)
        w_end = _require_int(self.window_end_1based, "window_end_1based", min_value=w_start)
        if self.expected_direction not in _VALID_EXPECTED_DIRECTIONS:
            raise ValueError(
                f"expected_direction must be one of {sorted(_VALID_EXPECTED_DIRECTIONS)}, got {self.expected_direction!r}"
            )
        _require_bool(self.is_d037_confirmation_chrom, "is_d037_confirmation_chrom")
        if not isinstance(self.notes, str):
            raise ValueError(f"notes must be a str, got {type(self.notes).__name__}")
        object.__setattr__(self, "pos_1based", pos)
        object.__setattr__(self, "window_start_1based", w_start)
        object.__setattr__(self, "window_end_1based", w_end)


@dataclass(frozen=True)
class AlphaGenomeEvalRecord:
    """One strictly evaluation-only `AlphaGenome` / `Atlas` AVI comparator measurement."""

    locus_id: str
    gene_symbol: str
    source: AlphaGenomeSource
    variant_key: str
    tissue_ontology: str
    splice_score: float | None
    avi_score: float | None
    rna_log2fc: float | None
    status: Literal["OK", "NOT_AVAILABLE", "ERROR"]
    retrieved_utc: str
    provenance_note: str

    def __post_init__(self) -> None:
        for fname, val in (
            ("locus_id", self.locus_id),
            ("gene_symbol", self.gene_symbol),
            ("variant_key", self.variant_key),
            ("tissue_ontology", self.tissue_ontology),
            ("retrieved_utc", self.retrieved_utc),
        ):
            _require_non_empty_str(val, fname)
        if self.source not in _VALID_ALPHAGENOME_SOURCES:
            raise ValueError(
                f"source must be one of {sorted(_VALID_ALPHAGENOME_SOURCES)}, got {self.source!r}"
            )
        if self.status not in _VALID_RECORD_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_VALID_RECORD_STATUSES)}, got {self.status!r}"
            )
        if not isinstance(self.provenance_note, str):
            raise ValueError(f"provenance_note must be a str, got {type(self.provenance_note).__name__}")
        splice = _require_optional_finite_float(self.splice_score, "splice_score")
        avi = _require_optional_finite_float(self.avi_score, "avi_score")
        rna = _require_optional_finite_float(self.rna_log2fc, "rna_log2fc")
        object.__setattr__(self, "splice_score", splice)
        object.__setattr__(self, "avi_score", avi)
        object.__setattr__(self, "rna_log2fc", rna)


class EvalOnlyAlphaGenomeGuard:
    """Enforces `D037`/`D038` isolation on external `AlphaGenome` / `Atlas` AVI comparator caches.

    Rules:
        - `allow_training_on_eval_only_outputs` MUST be `False` (any `True` raises `ValueError`).
        - Permits loading ONLY when `mode == "eval_test"` (`"train"` or `"val"` raises `ValueError`).
        - Verifies cache JSON carries `usage_policy == "EVAL_ONLY_NEVER_TRAIN"` and valid SHA-256.
    """

    def __init__(self, *, allow_training_on_eval_only_outputs: bool = False) -> None:
        allow_flag = _require_bool(
            allow_training_on_eval_only_outputs, "allow_training_on_eval_only_outputs"
        )
        if allow_flag:
            raise ValueError(
                "allow_training_on_eval_only_outputs=True is strictly prohibited under D037/D038"
            )
        self.allow_training_on_eval_only_outputs: bool = False

    def assert_eval_only_mode(self, mode: SplitGuardMode) -> None:
        """Raise `ValueError` unless `mode == "eval_test"`."""
        if not isinstance(mode, str) or mode != "eval_test":
            raise ValueError(
                f"Eval-only AlphaGenome/Atlas comparator is permitted only in mode='eval_test', got {mode!r}"
            )

    def validate_cache_payload(self, payload: Mapping[str, object]) -> None:
        """Validate `EVAL_ONLY_NEVER_TRAIN` policy marker and required audit fields."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"AlphaGenome cache payload must be a Mapping, got {type(payload).__name__}")

        usage_policy = payload.get("usage_policy")
        if usage_policy != EVAL_ONLY_CACHE_MARKER:
            raise ValueError(
                f"AlphaGenome cache payload must carry usage_policy={EVAL_ONLY_CACHE_MARKER!r}, "
                f"got {usage_policy!r}"
            )

        if "allow_training_on_eval_only_outputs" in payload:
            allow_val = payload["allow_training_on_eval_only_outputs"]
            if not isinstance(allow_val, bool) or allow_val is not False:
                raise ValueError(
                    "AlphaGenome cache payload has allow_training_on_eval_only_outputs != False (D037/D038 guard)"
                )

        if "schema_version" in payload:
            _require_int(payload["schema_version"], "schema_version", min_value=1)

        records_raw = _validate_cache_records_list(payload)
        _validate_cache_sha256_fields(payload, records_raw)


def _validate_cache_records_list(payload: Mapping[str, object]) -> Sequence[object]:
    if "records" not in payload:
        raise ValueError("AlphaGenome cache payload missing required audit field 'records'")
    records_raw = payload["records"]
    if not isinstance(records_raw, Sequence) or isinstance(records_raw, (str, bytes)):
        raise ValueError(
            f"AlphaGenome cache 'records' must be a sequence of mappings, got {type(records_raw).__name__}"
        )
    for idx, item in enumerate(records_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"AlphaGenome cache records[{idx}] must be a mapping, got {type(item).__name__}")
        _parse_alphagenome_record(item, index=idx)
    return records_raw


def _validate_cache_sha256_fields(payload: Mapping[str, object], records_raw: Sequence[object]) -> None:
    present_sha_keys = [k for k in _SHA_FIELD_NAMES if k in payload]
    if not present_sha_keys:
        raise ValueError(
            f"AlphaGenome cache payload missing required SHA-256 digest field (expected one of {list(_SHA_FIELD_NAMES)})"
        )
    for sha_key in present_sha_keys:
        raw_sha = payload[sha_key]
        if not isinstance(raw_sha, str) or _HEX64_RE.match(raw_sha) is None:
            raise ValueError(f"AlphaGenome cache field {sha_key!r} must be a 64-hex SHA-256 digest, got {raw_sha!r}")
        provided = raw_sha.lower()
        candidates: list[str] = []
        if sha_key == "records_sha256":
            candidates.append(_canonical_json_sha256(list(records_raw)))
        else:
            body = {k: v for k, v in payload.items() if k != sha_key}
            candidates.append(_canonical_json_sha256(body))
            candidates.append(_canonical_json_sha256(list(records_raw)))
            default_encoded = json.dumps(body, sort_keys=True, ensure_ascii=True, allow_nan=False).encode("utf-8")
            candidates.append(hashlib.sha256(default_encoded).hexdigest())
        if not any(hmac.compare_digest(provided, expected) for expected in candidates):
            raise ValueError(
                f"AlphaGenome cache {sha_key!r} integrity mismatch: provided {provided!r} "
                f"does not match payload canonical digest {candidates[0]!r}"
            )


def _parse_alphagenome_record(raw: Mapping[str, object], *, index: int) -> AlphaGenomeEvalRecord:
    required_keys = (
        "locus_id",
        "gene_symbol",
        "source",
        "variant_key",
        "tissue_ontology",
        "status",
        "retrieved_utc",
    )
    missing = [k for k in required_keys if k not in raw]
    if missing:
        raise ValueError(f"AlphaGenome cache records[{index}] missing required key(s): {missing}")
    return AlphaGenomeEvalRecord(
        locus_id=raw["locus_id"],  # type: ignore[arg-type]
        gene_symbol=raw["gene_symbol"],  # type: ignore[arg-type]
        source=raw["source"],  # type: ignore[arg-type]
        variant_key=raw["variant_key"],  # type: ignore[arg-type]
        tissue_ontology=raw["tissue_ontology"],  # type: ignore[arg-type]
        splice_score=raw.get("splice_score"),  # type: ignore[arg-type]
        avi_score=raw.get("avi_score"),  # type: ignore[arg-type]
        rna_log2fc=raw.get("rna_log2fc"),  # type: ignore[arg-type]
        status=raw["status"],  # type: ignore[arg-type]
        retrieved_utc=raw["retrieved_utc"],  # type: ignore[arg-type]
        provenance_note=raw.get("provenance_note", ""),  # type: ignore[arg-type]
    )


def load_eval_only_alphagenome_cache(
    cache_path: str | Path,
    *,
    mode: SplitGuardMode = "eval_test",
    guard: EvalOnlyAlphaGenomeGuard | None = None,
) -> tuple[AlphaGenomeEvalRecord, ...]:
    """Load strictly evaluation-only `AlphaGenome` / `Atlas` AVI records from an audited JSON cache."""
    active_guard = guard if guard is not None else EvalOnlyAlphaGenomeGuard()
    if not isinstance(active_guard, EvalOnlyAlphaGenomeGuard):
        raise ValueError(f"guard must be EvalOnlyAlphaGenomeGuard or None, got {type(active_guard).__name__}")
    active_guard.assert_eval_only_mode(mode)

    path = Path(cache_path)
    if not path.is_file():
        raise FileNotFoundError(f"Eval-only AlphaGenome cache file not found: {path}")
    try:
        raw_text = path.read_text(encoding="utf-8")
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Malformed JSON in AlphaGenome cache {path}: {exc}") from exc

    if not isinstance(payload, Mapping):
        raise ValueError(f"AlphaGenome cache {path} must contain a JSON object, got {type(payload).__name__}")
    active_guard.validate_cache_payload(payload)

    records_raw = payload["records"]
    assert isinstance(records_raw, Sequence) and not isinstance(records_raw, (str, bytes))
    return tuple(
        _parse_alphagenome_record(item, index=idx)  # type: ignore[arg-type]
        for idx, item in enumerate(records_raw)
    )


# ---------------------------------------------------------------------------
# Quantitative metrics & Gate G-S2 report dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PairedBootstrapCI:
    """Paired gene-level nonparametric bootstrap confidence interval for `candidate - comparator`."""

    metric_name: str
    comparator_name: str
    n_genes: int
    n_bootstrap: int
    seed: int
    mean_diff: float
    ci_low: float
    ci_high: float
    ci_strictly_positive: bool

    def __post_init__(self) -> None:
        _require_non_empty_str(self.metric_name, "metric_name")
        _require_non_empty_str(self.comparator_name, "comparator_name")
        _require_int(self.n_genes, "n_genes", min_value=1)
        _require_int(self.n_bootstrap, "n_bootstrap", min_value=1)
        _require_int(self.seed, "seed")
        _require_finite_float(self.mean_diff, "mean_diff")
        ci_low = _require_finite_float(self.ci_low, "ci_low")
        ci_high = _require_finite_float(self.ci_high, "ci_high")
        if ci_low > ci_high:
            raise ValueError(f"ci_low ({ci_low}) must be <= ci_high ({ci_high})")
        _require_bool(self.ci_strictly_positive, "ci_strictly_positive")


@dataclass(frozen=True)
class NormalizedRecoveryResult:
    """Normalized Recovery of perturbation isoform shift relative to a null/baseline error.

    Definition:
        `normalized_recovery = 1.0 - (candidate_error / baseline_error)`
        where error is the `w_g`-weighted mean isoform JSD (or L1 shift error) across identifiable
        perturbation contrasts. Positive values indicate strict improvement over `baseline_name`;
        `<= 0.0` indicates non-improvement; when `baseline_error <= eps`, returns `0.0` with
        `degenerate_baseline=True`.
    """

    split_name: str
    model_name: str
    baseline_name: str
    candidate_error: float
    baseline_error: float
    normalized_recovery: float
    n_contrasts: int
    degenerate_baseline: bool

    def __post_init__(self) -> None:
        _require_non_empty_str(self.split_name, "split_name")
        _require_non_empty_str(self.model_name, "model_name")
        _require_non_empty_str(self.baseline_name, "baseline_name")
        _require_finite_float(self.candidate_error, "candidate_error", min_value=0.0)
        _require_finite_float(self.baseline_error, "baseline_error", min_value=0.0)
        _require_finite_float(self.normalized_recovery, "normalized_recovery")
        _require_int(self.n_contrasts, "n_contrasts", min_value=0)
        _require_bool(self.degenerate_baseline, "degenerate_baseline")


@dataclass(frozen=True)
class DeltaJMetricResult:
    """Full-length pairwise coordination `Delta J_{m,m'}` evaluation across multi-site genes."""

    model_name: str
    n_genes_with_pairs: int
    n_active_pairs: int
    mean_abs_delta_j: float
    observed_delta_j_corr: float | None
    delta_j_mae: float | None
    bootstrap_vs_marginal_ci: PairedBootstrapCI | None
    status: GateStatus

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_name, "model_name")
        _require_int(self.n_genes_with_pairs, "n_genes_with_pairs", min_value=0)
        _require_int(self.n_active_pairs, "n_active_pairs", min_value=0)
        _require_finite_float(self.mean_abs_delta_j, "mean_abs_delta_j", min_value=0.0)
        if self.observed_delta_j_corr is not None:
            _require_finite_float(self.observed_delta_j_corr, "observed_delta_j_corr", min_value=-1.0, max_value=1.0)
        if self.delta_j_mae is not None:
            _require_finite_float(self.delta_j_mae, "delta_j_mae", min_value=0.0)
        if self.bootstrap_vs_marginal_ci is not None and not isinstance(
            self.bootstrap_vs_marginal_ci, PairedBootstrapCI
        ):
            raise ValueError(
                f"bootstrap_vs_marginal_ci must be PairedBootstrapCI or None, got {type(self.bootstrap_vs_marginal_ci).__name__}"
            )
        if self.status not in _VALID_GATE_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VALID_GATE_STATUSES)}, got {self.status!r}")


@dataclass(frozen=True)
class SplitEvalSummary:
    """Honest per-split quantitative summary for one model on `val` or `test`."""

    split_name: str
    model_name: str
    n_samples: int
    n_identifiable_samples: int
    n_contrasts: int
    weighted_read_nll: float
    mean_jsd: float
    mean_l1: float
    normalized_recovery_vs_meanshift: NormalizedRecoveryResult | None
    normalized_recovery_vs_rhaister: NormalizedRecoveryResult | None
    delta_j_metrics: DeltaJMetricResult


@dataclass(frozen=True)
class SingleTouchTestReceipt:
    """Cryptographic audit receipt proving one-shot, leak-free `test` evaluation (`D037`)."""

    schema_version: int
    evaluated_utc: str
    checkpoint_path: str
    checkpoint_sha256: str
    manifest_sha256: str
    test_sample_ids: tuple[str, ...]
    test_gene_count: int
    confirmation_locked_touched: bool
    receipt_sha256: str

    def __post_init__(self) -> None:
        _require_int(self.schema_version, "schema_version", min_value=1)
        _require_non_empty_str(self.evaluated_utc, "evaluated_utc")
        _require_non_empty_str(self.checkpoint_path, "checkpoint_path")
        _require_non_empty_str(self.checkpoint_sha256, "checkpoint_sha256")
        _require_non_empty_str(self.manifest_sha256, "manifest_sha256")
        if not isinstance(self.test_sample_ids, tuple):
            raise ValueError("test_sample_ids must be a tuple[str, ...]")
        for sid in self.test_sample_ids:
            _require_non_empty_str(sid, "test_sample_id")
        _require_int(self.test_gene_count, "test_gene_count", min_value=0)
        _require_bool(self.confirmation_locked_touched, "confirmation_locked_touched")
        if not isinstance(self.receipt_sha256, str) or _HEX64_RE.match(self.receipt_sha256) is None:
            raise ValueError(f"receipt_sha256 must be a 64-hex SHA-256 string, got {self.receipt_sha256!r}")


@dataclass(frozen=True)
class GateGS2Report:
    """Complete, `R03`-honest `Gate G-S2` evaluation report across all models, splits, and comparators."""

    schema_version: int
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    split_summaries: Mapping[str, Mapping[str, SplitEvalSummary]]
    paired_bootstrap_cis: tuple[PairedBootstrapCI, ...]
    alphagenome_eval_records: tuple[AlphaGenomeEvalRecord, ...]
    cryptic_exon_loci: tuple[CrypticExonLocusSpec, ...]
    test_receipt: SingleTouchTestReceipt
    notes: tuple[str, ...]


# ---------------------------------------------------------------------------
# Numerical & statistical evaluation primitives
# ---------------------------------------------------------------------------


def _empirical_isoform_proportions(likelihoods: ReadLikelihoods) -> np.ndarray:
    """Compute subnormal-safe, row-scale-invariant EM mixture MLE proportions in `float64`."""
    n_reads = likelihoods.n_reads
    k_total = likelihoods.n_isoforms
    if n_reads <= 0 or likelihoods.a.nnz == 0:
        return np.full((k_total,), 1.0 / float(k_total), dtype=np.float64)

    a_csr = likelihoods.a
    row_nnz = np.diff(a_csr.indptr)
    row_starts = a_csr.indptr[:-1]
    row_max = np.maximum.reduceat(a_csr.data, row_starts)

    safe_row_max = np.where(row_max > 0.0, row_max, 1.0)
    log_row_max = np.where(row_max > 0.0, np.log(safe_row_max), 0.0)
    log_row_max_rep = np.repeat(log_row_max, row_nnz)

    a_norm = np.zeros(a_csr.data.shape, dtype=np.float64)
    pos_mask = a_csr.data > 0.0
    a_norm[pos_mask] = np.exp(np.log(a_csr.data[pos_mask]) - log_row_max_rep[pos_mask])

    pi = np.full((k_total,), 1.0 / float(k_total), dtype=np.float64)
    indices = a_csr.indices
    inv_n_reads = 1.0 / float(n_reads)

    for _ in range(_EM_MAX_ITERS):
        weighted = a_norm * pi[indices]
        denom = np.add.reduceat(weighted, row_starts)
        denom_rep = np.repeat(denom, row_nnz)
        resp = np.where(denom_rep > 0.0, weighted / np.where(denom_rep > 0.0, denom_rep, 1.0), 0.0)
        pi_new = np.bincount(indices, weights=resp, minlength=k_total).astype(np.float64, copy=False) * inv_n_reads
        total = float(np.sum(pi_new))
        if not math.isfinite(total) or total <= 0.0:
            break
        pi_new = pi_new / total
        if float(np.max(np.abs(pi_new - pi))) < _EM_TOL:
            pi = pi_new
            break
        pi = pi_new

    pi = np.maximum(pi, 0.0)
    pi_sum = float(np.sum(pi))
    if pi_sum <= 0.0 or not math.isfinite(pi_sum):
        return np.full((k_total,), 1.0 / float(k_total), dtype=np.float64)
    return pi / pi_sum


def _jensen_shannon_divergence(p: np.ndarray, q: np.ndarray) -> float:
    """Compute exact symmetric Jensen-Shannon divergence (nats) in `float64`."""
    p64 = np.maximum(np.asarray(p, dtype=np.float64), 0.0)
    q64 = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    if p64.shape != q64.shape or p64.ndim != 1:
        raise ValueError(f"JSD inputs must be matching 1-D arrays, got {p64.shape} and {q64.shape}")
    p_sum = float(np.sum(p64))
    q_sum = float(np.sum(q64))
    if p_sum <= 0.0 or q_sum <= 0.0:
        raise ValueError("JSD probability vectors must have positive sum")
    p64 = p64 / p_sum
    q64 = q64 / q_sum
    m = 0.5 * (p64 + q64)

    kl_pm = 0.0
    mask_p = p64 > 0.0
    if np.any(mask_p):
        kl_pm = float(np.sum(p64[mask_p] * np.log(p64[mask_p] / m[mask_p])))
    kl_qm = 0.0
    mask_q = q64 > 0.0
    if np.any(mask_q):
        kl_qm = float(np.sum(q64[mask_q] * np.log(q64[mask_q] / m[mask_q])))
    return float(max(0.0, 0.5 * (kl_pm + kl_qm)))


def _l1_distance(p: np.ndarray, q: np.ndarray) -> float:
    p64 = np.asarray(p, dtype=np.float64)
    q64 = np.asarray(q, dtype=np.float64)
    if p64.shape != q64.shape or p64.ndim != 1:
        raise ValueError(f"L1 inputs must be matching 1-D arrays, got {p64.shape} and {q64.shape}")
    return float(np.sum(np.abs(p64 - q64)))


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exp_v = np.exp(shifted)
    return exp_v / float(np.sum(exp_v))


def _pairwise_log_odds(pi_known: np.ndarray, b_tilde: np.ndarray, m: int, mp: int) -> float | None:
    """Compute exact 2x2 pairwise log-odds ratio `log((p11*p00)/(p10*p01))` for site pair `(m, mp)`.

    Swap-antisymmetric under `0 <-> 1` label swap of site `m` or `mp`, and invariant under `(m <-> mp)`.
    Returns `None` if fewer than 4 site-pair corners are represented in `b_tilde`.
    """
    bm = b_tilde[:, m]
    bmp = b_tilde[:, mp]
    mask_00 = (bm < 0.0) & (bmp < 0.0)
    mask_01 = (bm < 0.0) & (bmp > 0.0)
    mask_10 = (bm > 0.0) & (bmp < 0.0)
    mask_11 = (bm > 0.0) & (bmp > 0.0)
    if not (np.any(mask_00) and np.any(mask_01) and np.any(mask_10) and np.any(mask_11)):
        return None
    p00 = float(np.sum(pi_known[mask_00])) + _CORNER_EPS
    p01 = float(np.sum(pi_known[mask_01])) + _CORNER_EPS
    p10 = float(np.sum(pi_known[mask_10])) + _CORNER_EPS
    p11 = float(np.sum(pi_known[mask_11])) + _CORNER_EPS
    return float(math.log(p11) + math.log(p00) - math.log(p10) - math.log(p01))


def _validate_prediction_for_sample(
    pred: BaselinePrediction,
    sample: GeneLayerBSample,
    *,
    context: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate duck-typed `BaselinePrediction` against `sample` shapes and probability simplex."""
    for attr in ("sample_id", "gene_id", "model_name", "biological_logits", "pi_biological", "delta_h_tilde", "delta_j"):
        if not hasattr(pred, attr):
            raise ValueError(f"{context}: prediction missing required attribute {attr!r}")
    if pred.sample_id != sample.sample_id or pred.gene_id != sample.gene_id:
        raise ValueError(
            f"{context}: prediction key ({pred.sample_id!r}, {pred.gene_id!r}) does not match "
            f"sample ({sample.sample_id!r}, {sample.gene_id!r})"
        )

    k_total = sample.likelihoods.n_isoforms
    m_sites = int(sample.b_tilde.shape[1])
    n_pairs = len(sample.active_pairs)

    bio_logits = np.asarray(pred.biological_logits, dtype=np.float64)
    if bio_logits.ndim != 1 or bio_logits.shape != (k_total,) or not np.all(np.isfinite(bio_logits)):
        raise ValueError(
            f"{context}: biological_logits must be finite 1-D of shape ({k_total},), got {bio_logits.shape}"
        )

    pi_bio = np.asarray(pred.pi_biological, dtype=np.float64)
    if (
        pi_bio.ndim != 1
        or pi_bio.shape != (k_total,)
        or not np.all(np.isfinite(pi_bio))
        or np.any(pi_bio < -1e-12)
        or abs(float(np.sum(pi_bio)) - 1.0) > 1e-6
    ):
        raise ValueError(
            f"{context}: pi_biological must be a valid probability simplex of shape ({k_total},)"
        )
    pi_bio = np.maximum(pi_bio, 0.0)
    pi_bio = pi_bio / float(np.sum(pi_bio))

    delta_h = np.asarray(pred.delta_h_tilde, dtype=np.float64)
    if delta_h.ndim != 1 or delta_h.shape != (m_sites,) or not np.all(np.isfinite(delta_h)):
        raise ValueError(
            f"{context}: delta_h_tilde must be finite 1-D of shape ({m_sites},), got {delta_h.shape}"
        )

    delta_j = np.asarray(pred.delta_j, dtype=np.float64)
    if delta_j.ndim != 1 or delta_j.shape != (n_pairs,) or not np.all(np.isfinite(delta_j)):
        raise ValueError(
            f"{context}: delta_j must be finite 1-D of shape ({n_pairs},), got {delta_j.shape}"
        )
    return bio_logits, pi_bio, delta_j


def compute_normalized_recovery(
    candidate_errors: Mapping[str, float],
    baseline_errors: Mapping[str, float],
    *,
    split_name: str,
    model_name: str,
    baseline_name: str,
    weights: Mapping[str, float] | None = None,
    eps: float = 1e-12,
) -> NormalizedRecoveryResult:
    """Compute `w_g`-weighted `Normalized Recovery = 1 - E_cand / E_base` over shared gene/contrast keys."""
    _require_non_empty_str(split_name, "split_name")
    _require_non_empty_str(model_name, "model_name")
    _require_non_empty_str(baseline_name, "baseline_name")
    eps_val = _require_finite_float(eps, "eps", min_value=0.0, min_exclusive=True)

    if not isinstance(candidate_errors, Mapping):
        raise ValueError(f"candidate_errors must be a Mapping, got {type(candidate_errors).__name__}")
    if not isinstance(baseline_errors, Mapping):
        raise ValueError(f"baseline_errors must be a Mapping, got {type(baseline_errors).__name__}")
    if weights is not None and not isinstance(weights, Mapping):
        raise ValueError(f"weights must be a Mapping or None, got {type(weights).__name__}")

    for k, v in candidate_errors.items():
        _require_finite_float(v, f"candidate_errors[{k!r}]", min_value=0.0)
    for k, v in baseline_errors.items():
        _require_finite_float(v, f"baseline_errors[{k!r}]", min_value=0.0)
    if weights is not None:
        for k, v in weights.items():
            _require_finite_float(v, f"weights[{k!r}]", min_value=0.0)

    shared_keys = sorted(set(candidate_errors.keys()) & set(baseline_errors.keys()))
    if not shared_keys:
        raise ValueError("No shared keys between candidate_errors and baseline_errors")

    w_vals: list[float] = []
    cand_weighted: list[float] = []
    base_weighted: list[float] = []
    n_active = 0

    for key in shared_keys:
        if weights is None:
            w_g = 1.0
        else:
            if key not in weights:
                raise ValueError(f"Missing weight for shared key {key!r}")
            w_g = _require_finite_float(weights[key], f"weights[{key!r}]", min_value=0.0)
        e_cand = float(candidate_errors[key])
        e_base = float(baseline_errors[key])
        w_vals.append(w_g)
        cand_weighted.append(w_g * e_cand)
        base_weighted.append(w_g * e_base)
        if w_g > 0.0:
            n_active += 1

    w_sum = math.fsum(w_vals)
    if w_sum <= 0.0:
        raise ValueError("Total weight over shared keys must be strictly positive")

    cand_err = math.fsum(cand_weighted) / w_sum
    base_err = math.fsum(base_weighted) / w_sum

    if base_err <= eps_val:
        normalized_recovery = 0.0
        degenerate = True
    else:
        normalized_recovery = 1.0 - (cand_err / base_err)
        degenerate = False

    return NormalizedRecoveryResult(
        split_name=split_name,
        model_name=model_name,
        baseline_name=baseline_name,
        candidate_error=float(cand_err),
        baseline_error=float(base_err),
        normalized_recovery=float(normalized_recovery),
        n_contrasts=n_active,
        degenerate_baseline=degenerate,
    )


def paired_gene_bootstrap_ci(
    candidate_by_gene: Mapping[str, float],
    comparator_by_gene: Mapping[str, float],
    *,
    metric_name: str,
    comparator_name: str,
    higher_is_better: bool = True,
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> PairedBootstrapCI:
    """Compute deterministic paired gene-level percentile bootstrap CI for improvement over `comparator`."""
    _require_non_empty_str(metric_name, "metric_name")
    _require_non_empty_str(comparator_name, "comparator_name")
    higher_better = _require_bool(higher_is_better, "higher_is_better")
    n_boot = _require_int(n_bootstrap, "n_bootstrap", min_value=1)
    alpha_val = _require_finite_float(alpha, "alpha", min_value=0.0, min_exclusive=True, max_value=1.0, max_exclusive=True)
    seed_val = _require_int(seed, "seed")

    if not isinstance(candidate_by_gene, Mapping):
        raise ValueError(f"candidate_by_gene must be a Mapping, got {type(candidate_by_gene).__name__}")
    if not isinstance(comparator_by_gene, Mapping):
        raise ValueError(f"comparator_by_gene must be a Mapping, got {type(comparator_by_gene).__name__}")

    shared_genes = sorted(set(candidate_by_gene.keys()) & set(comparator_by_gene.keys()))
    if not shared_genes:
        raise ValueError("No shared gene keys between candidate_by_gene and comparator_by_gene")

    cand_arr = np.array(
        [_require_finite_float(candidate_by_gene[g], f"candidate_by_gene[{g!r}]") for g in shared_genes],
        dtype=np.float64,
    )
    comp_arr = np.array(
        [_require_finite_float(comparator_by_gene[g], f"comparator_by_gene[{g!r}]") for g in shared_genes],
        dtype=np.float64,
    )
    diffs = (cand_arr - comp_arr) if higher_better else (comp_arr - cand_arr)
    mean_diff = float(np.mean(diffs, dtype=np.float64))

    n_genes = len(shared_genes)
    rng = np.random.default_rng(seed_val)
    boot_means = np.empty(n_boot, dtype=np.float64)
    chunk_size = max(1, min(n_boot, _BOOT_MAX_ELEMS // max(1, n_genes)))

    pos = 0
    while pos < n_boot:
        take = min(chunk_size, n_boot - pos)
        idx = rng.integers(0, n_genes, size=(take, n_genes))
        boot_means[pos : pos + take] = np.mean(diffs[idx], axis=1, dtype=np.float64)
        pos += take

    ci_low = float(np.quantile(boot_means, alpha_val / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - (alpha_val / 2.0)))

    return PairedBootstrapCI(
        metric_name=metric_name,
        comparator_name=comparator_name,
        n_genes=n_genes,
        n_bootstrap=n_boot,
        seed=seed_val,
        mean_diff=mean_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        ci_strictly_positive=bool(ci_low > 0.0),
    )


def _collect_sample_observed_delta_j(
    sample: GeneLayerBSample,
    emp_pi: np.ndarray,
    delta_j: np.ndarray,
    ident_pred_dj: list[float],
    ident_obs_dj: list[float],
) -> None:
    k_known = int(sample.b_tilde.shape[0])
    if sample.identifiability_weight <= 0.0 or sample.likelihoods.n_reads <= 0 or k_known < 4:
        return
    emp_known = emp_pi[:k_known]
    emp_known_sum = float(np.sum(emp_known))
    if emp_known_sum <= 0.0:
        return
    emp_known_norm = emp_known / emp_known_sum
    anchor_known_norm = _softmax_f64(sample.anchor_logits[:k_known])
    for p_idx, (m, mp) in enumerate(sample.active_pairs):
        j_emp = _pairwise_log_odds(emp_known_norm, sample.b_tilde, m, mp)
        j_anc = _pairwise_log_odds(anchor_known_norm, sample.b_tilde, m, mp)
        if j_emp is not None and j_anc is not None:
            ident_pred_dj.append(float(delta_j[p_idx]))
            ident_obs_dj.append(float(j_emp - j_anc))


def _summarize_delta_j_agreement(
    ident_pred_dj: Sequence[float],
    ident_obs_dj: Sequence[float],
) -> tuple[float | None, float | None]:
    if not ident_pred_dj:
        return None, None
    p_arr = np.asarray(ident_pred_dj, dtype=np.float64)
    o_arr = np.asarray(ident_obs_dj, dtype=np.float64)
    mae = float(np.mean(np.abs(p_arr - o_arr), dtype=np.float64))
    # Swap-invariant symmetrized correlation (exact cosine over Z_2 swap orbit {(x, y), (-x, -y)}).
    norm_p = float(np.linalg.norm(p_arr))
    norm_o = float(np.linalg.norm(o_arr))
    if norm_p <= 1e-12 or norm_o <= 1e-12:
        return None, mae
    raw_corr = float(np.dot(p_arr, o_arr) / (norm_p * norm_o))
    return float(min(max(raw_corr, -1.0), 1.0)), mae


def _compute_marginal_delta_j_bootstrap(
    cand_jsd_num: Mapping[str, list[float]],
    marg_jsd_num: Mapping[str, list[float]],
    gene_w_den: Mapping[str, list[float]],
    *,
    comparator_name: str,
    n_bootstrap: int,
    seed: int,
) -> tuple[PairedBootstrapCI | None, GateStatus]:
    cand_by_gene: dict[str, float] = {}
    marg_by_gene: dict[str, float] = {}
    for g in sorted(gene_w_den.keys()):
        w_total = math.fsum(gene_w_den[g])
        if w_total > 0.0:
            cand_by_gene[g] = math.fsum(cand_jsd_num[g]) / w_total
            marg_by_gene[g] = math.fsum(marg_jsd_num[g]) / w_total
    if not cand_by_gene:
        return None, "NOT_AVAILABLE"
    ci = paired_gene_bootstrap_ci(
        cand_by_gene,
        marg_by_gene,
        metric_name="multi_site_isoform_jsd",
        comparator_name=comparator_name,
        higher_is_better=False,
        n_bootstrap=n_bootstrap,
        alpha=0.05,
        seed=seed,
    )
    return ci, ("PASS" if ci.ci_strictly_positive else "FAIL")


def _accumulate_marginal_sample_jsd(
    sample: GeneLayerBSample,
    key: tuple[str, str],
    pi_pred: np.ndarray,
    emp_pi: np.ndarray,
    marginal_predictions: Mapping[tuple[str, str], BaselinePrediction],
    cand_jsd_num: dict[str, list[float]],
    marg_jsd_num: dict[str, list[float]],
    gene_w_den: dict[str, list[float]],
    current_comp_name: str | None,
) -> str | None:
    if key not in marginal_predictions:
        raise ValueError(f"Missing marginal_predictions entry for multi-site sample key {key!r}")
    marg_pred = marginal_predictions[key]
    _, pi_marg, _ = _validate_prediction_for_sample(marg_pred, sample, context="compute_delta_j_metrics[marginal]")
    comp_name = current_comp_name
    if comp_name is None and isinstance(marg_pred.model_name, str) and marg_pred.model_name.strip():
        comp_name = marg_pred.model_name.strip()
    w_s = float(sample.identifiability_weight)
    cand_jsd_num[sample.gene_id].append(w_s * _jensen_shannon_divergence(pi_pred, emp_pi))
    marg_jsd_num[sample.gene_id].append(w_s * _jensen_shannon_divergence(pi_marg, emp_pi))
    gene_w_den[sample.gene_id].append(w_s)
    return comp_name


def compute_delta_j_metrics(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    *,
    model_name: str,
    marginal_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> DeltaJMetricResult:
    """Compute swap-invariant `Delta J_{m,m'}` coordination metrics and paired CI vs. `J = 0` marginal ablation."""
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    if not isinstance(predictions, Mapping):
        raise ValueError(f"predictions must be a Mapping, got {type(predictions).__name__}")
    if marginal_predictions is not None and not isinstance(marginal_predictions, Mapping):
        raise ValueError(f"marginal_predictions must be a Mapping or None, got {type(marginal_predictions).__name__}")
    _require_non_empty_str(model_name, "model_name")
    n_boot = _require_int(n_bootstrap, "n_bootstrap", min_value=1)
    seed_val = _require_int(seed, "seed")

    multi_site_samples = [s for s in dataset.samples if len(s.active_pairs) > 0]
    if not multi_site_samples:
        return DeltaJMetricResult(model_name=model_name, n_genes_with_pairs=0, n_active_pairs=0, mean_abs_delta_j=0.0,
                                  observed_delta_j_corr=None, delta_j_mae=None, bootstrap_vs_marginal_ci=None, status="NOT_AVAILABLE")

    genes_with_pairs = sorted({s.gene_id for s in multi_site_samples})
    all_pred_dj: list[float] = []
    ident_pred_dj: list[float] = []
    ident_obs_dj: list[float] = []
    cand_jsd_num: dict[str, list[float]] = defaultdict(list)
    marg_jsd_num: dict[str, list[float]] = defaultdict(list)
    gene_w_den: dict[str, list[float]] = defaultdict(list)
    marginal_comparator_name: str | None = None

    for sample in multi_site_samples:
        key = (sample.sample_id, sample.gene_id)
        if key not in predictions:
            raise ValueError(f"Missing prediction for multi-site sample key {key!r} (model={model_name!r})")
        _, pi_pred, delta_j = _validate_prediction_for_sample(predictions[key], sample, context=f"compute_delta_j_metrics[{model_name}]")
        all_pred_dj.extend(float(v) for v in delta_j)
        emp_pi = _empirical_isoform_proportions(sample.likelihoods)
        _collect_sample_observed_delta_j(sample, emp_pi, delta_j, ident_pred_dj, ident_obs_dj)
        if marginal_predictions is not None and sample.identifiability_weight > 0.0:
            marginal_comparator_name = _accumulate_marginal_sample_jsd(
                sample, key, pi_pred, emp_pi, marginal_predictions, cand_jsd_num, marg_jsd_num, gene_w_den, marginal_comparator_name
            )

    pred_dj_arr = np.asarray(all_pred_dj, dtype=np.float64)
    mean_abs_delta_j = float(np.mean(np.abs(pred_dj_arr), dtype=np.float64)) if pred_dj_arr.size > 0 else 0.0
    observed_delta_j_corr, delta_j_mae = _summarize_delta_j_agreement(ident_pred_dj, ident_obs_dj)

    bootstrap_ci: PairedBootstrapCI | None = None
    status: GateStatus = "NOT_AVAILABLE"
    if marginal_predictions is not None and gene_w_den:
        bootstrap_ci, status = _compute_marginal_delta_j_bootstrap(
            cand_jsd_num, marg_jsd_num, gene_w_den, comparator_name=marginal_comparator_name or "marginal_only", n_bootstrap=n_boot, seed=seed_val
        )

    return DeltaJMetricResult(
        model_name=model_name, n_genes_with_pairs=len(genes_with_pairs), n_active_pairs=len(all_pred_dj),
        mean_abs_delta_j=mean_abs_delta_j, observed_delta_j_corr=observed_delta_j_corr, delta_j_mae=delta_j_mae,
        bootstrap_vs_marginal_ci=bootstrap_ci, status=status,
    )


# ---------------------------------------------------------------------------
# Gate G-S2 End-to-End Single-Touch Evaluation
# ---------------------------------------------------------------------------


def _classify_comparators(
    model_names: Sequence[str],
    primary_model_name: str,
) -> tuple[list[str], list[str], list[str], list[str]]:
    """Partition non-primary comparator names into `(meanshift, rhaister, marginal, static)` buckets."""
    meanshift: list[str] = []
    rhaister: list[str] = []
    marginal: list[str] = []
    static: list[str] = []

    for name in sorted(model_names):
        if name == primary_model_name:
            continue
        norm = _normalize_model_key(name)
        if "meanshift" in norm:
            meanshift.append(name)
        elif "rhaister" in norm:
            rhaister.append(name)
        elif (
            "marginal" in norm
            or "deltaj0" in norm
            or "nodeltaj" in norm
            or "j0ablation" in norm
            or "jeq0" in norm
            or norm.endswith("j0")
            or norm in {"jzero", "deltajzero", "nointeraction"}
        ):
            marginal.append(name)
        elif "static" in norm or "helix" in norm or "flashzoi" in norm:
            static.append(name)

    return meanshift, rhaister, marginal, static


def _evaluate_model_per_sample_metrics(
    dataset: Stage2Dataset,
    model_preds: Mapping[tuple[str, str], BaselinePrediction],
    *,
    model_name: str,
    emp_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    loss_fn: LayerBIdentifiabilityLoss,
) -> tuple[float, float, float, dict[tuple[str, str], float]]:
    """Compute `(weighted_read_nll, mean_jsd, mean_l1, jsd_by_key)` for one model in `float64`."""
    jsd_by_key: dict[tuple[str, str], float] = {}
    w_list: list[float] = []
    w_nll_terms: list[float] = []
    w_jsd_terms: list[float] = []
    w_l1_terms: list[float] = []
    all_jsds: list[float] = []
    all_l1s: list[float] = []

    for sample in dataset.samples:
        key = (sample.sample_id, sample.gene_id)
        if key not in model_preds:
            raise ValueError(f"Model {model_name!r} missing prediction for sample key {key!r}")
        bio_logits, pi_bio, _ = _validate_prediction_for_sample(
            model_preds[key], sample, context=f"evaluate_gate_gs2[{model_name}]"
        )
        emp_pi = emp_pi_by_key[key]
        jsd_val = _jensen_shannon_divergence(pi_bio, emp_pi)
        l1_val = _l1_distance(pi_bio, emp_pi)
        jsd_by_key[key] = jsd_val
        all_jsds.append(jsd_val)
        all_l1s.append(l1_val)

        w_s = float(sample.identifiability_weight)
        if w_s > 0.0:
            logits_t = torch.from_numpy(np.ascontiguousarray(bio_logits, dtype=np.float64))
            nll_val = float(loss_fn.read_mixture_nll(sample.likelihoods, logits_t).item())
            w_list.append(w_s)
            w_nll_terms.append(w_s * nll_val)
            w_jsd_terms.append(w_s * jsd_val)
            w_l1_terms.append(w_s * l1_val)

    w_sum = math.fsum(w_list)
    if w_sum > 0.0:
        weighted_read_nll = math.fsum(w_nll_terms) / w_sum
        mean_jsd = math.fsum(w_jsd_terms) / w_sum
        mean_l1 = math.fsum(w_l1_terms) / w_sum
    else:
        weighted_read_nll = 0.0
        mean_jsd = math.fsum(all_jsds) / float(len(all_jsds))
        mean_l1 = math.fsum(all_l1s) / float(len(all_l1s))

    return float(weighted_read_nll), float(mean_jsd), float(mean_l1), jsd_by_key


def _build_contrast_and_gene_errors(
    dataset: Stage2Dataset,
    jsd_by_key: Mapping[tuple[str, str], float],
) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Build `(contrast_errors, contrast_weights, per_gene_jsd)` for recovery and paired gene CIs."""
    ident_pairs = [
        pair
        for pair in dataset.contrast_pairs
        if min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight)) > 0.0
    ]

    contrast_errors: dict[str, float] = {}
    contrast_weights: dict[str, float] = {}
    gene_num: dict[str, list[float]] = defaultdict(list)
    gene_den: dict[str, list[float]] = defaultdict(list)

    if ident_pairs:
        for idx, pair in enumerate(ident_pairs):
            w_pair = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
            t_key = (pair.treated.sample_id, pair.treated.gene_id)
            err = jsd_by_key[t_key]
            c_key = f"{idx}:{pair.treated.sample_id}|{pair.control.sample_id}|{pair.gene_id}"
            contrast_errors[c_key] = err
            contrast_weights[c_key] = w_pair
            gene_num[pair.gene_id].append(w_pair * err)
            gene_den[pair.gene_id].append(w_pair)
    else:
        for idx, sample in enumerate(dataset.samples):
            w_s = float(sample.identifiability_weight)
            if w_s <= 0.0:
                continue
            s_key = (sample.sample_id, sample.gene_id)
            err = jsd_by_key[s_key]
            c_key = f"{idx}:{sample.sample_id}|{sample.gene_id}"
            contrast_errors[c_key] = err
            contrast_weights[c_key] = w_s
            gene_num[sample.gene_id].append(w_s * err)
            gene_den[sample.gene_id].append(w_s)

    per_gene_jsd: dict[str, float] = {}
    for g in sorted(gene_den.keys()):
        w_sum = math.fsum(gene_den[g])
        if w_sum > 0.0:
            per_gene_jsd[g] = math.fsum(gene_num[g]) / w_sum

    return contrast_errors, contrast_weights, per_gene_jsd


def _build_single_touch_receipt(
    *,
    test_dataset: Stage2Dataset,
    split_guard: Stage2SplitGuard,
    checkpoint_path: str,
    checkpoint_sha256: str,
) -> SingleTouchTestReceipt:
    evaluated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    test_sample_ids = tuple(sorted({s.sample_id for s in test_dataset.samples}))
    test_gene_count = len(test_dataset.gene_ids())
    manifest_sha = split_guard.manifest.manifest_sha256
    body = {
        "schema_version": GATE_GS2_SCHEMA_VERSION,
        "evaluated_utc": evaluated_utc,
        "checkpoint_path": checkpoint_path,
        "checkpoint_sha256": checkpoint_sha256,
        "manifest_sha256": manifest_sha,
        "test_sample_ids": list(test_sample_ids),
        "test_gene_count": test_gene_count,
        "confirmation_locked_touched": False,
    }
    receipt_sha256 = _canonical_json_sha256(body)
    return SingleTouchTestReceipt(
        schema_version=GATE_GS2_SCHEMA_VERSION,
        evaluated_utc=evaluated_utc,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        manifest_sha256=manifest_sha,
        test_sample_ids=test_sample_ids,
        test_gene_count=test_gene_count,
        confirmation_locked_touched=False,
        receipt_sha256=receipt_sha256,
    )


@dataclass(frozen=True)
class _ModelRawMetrics:
    weighted_read_nll: float
    mean_jsd: float
    mean_l1: float
    contrast_errors: dict[str, float]
    contrast_weights: dict[str, float]
    per_gene_jsd: dict[str, float]


def _assert_dataset_split_isolation(test_dataset: Stage2Dataset, split_guard: Stage2SplitGuard, split_clean: str) -> None:
    role_by_sample = {a.sample_id: a.role for a in split_guard.manifest.assignments}
    all_sids = {s.sample_id for s in test_dataset.samples}
    for pair in test_dataset.contrast_pairs:
        all_sids.add(pair.treated.sample_id)
        all_sids.add(pair.control.sample_id)
    forbidden = sorted(sid for sid in all_sids if role_by_sample.get(sid) in {"confirmation_locked", "train"})
    if forbidden:
        raise ValueError(f"Refusing Gate G-S2 evaluation: dataset contains confirmation_locked/train sample(s): {forbidden}")
    if split_clean in {"val", "test"}:
        mismatched = sorted(f"{sid}:{role_by_sample[sid]}" for sid in all_sids if sid in role_by_sample and role_by_sample[sid] != split_clean)
        if mismatched:
            raise ValueError(f"Refusing Gate G-S2 evaluation for split={split_clean!r}: manifest role mismatch on sample(s) {mismatched}")


def _validate_gate_gs2_inputs(
    *,
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_model_name: str,
    split_guard: Stage2SplitGuard,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    split_name: str,
    alphagenome_records: Sequence[AlphaGenomeEvalRecord],
    cryptic_exon_loci: Sequence[CrypticExonLocusSpec],
    n_bootstrap: int,
    seed: int,
) -> tuple[str, str, str, str, int, int, tuple[AlphaGenomeEvalRecord, ...], tuple[CrypticExonLocusSpec, ...]]:
    if not isinstance(test_dataset, Stage2Dataset) or len(test_dataset.samples) == 0:
        raise ValueError("test_dataset must be a non-empty Stage2Dataset")
    if not isinstance(predictions_by_model, Mapping) or len(predictions_by_model) == 0:
        raise ValueError("predictions_by_model must be a non-empty Mapping")
    primary_name = _require_non_empty_str(primary_model_name, "primary_model_name")
    if primary_name not in predictions_by_model:
        raise ValueError(f"primary_model_name {primary_name!r} not found in predictions_by_model")
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    if split_guard.manifest.policy.allow_training_on_eval_only_outputs is not False:
        raise ValueError("split_guard.manifest.policy.allow_training_on_eval_only_outputs must be False")

    ckpt_path_str = _require_non_empty_str(str(checkpoint_path), "checkpoint_path")
    ckpt_sha = _require_non_empty_str(checkpoint_sha256, "checkpoint_sha256").strip()
    split_clean = _require_non_empty_str(split_name, "split_name").strip().lower()
    if split_clean in {"train", "confirmation_locked"} or "confirmation_locked" in split_clean:
        raise ValueError(f"Evaluating split_name={split_name!r} is strictly forbidden (D037)")

    n_boot = _require_int(n_bootstrap, "n_bootstrap", min_value=1)
    seed_val = _require_int(seed, "seed")
    ag_records_t = tuple(alphagenome_records)
    if any(not isinstance(rec, AlphaGenomeEvalRecord) for rec in ag_records_t):
        raise ValueError("All alphagenome_records items must be AlphaGenomeEvalRecord instances")
    loci_t = tuple(cryptic_exon_loci)
    if any(not isinstance(loc, CrypticExonLocusSpec) for loc in loci_t):
        raise ValueError("All cryptic_exon_loci items must be CrypticExonLocusSpec instances")

    _assert_dataset_split_isolation(test_dataset, split_guard, split_clean)
    return primary_name, ckpt_path_str, ckpt_sha, split_clean, n_boot, seed_val, ag_records_t, loci_t


def _build_model_split_summaries(
    *,
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    per_model_raw: Mapping[str, _ModelRawMetrics],
    model_names: Sequence[str],
    split_name: str,
    primary_meanshift: str | None,
    primary_rhaister: str | None,
    primary_marginal: str | None,
    n_bootstrap: int,
    seed: int,
) -> dict[str, SplitEvalSummary]:
    n_samples = len(test_dataset.samples)
    n_identifiable = sum(1 for s in test_dataset.samples if float(s.identifiability_weight) > 0.0)
    n_contrasts = len(test_dataset.contrast_pairs)
    summaries: dict[str, SplitEvalSummary] = {}

    for m_name in model_names:
        raw = per_model_raw[m_name]
        nr_ms = (
            compute_normalized_recovery(
                raw.contrast_errors, per_model_raw[primary_meanshift].contrast_errors,
                split_name=split_name, model_name=m_name, baseline_name=primary_meanshift, weights=raw.contrast_weights,
            )
            if (primary_meanshift is not None and raw.contrast_errors) else None
        )
        nr_rh = (
            compute_normalized_recovery(
                raw.contrast_errors, per_model_raw[primary_rhaister].contrast_errors,
                split_name=split_name, model_name=m_name, baseline_name=primary_rhaister, weights=raw.contrast_weights,
            )
            if (primary_rhaister is not None and raw.contrast_errors) else None
        )
        marg_preds = predictions_by_model[primary_marginal] if (primary_marginal is not None and m_name != primary_marginal) else None
        dj_res = compute_delta_j_metrics(
            test_dataset, predictions_by_model[m_name], model_name=m_name, marginal_predictions=marg_preds, n_bootstrap=n_bootstrap, seed=seed,
        )
        summaries[m_name] = SplitEvalSummary(
            split_name=split_name, model_name=m_name, n_samples=n_samples, n_identifiable_samples=n_identifiable,
            n_contrasts=n_contrasts, weighted_read_nll=raw.weighted_read_nll, mean_jsd=raw.mean_jsd, mean_l1=raw.mean_l1,
            normalized_recovery_vs_meanshift=nr_ms, normalized_recovery_vs_rhaister=nr_rh, delta_j_metrics=dj_res,
        )
    return summaries


def _compute_subgates_and_cis(
    *,
    primary_name: str,
    model_names: Sequence[str],
    per_model_raw: Mapping[str, _ModelRawMetrics],
    primary_dj: DeltaJMetricResult,
    meanshift_names: Sequence[str],
    rhaister_names: Sequence[str],
    static_names: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> tuple[GateStatus, dict[str, GateStatus], tuple[PairedBootstrapCI, ...]]:
    primary_gene_jsd = per_model_raw[primary_name].per_gene_jsd
    ci_by_comparator: dict[str, PairedBootstrapCI] = {}
    all_cis: list[PairedBootstrapCI] = []

    for comp_name in model_names:
        if comp_name == primary_name:
            continue
        comp_gene_jsd = per_model_raw[comp_name].per_gene_jsd
        if primary_gene_jsd and comp_gene_jsd:
            ci = paired_gene_bootstrap_ci(
                primary_gene_jsd,
                comp_gene_jsd,
                metric_name="isoform_jsd",
                comparator_name=comp_name,
                higher_is_better=False,
                n_bootstrap=n_bootstrap,
                alpha=0.05,
                seed=seed,
            )
            ci_by_comparator[comp_name] = ci
            all_cis.append(ci)

    if primary_dj.bootstrap_vs_marginal_ci is not None:
        all_cis.append(primary_dj.bootstrap_vs_marginal_ci)

    def _bucket_status(bucket: Sequence[str]) -> GateStatus:
        available = [ci_by_comparator[n] for n in bucket if n in ci_by_comparator]
        if not available:
            return "NOT_AVAILABLE"
        return "PASS" if all(c.ci_strictly_positive for c in available) else "FAIL"

    subgate_statuses: dict[str, GateStatus] = {
        "beat_meanshift_ci": _bucket_status(meanshift_names),
        "beat_rhaister_ci": _bucket_status(rhaister_names),
        "beat_marginal_delta_j_ci": primary_dj.status,
        "beat_static_baselines_ci": _bucket_status(static_names),
    }
    req_vals = [subgate_statuses[k] for k in _REQUIRED_SUBGATES]
    if all(v == "PASS" for v in req_vals):
        overall: GateStatus = "PASS"
    elif any(v == "FAIL" for v in req_vals):
        overall = "FAIL"
    else:
        overall = "NOT_AVAILABLE"
    return overall, subgate_statuses, tuple(all_cis)


def evaluate_gate_gs2(
    *,
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_model_name: str,
    split_guard: Stage2SplitGuard,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    split_name: str = "test",
    alphagenome_records: Sequence[AlphaGenomeEvalRecord] = (),
    cryptic_exon_loci: Sequence[CrypticExonLocusSpec] = (),
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> GateGS2Report:
    """Execute single-touch `Gate G-S2` evaluation and return an `R03`-honest `GateGS2Report`.

    Rules:
        - Refuses empty `test_dataset`, missing `primary_model_name`, or `confirmation_locked` samples.
        - Never relaxes thresholds: `overall_status == "PASS"` requires every required sub-gate
          (`beat_meanshift_ci`, `beat_rhaister_ci`, `beat_marginal_delta_j_ci`,
          `beat_static_baselines_ci`) to be `"PASS"`; absent cohorts are recorded `"NOT_AVAILABLE"`.
    """
    primary_name, ckpt_path_str, ckpt_sha, split_clean, n_boot, seed_val, ag_records_t, loci_t = _validate_gate_gs2_inputs(
        test_dataset=test_dataset, predictions_by_model=predictions_by_model, primary_model_name=primary_model_name,
        split_guard=split_guard, checkpoint_path=checkpoint_path, checkpoint_sha256=checkpoint_sha256,
        split_name=split_name, alphagenome_records=alphagenome_records, cryptic_exon_loci=cryptic_exon_loci,
        n_bootstrap=n_bootstrap, seed=seed,
    )

    emp_pi_by_key = {(s.sample_id, s.gene_id): _empirical_isoform_proportions(s.likelihoods) for s in test_dataset.samples}
    loss_fn = LayerBIdentifiabilityLoss()
    model_names = sorted(predictions_by_model.keys())
    meanshift_names, rhaister_names, marginal_names, static_names = _classify_comparators(model_names, primary_name)

    per_model_raw: dict[str, _ModelRawMetrics] = {}
    for m_name in model_names:
        preds = predictions_by_model[m_name]
        if not isinstance(preds, Mapping):
            raise ValueError(f"predictions_by_model[{m_name!r}] must be a Mapping, got {type(preds).__name__}")
        w_nll, m_jsd, m_l1, jsd_by_key = _evaluate_model_per_sample_metrics(
            test_dataset, preds, model_name=m_name, emp_pi_by_key=emp_pi_by_key, loss_fn=loss_fn
        )
        c_errs, c_weights, gene_jsd = _build_contrast_and_gene_errors(test_dataset, jsd_by_key)
        per_model_raw[m_name] = _ModelRawMetrics(w_nll, m_jsd, m_l1, c_errs, c_weights, gene_jsd)

    model_summaries = _build_model_split_summaries(
        test_dataset=test_dataset, predictions_by_model=predictions_by_model, per_model_raw=per_model_raw,
        model_names=model_names, split_name=split_clean,
        primary_meanshift=meanshift_names[0] if meanshift_names else None,
        primary_rhaister=rhaister_names[0] if rhaister_names else None,
        primary_marginal=marginal_names[0] if marginal_names else None,
        n_bootstrap=n_boot, seed=seed_val,
    )
    overall_status, subgate_statuses, all_cis = _compute_subgates_and_cis(
        primary_name=primary_name, model_names=model_names, per_model_raw=per_model_raw,
        primary_dj=model_summaries[primary_name].delta_j_metrics,
        meanshift_names=meanshift_names, rhaister_names=rhaister_names, static_names=static_names,
        n_bootstrap=n_boot, seed=seed_val,
    )
    receipt = _build_single_touch_receipt(
        test_dataset=test_dataset, split_guard=split_guard, checkpoint_path=ckpt_path_str, checkpoint_sha256=ckpt_sha
    )
    primary_summary = model_summaries[primary_name]
    notes: list[str] = [
        f"primary_model={primary_name}; split={split_clean}; models_evaluated={len(model_names)}; "
        f"samples={primary_summary.n_samples} (identifiable={primary_summary.n_identifiable_samples}); "
        f"genes={receipt.test_gene_count}; contrasts={primary_summary.n_contrasts}; confirmation_locked_touched=False.",
        f"alphagenome_eval_records={len(ag_records_t)} (usage_policy={EVAL_ONLY_CACHE_MARKER}); "
        f"cryptic_exon_loci={len(loci_t)}.",
    ]
    for sg_key in _REQUIRED_SUBGATES:
        if subgate_statuses[sg_key] != "PASS":
            notes.append(f"R03 subgate {sg_key}={subgate_statuses[sg_key]} (thresholds never relaxed).")

    return GateGS2Report(
        schema_version=GATE_GS2_SCHEMA_VERSION, overall_status=overall_status, subgate_statuses=subgate_statuses,
        split_summaries={split_clean: model_summaries}, paired_bootstrap_cis=all_cis,
        alphagenome_eval_records=ag_records_t, cryptic_exon_loci=loci_t, test_receipt=receipt, notes=tuple(notes),
    )
