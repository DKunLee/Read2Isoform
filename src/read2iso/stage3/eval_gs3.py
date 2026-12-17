"""Single-touch, `R03`-honest `Gate G-S3` evaluation for `Stage 3` (`Iso2Struct-PPI`, `M15-T3`).

Implements `read2iso.stage3.eval_gs3` matching `src/read2iso/stage3/eval_gs3.pyi` (`D037`/`D038`/`D044`/`D045`):
  - Enforces non-empty `test_dataset`, strict `D037` isolation (`confirmation_locked` samples and
    forbidden genes refused), and strict `STRING v12` channel hygiene (`experimental` + `database`
    only; `textmining`/`coexpression` hard-excluded).
  - Computes paired gene-level bootstrap `95%` CIs (`higher_is_better=False` on JSD so positive
    `mean_diff` indicates candidate improvement) against canonical gene-level Static `STRING`,
    base `Stage 2`, and `Zo1IsoOperator` (`K_iso` vs. gene `STRING`).
  - Produces 3-regime split breakdowns (`Transport`, `Unseen_p`, `Zero_shot_c`) with both JSD and
    exact Systema `Pearson Delta_pert`, Spliceosome/CORUM/Reactome Complex-Mate `Precision@5`,
    Goodarzi `A -> B -> C -> D` causal-chain concordance, explicit `unresolved_dimensions` table,
    SHA-256 `SingleTouchTestReceipt` (`confirmation_locked_touched=False`), and canonical JSON
    serialization (`gate_gs3_report_to_dict`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, is_dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import Stage2Dataset, WithinPlatformContrastPair
from read2iso.stage2.eval_gs2 import (
    GateStatus,
    PairedBootstrapCI,
    SingleTouchTestReceipt,
    _build_contrast_and_gene_errors,
    _empirical_isoform_proportions,
    _jensen_shannon_divergence,
    _validate_prediction_for_sample,
    paired_gene_bootstrap_ci,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage3.domains_idr import IdrSafetyAuditReport, IsoformStructuralDelta
from read2iso.stage3.feedback import (
    SelectivePredictionCurve,
    Zo1OperatorDiagnostics,
    compute_systema_pearson_delta_pert,
    project_logits_to_simplex,
)
from read2iso.stage3.ppi_rewire import (
    ALLOWED_STRING_CHANNELS,
    FORBIDDEN_STRING_CHANNELS,
    GeneIsoformPpiKernel,
    StringHygieneAudit,
)
from read2iso.stage3.proteoform import ProteoformConcordanceReport

GATE_GS3_SCHEMA_VERSION: int = 1
MS_CONCORDANCE_THRESHOLD: float = 0.85
IDR_SAFETY_THRESHOLD: float = 0.95
EJC_NMD_ACCURACY_THRESHOLD: float = 0.90
EJC_NMD_F1_THRESHOLD: float = 0.85

RegimeName = Literal["Transport", "Unseen_p", "Zero_shot_c"]
ResolutionStatus = Literal["RESOLVED", "PARTIAL", "UNRESOLVED"]

_CANONICAL_REGIMES: tuple[RegimeName, ...] = ("Transport", "Unseen_p", "Zero_shot_c")
_VALID_REGIMES: frozenset[str] = frozenset(_CANONICAL_REGIMES)
_VALID_RESOLUTION_STATUSES: frozenset[str] = frozenset({"RESOLVED", "PARTIAL", "UNRESOLVED"})
_VALID_GATE_STATUSES: frozenset[str] = frozenset({"PASS", "FAIL", "NOT_AVAILABLE"})
_REQUIRED_SUBGATES: tuple[str, ...] = (
    "ejc_nmd_accuracy_and_f1",
    "xu2026_ms_concordance_gt_85",
    "idr_safety_audit_ge_95",
    "string_channel_hygiene",
    "beat_static_string_ci",
    "zo1_k_iso_vs_perturbed_mean",
)
_PERT_SUFFIX_RE = re.compile(
    r"(?:_|-)(?:kd|ko|oe|crispri|crispra|crispr|shrna|sirna|aso|pert|knockdown|knockout|overexpression)$",
    flags=re.IGNORECASE,
)
_EPS: float = 1e-12
_DIR_TOL: float = 1e-9

__all__ = [
    "EJC_NMD_ACCURACY_THRESHOLD",
    "EJC_NMD_F1_THRESHOLD",
    "GATE_GS3_SCHEMA_VERSION",
    "IDR_SAFETY_THRESHOLD",
    "MS_CONCORDANCE_THRESHOLD",
    "CausalChainAuditReport",
    "ComplexMatePrecisionResult",
    "GateGS3Report",
    "RegimeBreakdownRow",
    "RegimeName",
    "ResolutionStatus",
    "UnresolvedDimensionEntry",
    "build_default_unresolved_dimensions",
    "classify_contrast_regime",
    "compute_complex_mate_precision_at_k",
    "evaluate_gate_gs3",
    "gate_gs3_report_to_dict",
    "run_goodarzi_causal_chain_audit",
]


# ---------------------------------------------------------------------------
# Private validation & canonical serialization helpers
# ---------------------------------------------------------------------------


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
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
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _canonical_json_sha256(obj: object) -> str:
    encoded = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_pert_key(pert_id: str) -> str:
    cleaned = pert_id.strip()
    stripped = _PERT_SUFFIX_RE.sub("", cleaned).strip()
    return (stripped or cleaned).upper()


def _lookup_gene_mapping(mapping: Mapping[str, object], gene_id: str) -> object | None:
    if gene_id in mapping:
        return mapping[gene_id]
    base = strip_ensembl_version(gene_id)
    if base in mapping:
        return mapping[base]
    return None


def _to_json_safe(obj: object) -> object:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float encountered during JSON serialization: {obj!r}")
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite numpy float encountered during JSON serialization: {val!r}")
        return val
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(item) for item in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_json_safe(asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_safe(v) for v in obj)
    raise TypeError(f"Unsupported type for canonical JSON serialization: {type(obj).__name__}")


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeBreakdownRow:
    """Quantitative `Gate G-S3` breakdown for one generalization regime (`Transport`, `Unseen_p`, `Zero_shot_c`)."""

    regime: RegimeName
    n_contrasts: int
    n_genes: int
    n_perturbations: int
    mean_jsd: float
    static_string_mean_jsd: float
    jsd_gain_vs_static_string: float
    systema_pearson_delta_pert: float
    static_string_systema_pearson: float
    normalized_recovery_vs_perturbed_mean: float

    def __post_init__(self) -> None:
        if self.regime not in _VALID_REGIMES:
            raise ValueError(f"regime must be one of {_CANONICAL_REGIMES}, got {self.regime!r}")
        object.__setattr__(self, "n_contrasts", _require_int(self.n_contrasts, "n_contrasts", min_value=0))
        object.__setattr__(self, "n_genes", _require_int(self.n_genes, "n_genes", min_value=0))
        object.__setattr__(self, "n_perturbations", _require_int(self.n_perturbations, "n_perturbations", min_value=0))
        object.__setattr__(self, "mean_jsd", _require_finite_float(self.mean_jsd, "mean_jsd", min_value=0.0))
        object.__setattr__(
            self,
            "static_string_mean_jsd",
            _require_finite_float(self.static_string_mean_jsd, "static_string_mean_jsd", min_value=0.0),
        )
        object.__setattr__(
            self,
            "jsd_gain_vs_static_string",
            _require_finite_float(self.jsd_gain_vs_static_string, "jsd_gain_vs_static_string"),
        )
        object.__setattr__(
            self,
            "systema_pearson_delta_pert",
            _require_finite_float(
                self.systema_pearson_delta_pert, "systema_pearson_delta_pert", min_value=-1.0, max_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "static_string_systema_pearson",
            _require_finite_float(
                self.static_string_systema_pearson, "static_string_systema_pearson", min_value=-1.0, max_value=1.0
            ),
        )
        object.__setattr__(
            self,
            "normalized_recovery_vs_perturbed_mean",
            _require_finite_float(
                self.normalized_recovery_vs_perturbed_mean, "normalized_recovery_vs_perturbed_mean"
            ),
        )


@dataclass(frozen=True)
class ComplexMatePrecisionResult:
    """Spliceosome / CORUM / Reactome Complex-Mate `Precision@k` evaluation (`D045`)."""

    model_name: str
    k: int
    n_queries_evaluated: int
    precision_at_k: float
    null_precision_at_k: float
    lift_over_null: float
    status: GateStatus

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_name, "model_name")
        object.__setattr__(self, "k", _require_int(self.k, "k", min_value=1))
        object.__setattr__(
            self, "n_queries_evaluated", _require_int(self.n_queries_evaluated, "n_queries_evaluated", min_value=0)
        )
        object.__setattr__(
            self, "precision_at_k", _require_finite_float(self.precision_at_k, "precision_at_k", min_value=0.0, max_value=1.0)
        )
        object.__setattr__(
            self,
            "null_precision_at_k",
            _require_finite_float(self.null_precision_at_k, "null_precision_at_k", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self, "lift_over_null", _require_finite_float(self.lift_over_null, "lift_over_null", min_value=-1.0, max_value=1.0)
        )
        if self.status not in _VALID_GATE_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VALID_GATE_STATUSES)}, got {self.status!r}")


@dataclass(frozen=True)
class CausalChainAuditReport:
    """Goodarzi *Nat. Methods* 2026 In-World Causal-Chain Audit (`A -> B -> C -> D`).

    Chain stages:
        - `A -> B`: RBP perturbation -> predicted vs. observed isoform shift direction/magnitude.
        - `B -> C`: isoform shift -> proteoform survival & rigid-domain structural delta consistency.
        - `C -> D`: proteoform/domain delta -> isoform-rewired PPI edge retention consistency.
    """

    n_evaluated_edges: int
    a_to_b_concordance: float
    b_to_c_concordance: float
    c_to_d_concordance: float
    end_to_end_abcd_concordance: float
    status: GateStatus

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "n_evaluated_edges", _require_int(self.n_evaluated_edges, "n_evaluated_edges", min_value=0)
        )
        for fname in (
            "a_to_b_concordance",
            "b_to_c_concordance",
            "c_to_d_concordance",
            "end_to_end_abcd_concordance",
        ):
            object.__setattr__(
                self, fname, _require_finite_float(getattr(self, fname), fname, min_value=0.0, max_value=1.0)
            )
        if self.status not in _VALID_GATE_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VALID_GATE_STATUSES)}, got {self.status!r}")


@dataclass(frozen=True)
class UnresolvedDimensionEntry:
    """Explicit mapped-uncertainty / unresolved-dimension disclosure (`D045`, Goodarzi/Bunne)."""

    dimension: str
    status: ResolutionStatus
    measured_metric: str
    value: str
    mitigation_milestone: str
    notes: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.dimension, "dimension")
        if self.status not in _VALID_RESOLUTION_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(_VALID_RESOLUTION_STATUSES)}, got {self.status!r}"
            )
        _require_non_empty_str(self.measured_metric, "measured_metric")
        _require_non_empty_str(self.value, "value")
        _require_non_empty_str(self.mitigation_milestone, "mitigation_milestone")
        if not isinstance(self.notes, str):
            raise ValueError(f"notes must be a str, got {type(self.notes).__name__}")


@dataclass(frozen=True)
class GateGS3Report:
    """Complete, `R03`-honest single-touch `Gate G-S3` report."""

    schema_version: int
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    proteoform_concordance: ProteoformConcordanceReport
    idr_safety_audit: IdrSafetyAuditReport
    string_hygiene_audit: StringHygieneAudit
    primary_vs_static_string_ci: PairedBootstrapCI
    primary_vs_base_stage2_ci: PairedBootstrapCI
    zo1_k_iso_diagnostics: Zo1OperatorDiagnostics
    zo1_gene_string_diagnostics: Zo1OperatorDiagnostics
    zo1_k_iso_vs_gene_string_ci: PairedBootstrapCI
    regime_breakdown: tuple[RegimeBreakdownRow, ...]
    complex_mate_precision_k_iso: ComplexMatePrecisionResult
    complex_mate_precision_gene_string: ComplexMatePrecisionResult
    selective_prediction: SelectivePredictionCurve
    causal_chain_audit: CausalChainAuditReport
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    boltz2_spot_check: Mapping[str, object]
    test_receipt: SingleTouchTestReceipt
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", _require_int(self.schema_version, "schema_version", min_value=1))
        if self.overall_status not in _VALID_GATE_STATUSES:
            raise ValueError(
                f"overall_status must be one of {sorted(_VALID_GATE_STATUSES)}, got {self.overall_status!r}"
            )
        if not isinstance(self.subgate_statuses, Mapping):
            raise ValueError("subgate_statuses must be a Mapping")
        for key, status in self.subgate_statuses.items():
            _require_non_empty_str(key, "subgate_statuses key")
            if status not in _VALID_GATE_STATUSES:
                raise ValueError(f"subgate_statuses[{key!r}] invalid: {status!r}")


# ---------------------------------------------------------------------------
# Regime Classification, Complex-Mate Precision@k, Causal Chain & Unresolved Dims
# ---------------------------------------------------------------------------


def classify_contrast_regime(
    perturbation_id: str,
    cell_context: str,
    *,
    train_perturbations: frozenset[str],
    train_cell_contexts: frozenset[str],
) -> RegimeName:
    """Classify one evaluation contrast into `Transport`, `Unseen_p`, or `Zero_shot_c`.

    Regime rules (`D045` / `Zo-1`):
        - `Transport`: `perturbation_id` was observed in `train_perturbations` (cross-context
          or in-context transport of a known perturbation).
        - `Unseen_p`: `perturbation_id` was NOT observed in `train_perturbations`, while
          `cell_context` WAS observed in `train_cell_contexts`.
        - `Zero_shot_c`: neither `perturbation_id` nor `cell_context` was observed during training.
    """
    p_clean = _require_non_empty_str(perturbation_id, "perturbation_id").strip()
    c_clean = _require_non_empty_str(cell_context, "cell_context").strip()
    if isinstance(train_perturbations, (str, bytes)) or isinstance(train_cell_contexts, (str, bytes)):
        raise ValueError("train_perturbations and train_cell_contexts must be frozenset[str], not bare strings")

    train_p_exact = {str(p).strip() for p in train_perturbations if str(p).strip()}
    train_p_upper = {p.upper() for p in train_p_exact}
    train_c_exact = {str(c).strip() for c in train_cell_contexts if str(c).strip()}
    train_c_upper = {c.upper() for c in train_c_exact}

    p_seen = (p_clean in train_p_exact) or (p_clean.upper() in train_p_upper)
    c_seen = (c_clean in train_c_exact) or (c_clean.upper() in train_c_upper)

    if p_seen:
        return "Transport"
    if c_seen:
        return "Unseen_p"
    return "Zero_shot_c"


def _resolve_complex_set(
    pert_id: str,
    memberships_exact: Mapping[str, frozenset[str]],
    memberships_norm: Mapping[str, frozenset[str]],
) -> frozenset[str]:
    cleaned = pert_id.strip()
    if cleaned in memberships_exact:
        return memberships_exact[cleaned]
    if cleaned.upper() in memberships_norm:
        return memberships_norm[cleaned.upper()]
    norm = _normalize_pert_key(cleaned)
    return memberships_norm.get(norm, frozenset())


def compute_complex_mate_precision_at_k(
    response_vectors_by_pert: Mapping[str, np.ndarray],
    complex_memberships: Mapping[str, frozenset[str]],
    *,
    model_name: str,
    k: int = 5,
) -> ComplexMatePrecisionResult:
    """Compute top-`k` cosine-neighbor Spliceosome/CORUM Complex-Mate `Precision@k` and exact null baseline."""
    m_name = _require_non_empty_str(model_name, "model_name")
    k_val = _require_int(k, "k", min_value=1)
    if not isinstance(response_vectors_by_pert, Mapping):
        raise ValueError(f"response_vectors_by_pert must be a Mapping, got {type(response_vectors_by_pert).__name__}")
    if not isinstance(complex_memberships, Mapping):
        raise ValueError(f"complex_memberships must be a Mapping, got {type(complex_memberships).__name__}")

    perts = sorted(str(p).strip() for p in response_vectors_by_pert)
    if len(perts) != len(response_vectors_by_pert) or any(not p for p in perts):
        raise ValueError("response_vectors_by_pert keys must be unique non-empty strings")

    if len(perts) < 2:
        return ComplexMatePrecisionResult(
            model_name=m_name,
            k=k_val,
            n_queries_evaluated=0,
            precision_at_k=0.0,
            null_precision_at_k=0.0,
            lift_over_null=0.0,
            status="NOT_AVAILABLE",
        )

    raw_by_clean = {str(p).strip(): v for p, v in response_vectors_by_pert.items()}
    vec_dim: int | None = None
    unit_rows: list[np.ndarray] = []
    for p in perts:
        arr = np.asarray(raw_by_clean[p], dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
            raise ValueError(f"Response vector for perturbation {p!r} must be a non-empty finite 1-D array")
        if vec_dim is None:
            vec_dim = int(arr.size)
        elif arr.size != vec_dim:
            raise ValueError(f"Response vector length mismatch for {p!r}: expected {vec_dim}, got {arr.size}")
        norm = float(np.linalg.norm(arr))
        unit_rows.append((arr / norm) if norm > _EPS else np.zeros((vec_dim,), dtype=np.float64))

    mat = np.vstack(unit_rows)
    cos_sim = np.clip(mat @ mat.T, -1.0, 1.0)

    memberships_exact: dict[str, frozenset[str]] = {}
    memberships_norm: dict[str, frozenset[str]] = {}
    for key, complexes in complex_memberships.items():
        if isinstance(complexes, (str, bytes)):
            raise ValueError(f"complex_memberships[{key!r}] must be a set/sequence of complex IDs, not a bare string")
        c_set = frozenset(str(c).strip() for c in complexes if str(c).strip())
        k_clean = str(key).strip()
        if not k_clean:
            continue
        memberships_exact[k_clean] = c_set
        memberships_norm[k_clean.upper()] = memberships_norm.get(k_clean.upper(), frozenset()) | c_set
        norm_k = _normalize_pert_key(k_clean)
        memberships_norm[norm_k] = memberships_norm.get(norm_k, frozenset()) | c_set

    pert_complexes = [_resolve_complex_set(p, memberships_exact, memberships_norm) for p in perts]
    n_other = len(perts) - 1
    eff_k = min(k_val, n_other)

    precisions: list[float] = []
    nulls: list[float] = []
    for idx_q in range(len(perts)):
        c_q = pert_complexes[idx_q]
        if not c_q:
            continue
        mates = {idx_p for idx_p in range(len(perts)) if idx_p != idx_q and bool(c_q & pert_complexes[idx_p])}
        if not mates:
            continue
        ranked_others = sorted(
            (idx_p for idx_p in range(len(perts)) if idx_p != idx_q),
            key=lambda idx_p: (-float(cos_sim[idx_q, idx_p]), perts[idx_p]),
        )
        top_k = ranked_others[:eff_k]
        hits = sum(1 for idx_p in top_k if idx_p in mates)
        precisions.append(float(hits) / float(eff_k))
        nulls.append(float(len(mates)) / float(n_other))

    if not precisions:
        return ComplexMatePrecisionResult(
            model_name=m_name,
            k=k_val,
            n_queries_evaluated=0,
            precision_at_k=0.0,
            null_precision_at_k=0.0,
            lift_over_null=0.0,
            status="NOT_AVAILABLE",
        )

    mean_prec = float(min(max(math.fsum(precisions) / float(len(precisions)), 0.0), 1.0))
    mean_null = float(min(max(math.fsum(nulls) / float(len(nulls)), 0.0), 1.0))
    lift = float(mean_prec - mean_null)
    status: GateStatus = "PASS" if lift > 0.0 else "FAIL"
    return ComplexMatePrecisionResult(
        model_name=m_name,
        k=k_val,
        n_queries_evaluated=len(precisions),
        precision_at_k=mean_prec,
        null_precision_at_k=mean_null,
        lift_over_null=lift,
        status=status,
    )


def run_goodarzi_causal_chain_audit(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    ppi_kernel: GeneIsoformPpiKernel,
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
) -> CausalChainAuditReport:
    """Audit Goodarzi `A -> B -> C -> D` causal-chain consistency across perturbation contrasts."""
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    if not isinstance(predictions, Mapping):
        raise ValueError(f"predictions must be a Mapping, got {type(predictions).__name__}")
    if not isinstance(ppi_kernel, GeneIsoformPpiKernel):
        raise ValueError(f"ppi_kernel must be GeneIsoformPpiKernel, got {type(ppi_kernel).__name__}")
    if not isinstance(structural_deltas_by_gene, Mapping):
        raise ValueError(
            f"structural_deltas_by_gene must be a Mapping, got {type(structural_deltas_by_gene).__name__}"
        )

    ident_pairs = [
        pair
        for pair in dataset.contrast_pairs
        if min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight)) > 0.0
    ]
    eval_pairs = ident_pairs if ident_pairs else list(dataset.contrast_pairs)
    if not eval_pairs:
        return CausalChainAuditReport(
            n_evaluated_edges=0,
            a_to_b_concordance=0.0,
            b_to_c_concordance=0.0,
            c_to_d_concordance=0.0,
            end_to_end_abcd_concordance=0.0,
            status="NOT_AVAILABLE",
        )

    ab_flags: list[float] = []
    bc_flags: list[float] = []
    cd_flags: list[float] = []
    abcd_flags: list[float] = []

    for pair in eval_pairs:
        t_key = (pair.treated.sample_id, pair.treated.gene_id)
        if t_key not in predictions:
            raise ValueError(f"Missing prediction for contrast treated key {t_key!r} in causal-chain audit")
        _, pi_pred_t, _ = _validate_prediction_for_sample(
            predictions[t_key], pair.treated, context="run_goodarzi_causal_chain_audit[treated]"
        )

        c_key = (pair.control.sample_id, pair.control.gene_id)
        if c_key in predictions:
            _, pi_pred_c, _ = _validate_prediction_for_sample(
                predictions[c_key], pair.control, context="run_goodarzi_causal_chain_audit[control]"
            )
        else:
            pi_pred_c = project_logits_to_simplex(pair.control.anchor_logits)

        raw_deltas = _lookup_gene_mapping(structural_deltas_by_gene, pair.gene_id)
        raw_retention = _lookup_gene_mapping(ppi_kernel.isoform_retention_by_gene, pair.gene_id)
        if not isinstance(raw_deltas, Mapping) or raw_retention is None:
            continue

        ret_arr = np.asarray(raw_retention, dtype=np.float64).ravel()
        tx_ids = pair.treated.transcript_ids
        k_known = min(len(tx_ids), pi_pred_t.size, pi_pred_c.size, ret_arr.size)
        if k_known == 0:
            continue

        disrupt_vals: list[float] = []
        matched_indices: list[int] = []
        for idx in range(k_known):
            delta_obj = raw_deltas.get(tx_ids[idx])
            if delta_obj is None:
                delta_obj = raw_deltas.get(strip_ensembl_version(tx_ids[idx]))
            if delta_obj is not None:
                if not isinstance(delta_obj, IsoformStructuralDelta):
                    raise ValueError(
                        f"structural_deltas_by_gene[{pair.gene_id!r}][{tx_ids[idx]!r}] must be IsoformStructuralDelta"
                    )
                disrupt_vals.append(float(delta_obj.structural_disruption_score))
                matched_indices.append(idx)
        if not matched_indices:
            continue

        obs_t = _empirical_isoform_proportions(pair.treated.likelihoods)
        obs_c = _empirical_isoform_proportions(pair.control.likelihoods)
        delta_obs = obs_t - obs_c
        delta_pred = pi_pred_t - pi_pred_c

        # A -> B: RBP perturbation -> predicted vs. observed isoform shift direction
        norm_obs = float(np.linalg.norm(delta_obs))
        norm_pred = float(np.linalg.norm(delta_pred))
        if norm_obs <= _EPS and norm_pred <= _EPS:
            ab_ok = True
        elif norm_obs > _EPS and norm_pred > _EPS:
            ab_ok = float(np.dot(delta_pred, delta_obs)) > 0.0
        else:
            ab_ok = False

        # B -> C: isoform shift -> expected rigid-domain/structural disruption delta direction
        idx_arr = np.asarray(matched_indices, dtype=np.int64)
        disrupt_vec = np.asarray(disrupt_vals, dtype=np.float64)
        pred_delta_disrupt = float(np.dot(delta_pred[idx_arr], disrupt_vec))
        obs_delta_disrupt = float(np.dot(delta_obs[idx_arr], disrupt_vec))
        if abs(obs_delta_disrupt) <= _DIR_TOL and abs(pred_delta_disrupt) <= _DIR_TOL:
            bc_ok = True
        else:
            bc_ok = (pred_delta_disrupt * obs_delta_disrupt) > 0.0

        # C -> D: proteoform/domain delta -> isoform-rewired PPI edge retention consistency
        ret_sub = ret_arr[idx_arr]
        ret_bounded = bool(np.all(np.isfinite(ret_sub)) and np.all((ret_sub >= 0.0) & (ret_sub <= 1.0)))
        pred_delta_ret = float(np.dot(delta_pred[idx_arr], ret_sub))
        obs_delta_ret = float(np.dot(delta_obs[idx_arr], ret_sub))
        if abs(obs_delta_ret) <= _DIR_TOL and abs(pred_delta_ret) <= _DIR_TOL:
            cd_dir_ok = True
        else:
            cd_dir_ok = (pred_delta_ret * obs_delta_ret) > 0.0
        cd_ok = ret_bounded and cd_dir_ok

        ab_flags.append(1.0 if ab_ok else 0.0)
        bc_flags.append(1.0 if bc_ok else 0.0)
        cd_flags.append(1.0 if cd_ok else 0.0)
        abcd_flags.append(1.0 if (ab_ok and bc_ok and cd_ok) else 0.0)

    n_eval = len(ab_flags)
    if n_eval == 0:
        return CausalChainAuditReport(
            n_evaluated_edges=0,
            a_to_b_concordance=0.0,
            b_to_c_concordance=0.0,
            c_to_d_concordance=0.0,
            end_to_end_abcd_concordance=0.0,
            status="NOT_AVAILABLE",
        )

    ab_rate = float(math.fsum(ab_flags) / float(n_eval))
    bc_rate = float(math.fsum(bc_flags) / float(n_eval))
    cd_rate = float(math.fsum(cd_flags) / float(n_eval))
    abcd_rate = float(math.fsum(abcd_flags) / float(n_eval))
    status: GateStatus = "PASS" if abcd_rate >= 0.5 else "FAIL"
    return CausalChainAuditReport(
        n_evaluated_edges=n_eval,
        a_to_b_concordance=ab_rate,
        b_to_c_concordance=bc_rate,
        c_to_d_concordance=cd_rate,
        end_to_end_abcd_concordance=abcd_rate,
        status=status,
    )


def build_default_unresolved_dimensions(
    *,
    ms_concordance: float,
    idr_pass_rate: float,
    n_donor_free: int,
    n_total_contrasts: int,
    boltz2_status: str,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `D045` mapped-uncertainty / unresolved-dimensions disclosure table."""
    ms_val = _require_finite_float(ms_concordance, "ms_concordance", min_value=0.0, max_value=1.0)
    idr_val = _require_finite_float(idr_pass_rate, "idr_pass_rate", min_value=0.0, max_value=1.0)
    n_df = _require_int(n_donor_free, "n_donor_free", min_value=0)
    n_tot = _require_int(n_total_contrasts, "n_total_contrasts", min_value=0)
    if n_tot > 0 and n_df > n_tot:
        raise ValueError(f"n_donor_free ({n_df}) cannot exceed n_total_contrasts ({n_tot})")
    b2_status = _require_non_empty_str(boltz2_status, "boltz2_status").strip()

    donor_free_frac = (float(n_df) / float(n_tot)) if n_tot > 0 else 0.0
    if n_tot == 0:
        donor_status: ResolutionStatus = "UNRESOLVED"
    elif n_df == 0:
        donor_status = "RESOLVED"
    elif donor_free_frac < 0.5:
        donor_status = "PARTIAL"
    else:
        donor_status = "UNRESOLVED"

    b2_upper = b2_status.upper()
    if b2_upper in {"OK", "PASS", "VERIFIED", "COMPLETED"}:
        b2_res: ResolutionStatus = "RESOLVED"
    elif b2_upper in {"DRY_RUN", "GATE_VERIFIED", "OFFLINE_SMOKE", "PARTIAL"}:
        b2_res = "PARTIAL"
    else:
        b2_res = "UNRESOLVED"

    return (
        UnresolvedDimensionEntry(
            dimension="proteoform_ms_translation_gap",
            status="RESOLVED" if ms_val > MS_CONCORDANCE_THRESHOLD else "PARTIAL",
            measured_metric="xu2026_ms_concordance",
            value=f"{ms_val:.4f}",
            mitigation_milestone="M15",
            notes=(
                "Xu et al. 2026 cortical neuron bottom-up MS proteogenomics validates dominant proteoform "
                "survival; low-abundance/tryptic-blind isoforms remain partially sampled."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="idr_disordered_interface_uncertainty",
            status="RESOLVED" if idr_val >= IDR_SAFETY_THRESHOLD else "PARTIAL",
            measured_metric="idr_safety_pass_rate",
            value=f"{idr_val:.4f}",
            mitigation_milestone="M15 / M16",
            notes=(
                "Rigid-domain vs. IDR disruption ordering is verified on reviewed UniProt profiles; "
                "SLiM/PTM-mediated fuzzy IDR interactions remain gated out of rigid co-folding."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="donor_free_perturbation_regime",
            status=donor_status,
            measured_metric="donor_free_contrast_fraction",
            value=f"{n_df}/{n_tot} ({donor_free_frac:.4f})",
            mitigation_milestone="M14.6",
            notes=(
                "Contrasts with zero Axis-C and Axis-P kernel mass fall back to Perturbed Mean / base "
                "Stage 2 generalization; M14.6 adds Evidence Dropout and expanded donor coverage."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="selective_boltz2_cofolding_coverage",
            status=b2_res,
            measured_metric="boltz2_spot_check_status",
            value=b2_status,
            mitigation_milestone="M15-T5 / M16",
            notes=(
                "MIT-licensed Boltz-2 selective co-folding is gated by pLDDT >= 70, IDR overlap <= 50%, "
                "and grounded RNA-motif support (AlphaFold 3 strictly blocked)."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="knockdown_efficacy_and_dose_duration",
            status="UNRESOLVED",
            measured_metric="perturbation_efficacy_conditioning",
            value="unconditioned_stage2c",
            mitigation_milestone="M14.6",
            notes=(
                "Explicit shRNA/CRISPR knockdown efficacy, dose, and exposure-duration conditioning "
                "(Zo-1 §4.2.1 / Bunne 2026) is scheduled for Stage 2-D (M14.6)."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="single_cell_kinetics_and_sequential_pert",
            status="UNRESOLVED",
            measured_metric="temporal_single_cell_distributional_eval",
            value="deferred_to_stage4",
            mitigation_milestone="M16-M17",
            notes=(
                "NanoNASC-seq splicing kinetics, single-cell E-distance/Wasserstein transport, and "
                "sequential A -> B perturbations are scheduled for Stage 4 (M16-M17)."
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Gate G-S3 Helpers & Main Entry Point
# ---------------------------------------------------------------------------


def _assert_stage3_d037_and_hygiene(
    *,
    test_dataset: Stage2Dataset,
    ppi_kernel: GeneIsoformPpiKernel,
    proteoform_concordance: ProteoformConcordanceReport,
    split_guard: Stage2SplitGuard,
) -> None:
    if not isinstance(test_dataset, Stage2Dataset) or len(test_dataset.samples) == 0:
        raise ValueError("test_dataset must be a non-empty Stage2Dataset")
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    if split_guard.manifest.policy.allow_training_on_eval_only_outputs is not False:
        raise ValueError("split_guard.manifest.policy.allow_training_on_eval_only_outputs must be False")
    if not isinstance(ppi_kernel, GeneIsoformPpiKernel):
        raise ValueError(f"ppi_kernel must be GeneIsoformPpiKernel, got {type(ppi_kernel).__name__}")

    # Enforce strict STRING v12 channel hygiene (D045).
    audit = ppi_kernel.hygiene_audit
    if not audit.forbidden_channels_excluded or (set(audit.used_channels) & FORBIDDEN_STRING_CHANNELS):
        raise ValueError(
            "Refusing Gate G-S3 evaluation: STRING channel hygiene violated "
            f"(forbidden_channels_excluded={audit.forbidden_channels_excluded}, used_channels={audit.used_channels!r})"
        )

    # Enforce D037 split isolation: zero confirmation_locked or train samples, zero forbidden genes.
    role_by_sample = {a.sample_id: a.role for a in split_guard.manifest.assignments}
    all_sample_ids: set[str] = {s.sample_id for s in test_dataset.samples}
    all_gene_ids: set[str] = {s.gene_id for s in test_dataset.samples}
    for pair in test_dataset.contrast_pairs:
        all_sample_ids.add(pair.treated.sample_id)
        all_sample_ids.add(pair.control.sample_id)
        all_gene_ids.add(pair.gene_id)
    all_gene_ids.update(ppi_kernel.gene_ids)

    forbidden_samples = sorted(
        sid for sid in all_sample_ids if role_by_sample.get(sid) in {"confirmation_locked", "train"}
    )
    if forbidden_samples:
        raise ValueError(
            f"Refusing Gate G-S3 evaluation: dataset contains confirmation_locked/train sample(s): {forbidden_samples}"
        )

    forbidden_genes = split_guard.audit_gene_ids_clean(sorted(all_gene_ids))
    if forbidden_genes:
        raise ValueError(
            f"Refusing Gate G-S3 evaluation: D037 forbidden gene(s) detected: {forbidden_genes[:10]}"
        )

    p_split = proteoform_concordance.split_name.strip().lower()
    if "confirmation_locked" in p_split or p_split == "xu_train":
        raise ValueError(
            f"Refusing Gate G-S3 evaluation: proteoform_concordance.split_name={proteoform_concordance.split_name!r} is forbidden"
        )


def _compute_jsd_by_key(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    emp_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    *,
    label: str,
) -> tuple[dict[tuple[str, str], float], str]:
    if not isinstance(predictions, Mapping):
        raise ValueError(f"{label} must be a Mapping, got {type(predictions).__name__}")
    jsd_by_key: dict[tuple[str, str], float] = {}
    detected_name: str | None = None
    for sample in dataset.samples:
        key = (sample.sample_id, sample.gene_id)
        if key not in predictions:
            raise ValueError(f"{label} missing prediction for sample key {key!r}")
        pred = predictions[key]
        _, pi_bio, _ = _validate_prediction_for_sample(pred, sample, context=f"evaluate_gate_gs3[{label}]")
        if detected_name is None and isinstance(pred.model_name, str) and pred.model_name.strip():
            detected_name = pred.model_name.strip()
        jsd_by_key[key] = _jensen_shannon_divergence(pi_bio, emp_pi_by_key[key])
    return jsd_by_key, detected_name or label


def _build_per_gene_jsd_fallback(
    dataset: Stage2Dataset,
    jsd_by_key: Mapping[tuple[str, str], float],
) -> dict[str, float]:
    _, _, per_gene = _build_contrast_and_gene_errors(dataset, jsd_by_key)
    if per_gene:
        return per_gene
    gene_buckets: dict[str, list[float]] = defaultdict(list)
    for sample in dataset.samples:
        gene_buckets[sample.gene_id].append(jsd_by_key[(sample.sample_id, sample.gene_id)])
    return {g: math.fsum(vals) / float(len(vals)) for g, vals in sorted(gene_buckets.items())}


def _compute_regime_breakdown(
    *,
    dataset: Stage2Dataset,
    primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    static_string_predictions: Mapping[tuple[str, str], BaselinePrediction],
    primary_jsd_by_key: Mapping[tuple[str, str], float],
    static_jsd_by_key: Mapping[tuple[str, str], float],
    emp_pi_by_key: Mapping[tuple[str, str], np.ndarray],
    train_perturbations: frozenset[str],
    train_cell_contexts: frozenset[str],
) -> tuple[RegimeBreakdownRow, ...]:
    ident_pairs = [
        pair
        for pair in dataset.contrast_pairs
        if min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight)) > 0.0
    ]
    eval_pairs = ident_pairs if ident_pairs else list(dataset.contrast_pairs)

    buckets: dict[RegimeName, list[WithinPlatformContrastPair]] = {reg: [] for reg in _CANONICAL_REGIMES}
    for pair in eval_pairs:
        regime = classify_contrast_regime(
            pair.treated.perturbation_id,
            pair.cell_context,
            train_perturbations=train_perturbations,
            train_cell_contexts=train_cell_contexts,
        )
        buckets[regime].append(pair)

    rows: list[RegimeBreakdownRow] = []
    for regime in _CANONICAL_REGIMES:
        pairs = buckets[regime]
        if not pairs:
            rows.append(
                RegimeBreakdownRow(
                    regime=regime,
                    n_contrasts=0,
                    n_genes=0,
                    n_perturbations=0,
                    mean_jsd=0.0,
                    static_string_mean_jsd=0.0,
                    jsd_gain_vs_static_string=0.0,
                    systema_pearson_delta_pert=0.0,
                    static_string_systema_pearson=0.0,
                    normalized_recovery_vs_perturbed_mean=0.0,
                )
            )
            continue

        weights: list[float] = []
        prim_terms: list[float] = []
        stat_terms: list[float] = []
        prim_pi_map: dict[tuple[str, str], np.ndarray] = {}
        stat_pi_map: dict[tuple[str, str], np.ndarray] = {}
        obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
        ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
        pert_map: dict[tuple[str, str], str] = {}
        deltas_by_gene: dict[str, list[np.ndarray]] = defaultdict(list)

        for idx, pair in enumerate(pairs):
            t_key = (pair.treated.sample_id, pair.treated.gene_id)
            c_key = (pair.control.sample_id, pair.control.gene_id)
            w_raw = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
            w_eff = w_raw if w_raw > 0.0 else 1.0
            weights.append(w_eff)
            prim_terms.append(w_eff * primary_jsd_by_key[t_key])
            stat_terms.append(w_eff * static_jsd_by_key[t_key])

            obs_pi = emp_pi_by_key[t_key]
            ctrl_pi = emp_pi_by_key[c_key]
            u_key = (f"{idx}:{pair.treated.sample_id}", pair.gene_id)
            prim_pi_map[u_key] = np.asarray(primary_predictions[t_key].pi_biological, dtype=np.float64)
            stat_pi_map[u_key] = np.asarray(static_string_predictions[t_key].pi_biological, dtype=np.float64)
            obs_pi_map[u_key] = obs_pi
            ctrl_pi_map[u_key] = ctrl_pi
            pert_map[u_key] = pair.treated.perturbation_id
            deltas_by_gene[pair.gene_id].append(obs_pi - ctrl_pi)

        w_sum = math.fsum(weights)
        mean_jsd = math.fsum(prim_terms) / w_sum
        static_mean_jsd = math.fsum(stat_terms) / w_sum

        mu_obs_by_gene = {
            gid: np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float64)
            for gid, vecs in deltas_by_gene.items()
        }
        pm_terms: list[float] = []
        for w_eff, pair in zip(weights, pairs, strict=True):
            t_key = (pair.treated.sample_id, pair.treated.gene_id)
            c_key = (pair.control.sample_id, pair.control.gene_id)
            obs_pi = emp_pi_by_key[t_key]
            ctrl_pi = emp_pi_by_key[c_key]
            pm_pi = np.clip(ctrl_pi + mu_obs_by_gene[pair.gene_id], _EPS, 1.0)
            pm_pi = pm_pi / float(np.sum(pm_pi))
            pm_terms.append(w_eff * _jensen_shannon_divergence(pm_pi, obs_pi))
        pm_mean_jsd = math.fsum(pm_terms) / w_sum
        norm_rec_pm = (1.0 - (mean_jsd / pm_mean_jsd)) if pm_mean_jsd > _EPS else 0.0

        prim_pearson = compute_systema_pearson_delta_pert(
            prim_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map
        )
        stat_pearson = compute_systema_pearson_delta_pert(
            stat_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map
        )

        rows.append(
            RegimeBreakdownRow(
                regime=regime,
                n_contrasts=len(pairs),
                n_genes=len({p.gene_id for p in pairs}),
                n_perturbations=len({p.treated.perturbation_id for p in pairs}),
                mean_jsd=float(mean_jsd),
                static_string_mean_jsd=float(static_mean_jsd),
                jsd_gain_vs_static_string=float(static_mean_jsd - mean_jsd),
                systema_pearson_delta_pert=float(prim_pearson),
                static_string_systema_pearson=float(stat_pearson),
                normalized_recovery_vs_perturbed_mean=float(norm_rec_pm),
            )
        )

    return tuple(rows)


def _build_pert_response_vectors(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    emp_pi_by_key: Mapping[tuple[str, str], np.ndarray],
) -> dict[str, np.ndarray]:
    """Assemble concatenated per-gene predicted isoform shift vectors for each perturbation."""
    k_by_gene: dict[str, int] = {}
    for sample in dataset.samples:
        k_g = int(sample.likelihoods.n_isoforms)
        prev = k_by_gene.get(sample.gene_id)
        if prev is None:
            k_by_gene[sample.gene_id] = k_g
        elif prev != k_g:
            k_by_gene[sample.gene_id] = min(prev, k_g)
    sorted_genes = sorted(k_by_gene)
    if not sorted_genes:
        return {}

    shifts_by_pg: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    if dataset.contrast_pairs:
        for pair in dataset.contrast_pairs:
            t_key = (pair.treated.sample_id, pair.treated.gene_id)
            c_key = (pair.control.sample_id, pair.control.gene_id)
            k_g = k_by_gene[pair.gene_id]
            pred_t = np.asarray(predictions[t_key].pi_biological, dtype=np.float64)[:k_g]
            ctrl_pi = emp_pi_by_key[c_key][:k_g]
            shifts_by_pg[(pair.treated.perturbation_id, pair.gene_id)].append(pred_t - ctrl_pi)
    else:
        for sample in dataset.samples:
            if sample.is_control:
                continue
            s_key = (sample.sample_id, sample.gene_id)
            k_g = k_by_gene[sample.gene_id]
            pred_t = np.asarray(predictions[s_key].pi_biological, dtype=np.float64)[:k_g]
            ctrl_pi = project_logits_to_simplex(sample.anchor_logits)[:k_g]
            shifts_by_pg[(sample.perturbation_id, sample.gene_id)].append(pred_t - ctrl_pi)

    perts = sorted({pert for pert, _ in shifts_by_pg})
    vectors: dict[str, np.ndarray] = {}
    for pert in perts:
        chunks: list[np.ndarray] = []
        for gid in sorted_genes:
            k_g = k_by_gene[gid]
            vecs = shifts_by_pg.get((pert, gid))
            if vecs:
                chunks.append(np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float64))
            else:
                chunks.append(np.zeros((k_g,), dtype=np.float64))
        vectors[pert] = np.concatenate(chunks, axis=0)
    return vectors


def _build_gs3_single_touch_receipt(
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
        "schema_version": GATE_GS3_SCHEMA_VERSION,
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
        schema_version=GATE_GS3_SCHEMA_VERSION,
        evaluated_utc=evaluated_utc,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        manifest_sha256=manifest_sha,
        test_sample_ids=test_sample_ids,
        test_gene_count=test_gene_count,
        confirmation_locked_touched=False,
        receipt_sha256=receipt_sha256,
    )


def evaluate_gate_gs3(
    *,
    test_dataset: Stage2Dataset,
    primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    static_string_predictions: Mapping[tuple[str, str], BaselinePrediction],
    base_stage2_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_k_iso_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_gene_string_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_k_iso_diagnostics: Zo1OperatorDiagnostics,
    zo1_gene_string_diagnostics: Zo1OperatorDiagnostics,
    proteoform_concordance: ProteoformConcordanceReport,
    idr_safety_audit: IdrSafetyAuditReport,
    ppi_kernel: GeneIsoformPpiKernel,
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
    selective_prediction: SelectivePredictionCurve,
    split_guard: Stage2SplitGuard,
    train_perturbations: frozenset[str],
    train_cell_contexts: frozenset[str],
    complex_memberships: Mapping[str, frozenset[str]],
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    boltz2_spot_check: Mapping[str, object] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> GateGS3Report:
    """Execute single-touch, `R03`-honest `Gate G-S3` evaluation with SHA-256 `SingleTouchTestReceipt`.

    Rules:
        - Refuses empty `test_dataset`, `confirmation_locked` samples or `D037`-forbidden genes,
          or violated `STRING` channel hygiene (`not ppi_kernel.hygiene_audit.forbidden_channels_excluded`).
        - Never relaxes thresholds: `overall_status == "PASS"` requires every required sub-gate
          (`ejc_nmd_accuracy_and_f1`, `xu2026_ms_concordance_gt_85`, `idr_safety_audit_ge_95`,
          `string_channel_hygiene`, `beat_static_string_ci`, `zo1_k_iso_vs_perturbed_mean`)
          to be `"PASS"`.
    """
    if not isinstance(proteoform_concordance, ProteoformConcordanceReport):
        raise ValueError(
            f"proteoform_concordance must be ProteoformConcordanceReport, got {type(proteoform_concordance).__name__}"
        )
    if not isinstance(idr_safety_audit, IdrSafetyAuditReport):
        raise ValueError(f"idr_safety_audit must be IdrSafetyAuditReport, got {type(idr_safety_audit).__name__}")
    if not isinstance(zo1_k_iso_diagnostics, Zo1OperatorDiagnostics):
        raise ValueError(
            f"zo1_k_iso_diagnostics must be Zo1OperatorDiagnostics, got {type(zo1_k_iso_diagnostics).__name__}"
        )
    if not isinstance(zo1_gene_string_diagnostics, Zo1OperatorDiagnostics):
        raise ValueError(
            f"zo1_gene_string_diagnostics must be Zo1OperatorDiagnostics, got {type(zo1_gene_string_diagnostics).__name__}"
        )
    if not isinstance(selective_prediction, SelectivePredictionCurve):
        raise ValueError(
            f"selective_prediction must be SelectivePredictionCurve, got {type(selective_prediction).__name__}"
        )

    _assert_stage3_d037_and_hygiene(
        test_dataset=test_dataset,
        ppi_kernel=ppi_kernel,
        proteoform_concordance=proteoform_concordance,
        split_guard=split_guard,
    )

    ckpt_path_str = _require_non_empty_str(str(checkpoint_path), "checkpoint_path")
    ckpt_sha = _require_non_empty_str(checkpoint_sha256, "checkpoint_sha256").strip()
    n_boot = _require_int(n_bootstrap, "n_bootstrap", min_value=1)
    seed_val = _require_int(seed, "seed")
    boltz2_dict: dict[str, object] = (
        dict(boltz2_spot_check)
        if boltz2_spot_check is not None
        else {"status": "NOT_AVAILABLE", "n_candidates": 0, "n_allowed": 0, "n_blocked": 0}
    )

    emp_pi_by_key = {
        (s.sample_id, s.gene_id): _empirical_isoform_proportions(s.likelihoods) for s in test_dataset.samples
    }
    for pair in test_dataset.contrast_pairs:
        t_key = (pair.treated.sample_id, pair.treated.gene_id)
        if t_key not in emp_pi_by_key:
            emp_pi_by_key[t_key] = _empirical_isoform_proportions(pair.treated.likelihoods)
        c_key = (pair.control.sample_id, pair.control.gene_id)
        if c_key not in emp_pi_by_key:
            emp_pi_by_key[c_key] = _empirical_isoform_proportions(pair.control.likelihoods)

    prim_jsd, prim_name = _compute_jsd_by_key(test_dataset, primary_predictions, emp_pi_by_key, label="primary_predictions")
    stat_jsd, stat_name = _compute_jsd_by_key(
        test_dataset, static_string_predictions, emp_pi_by_key, label="static_string_predictions"
    )
    base_jsd, base_name = _compute_jsd_by_key(
        test_dataset, base_stage2_predictions, emp_pi_by_key, label="base_stage2_predictions"
    )
    zo1_iso_jsd, _ = _compute_jsd_by_key(
        test_dataset, zo1_k_iso_predictions, emp_pi_by_key, label="zo1_k_iso_predictions"
    )
    zo1_gene_jsd, _ = _compute_jsd_by_key(
        test_dataset, zo1_gene_string_predictions, emp_pi_by_key, label="zo1_gene_string_predictions"
    )

    prim_gene_jsd = _build_per_gene_jsd_fallback(test_dataset, prim_jsd)
    stat_gene_jsd = _build_per_gene_jsd_fallback(test_dataset, stat_jsd)
    base_gene_jsd = _build_per_gene_jsd_fallback(test_dataset, base_jsd)
    zo1_iso_gene_jsd = _build_per_gene_jsd_fallback(test_dataset, zo1_iso_jsd)
    zo1_gene_gene_jsd = _build_per_gene_jsd_fallback(test_dataset, zo1_gene_jsd)

    primary_vs_static_ci = paired_gene_bootstrap_ci(
        prim_gene_jsd,
        stat_gene_jsd,
        metric_name="isoform_jsd",
        comparator_name=stat_name,
        higher_is_better=False,
        n_bootstrap=n_boot,
        alpha=0.05,
        seed=seed_val,
    )
    primary_vs_base_ci = paired_gene_bootstrap_ci(
        prim_gene_jsd,
        base_gene_jsd,
        metric_name="isoform_jsd",
        comparator_name=base_name,
        higher_is_better=False,
        n_bootstrap=n_boot,
        alpha=0.05,
        seed=seed_val,
    )
    zo1_k_iso_vs_gene_ci = paired_gene_bootstrap_ci(
        zo1_iso_gene_jsd,
        zo1_gene_gene_jsd,
        metric_name="isoform_jsd",
        comparator_name=zo1_gene_string_diagnostics.kernel_name,
        higher_is_better=False,
        n_bootstrap=n_boot,
        alpha=0.05,
        seed=seed_val,
    )

    regime_breakdown = _compute_regime_breakdown(
        dataset=test_dataset,
        primary_predictions=primary_predictions,
        static_string_predictions=static_string_predictions,
        primary_jsd_by_key=prim_jsd,
        static_jsd_by_key=stat_jsd,
        emp_pi_by_key=emp_pi_by_key,
        train_perturbations=train_perturbations,
        train_cell_contexts=train_cell_contexts,
    )

    zo1_iso_vecs = _build_pert_response_vectors(test_dataset, zo1_k_iso_predictions, emp_pi_by_key)
    zo1_gene_vecs = _build_pert_response_vectors(test_dataset, zo1_gene_string_predictions, emp_pi_by_key)
    cm_k_iso = compute_complex_mate_precision_at_k(
        zo1_iso_vecs,
        complex_memberships,
        model_name=f"Zo1IsoOperator({zo1_k_iso_diagnostics.kernel_name})",
        k=5,
    )
    cm_gene_string = compute_complex_mate_precision_at_k(
        zo1_gene_vecs,
        complex_memberships,
        model_name=f"Zo1IsoOperator({zo1_gene_string_diagnostics.kernel_name})",
        k=5,
    )

    causal_chain = run_goodarzi_causal_chain_audit(
        test_dataset, primary_predictions, ppi_kernel, structural_deltas_by_gene
    )

    boltz2_status_str = str(boltz2_dict.get("status", "NOT_AVAILABLE")) or "NOT_AVAILABLE"
    unresolved_dims = build_default_unresolved_dimensions(
        ms_concordance=proteoform_concordance.model_concordance,
        idr_pass_rate=idr_safety_audit.pass_rate,
        n_donor_free=zo1_k_iso_diagnostics.n_donor_free_contrasts,
        n_total_contrasts=zo1_k_iso_diagnostics.n_contrasts,
        boltz2_status=boltz2_status_str,
    )

    # Strict R03-honest Gate G-S3 sub-gates (zero threshold relaxation).
    ejc_m = proteoform_concordance.ejc_nmd_metrics
    audit = ppi_kernel.hygiene_audit
    subgate_statuses: dict[str, GateStatus] = {
        "ejc_nmd_accuracy_and_f1": (
            "PASS"
            if (ejc_m.accuracy >= EJC_NMD_ACCURACY_THRESHOLD and ejc_m.f1 >= EJC_NMD_F1_THRESHOLD)
            else "FAIL"
        ),
        "xu2026_ms_concordance_gt_85": (
            "PASS"
            if (
                proteoform_concordance.model_concordance > MS_CONCORDANCE_THRESHOLD
                and proteoform_concordance.ci_strictly_positive
            )
            else "FAIL"
        ),
        "idr_safety_audit_ge_95": (
            "PASS"
            if (idr_safety_audit.passed and idr_safety_audit.pass_rate >= IDR_SAFETY_THRESHOLD)
            else "FAIL"
        ),
        "string_channel_hygiene": (
            "PASS"
            if (
                audit.forbidden_channels_excluded
                and frozenset(audit.used_channels) == ALLOWED_STRING_CHANNELS
                and len(audit.used_channels) == len(ALLOWED_STRING_CHANNELS)
            )
            else "FAIL"
        ),
        "beat_static_string_ci": ("PASS" if primary_vs_static_ci.ci_strictly_positive else "FAIL"),
        "zo1_k_iso_vs_perturbed_mean": (
            "PASS" if zo1_k_iso_diagnostics.jsd_gain_vs_perturbed_mean > 0.0 else "FAIL"
        ),
    }
    overall_status: GateStatus = (
        "PASS" if all(subgate_statuses[k] == "PASS" for k in _REQUIRED_SUBGATES) else "FAIL"
    )

    receipt = _build_gs3_single_touch_receipt(
        test_dataset=test_dataset,
        split_guard=split_guard,
        checkpoint_path=ckpt_path_str,
        checkpoint_sha256=ckpt_sha,
    )

    notes: list[str] = [
        f"primary_model={prim_name}; static_comparator={stat_name}; base_stage2={base_name}; "
        f"samples={len(test_dataset.samples)}; genes={receipt.test_gene_count}; "
        f"contrasts={len(test_dataset.contrast_pairs)}; confirmation_locked_touched=False.",
        f"string_hygiene: retained={audit.n_retained_edges}/{audit.n_raw_edges}, "
        f"forbidden_only_excluded={audit.n_forbidden_channel_only_excluded}, "
        f"used_channels={list(audit.used_channels)}.",
        f"xu2026_proteoform: split={proteoform_concordance.split_name}, "
        f"concordance={proteoform_concordance.model_concordance:.4f}, "
        f"ejc_acc={ejc_m.accuracy:.4f}, ejc_f1={ejc_m.f1:.4f}.",
    ]
    for sg_key in _REQUIRED_SUBGATES:
        if subgate_statuses[sg_key] != "PASS":
            notes.append(f"R03 subgate {sg_key}={subgate_statuses[sg_key]} (thresholds never relaxed).")

    return GateGS3Report(
        schema_version=GATE_GS3_SCHEMA_VERSION,
        overall_status=overall_status,
        subgate_statuses=subgate_statuses,
        proteoform_concordance=proteoform_concordance,
        idr_safety_audit=idr_safety_audit,
        string_hygiene_audit=audit,
        primary_vs_static_string_ci=primary_vs_static_ci,
        primary_vs_base_stage2_ci=primary_vs_base_ci,
        zo1_k_iso_diagnostics=zo1_k_iso_diagnostics,
        zo1_gene_string_diagnostics=zo1_gene_string_diagnostics,
        zo1_k_iso_vs_gene_string_ci=zo1_k_iso_vs_gene_ci,
        regime_breakdown=regime_breakdown,
        complex_mate_precision_k_iso=cm_k_iso,
        complex_mate_precision_gene_string=cm_gene_string,
        selective_prediction=selective_prediction,
        causal_chain_audit=causal_chain,
        unresolved_dimensions=unresolved_dims,
        boltz2_spot_check=boltz2_dict,
        test_receipt=receipt,
        notes=tuple(notes),
    )


def gate_gs3_report_to_dict(report: GateGS3Report) -> dict[str, object]:
    """Convert `GateGS3Report` into a canonical JSON-serializable dictionary."""
    if not isinstance(report, GateGS3Report):
        raise ValueError(f"report must be GateGS3Report, got {type(report).__name__}")
    raw = {
        "schema_version": report.schema_version,
        "overall_status": report.overall_status,
        "subgate_statuses": dict(report.subgate_statuses),
        "proteoform_concordance": asdict(report.proteoform_concordance),
        "idr_safety_audit": asdict(report.idr_safety_audit),
        "string_hygiene_audit": asdict(report.string_hygiene_audit),
        "primary_vs_static_string_ci": asdict(report.primary_vs_static_string_ci),
        "primary_vs_base_stage2_ci": asdict(report.primary_vs_base_stage2_ci),
        "zo1_k_iso_diagnostics": asdict(report.zo1_k_iso_diagnostics),
        "zo1_gene_string_diagnostics": asdict(report.zo1_gene_string_diagnostics),
        "zo1_k_iso_vs_gene_string_ci": asdict(report.zo1_k_iso_vs_gene_string_ci),
        "regime_breakdown": [asdict(row) for row in report.regime_breakdown],
        "complex_mate_precision_k_iso": asdict(report.complex_mate_precision_k_iso),
        "complex_mate_precision_gene_string": asdict(report.complex_mate_precision_gene_string),
        "selective_prediction": asdict(report.selective_prediction),
        "causal_chain_audit": asdict(report.causal_chain_audit),
        "unresolved_dimensions": [asdict(entry) for entry in report.unresolved_dimensions],
        "boltz2_spot_check": dict(report.boltz2_spot_check),
        "test_receipt": asdict(report.test_receipt),
        "notes": list(report.notes),
    }
    converted = _to_json_safe(raw)
    assert isinstance(converted, dict)
    return converted
