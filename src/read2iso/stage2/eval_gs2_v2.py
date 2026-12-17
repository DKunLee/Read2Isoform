"""Upgraded `D045` `Gate G-S2 v2` single-touch evaluation harness (`M14.6-T3`, `D037`/`D045`/`D046`).

Composes canonical `read2iso.stage2.eval_gs2.evaluate_gate_gs2` (`4/4` sub-gates on `> 200`
identifiable genes, cryptographic `SingleTouchTestReceipt`, strictly eval-only `AlphaGenome Atlas`
AVI) with:
  1. Explicit **3-Regime Breakdown** (`Transport`, `Unseen_p`, `Zero_shot_c`) reporting JSD,
     normalized recovery vs. `MeanShift` / `Rhaister`, and exact simplex-projected **Systema
     `Pearson Delta_pert`** (where `Perturbed Mean == 0.0000` identically).
  2. **`Zo1IsoOperator` vs. `IsoGemmaCisTransV2` Residual Lift Audit** (paired gene-bootstrap
     `95%` CI and Systema lift).
  3. **5-Fold Cross-Fit + PAVA Isotonic Selective-Prediction Reliability Curves** (`AUROC`,
     `Spearman rho`, top-50%/25% retention, alongside single-feature `||pred_res||`).
  4. **Goodarzi `A -> B -> C -> D` Causal-Chain Audit** and explicit **`unresolved_dimensions` /
     mapped-uncertainty table**.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset, WithinPlatformContrastPair
from read2iso.stage2.encode_perturb import normalize_rbp_symbol
from read2iso.stage2.eval_gs2 import (
    AlphaGenomeEvalRecord,
    CrypticExonLocusSpec,
    GateGS2Report,
    GateStatus,
    PairedBootstrapCI,
    _canonical_json_sha256,
    _classify_comparators,
    _empirical_isoform_proportions,
    _jensen_shannon_divergence,
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _validate_prediction_for_sample,
    evaluate_gate_gs2,
    paired_gene_bootstrap_ci,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage2.rebuild_corpus import LONG_READ_PLATFORMS
from read2iso.stage2.retrieval_v2 import DonorRetrievalFeatures
from read2iso.stage3.eval_gs3 import (
    CausalChainAuditReport as CausalChainAudit,
)
from read2iso.stage3.eval_gs3 import (
    ResolutionStatus,
)
from read2iso.stage3.eval_gs3 import (
    UnresolvedDimensionEntry as UnresolvedDimensionRow,
)
from read2iso.stage3.feedback import (
    ReliabilityFeatures,
    ReliabilityHeadConfig,
    SelectivePredictionCurve,
    SelectiveReliabilityHead,
    compute_systema_pearson_delta_pert,
    project_logits_to_simplex,
)

GATE_GS2_V2_SCHEMA_VERSION: int = 1
RegimeLabel = Literal["Transport", "Unseen_p", "Zero_shot_c"]

_CANONICAL_REGIMES: tuple[RegimeLabel, ...] = ("Transport", "Unseen_p", "Zero_shot_c")
_VALID_REGIMES: frozenset[str] = frozenset(_CANONICAL_REGIMES)
_VALID_GATE_STATUSES: frozenset[str] = frozenset({"PASS", "FAIL", "NOT_AVAILABLE"})
_EPS: float = 1e-12

__all__ = [
    "GATE_GS2_V2_SCHEMA_VERSION",
    "CausalChainAudit",
    "GateGS2V2Report",
    "RegimeLabel",
    "RegimeSplitMetrics",
    "RetrievalLiftAudit",
    "UnresolvedDimensionRow",
    "build_default_stage2d_unresolved_dimensions",
    "classify_contrast_regime",
    "compute_regime_split_metrics",
    "compute_retrieval_lift_audit",
    "evaluate_gate_gs2_v2",
    "serialize_gate_gs2_v2_report",
]


# ---------------------------------------------------------------------------
# Private Validation, Identifiability, and Serialization Helpers
# ---------------------------------------------------------------------------


def _set_attrs(obj: object, **kwargs: object) -> None:
    for attr, val in kwargs.items():
        object.__setattr__(obj, attr, val)


def _is_sample_identifiable(sample: GeneLayerBSample) -> bool:
    """Return True iff sample has strictly positive identifiability weight and full design rank."""
    return float(sample.identifiability_weight) > 0.0 and int(sample.identifiability.nullspace_dim) == 0


def _count_identifiable_genes(dataset: Stage2Dataset) -> int:
    """Count unique genes with identifiable (full-rank, w_g > 0) evaluation targets."""
    if dataset.contrast_pairs:
        ident_genes = {
            pair.gene_id
            for pair in dataset.contrast_pairs
            if _is_sample_identifiable(pair.treated) and _is_sample_identifiable(pair.control)
        }
        return len(ident_genes)
    return len({s.gene_id for s in dataset.samples if _is_sample_identifiable(s)})


def _select_eval_pairs(dataset: Stage2Dataset) -> list[WithinPlatformContrastPair]:
    """Select strictly identifiable (full-rank, w_g > 0) contrast pairs."""
    return [
        pair
        for pair in dataset.contrast_pairs
        if _is_sample_identifiable(pair.treated) and _is_sample_identifiable(pair.control)
    ]


def _sample_emp_pi(sample: GeneLayerBSample, cache: dict[tuple[str, str], np.ndarray]) -> np.ndarray:
    key = (sample.sample_id, sample.gene_id)
    if key not in cache:
        cache[key] = (
            _empirical_isoform_proportions(sample.likelihoods)
            if sample.likelihoods.n_reads > 0
            else project_logits_to_simplex(sample.anchor_logits)
        )
    return cache[key]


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
        return {str(k): _to_json_safe(v) for k, v in sorted(obj.items(), key=lambda kv: str(kv[0]))}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_to_json_safe(v) for v in obj)
    raise TypeError(f"Unsupported type for JSON serialization: {type(obj).__name__}")


def _assert_dataset_d037_and_split_clean(
    dataset: Stage2Dataset,
    split_guard: Stage2SplitGuard,
    *,
    dataset_label: str,
    expected_split: str | None = None,
    forbidden_roles: frozenset[str] = frozenset({"confirmation_locked", "train"}),
) -> None:
    """Enforce strict D037/split/role/chrom isolation BEFORE any prediction-key checks."""
    role_by_sample = {a.sample_id: a.role for a in split_guard.manifest.assignments}
    cohort_roles: dict[str, set[str]] = {}
    for s in split_guard.manifest.samples:
        cohort_roles.setdefault(s.cohort_id, set()).add(role_by_sample.get(s.sample_id, ""))
    locked_cohorts = {cid for cid, roles in cohort_roles.items() if roles == {"confirmation_locked"}}

    all_sids: set[str] = set()
    all_gids: set[str] = set()
    all_cohorts: set[str] = set()
    for sample in dataset.samples:
        all_sids.add(sample.sample_id)
        all_gids.add(sample.gene_id)
        all_cohorts.add(sample.cohort_id)
    for pair in dataset.contrast_pairs:
        all_sids.add(pair.treated.sample_id)
        all_sids.add(pair.control.sample_id)
        all_gids.add(pair.gene_id)
        all_cohorts.add(pair.treated.cohort_id)
        all_cohorts.add(pair.control.cohort_id)

    bad_role_samples = sorted(
        f"{sid}:{role_by_sample[sid]}" for sid in all_sids if role_by_sample.get(sid) in forbidden_roles
    )
    if bad_role_samples:
        raise ValueError(
            f"D037 split role leak in {dataset_label}: confirmation_locked/forbidden role sample(s) "
            f"detected: {bad_role_samples[:10]}"
        )

    if expected_split in {"val", "test"}:
        mismatched = sorted(
            f"{sid}:{role_by_sample[sid]}"
            for sid in all_sids
            if sid in role_by_sample and role_by_sample[sid] != expected_split
        )
        if mismatched:
            raise ValueError(
                f"D037 split role leak in {dataset_label} for split={expected_split!r}: "
                f"manifest role mismatch on sample(s) {mismatched[:10]}"
            )

    locked_cohort_hits = sorted(all_cohorts & locked_cohorts)
    if locked_cohort_hits:
        raise ValueError(
            f"D037 confirmation_locked cohort leak in {dataset_label}: {locked_cohort_hits}"
        )

    forbidden_genes = split_guard.audit_gene_ids_clean(sorted(all_gids))
    if forbidden_genes:
        raise ValueError(
            f"D037 confirmation_locked gene/chrom leak in {dataset_label}: forbidden gene(s) "
            f"detected: {forbidden_genes[:10]}"
        )


def _assert_no_nuisance_flags(
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
) -> None:
    """Reject any prediction object explicitly tagged with `include_nuisance=True` (`D040`)."""
    for model_name, pred_map in predictions_by_model.items():
        if not isinstance(pred_map, Mapping):
            raise ValueError(f"predictions_by_model[{model_name!r}] must be a Mapping, got {type(pred_map).__name__}")
        for key, pred in pred_map.items():
            if getattr(pred, "include_nuisance", False) is True or getattr(pred, "nuisance_applied", False) is True:
                raise ValueError(
                    f"D040 leak violation: prediction for model={model_name!r} key={key!r} has include_nuisance=True"
                )


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RegimeSplitMetrics:
    """Quantitative perturbation evaluation for one `D045` generalization regime."""

    regime: RegimeLabel
    n_contrasts: int
    n_genes: int
    n_perturbations: int
    mean_jsd: float
    meanshift_jsd: float
    rhaister_jsd: float
    zo1_jsd: float | None
    normalized_recovery_vs_meanshift: float
    normalized_recovery_vs_rhaister: float
    systema_pearson_delta_pert: float
    perturbed_mean_systema_pearson: float
    zo1_systema_pearson: float | None

    def __post_init__(self) -> None:
        if self.regime not in _VALID_REGIMES:
            raise ValueError(f"regime must be one of {_CANONICAL_REGIMES}, got {self.regime!r}")
        _set_attrs(
            self,
            n_contrasts=_require_int(self.n_contrasts, "n_contrasts", min_value=0),
            n_genes=_require_int(self.n_genes, "n_genes", min_value=0),
            n_perturbations=_require_int(self.n_perturbations, "n_perturbations", min_value=0),
            mean_jsd=_require_finite_float(self.mean_jsd, "mean_jsd", min_value=0.0),
            meanshift_jsd=_require_finite_float(self.meanshift_jsd, "meanshift_jsd", min_value=0.0),
            rhaister_jsd=_require_finite_float(self.rhaister_jsd, "rhaister_jsd", min_value=0.0),
            zo1_jsd=(
                None
                if self.zo1_jsd is None
                else _require_finite_float(self.zo1_jsd, "zo1_jsd", min_value=0.0)
            ),
            normalized_recovery_vs_meanshift=_require_finite_float(
                self.normalized_recovery_vs_meanshift, "normalized_recovery_vs_meanshift"
            ),
            normalized_recovery_vs_rhaister=_require_finite_float(
                self.normalized_recovery_vs_rhaister, "normalized_recovery_vs_rhaister"
            ),
            systema_pearson_delta_pert=_require_finite_float(
                self.systema_pearson_delta_pert, "systema_pearson_delta_pert", min_value=-1.0, max_value=1.0
            ),
            perturbed_mean_systema_pearson=_require_finite_float(
                self.perturbed_mean_systema_pearson, "perturbed_mean_systema_pearson", min_value=-1.0, max_value=1.0
            ),
            zo1_systema_pearson=(
                None
                if self.zo1_systema_pearson is None
                else _require_finite_float(
                    self.zo1_systema_pearson, "zo1_systema_pearson", min_value=-1.0, max_value=1.0
                )
            ),
        )


@dataclass(frozen=True)
class RetrievalLiftAudit:
    """Paired comparison proving residual lift of `IsoGemmaCisTransV2` over pure `Zo1IsoOperator`."""

    primary_model_name: str
    zo1_model_name: str
    n_genes: int
    primary_contrast_jsd: float
    zo1_contrast_jsd: float
    jsd_lift_over_zo1: float
    primary_systema_pearson: float
    zo1_systema_pearson: float
    systema_lift_over_zo1: float
    paired_jsd_ci: PairedBootstrapCI
    status: GateStatus

    def __post_init__(self) -> None:
        if not isinstance(self.paired_jsd_ci, PairedBootstrapCI):
            raise ValueError(f"paired_jsd_ci must be PairedBootstrapCI, got {type(self.paired_jsd_ci).__name__}")
        if self.status not in _VALID_GATE_STATUSES:
            raise ValueError(f"status must be one of {sorted(_VALID_GATE_STATUSES)}, got {self.status!r}")
        _set_attrs(
            self,
            primary_model_name=_require_non_empty_str(self.primary_model_name, "primary_model_name"),
            zo1_model_name=_require_non_empty_str(self.zo1_model_name, "zo1_model_name"),
            n_genes=_require_int(self.n_genes, "n_genes", min_value=1),
            primary_contrast_jsd=_require_finite_float(self.primary_contrast_jsd, "primary_contrast_jsd", min_value=0.0),
            zo1_contrast_jsd=_require_finite_float(self.zo1_contrast_jsd, "zo1_contrast_jsd", min_value=0.0),
            jsd_lift_over_zo1=_require_finite_float(self.jsd_lift_over_zo1, "jsd_lift_over_zo1"),
            primary_systema_pearson=_require_finite_float(
                self.primary_systema_pearson, "primary_systema_pearson", min_value=-1.0, max_value=1.0
            ),
            zo1_systema_pearson=_require_finite_float(
                self.zo1_systema_pearson, "zo1_systema_pearson", min_value=-1.0, max_value=1.0
            ),
            systema_lift_over_zo1=_require_finite_float(
                self.systema_lift_over_zo1, "systema_lift_over_zo1", min_value=-2.0, max_value=2.0
            ),
        )


@dataclass(frozen=True)
class GateGS2V2Report:
    """Complete, `R03`-honest `M14.6` `Gate G-S2 v2` single-touch report (`D037`/`D045`)."""

    schema_version: int
    overall_status: GateStatus
    identifiable_gene_count: int
    min_identifiable_genes_required: int
    identifiable_power_status: GateStatus
    canonical_gs2_report: GateGS2Report
    regime_metrics: Mapping[RegimeLabel, RegimeSplitMetrics]
    retrieval_lift_audit: RetrievalLiftAudit | None
    selective_prediction: SelectivePredictionCurve | None
    causal_chain_audit: CausalChainAudit | None
    unresolved_dimensions: tuple[UnresolvedDimensionRow, ...]
    transport_included: bool
    include_nuisance_at_eval: bool
    report_sha256: str
    notes: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.overall_status not in _VALID_GATE_STATUSES:
            raise ValueError(f"overall_status invalid: {self.overall_status!r}")
        if self.identifiable_power_status not in _VALID_GATE_STATUSES:
            raise ValueError(f"identifiable_power_status invalid: {self.identifiable_power_status!r}")
        if not isinstance(self.canonical_gs2_report, GateGS2Report):
            raise ValueError("canonical_gs2_report must be a GateGS2Report instance")
        if _require_bool(self.include_nuisance_at_eval, "include_nuisance_at_eval"):
            raise ValueError("D040 violation: include_nuisance_at_eval must be False")
        _set_attrs(
            self,
            schema_version=_require_int(self.schema_version, "schema_version", min_value=1),
            identifiable_gene_count=_require_int(self.identifiable_gene_count, "identifiable_gene_count", min_value=0),
            min_identifiable_genes_required=_require_int(
                self.min_identifiable_genes_required, "min_identifiable_genes_required", min_value=1
            ),
            regime_metrics=dict(self.regime_metrics),
            unresolved_dimensions=tuple(self.unresolved_dimensions),
            transport_included=_require_bool(self.transport_included, "transport_included"),
            include_nuisance_at_eval=False,
            report_sha256=_require_non_empty_str(self.report_sha256, "report_sha256"),
            notes=tuple(str(n) for n in self.notes),
        )


# ---------------------------------------------------------------------------
# Regime Classification & 3-Regime Breakdown
# ---------------------------------------------------------------------------


def classify_contrast_regime(
    *,
    cell_context: str,
    perturbation_id: str,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
) -> RegimeLabel:
    """Classify `(cell_context, perturbation_id)` into `Transport`, `Unseen_p`, or `Zero_shot_c`."""
    c_clean = _require_non_empty_str(cell_context, "cell_context").strip()
    p_clean = _require_non_empty_str(perturbation_id, "perturbation_id").strip()
    if isinstance(train_contexts, (str, bytes)) or isinstance(train_perturbations, (str, bytes)):
        raise ValueError("train_contexts and train_perturbations must be frozenset[str], not bare strings")

    train_c_upper = {str(c).strip().upper() for c in train_contexts if str(c).strip()}
    train_p_upper: set[str] = set()
    train_p_norm: set[str] = set()
    for p in train_perturbations:
        ps = str(p).strip()
        if not ps:
            continue
        train_p_upper.add(ps.upper())
        try:
            train_p_norm.add(normalize_rbp_symbol(ps))
        except ValueError:
            train_p_norm.add(ps.upper())

    try:
        p_norm = normalize_rbp_symbol(p_clean)
    except ValueError:
        p_norm = p_clean.upper()

    p_seen = (p_clean.upper() in train_p_upper) or (p_norm in train_p_norm)
    c_seen = c_clean.upper() in train_c_upper

    if p_seen:
        return "Transport"
    if c_seen:
        return "Unseen_p"
    return "Zero_shot_c"


@dataclass(frozen=True)
class _RegimePairEntry:
    source_tag: str
    pair: WithinPlatformContrastPair
    primary_pred: BaselinePrediction
    meanshift_pred: BaselinePrediction
    rhaister_pred: BaselinePrediction
    zo1_pred: BaselinePrediction | None


def _collect_regime_entries(
    *,
    source_tag: str,
    dataset: Stage2Dataset,
    primary_preds: Mapping[tuple[str, str], BaselinePrediction],
    meanshift_preds: Mapping[tuple[str, str], BaselinePrediction],
    rhaister_preds: Mapping[tuple[str, str], BaselinePrediction],
    zo1_preds: Mapping[tuple[str, str], BaselinePrediction] | None,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
    buckets: dict[RegimeLabel, list[_RegimePairEntry]],
) -> None:
    for pair in _select_eval_pairs(dataset):
        t_key = (pair.treated.sample_id, pair.treated.gene_id)
        for label, pmap in (
            ("primary_predictions", primary_preds),
            ("meanshift_predictions", meanshift_preds),
            ("rhaister_predictions", rhaister_preds),
        ):
            if t_key not in pmap:
                raise ValueError(f"{label} missing prediction for contrast treated key {t_key!r} ({source_tag})")
        zo1_p: BaselinePrediction | None = None
        if zo1_preds is not None:
            if t_key not in zo1_preds:
                raise ValueError(f"zo1_predictions missing prediction for contrast treated key {t_key!r} ({source_tag})")
            zo1_p = zo1_preds[t_key]

        regime = classify_contrast_regime(
            cell_context=pair.cell_context,
            perturbation_id=pair.treated.perturbation_id,
            train_contexts=train_contexts,
            train_perturbations=train_perturbations,
        )
        buckets[regime].append(
            _RegimePairEntry(
                source_tag=source_tag,
                pair=pair,
                primary_pred=primary_preds[t_key],
                meanshift_pred=meanshift_preds[t_key],
                rhaister_pred=rhaister_preds[t_key],
                zo1_pred=zo1_p,
            )
        )


def _summarize_regime_bucket(
    regime: RegimeLabel,
    entries: Sequence[_RegimePairEntry],
    emp_cache: dict[tuple[str, str], np.ndarray],
) -> RegimeSplitMetrics:
    if not entries:
        return RegimeSplitMetrics(
            regime=regime,
            n_contrasts=0,
            n_genes=0,
            n_perturbations=0,
            mean_jsd=0.0,
            meanshift_jsd=0.0,
            rhaister_jsd=0.0,
            zo1_jsd=None,
            normalized_recovery_vs_meanshift=0.0,
            normalized_recovery_vs_rhaister=0.0,
            systema_pearson_delta_pert=0.0,
            perturbed_mean_systema_pearson=0.0,
            zo1_systema_pearson=None,
        )

    has_zo1 = all(e.zo1_pred is not None for e in entries)
    weights: list[float] = []
    p_jsds: list[float] = []
    ms_jsds: list[float] = []
    rh_jsds: list[float] = []
    z_jsds: list[float] = []

    prim_pi_map: dict[tuple[str, str], np.ndarray] = {}
    zo1_pi_map: dict[tuple[str, str], np.ndarray] = {}
    obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
    ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pert_map: dict[tuple[str, str], str] = {}
    deltas_by_gene: dict[str, list[np.ndarray]] = defaultdict(list)

    for idx, entry in enumerate(entries):
        pair = entry.pair
        _, pi_prim, _ = _validate_prediction_for_sample(
            entry.primary_pred, pair.treated, context=f"regime[{regime}][primary]"
        )
        _, pi_ms, _ = _validate_prediction_for_sample(
            entry.meanshift_pred, pair.treated, context=f"regime[{regime}][meanshift]"
        )
        _, pi_rh, _ = _validate_prediction_for_sample(
            entry.rhaister_pred, pair.treated, context=f"regime[{regime}][rhaister]"
        )
        obs_pi = _sample_emp_pi(pair.treated, emp_cache)
        ctrl_pi = _sample_emp_pi(pair.control, emp_cache)

        w_eff = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
        weights.append(w_eff)
        p_jsds.append(w_eff * _jensen_shannon_divergence(pi_prim, obs_pi))
        ms_jsds.append(w_eff * _jensen_shannon_divergence(pi_ms, obs_pi))
        rh_jsds.append(w_eff * _jensen_shannon_divergence(pi_rh, obs_pi))

        u_key = (f"{entry.source_tag}:{idx}:{pair.treated.sample_id}", pair.gene_id)
        prim_pi_map[u_key] = pi_prim
        obs_pi_map[u_key] = obs_pi
        ctrl_pi_map[u_key] = ctrl_pi
        pert_map[u_key] = pair.treated.perturbation_id
        deltas_by_gene[pair.gene_id].append(obs_pi - ctrl_pi)

        if has_zo1 and entry.zo1_pred is not None:
            _, pi_z, _ = _validate_prediction_for_sample(
                entry.zo1_pred, pair.treated, context=f"regime[{regime}][zo1]"
            )
            z_jsds.append(w_eff * _jensen_shannon_divergence(pi_z, obs_pi))
            zo1_pi_map[u_key] = pi_z

    w_sum = math.fsum(weights)
    mean_jsd = math.fsum(p_jsds) / w_sum
    ms_jsd = math.fsum(ms_jsds) / w_sum
    rh_jsd = math.fsum(rh_jsds) / w_sum
    zo1_jsd = (math.fsum(z_jsds) / w_sum) if has_zo1 else None

    rec_ms = (1.0 - mean_jsd / ms_jsd) if ms_jsd > _EPS else 0.0
    rec_rh = (1.0 - mean_jsd / rh_jsd) if rh_jsd > _EPS else 0.0

    mu_obs_by_gene = {
        gid: np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float64) for gid, vecs in deltas_by_gene.items()
    }
    pm_pi_map = {u_key: ctrl_pi_map[u_key] + mu_obs_by_gene[u_key[1]] for u_key in obs_pi_map}

    sys_prim = compute_systema_pearson_delta_pert(prim_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
    sys_pm = compute_systema_pearson_delta_pert(pm_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
    sys_zo1 = (
        compute_systema_pearson_delta_pert(zo1_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
        if has_zo1
        else None
    )

    return RegimeSplitMetrics(
        regime=regime,
        n_contrasts=len(entries),
        n_genes=len({e.pair.gene_id for e in entries}),
        n_perturbations=len({e.pair.treated.perturbation_id for e in entries}),
        mean_jsd=float(mean_jsd),
        meanshift_jsd=float(ms_jsd),
        rhaister_jsd=float(rh_jsd),
        zo1_jsd=float(zo1_jsd) if zo1_jsd is not None else None,
        normalized_recovery_vs_meanshift=float(rec_ms),
        normalized_recovery_vs_rhaister=float(rec_rh),
        systema_pearson_delta_pert=float(sys_prim),
        perturbed_mean_systema_pearson=float(sys_pm),
        zo1_systema_pearson=float(sys_zo1) if sys_zo1 is not None else None,
    )


def compute_regime_split_metrics(
    dataset: Stage2Dataset,
    *,
    primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    meanshift_predictions: Mapping[tuple[str, str], BaselinePrediction],
    rhaister_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
    transport_dataset: Stage2Dataset | None = None,
    transport_primary_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    transport_meanshift_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    transport_rhaister_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    transport_zo1_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
) -> dict[RegimeLabel, RegimeSplitMetrics]:
    """Compute exact 3-regime JSD, recovery, and Systema `Pearson Delta_pert` (`Perturbed Mean == 0.0`)."""
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    if transport_dataset is not None and not isinstance(transport_dataset, Stage2Dataset):
        raise ValueError(f"transport_dataset must be Stage2Dataset or None, got {type(transport_dataset).__name__}")

    buckets: dict[RegimeLabel, list[_RegimePairEntry]] = {reg: [] for reg in _CANONICAL_REGIMES}
    _collect_regime_entries(
        source_tag="eval",
        dataset=dataset,
        primary_preds=primary_predictions,
        meanshift_preds=meanshift_predictions,
        rhaister_preds=rhaister_predictions,
        zo1_preds=zo1_predictions,
        train_contexts=train_contexts,
        train_perturbations=train_perturbations,
        buckets=buckets,
    )

    if transport_dataset is not None and len(transport_dataset) > 0:
        if transport_primary_predictions is not None:
            t_prim = transport_primary_predictions
            t_ms = transport_meanshift_predictions if transport_meanshift_predictions is not None else meanshift_predictions
            t_rh = transport_rhaister_predictions if transport_rhaister_predictions is not None else rhaister_predictions
            t_zo1 = transport_zo1_predictions
        else:
            t_prim = primary_predictions
            t_ms = meanshift_predictions
            t_rh = rhaister_predictions
            t_zo1 = zo1_predictions
        _collect_regime_entries(
            source_tag="transport",
            dataset=transport_dataset,
            primary_preds=t_prim,
            meanshift_preds=t_ms,
            rhaister_preds=t_rh,
            zo1_preds=t_zo1,
            train_contexts=train_contexts,
            train_perturbations=train_perturbations,
            buckets=buckets,
        )

    emp_cache: dict[tuple[str, str], np.ndarray] = {}
    return {reg: _summarize_regime_bucket(reg, buckets[reg], emp_cache) for reg in _CANONICAL_REGIMES}


# ---------------------------------------------------------------------------
# Zo1IsoOperator Residual Lift Audit
# ---------------------------------------------------------------------------


def compute_retrieval_lift_audit(
    dataset: Stage2Dataset,
    *,
    primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    zo1_predictions: Mapping[tuple[str, str], BaselinePrediction],
    primary_model_name: str,
    zo1_model_name: str = "Zo1IsoOperator",
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> RetrievalLiftAudit:
    """Compute paired gene-bootstrap CI and Systema lift of `primary_predictions` over `zo1_predictions`."""
    if not isinstance(dataset, Stage2Dataset) or len(dataset) == 0:
        raise ValueError("dataset must be a non-empty Stage2Dataset")
    p_name = _require_non_empty_str(primary_model_name, "primary_model_name")
    z_name = _require_non_empty_str(zo1_model_name, "zo1_model_name")
    n_boot = _require_int(n_bootstrap, "n_bootstrap", min_value=1)
    seed_val = _require_int(seed, "seed")

    eval_pairs = _select_eval_pairs(dataset)
    emp_cache: dict[tuple[str, str], np.ndarray] = {}
    gene_prim_num: dict[str, list[float]] = defaultdict(list)
    gene_zo1_num: dict[str, list[float]] = defaultdict(list)
    gene_w_den: dict[str, list[float]] = defaultdict(list)

    weights: list[float] = []
    prim_terms: list[float] = []
    zo1_terms: list[float] = []
    prim_pi_map: dict[tuple[str, str], np.ndarray] = {}
    zo1_pi_map: dict[tuple[str, str], np.ndarray] = {}
    obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
    ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pert_map: dict[tuple[str, str], str] = {}

    if dataset.contrast_pairs:
        records = [
            (
                idx,
                pair.treated,
                _sample_emp_pi(pair.control, emp_cache),
                min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight)),
            )
            for idx, pair in enumerate(eval_pairs)
        ]
    else:
        ident_treated = [s for s in dataset.samples if (not s.is_control) and _is_sample_identifiable(s)]
        records = [
            (idx, s, project_logits_to_simplex(s.anchor_logits), float(s.identifiability_weight))
            for idx, s in enumerate(ident_treated)
        ]
    if not records:
        raise ValueError("dataset contains no identifiable contrasts or treated samples for retrieval lift audit")

    for idx, sample, ctrl_pi, w_eff in records:
        key = (sample.sample_id, sample.gene_id)
        if key not in primary_predictions:
            raise ValueError(f"primary_predictions missing key {key!r} in compute_retrieval_lift_audit")
        if key not in zo1_predictions:
            raise ValueError(f"zo1_predictions missing key {key!r} in compute_retrieval_lift_audit")
        _, pi_prim, _ = _validate_prediction_for_sample(
            primary_predictions[key], sample, context="compute_retrieval_lift_audit[primary]"
        )
        _, pi_zo1, _ = _validate_prediction_for_sample(
            zo1_predictions[key], sample, context="compute_retrieval_lift_audit[zo1]"
        )
        obs_pi = _sample_emp_pi(sample, emp_cache)

        j_prim = _jensen_shannon_divergence(pi_prim, obs_pi)
        j_zo1 = _jensen_shannon_divergence(pi_zo1, obs_pi)
        weights.append(w_eff)
        prim_terms.append(w_eff * j_prim)
        zo1_terms.append(w_eff * j_zo1)
        gene_prim_num[sample.gene_id].append(w_eff * j_prim)
        gene_zo1_num[sample.gene_id].append(w_eff * j_zo1)
        gene_w_den[sample.gene_id].append(w_eff)

        u_key = (f"{idx}:{sample.sample_id}", sample.gene_id)
        prim_pi_map[u_key] = pi_prim
        zo1_pi_map[u_key] = pi_zo1
        obs_pi_map[u_key] = obs_pi
        ctrl_pi_map[u_key] = ctrl_pi
        pert_map[u_key] = sample.perturbation_id

    prim_by_gene = {g: math.fsum(gene_prim_num[g]) / math.fsum(gene_w_den[g]) for g in sorted(gene_w_den)}
    zo1_by_gene = {g: math.fsum(gene_zo1_num[g]) / math.fsum(gene_w_den[g]) for g in sorted(gene_w_den)}
    paired_ci = paired_gene_bootstrap_ci(
        prim_by_gene,
        zo1_by_gene,
        metric_name="isoform_jsd",
        comparator_name=z_name,
        higher_is_better=False,
        n_bootstrap=n_boot,
        alpha=0.05,
        seed=seed_val,
    )

    w_sum = math.fsum(weights)
    prim_jsd = math.fsum(prim_terms) / w_sum
    zo1_jsd = math.fsum(zo1_terms) / w_sum
    prim_sys = compute_systema_pearson_delta_pert(prim_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
    zo1_sys = compute_systema_pearson_delta_pert(zo1_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)

    return RetrievalLiftAudit(
        primary_model_name=p_name,
        zo1_model_name=z_name,
        n_genes=paired_ci.n_genes,
        primary_contrast_jsd=float(prim_jsd),
        zo1_contrast_jsd=float(zo1_jsd),
        jsd_lift_over_zo1=float(zo1_jsd - prim_jsd),
        primary_systema_pearson=float(prim_sys),
        zo1_systema_pearson=float(zo1_sys),
        systema_lift_over_zo1=float(prim_sys - zo1_sys),
        paired_jsd_ci=paired_ci,
        status=("PASS" if paired_ci.ci_strictly_positive else "FAIL"),
    )


# ---------------------------------------------------------------------------
# Mapped-Uncertainty / Unresolved Dimensions Table
# ---------------------------------------------------------------------------


def build_default_stage2d_unresolved_dimensions(
    *,
    identifiable_gene_count: int,
    transport_n_contrasts: int,
    long_read_n_contrasts: int,
    selective_auroc: float | None,
) -> tuple[UnresolvedDimensionRow, ...]:
    """Construct the explicit `D045` mapped-uncertainty / `unresolved_dimensions` table for `M14.6`."""
    n_genes = _require_int(identifiable_gene_count, "identifiable_gene_count", min_value=0)
    n_trans = _require_int(transport_n_contrasts, "transport_n_contrasts", min_value=0)
    n_lr = _require_int(long_read_n_contrasts, "long_read_n_contrasts", min_value=0)
    auroc_val = (
        None
        if selective_auroc is None
        else _require_finite_float(selective_auroc, "selective_auroc", min_value=0.0, max_value=1.0)
    )

    power_status: ResolutionStatus = "RESOLVED" if n_genes >= 200 else ("PARTIAL" if n_genes > 0 else "UNRESOLVED")
    trans_status: ResolutionStatus = "RESOLVED" if n_trans > 0 else "UNRESOLVED"
    lr_status: ResolutionStatus = "RESOLVED" if n_lr >= 100 else ("PARTIAL" if n_lr > 0 else "UNRESOLVED")
    sel_status: ResolutionStatus = (
        "RESOLVED"
        if (auroc_val is not None and auroc_val >= 0.65)
        else ("PARTIAL" if auroc_val is not None else "UNRESOLVED")
    )

    return (
        UnresolvedDimensionRow(
            dimension="identifiable_gene_statistical_power",
            status=power_status,
            measured_metric="identifiable_gene_count",
            value=str(n_genes),
            mitigation_milestone="M14.6",
            notes=(
                "Diagonal RSEM identifiability restoration recovers full-rank gene power while keeping "
                "ambiguous multi-mapping ker G / kappa_design exclusions strictly intact."
            ),
        ),
        UnresolvedDimensionRow(
            dimension="cross_context_transport_coverage",
            status=trans_status,
            measured_metric="transport_n_contrasts",
            value=str(n_trans),
            mitigation_milestone="M14.6 / M16",
            notes=(
                "Held-out K562 overlapping-RBP Transport contrasts evaluate Axis C transfer without "
                "contaminating train/val or canonical disjoint test splits."
            ),
        ),
        UnresolvedDimensionRow(
            dimension="long_read_phased_delta_j_supervision",
            status=lr_status,
            measured_metric="long_read_n_contrasts",
            value=str(n_lr),
            mitigation_milestone="M14.6 / M16",
            notes=(
                "Assay-split Delta J masking separates phased long-read (Longcell/Schubert) supervision "
                "from short-read diagonal estimates; broader long-read perturbation coverage arrives in Stage 4."
            ),
        ),
        UnresolvedDimensionRow(
            dimension="selective_prediction_reliability_calibration",
            status=sel_status,
            measured_metric="selective_auroc_top_half",
            value=f"{auroc_val:.4f}" if auroc_val is not None else "NOT_AVAILABLE",
            mitigation_milestone="M14.6 / M16",
            notes=(
                "5-fold cross-fit ridge + PAVA isotonic selective prediction calibrated strictly on val "
                "and compared side-by-side against single-feature ||pred_res|| AUROC."
            ),
        ),
        UnresolvedDimensionRow(
            dimension="rna_synthesis_vs_decay_confounding",
            status="UNRESOLVED",
            measured_metric="chronos_utr_stability_separation",
            value="deferred_to_m16",
            mitigation_milestone="M16",
            notes=(
                "Steady-state RNA-seq isoform abundance conflates splicing flux with 3'-UTR/NMD stability; "
                "NanoNASC-seq kinetics and UTR-stability separation are scheduled for Stage 4-A (M16)."
            ),
        ),
        UnresolvedDimensionRow(
            dimension="single_cell_kinetics_and_dose_duration",
            status="PARTIAL",
            measured_metric="kd_efficacy_and_temporal_kinetics",
            value="empirical_kd_only",
            mitigation_milestone="M16-M17",
            notes=(
                "M14.6 conditions on empirical target-RBP knockdown efficacy; explicit exposure-duration, "
                "dose-response curves, and single-cell Wasserstein transport remain scheduled for M16-M17."
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Selective Prediction Helper (5-Fold Cross-Fit PAVA)
# ---------------------------------------------------------------------------


def _extract_reliability_split(
    dataset: Stage2Dataset,
    primary_preds: Mapping[tuple[str, str], BaselinePrediction],
    donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None,
    *,
    baseline_preds: Mapping[tuple[str, str], BaselinePrediction] | None = None,
) -> tuple[list[ReliabilityFeatures], list[float], list[float], list[str]]:
    eval_pairs = _select_eval_pairs(dataset)
    emp_cache: dict[tuple[str, str], np.ndarray] = {}
    samples = (
        [pair.treated for pair in eval_pairs]
        if dataset.contrast_pairs
        else [s for s in dataset.samples if not s.is_control and _is_sample_identifiable(s)]
    )

    features: list[ReliabilityFeatures] = []
    cand_errors: list[float] = []
    base_errors: list[float] = []
    group_ids: list[str] = []

    for sample in samples:
        key = (sample.sample_id, sample.gene_id)
        if key not in primary_preds:
            raise ValueError(f"Missing primary prediction for reliability key {key!r}")
        _, pi_pred, _ = _validate_prediction_for_sample(
            primary_preds[key], sample, context="selective_prediction[primary]"
        )
        anchor_pi = project_logits_to_simplex(sample.anchor_logits)
        obs_pi = _sample_emp_pi(sample, emp_cache)

        if baseline_preds is not None:
            if key not in baseline_preds:
                raise ValueError(f"Missing baseline prediction for reliability key {key!r}")
            _, pi_base, _ = _validate_prediction_for_sample(
                baseline_preds[key], sample, context="selective_prediction[baseline]"
            )
        else:
            pi_base = anchor_pi

        if donors_by_key is not None:
            if key not in donors_by_key:
                raise ValueError(f"Missing DonorRetrievalFeatures for reliability key {key!r}")
            donor = donors_by_key[key]
            axis_p_mass = float(donor.kiso_mass + donor.cg_mass)
            axis_c_mass = float(donor.axis_c_mass)
            is_donor_free = bool(donor.is_donor_free)
        else:
            axis_p_mass, axis_c_mass, is_donor_free = 0.0, 0.0, True

        features.append(
            ReliabilityFeatures(
                sample_id=sample.sample_id,
                gene_id=sample.gene_id,
                perturbation_id=sample.perturbation_id,
                pred_residual_norm=float(np.linalg.norm(pi_pred - anchor_pi)),
                axis_p_kernel_mass=axis_p_mass,
                axis_c_kernel_mass=axis_c_mass,
                is_donor_free=is_donor_free,
                identifiability_weight=float(min(max(sample.identifiability_weight, 0.0), 1.0)),
                idr_risk_flag=0.0,
            )
        )
        cand_errors.append(_jensen_shannon_divergence(pi_pred, obs_pi))
        base_errors.append(_jensen_shannon_divergence(pi_base, obs_pi))
        group_ids.append(sample.gene_id)

    return features, cand_errors, base_errors, group_ids


def _fit_and_eval_selective_prediction(
    *,
    val_dataset: Stage2Dataset,
    val_primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    val_donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None,
    test_dataset: Stage2Dataset,
    test_primary_predictions: Mapping[tuple[str, str], BaselinePrediction],
    test_baseline_predictions: Mapping[tuple[str, str], BaselinePrediction] | None,
    test_donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None,
    primary_model_name: str,
    seed: int,
) -> SelectivePredictionCurve | None:
    val_feats, val_errs, _, val_groups = _extract_reliability_split(
        val_dataset, val_primary_predictions, val_donors_by_key
    )
    test_feats, test_errs, test_base_errs, _ = _extract_reliability_split(
        test_dataset,
        test_primary_predictions,
        test_donors_by_key,
        baseline_preds=test_baseline_predictions,
    )
    if len(val_feats) < 2 or not test_feats:
        return None
    head = SelectiveReliabilityHead(
        ReliabilityHeadConfig(
            n_folds=min(5, len(val_feats)),
            ridge_alpha=1.0,
            abstention_floor=0.25,
            use_extended_features=False,
            seed=seed,
        )
    )
    head.fit(val_feats, val_errs, group_ids=val_groups)
    rel_preds = head.predict(test_feats)
    return head.evaluate_curve(rel_preds, test_errs, test_base_errs, model_name=primary_model_name)


# ---------------------------------------------------------------------------
# Serialization & Main Entry Point (`evaluate_gate_gs2_v2`)
# ---------------------------------------------------------------------------


def _serialize_report_body(
    *,
    schema_version: int,
    overall_status: GateStatus,
    identifiable_gene_count: int,
    min_identifiable_genes_required: int,
    identifiable_power_status: GateStatus,
    canonical_gs2_report: GateGS2Report,
    regime_metrics: Mapping[RegimeLabel, RegimeSplitMetrics],
    retrieval_lift_audit: RetrievalLiftAudit | None,
    selective_prediction: SelectivePredictionCurve | None,
    causal_chain_audit: CausalChainAudit | None,
    unresolved_dimensions: tuple[UnresolvedDimensionRow, ...],
    transport_included: bool,
    include_nuisance_at_eval: bool,
    notes: tuple[str, ...],
) -> dict[str, object]:
    raw: dict[str, object] = {
        "schema_version": schema_version,
        "overall_status": overall_status,
        "identifiable_gene_count": identifiable_gene_count,
        "min_identifiable_genes_required": min_identifiable_genes_required,
        "identifiable_power_status": identifiable_power_status,
        "canonical_gs2_report": asdict(canonical_gs2_report),
        "regime_metrics": {reg: asdict(regime_metrics[reg]) for reg in _CANONICAL_REGIMES if reg in regime_metrics},
        "retrieval_lift_audit": asdict(retrieval_lift_audit) if retrieval_lift_audit is not None else None,
        "selective_prediction": asdict(selective_prediction) if selective_prediction is not None else None,
        "causal_chain_audit": asdict(causal_chain_audit) if causal_chain_audit is not None else None,
        "unresolved_dimensions": [asdict(row) for row in unresolved_dimensions],
        "transport_included": transport_included,
        "include_nuisance_at_eval": include_nuisance_at_eval,
        "notes": list(notes),
    }
    converted = _to_json_safe(raw)
    assert isinstance(converted, dict)
    return converted


def serialize_gate_gs2_v2_report(report: GateGS2V2Report) -> dict[str, object]:
    """Convert `GateGS2V2Report` into a deterministic JSON-serializable dictionary."""
    if not isinstance(report, GateGS2V2Report):
        raise ValueError(f"report must be GateGS2V2Report, got {type(report).__name__}")
    body = _serialize_report_body(
        schema_version=report.schema_version,
        overall_status=report.overall_status,
        identifiable_gene_count=report.identifiable_gene_count,
        min_identifiable_genes_required=report.min_identifiable_genes_required,
        identifiable_power_status=report.identifiable_power_status,
        canonical_gs2_report=report.canonical_gs2_report,
        regime_metrics=report.regime_metrics,
        retrieval_lift_audit=report.retrieval_lift_audit,
        selective_prediction=report.selective_prediction,
        causal_chain_audit=report.causal_chain_audit,
        unresolved_dimensions=report.unresolved_dimensions,
        transport_included=report.transport_included,
        include_nuisance_at_eval=report.include_nuisance_at_eval,
        notes=report.notes,
    )
    body["report_sha256"] = report.report_sha256
    return body


def _validate_datasets_and_guard(
    *,
    test_dataset: Stage2Dataset,
    split_guard: Stage2SplitGuard,
    split_name: str,
    val_dataset: Stage2Dataset | None,
    val_primary_predictions: Mapping[tuple[str, str], BaselinePrediction] | None,
    transport_dataset: Stage2Dataset | None,
) -> str:
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    if split_guard.manifest.policy.allow_training_on_eval_only_outputs is not False:
        raise ValueError("D037/D038 violation: allow_training_on_eval_only_outputs must be False")

    split_clean = _require_non_empty_str(split_name, "split_name").strip().lower()
    if split_clean in {"train", "confirmation_locked"} or "confirmation_locked" in split_clean:
        raise ValueError(f"D037 split role violation: evaluating split_name={split_name!r} is forbidden")

    if not isinstance(test_dataset, Stage2Dataset) or len(test_dataset) == 0:
        raise ValueError("test_dataset must be a non-empty Stage2Dataset")
    _assert_dataset_d037_and_split_clean(
        test_dataset, split_guard, dataset_label="test_dataset", expected_split=split_clean
    )

    if transport_dataset is not None:
        if not isinstance(transport_dataset, Stage2Dataset):
            raise ValueError(f"transport_dataset must be Stage2Dataset, got {type(transport_dataset).__name__}")
        transport_forbidden = (
            frozenset({"confirmation_locked", "train", "val"})
            if split_clean == "test"
            else frozenset({"confirmation_locked", "train"})
        )
        _assert_dataset_d037_and_split_clean(
            transport_dataset,
            split_guard,
            dataset_label="transport_dataset",
            expected_split=None,
            forbidden_roles=transport_forbidden,
        )

    if (val_dataset is None) != (val_primary_predictions is None):
        raise ValueError("val_dataset and val_primary_predictions must be provided together")
    if val_dataset is not None:
        if not isinstance(val_dataset, Stage2Dataset):
            raise ValueError(f"val_dataset must be Stage2Dataset, got {type(val_dataset).__name__}")
        _assert_dataset_d037_and_split_clean(
            val_dataset,
            split_guard,
            dataset_label="val_dataset",
            expected_split="val",
            forbidden_roles=frozenset({"confirmation_locked", "train", "test"}),
        )
    return split_clean


def _validate_required_comparators(
    *,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_name: str,
    transport_dataset: Stage2Dataset | None,
    transport_predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]] | None,
) -> tuple[str, str]:
    ms_names, rh_names, _, _ = _classify_comparators(sorted(predictions_by_model.keys()), primary_name)
    if not ms_names:
        raise ValueError("predictions_by_model must include a MeanShift comparator")
    if not rh_names:
        raise ValueError("predictions_by_model must include a Rhaister comparator")
    ms_name, rh_name = ms_names[0], rh_names[0]
    if transport_dataset is not None and len(transport_dataset) > 0:
        if transport_predictions_by_model is None or primary_name not in transport_predictions_by_model:
            raise ValueError(
                f"transport_predictions_by_model with primary_model_name={primary_name!r} is required "
                "when transport_dataset is non-empty"
            )
        if ms_name not in transport_predictions_by_model:
            raise ValueError(f"transport_predictions_by_model missing required MeanShift comparator {ms_name!r}")
        if rh_name not in transport_predictions_by_model:
            raise ValueError(f"transport_predictions_by_model missing required Rhaister comparator {rh_name!r}")
    return ms_name, rh_name


def _validate_prediction_inputs(
    *,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_model_name: str,
    zo1_model_name: str | None,
    transport_dataset: Stage2Dataset | None,
    transport_predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]] | None,
    causal_chain_audit: CausalChainAudit | None,
    min_identifiable_genes: int,
    n_bootstrap: int,
    seed: int,
) -> tuple[str, str, str, int, int, int]:
    if not isinstance(predictions_by_model, Mapping) or len(predictions_by_model) == 0:
        raise ValueError("predictions_by_model must be a non-empty Mapping")
    _assert_no_nuisance_flags(predictions_by_model)
    if transport_predictions_by_model is not None:
        _assert_no_nuisance_flags(transport_predictions_by_model)

    primary_name = _require_non_empty_str(primary_model_name, "primary_model_name")
    if primary_name not in predictions_by_model:
        raise ValueError(f"primary_model_name {primary_name!r} not found in predictions_by_model")
    if zo1_model_name is not None:
        z_clean = _require_non_empty_str(zo1_model_name, "zo1_model_name")
        if z_clean not in predictions_by_model:
            raise ValueError(f"zo1_model_name {z_clean!r} not found in predictions_by_model")
    ms_name, rh_name = _validate_required_comparators(
        predictions_by_model=predictions_by_model,
        primary_name=primary_name,
        transport_dataset=transport_dataset,
        transport_predictions_by_model=transport_predictions_by_model,
    )
    if causal_chain_audit is not None and not isinstance(causal_chain_audit, CausalChainAudit):
        raise ValueError(f"causal_chain_audit must be CausalChainAuditReport or None, got {type(causal_chain_audit).__name__}")

    return (
        primary_name,
        ms_name,
        rh_name,
        _require_int(min_identifiable_genes, "min_identifiable_genes", min_value=1),
        _require_int(n_bootstrap, "n_bootstrap", min_value=1),
        _require_int(seed, "seed"),
    )


def _resolve_regime_prediction_maps(
    *,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_name: str,
    ms_name: str,
    rh_name: str,
    zo1_model_name: str | None,
    transport_dataset: Stage2Dataset | None,
    transport_predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]] | None,
) -> tuple[
    Mapping[tuple[str, str], BaselinePrediction],
    Mapping[tuple[str, str], BaselinePrediction],
    Mapping[tuple[str, str], BaselinePrediction] | None,
    bool,
    Mapping[tuple[str, str], BaselinePrediction] | None,
    Mapping[tuple[str, str], BaselinePrediction] | None,
    Mapping[tuple[str, str], BaselinePrediction] | None,
    Mapping[tuple[str, str], BaselinePrediction] | None,
]:
    ms_preds = predictions_by_model[ms_name]
    rh_preds = predictions_by_model[rh_name]
    zo1_preds = predictions_by_model[zo1_model_name] if zo1_model_name is not None else None

    transport_included = transport_dataset is not None and len(transport_dataset) > 0
    if not (transport_included and transport_predictions_by_model is not None):
        return ms_preds, rh_preds, zo1_preds, False, None, None, None, None

    t_prim = transport_predictions_by_model[primary_name]
    t_ms = transport_predictions_by_model[ms_name]
    t_rh = transport_predictions_by_model[rh_name]
    t_zo1 = (
        transport_predictions_by_model[zo1_model_name]
        if (zo1_model_name is not None and zo1_model_name in transport_predictions_by_model)
        else None
    )
    return ms_preds, rh_preds, zo1_preds, True, t_prim, t_ms, t_rh, t_zo1


def _build_v2_notes(
    *,
    overall_status: GateStatus,
    canonical_status: GateStatus,
    identifiable_gene_count: int,
    min_genes: int,
    identifiable_power_status: GateStatus,
    transport_included: bool,
    retrieval_lift: RetrievalLiftAudit | None,
    selective_curve: SelectivePredictionCurve | None,
) -> tuple[str, ...]:
    notes: list[str] = [
        f"gate_gs2_v2 overall_status={overall_status}; canonical_status={canonical_status}; "
        f"identifiable_genes={identifiable_gene_count}/{min_genes} ({identifiable_power_status}); "
        f"transport_included={transport_included}; include_nuisance_at_eval=False.",
    ]
    if identifiable_power_status != "PASS":
        notes.append(
            f"R03 power gate FAIL: identifiable_gene_count={identifiable_gene_count} < "
            f"min_identifiable_genes={min_genes} (rank-deficient/zero-weight genes excluded)."
        )
    if retrieval_lift is not None:
        notes.append(
            f"retrieval_lift vs {retrieval_lift.zo1_model_name}: jsd_lift={retrieval_lift.jsd_lift_over_zo1:+.6f}, "
            f"systema_lift={retrieval_lift.systema_lift_over_zo1:+.4f}, status={retrieval_lift.status}."
        )
    if selective_curve is not None:
        notes.append(
            f"selective_prediction: pava_auroc={selective_curve.auroc_top_half:.4f}, "
            f"norm_only_auroc={selective_curve.norm_only_auroc_top_half:.4f}, "
            f"spearman_rho={selective_curve.spearman_rho:.4f}."
        )
    return tuple(notes)


def evaluate_gate_gs2_v2(
    *,
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_model_name: str,
    split_guard: Stage2SplitGuard,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    train_contexts: frozenset[str],
    train_perturbations: frozenset[str],
    split_name: str = "test",
    zo1_model_name: str | None = None,
    donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None = None,
    val_dataset: Stage2Dataset | None = None,
    val_primary_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    val_donors_by_key: Mapping[tuple[str, str], DonorRetrievalFeatures] | None = None,
    transport_dataset: Stage2Dataset | None = None,
    transport_predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]] | None = None,
    alphagenome_records: Sequence[AlphaGenomeEvalRecord] = (),
    cryptic_exon_loci: Sequence[CrypticExonLocusSpec] = (),
    causal_chain_audit: CausalChainAudit | None = None,
    min_identifiable_genes: int = 200,
    n_bootstrap: int = 2000,
    seed: int = 0,
) -> GateGS2V2Report:
    """Execute single-touch `Gate G-S2 v2` evaluation (`D037`/`D045`) and return an `R03`-honest report."""
    split_clean = _validate_datasets_and_guard(
        test_dataset=test_dataset,
        split_guard=split_guard,
        split_name=split_name,
        val_dataset=val_dataset,
        val_primary_predictions=val_primary_predictions,
        transport_dataset=transport_dataset,
    )
    primary_name, ms_name, rh_name, min_genes, n_boot, seed_val = _validate_prediction_inputs(
        predictions_by_model=predictions_by_model,
        primary_model_name=primary_model_name,
        zo1_model_name=zo1_model_name,
        transport_dataset=transport_dataset,
        transport_predictions_by_model=transport_predictions_by_model,
        causal_chain_audit=causal_chain_audit,
        min_identifiable_genes=min_identifiable_genes,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    canonical_report = evaluate_gate_gs2(
        test_dataset=test_dataset,
        predictions_by_model=predictions_by_model,
        primary_model_name=primary_name,
        split_guard=split_guard,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=checkpoint_sha256,
        split_name=split_clean,
        alphagenome_records=alphagenome_records,
        cryptic_exon_loci=cryptic_exon_loci,
        n_bootstrap=n_boot,
        seed=seed_val,
    )

    identifiable_gene_count = _count_identifiable_genes(test_dataset)
    identifiable_power_status: GateStatus = "PASS" if identifiable_gene_count >= min_genes else "FAIL"
    if canonical_report.overall_status == "PASS" and identifiable_power_status == "PASS":
        overall_status: GateStatus = "PASS"
    elif canonical_report.overall_status == "FAIL" or identifiable_power_status == "FAIL":
        overall_status = "FAIL"
    else:
        overall_status = "NOT_AVAILABLE"

    ms_preds, rh_preds, zo1_preds, transport_included, t_prim, t_ms, t_rh, t_zo1 = _resolve_regime_prediction_maps(
        predictions_by_model=predictions_by_model,
        primary_name=primary_name,
        ms_name=ms_name,
        rh_name=rh_name,
        zo1_model_name=zo1_model_name,
        transport_dataset=transport_dataset,
        transport_predictions_by_model=transport_predictions_by_model,
    )
    regime_metrics = compute_regime_split_metrics(
        test_dataset,
        primary_predictions=predictions_by_model[primary_name],
        meanshift_predictions=ms_preds,
        rhaister_predictions=rh_preds,
        zo1_predictions=zo1_preds,
        train_contexts=train_contexts,
        train_perturbations=train_perturbations,
        transport_dataset=transport_dataset if transport_included else None,
        transport_primary_predictions=t_prim,
        transport_meanshift_predictions=t_ms,
        transport_rhaister_predictions=t_rh,
        transport_zo1_predictions=t_zo1,
    )
    retrieval_lift = (
        compute_retrieval_lift_audit(
            test_dataset,
            primary_predictions=predictions_by_model[primary_name],
            zo1_predictions=zo1_preds,
            primary_model_name=primary_name,
            zo1_model_name=zo1_model_name,
            n_bootstrap=n_boot,
            seed=seed_val,
        )
        if (zo1_model_name is not None and zo1_preds is not None and identifiable_gene_count > 0)
        else None
    )
    selective_curve = (
        _fit_and_eval_selective_prediction(
            val_dataset=val_dataset,
            val_primary_predictions=val_primary_predictions,
            val_donors_by_key=val_donors_by_key,
            test_dataset=test_dataset,
            test_primary_predictions=predictions_by_model[primary_name],
            test_baseline_predictions=ms_preds,
            test_donors_by_key=donors_by_key,
            primary_model_name=primary_name,
            seed=seed_val,
        )
        if (val_dataset is not None and val_primary_predictions is not None)
        else None
    )

    long_read_n = sum(1 for p in test_dataset.contrast_pairs if p.treated.platform in LONG_READ_PLATFORMS)
    unresolved = build_default_stage2d_unresolved_dimensions(
        identifiable_gene_count=identifiable_gene_count,
        transport_n_contrasts=regime_metrics["Transport"].n_contrasts,
        long_read_n_contrasts=long_read_n,
        selective_auroc=(selective_curve.auroc_top_half if selective_curve is not None else None),
    )
    notes_t = _build_v2_notes(
        overall_status=overall_status,
        canonical_status=canonical_report.overall_status,
        identifiable_gene_count=identifiable_gene_count,
        min_genes=min_genes,
        identifiable_power_status=identifiable_power_status,
        transport_included=transport_included,
        retrieval_lift=retrieval_lift,
        selective_curve=selective_curve,
    )
    body = _serialize_report_body(
        schema_version=GATE_GS2_V2_SCHEMA_VERSION,
        overall_status=overall_status,
        identifiable_gene_count=identifiable_gene_count,
        min_identifiable_genes_required=min_genes,
        identifiable_power_status=identifiable_power_status,
        canonical_gs2_report=canonical_report,
        regime_metrics=regime_metrics,
        retrieval_lift_audit=retrieval_lift,
        selective_prediction=selective_curve,
        causal_chain_audit=causal_chain_audit,
        unresolved_dimensions=unresolved,
        transport_included=transport_included,
        include_nuisance_at_eval=False,
        notes=notes_t,
    )
    return GateGS2V2Report(
        schema_version=GATE_GS2_V2_SCHEMA_VERSION,
        overall_status=overall_status,
        identifiable_gene_count=identifiable_gene_count,
        min_identifiable_genes_required=min_genes,
        identifiable_power_status=identifiable_power_status,
        canonical_gs2_report=canonical_report,
        regime_metrics=regime_metrics,
        retrieval_lift_audit=retrieval_lift,
        selective_prediction=selective_curve,
        causal_chain_audit=causal_chain_audit,
        unresolved_dimensions=unresolved,
        transport_included=transport_included,
        include_nuisance_at_eval=False,
        report_sha256=_canonical_json_sha256(body),
        notes=notes_t,
    )
