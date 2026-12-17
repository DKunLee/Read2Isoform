"""Strict, `R03`-honest `Gate G-S4` evaluation & single-touch report writer (`M17-T4`, `D037`/`D038`/`D045`/`D048`)."""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Literal, TypeGuard

import numpy as np

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import ResolutionStatus, UnresolvedDimensionEntry
from read2iso.stage4.closed_loop_ode import (
    STIFF_REL_L2_TOL,
    STIFF_SWAP_TOL,
    StiffSolverAuditReport,
    TrajectoryEvalMetrics,
)
from read2iso.stage4.population_decoder import POPULATION_MEAN_TOL, SingleCellEvalMetrics
from read2iso.stage4.signed_feedback import FeedbackAblationMetrics, FeedbackSwapAuditReport

GATE_GS4_SCHEMA_VERSION: int = 1
_VALID_EVAL_MODES: frozenset[str] = frozenset({"val_only", "single_touch_test"})

__all__ = [
    "GATE_GS4_SCHEMA_VERSION", "GateGS4Config", "GateGS4Report", "Stage4BGovernanceAudit",
    "Stage4BSingleTouchGuardError", "build_stage4b_unresolved_dimensions", "evaluate_gate_gs4",
    "gate_gs4_report_to_dict", "write_single_touch_gs4_report",
]


class Stage4BSingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S4` test report."""


@dataclass(frozen=True)
class GateGS4Config:
    """Non-relaxed `Gate G-S4` acceptance thresholds (`M17`, `R03`-honest)."""

    max_stiff_rel_l2: float = STIFF_REL_L2_TOL
    max_swap_err: float = STIFF_SWAP_TOL
    max_pop_mean_err: float = POPULATION_MEAN_TOL
    min_val_jsd_gain_vs_zero_fb: float = 0.0
    min_val_jsd_gain_vs_sign_shuffled: float = 0.0
    min_val_systema_gain_vs_sign_shuffled: float = 0.0
    min_transport_jsd_gain_vs_zero_fb: float = 0.0
    min_transport_systema_gain_vs_sign_shuffled: float = 0.0
    min_xu_mae_gain_vs_eq3: float = 0.0


@dataclass(frozen=True)
class Stage4BGovernanceAudit:
    """Governance and provenance verification record for `Gate G-S4.5`."""

    d037_confirmation_locked_touched: bool
    gse245324_local_touched: bool
    d037_excluded_gene_count: int
    allow_training_on_eval_only_outputs: bool
    eval_only_blocked_models: tuple[str, ...]
    include_nuisance_at_eval: bool
    k562_treated_rows_in_fit: int
    val_rows_in_fit: int
    schubert_zero_shot_only: bool
    benchmark_source_hash: str
    expected_benchmark_source_hash: str
    passed: bool


@dataclass(frozen=True)
class GateGS4Report:
    """Complete, `R03`-honest `Gate G-S4` (`Stage 4-B`) evaluation report."""

    schema_version: int
    eval_mode: Literal["val_only", "single_touch_test"]
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    stiff_solver_audit: StiffSolverAuditReport
    feedback_metrics_by_split: Mapping[str, FeedbackAblationMetrics]
    feedback_swap_audit: FeedbackSwapAuditReport
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics]
    population_metrics: SingleCellEvalMetrics
    governance_audit: Stage4BGovernanceAudit
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    test_receipt: SingleTouchTestReceipt | None
    notes: tuple[str, ...]


def _is_finite_num(value: object) -> TypeGuard[int | float | np.integer | np.floating]:
    return not isinstance(value, bool) and isinstance(value, (int, float, np.integer, np.floating)) and math.isfinite(float(value))


def _is_int_ge(value: object, bound: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, np.integer)) and int(value) >= bound


def _is_int_eq(value: object, target: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, np.integer)) and int(value) == target


def _gt_f(value: object, threshold: float) -> bool:
    return _is_finite_num(value) and float(value) > threshold


def _ge_f(value: object, threshold: float) -> bool:
    return _is_finite_num(value) and float(value) >= threshold


def _lt_f(value: object, threshold: float) -> bool:
    return _is_finite_num(value) and float(value) < threshold


def _fmt(value: object) -> str:
    return f"{float(value):.4f}" if _is_finite_num(value) else "nan"


def _get_split(metrics_map: Mapping[str, FeedbackAblationMetrics], *candidates: str) -> FeedbackAblationMetrics | None:
    for key in candidates:
        if key in metrics_map:
            return metrics_map[key]
    lowered = {k.lower(): v for k, v in metrics_map.items()}
    return next((lowered[key.lower()] for key in candidates if key.lower() in lowered), None)


def _valid_trajectory_entry(m: TrajectoryEvalMetrics) -> bool:
    nonneg = (m.model_mae, m.model_jsd, m.day0_mae, m.day0_jsd, m.eq3_decoupled_mae, m.eq3_decoupled_jsd)
    ar_ok = (m.linear_ar_mae is None or _ge_f(m.linear_ar_mae, 0.0)) and (m.linear_ar_jsd is None or _ge_f(m.linear_ar_jsd, 0.0))
    return all((m.d037_clean is True, _is_int_ge(m.n_genes, 1), _is_int_ge(m.n_timepoints, 1),
                all(_ge_f(v, 0.0) for v in nonneg), _is_finite_num(m.mae_gain_vs_eq3), _is_finite_num(m.jsd_gain_vs_eq3), ar_ok))


def _valid_subsplit(m: FeedbackAblationMetrics | None) -> bool:
    return (m is not None and _is_int_ge(m.n_contrasts, 1) and _is_int_ge(m.n_genes, 1)
            and _ge_f(m.dynamic_jsd, 0.0) and _is_finite_num(m.dynamic_systema_pearson))


def _valid_test_feedback(m: FeedbackAblationMetrics | None) -> bool:
    if not _valid_subsplit(m) or m is None:
        return False
    nonneg = (m.zero_feedback_jsd, m.feedback_sign_shuffled_jsd)
    finite = (m.jsd_gain_vs_zero_fb, m.jsd_gain_vs_sign_shuffled, m.systema_gain_vs_sign_shuffled)
    return all(_ge_f(v, 0.0) for v in nonneg) and all(_is_finite_num(v) for v in finite)


def _locate_trajectories(
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics],
) -> tuple[TrajectoryEvalMetrics | None, TrajectoryEvalMetrics | None, list[TrajectoryEvalMetrics]]:
    xu_m, gse_m, sch_ms = trajectory_metrics.get("xu_val"), trajectory_metrics.get("gse245323"), []
    for key, val in trajectory_metrics.items():
        lk = key.lower()
        if xu_m is None and "xu" in lk:
            xu_m = val
        if gse_m is None and "gse245323" in lk:
            gse_m = val
        if "schubert" in lk:
            sch_ms.append(val)
    return xu_m, gse_m, sch_ms


def _fb_unresolved_entry(metrics_map: Mapping[str, FeedbackAblationMetrics]) -> UnresolvedDimensionEntry:
    val_m, tr_m, test_m = _get_split(metrics_map, "val"), _get_split(metrics_map, "Transport", "transport"), _get_split(metrics_map, "test")
    fb_ok = val_m is not None and tr_m is not None and all(_gt_f(v, 0.0) for v in (
        val_m.jsd_gain_vs_zero_fb, val_m.jsd_gain_vs_sign_shuffled, val_m.ci_low_vs_sign_shuffled,
        val_m.systema_gain_vs_sign_shuffled, tr_m.jsd_gain_vs_zero_fb, tr_m.systema_gain_vs_sign_shuffled, tr_m.dynamic_rec_vs_meanshift,
    ))
    fb_any = any(m is not None and _gt_f(m.jsd_gain_vs_zero_fb, 0.0) for m in (val_m, tr_m, test_m))
    status: ResolutionStatus = "RESOLVED" if fb_ok else ("PARTIAL" if fb_any else "UNRESOLVED")
    parts: list[str] = []
    if val_m is not None:
        parts.append(f"val_jsd={_fmt(val_m.dynamic_jsd)},val_sys={_fmt(val_m.dynamic_systema_pearson)}")
    if tr_m is not None:
        parts.append(f"tr_jsd={_fmt(tr_m.dynamic_jsd)},rec={_fmt(tr_m.dynamic_rec_vs_meanshift)},sys={_fmt(tr_m.dynamic_systema_pearson)}")
    if test_m is not None:
        parts.append(f"test_jsd={_fmt(test_m.dynamic_jsd)},test_sys={_fmt(test_m.dynamic_systema_pearson)}")
    return UnresolvedDimensionEntry(
        dimension="closed_loop_signed_feedback_and_k562_transport", status=status,
        measured_metric="signed_kiso_feedback_jsd_systema_rec", value="; ".join(parts) if parts else "no_splits_evaluated",
        mitigation_milestone="M17",
        notes="0% K562-treated grouped cross-fit signed K_iso feedback + q(P) + d2_ctrl Wiener damping vs. sign-shuffled and lambda=0.",
    )


def _traj_unresolved_entry(trajectory_metrics: Mapping[str, TrajectoryEvalMetrics]) -> UnresolvedDimensionEntry:
    xu_m, gse_m, sch_ms = _locate_trajectories(trajectory_metrics)
    traj_ok = all((
        xu_m is not None, gse_m is not None, bool(sch_ms),
        xu_m is not None and _valid_trajectory_entry(xu_m),
        gse_m is not None and _valid_trajectory_entry(gse_m),
        all(_valid_trajectory_entry(m) for m in sch_ms),
        xu_m is not None and _gt_f(xu_m.mae_gain_vs_eq3, 0.0),
        xu_m is not None and _gt_f(xu_m.jsd_gain_vs_eq3, 0.0),
    ))
    status: ResolutionStatus = "RESOLVED" if traj_ok else ("PARTIAL" if trajectory_metrics else "UNRESOLVED")
    xu_s = f"xu_mae_gain={_fmt(xu_m.mae_gain_vs_eq3)},xu_jsd_gain={_fmt(xu_m.jsd_gain_vs_eq3)}" if xu_m else "xu=missing"
    gse_s = f"gse245323_mae={_fmt(gse_m.model_mae)}" if gse_m else "gse245323=missing"
    return UnresolvedDimensionEntry(
        dimension="longitudinal_multiday_differentiation_rollouts", status=status,
        measured_metric="xu_val_gse245323_schubert_mae_jsd", value=f"{xu_s}; {gse_s}; schubert_cohorts={len(sch_ms)}",
        mitigation_milestone="M17",
        notes="D037-clean Xu et al. 2026 gene-disjoint calibration, GSE245323 5-day anchor, and zero-shot Schubert et al. 2026.",
    )


def _pop_unresolved_entry(pm: SingleCellEvalMetrics) -> UnresolvedDimensionEntry:
    pop_ok = all((
        _lt_f(pm.max_abs_mean_err, POPULATION_MEAN_TOL), _ge_f(pm.min_abundance, 0.0),
        all(_ge_f(v, 0.0) for v in (pm.decoder_energy_distance, pm.decoder_wasserstein_1, pm.decoder_entropy_mae)),
    ))
    status: ResolutionStatus = "RESOLVED" if pop_ok else "UNRESOLVED"
    val = f"err={pm.max_abs_mean_err:.3e},ed={_fmt(pm.decoder_energy_distance)},w1={_fmt(pm.decoder_wasserstein_1)},ent={_fmt(pm.decoder_entropy_mae)}"
    return UnresolvedDimensionEntry(
        dimension="single_cell_mean_preserving_population_decoding", status=status,
        measured_metric="longcell_jurkat_mean_err_edistance_w1_entropy", value=val,
        mitigation_milestone="M17",
        notes="Abundance-space mean-preserving nonnegative single-cell decoder vs. Gaussian copula on Longcell Jurkat; logit recentering rejected.",
    )


def build_stage4b_unresolved_dimensions(
    *,
    feedback_metrics_by_split: Mapping[str, FeedbackAblationMetrics],
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics],
    population_metrics: SingleCellEvalMetrics,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `UNRESOLVED / Unavailable` disclosure table (including exogenous `A -> B` and `CRISPore-seq`)."""
    return (
        _fb_unresolved_entry(feedback_metrics_by_split),
        _traj_unresolved_entry(trajectory_metrics),
        _pop_unresolved_entry(population_metrics),
        UnresolvedDimensionEntry(
            dimension="exogenous_sequential_ab_vs_ba_perturbations", status="UNRESOLVED",
            measured_metric="order_dependent_longread_sequential_ab_jsd",
            value="UNRESOLVED / Unavailable (0 exogenous sequential A -> B long-read cohorts on disk)",
            mitigation_milestone="M18+",
            notes="Exogenous sequential A -> B vs. B -> A long-read cohorts are unavailable on disk; disclosed honestly with zero synthetic substitution.",
        ),
        UnresolvedDimensionEntry(
            dimension="crispore_seq_single_cell_perturbation_demux", status="UNRESOLVED",
            measured_metric="crispore_confident_singlet_assignments",
            value="UNRESOLVED / Unavailable (demux-blocked: confident_singlet_assignments=0)",
            mitigation_milestone="M18+",
            notes="CRISPore-seq MDA-MB-231 single-cell demux remains blocked (shared_barcodes=47, confident_singlet_assignments=0); disclosed honestly.",
        ),
    )


def _check_unresolved_disclosures(entries: Sequence[UnresolvedDimensionEntry]) -> bool:
    has_seq_ab, has_crispore = False, False
    for e in entries:
        if e.status != "UNRESOLVED":
            continue
        blob = f"{e.dimension} {e.value} {e.notes}".lower()
        has_seq_ab = has_seq_ab or ("a -> b" in blob or "sequential" in blob)
        has_crispore = has_crispore or ("crispore" in blob)
    return has_seq_ab and has_crispore


def _check_gs4_1(sa: StiffSolverAuditReport, eff: GateGS4Config) -> bool:
    rel_ok = all(_lt_f(v, eff.max_stiff_rel_l2) for v in (sa.rel_l2_m, sa.rel_l2_P, sa.rel_l2_psi))
    swap_ok = all(_lt_f(v, eff.max_swap_err) for v in (sa.max_abs_swap_err_m, sa.max_abs_swap_err_P, sa.max_abs_swap_err_psi))
    return all((sa.all_finite is True, getattr(sa, "is_qssa", False) is False, rel_ok, _ge_f(sa.min_m, 0.0), _ge_f(sa.min_P, 0.0), swap_ok))


def _check_val_fb(val_m: FeedbackAblationMetrics, nmd_m: FeedbackAblationMetrics | None, eff: GateGS4Config) -> bool:
    rep_ok = (_is_finite_num(val_m.repressor_dynamic_jsd) and _is_finite_num(val_m.repressor_zero_fb_jsd)
              and float(val_m.repressor_dynamic_jsd) < float(val_m.repressor_zero_fb_jsd))
    sys_ok = (_is_finite_num(val_m.dynamic_systema_pearson) and _is_finite_num(val_m.zero_feedback_systema_pearson)
              and float(val_m.dynamic_systema_pearson) >= float(val_m.zero_feedback_systema_pearson)
              and _is_finite_num(val_m.static_comp_systema_pearson))
    if val_m.nmd_dynamic_jsd is not None or val_m.nmd_direction_acc is not None:
        nmd_ok = _ge_f(val_m.nmd_dynamic_jsd, 0.0) and _gt_f(val_m.nmd_direction_acc, 0.5)
    else:
        nmd_ok = (nmd_m is not None and _is_int_ge(nmd_m.n_contrasts, 1)
                  and _is_finite_num(nmd_m.dynamic_jsd) and _is_finite_num(nmd_m.zero_feedback_jsd)
                  and float(nmd_m.dynamic_jsd) < float(nmd_m.zero_feedback_jsd)
                  and _is_finite_num(nmd_m.nmd_dynamic_jsd) and float(nmd_m.nmd_dynamic_jsd) >= 0.0
                  and float(nmd_m.nmd_dynamic_jsd) < float(nmd_m.zero_feedback_jsd)
                  and _gt_f(nmd_m.nmd_direction_acc, 0.5))
    return all((
        _gt_f(val_m.jsd_gain_vs_zero_fb, eff.min_val_jsd_gain_vs_zero_fb),
        _gt_f(val_m.jsd_gain_vs_sign_shuffled, eff.min_val_jsd_gain_vs_sign_shuffled),
        _gt_f(val_m.ci_low_vs_sign_shuffled, 0.0), _gt_f(val_m.jsd_gain_vs_static_comp, 0.0),
        _gt_f(val_m.systema_gain_vs_sign_shuffled, eff.min_val_systema_gain_vs_sign_shuffled),
        sys_ok, rep_ok, _gt_f(val_m.repressor_direction_acc, 0.5), nmd_ok,
    ))


def _check_gs4_2(
    eval_mode: Literal["val_only", "single_touch_test"], fb_map: Mapping[str, FeedbackAblationMetrics],
    swap: FeedbackSwapAuditReport, gov: Stage4BGovernanceAudit, eff: GateGS4Config,
) -> bool:
    val_m, tr_m = _get_split(fb_map, "val"), _get_split(fb_map, "Transport", "transport")
    if val_m is None or tr_m is None:
        return False
    nmd_m = _get_split(fb_map, "nmd_val")
    test_m, zs_m, up_m = _get_split(fb_map, "test"), _get_split(fb_map, "Zero_shot_c"), _get_split(fb_map, "Unseen_p")
    sub_ok = (zs_m is None or _valid_subsplit(zs_m)) and (up_m is None or _valid_subsplit(up_m))
    test_ok = sub_ok and (
        eval_mode != "single_touch_test" or _valid_test_feedback(test_m) or (_valid_subsplit(zs_m) and _valid_subsplit(up_m))
    )
    return all((
        _is_int_eq(gov.k562_treated_rows_in_fit, 0), _is_int_eq(gov.val_rows_in_fit, 0),
        _check_val_fb(val_m, nmd_m, eff),
        _gt_f(tr_m.jsd_gain_vs_zero_fb, eff.min_transport_jsd_gain_vs_zero_fb),
        _gt_f(tr_m.jsd_gain_vs_sign_shuffled, 0.0),
        _gt_f(tr_m.systema_gain_vs_sign_shuffled, eff.min_transport_systema_gain_vs_sign_shuffled),
        _gt_f(tr_m.dynamic_rec_vs_meanshift, 0.0), _is_int_ge(swap.n_records_audited, 1),
        _lt_f(swap.max_dynamic_swap_err, eff.max_swap_err), _lt_f(swap.max_static_swap_err, eff.max_swap_err), test_ok,
    ))


def _check_gs4_3(trajectory_metrics: Mapping[str, TrajectoryEvalMetrics], eff: GateGS4Config) -> bool:
    xu_m, gse_m, sch_ms = _locate_trajectories(trajectory_metrics)
    if not trajectory_metrics or xu_m is None or gse_m is None or not sch_ms:
        return False
    return all((
        all(_valid_trajectory_entry(m) for m in trajectory_metrics.values()),
        _gt_f(xu_m.mae_gain_vs_eq3, eff.min_xu_mae_gain_vs_eq3),
        _gt_f(xu_m.jsd_gain_vs_eq3, 0.0),
    ))


def _check_gs4_4(pm: SingleCellEvalMetrics, eff: GateGS4Config) -> bool:
    dists = (
        pm.decoder_energy_distance, pm.copula_energy_distance, pm.decoder_wasserstein_1,
        pm.copula_wasserstein_1, pm.decoder_entropy_mae, pm.copula_entropy_mae, pm.logit_recentering_bias_observed,
    )
    return all((
        _is_int_ge(pm.n_genes, 1), _is_int_ge(pm.n_cells_evaluated, 1),
        _lt_f(pm.max_abs_mean_err, eff.max_pop_mean_err), _ge_f(pm.min_abundance, 0.0),
        all(_ge_f(v, 0.0) for v in dists),
    ))


def _check_gs4_5(
    eval_mode: Literal["val_only", "single_touch_test"],
    gov: Stage4BGovernanceAudit,
    unresolved: Sequence[UnresolvedDimensionEntry],
    test_receipt: SingleTouchTestReceipt | None,
    fb_map: Mapping[str, FeedbackAblationMetrics],
) -> bool:
    hash_ok = (
        isinstance(gov.benchmark_source_hash, str) and isinstance(gov.expected_benchmark_source_hash, str)
        and bool(gov.benchmark_source_hash.strip()) and gov.benchmark_source_hash == gov.expected_benchmark_source_hash
    )
    blocked_ok = bool(gov.eval_only_blocked_models) and all(isinstance(m, str) and bool(m.strip()) for m in gov.eval_only_blocked_models)
    test_fb_ok = _valid_test_feedback(_get_split(fb_map, "test")) or (
        _valid_subsplit(_get_split(fb_map, "Zero_shot_c")) and _valid_subsplit(_get_split(fb_map, "Unseen_p"))
    )
    receipt_ok = eval_mode != "single_touch_test" or (
        test_receipt is not None and test_receipt.confirmation_locked_touched is False
        and isinstance(test_receipt.receipt_sha256, str) and bool(test_receipt.receipt_sha256.strip()) and test_fb_ok
    )
    return all((
        gov.d037_confirmation_locked_touched is False, gov.gse245324_local_touched is False,
        _is_int_ge(gov.d037_excluded_gene_count, 0), gov.allow_training_on_eval_only_outputs is False,
        blocked_ok, gov.include_nuisance_at_eval is False,
        _is_int_eq(gov.k562_treated_rows_in_fit, 0), _is_int_eq(gov.val_rows_in_fit, 0),
        gov.schubert_zero_shot_only is True, hash_ok, _check_unresolved_disclosures(unresolved), receipt_ok,
    ))


def evaluate_gate_gs4(
    *,
    eval_mode: Literal["val_only", "single_touch_test"],
    stiff_solver_audit: StiffSolverAuditReport,
    feedback_metrics_by_split: Mapping[str, FeedbackAblationMetrics],
    feedback_swap_audit: FeedbackSwapAuditReport,
    trajectory_metrics: Mapping[str, TrajectoryEvalMetrics],
    population_metrics: SingleCellEvalMetrics,
    governance_audit: Stage4BGovernanceAudit,
    test_receipt: SingleTouchTestReceipt | None = None,
    cfg: GateGS4Config | None = None,
    notes: Sequence[str] = (),
) -> GateGS4Report:
    """Compute `R03`-honest `Gate G-S4` verdict across all 5 sub-gates (`G-S4.1`..`G-S4.5`) without relaxing thresholds."""
    if eval_mode not in _VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {sorted(_VALID_EVAL_MODES)}, got {eval_mode!r}")

    eff = cfg if cfg is not None else GateGS4Config()
    unresolved = build_stage4b_unresolved_dimensions(
        feedback_metrics_by_split=feedback_metrics_by_split,
        trajectory_metrics=trajectory_metrics,
        population_metrics=population_metrics,
    )
    subgate_statuses: dict[str, GateStatus] = {
        "G-S4.1": "PASS" if _check_gs4_1(stiff_solver_audit, eff) else "FAIL",
        "G-S4.2": "PASS" if _check_gs4_2(eval_mode, feedback_metrics_by_split, feedback_swap_audit, governance_audit, eff) else "FAIL",
        "G-S4.3": "PASS" if _check_gs4_3(trajectory_metrics, eff) else "FAIL",
        "G-S4.4": "PASS" if _check_gs4_4(population_metrics, eff) else "FAIL",
        "G-S4.5": "PASS" if _check_gs4_5(eval_mode, governance_audit, unresolved, test_receipt, feedback_metrics_by_split) else "FAIL",
    }
    overall_status: GateStatus = "PASS" if all(s == "PASS" for s in subgate_statuses.values()) else "FAIL"
    return GateGS4Report(
        schema_version=GATE_GS4_SCHEMA_VERSION, eval_mode=eval_mode, overall_status=overall_status,
        subgate_statuses=subgate_statuses, stiff_solver_audit=stiff_solver_audit,
        feedback_metrics_by_split=dict(feedback_metrics_by_split), feedback_swap_audit=feedback_swap_audit,
        trajectory_metrics=dict(trajectory_metrics), population_metrics=population_metrics,
        governance_audit=governance_audit, unresolved_dimensions=unresolved,
        test_receipt=test_receipt, notes=tuple(str(n) for n in notes),
    )


def _to_json_clean(obj: object) -> object:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return [_to_json_clean(item) for item in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_json_clean(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k): _to_json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_clean(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted((_to_json_clean(v) for v in obj), key=str)
    raise TypeError(f"Unsupported type for Gate G-S4 JSON serialization: {type(obj).__name__}")


def gate_gs4_report_to_dict(report: GateGS4Report) -> dict[str, object]:
    """Serialize `GateGS4Report` to a JSON-compatible dictionary."""
    converted = _to_json_clean(report)
    if not isinstance(converted, dict):
        raise TypeError(f"Expected dict from GateGS4Report serialization, got {type(converted).__name__}")
    return converted


def write_single_touch_gs4_report(report: GateGS4Report, output_path: str | Path) -> Path:
    """Atomically write `GateGS4Report` JSON; raises `Stage4BSingleTouchGuardError` if `single_touch_test` file exists."""
    out = Path(output_path)
    if report.eval_mode == "single_touch_test" and out.exists():
        raise Stage4BSingleTouchGuardError(
            f"Stage4BSingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S4 report at {out}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(gate_gs4_report_to_dict(report), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=f".{out.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        if report.eval_mode == "single_touch_test":
            try:
                os.link(tmp_path, out)
            except FileExistsError as exc:
                raise Stage4BSingleTouchGuardError(
                    f"Stage4BSingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S4 report at {out}"
                ) from exc
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out
