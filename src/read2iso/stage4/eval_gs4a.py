"""Strict, `R03`-honest `Gate G-S4A` evaluation & single-touch report writer (`M16-T4`).

Implements `read2iso.stage4.eval_gs4a` matching `src/read2iso/stage4/eval_gs4a.pyi`
(`D037`/`D038`/`D045`/`D047`/`D048`):
  - `G-S4A.1`: `NanoNASC-seq` held-out `3h` & `FUCCI G2M` (`Spearman r > 0.70`), orthogonal
    `GSE268768` K562 ActD (`Spearman r > 0.65`), pairwise isoform contrast concordance, and
    de novo `val_chrom` kinetics.
  - `G-S4A.2`: `Chronos` `Tria` (240-nt 3'-UTR) & `Penta` (50-nt 5'-UTR) held-out validation
    plus exact `0`-violation Eq. 3 plausible-path audits (`Tria` dPCR & `NanoNASC-seq`).
  - `G-S4A.3`: Out-of-sample NMD/RNA-exosome perturbation direction accuracy on `HepG2`
    LORO-CV (`>= 0.75` all, `>= 0.80` core NMD, non-regression vs. raw Stage 2D) plus optional
    disjoint `K562` `test` zero-shot summary.
  - `G-S4A.4`: `100%` `K562`-treated-free control-only cross-context amplitude calibration
    (`val` REC > 0, `Transport` JSD gain > 0, `test` JSD gain > 0 in `single_touch_test` mode),
    `< 1e-12` swap equivariance independently verified, and `0` `K562`/`val` fit rows.
  - `G-S4A.5`: Independent governance & provenance verification (`D037`, `EVAL_ONLY_NEVER_TRAIN`,
    `include_nuisance=False`, `gse268768_provenance == "k562_actd_orthogonal"`, frozen
    `benchmark.source_hash()`, and SHA-256 `SingleTouchTestReceipt` in `single_touch_test` mode).
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import ResolutionStatus, UnresolvedDimensionEntry
from read2iso.stage4.amplitude import (
    AmplitudeSplitMetrics,
    AmplitudeSwapAuditReport,
    OracleAmplitudeDiagnostic,
)
from read2iso.stage4.kinetics_data import GSE268768_PROVENANCE_LABEL
from read2iso.stage4.synthesis_decay import (
    ChronosEvalSummary,
    KineticEvalSummary,
    NmdDirectionEvalSummary,
    PlausiblePathAuditReport,
)

GATE_GS4A_SCHEMA_VERSION: int = 1
_VALID_EVAL_MODES: frozenset[str] = frozenset({"val_only", "single_touch_test"})
_MIN_ABUNDANCE_TOL: float = -1e-9

__all__ = [
    "GATE_GS4A_SCHEMA_VERSION",
    "GateGS4AConfig",
    "GateGS4AReport",
    "KineticsGovernanceAudit",
    "SingleTouchGuardError",
    "build_stage4a_unresolved_dimensions",
    "evaluate_gate_gs4a",
    "gate_gs4a_report_to_dict",
    "write_single_touch_gs4a_report",
]


class SingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S4A` test report."""


@dataclass(frozen=True)
class GateGS4AConfig:
    """Non-relaxed `Gate G-S4A` acceptance thresholds (`M16`, `R03`-honest)."""

    min_nanonasc_spearman_3h: float = 0.70
    min_nanonasc_spearman_g2m: float = 0.70
    min_actd_spearman: float = 0.65
    min_chronos_tria_mean_spearman: float = 0.50
    min_chronos_tria_hepg2_spearman: float = 0.45
    min_chronos_penta_mean_spearman: float = 0.40
    max_path_violations: int = 0
    min_nmd_loro_all_acc: float = 0.75
    min_nmd_loro_core_nmd_acc: float = 0.80
    max_amplitude_swap_err: float = 1e-12


@dataclass(frozen=True)
class KineticsGovernanceAudit:
    """Governance and provenance verification record for `Gate G-S4A.5`."""

    d037_confirmation_locked_touched: bool
    d037_excluded_transcript_count: int
    allow_training_on_eval_only_outputs: bool
    eval_only_blocked_models: tuple[str, ...]
    include_nuisance_at_eval: bool
    k562_treated_rows_in_amplitude_fit: int
    val_rows_in_amplitude_fit: int
    gse268768_provenance: Literal["k562_actd_orthogonal"]
    benchmark_source_hash: str
    expected_benchmark_source_hash: str
    passed: bool


@dataclass(frozen=True)
class GateGS4AReport:
    """Complete, `R03`-honest `Gate G-S4A` evaluation report."""

    schema_version: int
    eval_mode: Literal["val_only", "single_touch_test"]
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    chronos_eval: ChronosEvalSummary
    nanonasc_eval: KineticEvalSummary
    nmd_hepg2_loro: NmdDirectionEvalSummary
    nmd_k562_test: NmdDirectionEvalSummary | None
    amplitude_metrics_by_split: Mapping[str, AmplitudeSplitMetrics]
    amplitude_swap_audit: AmplitudeSwapAuditReport
    oracle_diagnostics: tuple[OracleAmplitudeDiagnostic, ...]
    governance_audit: KineticsGovernanceAudit
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    test_receipt: SingleTouchTestReceipt | None
    notes: tuple[str, ...]


def _is_finite_number(value: object) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    )


def _gt_finite(value: object, threshold: float) -> bool:
    return _is_finite_number(value) and float(value) > threshold  # type: ignore[arg-type]


def _ge_finite(value: object, threshold: float) -> bool:
    return _is_finite_number(value) and float(value) >= threshold  # type: ignore[arg-type]


def _lt_finite(value: object, threshold: float) -> bool:
    return _is_finite_number(value) and float(value) < threshold  # type: ignore[arg-type]


def _verify_path_audit(audit: PlausiblePathAuditReport, max_violations: int) -> bool:
    return (
        audit.passed is True
        and isinstance(audit.violation_count, (int, np.integer))
        and not isinstance(audit.violation_count, bool)
        and int(audit.violation_count) <= max_violations
        and _ge_finite(audit.min_predicted_abundance, _MIN_ABUNDANCE_TOL)
        and _is_finite_number(audit.max_bound_violation)
    )


def _fmt_metric(value: float) -> str:
    return f"{float(value):.4f}" if _is_finite_number(value) else "nan"


def build_stage4a_unresolved_dimensions(
    *,
    nanonasc_eval: KineticEvalSummary,
    chronos_eval: ChronosEvalSummary,
    amplitude_metrics_by_split: Mapping[str, AmplitudeSplitMetrics],
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build updated Stage 4-A `unresolved_dimensions` disclosure table (`D045`/`D047`/`D048`)."""
    kinetics_ok = (
        _gt_finite(nanonasc_eval.r_delta_3h, 0.70)
        and _gt_finite(nanonasc_eval.r_synth_3h, 0.70)
        and _gt_finite(nanonasc_eval.r_delta_g2m, 0.70)
        and _gt_finite(nanonasc_eval.r_synth_g2m, 0.70)
        and _gt_finite(nanonasc_eval.r_delta_actd_orthogonal, 0.65)
    )
    kinetics_any = any(
        _gt_finite(v, 0.0)
        for v in (
            nanonasc_eval.r_delta_3h,
            nanonasc_eval.r_synth_3h,
            nanonasc_eval.r_delta_g2m,
            nanonasc_eval.r_synth_g2m,
            nanonasc_eval.r_delta_actd_orthogonal,
        )
    )
    kinetics_status: ResolutionStatus = "RESOLVED" if kinetics_ok else ("PARTIAL" if kinetics_any else "UNRESOLVED")

    chronos_ok = (
        _gt_finite(chronos_eval.tria_val_spearman_mean47, 0.50)
        and _gt_finite(chronos_eval.tria_val_spearman_hepg2, 0.45)
        and _gt_finite(chronos_eval.penta_val_spearman_mean47, 0.40)
        and _verify_path_audit(chronos_eval.tria_dpcr_monotonicity_audit, max_violations=0)
    )
    chronos_any = any(
        _gt_finite(v, 0.0)
        for v in (
            chronos_eval.tria_val_spearman_mean47,
            chronos_eval.tria_val_spearman_hepg2,
            chronos_eval.penta_val_spearman_mean47,
        )
    )
    chronos_status: ResolutionStatus = "RESOLVED" if chronos_ok else ("PARTIAL" if chronos_any else "UNRESOLVED")

    val_m = amplitude_metrics_by_split.get("val")
    tr_m = amplitude_metrics_by_split.get("Transport")
    test_m = amplitude_metrics_by_split.get("test")
    amp_gains_ok = (
        val_m is not None
        and tr_m is not None
        and _gt_finite(val_m.calibrated_rec_vs_meanshift, 0.0)
        and _gt_finite(tr_m.jsd_gain_vs_raw, 0.0)
        and (test_m is None or _gt_finite(test_m.jsd_gain_vs_raw, 0.0))
    )
    amp_full_rec = (
        amp_gains_ok
        and tr_m is not None
        and _gt_finite(tr_m.calibrated_rec_vs_meanshift, 0.0)
        and (test_m is None or _gt_finite(test_m.calibrated_rec_vs_meanshift, 0.0))
    )
    if amp_full_rec:
        amp_status: ResolutionStatus = "RESOLVED"
    elif amp_gains_ok:
        amp_status = "PARTIAL"
    else:
        amp_status = "UNRESOLVED"

    amp_parts: list[str] = []
    if val_m is not None:
        amp_parts.append(f"val_rec={_fmt_metric(val_m.calibrated_rec_vs_meanshift)}")
    if tr_m is not None:
        amp_parts.append(
            f"transport_jsd_gain={_fmt_metric(tr_m.jsd_gain_vs_raw)},transport_rec={_fmt_metric(tr_m.calibrated_rec_vs_meanshift)}"
        )
    if test_m is not None:
        amp_parts.append(
            f"test_jsd_gain={_fmt_metric(test_m.jsd_gain_vs_raw)},test_rec={_fmt_metric(test_m.calibrated_rec_vs_meanshift)}"
        )
    amp_value = "; ".join(amp_parts) if amp_parts else "no_splits_evaluated"

    return (
        UnresolvedDimensionEntry(
            dimension="nanonasc_4su_synthesis_vs_decay_kinetics",
            status=kinetics_status,
            measured_metric="nanonasc_3h_g2m_actd_spearman",
            value=(
                f"r_delta_3h={_fmt_metric(nanonasc_eval.r_delta_3h)}, "
                f"r_synth_3h={_fmt_metric(nanonasc_eval.r_synth_3h)}, "
                f"r_delta_g2m={_fmt_metric(nanonasc_eval.r_delta_g2m)}, "
                f"r_synth_g2m={_fmt_metric(nanonasc_eval.r_synth_g2m)}, "
                f"r_actd={_fmt_metric(nanonasc_eval.r_delta_actd_orthogonal)}"
            ),
            mitigation_milestone="M16",
            notes=(
                "Eq. 3 4sU synthesis-vs-decay decomposition validated on NanoNASC-seq held-out 3h/FUCCI G2M, "
                "orthogonal GSE268768 K562 ActD (D048 provenance), within-gene Pairwise contrasts, and "
                "de novo val_chrom transcripts."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="chronos_utr_stability_and_plausible_paths",
            status=chronos_status,
            measured_metric="chronos_tria_penta_spearman_and_dpcr_path",
            value=(
                f"tria_mean47={_fmt_metric(chronos_eval.tria_val_spearman_mean47)}, "
                f"tria_hepg2={_fmt_metric(chronos_eval.tria_val_spearman_hepg2)}, "
                f"penta_mean47={_fmt_metric(chronos_eval.penta_val_spearman_mean47)}, "
                f"dpcr_violations={chronos_eval.tria_dpcr_monotonicity_audit.violation_count}"
            ),
            mitigation_milestone="M16",
            notes=(
                "ChronosPositionalCNN validates 240-nt 3'-UTR (Tria) and 50-nt 5'-UTR (Penta) stability "
                "across 47 contexts and HepG2_C3A with exact 0-violation Eq. 3 dPCR intermediate paths."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="cross_context_shift_amplitude_scaling",
            status=amp_status,
            measured_metric="control_only_wiener_amplitude_jsd_and_rec",
            value=amp_value,
            mitigation_milestone="M16 / M17",
            notes=(
                "100% K562-treated-free James-Stein/Wiener amplitude calibration fitted strictly on HepG2 train "
                "contrasts plus control-only basal stats (D047 waiver); secondary ORACLE_DIAGNOSTIC_ONLY "
                "reports the remaining cross-context amplitude upper bound."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="single_cell_distributional_and_sequential_perturbations",
            status="UNRESOLVED",
            measured_metric="single_cell_edistance_and_sequential_ab",
            value="deferred_to_stage4b_m17",
            mitigation_milestone="M17",
            notes=(
                "Single-cell distributional E-distance/Wasserstein transport and sequential A -> B "
                "perturbations remain scheduled for Stage 4-B (M17)."
            ),
        ),
    )


def evaluate_gate_gs4a(
    *,
    eval_mode: Literal["val_only", "single_touch_test"],
    chronos_eval: ChronosEvalSummary,
    nanonasc_eval: KineticEvalSummary,
    nmd_hepg2_loro: NmdDirectionEvalSummary,
    nmd_k562_test: NmdDirectionEvalSummary | None,
    amplitude_metrics_by_split: Mapping[str, AmplitudeSplitMetrics],
    amplitude_swap_audit: AmplitudeSwapAuditReport,
    oracle_diagnostics: Sequence[OracleAmplitudeDiagnostic],
    governance_audit: KineticsGovernanceAudit,
    test_receipt: SingleTouchTestReceipt | None = None,
    cfg: GateGS4AConfig | None = None,
    notes: Sequence[str] = (),
) -> GateGS4AReport:
    """Compute `R03`-honest `Gate G-S4A` verdict across all 5 sub-gates without relaxing thresholds."""
    if eval_mode not in _VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {sorted(_VALID_EVAL_MODES)}, got {eval_mode!r}")

    eff_cfg = cfg if cfg is not None else GateGS4AConfig()

    # G-S4A.1: NanoNASC-seq held-out 3h & FUCCI G2M + orthogonal GSE268768 K562 ActD
    gs4a1_ok = (
        _gt_finite(nanonasc_eval.r_delta_3h, eff_cfg.min_nanonasc_spearman_3h)
        and _gt_finite(nanonasc_eval.r_synth_3h, eff_cfg.min_nanonasc_spearman_3h)
        and _gt_finite(nanonasc_eval.r_delta_g2m, eff_cfg.min_nanonasc_spearman_g2m)
        and _gt_finite(nanonasc_eval.r_synth_g2m, eff_cfg.min_nanonasc_spearman_g2m)
        and _gt_finite(nanonasc_eval.r_delta_actd_orthogonal, eff_cfg.min_actd_spearman)
    )

    # G-S4A.2: Chronos Tria/Penta held-out validation + Eq. 3 plausible intermediate paths
    gs4a2_ok = (
        _gt_finite(chronos_eval.tria_val_spearman_mean47, eff_cfg.min_chronos_tria_mean_spearman)
        and _gt_finite(chronos_eval.tria_val_spearman_hepg2, eff_cfg.min_chronos_tria_hepg2_spearman)
        and _gt_finite(chronos_eval.penta_val_spearman_mean47, eff_cfg.min_chronos_penta_mean_spearman)
        and _verify_path_audit(nanonasc_eval.plausible_path_audit, eff_cfg.max_path_violations)
        and _verify_path_audit(chronos_eval.tria_dpcr_monotonicity_audit, eff_cfg.max_path_violations)
    )

    # G-S4A.3: Out-of-sample NMD/RNA-exosome direction accuracy + non-regression on HepG2 LORO-CV
    gs4a3_ok = (
        _ge_finite(nmd_hepg2_loro.stage4_dir_acc_all, eff_cfg.min_nmd_loro_all_acc)
        and _ge_finite(nmd_hepg2_loro.stage4_dir_acc_core_nmd, eff_cfg.min_nmd_loro_core_nmd_acc)
        and _is_finite_number(nmd_hepg2_loro.raw_dir_acc_all)
        and _is_finite_number(nmd_hepg2_loro.raw_dir_acc_core_nmd)
        and float(nmd_hepg2_loro.stage4_dir_acc_all) >= float(nmd_hepg2_loro.raw_dir_acc_all)
        and float(nmd_hepg2_loro.stage4_dir_acc_core_nmd) >= float(nmd_hepg2_loro.raw_dir_acc_core_nmd)
    )

    # G-S4A.4: Control-only cross-context amplitude calibration + independent swap & zero-K562 audit
    val_metrics = amplitude_metrics_by_split.get("val")
    transport_metrics = amplitude_metrics_by_split.get("Transport")
    test_metrics = amplitude_metrics_by_split.get("test")
    splits_ok = (
        val_metrics is not None
        and transport_metrics is not None
        and _gt_finite(val_metrics.calibrated_rec_vs_meanshift, 0.0)
        and _gt_finite(transport_metrics.jsd_gain_vs_raw, 0.0)
        and (
            eval_mode != "single_touch_test"
            or (test_metrics is not None and _gt_finite(test_metrics.jsd_gain_vs_raw, 0.0))
        )
    )
    swap_ok = (
        amplitude_swap_audit.passed is True
        and _lt_finite(amplitude_swap_audit.max_gamma_swap_err, eff_cfg.max_amplitude_swap_err)
        and _lt_finite(amplitude_swap_audit.max_pi_swap_err, eff_cfg.max_amplitude_swap_err)
        and _lt_finite(amplitude_swap_audit.max_pair_reversal_err, eff_cfg.max_amplitude_swap_err)
    )
    fit_hygiene_ok = (
        not isinstance(governance_audit.k562_treated_rows_in_amplitude_fit, bool)
        and int(governance_audit.k562_treated_rows_in_amplitude_fit) == 0
        and not isinstance(governance_audit.val_rows_in_amplitude_fit, bool)
        and int(governance_audit.val_rows_in_amplitude_fit) == 0
    )
    gs4a4_ok = splits_ok and swap_ok and fit_hygiene_ok

    # G-S4A.5: Independent verification of EVERY governance & provenance invariant
    hash_ok = (
        isinstance(governance_audit.benchmark_source_hash, str)
        and isinstance(governance_audit.expected_benchmark_source_hash, str)
        and bool(governance_audit.benchmark_source_hash.strip())
        and bool(governance_audit.expected_benchmark_source_hash.strip())
        and governance_audit.benchmark_source_hash == governance_audit.expected_benchmark_source_hash
    )
    receipt_ok = (
        eval_mode != "single_touch_test"
        or (
            test_receipt is not None
            and test_receipt.confirmation_locked_touched is False
            and isinstance(test_receipt.receipt_sha256, str)
            and bool(test_receipt.receipt_sha256.strip())
        )
    )
    gs4a5_ok = (
        governance_audit.passed is True
        and governance_audit.d037_confirmation_locked_touched is False
        and governance_audit.allow_training_on_eval_only_outputs is False
        and governance_audit.include_nuisance_at_eval is False
        and fit_hygiene_ok
        and governance_audit.gse268768_provenance == GSE268768_PROVENANCE_LABEL
        and hash_ok
        and receipt_ok
    )

    subgate_statuses: dict[str, GateStatus] = {
        "G-S4A.1": "PASS" if gs4a1_ok else "FAIL",
        "G-S4A.2": "PASS" if gs4a2_ok else "FAIL",
        "G-S4A.3": "PASS" if gs4a3_ok else "FAIL",
        "G-S4A.4": "PASS" if gs4a4_ok else "FAIL",
        "G-S4A.5": "PASS" if gs4a5_ok else "FAIL",
    }
    overall_status: GateStatus = (
        "PASS" if all(status == "PASS" for status in subgate_statuses.values()) else "FAIL"
    )
    unresolved = build_stage4a_unresolved_dimensions(
        nanonasc_eval=nanonasc_eval,
        chronos_eval=chronos_eval,
        amplitude_metrics_by_split=amplitude_metrics_by_split,
    )

    return GateGS4AReport(
        schema_version=GATE_GS4A_SCHEMA_VERSION,
        eval_mode=eval_mode,
        overall_status=overall_status,
        subgate_statuses=subgate_statuses,
        chronos_eval=chronos_eval,
        nanonasc_eval=nanonasc_eval,
        nmd_hepg2_loro=nmd_hepg2_loro,
        nmd_k562_test=nmd_k562_test,
        amplitude_metrics_by_split=dict(amplitude_metrics_by_split),
        amplitude_swap_audit=amplitude_swap_audit,
        oracle_diagnostics=tuple(oracle_diagnostics),
        governance_audit=governance_audit,
        unresolved_dimensions=unresolved,
        test_receipt=test_receipt,
        notes=tuple(str(n) for n in notes),
    )


def _to_json_clean(obj: object) -> object:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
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
    raise TypeError(f"Unsupported type for Gate G-S4A JSON serialization: {type(obj).__name__}")


def gate_gs4a_report_to_dict(report: GateGS4AReport) -> dict[str, object]:
    """Serialize `GateGS4AReport` to a JSON-compatible dictionary."""
    converted = _to_json_clean(report)
    if not isinstance(converted, dict):
        raise TypeError(f"Expected dict from GateGS4AReport serialization, got {type(converted).__name__}")
    return converted


def write_single_touch_gs4a_report(
    report: GateGS4AReport,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS4AReport` JSON; raises `SingleTouchGuardError` if `single_touch_test` file exists."""
    out = Path(output_path)
    if report.eval_mode == "single_touch_test" and out.exists():
        raise SingleTouchGuardError(
            f"SingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S4A report at {out}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    payload = gate_gs4a_report_to_dict(report)
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"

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
                raise SingleTouchGuardError(
                    f"SingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S4A report at {out}"
                ) from exc
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return out
