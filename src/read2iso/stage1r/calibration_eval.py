"""Gate `G-S1R` calibration, Phase-2 EM, switch/J recovery, and identifiability evaluation (`M12-T2`, `D038`).

Implements the hard falsification Gate `G-S1R` evaluation suite over multi-platform
long-read cohorts (`LongBench`, `Schubert et al. 2026`, `Longcell`, `Xu et al. 2026`,
`CRISPore-seq`, `NanoNASC-seq`, `GSE245324`):
  1. Training-only `PlatformCaptureCalibrator` fit + held-out/OOD cross-platform MAE `< 0.02`.
  2. Zero Phase-2 EM collapses (`monotone_violations == 0`, `KKT <= 1e-10`).
  3. `> 0.90` isoform-switch & pairwise `J` recovery on identifiable spike-in & isogenic controls.
  4. `100%` honest flagging of `dim(ker G) > 0` / high-`kappa_design` genes + real `IsoMatchIndex` harmonization.
  5. `0` split-leakage violations.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, get_args

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.observation_v2 import (
    CaptureCalibrationConfig,
    PlatformCaptureCalibrator,
    PlatformType,
    RegularizedEMConfig,
    RegularizedEMResult,
    fit_regularized_phase2_em,
)
from read2iso.stage1r.tokenizer_v2 import (
    CatalogTranscriptEntry,
    DesignIdentifiabilityReport,
    IsoMatchIndex,
    compute_design_identifiability,
    harmonize_catalogs,
)

GATE_GS1R_SCHEMA_VERSION = "1.0.0"

_VALID_PLATFORMS: frozenset[str] = frozenset(get_args(PlatformType))
_CRITERION_KEYS: tuple[str, ...] = (
    "C1_cross_platform_mae",
    "C2_zero_em_collapse",
    "C3_switch_and_j_recovery",
    "C4_identifiability_and_isomatch",
    "C5_zero_leakage",
)

__all__ = [
    "GATE_GS1R_SCHEMA_VERSION",
    "CrossPlatformPairResult",
    "EMAuditSummary",
    "GateGS1RReport",
    "GateGS1RThresholds",
    "IdentifiabilityAuditSummary",
    "SwitchRecoverySummary",
    "assemble_gate_gs1r_report",
    "audit_identifiability_and_isomatch",
    "audit_phase2_em_records",
    "evaluate_cross_platform_pair",
    "evaluate_switch_and_j_recovery",
    "fit_training_only_calibrators",
    "load_gate_gs1r_report",
    "save_gate_gs1r_report",
]


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {value!r}")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None, max_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    iv = int(value)
    if min_value is not None and iv < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {iv}")
    if max_value is not None and iv > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {iv}")
    return iv


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be a real number, got {value!r}")
    fv = float(value)
    if not math.isfinite(fv):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None:
        if min_exclusive and fv <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {fv}")
        if not min_exclusive and fv < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {fv}")
    if max_value is not None:
        if max_exclusive and fv >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {fv}")
        if not max_exclusive and fv > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {fv}")
    return fv


def _require_platform(value: object, name: str) -> PlatformType:
    if not isinstance(value, str) or value not in _VALID_PLATFORMS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_PLATFORMS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _validate_1d_float_array(arr: object, name: str, expected_len: int | None = None) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.dtype == np.bool_ or raw.ndim != 1:
        raise ValueError(f"{name} must be a 1-D numeric array, got shape {raw.shape} ({raw.dtype})")
    out = np.asarray(raw, dtype=np.float64)
    if expected_len is not None and out.shape[0] != expected_len:
        raise ValueError(f"{name} length ({out.shape[0]}) must match expected length ({expected_len})")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} must contain only finite values")
    return out


def _validate_gene_length_gc(lengths: object, gc: object, gene_id: str, k: int) -> tuple[np.ndarray, np.ndarray]:
    arr_len = _validate_1d_float_array(lengths, f"gene_lengths[{gene_id!r}]", expected_len=k)
    arr_gc = _validate_1d_float_array(gc, f"gene_gc[{gene_id!r}]", expected_len=k)
    if np.any(arr_len <= 0.0):
        raise ValueError(f"gene_lengths[{gene_id!r}] must be strictly positive")
    if np.any((arr_gc < 0.0) | (arr_gc > 1.0)):
        raise ValueError(f"gene_gc[{gene_id!r}] must lie within [0.0, 1.0]")
    return arr_len, arr_gc


def _pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2:
        return 1.0 if bool(np.allclose(x, y)) else 0.0
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    nx = float(np.linalg.norm(xc))
    ny = float(np.linalg.norm(yc))
    if nx == 0.0 or ny == 0.0:
        return 1.0 if bool(np.allclose(x, y)) else 0.0
    r = float(np.dot(xc, yc) / (nx * ny))
    return float(np.clip(r, -1.0, 1.0))


@dataclass(frozen=True)
class GateGS1RThresholds:
    """Hard falsification thresholds defining Gate `G-S1R` (`M12`, `D038`)."""

    max_cross_platform_mae: float = 0.02
    max_em_collapses: int = 0
    max_monotone_violations: int = 0
    max_kkt_residual: float = 1e-10
    min_switch_j_recovery: float = 0.90
    require_100pct_identifiability_flagging: bool = True
    max_leakage_violations: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_cross_platform_mae",
            _require_float(self.max_cross_platform_mae, "max_cross_platform_mae", min_value=0.0, min_exclusive=True),
        )
        object.__setattr__(self, "max_em_collapses", _require_int(self.max_em_collapses, "max_em_collapses", min_value=0))
        object.__setattr__(
            self,
            "max_monotone_violations",
            _require_int(self.max_monotone_violations, "max_monotone_violations", min_value=0),
        )
        object.__setattr__(
            self,
            "max_kkt_residual",
            _require_float(self.max_kkt_residual, "max_kkt_residual", min_value=0.0, min_exclusive=True),
        )
        object.__setattr__(
            self,
            "min_switch_j_recovery",
            _require_float(self.min_switch_j_recovery, "min_switch_j_recovery", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "require_100pct_identifiability_flagging",
            _require_bool(self.require_100pct_identifiability_flagging, "require_100pct_identifiability_flagging"),
        )
        object.__setattr__(
            self,
            "max_leakage_violations",
            _require_int(self.max_leakage_violations, "max_leakage_violations", min_value=0),
        )


@dataclass(frozen=True)
class CrossPlatformPairResult:
    """Cross-platform isoform abundance agreement before and after `PlatformCaptureCalibrator`."""

    split_name: str
    platform_a: PlatformType
    platform_b: PlatformType
    n_genes: int
    n_isoforms_evaluated: int
    raw_mae: float
    calibrated_mae: float
    raw_pearson_r: float
    calibrated_pearson_r: float
    passed: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "split_name", _require_non_empty_str(self.split_name, "split_name"))
        object.__setattr__(self, "platform_a", _require_platform(self.platform_a, "platform_a"))
        object.__setattr__(self, "platform_b", _require_platform(self.platform_b, "platform_b"))
        object.__setattr__(self, "n_genes", _require_int(self.n_genes, "n_genes", min_value=0))
        object.__setattr__(
            self, "n_isoforms_evaluated", _require_int(self.n_isoforms_evaluated, "n_isoforms_evaluated", min_value=0)
        )
        object.__setattr__(self, "raw_mae", _require_float(self.raw_mae, "raw_mae", min_value=0.0))
        object.__setattr__(self, "calibrated_mae", _require_float(self.calibrated_mae, "calibrated_mae", min_value=0.0))
        object.__setattr__(
            self, "raw_pearson_r", _require_float(self.raw_pearson_r, "raw_pearson_r", min_value=-1.0, max_value=1.0)
        )
        object.__setattr__(
            self,
            "calibrated_pearson_r",
            _require_float(self.calibrated_pearson_r, "calibrated_pearson_r", min_value=-1.0, max_value=1.0),
        )
        object.__setattr__(self, "passed", _require_bool(self.passed, "passed"))


@dataclass(frozen=True)
class EMAuditSummary:
    """Aggregate Phase-2 regularized EM health metrics across real gene-sample `ReadLikelihoods`."""

    n_gene_samples: int
    n_converged: int
    total_collapses: int
    total_monotone_violations: int
    max_kkt_residual: float
    passed: bool

    def __post_init__(self) -> None:
        n_gs = _require_int(self.n_gene_samples, "n_gene_samples", min_value=0)
        n_conv = _require_int(self.n_converged, "n_converged", min_value=0, max_value=n_gs)
        object.__setattr__(self, "n_gene_samples", n_gs)
        object.__setattr__(self, "n_converged", n_conv)
        object.__setattr__(self, "total_collapses", _require_int(self.total_collapses, "total_collapses", min_value=0))
        object.__setattr__(
            self,
            "total_monotone_violations",
            _require_int(self.total_monotone_violations, "total_monotone_violations", min_value=0),
        )
        object.__setattr__(self, "max_kkt_residual", _require_float(self.max_kkt_residual, "max_kkt_residual", min_value=0.0))
        object.__setattr__(self, "passed", _require_bool(self.passed, "passed"))


@dataclass(frozen=True)
class SwitchRecoverySummary:
    """Isoform-switch and pairwise `J` dominance/direction recovery on identifiable controls."""

    benchmark_name: str
    n_identifiable_controls: int
    n_unidentifiable_excluded: int
    isoform_switch_recovery: float
    pairwise_j_recovery: float
    combined_recovery: float
    passed: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "benchmark_name", _require_non_empty_str(self.benchmark_name, "benchmark_name"))
        object.__setattr__(
            self,
            "n_identifiable_controls",
            _require_int(self.n_identifiable_controls, "n_identifiable_controls", min_value=0),
        )
        object.__setattr__(
            self,
            "n_unidentifiable_excluded",
            _require_int(self.n_unidentifiable_excluded, "n_unidentifiable_excluded", min_value=0),
        )
        object.__setattr__(
            self,
            "isoform_switch_recovery",
            _require_float(self.isoform_switch_recovery, "isoform_switch_recovery", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "pairwise_j_recovery",
            _require_float(self.pairwise_j_recovery, "pairwise_j_recovery", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(
            self,
            "combined_recovery",
            _require_float(self.combined_recovery, "combined_recovery", min_value=0.0, max_value=1.0),
        )
        object.__setattr__(self, "passed", _require_bool(self.passed, "passed"))


@dataclass(frozen=True)
class IdentifiabilityAuditSummary:
    """Gene-level `ker G` / `kappa_design` flagging audit and multi-catalog `IsoMatchIndex` summary."""

    n_gene_samples: int
    n_identifiable: int
    n_conditionally_identifiable: int
    n_unidentifiable: int
    n_nullspace_positive: int
    n_high_kappa: int
    honest_flagging_rate: float
    isomatch_catalogs: tuple[str, ...]
    isomatch_total_transcripts: int
    isomatch_canonical_groups: int
    isomatch_multi_catalog_groups: int
    passed: bool

    def __post_init__(self) -> None:
        n_gs = _require_int(self.n_gene_samples, "n_gene_samples", min_value=0)
        n_id = _require_int(self.n_identifiable, "n_identifiable", min_value=0)
        n_cond = _require_int(self.n_conditionally_identifiable, "n_conditionally_identifiable", min_value=0)
        n_unid = _require_int(self.n_unidentifiable, "n_unidentifiable", min_value=0)
        if n_id + n_cond + n_unid != n_gs:
            raise ValueError(
                f"status counts ({n_id} + {n_cond} + {n_unid}) must equal n_gene_samples ({n_gs})"
            )
        n_null = _require_int(self.n_nullspace_positive, "n_nullspace_positive", min_value=0, max_value=n_gs)
        n_high = _require_int(self.n_high_kappa, "n_high_kappa", min_value=0, max_value=n_gs)
        rate = _require_float(self.honest_flagging_rate, "honest_flagging_rate", min_value=0.0, max_value=1.0)
        catalogs = tuple(_require_non_empty_str(c, "isomatch_catalogs item") for c in self.isomatch_catalogs)
        total_tx = _require_int(self.isomatch_total_transcripts, "isomatch_total_transcripts", min_value=0)
        canon_groups = _require_int(self.isomatch_canonical_groups, "isomatch_canonical_groups", min_value=0)
        multi_groups = _require_int(
            self.isomatch_multi_catalog_groups, "isomatch_multi_catalog_groups", min_value=0, max_value=canon_groups
        )
        object.__setattr__(self, "n_gene_samples", n_gs)
        object.__setattr__(self, "n_identifiable", n_id)
        object.__setattr__(self, "n_conditionally_identifiable", n_cond)
        object.__setattr__(self, "n_unidentifiable", n_unid)
        object.__setattr__(self, "n_nullspace_positive", n_null)
        object.__setattr__(self, "n_high_kappa", n_high)
        object.__setattr__(self, "honest_flagging_rate", rate)
        object.__setattr__(self, "isomatch_catalogs", catalogs)
        object.__setattr__(self, "isomatch_total_transcripts", total_tx)
        object.__setattr__(self, "isomatch_canonical_groups", canon_groups)
        object.__setattr__(self, "isomatch_multi_catalog_groups", multi_groups)
        object.__setattr__(self, "passed", _require_bool(self.passed, "passed"))


@dataclass(frozen=True)
class GateGS1RReport:
    """Complete falsification report for Gate `G-S1R` persisted to `reports/m12-gate-gs1r-report.json`."""

    schema_version: str
    thresholds: GateGS1RThresholds
    cross_platform_results: tuple[CrossPlatformPairResult, ...]
    em_audit: EMAuditSummary
    switch_recovery_results: tuple[SwitchRecoverySummary, ...]
    identifiability_audit: IdentifiabilityAuditSummary
    leakage_violations: int
    criterion_passed: Mapping[str, bool]
    overall_passed: bool
    notes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "schema_version", _require_non_empty_str(self.schema_version, "schema_version"))
        if not isinstance(self.thresholds, GateGS1RThresholds):
            raise ValueError("thresholds must be a GateGS1RThresholds instance")
        cp_results = tuple(self.cross_platform_results)
        for item in cp_results:
            if not isinstance(item, CrossPlatformPairResult):
                raise ValueError("cross_platform_results must contain CrossPlatformPairResult instances")
        if not isinstance(self.em_audit, EMAuditSummary):
            raise ValueError("em_audit must be an EMAuditSummary instance")
        sw_results = tuple(self.switch_recovery_results)
        for item in sw_results:
            if not isinstance(item, SwitchRecoverySummary):
                raise ValueError("switch_recovery_results must contain SwitchRecoverySummary instances")
        if not isinstance(self.identifiability_audit, IdentifiabilityAuditSummary):
            raise ValueError("identifiability_audit must be an IdentifiabilityAuditSummary instance")
        leakage = _require_int(self.leakage_violations, "leakage_violations", min_value=0)
        if not isinstance(self.criterion_passed, Mapping):
            raise ValueError("criterion_passed must be a Mapping[str, bool]")
        clean_criteria: dict[str, bool] = {}
        for k, v in self.criterion_passed.items():
            clean_criteria[_require_non_empty_str(k, "criterion_passed key")] = _require_bool(
                v, f"criterion_passed[{k!r}]"
            )
        overall = _require_bool(self.overall_passed, "overall_passed")
        clean_notes = tuple(_require_non_empty_str(n, "notes item") for n in self.notes)

        object.__setattr__(self, "cross_platform_results", cp_results)
        object.__setattr__(self, "switch_recovery_results", sw_results)
        object.__setattr__(self, "leakage_violations", leakage)
        object.__setattr__(self, "criterion_passed", MappingProxyType(clean_criteria))
        object.__setattr__(self, "overall_passed", overall)
        object.__setattr__(self, "notes", clean_notes)


def fit_training_only_calibrators(
    training_counts_by_platform: Mapping[PlatformType, np.ndarray],
    reference_abundances: np.ndarray,
    transcript_lengths: np.ndarray,
    transcript_gc: np.ndarray,
    *,
    config: CaptureCalibrationConfig | None = None,
    training_sample_ids: Sequence[str] | None = None,
    sample_split_roles: Mapping[str, SplitRole] | None = None,
) -> dict[PlatformType, PlatformCaptureCalibrator]:
    """Fit per-platform `PlatformCaptureCalibrator` models strictly on `train`-split controls.

    Raises:
        ValueError: Empty `training_counts_by_platform`, any sample in `training_sample_ids`
            whose role in `sample_split_roles` is not `"train"` (leakage guard), or invalid arrays.
    """
    if not training_counts_by_platform:
        raise ValueError("training_counts_by_platform must be non-empty")

    if (training_sample_ids is None) != (sample_split_roles is None):
        raise ValueError(
            "split-leakage guard: training_sample_ids and sample_split_roles must either "
            "both be provided or both be None"
        )

    if training_sample_ids is not None and sample_split_roles is not None:
        if len(training_sample_ids) == 0:
            raise ValueError("split-leakage guard: training_sample_ids must be non-empty when sample_split_roles is provided")
        for sid in training_sample_ids:
            _require_non_empty_str(sid, "training_sample_ids item")
            if sid not in sample_split_roles:
                raise ValueError(f"split-leakage guard: sample {sid!r} is missing from sample_split_roles")
            role = sample_split_roles[sid]
            if role != "train":
                raise ValueError(
                    f"split-leakage guard: sample {sid!r} has non-train role {role!r}; "
                    "calibrators may only be fitted on 'train' samples"
                )

    calibrators: dict[PlatformType, PlatformCaptureCalibrator] = {}
    for platform, observed_counts in training_counts_by_platform.items():
        plat = _require_platform(platform, "platform")
        calibrators[plat] = PlatformCaptureCalibrator.fit(
            platform=plat,
            transcript_lengths=transcript_lengths,
            transcript_gc=transcript_gc,
            observed_counts=observed_counts,
            reference_abundances=reference_abundances,
            config=config,
        )
    return calibrators


def evaluate_cross_platform_pair(
    split_name: str,
    platform_a: PlatformType,
    platform_b: PlatformType,
    records_a: Mapping[str, ReadLikelihoods],
    records_b: Mapping[str, ReadLikelihoods],
    gene_lengths: Mapping[str, np.ndarray],
    gene_gc: Mapping[str, np.ndarray],
    calibrator_a: PlatformCaptureCalibrator | None,
    calibrator_b: PlatformCaptureCalibrator | None,
    *,
    em_config: RegularizedEMConfig | None = None,
    max_mae: float = 0.02,
) -> CrossPlatformPairResult:
    """Compare regularized-EM isoform proportions across two platforms on shared genes before/after calibration.

    Raises:
        ValueError: No shared genes with matching isoform counts, missing length/GC metadata, or `max_mae <= 0`.
    """
    split_clean = _require_non_empty_str(split_name, "split_name")
    plat_a = _require_platform(platform_a, "platform_a")
    plat_b = _require_platform(platform_b, "platform_b")
    max_mae_f = _require_float(max_mae, "max_mae", min_value=0.0, min_exclusive=True)

    shared_genes = sorted(
        gene_id
        for gene_id in (set(records_a.keys()) & set(records_b.keys()))
        if records_a[gene_id].n_isoforms == records_b[gene_id].n_isoforms
    )
    if not shared_genes:
        raise ValueError(
            f"no shared genes with matching isoform counts between {plat_a} and {plat_b} in split {split_clean!r}"
        )

    raw_a_parts: list[np.ndarray] = []
    raw_b_parts: list[np.ndarray] = []
    cal_a_parts: list[np.ndarray] = []
    cal_b_parts: list[np.ndarray] = []
    n_isoforms_evaluated = 0

    for gene_id in shared_genes:
        if gene_id not in gene_lengths or gene_id not in gene_gc:
            raise ValueError(f"missing length/GC metadata for shared gene {gene_id!r}")
        rec_a = records_a[gene_id]
        rec_b = records_b[gene_id]
        k = rec_a.n_isoforms
        lengths, gc = _validate_gene_length_gc(gene_lengths[gene_id], gene_gc[gene_id], gene_id, k)

        raw_res_a = fit_regularized_phase2_em(rec_a, config=em_config)
        raw_res_b = fit_regularized_phase2_em(rec_b, config=em_config)
        raw_a_parts.append(raw_res_a.pi)
        raw_b_parts.append(raw_res_b.pi)

        if calibrator_a is not None:
            weights_a = calibrator_a.capture_weights(lengths, gc)
            cal_res_a = fit_regularized_phase2_em(rec_a, config=em_config, capture_weights=weights_a)
        else:
            cal_res_a = raw_res_a

        if calibrator_b is not None:
            weights_b = calibrator_b.capture_weights(lengths, gc)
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


def audit_phase2_em_records(
    records: Sequence[ReadLikelihoods],
    *,
    capture_weights_by_key: Mapping[tuple[str, str], np.ndarray] | None = None,
    em_config: RegularizedEMConfig | None = None,
    max_kkt_residual: float = 1e-10,
) -> tuple[EMAuditSummary, dict[tuple[str, str], RegularizedEMResult]]:
    """Run `fit_regularized_phase2_em` across all `records` and audit collapse, monotonicity, and KKT invariants."""
    max_kkt_thresh = _require_float(max_kkt_residual, "max_kkt_residual", min_value=0.0, min_exclusive=True)

    results: dict[tuple[str, str], RegularizedEMResult] = {}
    n_converged = 0
    total_collapses = 0
    total_monotone_violations = 0
    worst_kkt = 0.0

    for rec in records:
        key = (rec.gene_id, rec.sample_id)
        if key in results:
            raise ValueError(f"duplicate ReadLikelihoods key (gene_id, sample_id)={key!r}")
        weights = capture_weights_by_key.get(key) if capture_weights_by_key is not None else None
        res = fit_regularized_phase2_em(rec, config=em_config, capture_weights=weights)
        results[key] = res
        if res.converged:
            n_converged += 1
        total_collapses += int(res.collapsed_supported_isoforms)
        total_monotone_violations += int(res.monotone_violations)
        worst_kkt = max(worst_kkt, float(res.kkt_residual))

    n_gene_samples = len(records)
    passed = bool(
        n_gene_samples > 0
        and n_converged == n_gene_samples
        and total_collapses == 0
        and total_monotone_violations == 0
        and worst_kkt <= max_kkt_thresh
    )
    summary = EMAuditSummary(
        n_gene_samples=n_gene_samples,
        n_converged=n_converged,
        total_collapses=total_collapses,
        total_monotone_violations=total_monotone_violations,
        max_kkt_residual=worst_kkt,
        passed=passed,
    )
    return summary, results


def evaluate_switch_and_j_recovery(
    benchmark_name: str,
    condition_a_pi: Mapping[str, np.ndarray],
    condition_b_pi: Mapping[str, np.ndarray],
    ground_truth_delta_pi: Mapping[str, np.ndarray],
    identifiability_by_gene: Mapping[str, DesignIdentifiabilityReport],
    *,
    switch_threshold: float = 0.05,
    pair_margin: float = 0.05,
    min_recovery: float = 0.90,
) -> SwitchRecoverySummary:
    """Score isoform-switch direction recovery and pairwise `J` ordering recovery on identifiable controls.

    Unidentifiable genes (`status == "UNIDENTIFIABLE"`) are counted in `n_unidentifiable_excluded`
    and never scored as confident switches.
    """
    bench_clean = _require_non_empty_str(benchmark_name, "benchmark_name")
    sw_thresh = _require_float(switch_threshold, "switch_threshold", min_value=0.0, min_exclusive=True)
    p_margin = _require_float(pair_margin, "pair_margin", min_value=0.0, min_exclusive=True)
    min_rec = _require_float(min_recovery, "min_recovery", min_value=0.0, max_value=1.0)

    n_identifiable_controls = 0
    n_unidentifiable_excluded = 0
    total_switches = 0
    recovered_switches = 0
    total_pairs = 0
    recovered_pairs = 0

    for gene_id in sorted(ground_truth_delta_pi.keys()):
        if gene_id not in identifiability_by_gene:
            raise ValueError(f"missing DesignIdentifiabilityReport for control gene {gene_id!r}")
        if gene_id not in condition_a_pi or gene_id not in condition_b_pi:
            raise ValueError(f"missing condition_a_pi or condition_b_pi estimate for control gene {gene_id!r}")

        gt_delta = _validate_1d_float_array(ground_truth_delta_pi[gene_id], f"ground_truth_delta_pi[{gene_id!r}]")
        k = int(gt_delta.shape[0])
        if k == 0:
            raise ValueError(f"ground_truth_delta_pi[{gene_id!r}] must be non-empty")
        pi_a = _validate_1d_float_array(condition_a_pi[gene_id], f"condition_a_pi[{gene_id!r}]", expected_len=k)
        pi_b = _validate_1d_float_array(condition_b_pi[gene_id], f"condition_b_pi[{gene_id!r}]", expected_len=k)

        ident = identifiability_by_gene[gene_id]
        if ident.status == "UNIDENTIFIABLE":
            n_unidentifiable_excluded += 1
            continue

        n_identifiable_controls += 1
        est_delta = pi_b - pi_a

        for idx in range(k):
            gt_val = float(gt_delta[idx])
            if abs(gt_val) >= sw_thresh:
                total_switches += 1
                est_val = float(est_delta[idx])
                if (gt_val * est_val > 0.0) and (abs(est_val) >= 0.5 * sw_thresh):
                    recovered_switches += 1

        for i in range(k):
            for j in range(i + 1, k):
                gt_pair_diff = float(gt_delta[i] - gt_delta[j])
                if abs(gt_pair_diff) >= p_margin:
                    total_pairs += 1
                    est_pair_diff = float(est_delta[i] - est_delta[j])
                    if gt_pair_diff * est_pair_diff > 0.0:
                        recovered_pairs += 1

    isoform_switch_recovery = float(recovered_switches / total_switches) if total_switches > 0 else 0.0
    pairwise_j_recovery = float(recovered_pairs / total_pairs) if total_pairs > 0 else 0.0
    combined_recovery = min(isoform_switch_recovery, pairwise_j_recovery)
    passed = bool(n_identifiable_controls > 0 and combined_recovery > min_rec)

    return SwitchRecoverySummary(
        benchmark_name=bench_clean,
        n_identifiable_controls=n_identifiable_controls,
        n_unidentifiable_excluded=n_unidentifiable_excluded,
        isoform_switch_recovery=isoform_switch_recovery,
        pairwise_j_recovery=pairwise_j_recovery,
        combined_recovery=combined_recovery,
        passed=passed,
    )


def _evaluate_record_flagging(
    rep: DesignIdentifiabilityReport,
    warn_thresh: float,
    unid_thresh: float,
) -> tuple[bool, bool, bool, bool]:
    """Return `(has_nullspace, has_high_kappa, requires_flag, honestly_flagged)` for one report."""
    has_nullspace = rep.nullspace_dim > 0
    has_high_kappa = rep.kappa_design >= warn_thresh
    requires_unid = (
        rep.n_reads == 0
        or bool(rep.zero_support_isoforms)
        or has_nullspace
        or rep.kappa_design >= unid_thresh
    )
    if requires_unid:
        return has_nullspace, has_high_kappa, True, rep.status == "UNIDENTIFIABLE"
    if has_high_kappa:
        return has_nullspace, has_high_kappa, True, rep.status in ("CONDITIONALLY_IDENTIFIABLE", "UNIDENTIFIABLE")
    return has_nullspace, has_high_kappa, False, True


def _summarize_isomatch(index: IsoMatchIndex) -> tuple[tuple[str, ...], int, int, int]:
    """Return `(catalogs, total_transcripts, canonical_groups, multi_catalog_groups)` for an `IsoMatchIndex`."""
    catalogs = tuple(sorted({m.catalog for g in index.groups for m in g.members}))
    total_transcripts = sum(len(g.members) for g in index.groups)
    canonical_groups = len(index.groups)
    multi_catalog_groups = sum(1 for g in index.groups if len({m.catalog for m in g.members}) >= 2)
    return catalogs, total_transcripts, canonical_groups, multi_catalog_groups


def audit_identifiability_and_isomatch(
    records: Sequence[ReadLikelihoods],
    catalog_entries: Sequence[CatalogTranscriptEntry],
    *,
    kappa_warn_threshold: float = 1e2,
    kappa_unidentifiable_threshold: float = 1e6,
) -> tuple[IdentifiabilityAuditSummary, dict[tuple[str, str], DesignIdentifiabilityReport], IsoMatchIndex]:
    """Run `compute_design_identifiability` on every `ReadLikelihoods` record and harmonize multi-catalog transcripts."""
    warn_thresh = _require_float(kappa_warn_threshold, "kappa_warn_threshold", min_value=0.0, min_exclusive=True)
    unid_thresh = _require_float(
        kappa_unidentifiable_threshold, "kappa_unidentifiable_threshold", min_value=0.0, min_exclusive=True
    )
    if warn_thresh >= unid_thresh:
        raise ValueError(
            f"kappa_warn_threshold ({warn_thresh}) must be strictly less than "
            f"kappa_unidentifiable_threshold ({unid_thresh})"
        )

    reports: dict[tuple[str, str], DesignIdentifiabilityReport] = {}
    status_counts = {"IDENTIFIABLE": 0, "CONDITIONALLY_IDENTIFIABLE": 0, "UNIDENTIFIABLE": 0}
    n_nullspace_positive = 0
    n_high_kappa = 0
    n_requiring_flag = 0
    n_honestly_flagged = 0

    for rec in records:
        key = (rec.gene_id, rec.sample_id)
        if key in reports:
            raise ValueError(f"duplicate ReadLikelihoods key (gene_id, sample_id)={key!r}")
        rep = compute_design_identifiability(
            rec,
            kappa_warn_threshold=warn_thresh,
            kappa_unidentifiable_threshold=unid_thresh,
        )
        reports[key] = rep
        status_counts[rep.status] += 1
        has_null, has_high, req_flag, honest = _evaluate_record_flagging(rep, warn_thresh, unid_thresh)
        n_nullspace_positive += int(has_null)
        n_high_kappa += int(has_high)
        n_requiring_flag += int(req_flag)
        n_honestly_flagged += int(req_flag and honest)

    n_gene_samples = len(records)
    if n_gene_samples == 0:
        honest_flagging_rate = 0.0
    elif n_requiring_flag == 0:
        honest_flagging_rate = 1.0
    else:
        honest_flagging_rate = float(n_honestly_flagged / n_requiring_flag)

    isomatch_index = harmonize_catalogs(catalog_entries)
    isomatch_catalogs, isomatch_total_tx, isomatch_canon, isomatch_multi = _summarize_isomatch(isomatch_index)

    summary = IdentifiabilityAuditSummary(
        n_gene_samples=n_gene_samples,
        n_identifiable=status_counts["IDENTIFIABLE"],
        n_conditionally_identifiable=status_counts["CONDITIONALLY_IDENTIFIABLE"],
        n_unidentifiable=status_counts["UNIDENTIFIABLE"],
        n_nullspace_positive=n_nullspace_positive,
        n_high_kappa=n_high_kappa,
        honest_flagging_rate=honest_flagging_rate,
        isomatch_catalogs=isomatch_catalogs,
        isomatch_total_transcripts=isomatch_total_tx,
        isomatch_canonical_groups=isomatch_canon,
        isomatch_multi_catalog_groups=isomatch_multi,
        passed=bool(
            n_gene_samples > 0
            and honest_flagging_rate == 1.0
            and isomatch_total_tx > 0
            and isomatch_canon > 0
        ),
    )
    return summary, reports, isomatch_index


def assemble_gate_gs1r_report(
    cross_platform_results: Sequence[CrossPlatformPairResult],
    em_audit: EMAuditSummary,
    switch_recovery_results: Sequence[SwitchRecoverySummary],
    identifiability_audit: IdentifiabilityAuditSummary,
    *,
    leakage_violations: int,
    thresholds: GateGS1RThresholds | None = None,
    notes: Sequence[str] = (),
) -> GateGS1RReport:
    """Assemble and honestly evaluate all five Gate `G-S1R` criteria into an immutable `GateGS1RReport`."""
    th = thresholds if thresholds is not None else GateGS1RThresholds()
    leakage = _require_int(leakage_violations, "leakage_violations", min_value=0)
    cp_tuple = tuple(cross_platform_results)
    sw_tuple = tuple(switch_recovery_results)

    c1_passed = bool(
        len(cp_tuple) > 0
        and all(
            r.n_genes > 0 and r.n_isoforms_evaluated > 0 and r.calibrated_mae < th.max_cross_platform_mae
            for r in cp_tuple
        )
    )
    c2_passed = bool(
        em_audit.n_gene_samples > 0
        and em_audit.n_converged == em_audit.n_gene_samples
        and em_audit.total_collapses <= th.max_em_collapses
        and em_audit.total_monotone_violations <= th.max_monotone_violations
        and em_audit.max_kkt_residual <= th.max_kkt_residual
    )
    c3_passed = bool(
        len(sw_tuple) > 0
        and all(s.n_identifiable_controls > 0 and s.combined_recovery > th.min_switch_j_recovery for s in sw_tuple)
    )
    c4_passed = bool(
        identifiability_audit.n_gene_samples > 0
        and identifiability_audit.isomatch_total_transcripts > 0
        and identifiability_audit.isomatch_canonical_groups > 0
        and (identifiability_audit.honest_flagging_rate >= 1.0 if th.require_100pct_identifiability_flagging else True)
    )
    c5_passed = bool(leakage <= th.max_leakage_violations)

    criterion_passed = {
        "C1_cross_platform_mae": c1_passed,
        "C2_zero_em_collapse": c2_passed,
        "C3_switch_and_j_recovery": c3_passed,
        "C4_identifiability_and_isomatch": c4_passed,
        "C5_zero_leakage": c5_passed,
    }
    overall_passed = all(criterion_passed.values())

    return GateGS1RReport(
        schema_version=GATE_GS1R_SCHEMA_VERSION,
        thresholds=th,
        cross_platform_results=cp_tuple,
        em_audit=em_audit,
        switch_recovery_results=sw_tuple,
        identifiability_audit=identifiability_audit,
        leakage_violations=leakage,
        criterion_passed=criterion_passed,
        overall_passed=overall_passed,
        notes=tuple(notes),
    )


def _thresholds_to_dict(th: GateGS1RThresholds) -> dict[str, Any]:
    return {
        "max_cross_platform_mae": th.max_cross_platform_mae,
        "max_em_collapses": th.max_em_collapses,
        "max_monotone_violations": th.max_monotone_violations,
        "max_kkt_residual": th.max_kkt_residual,
        "min_switch_j_recovery": th.min_switch_j_recovery,
        "require_100pct_identifiability_flagging": th.require_100pct_identifiability_flagging,
        "max_leakage_violations": th.max_leakage_violations,
    }


def _cross_platform_to_dict(r: CrossPlatformPairResult) -> dict[str, Any]:
    return {
        "split_name": r.split_name,
        "platform_a": r.platform_a,
        "platform_b": r.platform_b,
        "n_genes": r.n_genes,
        "n_isoforms_evaluated": r.n_isoforms_evaluated,
        "raw_mae": r.raw_mae,
        "calibrated_mae": r.calibrated_mae,
        "raw_pearson_r": r.raw_pearson_r,
        "calibrated_pearson_r": r.calibrated_pearson_r,
        "passed": r.passed,
    }


def _em_audit_to_dict(e: EMAuditSummary) -> dict[str, Any]:
    return {
        "n_gene_samples": e.n_gene_samples,
        "n_converged": e.n_converged,
        "total_collapses": e.total_collapses,
        "total_monotone_violations": e.total_monotone_violations,
        "max_kkt_residual": e.max_kkt_residual,
        "passed": e.passed,
    }


def _switch_recovery_to_dict(s: SwitchRecoverySummary) -> dict[str, Any]:
    return {
        "benchmark_name": s.benchmark_name,
        "n_identifiable_controls": s.n_identifiable_controls,
        "n_unidentifiable_excluded": s.n_unidentifiable_excluded,
        "isoform_switch_recovery": s.isoform_switch_recovery,
        "pairwise_j_recovery": s.pairwise_j_recovery,
        "combined_recovery": s.combined_recovery,
        "passed": s.passed,
    }


def _identifiability_audit_to_dict(a: IdentifiabilityAuditSummary) -> dict[str, Any]:
    return {
        "n_gene_samples": a.n_gene_samples,
        "n_identifiable": a.n_identifiable,
        "n_conditionally_identifiable": a.n_conditionally_identifiable,
        "n_unidentifiable": a.n_unidentifiable,
        "n_nullspace_positive": a.n_nullspace_positive,
        "n_high_kappa": a.n_high_kappa,
        "honest_flagging_rate": a.honest_flagging_rate,
        "isomatch_catalogs": list(a.isomatch_catalogs),
        "isomatch_total_transcripts": a.isomatch_total_transcripts,
        "isomatch_canonical_groups": a.isomatch_canonical_groups,
        "isomatch_multi_catalog_groups": a.isomatch_multi_catalog_groups,
        "passed": a.passed,
    }


def _report_to_dict(report: GateGS1RReport) -> dict[str, Any]:
    return {
        "schema_version": report.schema_version,
        "thresholds": _thresholds_to_dict(report.thresholds),
        "cross_platform_results": [_cross_platform_to_dict(r) for r in report.cross_platform_results],
        "em_audit": _em_audit_to_dict(report.em_audit),
        "switch_recovery_results": [_switch_recovery_to_dict(s) for s in report.switch_recovery_results],
        "identifiability_audit": _identifiability_audit_to_dict(report.identifiability_audit),
        "leakage_violations": report.leakage_violations,
        "criterion_passed": dict(sorted(report.criterion_passed.items())),
        "overall_passed": report.overall_passed,
        "notes": list(report.notes),
    }


def save_gate_gs1r_report(path: str | Path, report: GateGS1RReport) -> str:
    """Persist `GateGS1RReport` as canonical UTF-8 JSON and return its SHA-256 hex digest."""
    if not isinstance(report, GateGS1RReport):
        raise ValueError(f"report must be a GateGS1RReport, got {type(report).__name__}")

    payload = _report_to_dict(report)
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


def load_gate_gs1r_report(path: str | Path) -> GateGS1RReport:
    """Load and validate a `GateGS1RReport` JSON file."""
    in_path = Path(path)
    try:
        raw_text = in_path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"failed to read GateGS1RReport JSON at {in_path}: {exc}") from exc

    root = _require_json_mapping(raw_obj, "root")
    schema_version = _require_non_empty_str(_require_key(root, "schema_version", "root"), "schema_version")
    if schema_version != GATE_GS1R_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported GateGS1RReport schema_version {schema_version!r}; expected {GATE_GS1R_SCHEMA_VERSION!r}"
        )

    th_map = _require_json_mapping(_require_key(root, "thresholds", "root"), "thresholds")
    thresholds = GateGS1RThresholds(
        max_cross_platform_mae=_require_key(th_map, "max_cross_platform_mae", "thresholds"),
        max_em_collapses=_require_key(th_map, "max_em_collapses", "thresholds"),
        max_monotone_violations=_require_key(th_map, "max_monotone_violations", "thresholds"),
        max_kkt_residual=_require_key(th_map, "max_kkt_residual", "thresholds"),
        min_switch_j_recovery=_require_key(th_map, "min_switch_j_recovery", "thresholds"),
        require_100pct_identifiability_flagging=_require_key(
            th_map, "require_100pct_identifiability_flagging", "thresholds"
        ),
        max_leakage_violations=_require_key(th_map, "max_leakage_violations", "thresholds"),
    )

    cp_list = _require_json_list(_require_key(root, "cross_platform_results", "root"), "cross_platform_results")
    cross_platform_results: list[CrossPlatformPairResult] = []
    for idx, item in enumerate(cp_list):
        m = _require_json_mapping(item, f"cross_platform_results[{idx}]")
        cross_platform_results.append(
            CrossPlatformPairResult(
                split_name=_require_key(m, "split_name", f"cross_platform_results[{idx}]"),
                platform_a=_require_key(m, "platform_a", f"cross_platform_results[{idx}]"),
                platform_b=_require_key(m, "platform_b", f"cross_platform_results[{idx}]"),
                n_genes=_require_key(m, "n_genes", f"cross_platform_results[{idx}]"),
                n_isoforms_evaluated=_require_key(m, "n_isoforms_evaluated", f"cross_platform_results[{idx}]"),
                raw_mae=_require_key(m, "raw_mae", f"cross_platform_results[{idx}]"),
                calibrated_mae=_require_key(m, "calibrated_mae", f"cross_platform_results[{idx}]"),
                raw_pearson_r=_require_key(m, "raw_pearson_r", f"cross_platform_results[{idx}]"),
                calibrated_pearson_r=_require_key(m, "calibrated_pearson_r", f"cross_platform_results[{idx}]"),
                passed=_require_key(m, "passed", f"cross_platform_results[{idx}]"),
            )
        )

    em_map = _require_json_mapping(_require_key(root, "em_audit", "root"), "em_audit")
    em_audit = EMAuditSummary(
        n_gene_samples=_require_key(em_map, "n_gene_samples", "em_audit"),
        n_converged=_require_key(em_map, "n_converged", "em_audit"),
        total_collapses=_require_key(em_map, "total_collapses", "em_audit"),
        total_monotone_violations=_require_key(em_map, "total_monotone_violations", "em_audit"),
        max_kkt_residual=_require_key(em_map, "max_kkt_residual", "em_audit"),
        passed=_require_key(em_map, "passed", "em_audit"),
    )

    sw_list = _require_json_list(_require_key(root, "switch_recovery_results", "root"), "switch_recovery_results")
    switch_recovery_results: list[SwitchRecoverySummary] = []
    for idx, item in enumerate(sw_list):
        m = _require_json_mapping(item, f"switch_recovery_results[{idx}]")
        switch_recovery_results.append(
            SwitchRecoverySummary(
                benchmark_name=_require_key(m, "benchmark_name", f"switch_recovery_results[{idx}]"),
                n_identifiable_controls=_require_key(m, "n_identifiable_controls", f"switch_recovery_results[{idx}]"),
                n_unidentifiable_excluded=_require_key(
                    m, "n_unidentifiable_excluded", f"switch_recovery_results[{idx}]"
                ),
                isoform_switch_recovery=_require_key(m, "isoform_switch_recovery", f"switch_recovery_results[{idx}]"),
                pairwise_j_recovery=_require_key(m, "pairwise_j_recovery", f"switch_recovery_results[{idx}]"),
                combined_recovery=_require_key(m, "combined_recovery", f"switch_recovery_results[{idx}]"),
                passed=_require_key(m, "passed", f"switch_recovery_results[{idx}]"),
            )
        )

    id_map = _require_json_mapping(_require_key(root, "identifiability_audit", "root"), "identifiability_audit")
    catalogs_raw = _require_json_list(
        _require_key(id_map, "isomatch_catalogs", "identifiability_audit"), "identifiability_audit.isomatch_catalogs"
    )
    identifiability_audit = IdentifiabilityAuditSummary(
        n_gene_samples=_require_key(id_map, "n_gene_samples", "identifiability_audit"),
        n_identifiable=_require_key(id_map, "n_identifiable", "identifiability_audit"),
        n_conditionally_identifiable=_require_key(id_map, "n_conditionally_identifiable", "identifiability_audit"),
        n_unidentifiable=_require_key(id_map, "n_unidentifiable", "identifiability_audit"),
        n_nullspace_positive=_require_key(id_map, "n_nullspace_positive", "identifiability_audit"),
        n_high_kappa=_require_key(id_map, "n_high_kappa", "identifiability_audit"),
        honest_flagging_rate=_require_key(id_map, "honest_flagging_rate", "identifiability_audit"),
        isomatch_catalogs=tuple(catalogs_raw),
        isomatch_total_transcripts=_require_key(id_map, "isomatch_total_transcripts", "identifiability_audit"),
        isomatch_canonical_groups=_require_key(id_map, "isomatch_canonical_groups", "identifiability_audit"),
        isomatch_multi_catalog_groups=_require_key(id_map, "isomatch_multi_catalog_groups", "identifiability_audit"),
        passed=_require_key(id_map, "passed", "identifiability_audit"),
    )

    crit_map = _require_json_mapping(_require_key(root, "criterion_passed", "root"), "criterion_passed")
    for req_key in _CRITERION_KEYS:
        if req_key not in crit_map:
            raise ValueError(f"missing required Gate G-S1R criterion {req_key!r} in criterion_passed")

    criterion_passed = {str(k): _require_bool(v, f"criterion_passed[{k!r}]") for k, v in crit_map.items()}
    overall_passed = _require_bool(_require_key(root, "overall_passed", "root"), "overall_passed")
    if overall_passed != all(criterion_passed.values()):
        raise ValueError(
            f"inconsistent GateGS1RReport: overall_passed={overall_passed} does not match "
            f"all(criterion_passed.values())={all(criterion_passed.values())}"
        )

    notes_raw = _require_json_list(root.get("notes", []), "notes")
    leakage_violations = _require_key(root, "leakage_violations", "root")

    return GateGS1RReport(
        schema_version=schema_version,
        thresholds=thresholds,
        cross_platform_results=tuple(cross_platform_results),
        em_audit=em_audit,
        switch_recovery_results=tuple(switch_recovery_results),
        identifiability_audit=identifiability_audit,
        leakage_violations=leakage_violations,
        criterion_passed=criterion_passed,
        overall_passed=overall_passed,
        notes=tuple(notes_raw),
    )
