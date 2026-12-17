"""Public interface stub for `read2iso.stage1r.calibration_eval` (`M12-T2`, `D038`).

Implements the hard falsification Gate `G-S1R` evaluation suite over real multi-platform
long-read cohorts (`LongBench`, `Schubert et al. 2026`, `Longcell`, `Xu et al. 2026`,
`CRISPore-seq`, `NanoNASC-seq`, `GSE245324`):
  1. Training-only `PlatformCaptureCalibrator` fit + held-out/OOD cross-platform MAE `< 0.02`.
  2. Zero Phase-2 EM collapses (`monotone_violations == 0`, `KKT <= 1e-10`).
  3. `> 0.90` isoform-switch & pairwise `J` recovery on identifiable spike-in & isogenic controls.
  4. `100%` honest flagging of `dim(ker G) > 0` / high-`kappa_design` genes + real `IsoMatchIndex` harmonization.
  5. `0` split-leakage violations.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.observation_v2 import (
    CaptureCalibrationConfig,
    PlatformCaptureCalibrator,
    PlatformType,
    RegularizedEMConfig,
    RegularizedEMResult,
)
from read2iso.stage1r.tokenizer_v2 import (
    CatalogTranscriptEntry,
    DesignIdentifiabilityReport,
    IsoMatchIndex,
)

@dataclass(frozen=True)
class GateGS1RThresholds:
    """Hard falsification thresholds defining Gate `G-S1R` (`M12`, `D038`)."""

    max_cross_platform_mae: float = ...
    max_em_collapses: int = ...
    max_monotone_violations: int = ...
    max_kkt_residual: float = ...
    min_switch_j_recovery: float = ...
    require_100pct_identifiability_flagging: bool = ...
    max_leakage_violations: int = ...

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

@dataclass(frozen=True)
class EMAuditSummary:
    """Aggregate Phase-2 regularized EM health metrics across real gene-sample `ReadLikelihoods`."""

    n_gene_samples: int
    n_converged: int
    total_collapses: int
    total_monotone_violations: int
    max_kkt_residual: float
    passed: bool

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
    notes: tuple[str, ...] = ...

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
    ...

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
    max_mae: float = ...,
) -> CrossPlatformPairResult:
    """Compare regularized-EM isoform proportions across two platforms on shared genes before/after calibration.

    Raises:
        ValueError: No shared genes with matching isoform counts, missing length/GC metadata, or `max_mae <= 0`.
    """
    ...

def audit_phase2_em_records(
    records: Sequence[ReadLikelihoods],
    *,
    capture_weights_by_key: Mapping[tuple[str, str], np.ndarray] | None = None,
    em_config: RegularizedEMConfig | None = None,
    max_kkt_residual: float = ...,
) -> tuple[EMAuditSummary, dict[tuple[str, str], RegularizedEMResult]]:
    """Run `fit_regularized_phase2_em` across all `records` and audit collapse, monotonicity, and KKT invariants."""
    ...

def evaluate_switch_and_j_recovery(
    benchmark_name: str,
    condition_a_pi: Mapping[str, np.ndarray],
    condition_b_pi: Mapping[str, np.ndarray],
    ground_truth_delta_pi: Mapping[str, np.ndarray],
    identifiability_by_gene: Mapping[str, DesignIdentifiabilityReport],
    *,
    switch_threshold: float = ...,
    pair_margin: float = ...,
    min_recovery: float = ...,
) -> SwitchRecoverySummary:
    """Score isoform-switch direction recovery and pairwise `J` ordering recovery on identifiable controls.

    Unidentifiable genes (`status == "UNIDENTIFIABLE"`) are counted in `n_unidentifiable_excluded`
    and never scored as confident switches.
    """
    ...

def audit_identifiability_and_isomatch(
    records: Sequence[ReadLikelihoods],
    catalog_entries: Sequence[CatalogTranscriptEntry],
    *,
    kappa_warn_threshold: float = ...,
    kappa_unidentifiable_threshold: float = ...,
) -> tuple[IdentifiabilityAuditSummary, dict[tuple[str, str], DesignIdentifiabilityReport], IsoMatchIndex]:
    """Run `compute_design_identifiability` on every `ReadLikelihoods` record and harmonize multi-catalog transcripts."""
    ...

def assemble_gate_gs1r_report(
    cross_platform_results: Sequence[CrossPlatformPairResult],
    em_audit: EMAuditSummary,
    switch_recovery_results: Sequence[SwitchRecoverySummary],
    identifiability_audit: IdentifiabilityAuditSummary,
    *,
    leakage_violations: int,
    thresholds: GateGS1RThresholds | None = None,
    notes: Sequence[str] = ...,
) -> GateGS1RReport:
    """Assemble and honestly evaluate all five Gate `G-S1R` criteria into an immutable `GateGS1RReport`."""
    ...

def save_gate_gs1r_report(path: str | Path, report: GateGS1RReport) -> str:
    """Persist `GateGS1RReport` as canonical UTF-8 JSON and return its SHA-256 hex digest."""
    ...

def load_gate_gs1r_report(path: str | Path) -> GateGS1RReport:
    """Load and validate a `GateGS1RReport` JSON file."""
    ...
