"""Public interface stub for `read2iso.stage4.eval_gs4a` (`M16-T4`, `D037`/`D038`/`D045`/`D047`/`D048`).

Executes `R03`-honest, single-touch `Gate G-S4A` evaluation combining:
  - `G-S4A.1`: `NanoNASC-seq` held-out `3h` & `FUCCI G2M` (`Spearman r > 0.70`), orthogonal `GSE268768` ActD,
    within-gene `Pairwise` isoform-pair contrast concordance, and de novo `val_chrom` kinetics.
  - `G-S4A.2`: `Chronos` `Tria` (240-nt 3'-UTR) & `Penta` (50-nt 5'-UTR) held-out validation + `0` Eq. 3 path violations.
  - `G-S4A.3`: Out-of-sample NMD/RNA-exosome perturbation direction accuracy (`HepG2` LORO-CV + disjoint `K562` `test`).
  - `G-S4A.4`: `100%` `K562`-treated-free control-only cross-context amplitude calibration reported side-by-side
    on `val` (`HepG2`), `Transport` (`K562`), and single-touch `test` (`Zero_shot_c`, `Unseen_p`, pooled `test`),
    plus `< 1e-12` swap equivariance audit and secondary `ORACLE_DIAGNOSTIC_ONLY` table.
  - `G-S4A.5`: Governance, provenance (`D037`/`D038`/`EVAL_ONLY_NEVER_TRAIN`/`include_nuisance=False`),
    updated `unresolved_dimensions` table, and cryptographic SHA-256 `SingleTouchTestReceipt`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage4.amplitude import (
    AmplitudeSplitMetrics,
    AmplitudeSwapAuditReport,
    OracleAmplitudeDiagnostic,
)
from read2iso.stage4.synthesis_decay import (
    ChronosEvalSummary,
    KineticEvalSummary,
    NmdDirectionEvalSummary,
)

GATE_GS4A_SCHEMA_VERSION: int


class SingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S4A` test report."""


@dataclass(frozen=True)
class GateGS4AConfig:
    """Non-relaxed `Gate G-S4A` acceptance thresholds (`M16`, `R03`-honest)."""

    min_nanonasc_spearman_3h: float = ...
    min_nanonasc_spearman_g2m: float = ...
    min_actd_spearman: float = ...
    min_chronos_tria_mean_spearman: float = ...
    min_chronos_tria_hepg2_spearman: float = ...
    min_chronos_penta_mean_spearman: float = ...
    max_path_violations: int = ...
    min_nmd_loro_all_acc: float = ...
    min_nmd_loro_core_nmd_acc: float = ...
    max_amplitude_swap_err: float = ...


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


def build_stage4a_unresolved_dimensions(
    *,
    nanonasc_eval: KineticEvalSummary,
    chronos_eval: ChronosEvalSummary,
    amplitude_metrics_by_split: Mapping[str, AmplitudeSplitMetrics],
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build updated Stage 4-A `unresolved_dimensions` disclosure table (`D045`/`D047`/`D048`)."""
    ...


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
    notes: Sequence[str] = ...,
) -> GateGS4AReport:
    """Compute `R03`-honest `Gate G-S4A` verdict across all 5 sub-gates without relaxing thresholds."""
    ...


def gate_gs4a_report_to_dict(report: GateGS4AReport) -> dict[str, object]:
    """Serialize `GateGS4AReport` to a JSON-compatible dictionary."""
    ...


def write_single_touch_gs4a_report(
    report: GateGS4AReport,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS4AReport` JSON; raises `SingleTouchGuardError` if `single_touch_test` file exists."""
    ...
