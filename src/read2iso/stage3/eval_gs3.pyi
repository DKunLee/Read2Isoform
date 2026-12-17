"""Public interface stub for `read2iso.stage3.eval_gs3` (`M15-T3`, `D037`/`D038`/`D044`/`D045`).

Executes single-touch, `R03`-honest `Gate G-S3` evaluation for `Stage 3` (`Iso2Struct-PPI`):
  - Verifies `Xu et al. 2026` MS proteoform concordance (`> 85%` + `95%` CI `> 0`) and `50 nt`
    EJC-NMD accuracy (`>= 90%`, `F1 >= 0.85`).
  - Verifies `UniProt` IDR safety audit (`>= 95%`) and leak-free `STRING v12` channel hygiene
    (`experimental + database >= 0.7`, top `m = 32`, `textmining`/`coexpression` hard-excluded).
  - Evaluates paired gene-level bootstrap `95%` CIs for `Iso2Struct-PPI` vs. canonical gene-level
    `CellGemma + Static STRING (exp+db)` and vs. base `Stage 2`, plus side-by-side `Zo1IsoOperator`
    (`K_iso` vs. gene `STRING`) reporting both JSD and exact Systema `Pearson Delta_pert`.
  - Reports 3-regime split breakdown (`Transport`, `Unseen_p`, `Zero_shot_c`), Spliceosome/CORUM
    Complex-Mate `Precision@5`, selective-prediction curves, Goodarzi `A -> B -> C -> D`
    causal-chain concordance, `unresolved_dimensions` table, and cryptographic SHA-256
    `SingleTouchTestReceipt` (`confirmation_locked_touched=False`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import Stage2Dataset
from read2iso.stage2.eval_gs2 import GateStatus, PairedBootstrapCI, SingleTouchTestReceipt
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage3.domains_idr import IdrSafetyAuditReport, IsoformStructuralDelta
from read2iso.stage3.feedback import SelectivePredictionCurve, Zo1OperatorDiagnostics
from read2iso.stage3.ppi_rewire import GeneIsoformPpiKernel, StringHygieneAudit
from read2iso.stage3.proteoform import ProteoformConcordanceReport

GATE_GS3_SCHEMA_VERSION: int
MS_CONCORDANCE_THRESHOLD: float
IDR_SAFETY_THRESHOLD: float
EJC_NMD_ACCURACY_THRESHOLD: float
EJC_NMD_F1_THRESHOLD: float

RegimeName = Literal["Transport", "Unseen_p", "Zero_shot_c"]
ResolutionStatus = Literal["RESOLVED", "PARTIAL", "UNRESOLVED"]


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


@dataclass(frozen=True)
class UnresolvedDimensionEntry:
    """Explicit mapped-uncertainty / unresolved-dimension disclosure (`D045`, Goodarzi/Bunne)."""

    dimension: str
    status: ResolutionStatus
    measured_metric: str
    value: str
    mitigation_milestone: str
    notes: str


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


def classify_contrast_regime(
    perturbation_id: str,
    cell_context: str,
    *,
    train_perturbations: frozenset[str],
    train_cell_contexts: frozenset[str],
) -> RegimeName:
    """Classify one evaluation contrast into `Transport`, `Unseen_p`, or `Zero_shot_c`."""
    ...


def compute_complex_mate_precision_at_k(
    response_vectors_by_pert: Mapping[str, np.ndarray],
    complex_memberships: Mapping[str, frozenset[str]],
    *,
    model_name: str,
    k: int = ...,
) -> ComplexMatePrecisionResult:
    """Compute top-`k` cosine-neighbor Spliceosome/CORUM Complex-Mate `Precision@k` and exact null baseline."""
    ...


def run_goodarzi_causal_chain_audit(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    ppi_kernel: GeneIsoformPpiKernel,
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
) -> CausalChainAuditReport:
    """Audit Goodarzi `A -> B -> C -> D` causal-chain consistency across perturbation contrasts."""
    ...


def build_default_unresolved_dimensions(
    *,
    ms_concordance: float,
    idr_pass_rate: float,
    n_donor_free: int,
    n_total_contrasts: int,
    boltz2_status: str,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `D045` mapped-uncertainty / unresolved-dimensions disclosure table."""
    ...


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
    n_bootstrap: int = ...,
    seed: int = ...,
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
    ...


def gate_gs3_report_to_dict(report: GateGS3Report) -> dict[str, object]:
    """Convert `GateGS3Report` into a canonical JSON-serializable dictionary."""
    ...
