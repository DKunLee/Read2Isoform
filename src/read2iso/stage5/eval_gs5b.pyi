"""Public interface stub for `read2iso.stage5.eval_gs5b` (`M18B-T4`, `D037`/`D038`/`D051`).

Executes `R03`-honest dual-stratum `Gate G-S5B` evaluation (`G-S5B.1`, `G-S5B.2`, `G-S5B.3`):
  - `G-S5B.1` (Stratum A — Quantitative Paired Surface-Antigen Concordance): Gene-disjoint blind
    LR-CITE-seq / surfaceome cohorts (`>= 12` genes; `0` Dev-Union, `0` `D037`, `0` circular labels)
    beating `gene_expr_only`, `unoriented_stage3`, and `shuffled_topology` with gene-cluster paired
    bootstrap `95% CI_lo > 0`, `coverage >= 0.70`, and `n_silent_zero_fills == 0`. Patient-transfer
    Dev-Union overlap reported strictly separately as diagnostic only.
  - `G-S5B.2` (Stratum B — Clinical CAR-T Epitope-Loss & Soluble-Decoy Discrimination): `12`
    gene-disjoint clinical CAR-T targets (`PTPRC` excluded; `>= 10` modeled TM + GPI-anchored
    `GPC3` abstention-honesty test) clearing `AUROC_oriented >= 0.80` & `AUROC_dsol >= 0.80` with
    gene-cluster bootstrap `95% CI_lo > 0` vs. all comparators.
  - `G-S5B.3` (Disaggregated Safety Cards, Governance Firewall, & `M18B-R12` Lean 4 Proofs):
    `100%` disaggregated `GTEx v10`/`HPA`/`OpenTargets` safety cards (`scalar_collapse_forbidden=True`),
    AST zero-leakage check (`0` `alphagenome*`/`alphafold3`), unchanged `benchmark.source_hash()`,
    SHA-256 `vault_seal_sha256` & overwrite-refusing `SingleTouchTestReceipt`, verified `M18B-R12`
    Lean 4 + Mathlib4 audit, and explicit `UNRESOLVED`/`DEFERRED` disclosures.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage5.cart_safety import CartSafetyAuditSummary
from read2iso.stage5.eval_gs5a import ZeroLeakageAstAudit
from read2iso.stage5.membrane_topology import AbstentionAccounting, TopologyPermutationAudit

GATE_GS5B_SCHEMA_VERSION: int
STAGE5B_BANNED_IMPORT_TOKENS: tuple[str, ...]
EXPECTED_BENCHMARK_SOURCE_HASH: str
DEV_UNION_EXCLUDED_GENES: frozenset[str]
D037_EXCLUDED_CHROMS: frozenset[str]
D037_M02_REPORTING_GENES: frozenset[str]

EvalModeGS5B = Literal["dev_only", "single_touch_unblind"]


class Stage5BSingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S5B` unblinded report."""


class Stage5BGovernanceViolationError(RuntimeError):
    """Raised when a hard governance invariant (`D037`, `DEV_UNION`, circularity, AST, vault seal) fails."""


@dataclass(frozen=True)
class GateGS5BConfig:
    """Non-relaxed `Gate G-S5B` acceptance thresholds (`M18B`, `D051`, `R03`-honest)."""

    min_stratum_a_genes: int = ...
    min_stratum_a_coverage: float = ...
    min_stratum_b_modeled_targets: int = ...
    min_stratum_b_epitope_auroc: float = ...
    min_stratum_b_dsol_auroc: float = ...
    require_gpc3_gpi_abstention: bool = ...
    max_permutation_err: float = ...
    n_bootstrap: int = ...
    seed: int = ...


@dataclass(frozen=True)
class BootstrapLiftSummary:
    """Gene-cluster paired bootstrap lift summary (`oriented - baseline`) with 95% confidence interval."""

    comparator_name: str
    delta_point: float
    ci95_lo: float
    ci95_hi: float
    n_clusters: int
    n_bootstrap: int
    ci95_strictly_positive: bool


@dataclass(frozen=True)
class StratumAConcordanceMetrics:
    """`G-S5B.1` quantitative paired LR-CITE-seq / surfaceome concordance metrics (gene-disjoint)."""

    stratum_label: str
    n_gene_disjoint_genes: int
    n_observations: int
    dev_union_overlap_count: int
    d037_leak_count: int
    circular_label_count: int
    macro_eff_spearman_oriented: float
    macro_eff_spearman_gene_expr: float
    macro_eff_spearman_unoriented_stage3: float
    macro_eff_spearman_shuffled: float
    macro_eff_auroc_oriented: float
    macro_eff_auroc_gene_expr: float
    macro_eff_auroc_unoriented_stage3: float
    macro_eff_auroc_shuffled: float
    spearman_lifts: Mapping[str, BootstrapLiftSummary]
    auroc_lifts: Mapping[str, BootstrapLiftSummary]
    abstention: AbstentionAccounting
    patient_transfer_diagnostic: Mapping[str, object] | None
    passed: bool


@dataclass(frozen=True)
class StratumBClinicalEscapeMetrics:
    """`G-S5B.2` clinical CAR-T epitope-loss and soluble-decoy discrimination metrics (gene-disjoint)."""

    stratum_label: str
    n_gene_disjoint_targets: int
    n_modeled_targets: int
    dev_union_overlap_count: int
    d037_leak_count: int
    circular_label_count: int
    epitope_auroc_oriented: float
    epitope_auroc_gene_expr: float
    epitope_auroc_unoriented_stage3: float
    epitope_auroc_shuffled: float
    epitope_auroc_lifts: Mapping[str, BootstrapLiftSummary]
    dsol_auroc_oriented: float
    dsol_auroc_unoriented_tm_loss: float
    dsol_auroc_shuffled: float
    dsol_auroc_lifts: Mapping[str, BootstrapLiftSummary]
    gpc3_abstained_gpi: bool
    abstention: AbstentionAccounting
    passed: bool


@dataclass(frozen=True)
class Stage5BGovernanceAudit:
    """Governance, anti-leakage, vault-seal, and `M18B-R12` formal verification audit (`G-S5B.3`)."""

    ast_audit: ZeroLeakageAstAudit
    allow_training_on_eval_only_outputs: bool
    d037_leak_count: int
    dev_union_overlap_count: int
    circular_label_count: int
    gse245324_local_touched: bool
    benchmark_source_hash: str
    expected_benchmark_source_hash: str
    vault_seal_sha256: str
    expected_vault_seal_sha256: str
    vault_reads_count: int
    lean_r12_supported: bool
    topology_permutation_audit: TopologyPermutationAudit
    passed: bool


@dataclass(frozen=True)
class GateGS5BReport:
    """Complete, `R03`-honest `Gate G-S5B` (`Stage 5B` Track 5B-1) evaluation report."""

    schema_version: int
    eval_mode: EvalModeGS5B
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    stratum_a: StratumAConcordanceMetrics
    stratum_b: StratumBClinicalEscapeMetrics
    safety_summary: CartSafetyAuditSummary
    governance_audit: Stage5BGovernanceAudit
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    test_receipt: SingleTouchTestReceipt | None
    notes: tuple[str, ...]


def audit_stage5b_zero_leakage_ast(
    source_paths: Sequence[str | Path],
    *,
    banned_tokens: Sequence[str] = ...,
) -> ZeroLeakageAstAudit:
    """Parse Python AST of `source_paths` and flag any import/attribute/call matching `banned_tokens`."""
    ...


def validate_gene_disjoint_and_d037(
    *,
    gene_symbols: Sequence[str],
    chromosomes: Sequence[str],
    label_provenances: Sequence[str],
    allow_dev_union: bool = ...,
) -> tuple[int, int, int]:
    """Return `(dev_union_overlap_count, d037_leak_count, circular_label_count)` for an evaluation cohort."""
    ...


def compute_gene_cluster_bootstrap_lift(
    cluster_ids: Sequence[str],
    oriented_scores: Sequence[float],
    baseline_scores: Sequence[float],
    *,
    comparator_name: str,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> BootstrapLiftSummary:
    """Compute paired gene-cluster bootstrap `95% CI` for `mean(oriented) - mean(baseline)`."""
    ...


def compute_vault_seal_sha256(vault_dir: str | Path) -> str:
    """Compute deterministic SHA-256 over sorted relative file paths and contents under `vault_dir`."""
    ...


def build_stage5b_unresolved_dimensions(
    *,
    mantri_2026_available: bool = ...,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `UNRESOLVED`/`DEFERRED` entries (`mantri_2026_atlas`, `Boltz-2` Track 5B-2, `M18A` cis bridge)."""
    ...


def evaluate_gate_gs5b(
    *,
    eval_mode: EvalModeGS5B,
    stratum_a: StratumAConcordanceMetrics,
    stratum_b: StratumBClinicalEscapeMetrics,
    safety_summary: CartSafetyAuditSummary,
    governance_audit: Stage5BGovernanceAudit,
    test_receipt: SingleTouchTestReceipt | None = None,
    cfg: GateGS5BConfig | None = None,
    notes: Sequence[str] = ...,
) -> GateGS5BReport:
    """Compute `R03`-honest `Gate G-S5B` verdict across `G-S5B.1`, `G-S5B.2`, and `G-S5B.3`."""
    ...


def gate_gs5b_report_to_dict(report: GateGS5BReport) -> dict[str, object]:
    """Serialize `GateGS5BReport` to a JSON-compatible dictionary."""
    ...


def write_single_touch_gs5b_report(
    report: GateGS5BReport,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS5BReport` JSON; raises `Stage5BSingleTouchGuardError` on unblinded overwrite."""
    ...
