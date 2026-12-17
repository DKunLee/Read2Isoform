"""Public interface stub for `read2iso.stage5.eval_gs5a` (`M18A-T4`, `D037`/`D038`/`D045`/`D049`).

Executes `R03`-honest `Gate G-S5A` evaluation across 5 non-relaxed sub-gates (`G-S5A.1`..`G-S5A.5`):
  - `G-S5A.1`: `CisBlockadeAdapter` numerical invariants (`0-720 h` vs. `Radau rtol=1e-12`, flux conservation,
    null-adapter parity, `0 <-> 1` swap equivariance `< 1e-12`, positivity & finiteness).
  - `G-S5A.2`: Anti-Goodhart 6-chrom + `K562` dev-holdout preflight (`--dev-only`, `0` blind-vault reads):
    pooled/`h6`/`K562` `coverage >= 0.25`, `hard_abstain_ok == True`, paired `95% CI > 0` lift over `lambda=0`,
    `static_comp`, and `feedback_sign_shuffled`.
  - `G-S5A.3`: Single-touch blind steric ASO vault (`--unblind-vault`, strictly once, SHA-256 `SingleTouchTestReceipt`
    overwrite guard):
      * `Lim 2020` TANGO 3-gene pooled (`PCCA`/`CD274`/`SYNGAP1`, `N_max_pack = 34 >= 15`): deduplicated one-sided
        Holm-adjusted `Fisher p < 0.01` + continuous Spearman / `Prec@25%` vs. ablations & `random_tiling`.
      * `Keuss 2026` `UNC13A` (`chr19`, `N_raw = 24`): continuous Spearman / spatial-block-permutation `p` +
        scrambled/NT & TDP-43 Western-blot non-depletion controls.
      * `D045` Reliability Abstention: `hard_abstain_ok == True`, positive retained-precision lift, transparent
        `coverage >= 0.25` operating point and `D045 >= 0.80` high-confidence precision tier.
  - `G-S5A.4`: Public multi-tissue safety (`GTEx` + `HPA` + `gnomAD` + `gencode.v44` `<= 3`-mismatch screen;
    `0` safety-ineligible retained candidates; `mantri_2026_atlas` disclosed `UNRESOLVED / Controlled-Access`).
  - `G-S5A.5`: Governance, zero-leakage AST check (`EVAL_ONLY_NEVER_TRAIN` verified; post-hoc eval-only
    `AlphaGenome Atlas` AVI audit strictly separated), `D037` lock (`chr8`/`chr9`/`chr18` & `gse245324_local`
    never trained on; `Lim 2020` `CD274` `chr9` blind eval-only), unchanged `benchmark.source_hash()`, cryptographic
    `SingleTouchTestReceipt`, and explicit `UNRESOLVED` disclosures (`STMN2`, `U7smOPT`, `mantri_2026_atlas`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage5.cis_adapter import CisAdapterAuditReport
from read2iso.stage5.reliability import ReliabilityEvalMetrics
from read2iso.stage5.safety import MultiTissueSafetySummary

GATE_GS5A_SCHEMA_VERSION: int
EVAL_ONLY_BANNED_IMPORT_TOKENS: tuple[str, ...]
EXPECTED_BENCHMARK_SOURCE_HASH: str
EXPECTED_VAULT_SEAL_SHA256: str

EvalModeGS5A = Literal["dev_only", "single_touch_unblind"]


class Stage5ASingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S5A` unblinded report."""


class Stage5AGovernanceViolationError(RuntimeError):
    """Raised when a hard governance invariant (`EVAL_ONLY_NEVER_TRAIN`, `D037`, vault seal) is violated."""


@dataclass(frozen=True)
class GateGS5AConfig:
    """Non-relaxed `Gate G-S5A` acceptance thresholds (`M18A`, `R03`-honest)."""

    max_rel_l2: float = ...
    max_swap_err: float = ...
    max_flux_err: float = ...
    max_null_diff: float = ...
    min_dev_holdout_coverage: float = ...
    min_blind_coverage: float = ...
    d045_high_conf_precision_target: float = ...
    max_lim2020_holm_fisher_p: float = ...
    min_lim2020_n_max_pack: int = ...
    n_bootstrap: int = ...
    n_spatial_permutations: int = ...
    seed: int = ...


@dataclass(frozen=True)
class DevHoldoutPreflightMetrics:
    """Anti-Goodhart 6-chrom + `K562` dev-holdout preflight metrics (`G-S5A.2`, `0` blind-vault reads)."""

    split_name: str
    n_pooled: int
    n_h6: int
    n_k562: int
    pooled_coverage: float
    h6_coverage: float
    k562_coverage: float
    pooled_retained_precision: float
    pooled_spearman_rho: float
    h6_spearman_rho: float
    k562_spearman_rho: float
    delta_rho_vs_zero_fb: float
    delta_rho_vs_zero_fb_ci95_lo: float
    delta_rho_vs_static_comp: float
    delta_rho_vs_static_comp_ci95_lo: float
    delta_rho_vs_sign_shuffled: float
    delta_rho_vs_sign_shuffled_ci95_lo: float
    hard_abstain_ok: bool
    vault_reads_count: int
    passed: bool


@dataclass(frozen=True)
class BlindCohortEvalMetrics:
    """Single-touch blind wet-lab evaluation metrics for one cohort (`Lim 2020` TANGO or `Keuss 2026` `UNC13A`)."""

    cohort_name: str
    n_raw_targeting: int
    n_max_pack_indep: int
    one_sided_fisher_p: float | None
    holm_adjusted_fisher_p: float | None
    spearman_rho_dynamic: float
    spearman_rho_static_comp: float
    spearman_rho_zero_fb: float
    spearman_rho_sign_shuffled: float
    spearman_rho_random_tiling: float
    prec_at_25pct_dynamic: float
    prec_at_25pct_random: float
    spatial_block_perm_p: float | None
    top_k_vs_nt_control_delta: float | None
    tdp43_abundance_control_ok: bool | None
    reliability_metrics: ReliabilityEvalMetrics


@dataclass(frozen=True)
class ZeroLeakageAstAudit:
    """Mechanical Python AST verification confirming zero `EVAL_ONLY_NEVER_TRAIN` imports in Stage 5A core modules."""

    audited_files: tuple[str, ...]
    banned_tokens: tuple[str, ...]
    violations: tuple[str, ...]
    passed: bool


@dataclass(frozen=True)
class Stage5AGovernanceAudit:
    """Governance and provenance verification record for `Gate G-S5A.5`."""

    ast_audit: ZeroLeakageAstAudit
    allow_training_on_eval_only_outputs: bool
    d037_confirmation_chroms_in_fit: int
    gse245324_local_touched: bool
    k562_treated_rows_in_fit: int
    lim2020_cd274_chr9_blind_eval_only: bool
    benchmark_source_hash: str
    expected_benchmark_source_hash: str
    vault_seal_sha256: str
    expected_vault_seal_sha256: str
    passed: bool


@dataclass(frozen=True)
class AlphaGenomePostHocComparison:
    """Strictly post-hoc eval-only `AlphaGenome Atlas` AVI audit (never used inside planner/search)."""

    usage_policy: Literal["EVAL_ONLY_NEVER_TRAIN"]
    status: Literal["OK", "NOT_AVAILABLE", "NOT_RUN"]
    n_loci_queried: int
    summary_notes: tuple[str, ...]


@dataclass(frozen=True)
class GateGS5AReport:
    """Complete, `R03`-honest `Gate G-S5A` (`Stage 5A`) evaluation report."""

    schema_version: int
    eval_mode: EvalModeGS5A
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    cis_adapter_audit: CisAdapterAuditReport
    dev_holdout_preflight: DevHoldoutPreflightMetrics
    blind_cohorts: Mapping[str, BlindCohortEvalMetrics]
    safety_summary: MultiTissueSafetySummary
    governance_audit: Stage5AGovernanceAudit
    alphagenome_posthoc: AlphaGenomePostHocComparison
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    test_receipt: SingleTouchTestReceipt | None
    notes: tuple[str, ...]


def audit_zero_leakage_ast(
    source_paths: Sequence[str | Path],
    *,
    banned_tokens: Sequence[str] = ...,
) -> ZeroLeakageAstAudit:
    """Parse Python AST of `source_paths` and flag any import/attribute/call matching `banned_tokens`."""
    ...


def deduplicate_tiling_max_packing(
    starts_1based: Sequence[int],
    ends_1based: Sequence[int],
) -> tuple[int, ...]:
    """Return exact maximum-packing indices of non-overlapping intervals via earliest-end greedy scheduling."""
    ...


def compute_holm_adjusted_pvalues(
    p_values: Sequence[float],
) -> tuple[float, ...]:
    """Apply exact Holm-Bonferroni step-down family-wise error adjustment in `[0.0, 1.0]`."""
    ...


def build_stage5a_unresolved_dimensions(
    *,
    mantri_2026_available: bool = ...,
    stmn2_aso_available: bool = ...,
    u7smopt_available: bool = ...,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `UNRESOLVED` disclosure entries for `mantri_2026_atlas`, `STMN2` ASOs, and `U7smOPT`."""
    ...


def evaluate_gate_gs5a(
    *,
    eval_mode: EvalModeGS5A,
    cis_adapter_audit: CisAdapterAuditReport,
    dev_holdout_preflight: DevHoldoutPreflightMetrics,
    blind_cohorts: Mapping[str, BlindCohortEvalMetrics],
    safety_summary: MultiTissueSafetySummary,
    governance_audit: Stage5AGovernanceAudit,
    alphagenome_posthoc: AlphaGenomePostHocComparison | None = None,
    test_receipt: SingleTouchTestReceipt | None = None,
    cfg: GateGS5AConfig | None = None,
    notes: Sequence[str] = ...,
) -> GateGS5AReport:
    """Compute `R03`-honest `Gate G-S5A` verdict across `G-S5A.1`..`G-S5A.5` without relaxing any threshold."""
    ...


def gate_gs5a_report_to_dict(report: GateGS5AReport) -> dict[str, object]:
    """Serialize `GateGS5AReport` to a JSON-compatible dictionary."""
    ...


def write_single_touch_gs5a_report(
    report: GateGS5AReport,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS5AReport` JSON; raises `Stage5ASingleTouchGuardError` if `single_touch_unblind` exists."""
    ...
