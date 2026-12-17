"""Strict, `R03`-honest `Gate G-S5A` evaluation & single-touch report writer (`M18A-T4`, `D037`/`D038`/`D045`/`D049`).

Executes non-relaxed `Gate G-S5A` verification across 5 sub-gates (`G-S5A.1`..`G-S5A.5`):
  - `G-S5A.1`: Re-verifies `CisAdapterAuditReport` raw numerical invariants (`0-720 h` vs. `Radau rtol=1e-12`,
    flux conservation, null-adapter parity, `0 <-> 1` swap equivariance `< 1e-12`, positivity & finiteness).
  - `G-S5A.2`: Re-verifies `DevHoldoutPreflightMetrics` (`0` blind-vault reads, `pooled`/`h6`/`K562`
    `coverage >= 0.25`, `hard_abstain_ok == True`, paired `95% CI > 0` lift over `lambda=0`, `static_comp`,
    and `feedback_sign_shuffled`).
  - `G-S5A.3`: Marks `"NOT_RUN"` in `dev_only` mode; in `single_touch_unblind` mode requires valid
    `SingleTouchTestReceipt`, `Lim 2020` `n_max_pack >= 15` & `holm_adjusted_fisher_p < 0.01`, `dynamic`
    Spearman & `Prec@25%` > `random_tiling`, `Keuss 2026` finite continuous/spatial-block-perm & controls,
    and `D045` `hard_abstain_ok == True` & `precision_lift_vs_base > 0`.
  - `G-S5A.4`: Re-verifies `MultiTissueSafetySummary` (`n_retained_ineligible == 0` and
    `mantri_2026_status == "UNRESOLVED / Controlled-Access"`).
  - `G-S5A.5`: Raises `Stage5AGovernanceViolationError` on hard governance breaches (`EVAL_ONLY_NEVER_TRAIN`
    AST violation, `D037` chrom fit rows, `K562` treated fit rows, `gse245324_local` touch, benchmark source
    hash mismatch, blind-vault reads in `dev_only`, or missing/mismatched vault seal / `UNRESOLVED` disclosures).
"""

from __future__ import annotations

import ast
import hashlib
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
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage5.cis_adapter import (
    CIS_ADAPTER_FLUX_TOL,
    CIS_ADAPTER_NULL_TOL,
    CIS_ADAPTER_REL_L2_TOL,
    CIS_ADAPTER_SWAP_TOL,
    CisAdapterAuditReport,
)
from read2iso.stage5.reliability import (
    D045_MIN_COVERAGE_FLOOR,
    D045_PRECISION_TARGET,
    ReliabilityEvalMetrics,
)
from read2iso.stage5.safety import MANTRI_2026_STATUS, MultiTissueSafetySummary

GATE_GS5A_SCHEMA_VERSION: int = 1
EVAL_ONLY_BANNED_IMPORT_TOKENS: tuple[str, ...] = (
    "alphagenome",
    "alphagenome_atlas",
    "alphagenome_2",
    "alphafold3",
)
EXPECTED_BENCHMARK_SOURCE_HASH: str = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"
EXPECTED_VAULT_SEAL_SHA256: str = "c88d3cf09dd74360f70ec08ed7f73435f81f192948f61bb1395324dc99203327"

EvalModeGS5A = Literal["dev_only", "single_touch_unblind"]
SubgateStatusGS5A = GateStatus | Literal["NOT_RUN"]

_VALID_EVAL_MODES: frozenset[str] = frozenset({"dev_only", "single_touch_unblind"})

__all__ = [
    "EVAL_ONLY_BANNED_IMPORT_TOKENS",
    "EXPECTED_BENCHMARK_SOURCE_HASH",
    "EXPECTED_VAULT_SEAL_SHA256",
    "GATE_GS5A_SCHEMA_VERSION",
    "AlphaGenomePostHocComparison",
    "BlindCohortEvalMetrics",
    "DevHoldoutPreflightMetrics",
    "EvalModeGS5A",
    "GateGS5AConfig",
    "GateGS5AReport",
    "Stage5AGovernanceAudit",
    "Stage5AGovernanceViolationError",
    "Stage5ASingleTouchGuardError",
    "ZeroLeakageAstAudit",
    "audit_zero_leakage_ast",
    "build_stage5a_unresolved_dimensions",
    "compute_holm_adjusted_pvalues",
    "deduplicate_tiling_max_packing",
    "evaluate_gate_gs5a",
    "gate_gs5a_report_to_dict",
    "write_single_touch_gs5a_report",
]


class Stage5ASingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S5A` unblinded report."""


class Stage5AGovernanceViolationError(RuntimeError):
    """Raised when a hard governance invariant (`EVAL_ONLY_NEVER_TRAIN`, `D037`, vault seal) is violated."""


@dataclass(frozen=True)
class GateGS5AConfig:
    """Non-relaxed `Gate G-S5A` acceptance thresholds (`M18A`, `R03`-honest)."""

    max_rel_l2: float = CIS_ADAPTER_REL_L2_TOL
    max_swap_err: float = CIS_ADAPTER_SWAP_TOL
    max_flux_err: float = CIS_ADAPTER_FLUX_TOL
    max_null_diff: float = CIS_ADAPTER_NULL_TOL
    min_dev_holdout_coverage: float = D045_MIN_COVERAGE_FLOOR
    min_blind_coverage: float = D045_MIN_COVERAGE_FLOOR
    d045_high_conf_precision_target: float = D045_PRECISION_TARGET
    max_lim2020_holm_fisher_p: float = 0.01
    min_lim2020_n_max_pack: int = 15
    n_bootstrap: int = 1000
    n_spatial_permutations: int = 2000
    seed: int = 42

    def __post_init__(self) -> None:
        for name in ("max_rel_l2", "max_swap_err", "max_flux_err", "max_null_diff"):
            val = getattr(self, name)
            if not _gt_f(val, 0.0):
                raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
        for name in (
            "min_dev_holdout_coverage",
            "min_blind_coverage",
            "d045_high_conf_precision_target",
            "max_lim2020_holm_fisher_p",
        ):
            val = getattr(self, name)
            if not (_gt_f(val, 0.0) and float(val) <= 1.0):
                raise ValueError(f"{name} must be finite in (0.0, 1.0], got {val!r}.")
        for name in ("min_lim2020_n_max_pack", "n_bootstrap", "n_spatial_permutations"):
            val = getattr(self, name)
            if not _is_int_ge(val, 1):
                raise ValueError(f"{name} must be an int >= 1, got {val!r}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError(f"seed must be an int, got {self.seed!r}.")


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
    subgate_statuses: Mapping[str, SubgateStatusGS5A]
    cis_adapter_audit: CisAdapterAuditReport
    dev_holdout_preflight: DevHoldoutPreflightMetrics
    blind_cohorts: Mapping[str, BlindCohortEvalMetrics]
    safety_summary: MultiTissueSafetySummary
    governance_audit: Stage5AGovernanceAudit
    alphagenome_posthoc: AlphaGenomePostHocComparison
    unresolved_dimensions: tuple[UnresolvedDimensionEntry, ...]
    test_receipt: SingleTouchTestReceipt | None
    notes: tuple[str, ...]


# ---------------------------------------------------------------------------
# Private numeric & validation helpers
# ---------------------------------------------------------------------------


def _is_finite_num(value: object) -> TypeGuard[int | float | np.integer | np.floating]:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float, np.integer, np.floating))
        and math.isfinite(float(value))
    )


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


def _in_closed_unit(value: object) -> bool:
    return _is_finite_num(value) and 0.0 <= float(value) <= 1.0


def _in_rho_range(value: object) -> bool:
    return _is_finite_num(value) and -1.0 - 1e-12 <= float(value) <= 1.0 + 1e-12


def _non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


# ---------------------------------------------------------------------------
# Public Audit, Deduplication, Multiple-Testing, and Unresolved Helpers
# ---------------------------------------------------------------------------


def _match_banned_tokens(text: str, norm_tokens: Sequence[tuple[str, str]]) -> list[str]:
    low = text.lower()
    compact = low.replace("_", "").replace("-", "")
    matched: list[str] = []
    for raw_tok, compact_tok in norm_tokens:
        if raw_tok in low or (compact_tok and compact_tok in compact):
            matched.append(raw_tok)
    return matched


def _collect_docstring_constant_ids(tree: ast.AST) -> set[int]:
    doc_ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    doc_ids.add(id(first.value))
    return doc_ids


def _extract_node_targets(node: ast.AST, doc_ids: set[int]) -> list[tuple[str, str]]:
    if isinstance(node, ast.Import):
        out: list[tuple[str, str]] = []
        for alias in node.names:
            out.append(("import", alias.name))
            if alias.asname:
                out.append(("import_as", alias.asname))
        return out
    if isinstance(node, ast.ImportFrom):
        out = [("from_import", node.module)] if node.module else []
        for alias in node.names:
            out.append(("from_import_name", alias.name))
            if alias.asname:
                out.append(("from_import_as", alias.asname))
        return out
    if isinstance(node, ast.Attribute):
        return [("attribute", node.attr)]
    if isinstance(node, ast.Name):
        return [("name", node.id)]
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [("def", node.name)]
    if isinstance(node, ast.arg):
        return [("arg", node.arg)]
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in doc_ids:
        return [("string", node.value)]
    return []


def _audit_single_file_ast(
    path: Path,
    norm_tokens: Sequence[tuple[str, str]],
) -> list[str]:
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        lineno = exc.lineno if exc.lineno is not None else 0
        return [f"{path}:{lineno}: syntax_error: {exc.msg}"]

    doc_ids = _collect_docstring_constant_ids(tree)
    raw_hits: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        lineno = int(getattr(node, "lineno", 0))
        col = int(getattr(node, "col_offset", 0))
        for kind, detail in _extract_node_targets(node, doc_ids):
            matched = _match_banned_tokens(detail, norm_tokens)
            if matched:
                tok_str = ",".join(matched)
                raw_hits.append((lineno, col, f"{path}:{lineno}: {kind} {detail!r} matched [{tok_str}]"))

    raw_hits.sort(key=lambda item: (item[0], item[1], item[2]))
    return list(dict.fromkeys(msg for _, _, msg in raw_hits))


def audit_zero_leakage_ast(
    source_paths: Sequence[str | Path],
    *,
    banned_tokens: Sequence[str] = EVAL_ONLY_BANNED_IMPORT_TOKENS,
) -> ZeroLeakageAstAudit:
    """Parse Python AST of `source_paths` and flag any import/attribute/call/string matching `banned_tokens`."""
    cleaned_tokens = tuple(tok.strip().lower() for tok in banned_tokens if isinstance(tok, str) and tok.strip())
    if not cleaned_tokens:
        raise ValueError("banned_tokens must contain at least one non-empty string.")
    norm_tokens = tuple((tok, tok.replace("_", "").replace("-", "")) for tok in cleaned_tokens)

    audited: list[str] = []
    violations: list[str] = []
    for raw_path in source_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Source file for zero-leakage AST audit not found: {path}")
        audited.append(str(path))
        violations.extend(_audit_single_file_ast(path, norm_tokens))

    return ZeroLeakageAstAudit(
        audited_files=tuple(audited),
        banned_tokens=cleaned_tokens,
        violations=tuple(violations),
        passed=(len(violations) == 0),
    )


def deduplicate_tiling_max_packing(
    starts_1based: Sequence[int],
    ends_1based: Sequence[int],
    *,
    min_gap_nt: int = 0,
) -> tuple[int, ...]:
    """Return exact maximum-packing indices of non-overlapping intervals via earliest-end greedy scheduling."""
    if len(starts_1based) != len(ends_1based):
        raise ValueError(
            f"starts_1based length ({len(starts_1based)}) must match ends_1based length ({len(ends_1based)})."
        )
    if not _is_int_ge(min_gap_nt, 0):
        raise ValueError(f"min_gap_nt must be an int >= 0, got {min_gap_nt!r}.")
    if not starts_1based:
        return ()

    intervals: list[tuple[int, int, int]] = []
    for idx, (raw_s, raw_e) in enumerate(zip(starts_1based, ends_1based, strict=True)):
        if isinstance(raw_s, bool) or not isinstance(raw_s, (int, np.integer)):
            raise ValueError(f"starts_1based[{idx}] must be an integer, got {type(raw_s).__name__}.")
        if isinstance(raw_e, bool) or not isinstance(raw_e, (int, np.integer)):
            raise ValueError(f"ends_1based[{idx}] must be an integer, got {type(raw_e).__name__}.")
        s_val = int(raw_s)
        e_val = int(raw_e)
        if e_val < s_val:
            raise ValueError(f"Interval {idx} has end ({e_val}) < start ({s_val}).")
        intervals.append((e_val, s_val, idx))

    intervals.sort(key=lambda item: (item[0], item[1], item[2]))
    selected: list[int] = []
    last_end: int | None = None
    gap = int(min_gap_nt)
    for end_val, start_val, orig_idx in intervals:
        if last_end is None or start_val > last_end + gap:
            selected.append(orig_idx)
            last_end = end_val
    return tuple(selected)


def compute_holm_adjusted_pvalues(
    p_values: Sequence[float],
) -> tuple[float, ...]:
    """Apply exact Holm-Bonferroni step-down family-wise error adjustment in `[0.0, 1.0]`."""
    m = len(p_values)
    if m == 0:
        return ()

    cleaned: list[float] = []
    for idx, raw_p in enumerate(p_values):
        if not _is_finite_num(raw_p):
            raise ValueError(f"p_values[{idx}] must be a finite float, got {raw_p!r}.")
        p_val = float(raw_p)
        if p_val < 0.0 or p_val > 1.0:
            raise ValueError(f"p_values[{idx}] must lie in [0.0, 1.0], got {p_val!r}.")
        cleaned.append(p_val)

    order = sorted(range(m), key=lambda idx: (cleaned[idx], idx))
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, orig_idx in enumerate(order):
        scaled = float(m - rank) * cleaned[orig_idx]
        if scaled > running_max:
            running_max = scaled
        adjusted[orig_idx] = min(1.0, max(0.0, running_max))
    return tuple(adjusted)


def build_stage5a_unresolved_dimensions(
    *,
    mantri_2026_available: bool = False,
    stmn2_aso_available: bool = False,
    u7smopt_available: bool = False,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `UNRESOLVED` disclosure entries for `mantri_2026_atlas`, `STMN2` ASOs, and `U7smOPT`."""
    if not all(isinstance(v, bool) for v in (mantri_2026_available, stmn2_aso_available, u7smopt_available)):
        raise ValueError("Availability flags must be booleans.")
    return (
        UnresolvedDimensionEntry(
            dimension="mantri_2026_atlas",
            status="RESOLVED" if mantri_2026_available else "UNRESOLVED",
            measured_metric="single_cell_long_read_offtarget_atlas",
            value="AVAILABLE" if mantri_2026_available else MANTRI_2026_STATUS,
            mitigation_milestone="M18B+",
            notes=(
                "Mantri et al. 2026 human multi-tissue scLR atlas is controlled-access; public GTEx (54 tissues) + "
                "HPA + gnomAD + gencode.v44 splice-proximity safety screen used with zero synthetic scLR imputation."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="stmn2_steric_aso_panels",
            status="RESOLVED" if stmn2_aso_available else "UNRESOLVED",
            measured_metric="stmn2_cryptic_exon2a_aso_enrichment",
            value="AVAILABLE" if stmn2_aso_available else "UNRESOLVED / Proprietary-or-Unavailable",
            mitigation_milestone="M18B+",
            notes=(
                "STMN2 steric ASO sequence panels (Baughn 2023 Science, Guo 2026 Sci. Transl. Med.) are "
                "proprietary/gated or available only upon request; disclosed honestly with zero synthetic imputation."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="u7smopt_multiplexed_panels",
            status="RESOLVED" if u7smopt_available else "UNRESOLVED",
            measured_metric="u7smopt_multiplexed_snrna_rescue",
            value="AVAILABLE" if u7smopt_available else "UNRESOLVED / Proprietary-or-Unavailable",
            mitigation_milestone="M18B+",
            notes=(
                "Multiplexed U7smOPT snRNA panels (Mehta 2025 bioRxiv, Gomberg 2025 bioRxiv) are non-peer-reviewed "
                "preprints without open tabulated guide sequences; disclosed honestly with zero synthetic imputation."
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Sub-Gate Anti-Rubber-Stamp Evaluators (G-S5A.1 .. G-S5A.5)
# ---------------------------------------------------------------------------


def _check_unresolved_disclosures(entries: Sequence[UnresolvedDimensionEntry]) -> bool:
    has_mantri = False
    has_stmn2 = False
    has_u7 = False
    for entry in entries:
        if entry.status != "UNRESOLVED":
            continue
        blob = f"{entry.dimension} {entry.value} {entry.notes}".lower()
        has_mantri = has_mantri or ("mantri" in blob)
        has_stmn2 = has_stmn2 or ("stmn2" in blob)
        has_u7 = has_u7 or ("u7smopt" in blob)
    return has_mantri and has_stmn2 and has_u7


def _hashes_match(actual: object, expected: object) -> bool:
    return _non_empty_str(actual) and _non_empty_str(expected) and actual == expected


def _enforce_hard_governance_invariants(
    *,
    eval_mode: EvalModeGS5A,
    dev_holdout_preflight: DevHoldoutPreflightMetrics,
    safety_summary: MultiTissueSafetySummary,
    governance_audit: Stage5AGovernanceAudit,
    alphagenome_posthoc: AlphaGenomePostHocComparison,
    unresolved: Sequence[UnresolvedDimensionEntry],
    test_receipt: SingleTouchTestReceipt | None,
) -> None:
    ast_a = governance_audit.ast_audit
    checks: tuple[tuple[bool, str], ...] = (
        (
            ast_a.passed is True and len(ast_a.violations) == 0,
            f"zero_leakage_ast failed (passed={ast_a.passed}, n_violations={len(ast_a.violations)})",
        ),
        (governance_audit.allow_training_on_eval_only_outputs is False, "allow_training_on_eval_only_outputs must be False"),
        (
            _is_int_eq(governance_audit.d037_confirmation_chroms_in_fit, 0),
            f"d037_confirmation_chroms_in_fit={governance_audit.d037_confirmation_chroms_in_fit} != 0",
        ),
        (governance_audit.gse245324_local_touched is False, "gse245324_local_touched must be False"),
        (
            _is_int_eq(governance_audit.k562_treated_rows_in_fit, 0),
            f"k562_treated_rows_in_fit={governance_audit.k562_treated_rows_in_fit} != 0",
        ),
        (governance_audit.lim2020_cd274_chr9_blind_eval_only is True, "lim2020_cd274_chr9_blind_eval_only must be True"),
        (
            _hashes_match(governance_audit.benchmark_source_hash, governance_audit.expected_benchmark_source_hash),
            f"benchmark_source_hash mismatch ({governance_audit.benchmark_source_hash!r} != {governance_audit.expected_benchmark_source_hash!r})",
        ),
        (
            _hashes_match(governance_audit.vault_seal_sha256, governance_audit.expected_vault_seal_sha256),
            f"vault_seal_sha256 mismatch ({governance_audit.vault_seal_sha256!r} != {governance_audit.expected_vault_seal_sha256!r})",
        ),
        (
            eval_mode != "dev_only" or _is_int_eq(dev_holdout_preflight.vault_reads_count, 0),
            f"vault_reads_count={dev_holdout_preflight.vault_reads_count} > 0 in dev_only preflight mode",
        ),
        (
            alphagenome_posthoc.usage_policy == "EVAL_ONLY_NEVER_TRAIN",
            f"alphagenome_posthoc.usage_policy={alphagenome_posthoc.usage_policy!r} != EVAL_ONLY_NEVER_TRAIN",
        ),
        (
            safety_summary.mantri_2026_status == MANTRI_2026_STATUS,
            f"safety_summary.mantri_2026_status={safety_summary.mantri_2026_status!r} != {MANTRI_2026_STATUS!r}",
        ),
        (
            _check_unresolved_disclosures(unresolved),
            "missing required UNRESOLVED disclosures (mantri_2026_atlas, STMN2, U7smOPT)",
        ),
        (
            test_receipt is None or test_receipt.confirmation_locked_touched is False,
            "test_receipt.confirmation_locked_touched must be False",
        ),
    )
    breaches = [msg for ok, msg in checks if not ok]
    if breaches:
        raise Stage5AGovernanceViolationError("Stage5AGovernanceViolationError: " + "; ".join(breaches))


def _check_gs5a_1(audit: CisAdapterAuditReport, eff: GateGS5AConfig) -> bool:
    rel_ok = all(_lt_f(v, eff.max_rel_l2) for v in (audit.rel_l2_m, audit.rel_l2_P, audit.rel_l2_psi))
    swap_ok = all(
        _lt_f(v, eff.max_swap_err)
        for v in (audit.max_abs_swap_err_m, audit.max_abs_swap_err_P, audit.max_abs_swap_err_psi)
    )
    return all((
        audit.all_finite is True,
        audit.is_qssa is False,
        rel_ok,
        _lt_f(audit.max_alpha_conservation_err, eff.max_flux_err),
        _lt_f(audit.null_max_abs_diff, eff.max_null_diff),
        swap_ok,
        _ge_f(audit.min_m, 0.0),
        _ge_f(audit.min_P, 0.0),
    ))


def _check_gs5a_2(dev: DevHoldoutPreflightMetrics, eff: GateGS5AConfig) -> bool:
    return all((
        _is_int_eq(dev.vault_reads_count, 0),
        _is_int_ge(dev.n_pooled, 1),
        _is_int_ge(dev.n_h6, 1),
        _is_int_ge(dev.n_k562, 1),
        _ge_f(dev.pooled_coverage, eff.min_dev_holdout_coverage),
        _ge_f(dev.h6_coverage, eff.min_dev_holdout_coverage),
        _ge_f(dev.k562_coverage, eff.min_dev_holdout_coverage),
        _in_closed_unit(dev.pooled_retained_precision),
        _in_rho_range(dev.pooled_spearman_rho),
        _in_rho_range(dev.h6_spearman_rho),
        _in_rho_range(dev.k562_spearman_rho),
        dev.hard_abstain_ok is True,
        _gt_f(dev.delta_rho_vs_zero_fb, 0.0),
        _gt_f(dev.delta_rho_vs_zero_fb_ci95_lo, 0.0),
        _gt_f(dev.delta_rho_vs_static_comp, 0.0),
        _gt_f(dev.delta_rho_vs_static_comp_ci95_lo, 0.0),
        _gt_f(dev.delta_rho_vs_sign_shuffled, 0.0),
        _gt_f(dev.delta_rho_vs_sign_shuffled_ci95_lo, 0.0),
    ))


def _locate_blind_cohorts(
    blind_cohorts: Mapping[str, BlindCohortEvalMetrics],
) -> tuple[BlindCohortEvalMetrics | None, BlindCohortEvalMetrics | None]:
    lim_m: BlindCohortEvalMetrics | None = None
    keuss_m: BlindCohortEvalMetrics | None = None
    for key, metric in blind_cohorts.items():
        blob = f"{key} {metric.cohort_name}".lower()
        if lim_m is None and ("lim" in blob or "tango" in blob):
            lim_m = metric
        if keuss_m is None and ("keuss" in blob or "unc13a" in blob):
            keuss_m = metric
    return lim_m, keuss_m


def _receipt_is_valid(receipt: SingleTouchTestReceipt | None) -> bool:
    return (
        receipt is not None
        and receipt.confirmation_locked_touched is False
        and _non_empty_str(receipt.receipt_sha256)
        and _non_empty_str(receipt.manifest_sha256)
    )


def _check_blind_cohort_common_fin(m: BlindCohortEvalMetrics) -> bool:
    rhos = (
        m.spearman_rho_dynamic,
        m.spearman_rho_static_comp,
        m.spearman_rho_zero_fb,
        m.spearman_rho_sign_shuffled,
        m.spearman_rho_random_tiling,
    )
    return all((
        _is_int_ge(m.n_raw_targeting, 1),
        _is_int_ge(m.n_max_pack_indep, 1),
        all(_in_rho_range(r) for r in rhos),
        _in_closed_unit(m.prec_at_25pct_dynamic),
        _in_closed_unit(m.prec_at_25pct_random),
        isinstance(m.reliability_metrics, ReliabilityEvalMetrics),
        m.reliability_metrics.hard_abstain_ok is True,
    ))


def _check_gs5a_3_unblind(
    blind_cohorts: Mapping[str, BlindCohortEvalMetrics],
    test_receipt: SingleTouchTestReceipt | None,
    eff: GateGS5AConfig,
) -> bool:
    if not _receipt_is_valid(test_receipt):
        return False
    lim_m, keuss_m = _locate_blind_cohorts(blind_cohorts)
    if lim_m is None or keuss_m is None:
        return False

    lim_ok = all((
        _check_blind_cohort_common_fin(lim_m),
        _is_int_ge(lim_m.n_max_pack_indep, eff.min_lim2020_n_max_pack),
        lim_m.one_sided_fisher_p is not None and _in_closed_unit(lim_m.one_sided_fisher_p),
        lim_m.holm_adjusted_fisher_p is not None
        and _in_closed_unit(lim_m.holm_adjusted_fisher_p)
        and _lt_f(lim_m.holm_adjusted_fisher_p, eff.max_lim2020_holm_fisher_p),
        float(lim_m.spearman_rho_dynamic) > float(lim_m.spearman_rho_random_tiling),
        float(lim_m.prec_at_25pct_dynamic) > float(lim_m.prec_at_25pct_random),
        _gt_f(lim_m.reliability_metrics.precision_lift_vs_base, 0.0),
        _ge_f(lim_m.reliability_metrics.coverage, eff.min_blind_coverage),
    ))

    keuss_ok = all((
        _check_blind_cohort_common_fin(keuss_m),
        keuss_m.spatial_block_perm_p is not None and _in_closed_unit(keuss_m.spatial_block_perm_p),
        keuss_m.top_k_vs_nt_control_delta is not None and _is_finite_num(keuss_m.top_k_vs_nt_control_delta),
        keuss_m.tdp43_abundance_control_ok is True,
    ))
    return lim_ok and keuss_ok


def _check_gs5a_4(safety: MultiTissueSafetySummary) -> bool:
    return all((
        _is_int_eq(safety.n_retained_ineligible, 0),
        _is_int_ge(safety.n_screened, 0),
        _is_int_ge(safety.n_eligible, 0),
        _is_int_ge(safety.n_ineligible, 0),
        int(safety.n_eligible) + int(safety.n_ineligible) == int(safety.n_screened),
        safety.mantri_2026_status == MANTRI_2026_STATUS,
    ))


def _check_gs5a_5(
    eval_mode: EvalModeGS5A,
    test_receipt: SingleTouchTestReceipt | None,
) -> bool:
    if eval_mode == "single_touch_unblind" and not _receipt_is_valid(test_receipt):
        return False
    return True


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
    notes: Sequence[str] = (),
) -> GateGS5AReport:
    """Compute `R03`-honest `Gate G-S5A` verdict across `G-S5A.1`..`G-S5A.5` without relaxing any threshold."""
    if eval_mode not in _VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {sorted(_VALID_EVAL_MODES)}, got {eval_mode!r}.")

    eff = cfg if cfg is not None else GateGS5AConfig()
    ag_posthoc = (
        alphagenome_posthoc
        if alphagenome_posthoc is not None
        else AlphaGenomePostHocComparison(
            usage_policy="EVAL_ONLY_NEVER_TRAIN",
            status="NOT_RUN",
            n_loci_queried=0,
            summary_notes=("Post-hoc eval-only AlphaGenome Atlas AVI audit not run.",),
        )
    )
    unresolved = build_stage5a_unresolved_dimensions()

    _enforce_hard_governance_invariants(
        eval_mode=eval_mode,
        dev_holdout_preflight=dev_holdout_preflight,
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=ag_posthoc,
        unresolved=unresolved,
        test_receipt=test_receipt,
    )

    s1: SubgateStatusGS5A = "PASS" if _check_gs5a_1(cis_adapter_audit, eff) else "FAIL"
    s2: SubgateStatusGS5A = "PASS" if _check_gs5a_2(dev_holdout_preflight, eff) else "FAIL"
    s3: SubgateStatusGS5A = (
        "NOT_RUN"
        if eval_mode == "dev_only"
        else ("PASS" if _check_gs5a_3_unblind(blind_cohorts, test_receipt, eff) else "FAIL")
    )
    s4: SubgateStatusGS5A = "PASS" if _check_gs5a_4(safety_summary) else "FAIL"
    s5: SubgateStatusGS5A = "PASS" if _check_gs5a_5(eval_mode, test_receipt) else "FAIL"

    subgate_statuses: dict[str, SubgateStatusGS5A] = {
        "G-S5A.1": s1,
        "G-S5A.2": s2,
        "G-S5A.3": s3,
        "G-S5A.4": s4,
        "G-S5A.5": s5,
    }
    if eval_mode == "dev_only":
        required_pass = (s1, s2, s4, s5)
    else:
        required_pass = (s1, s2, s3, s4, s5)
    overall_status: GateStatus = "PASS" if all(st == "PASS" for st in required_pass) else "FAIL"

    return GateGS5AReport(
        schema_version=GATE_GS5A_SCHEMA_VERSION,
        eval_mode=eval_mode,
        overall_status=overall_status,
        subgate_statuses=subgate_statuses,
        cis_adapter_audit=cis_adapter_audit,
        dev_holdout_preflight=dev_holdout_preflight,
        blind_cohorts=dict(blind_cohorts),
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=ag_posthoc,
        unresolved_dimensions=unresolved,
        test_receipt=test_receipt,
        notes=tuple(str(n) for n in notes),
    )


# ---------------------------------------------------------------------------
# Canonical Serialization & Atomic Single-Touch Report Writer
# ---------------------------------------------------------------------------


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
    raise TypeError(f"Unsupported type for Gate G-S5A JSON serialization: {type(obj).__name__}")


def _canonical_json_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(_to_json_clean(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def gate_gs5a_report_to_dict(report: GateGS5AReport) -> dict[str, object]:
    """Serialize `GateGS5AReport` to a JSON-compatible dictionary."""
    converted = _to_json_clean(report)
    if not isinstance(converted, dict):
        raise TypeError(f"Expected dict from GateGS5AReport serialization, got {type(converted).__name__}")
    return converted


def write_single_touch_gs5a_report(
    report: GateGS5AReport,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS5AReport` JSON; raises `Stage5ASingleTouchGuardError` if `single_touch_unblind` exists."""
    out = Path(output_path)
    if report.eval_mode == "single_touch_unblind" and out.exists():
        raise Stage5ASingleTouchGuardError(
            f"Stage5ASingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S5A report at {out}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            gate_gs5a_report_to_dict(report),
            indent=2,
            sort_keys=True,
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    )
    fd, tmp_name = tempfile.mkstemp(dir=str(out.parent), prefix=f".{out.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        if report.eval_mode == "single_touch_unblind":
            try:
                os.link(tmp_path, out)
            except FileExistsError as exc:
                raise Stage5ASingleTouchGuardError(
                    f"Stage5ASingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S5A report at {out}"
                ) from exc
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out
