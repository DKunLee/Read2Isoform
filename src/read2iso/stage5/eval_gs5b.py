"""Strict, `R03`-honest dual-stratum `Gate G-S5B` evaluator & single-touch report writer (`M18B-T4`, `D037`/`D038`/`D051`).

Executes non-relaxed `Gate G-S5B` verification across 3 sub-gates (`G-S5B.1`, `G-S5B.2`, `G-S5B.3`):
  - `G-S5B.1` (Stratum A — Quantitative Paired Surface-Antigen Concordance): Gene-disjoint blind
    LR-CITE-seq / surfaceome cohorts (`>= 12` genes; `0` Dev-Union, `0` `D037`, `0` circular labels)
    beating `gene_expr_only`, `unoriented_stage3`, and `shuffled_topology` with gene-cluster paired
    bootstrap `95% CI_lo > 0`, `coverage >= 0.70`, and `n_silent_zero_fills == 0`.
  - `G-S5B.2` (Stratum B — Clinical CAR-T Epitope-Loss & Soluble-Decoy Discrimination): Gene-disjoint
    clinical CAR-T targets (`PTPRC` excluded; `>= 10` modeled TM + GPI-anchored `GPC3` abstention-honesty
    test) clearing `AUROC_oriented >= 0.80` & `AUROC_dsol >= 0.80` with gene-cluster bootstrap
    `95% CI_lo > 0` vs. all comparators.
  - `G-S5B.3` (Disaggregated Safety Cards, Governance Firewall, & `M18B-R12` Lean 4 Proofs):
    `100%` disaggregated `GTEx v10`/`HPA`/`OpenTargets` safety cards (`scalar_collapse_forbidden=True`),
    AST zero-leakage audit, unchanged `benchmark.source_hash()`, verified SHA-256 `vault_seal_sha256` &
    overwrite-refusing `SingleTouchTestReceipt`, verified `M18B-R12` Lean 4 + permutation-invariance
    audit (`<= 1e-12`), and explicit `UNRESOLVED`/`DEFERRED` disclosures.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import random
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Literal, TypeGuard

import numpy as np

from read2iso.stage2.eval_gs2 import GateStatus, SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage5.cart_safety import CART_MANTRI_2026_STATUS, CartSafetyAuditSummary
from read2iso.stage5.eval_gs5a import ZeroLeakageAstAudit
from read2iso.stage5.membrane_topology import (
    TOPOLOGY_INVARIANCE_TOL,
    AbstentionAccounting,
    TopologyPermutationAudit,
)

GATE_GS5B_SCHEMA_VERSION: int = 1
STAGE5B_BANNED_IMPORT_TOKENS: tuple[str, ...] = (
    "alphagenome",
    "alphagenome_atlas",
    "alphagenome_2",
    "alphafold3",
    "af3",
)
EXPECTED_BENCHMARK_SOURCE_HASH: str = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"
DEV_UNION_EXCLUDED_GENES: frozenset[str] = frozenset(
    {
        "CD19",
        "CD22",
        "CD33",
        "CTLA4",
        "MSLN",
        "PTPRC",
        "CD79B",
        "TFRC",
        "CD47",
        "CD52",
    }
)
D037_EXCLUDED_CHROMS: frozenset[str] = frozenset({"chr8", "chr9", "chr18", "8", "9", "18"})
D037_M02_REPORTING_GENES: frozenset[str] = frozenset(
    {
        "CALM2",
        "CSDE1",
        "GABARAPL2",
        "GABRB3",
        "HNRNPF",
        "HNRNPH3",
        "MDH2",
        "MTHFD2",
        "NARS1",
        "PEG10",
        "PSAT1",
        "SH3BGRL3",
        "SLC25A4",
        "SMARCB1",
        "SNHG6",
        "UBE2D2",
        "UQCRH",
        "VAPA",
        "WSB1",
        "XRCC6",
    }
)

_D037_M02_REPORTING_ENSEMBL_BASE: frozenset[str] = frozenset(
    {
        "ENSG00000009307",
        "ENSG00000034713",
        "ENSG00000065911",
        "ENSG00000096746",
        "ENSG00000099956",
        "ENSG00000101558",
        "ENSG00000109046",
        "ENSG00000131508",
        "ENSG00000134440",
        "ENSG00000135069",
        "ENSG00000142669",
        "ENSG00000143933",
        "ENSG00000146701",
        "ENSG00000151729",
        "ENSG00000166206",
        "ENSG00000169813",
        "ENSG00000173660",
        "ENSG00000196419",
        "ENSG00000242265",
        "ENSG00000245910",
    }
)
_D037_EXCLUDED_CHROMS_LOWER: frozenset[str] = frozenset(c.lower() for c in D037_EXCLUDED_CHROMS)
_CIRCULAR_PROVENANCE_KEYWORDS: tuple[str, ...] = (
    "uniprot",
    "annotation",
    "predicted",
    "tm_derived",
    "circular",
    "synthetic",
    "in_silico",
)
_EXEMPT_GOV_ASSIGN_NAMES: frozenset[str] = frozenset({"STAGE5B_BANNED_IMPORT_TOKENS"})
_EXEMPT_DISCLOSURE_FUNC: str = "build_stage5b_unresolved_dimensions"
_UNRESOLVED_ENTRY_CLASS: str = "UnresolvedDimensionEntry"
_REQUIRED_STRATUM_A_BASELINES: tuple[str, ...] = (
    "gene_expr_only",
    "unoriented_stage3",
    "shuffled_topology",
)
_REQUIRED_STRATUM_B_EPITOPE_BASELINES: tuple[str, ...] = (
    "gene_expr_only",
    "unoriented_stage3",
    "shuffled_topology",
)
_REQUIRED_STRATUM_B_DSOL_BASELINES: tuple[str, ...] = (
    "unoriented_stage3_tm_loss",
    "shuffled_topology",
)
_VALID_EVAL_MODES: frozenset[str] = frozenset({"dev_only", "single_touch_unblind"})

EvalModeGS5B = Literal["dev_only", "single_touch_unblind"]

__all__ = [
    "D037_EXCLUDED_CHROMS",
    "D037_M02_REPORTING_GENES",
    "DEV_UNION_EXCLUDED_GENES",
    "EXPECTED_BENCHMARK_SOURCE_HASH",
    "GATE_GS5B_SCHEMA_VERSION",
    "STAGE5B_BANNED_IMPORT_TOKENS",
    "BootstrapLiftSummary",
    "EvalModeGS5B",
    "GateGS5BConfig",
    "GateGS5BReport",
    "Stage5BGovernanceAudit",
    "Stage5BGovernanceViolationError",
    "Stage5BSingleTouchGuardError",
    "StratumAConcordanceMetrics",
    "StratumBClinicalEscapeMetrics",
    "audit_stage5b_zero_leakage_ast",
    "build_stage5b_unresolved_dimensions",
    "compute_gene_cluster_bootstrap_lift",
    "compute_vault_seal_sha256",
    "evaluate_gate_gs5b",
    "gate_gs5b_report_to_dict",
    "validate_gene_disjoint_and_d037",
    "write_single_touch_gs5b_report",
]


class Stage5BSingleTouchGuardError(RuntimeError):
    """Raised when attempting to overwrite an existing single-touch `Gate G-S5B` unblinded report."""


class Stage5BGovernanceViolationError(RuntimeError):
    """Raised when a hard governance invariant (`D037`, `DEV_UNION`, circularity, AST, vault seal) fails."""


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


def _le_f(value: object, threshold: float) -> bool:
    return _is_finite_num(value) and float(value) <= threshold


def _non_empty_str(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GateGS5BConfig:
    """Non-relaxed `Gate G-S5B` acceptance thresholds (`M18B`, `D051`, `R03`-honest)."""

    min_stratum_a_genes: int = 12
    min_stratum_a_coverage: float = 0.70
    min_stratum_b_modeled_targets: int = 10
    min_stratum_b_epitope_auroc: float = 0.80
    min_stratum_b_dsol_auroc: float = 0.80
    require_gpc3_gpi_abstention: bool = True
    max_permutation_err: float = TOPOLOGY_INVARIANCE_TOL
    n_bootstrap: int = 2000
    seed: int = 20261214

    def __post_init__(self) -> None:
        for name in ("min_stratum_a_genes", "min_stratum_b_modeled_targets", "n_bootstrap"):
            val = getattr(self, name)
            if not _is_int_ge(val, 1):
                raise ValueError(f"{name} must be an int >= 1, got {val!r}.")
        for name in (
            "min_stratum_a_coverage",
            "min_stratum_b_epitope_auroc",
            "min_stratum_b_dsol_auroc",
        ):
            val = getattr(self, name)
            if not (_gt_f(val, 0.0) and float(val) <= 1.0):
                raise ValueError(f"{name} must be finite in (0.0, 1.0], got {val!r}.")
        if not isinstance(self.require_gpc3_gpi_abstention, bool):
            raise ValueError(
                f"require_gpc3_gpi_abstention must be a bool, got {type(self.require_gpc3_gpi_abstention).__name__}."
            )
        if not _gt_f(self.max_permutation_err, 0.0):
            raise ValueError(f"max_permutation_err must be finite and > 0, got {self.max_permutation_err!r}.")
        if isinstance(self.seed, bool) or not isinstance(self.seed, (int, np.integer)):
            raise ValueError(f"seed must be an int, got {self.seed!r}.")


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


# ---------------------------------------------------------------------------
# AST Zero-Leakage Audit
# ---------------------------------------------------------------------------


def _match_stage5b_banned_tokens(
    text: str,
    norm_tokens: Sequence[tuple[str, str]],
) -> list[str]:
    low = text.lower()
    compact = low.replace("_", "").replace("-", "")
    matched: list[str] = []
    for raw_tok, compact_tok in norm_tokens:
        if len(raw_tok) >= 4:
            if raw_tok in low or (compact_tok and compact_tok in compact):
                matched.append(raw_tok)
        else:
            if (
                low == raw_tok
                or low.startswith(raw_tok)
                or low.endswith(raw_tok)
                or re.search(rf"(?:^|[^a-z0-9]){re.escape(raw_tok)}(?:$|[^a-z0-9])", low) is not None
            ):
                matched.append(raw_tok)
    return matched


def _collect_str_constant_ids_in_subtree(node: ast.AST) -> set[int]:
    return {
        id(child)
        for child in ast.walk(node)
        if isinstance(child, ast.Constant) and isinstance(child.value, str)
    }


def _assignment_target_names(node: ast.Assign | ast.AnnAssign) -> set[str]:
    if isinstance(node, ast.AnnAssign):
        return {node.target.id} if isinstance(node.target, ast.Name) else set()
    return {tgt.id for tgt in node.targets if isinstance(tgt, ast.Name)}


def _is_pure_literal_ast(node: ast.AST) -> bool:
    return not any(isinstance(sub, ast.Call) for sub in ast.walk(node))


def _collect_unresolved_entry_str_ids(func_node: ast.FunctionDef) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(func_node):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == _UNRESOLVED_ENTRY_CLASS:
            for kw in node.keywords:
                if _is_pure_literal_ast(kw.value):
                    ids.update(_collect_str_constant_ids_in_subtree(kw.value))
    return ids


def _collect_exempt_string_ids(tree: ast.AST, path: Path) -> set[int]:
    exempt: set[int] = set()
    is_eval_gs5b = path.name == "eval_gs5b.py"
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body:
                first = node.body[0]
                if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
                    exempt.add(id(first.value))
            if is_eval_gs5b and isinstance(node, ast.FunctionDef) and node.name == _EXEMPT_DISCLOSURE_FUNC:
                exempt.update(_collect_unresolved_entry_str_ids(node))
        elif is_eval_gs5b and isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
            if (_assignment_target_names(node) & _EXEMPT_GOV_ASSIGN_NAMES) and _is_pure_literal_ast(node.value):
                exempt.update(_collect_str_constant_ids_in_subtree(node.value))
    return exempt


def _extract_stage5b_node_targets(node: ast.AST, exempt_str_ids: set[int]) -> list[tuple[str, str]]:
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
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in exempt_str_ids:
        return [("string", node.value)]
    return []


def _audit_single_stage5b_file(
    path: Path,
    norm_tokens: Sequence[tuple[str, str]],
) -> list[str]:
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(path))
    except SyntaxError as exc:
        lineno = exc.lineno if exc.lineno is not None else 0
        return [f"{path}:{lineno}: syntax_error: {exc.msg}"]

    exempt_str_ids = _collect_exempt_string_ids(tree, path)
    raw_hits: list[tuple[int, int, str]] = []
    for node in ast.walk(tree):
        lineno = int(getattr(node, "lineno", 0))
        col = int(getattr(node, "col_offset", 0))
        for kind, detail in _extract_stage5b_node_targets(node, exempt_str_ids):
            matched = _match_stage5b_banned_tokens(detail, norm_tokens)
            if matched:
                tok_str = ",".join(matched)
                raw_hits.append((lineno, col, f"{path}:{lineno}: {kind} {detail!r} matched [{tok_str}]"))

    raw_hits.sort(key=lambda item: (item[0], item[1], item[2]))
    return list(dict.fromkeys(msg for _, _, msg in raw_hits))


def audit_stage5b_zero_leakage_ast(
    source_paths: Sequence[str | Path],
    *,
    banned_tokens: Sequence[str] = STAGE5B_BANNED_IMPORT_TOKENS,
) -> ZeroLeakageAstAudit:
    """Parse Python AST of `source_paths` and flag any import/attribute/call matching `banned_tokens`."""
    cleaned_tokens = tuple(tok.strip().lower() for tok in banned_tokens if isinstance(tok, str) and tok.strip())
    if not cleaned_tokens:
        raise ValueError("banned_tokens must contain at least one non-empty string.")
    norm_tokens = tuple((tok, tok.replace("_", "").replace("-", "")) for tok in cleaned_tokens)

    audited: list[str] = []
    violations: list[str] = []
    for raw_path in source_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Source file for Stage 5B zero-leakage AST audit not found: {path}")
        audited.append(str(path))
        violations.extend(_audit_single_stage5b_file(path, norm_tokens))

    return ZeroLeakageAstAudit(
        audited_files=tuple(audited),
        banned_tokens=cleaned_tokens,
        violations=tuple(violations),
        passed=(len(violations) == 0),
    )


# ---------------------------------------------------------------------------
# Anti-Leakage, Bootstrap, Vault Seal, and Unresolved Disclosure Helpers
# ---------------------------------------------------------------------------


def _is_d037_gene(raw_gene: str) -> bool:
    norm = raw_gene.strip().upper()
    if not norm:
        return False
    if norm in D037_M02_REPORTING_GENES:
        return True
    base = norm.split(".", 1)[0]
    return base in _D037_M02_REPORTING_ENSEMBL_BASE


def _is_d037_chrom(raw_chrom: str) -> bool:
    norm = raw_chrom.strip().lower()
    return norm in _D037_EXCLUDED_CHROMS_LOWER


def _is_circular_provenance(raw_prov: str) -> bool:
    low = raw_prov.strip().lower()
    if not low:
        return False
    norm = low.replace("-", "_").replace(" ", "_")
    return any(kw in low or kw in norm for kw in _CIRCULAR_PROVENANCE_KEYWORDS)


def validate_gene_disjoint_and_d037(
    *,
    gene_symbols: Sequence[str],
    chromosomes: Sequence[str],
    label_provenances: Sequence[str],
    allow_dev_union: bool = False,
) -> tuple[int, int, int]:
    """Return `(dev_union_overlap_count, d037_leak_count, circular_label_count)` for an evaluation cohort."""
    if not isinstance(allow_dev_union, bool):
        raise ValueError(f"allow_dev_union must be a bool, got {type(allow_dev_union).__name__}.")
    if not (len(gene_symbols) == len(chromosomes) == len(label_provenances)):
        raise ValueError(
            "gene_symbols, chromosomes, and label_provenances must have equal lengths; "
            f"got {len(gene_symbols)}, {len(chromosomes)}, {len(label_provenances)}."
        )

    dev_union_overlap_count = (
        0
        if allow_dev_union
        else sum(1 for g in gene_symbols if str(g).strip().upper() in DEV_UNION_EXCLUDED_GENES)
    )

    d037_leak_count = sum(
        1
        for g, c in zip(gene_symbols, chromosomes, strict=True)
        if _is_d037_gene(str(g)) or _is_d037_chrom(str(c))
    )

    circular_label_count = sum(1 for prov in label_provenances if _is_circular_provenance(str(prov)))
    return int(dev_union_overlap_count), int(d037_leak_count), int(circular_label_count)


def compute_gene_cluster_bootstrap_lift(
    cluster_ids: Sequence[str],
    oriented_scores: Sequence[float],
    baseline_scores: Sequence[float],
    *,
    comparator_name: str,
    n_bootstrap: int = 2000,
    seed: int = 20261214,
) -> BootstrapLiftSummary:
    """Compute paired gene-cluster bootstrap `95% CI` for `mean(oriented) - mean(baseline)`."""
    if not _non_empty_str(comparator_name):
        raise ValueError(f"comparator_name must be a non-empty string, got {comparator_name!r}.")
    if not _is_int_ge(n_bootstrap, 1):
        raise ValueError(f"n_bootstrap must be an int >= 1, got {n_bootstrap!r}.")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError(f"seed must be an int, got {seed!r}.")

    n_obs = len(cluster_ids)
    if n_obs == 0:
        raise ValueError("cluster_ids, oriented_scores, and baseline_scores must be non-empty.")
    if len(oriented_scores) != n_obs or len(baseline_scores) != n_obs:
        raise ValueError(
            f"Input length mismatch: cluster_ids={n_obs}, "
            f"oriented_scores={len(oriented_scores)}, baseline_scores={len(baseline_scores)}."
        )

    diffs_by_cluster: dict[str, list[float]] = defaultdict(list)
    all_diffs: list[float] = []
    for idx, (cid, raw_o, raw_b) in enumerate(zip(cluster_ids, oriented_scores, baseline_scores, strict=True)):
        if not _non_empty_str(cid):
            raise ValueError(f"cluster_ids[{idx}] must be a non-empty string, got {cid!r}.")
        if not _is_finite_num(raw_o):
            raise ValueError(f"oriented_scores[{idx}] must be a finite float, got {raw_o!r}.")
        if not _is_finite_num(raw_b):
            raise ValueError(f"baseline_scores[{idx}] must be a finite float, got {raw_b!r}.")
        diff = float(raw_o) - float(raw_b)
        diffs_by_cluster[cid.strip()].append(diff)
        all_diffs.append(diff)

    sorted_clusters = sorted(diffs_by_cluster.keys())
    n_clusters = len(sorted_clusters)
    cluster_sums = [math.fsum(diffs_by_cluster[c]) for c in sorted_clusters]
    cluster_counts = [len(diffs_by_cluster[c]) for c in sorted_clusters]

    delta_point = math.fsum(all_diffs) / float(n_obs)
    rng = random.Random(int(seed))
    boot_deltas = np.empty(int(n_bootstrap), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        total_diff = 0.0
        total_cnt = 0
        for _ in range(n_clusters):
            c_idx = rng.randrange(n_clusters)
            total_diff += cluster_sums[c_idx]
            total_cnt += cluster_counts[c_idx]
        boot_deltas[b] = total_diff / float(total_cnt)

    ci95_lo = float(np.quantile(boot_deltas, 0.025))
    ci95_hi = float(np.quantile(boot_deltas, 0.975))
    return BootstrapLiftSummary(
        comparator_name=comparator_name.strip(),
        delta_point=float(delta_point),
        ci95_lo=ci95_lo,
        ci95_hi=ci95_hi,
        n_clusters=n_clusters,
        n_bootstrap=int(n_bootstrap),
        ci95_strictly_positive=bool(ci95_lo > 0.0),
    )


def compute_vault_seal_sha256(vault_dir: str | Path) -> str:
    """Compute deterministic SHA-256 over sorted relative file paths and contents under `vault_dir`."""
    root = Path(vault_dir)
    if not root.exists():
        raise FileNotFoundError(f"Vault directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Vault path is not a directory: {root}")

    files = sorted(
        (p for p in root.rglob("*") if p.is_file()),
        key=lambda p: p.relative_to(root).as_posix(),
    )
    hasher = hashlib.sha256()
    for file_path in files:
        rel_bytes = file_path.relative_to(root).as_posix().encode("utf-8")
        content = file_path.read_bytes()
        hasher.update(f"FILE:{len(rel_bytes)}:".encode("ascii"))
        hasher.update(rel_bytes)
        hasher.update(f":SIZE:{len(content)}:".encode("ascii"))
        hasher.update(content)
        hasher.update(b"\n")
    return hasher.hexdigest()


def build_stage5b_unresolved_dimensions(
    *,
    mantri_2026_available: bool = False,
) -> tuple[UnresolvedDimensionEntry, ...]:
    """Build explicit `UNRESOLVED`/`DEFERRED` entries (`mantri_2026_atlas`, `Boltz-2` Track 5B-2, `M18A` cis bridge)."""
    if not isinstance(mantri_2026_available, bool):
        raise ValueError(f"mantri_2026_available must be a bool, got {type(mantri_2026_available).__name__}.")
    return (
        UnresolvedDimensionEntry(
            dimension="mantri_2026_atlas",
            status="RESOLVED" if mantri_2026_available else "UNRESOLVED",
            measured_metric="single_cell_long_read_offtarget_atlas",
            value="AVAILABLE" if mantri_2026_available else CART_MANTRI_2026_STATUS,
            mitigation_milestone="M18C+",
            notes=(
                "Mantri et al. 2026 human multi-tissue scLR atlas is controlled-access (DTA-gated); "
                "disaggregated public GTEx v10 (54 tissues) + HPA + OpenTargets CAR-T safety cards used "
                "with zero synthetic scLR imputation."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="track_5b2_u1_boltz2_glues",
            status="UNRESOLVED",
            measured_metric="u1_snrnp_bulged_a_ternary_docking_accuracy",
            value="DEFERRED to M18C (fr_m18b-u1-boltz2-ternary_9905faa3)",
            mitigation_milestone="M18C",
            notes=(
                "Track 5B-2 (Boltz-2 U1 snRNP molecular glues) deferred to M18C under D051 after Spike 2 "
                "logged model_ceiling failure (mean_c_bulge=0.0000, 93.34% RNA-groove hallucination despite "
                "ipTM=0.8924); revisit with pocket-conditioned constraints and NMR-guided docking."
            ),
        ),
        UnresolvedDimensionEntry(
            dimension="m18a_cis_motif_occlusion_bridge",
            status="UNRESOLVED",
            measured_metric="retrospective_gs5a3_cis_motif_occlusion_bridge",
            value="DEFERRED to M18C",
            mitigation_milestone="M18C",
            notes=(
                "Retrospective M18A G-S5A.3 cis-motif occlusion bridge deferred to M18C per D051 so "
                "Gate G-S5B remains 100% freshly blind."
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Sub-Gate Anti-Rubber-Stamp Evaluators (G-S5B.1, G-S5B.2, G-S5B.3)
# ---------------------------------------------------------------------------


def _lift_is_strictly_positive(
    lifts: Mapping[str, BootstrapLiftSummary],
    required_keys: Sequence[str],
) -> bool:
    if not isinstance(lifts, Mapping):
        return False
    for key in required_keys:
        summary = lifts.get(key)
        if not isinstance(summary, BootstrapLiftSummary):
            return False
        if not (
            _is_finite_num(summary.delta_point)
            and _gt_f(summary.ci95_lo, 0.0)
            and _ge_f(summary.ci95_hi, float(summary.ci95_lo))
            and _is_int_ge(summary.n_clusters, 1)
            and _is_int_ge(summary.n_bootstrap, 1)
            and summary.ci95_strictly_positive is True
        ):
            return False
    return True


def _abstention_is_honest(acc: AbstentionAccounting) -> bool:
    if not isinstance(acc, AbstentionAccounting):
        return False
    return all(
        (
            _is_int_ge(acc.n_total, 1),
            _is_int_eq(acc.n_silent_zero_fills, 0),
            acc.accounting_exact is True,
            _is_finite_num(acc.coverage),
            _is_finite_num(acc.abstention_rate),
            abs(float(acc.coverage) + float(acc.abstention_rate) - 1.0) <= 1e-9,
        )
    )


def _check_gs5b_1(stratum_a: StratumAConcordanceMetrics, eff: GateGS5BConfig) -> bool:
    return all(
        (
            _is_int_ge(stratum_a.n_gene_disjoint_genes, eff.min_stratum_a_genes),
            _is_int_ge(stratum_a.n_observations, 1),
            _is_int_eq(stratum_a.dev_union_overlap_count, 0),
            _is_int_eq(stratum_a.d037_leak_count, 0),
            _is_int_eq(stratum_a.circular_label_count, 0),
            _abstention_is_honest(stratum_a.abstention),
            _ge_f(stratum_a.abstention.coverage, eff.min_stratum_a_coverage),
            _lift_is_strictly_positive(stratum_a.spearman_lifts, _REQUIRED_STRATUM_A_BASELINES),
            _lift_is_strictly_positive(stratum_a.auroc_lifts, _REQUIRED_STRATUM_A_BASELINES),
            stratum_a.passed is True,
        )
    )


def _check_gs5b_2(stratum_b: StratumBClinicalEscapeMetrics, eff: GateGS5BConfig) -> bool:
    return all(
        (
            _is_int_ge(stratum_b.n_modeled_targets, eff.min_stratum_b_modeled_targets),
            _is_int_ge(stratum_b.n_gene_disjoint_targets, int(stratum_b.n_modeled_targets)),
            _is_int_eq(stratum_b.dev_union_overlap_count, 0),
            _is_int_eq(stratum_b.d037_leak_count, 0),
            _is_int_eq(stratum_b.circular_label_count, 0),
            _ge_f(stratum_b.epitope_auroc_oriented, eff.min_stratum_b_epitope_auroc),
            _ge_f(stratum_b.dsol_auroc_oriented, eff.min_stratum_b_dsol_auroc),
            _lift_is_strictly_positive(stratum_b.epitope_auroc_lifts, _REQUIRED_STRATUM_B_EPITOPE_BASELINES),
            _lift_is_strictly_positive(stratum_b.dsol_auroc_lifts, _REQUIRED_STRATUM_B_DSOL_BASELINES),
            (not eff.require_gpc3_gpi_abstention or stratum_b.gpc3_abstained_gpi is True),
            _abstention_is_honest(stratum_b.abstention),
            stratum_b.passed is True,
        )
    )


def _check_gs5b_3(
    *,
    eval_mode: EvalModeGS5B,
    safety_summary: CartSafetyAuditSummary,
    governance_audit: Stage5BGovernanceAudit,
    test_receipt: SingleTouchTestReceipt | None,
    eff: GateGS5BConfig,
) -> bool:
    tpa = governance_audit.topology_permutation_audit
    perm_errs_ok = (
        isinstance(tpa, TopologyPermutationAudit)
        and tpa.passed is True
        and all(
            _le_f(err, eff.max_permutation_err)
            for err in (
                tpa.max_abs_err_e_surf,
                tpa.max_abs_err_d_sol,
                tpa.max_abs_err_r_hidden,
                tpa.max_abs_err_a_eff,
                tpa.max_conservation_err,
            )
        )
    )
    receipt_ok = (
        (eval_mode != "single_touch_unblind" or test_receipt is not None)
        and (test_receipt is None or test_receipt.confirmation_locked_touched is False)
    )
    bench_ok = (
        _non_empty_str(governance_audit.benchmark_source_hash)
        and governance_audit.benchmark_source_hash == governance_audit.expected_benchmark_source_hash
        and governance_audit.benchmark_source_hash == EXPECTED_BENCHMARK_SOURCE_HASH
    )
    vault_seal_ok = (
        _non_empty_str(governance_audit.vault_seal_sha256)
        and governance_audit.vault_seal_sha256 == governance_audit.expected_vault_seal_sha256
    )
    return all(
        (
            isinstance(safety_summary, CartSafetyAuditSummary),
            safety_summary.passed is True,
            safety_summary.all_scalar_collapse_forbidden is True,
            _is_int_ge(safety_summary.n_targets_audited, 1),
            _is_int_eq(safety_summary.n_complete_cards, int(safety_summary.n_targets_audited)),
            safety_summary.mantri_2026_status == CART_MANTRI_2026_STATUS,
            governance_audit.ast_audit.passed is True,
            len(governance_audit.ast_audit.violations) == 0,
            governance_audit.allow_training_on_eval_only_outputs is False,
            _is_int_eq(governance_audit.d037_leak_count, 0),
            _is_int_eq(governance_audit.dev_union_overlap_count, 0),
            _is_int_eq(governance_audit.circular_label_count, 0),
            governance_audit.gse245324_local_touched is False,
            bench_ok,
            vault_seal_ok,
            governance_audit.lean_r12_supported is True,
            perm_errs_ok,
            (eval_mode != "dev_only" or _is_int_eq(governance_audit.vault_reads_count, 0)),
            receipt_ok,
            governance_audit.passed is True,
        )
    )


def evaluate_gate_gs5b(
    *,
    eval_mode: EvalModeGS5B,
    stratum_a: StratumAConcordanceMetrics,
    stratum_b: StratumBClinicalEscapeMetrics,
    safety_summary: CartSafetyAuditSummary,
    governance_audit: Stage5BGovernanceAudit,
    test_receipt: SingleTouchTestReceipt | None = None,
    cfg: GateGS5BConfig | None = None,
    notes: Sequence[str] = (),
) -> GateGS5BReport:
    """Compute `R03`-honest `Gate G-S5B` verdict across `G-S5B.1`, `G-S5B.2`, and `G-S5B.3`."""
    if eval_mode not in _VALID_EVAL_MODES:
        raise ValueError(f"eval_mode must be one of {sorted(_VALID_EVAL_MODES)}, got {eval_mode!r}.")

    eff = cfg if cfg is not None else GateGS5BConfig()
    unresolved = build_stage5b_unresolved_dimensions()

    s1: GateStatus = "PASS" if _check_gs5b_1(stratum_a, eff) else "FAIL"
    s2: GateStatus = "PASS" if _check_gs5b_2(stratum_b, eff) else "FAIL"
    s3: GateStatus = (
        "PASS"
        if _check_gs5b_3(
            eval_mode=eval_mode,
            safety_summary=safety_summary,
            governance_audit=governance_audit,
            test_receipt=test_receipt,
            eff=eff,
        )
        else "FAIL"
    )
    subgate_statuses: dict[str, GateStatus] = {
        "G-S5B.1": s1,
        "G-S5B.2": s2,
        "G-S5B.3": s3,
    }
    overall_status: GateStatus = "PASS" if (s1 == "PASS" and s2 == "PASS" and s3 == "PASS") else "FAIL"

    return GateGS5BReport(
        schema_version=GATE_GS5B_SCHEMA_VERSION,
        eval_mode=eval_mode,
        overall_status=overall_status,
        subgate_statuses=subgate_statuses,
        stratum_a=stratum_a,
        stratum_b=stratum_b,
        safety_summary=safety_summary,
        governance_audit=governance_audit,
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
    raise TypeError(f"Unsupported type for Gate G-S5B JSON serialization: {type(obj).__name__}")


def _canonical_json_sha256(payload: Mapping[str, object]) -> str:
    encoded = json.dumps(
        _to_json_clean(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def gate_gs5b_report_to_dict(report: GateGS5BReport) -> dict[str, object]:
    """Serialize `GateGS5BReport` to a JSON-compatible dictionary."""
    converted = _to_json_clean(report)
    if not isinstance(converted, dict):
        raise TypeError(f"Expected dict from GateGS5BReport serialization, got {type(converted).__name__}")
    return converted


def write_single_touch_gs5b_report(
    report: GateGS5BReport,
    output_path: str | Path,
) -> Path:
    """Atomically write `GateGS5BReport` JSON; raises `Stage5BSingleTouchGuardError` on unblinded overwrite."""
    out = Path(output_path)
    if report.eval_mode == "single_touch_unblind" and out.exists():
        raise Stage5BSingleTouchGuardError(
            f"Stage5BSingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S5B report at {out}"
        )

    out.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(
            gate_gs5b_report_to_dict(report),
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
                raise Stage5BSingleTouchGuardError(
                    f"Stage5BSingleTouchGuardError: refusing to overwrite existing single-touch Gate G-S5B report at {out}"
                ) from exc
            tmp_path.unlink(missing_ok=True)
        else:
            os.replace(tmp_path, out)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return out
