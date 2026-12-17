"""Blind unit tests for `read2iso.stage5.eval_gs5b` (`M18B-T2`).

Authored strictly from the frozen `src/read2iso/stage5/{__init__,eval_gs5b}.pyi`
public contracts and `docs/milestones/M18B-stage5b-secondary.md`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any, Literal, get_args, get_origin, get_type_hints

import pytest

import read2iso.stage5 as stage5_pkg
from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt
from read2iso.stage5.cart_safety import CART_MANTRI_2026_STATUS, CartSafetyAuditSummary
from read2iso.stage5.eval_gs5b import (
    D037_EXCLUDED_CHROMS,
    D037_M02_REPORTING_GENES,
    DEV_UNION_EXCLUDED_GENES,
    EXPECTED_BENCHMARK_SOURCE_HASH,
    GATE_GS5B_SCHEMA_VERSION,
    STAGE5B_BANNED_IMPORT_TOKENS,
    BootstrapLiftSummary,
    GateGS5BConfig,
    GateGS5BReport,
    Stage5BGovernanceAudit,
    Stage5BGovernanceViolationError,
    Stage5BSingleTouchGuardError,
    StratumAConcordanceMetrics,
    StratumBClinicalEscapeMetrics,
    audit_stage5b_zero_leakage_ast,
    build_stage5b_unresolved_dimensions,
    compute_gene_cluster_bootstrap_lift,
    compute_vault_seal_sha256,
    evaluate_gate_gs5b,
    gate_gs5b_report_to_dict,
    validate_gene_disjoint_and_d037,
    write_single_touch_gs5b_report,
)
from read2iso.stage5.membrane_topology import AbstentionAccounting, TopologyPermutationAudit

EXPECTED_DEV_UNION_10 = frozenset({"CD19", "CD22", "CD33", "CTLA4", "MSLN", "PTPRC", "CD79B", "TFRC", "CD47", "CD52"})
EXPECTED_FROZEN_BENCHMARK_HASH = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"
SAMPLE_VAULT_SEAL = "a" * 64


# ---------------------------------------------------------------------------
# Helpers for GateStatus normalization & valid synthetic Gate G-S5B inputs
# ---------------------------------------------------------------------------


def _status_token(status: object) -> str:
    return str(getattr(status, "value", status)).upper()


def _is_pass(status: object) -> bool:
    return _status_token(status) in {"PASS", "PASSED"}


def _is_fail(status: object) -> bool:
    return _status_token(status) in {"FAIL", "FAILED"}


def _make_receipt(vault_seal_sha256: str, report_path: Path) -> SingleTouchTestReceipt:
    """Construct a typed `SingleTouchTestReceipt` dynamically from its public dataclass fields."""
    hints: dict[str, Any] = {}
    try:
        hints = get_type_hints(SingleTouchTestReceipt)
    except (NameError, TypeError):
        hints = {}

    kwargs: dict[str, Any] = {}
    for field in dataclasses.fields(SingleTouchTestReceipt):
        if field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING:
            continue
        ann = hints.get(field.name, field.type)
        origin = get_origin(ann)
        name_l = field.name.lower()
        ann_str = str(ann)

        if origin is Literal:
            args = get_args(ann)
            kwargs[field.name] = args[0]
        elif ann is bool or "bool" in ann_str:
            is_negative = any(tok in name_l for tok in ("overwrit", "tamper", "leak", "fail", "violat", "corrupt", "touched"))
            kwargs[field.name] = not is_negative
        elif ann is int or ann_str.strip() == "int":
            kwargs[field.name] = 1
        elif ann is float or ann_str.strip() == "float":
            kwargs[field.name] = 1.0
        elif ann is Path or "Path" in ann_str:
            kwargs[field.name] = report_path
        elif origin in (tuple, list) or "tuple" in ann_str:
            kwargs[field.name] = ()
        elif origin is dict or "Mapping" in ann_str or "dict" in ann_str:
            kwargs[field.name] = {}
        elif any(tok in name_l for tok in ("time", "utc", "date", "created")):
            kwargs[field.name] = "2026-12-14T00:00:00Z"
        elif any(tok in name_l for tok in ("sha256", "hash", "digest", "seal")):
            kwargs[field.name] = vault_seal_sha256
        elif "path" in name_l:
            kwargs[field.name] = str(report_path)
        elif "mode" in name_l:
            kwargs[field.name] = "single_touch_unblind"
        else:
            kwargs[field.name] = "m18b_single_touch_receipt"
    return SingleTouchTestReceipt(**kwargs)


def _make_positive_lift(comparator_name: str, *, n_clusters: int = 14) -> BootstrapLiftSummary:
    return BootstrapLiftSummary(
        comparator_name=comparator_name,
        delta_point=0.18,
        ci95_lo=0.08,
        ci95_hi=0.28,
        n_clusters=n_clusters,
        n_bootstrap=2000,
        ci95_strictly_positive=True,
    )


def _make_nonpositive_lift(comparator_name: str, *, n_clusters: int = 14) -> BootstrapLiftSummary:
    return BootstrapLiftSummary(
        comparator_name=comparator_name,
        delta_point=0.03,
        ci95_lo=-0.04,
        ci95_hi=0.10,
        n_clusters=n_clusters,
        n_bootstrap=2000,
        ci95_strictly_positive=False,
    )


def _make_passing_stratum_a(**overrides: Any) -> StratumAConcordanceMetrics:
    base: dict[str, Any] = {
        "stratum_label": "stratum_a_gene_disjoint_blind",
        "n_gene_disjoint_genes": 15,
        "n_observations": 180,
        "dev_union_overlap_count": 0,
        "d037_leak_count": 0,
        "circular_label_count": 0,
        "macro_eff_spearman_oriented": 0.78,
        "macro_eff_spearman_gene_expr": 0.54,
        "macro_eff_spearman_unoriented_stage3": 0.61,
        "macro_eff_spearman_shuffled": 0.35,
        "macro_eff_auroc_oriented": 0.87,
        "macro_eff_auroc_gene_expr": 0.69,
        "macro_eff_auroc_unoriented_stage3": 0.74,
        "macro_eff_auroc_shuffled": 0.51,
        "spearman_lifts": {
            "gene_expr_only": _make_positive_lift("gene_expr_only", n_clusters=15),
            "unoriented_stage3": _make_positive_lift("unoriented_stage3", n_clusters=15),
            "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=15),
        },
        "auroc_lifts": {
            "gene_expr_only": _make_positive_lift("gene_expr_only", n_clusters=15),
            "unoriented_stage3": _make_positive_lift("unoriented_stage3", n_clusters=15),
            "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=15),
        },
        "abstention": AbstentionAccounting(
            n_total=18,
            n_modeled=15,
            n_abstained=3,
            n_abstained_gpi=1,
            n_abstained_unknown=2,
            coverage=15.0 / 18.0,
            abstention_rate=3.0 / 18.0,
            n_silent_zero_fills=0,
            accounting_exact=True,
        ),
        "patient_transfer_diagnostic": None,
        "passed": True,
    }
    base.update(overrides)
    return StratumAConcordanceMetrics(**base)


def _make_passing_stratum_b(**overrides: Any) -> StratumBClinicalEscapeMetrics:
    base: dict[str, Any] = {
        "stratum_label": "stratum_b_clinical_cart_blind",
        "n_gene_disjoint_targets": 12,
        "n_modeled_targets": 11,
        "dev_union_overlap_count": 0,
        "d037_leak_count": 0,
        "circular_label_count": 0,
        "epitope_auroc_oriented": 0.91,
        "epitope_auroc_gene_expr": 0.63,
        "epitope_auroc_unoriented_stage3": 0.72,
        "epitope_auroc_shuffled": 0.50,
        "epitope_auroc_lifts": {
            "gene_expr_only": _make_positive_lift("gene_expr_only", n_clusters=11),
            "unoriented_stage3": _make_positive_lift("unoriented_stage3", n_clusters=11),
            "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=11),
        },
        "dsol_auroc_oriented": 0.89,
        "dsol_auroc_unoriented_tm_loss": 0.68,
        "dsol_auroc_shuffled": 0.49,
        "dsol_auroc_lifts": {
            "unoriented_stage3_tm_loss": _make_positive_lift("unoriented_stage3_tm_loss", n_clusters=11),
            "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=11),
        },
        "gpc3_abstained_gpi": True,
        "abstention": AbstentionAccounting(
            n_total=12,
            n_modeled=11,
            n_abstained=1,
            n_abstained_gpi=1,
            n_abstained_unknown=0,
            coverage=11.0 / 12.0,
            abstention_rate=1.0 / 12.0,
            n_silent_zero_fills=0,
            accounting_exact=True,
        ),
        "passed": True,
    }
    base.update(overrides)
    return StratumBClinicalEscapeMetrics(**base)


def _make_passing_safety_summary(**overrides: Any) -> CartSafetyAuditSummary:
    base: dict[str, Any] = {
        "n_targets_audited": 27,
        "n_complete_cards": 27,
        "all_scalar_collapse_forbidden": True,
        "n_gtex_vital_organ_flagged": 6,
        "n_hpa_membrane_confirmed": 25,
        "n_opentargets_liability_flagged": 4,
        "mantri_2026_status": CART_MANTRI_2026_STATUS,
        "passed": True,
    }
    base.update(overrides)
    return CartSafetyAuditSummary(**base)


def _make_passing_governance(tmp_path: Path, **overrides: Any) -> Stage5BGovernanceAudit:
    clean_file = tmp_path / "clean_stage5b_mod.py"
    if not clean_file.exists():
        clean_file.write_text("import math\n\ndef f(x: float) -> float:\n    return math.fabs(x)\n")
    clean_ast = audit_stage5b_zero_leakage_ast([clean_file])
    base: dict[str, Any] = {
        "ast_audit": clean_ast,
        "allow_training_on_eval_only_outputs": False,
        "d037_leak_count": 0,
        "dev_union_overlap_count": 0,
        "circular_label_count": 0,
        "gse245324_local_touched": False,
        "benchmark_source_hash": EXPECTED_BENCHMARK_SOURCE_HASH,
        "expected_benchmark_source_hash": EXPECTED_BENCHMARK_SOURCE_HASH,
        "vault_seal_sha256": SAMPLE_VAULT_SEAL,
        "expected_vault_seal_sha256": SAMPLE_VAULT_SEAL,
        "vault_reads_count": 1,
        "lean_r12_supported": True,
        "topology_permutation_audit": TopologyPermutationAudit(
            n_permutations_tested=32,
            max_abs_err_e_surf=0.0,
            max_abs_err_d_sol=0.0,
            max_abs_err_r_hidden=0.0,
            max_abs_err_a_eff=0.0,
            max_conservation_err=0.0,
            passed=True,
        ),
        "passed": True,
    }
    base.update(overrides)
    return Stage5BGovernanceAudit(**base)


# ---------------------------------------------------------------------------
# 1. Governance Constants, Exceptions & Re-Exports
# ---------------------------------------------------------------------------


def test_governance_constants_and_reexports() -> None:
    assert isinstance(GATE_GS5B_SCHEMA_VERSION, int) and GATE_GS5B_SCHEMA_VERSION >= 1
    assert EXPECTED_BENCHMARK_SOURCE_HASH == EXPECTED_FROZEN_BENCHMARK_HASH

    # All 10 Step 2 dev-union genes unconditionally excluded (including PTPRC).
    assert isinstance(DEV_UNION_EXCLUDED_GENES, frozenset)
    assert len(DEV_UNION_EXCLUDED_GENES) == 10
    assert DEV_UNION_EXCLUDED_GENES == EXPECTED_DEV_UNION_10
    assert "PTPRC" in DEV_UNION_EXCLUDED_GENES

    # D037 confirmation chromosomes and M02 reporting genes locked out.
    assert {"chr8", "chr9", "chr18"}.issubset(D037_EXCLUDED_CHROMS)
    assert isinstance(D037_M02_REPORTING_GENES, frozenset)
    assert len(D037_M02_REPORTING_GENES) >= 20
    assert {"PSAT1", "VAPA", "SNHG6"}.issubset(D037_M02_REPORTING_GENES)

    # Banned eval-only / license-firewalled tokens.
    lower_tokens = " ".join(STAGE5B_BANNED_IMPORT_TOKENS).lower()
    assert "alphagenome" in lower_tokens
    assert "alphafold3" in lower_tokens

    assert issubclass(Stage5BSingleTouchGuardError, RuntimeError)
    assert issubclass(Stage5BGovernanceViolationError, RuntimeError)

    for symbol in (
        "GATE_GS5B_SCHEMA_VERSION",
        "STAGE5B_BANNED_IMPORT_TOKENS",
        "DEV_UNION_EXCLUDED_GENES",
        "D037_EXCLUDED_CHROMS",
        "D037_M02_REPORTING_GENES",
        "Stage5BSingleTouchGuardError",
        "Stage5BGovernanceViolationError",
        "GateGS5BConfig",
        "BootstrapLiftSummary",
        "StratumAConcordanceMetrics",
        "StratumBClinicalEscapeMetrics",
        "Stage5BGovernanceAudit",
        "GateGS5BReport",
        "audit_stage5b_zero_leakage_ast",
        "validate_gene_disjoint_and_d037",
        "compute_gene_cluster_bootstrap_lift",
        "compute_vault_seal_sha256",
        "build_stage5b_unresolved_dimensions",
        "evaluate_gate_gs5b",
        "gate_gs5b_report_to_dict",
        "write_single_touch_gs5b_report",
    ):
        assert hasattr(stage5_pkg, symbol), f"Missing stage5 re-export: {symbol}"


# ---------------------------------------------------------------------------
# 2. Gene-Disjoint, D037 & Anti-Circularity Guard (`validate_gene_disjoint_and_d037`)
# ---------------------------------------------------------------------------


def test_validate_gene_disjoint_and_d037_catches_all_leak_classes() -> None:
    # Clean gene-disjoint blind cohort passes with (0, 0, 0).
    clean = validate_gene_disjoint_and_d037(
        gene_symbols=["MS4A1", "TNFRSF17", "CD38", "ROR1", "GPRC5D"],
        chromosomes=["chr11", "chr16", "chr4", "chr1", "chr12"],
        label_provenances=[
            "LR-CITE-seq_ADT_FACS",
            "clinical_CART_flow_cytometry",
            "paired_RNA_surfaceome_MS",
            "ELISA_soluble_decoy_assay",
            "clinical_CART_epitope_loss_FACS",
        ],
    )
    assert clean == (0, 0, 0)

    # Dev-union overlap (explicitly testing PTPRC + CD19 + CD52).
    dev_overlap, d037_leaks, circular = validate_gene_disjoint_and_d037(
        gene_symbols=["PTPRC", "CD19", "CD52", "MS4A1"],
        chromosomes=["chr1", "chr16", "chr1", "chr11"],
        label_provenances=["FACS_flow_cytometry"] * 4,
    )
    assert dev_overlap == 3
    assert d037_leaks == 0
    assert circular == 0

    # D037 excluded chromosomes: chr8, chr9, chr18.
    dev_overlap, d037_leaks, circular = validate_gene_disjoint_and_d037(
        gene_symbols=["CD274", "PSCA", "CD72", "MS4A1"],
        chromosomes=["chr9", "chr8", "chr18", "chr11"],
        label_provenances=["LR-CITE-seq_ADT"] * 4,
    )
    assert dev_overlap == 0
    assert d037_leaks == 3
    assert circular == 0

    # D037 M02 reporting genes caught even when placed on non-D037 chromosomes.
    dev_overlap, d037_leaks, circular = validate_gene_disjoint_and_d037(
        gene_symbols=["PSAT1", "VAPA", "SNHG6", "MS4A1"],
        chromosomes=["chr1", "chr2", "chr3", "chr11"],
        label_provenances=["surfaceome_MS"] * 4,
    )
    assert dev_overlap == 0
    assert d037_leaks == 3
    assert circular == 0

    # Circular UniProt/TM/sequence-annotation labels caught.
    dev_overlap, d037_leaks, circular = validate_gene_disjoint_and_d037(
        gene_symbols=["MS4A1", "TNFRSF17", "CD38"],
        chromosomes=["chr11", "chr16", "chr4"],
        label_provenances=[
            "uniprot_tm_annotation",
            "uniprot_sequence_annotation",
            "clinical_FACS_epitope_loss",
        ],
    )
    assert dev_overlap == 0
    assert d037_leaks == 0
    assert circular == 2

    # Patient-transfer mode (`allow_dev_union=True`) still enforces D037 & anti-circularity.
    _, d037_pt, circ_pt = validate_gene_disjoint_and_d037(
        gene_symbols=["PTPRC", "CD274", "MS4A1"],
        chromosomes=["chr1", "chr9", "chr11"],
        label_provenances=["LR-CITE-seq_ADT", "LR-CITE-seq_ADT", "uniprot_tm_annotation"],
        allow_dev_union=True,
    )
    assert d037_pt == 1
    assert circ_pt == 1


def test_validate_gene_disjoint_and_d037_mismatched_lengths_raises() -> None:
    with pytest.raises(ValueError):
        validate_gene_disjoint_and_d037(
            gene_symbols=["MS4A1", "CD38"],
            chromosomes=["chr11"],
            label_provenances=["FACS", "FACS"],
        )


# ---------------------------------------------------------------------------
# 3. Mechanical AST Zero-Leakage Firewall (`audit_stage5b_zero_leakage_ast`)
# ---------------------------------------------------------------------------


def test_audit_stage5b_zero_leakage_ast_clean_vs_banned_imports(tmp_path: Path) -> None:
    clean_py = tmp_path / "clean_module.py"
    clean_py.write_text("from __future__ import annotations\nimport math\ndef compute_score(x: float) -> float:\n    return math.tanh(x)\n")
    clean_audit = audit_stage5b_zero_leakage_ast([clean_py])
    assert clean_audit.passed is True

    ag_py = tmp_path / "bad_alphagenome.py"
    ag_py.write_text("import alphagenome\n\ndef leak():\n    return alphagenome.predict()\n")
    ag_audit = audit_stage5b_zero_leakage_ast([ag_py])
    assert ag_audit.passed is False
    assert "alphagenome" in repr(ag_audit).lower()

    af3_py = tmp_path / "bad_alphafold3.py"
    af3_py.write_text("from alphafold3.model import fold\n\ndef leak(seq: str):\n    return fold(seq)\n")
    af3_audit = audit_stage5b_zero_leakage_ast([af3_py])
    assert af3_audit.passed is False
    assert "alphafold3" in repr(af3_audit).lower()

    # Mixed clean + dirty batch must fail overall.
    mixed_audit = audit_stage5b_zero_leakage_ast([clean_py, af3_py])
    assert mixed_audit.passed is False


# ---------------------------------------------------------------------------
# 4. Gene-Cluster Paired Bootstrap Lift (`compute_gene_cluster_bootstrap_lift`)
# ---------------------------------------------------------------------------


def test_compute_gene_cluster_bootstrap_lift_determinism_and_ci_properties() -> None:
    genes = [f"GENE_{i:02d}" for i in range(12)]
    oriented = [0.80 + 0.01 * (i % 4) for i in range(12)]
    baseline = [0.55 + 0.01 * (i % 3) for i in range(12)]

    s1 = compute_gene_cluster_bootstrap_lift(
        genes,
        oriented,
        baseline,
        comparator_name="unoriented_stage3",
        n_bootstrap=500,
        seed=20261214,
    )
    s2 = compute_gene_cluster_bootstrap_lift(
        genes,
        oriented,
        baseline,
        comparator_name="unoriented_stage3",
        n_bootstrap=500,
        seed=20261214,
    )
    assert isinstance(s1, BootstrapLiftSummary)
    assert s1 == s2
    assert s1.comparator_name == "unoriented_stage3"
    assert s1.n_clusters == 12
    assert s1.n_bootstrap == 500
    expected_delta = sum(o - b for o, b in zip(oriented, baseline, strict=True)) / len(genes)
    assert s1.delta_point == pytest.approx(expected_delta, abs=1e-9)
    assert s1.ci95_lo <= s1.delta_point <= s1.ci95_hi
    assert s1.ci95_lo > 0.0
    assert s1.ci95_strictly_positive is True

    # Multiple observations per gene cluster must still count distinct gene clusters.
    multi_genes = [g for g in genes for _ in range(3)]
    multi_oriented = [o for o in oriented for _ in range(3)]
    multi_baseline = [b for b in baseline for _ in range(3)]
    s_multi = compute_gene_cluster_bootstrap_lift(
        multi_genes,
        multi_oriented,
        multi_baseline,
        comparator_name="gene_expr_only",
        n_bootstrap=400,
        seed=20261214,
    )
    assert s_multi.n_clusters == 12
    assert s_multi.ci95_strictly_positive is True

    # Zero lift -> CI collapses at 0 and is NOT strictly positive.
    s_zero = compute_gene_cluster_bootstrap_lift(
        genes,
        baseline,
        baseline,
        comparator_name="shuffled_topology",
        n_bootstrap=400,
        seed=20261214,
    )
    assert s_zero.delta_point == pytest.approx(0.0, abs=1e-12)
    assert s_zero.ci95_lo == pytest.approx(0.0, abs=1e-12)
    assert s_zero.ci95_hi == pytest.approx(0.0, abs=1e-12)
    assert s_zero.ci95_strictly_positive is False

    # Balanced +/- lift straddling zero -> not strictly positive.
    mixed_oriented = [0.75 if i % 2 == 0 else 0.25 for i in range(12)]
    mixed_baseline = [0.50] * 12
    s_mixed = compute_gene_cluster_bootstrap_lift(
        genes,
        mixed_oriented,
        mixed_baseline,
        comparator_name="gene_expr_only",
        n_bootstrap=500,
        seed=20261214,
    )
    assert s_mixed.ci95_lo <= 0.0 <= s_mixed.ci95_hi
    assert s_mixed.ci95_strictly_positive is False

    # Strictly negative lift -> delta < 0, ci95_hi < 0, not strictly positive.
    s_neg = compute_gene_cluster_bootstrap_lift(
        genes,
        baseline,
        oriented,
        comparator_name="unoriented_stage3",
        n_bootstrap=400,
        seed=20261214,
    )
    assert s_neg.delta_point < 0.0
    assert s_neg.ci95_hi < 0.0
    assert s_neg.ci95_strictly_positive is False


def test_compute_gene_cluster_bootstrap_lift_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compute_gene_cluster_bootstrap_lift([], [], [], comparator_name="gene_expr_only")
    with pytest.raises(ValueError):
        compute_gene_cluster_bootstrap_lift(["G1", "G2"], [0.8], [0.5, 0.4], comparator_name="gene_expr_only")
    with pytest.raises(ValueError):
        compute_gene_cluster_bootstrap_lift(["G1", "G2"], [0.8, 0.9], [0.5, 0.4], comparator_name="gene_expr_only", n_bootstrap=0)


# ---------------------------------------------------------------------------
# 5. Cryptographic Vault Seal (`compute_vault_seal_sha256`)
# ---------------------------------------------------------------------------


def test_compute_vault_seal_sha256_determinism_and_tamper_detection(tmp_path: Path) -> None:
    vault = tmp_path / "m18b_blind_vault"
    sub = vault / "stratum_a"
    sub.mkdir(parents=True)
    file_a = vault / "manifest_meta.json"
    file_b = sub / "cohort.tsv"
    file_a.write_text('{"cohort":"blind","n_genes":15}\n')
    file_b.write_text("gene\texpr\nMS4A1\t12.5\n")

    seal_1 = compute_vault_seal_sha256(vault)
    seal_2 = compute_vault_seal_sha256(vault)
    assert seal_1 == seal_2
    assert len(seal_1) == 64
    assert all(ch in "0123456789abcdef" for ch in seal_1)

    # 1-byte content mutation changes seal.
    file_b.write_text("gene\texpr\nMS4A1\t12.6\n")
    seal_modified = compute_vault_seal_sha256(vault)
    assert seal_modified != seal_1

    # Restore exact content -> seal returns to original.
    file_b.write_text("gene\texpr\nMS4A1\t12.5\n")
    assert compute_vault_seal_sha256(vault) == seal_1

    # Renaming a file (even with identical bytes) changes seal.
    renamed = sub / "cohort_renamed.tsv"
    file_b.rename(renamed)
    assert compute_vault_seal_sha256(vault) != seal_1
    renamed.rename(file_b)

    # Adding an extra file changes seal.
    (vault / "extra.txt").write_text("unsealed\n")
    assert compute_vault_seal_sha256(vault) != seal_1


def test_compute_vault_seal_sha256_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises((FileNotFoundError, ValueError, NotADirectoryError)):
        compute_vault_seal_sha256(tmp_path / "does_not_exist")


# ---------------------------------------------------------------------------
# 6. Explicit Unresolved / Deferred Dimensions (`build_stage5b_unresolved_dimensions`)
# ---------------------------------------------------------------------------


def test_build_stage5b_unresolved_dimensions_disclosures() -> None:
    entries_default = build_stage5b_unresolved_dimensions(mantri_2026_available=False)
    assert isinstance(entries_default, tuple)
    assert len(entries_default) >= 3
    joined = " ".join(repr(e) for e in entries_default).lower()
    assert "mantri" in joined
    assert "controlled" in joined or "unresolved" in joined
    assert "boltz" in joined
    assert "m18c" in joined or "deferred" in joined
    assert "cis" in joined or "m18a" in joined

    entries_with_mantri = build_stage5b_unresolved_dimensions(mantri_2026_available=True)
    assert isinstance(entries_with_mantri, tuple)
    joined_avail = " ".join(repr(e) for e in entries_with_mantri).lower()
    assert "boltz" in joined_avail
    assert "cis" in joined_avail or "m18a" in joined_avail
    assert "unresolved / controlled-access" not in joined_avail


# ---------------------------------------------------------------------------
# 7. Gate G-S5B Pass/Fail Verdict (`evaluate_gate_gs5b` & `gate_gs5b_report_to_dict`)
# ---------------------------------------------------------------------------


def test_evaluate_gate_gs5b_passes_when_all_three_subgates_clear(tmp_path: Path) -> None:
    receipt = _make_receipt(SAMPLE_VAULT_SEAL, tmp_path / "gs5b_unblinded.json")
    report = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, vault_reads_count=1),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
        notes=("M18B blind verification run",),
    )
    assert isinstance(report, GateGS5BReport)
    assert report.schema_version == GATE_GS5B_SCHEMA_VERSION
    assert report.eval_mode == "single_touch_unblind"
    assert _is_pass(report.overall_status)
    assert _is_pass(report.subgate_statuses["G-S5B.1"])
    assert _is_pass(report.subgate_statuses["G-S5B.2"])
    assert _is_pass(report.subgate_statuses["G-S5B.3"])
    assert len(report.unresolved_dimensions) >= 3

    serialized = gate_gs5b_report_to_dict(report)
    roundtripped = json.loads(json.dumps(serialized))
    assert roundtripped["schema_version"] == GATE_GS5B_SCHEMA_VERSION
    assert roundtripped["eval_mode"] == "single_touch_unblind"


@pytest.mark.parametrize(
    ("label", "stratum_a_overrides"),
    [
        ("too_few_genes", {"n_gene_disjoint_genes": 10}),
        ("dev_union_overlap", {"dev_union_overlap_count": 1}),
        ("d037_leak", {"d037_leak_count": 1}),
        ("circular_label", {"circular_label_count": 1}),
        (
            "low_coverage",
            {
                "abstention": AbstentionAccounting(
                    n_total=20,
                    n_modeled=12,
                    n_abstained=8,
                    n_abstained_gpi=2,
                    n_abstained_unknown=6,
                    coverage=0.60,
                    abstention_rate=0.40,
                    n_silent_zero_fills=0,
                    accounting_exact=True,
                ),
            },
        ),
        (
            "silent_zero_fill",
            {
                "abstention": AbstentionAccounting(
                    n_total=16,
                    n_modeled=15,
                    n_abstained=1,
                    n_abstained_gpi=1,
                    n_abstained_unknown=0,
                    coverage=15.0 / 16.0,
                    abstention_rate=1.0 / 16.0,
                    n_silent_zero_fills=1,
                    accounting_exact=False,
                ),
            },
        ),
        (
            "nonpositive_spearman_ci",
            {
                "spearman_lifts": {
                    "gene_expr_only": _make_positive_lift("gene_expr_only", n_clusters=15),
                    "unoriented_stage3": _make_nonpositive_lift("unoriented_stage3", n_clusters=15),
                    "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=15),
                },
            },
        ),
        (
            "nonpositive_auroc_ci",
            {
                "auroc_lifts": {
                    "gene_expr_only": _make_positive_lift("gene_expr_only", n_clusters=15),
                    "unoriented_stage3": _make_positive_lift("unoriented_stage3", n_clusters=15),
                    "shuffled_topology": _make_nonpositive_lift("shuffled_topology", n_clusters=15),
                },
            },
        ),
    ],
)
def test_evaluate_gate_gs5b_subgate_1_failures(
    tmp_path: Path,
    label: str,
    stratum_a_overrides: dict[str, Any],
) -> None:
    # Keep stratum_a.passed=True to prove evaluate_gate_gs5b independently enforces all G-S5B.1 rules.
    stratum_a = _make_passing_stratum_a(**stratum_a_overrides)
    assert stratum_a.passed is True
    receipt = _make_receipt(SAMPLE_VAULT_SEAL, tmp_path / f"{label}.json")
    report = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=stratum_a,
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(report.subgate_statuses["G-S5B.1"]), f"Expected G-S5B.1 FAIL for {label}"
    assert _is_fail(report.overall_status), f"Expected overall FAIL for {label}"


@pytest.mark.parametrize(
    ("label", "stratum_b_overrides"),
    [
        ("gpc3_not_abstained_gpi", {"gpc3_abstained_gpi": False}),
        ("too_few_modeled_targets", {"n_modeled_targets": 9}),
        ("epitope_auroc_below_080", {"epitope_auroc_oriented": 0.74}),
        ("dsol_auroc_below_080", {"dsol_auroc_oriented": 0.71}),
        (
            "nonpositive_epitope_lift",
            {
                "epitope_auroc_lifts": {
                    "gene_expr_only": _make_positive_lift("gene_expr_only", n_clusters=11),
                    "unoriented_stage3": _make_nonpositive_lift("unoriented_stage3", n_clusters=11),
                    "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=11),
                },
            },
        ),
        (
            "nonpositive_dsol_lift",
            {
                "dsol_auroc_lifts": {
                    "unoriented_stage3_tm_loss": _make_nonpositive_lift("unoriented_stage3_tm_loss", n_clusters=11),
                    "shuffled_topology": _make_positive_lift("shuffled_topology", n_clusters=11),
                },
            },
        ),
        (
            "stratum_b_silent_zero_fill",
            {
                "abstention": AbstentionAccounting(
                    n_total=12,
                    n_modeled=11,
                    n_abstained=1,
                    n_abstained_gpi=1,
                    n_abstained_unknown=0,
                    coverage=11.0 / 12.0,
                    abstention_rate=1.0 / 12.0,
                    n_silent_zero_fills=1,
                    accounting_exact=False,
                ),
            },
        ),
    ],
)
def test_evaluate_gate_gs5b_subgate_2_failures(
    tmp_path: Path,
    label: str,
    stratum_b_overrides: dict[str, Any],
) -> None:
    # Keep stratum_b.passed=True to prove evaluate_gate_gs5b independently enforces all G-S5B.2 rules.
    stratum_b = _make_passing_stratum_b(**stratum_b_overrides)
    assert stratum_b.passed is True
    receipt = _make_receipt(SAMPLE_VAULT_SEAL, tmp_path / f"{label}.json")
    report = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=stratum_b,
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(report.subgate_statuses["G-S5B.2"]), f"Expected G-S5B.2 FAIL for {label}"
    assert _is_fail(report.overall_status), f"Expected overall FAIL for {label}"


def test_evaluate_gate_gs5b_subgate_3_failures(tmp_path: Path) -> None:
    # Every failure case keeps input `.passed=True` so evaluate_gate_gs5b must independently
    # enforce each G-S5B.3 safety, governance, receipt, and R12 invariant.
    receipt = _make_receipt(SAMPLE_VAULT_SEAL, tmp_path / "s3_fail.json")

    # (a) Safety card scalar collapse forbidden violated.
    r_safety = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(all_scalar_collapse_forbidden=False),
        governance_audit=_make_passing_governance(tmp_path),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_safety.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_safety.overall_status)

    # (b) AST zero-leakage violation (alphagenome import).
    dirty_py = tmp_path / "leak.py"
    dirty_py.write_text("import alphagenome\n")
    dirty_ast = audit_stage5b_zero_leakage_ast([dirty_py])
    r_ast = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, ast_audit=dirty_ast),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_ast.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_ast.overall_status)

    # (c) Benchmark source hash mismatch.
    r_hash = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, benchmark_source_hash="0" * 64),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_hash.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_hash.overall_status)

    # (d) Vault seal SHA-256 mismatch.
    r_seal = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, vault_seal_sha256="b" * 64),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_seal.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_seal.overall_status)

    # (e) Lean 4 R12 formal proof not supported.
    r_lean = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, lean_r12_supported=False),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_lean.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_lean.overall_status)

    # (f) Permutation invariance tolerance violated (> 1e-12), even if audit.passed=True.
    bad_perm = TopologyPermutationAudit(
        n_permutations_tested=32,
        max_abs_err_e_surf=1e-6,
        max_abs_err_d_sol=0.0,
        max_abs_err_r_hidden=1e-6,
        max_abs_err_a_eff=1e-6,
        max_conservation_err=0.0,
        passed=True,
    )
    r_perm = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, topology_permutation_audit=bad_perm),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_perm.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_perm.overall_status)

    # (g) Forbidden GSE245324 local touch.
    r_gse = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, gse245324_local_touched=True),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_gse.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_gse.overall_status)

    # (h) Forbidden training on eval-only outputs (`EVAL_ONLY_NEVER_TRAIN`).
    r_eval_only = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, allow_training_on_eval_only_outputs=True),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_eval_only.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_eval_only.overall_status)

    # (i) `dev_only` preflight MUST have `vault_reads_count == 0`.
    r_dev_vault_read = evaluate_gate_gs5b(
        eval_mode="dev_only",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, vault_reads_count=1),
        test_receipt=None,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_dev_vault_read.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_dev_vault_read.overall_status)

    # (j) `single_touch_unblind` MUST carry a non-None `SingleTouchTestReceipt`.
    r_missing_receipt = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, vault_reads_count=1),
        test_receipt=None,
        cfg=GateGS5BConfig(),
    )
    assert _is_fail(r_missing_receipt.subgate_statuses["G-S5B.3"])
    assert _is_fail(r_missing_receipt.overall_status)

    # (k) Receipt indicating confirmation-locked split was touched MUST fail `G-S5B.3`.
    if hasattr(receipt, "confirmation_locked_touched"):
        touched_receipt = dataclasses.replace(receipt, confirmation_locked_touched=True)
        r_touched_receipt = evaluate_gate_gs5b(
            eval_mode="single_touch_unblind",
            stratum_a=_make_passing_stratum_a(),
            stratum_b=_make_passing_stratum_b(),
            safety_summary=_make_passing_safety_summary(),
            governance_audit=_make_passing_governance(tmp_path, vault_reads_count=1),
            test_receipt=touched_receipt,
            cfg=GateGS5BConfig(),
        )
        assert _is_fail(r_touched_receipt.subgate_statuses["G-S5B.3"])
        assert _is_fail(r_touched_receipt.overall_status)


# ---------------------------------------------------------------------------
# 8. Single-Touch Unblinded Report Overwrite Guard (`write_single_touch_gs5b_report`)
# ---------------------------------------------------------------------------


def test_write_single_touch_gs5b_report_refuses_second_unblinded_write(tmp_path: Path) -> None:
    unblind_path = tmp_path / "gate_gs5b_unblinded.json"
    receipt = _make_receipt(SAMPLE_VAULT_SEAL, unblind_path)
    unblind_report = evaluate_gate_gs5b(
        eval_mode="single_touch_unblind",
        stratum_a=_make_passing_stratum_a(),
        stratum_b=_make_passing_stratum_b(),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, vault_reads_count=1),
        test_receipt=receipt,
        cfg=GateGS5BConfig(),
    )

    written_path = write_single_touch_gs5b_report(unblind_report, unblind_path)
    assert written_path == unblind_path
    assert unblind_path.exists()
    original_bytes = unblind_path.read_bytes()
    parsed = json.loads(original_bytes.decode("utf-8"))
    assert parsed["eval_mode"] == "single_touch_unblind"
    assert parsed["schema_version"] == GATE_GS5B_SCHEMA_VERSION

    # Second unblinded write to the same target MUST raise Stage5BSingleTouchGuardError
    # and leave the original file completely untouched.
    with pytest.raises(Stage5BSingleTouchGuardError):
        write_single_touch_gs5b_report(unblind_report, unblind_path)
    assert unblind_path.read_bytes() == original_bytes


def test_write_single_touch_gs5b_report_allows_dev_only_preflight_rewrite(tmp_path: Path) -> None:
    dev_path = tmp_path / "gate_gs5b_dev_preflight.json"
    dev_report = evaluate_gate_gs5b(
        eval_mode="dev_only",
        stratum_a=_make_passing_stratum_a(stratum_label="dev_preflight_a"),
        stratum_b=_make_passing_stratum_b(stratum_label="dev_preflight_b"),
        safety_summary=_make_passing_safety_summary(),
        governance_audit=_make_passing_governance(tmp_path, vault_reads_count=0),
        test_receipt=None,
        cfg=GateGS5BConfig(),
    )
    first_path = write_single_touch_gs5b_report(dev_report, dev_path)
    assert first_path == dev_path
    assert dev_path.exists()

    # Re-running `--dev-only` preflight may cleanly overwrite the dev report.
    second_path = write_single_touch_gs5b_report(dev_report, dev_path)
    assert second_path == dev_path
    parsed = json.loads(dev_path.read_text(encoding="utf-8"))
    assert parsed["eval_mode"] == "dev_only"
