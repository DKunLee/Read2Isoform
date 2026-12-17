"""Blind contract tests for `read2iso.stage5.safety` and `read2iso.stage5.eval_gs5a` (`M18A-T3`).

Authored strictly from `docs/milestones/M18A-stage5a-steric-design.md` and the public `.pyi` stubs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest

from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage5.cis_adapter import CisAdapterAuditReport
from read2iso.stage5.eval_gs5a import (
    EVAL_ONLY_BANNED_IMPORT_TOKENS,
    EXPECTED_BENCHMARK_SOURCE_HASH,
    EXPECTED_VAULT_SEAL_SHA256,
    GATE_GS5A_SCHEMA_VERSION,
    AlphaGenomePostHocComparison,
    BlindCohortEvalMetrics,
    DevHoldoutPreflightMetrics,
    GateGS5AConfig,
    GateGS5AReport,
    Stage5AGovernanceAudit,
    Stage5AGovernanceViolationError,
    Stage5ASingleTouchGuardError,
    ZeroLeakageAstAudit,
    audit_zero_leakage_ast,
    build_stage5a_unresolved_dimensions,
    compute_holm_adjusted_pvalues,
    deduplicate_tiling_max_packing,
    evaluate_gate_gs5a,
    gate_gs5a_report_to_dict,
    write_single_touch_gs5a_report,
)
from read2iso.stage5.reliability import ReliabilityEvalMetrics
from read2iso.stage5.safety import (
    DEFAULT_SPLICE_PROXIMITY_BP,
    GTEX_N_TISSUES_EXPECTED,
    MANTRI_2026_STATUS,
    MAX_OFFTARGET_MISMATCHES,
    CandidateSafetyReport,
    MultiTissueSafetyScreener,
    MultiTissueSafetySummary,
    SafetyScreeningConfig,
    SpliceSiteWindow,
    TissueExpressionProfile,
    hamming_mismatches,
    reverse_complement_dna,
)

# ---------------------------------------------------------------------------
# Safety module contract tests
# ---------------------------------------------------------------------------


def test_safety_constants_and_sequence_primitives() -> None:
    assert MAX_OFFTARGET_MISMATCHES == 3
    assert DEFAULT_SPLICE_PROXIMITY_BP == 100
    assert GTEX_N_TISSUES_EXPECTED == 54
    assert MANTRI_2026_STATUS == "UNRESOLVED / Controlled-Access"

    assert reverse_complement_dna("ACGT") == "ACGT"
    assert reverse_complement_dna("ATGCA") == "TGCAT"
    assert reverse_complement_dna("auggc") == "GCCAT"
    oligo = "GCTAGTCATGCTAGTCAT"
    assert reverse_complement_dna(reverse_complement_dna(oligo)) == oligo

    assert hamming_mismatches("ACGTACGT", "ACGTACGT") == 0
    assert hamming_mismatches("ACGTACGT", "TCGTACGT") == 1
    assert hamming_mismatches("ACGTACGT", "TGGTACGA") == 3
    with pytest.raises(ValueError):
        hamming_mismatches("ACGT", "ACGTA")


def test_multi_tissue_safety_screener_offtarget_and_sequence_rules() -> None:
    clean_oligo = "GCTAGTCACGCTAGTCAT"  # 18 nt, 50% GC (9/18), max homopolymer = 1
    rc_clean = reverse_complement_dna(clean_oligo)

    # 1-mismatch variant of the antisense target site (flip first base).
    flipped_first = "C" if rc_clean[0] != "C" else "G"
    rc_one_mm = flipped_first + rc_clean[1:]
    assert hamming_mismatches(rc_clean, rc_one_mm) == 1

    flank_left = "ACACACACAC"
    flank_right = "TGTGTGTGTG"

    tissue_profiles = {
        "ENSG_TARGET": TissueExpressionProfile(
            gene_id="ENSG_TARGET",
            gene_symbol="TARGET1",
            gtex_max_tpm=25.0,
            gtex_n_expressed_tissues=20,
            gtex_top_tissue="Liver",
            hpa_essential_or_ubiquitous=False,
            gnomad_pli=0.10,
            gnomad_loeuf=0.95,
            is_haploinsufficient_risk=False,
        ),
        "ENSG_OFF_0MM": TissueExpressionProfile(
            gene_id="ENSG_OFF_0MM",
            gene_symbol="OFFZERO",
            gtex_max_tpm=18.0,
            gtex_n_expressed_tissues=30,
            gtex_top_tissue="Whole Blood",
            hpa_essential_or_ubiquitous=False,
            gnomad_pli=0.20,
            gnomad_loeuf=0.80,
            is_haploinsufficient_risk=False,
        ),
        "ENSG_CONSTRAINED_1MM": TissueExpressionProfile(
            gene_id="ENSG_CONSTRAINED_1MM",
            gene_symbol="CONSTR1",
            gtex_max_tpm=65.0,
            gtex_n_expressed_tissues=54,
            gtex_top_tissue="Brain - Cortex",
            hpa_essential_or_ubiquitous=True,
            gnomad_pli=0.99,
            gnomad_loeuf=0.12,
            is_haploinsufficient_risk=True,
        ),
    }

    # On-target exact match ONLY -> must pass cleanly (not an off-target).
    on_target_window = SpliceSiteWindow(
        transcript_id="ENST_TARGET_1",
        gene_id="ENSG_TARGET",
        gene_symbol="TARGET1",
        chrom="chr1",
        strand="+",
        site_pos_1based=10000,
        site_type="donor_5ss",
        window_seq_5to3=flank_left + rc_clean + flank_right,
    )
    screener_clean = MultiTissueSafetyScreener(
        tissue_profiles=tissue_profiles,
        splice_windows=[on_target_window],
        config=SafetyScreeningConfig(),
    )
    rep_clean = screener_clean.screen_candidate("CAND_CLEAN", "ENSG_TARGET", clean_oligo)
    assert isinstance(rep_clean, CandidateSafetyReport)
    assert rep_clean.safety_eligible is True
    assert rep_clean.n_offtarget_0mm == 0
    assert rep_clean.n_offtarget_1mm == 0
    assert rep_clean.gc_fraction == pytest.approx(0.5, abs=1e-12)
    assert rep_clean.max_homopolymer_run == 1
    assert rep_clean.disqualifying_reasons == ()

    # Exact (0-mismatch) off-target match in another gene -> hard-rejected.
    off_0mm_window = SpliceSiteWindow(
        transcript_id="ENST_OFF_0MM",
        gene_id="ENSG_OFF_0MM",
        gene_symbol="OFFZERO",
        chrom="chr2",
        strand="+",
        site_pos_1based=20000,
        site_type="exon_internal",
        window_seq_5to3=flank_left + rc_clean + flank_right,
    )
    screener_0mm = MultiTissueSafetyScreener(
        tissue_profiles=tissue_profiles,
        splice_windows=[on_target_window, off_0mm_window],
        config=SafetyScreeningConfig(),
    )
    rep_0mm = screener_0mm.screen_candidate("CAND_0MM", "ENSG_TARGET", clean_oligo)
    assert rep_0mm.safety_eligible is False
    assert rep_0mm.n_offtarget_0mm >= 1
    assert len(rep_0mm.disqualifying_reasons) >= 1
    assert len(rep_0mm.top_offtarget_hits) >= 1

    # Constrained 1-mismatch splice-proximal off-target match -> hard-rejected.
    off_1mm_window = SpliceSiteWindow(
        transcript_id="ENST_CONSTR_1",
        gene_id="ENSG_CONSTRAINED_1MM",
        gene_symbol="CONSTR1",
        chrom="chr3",
        strand="-",
        site_pos_1based=30000,
        site_type="donor_5ss",
        window_seq_5to3=flank_left + rc_one_mm + flank_right,
    )
    screener_1mm = MultiTissueSafetyScreener(
        tissue_profiles=tissue_profiles,
        splice_windows=[on_target_window, off_1mm_window],
        config=SafetyScreeningConfig(),
    )
    rep_1mm = screener_1mm.screen_candidate("CAND_1MM", "ENSG_TARGET", clean_oligo)
    assert rep_1mm.safety_eligible is False
    assert rep_1mm.n_offtarget_1mm >= 1
    assert rep_1mm.n_splice_proximal_hits >= 1
    assert rep_1mm.n_constrained_offtarget_hits >= 1
    assert len(rep_1mm.disqualifying_reasons) >= 1

    # Extreme GC and homopolymer rules on sequence-only screener.
    rep_high_gc = screener_clean.screen_candidate("CAND_HIGH_GC", "ENSG_TARGET", "GCGCGCGCGCGCGCGCGC")
    rep_low_gc = screener_clean.screen_candidate("CAND_LOW_GC", "ENSG_TARGET", "ATATATATATATATATAT")
    rep_homopoly = screener_clean.screen_candidate("CAND_HOMO", "ENSG_TARGET", "ACTAGGGGGGGCTAGCTA")

    assert rep_high_gc.safety_eligible is False
    assert rep_high_gc.gc_fraction == pytest.approx(1.0, abs=1e-12)
    assert len(rep_high_gc.disqualifying_reasons) >= 1

    assert rep_low_gc.safety_eligible is False
    assert rep_low_gc.gc_fraction == pytest.approx(0.0, abs=1e-12)
    assert len(rep_low_gc.disqualifying_reasons) >= 1

    assert rep_homopoly.safety_eligible is False
    assert rep_homopoly.max_homopolymer_run >= 7
    assert len(rep_homopoly.disqualifying_reasons) >= 1

    # Batch screening and MultiTissueSafetySummary audit.
    batch_reports = screener_clean.screen_batch(
        [
            ("CAND_CLEAN", "ENSG_TARGET", clean_oligo),
            ("CAND_HIGH_GC", "ENSG_TARGET", "GCGCGCGCGCGCGCGCGC"),
            ("CAND_HOMO", "ENSG_TARGET", "ACTAGGGGGGGCTAGCTA"),
        ]
    )
    assert len(batch_reports) == 3
    assert batch_reports[0] == rep_clean

    summary_pass = screener_clean.summarize_screening(
        batch_reports,
        retained_candidate_ids={"CAND_CLEAN"},
    )
    assert isinstance(summary_pass, MultiTissueSafetySummary)
    assert summary_pass.n_screened == 3
    assert summary_pass.n_eligible == 1
    assert summary_pass.n_ineligible == 2
    assert summary_pass.n_retained_ineligible == 0
    assert summary_pass.mantri_2026_status == MANTRI_2026_STATUS
    assert summary_pass.passed is True

    summary_fail = screener_clean.summarize_screening(
        batch_reports,
        retained_candidate_ids={"CAND_CLEAN", "CAND_HOMO"},
    )
    assert summary_fail.n_retained_ineligible == 1
    assert summary_fail.mantri_2026_status == MANTRI_2026_STATUS
    assert summary_fail.passed is False

    # Empty screening summary boundary (R16 zero-denominator guard).
    summary_empty = screener_clean.summarize_screening([], retained_candidate_ids=set())
    assert summary_empty.n_screened == 0
    assert summary_empty.n_eligible == 0
    assert summary_empty.n_ineligible == 0
    assert summary_empty.n_retained_ineligible == 0
    assert summary_empty.mantri_2026_status == MANTRI_2026_STATUS
    assert summary_empty.passed is True


def test_multi_tissue_safety_mismatch_tiers_and_100bp_splice_proximity_boundary() -> None:
    clean_oligo = "GCTAGTCATGCTAGTCAT"  # 18 nt, 50% GC
    rc_clean = reverse_complement_dna(clean_oligo)  # ATGACTAGCATGACTAGC

    def _mutate_positions(seq: str, positions: tuple[int, ...]) -> str:
        chars = list(seq)
        for pos in positions:
            chars[pos] = "C" if chars[pos] != "C" else "G"
        return "".join(chars)

    rc_1mm = _mutate_positions(rc_clean, (0,))
    rc_2mm = _mutate_positions(rc_clean, (0, 5))
    rc_3mm = _mutate_positions(rc_clean, (0, 5, 10))
    rc_4mm = _mutate_positions(rc_clean, (0, 5, 10, 15))

    assert hamming_mismatches(rc_clean, rc_1mm) == 1
    assert hamming_mismatches(rc_clean, rc_2mm) == 2
    assert hamming_mismatches(rc_clean, rc_3mm) == 3
    assert hamming_mismatches(rc_clean, rc_4mm) == 4

    # High-mismatch filler ("C"*k): rc_clean has only 4 C's, so any 18-mer inside filler has >= 14 mismatches.
    short_flank = "CCCCCCCCCC"
    unconstrained_profile = TissueExpressionProfile(
        gene_id="ENSG_UNCONSTR",
        gene_symbol="UNCON1",
        gtex_max_tpm=10.0,
        gtex_n_expressed_tissues=15,
        gtex_top_tissue="Skin",
        hpa_essential_or_ubiquitous=False,
        gnomad_pli=0.05,
        gnomad_loeuf=1.20,
        is_haploinsufficient_risk=False,
    )
    constrained_profile = TissueExpressionProfile(
        gene_id="ENSG_CONSTR_PROX",
        gene_symbol="CONSTR_P",
        gtex_max_tpm=80.0,
        gtex_n_expressed_tissues=54,
        gtex_top_tissue="Brain - Cortex",
        hpa_essential_or_ubiquitous=True,
        gnomad_pli=0.99,
        gnomad_loeuf=0.10,
        is_haploinsufficient_risk=True,
    )
    profiles = {
        "ENSG_UNCONSTR": unconstrained_profile,
        "ENSG_CONSTR_PROX": constrained_profile,
    }

    # 2-mismatch hit counted in n_offtarget_2mm only.
    win_2mm = SpliceSiteWindow(
        transcript_id="ENST_2MM",
        gene_id="ENSG_UNCONSTR",
        gene_symbol="UNCON1",
        chrom="chr4",
        strand="+",
        site_pos_1based=1000,
        site_type="exon_internal",
        window_seq_5to3=short_flank + rc_2mm + short_flank,
    )
    rep_2mm = MultiTissueSafetyScreener(
        tissue_profiles=profiles,
        splice_windows=[win_2mm],
        config=SafetyScreeningConfig(max_mismatches=3),
    ).screen_candidate("C_2MM", "ENSG_TARGET", clean_oligo)
    assert rep_2mm.n_offtarget_0mm == 0
    assert rep_2mm.n_offtarget_1mm == 0
    assert rep_2mm.n_offtarget_2mm >= 1
    assert rep_2mm.n_offtarget_3mm == 0

    # 3-mismatch hit counted in n_offtarget_3mm only.
    win_3mm = SpliceSiteWindow(
        transcript_id="ENST_3MM",
        gene_id="ENSG_UNCONSTR",
        gene_symbol="UNCON1",
        chrom="chr4",
        strand="+",
        site_pos_1based=2000,
        site_type="exon_internal",
        window_seq_5to3=short_flank + rc_3mm + short_flank,
    )
    rep_3mm = MultiTissueSafetyScreener(
        tissue_profiles=profiles,
        splice_windows=[win_3mm],
        config=SafetyScreeningConfig(max_mismatches=3),
    ).screen_candidate("C_3MM", "ENSG_TARGET", clean_oligo)
    assert rep_3mm.n_offtarget_0mm == 0
    assert rep_3mm.n_offtarget_1mm == 0
    assert rep_3mm.n_offtarget_2mm == 0
    assert rep_3mm.n_offtarget_3mm >= 1

    # 4-mismatch site (> max_mismatches=3) must be ignored completely.
    win_4mm = SpliceSiteWindow(
        transcript_id="ENST_4MM",
        gene_id="ENSG_CONSTR_PROX",
        gene_symbol="CONSTR_P",
        chrom="chr4",
        strand="+",
        site_pos_1based=3000,
        site_type="donor_5ss",
        window_seq_5to3=short_flank + rc_4mm + short_flank,
    )
    rep_4mm = MultiTissueSafetyScreener(
        tissue_profiles=profiles,
        splice_windows=[win_4mm],
        config=SafetyScreeningConfig(max_mismatches=3),
    ).screen_candidate("C_4MM", "ENSG_TARGET", clean_oligo)
    assert rep_4mm.n_offtarget_0mm == 0
    assert rep_4mm.n_offtarget_1mm == 0
    assert rep_4mm.n_offtarget_2mm == 0
    assert rep_4mm.n_offtarget_3mm == 0
    assert rep_4mm.n_splice_proximal_hits == 0
    assert rep_4mm.safety_eligible is True

    # 100 bp splice-proximity boundary: proximal (<= 100 bp of window center) vs distal (> 100 bp).
    win_proximal = SpliceSiteWindow(
        transcript_id="ENST_PROX",
        gene_id="ENSG_CONSTR_PROX",
        gene_symbol="CONSTR_P",
        chrom="chr5",
        strand="+",
        site_pos_1based=50000,
        site_type="donor_5ss",
        window_seq_5to3=("C" * 160) + rc_1mm + ("C" * 160),
    )
    win_distal = SpliceSiteWindow(
        transcript_id="ENST_DISTAL",
        gene_id="ENSG_CONSTR_PROX",
        gene_symbol="CONSTR_P",
        chrom="chr5",
        strand="+",
        site_pos_1based=60000,
        site_type="donor_5ss",
        window_seq_5to3=rc_1mm + ("C" * 342),
    )
    cfg_100bp = SafetyScreeningConfig(max_mismatches=3, splice_proximity_bp=100)
    rep_prox = MultiTissueSafetyScreener(
        tissue_profiles=profiles,
        splice_windows=[win_proximal],
        config=cfg_100bp,
    ).screen_candidate("C_PROX", "ENSG_TARGET", clean_oligo)
    rep_distal = MultiTissueSafetyScreener(
        tissue_profiles=profiles,
        splice_windows=[win_distal],
        config=cfg_100bp,
    ).screen_candidate("C_DISTAL", "ENSG_TARGET", clean_oligo)

    assert rep_prox.n_offtarget_1mm >= 1
    assert rep_prox.n_splice_proximal_hits >= 1
    assert rep_prox.safety_eligible is False

    assert rep_distal.n_offtarget_1mm >= 1
    assert rep_distal.n_splice_proximal_hits == 0


# ---------------------------------------------------------------------------
# Gate G-S5A evaluator & governance contract tests
# ---------------------------------------------------------------------------


def test_eval_gs5a_constants_match_contract() -> None:
    lowered_tokens = {tok.lower() for tok in EVAL_ONLY_BANNED_IMPORT_TOKENS}
    assert "alphagenome" in lowered_tokens
    assert "alphafold3" in lowered_tokens
    assert (
        EXPECTED_BENCHMARK_SOURCE_HASH
        == "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"
    )
    assert (
        EXPECTED_VAULT_SEAL_SHA256
        == "c88d3cf09dd74360f70ec08ed7f73435f81f192948f61bb1395324dc99203327"
    )
    assert issubclass(Stage5AGovernanceViolationError, RuntimeError)
    assert issubclass(Stage5ASingleTouchGuardError, RuntimeError)


def test_audit_zero_leakage_ast_catches_forbidden_imports_and_passes_clean(tmp_path: Path) -> None:
    clean_mod = tmp_path / "clean_module.py"
    clean_mod.write_text(
        "import math\nimport numpy as np\n\ndef score(x: float) -> float:\n    return math.tanh(x)\n",
        encoding="utf-8",
    )

    clean_audit = audit_zero_leakage_ast([clean_mod])
    assert isinstance(clean_audit, ZeroLeakageAstAudit)
    assert clean_audit.passed is True
    assert clean_audit.violations == ()
    assert len(clean_audit.audited_files) == 1

    dirty_cases = {
        "bad_ag_import.py": "import alphagenome\n",
        "bad_ag_from.py": "from alphagenome_atlas import client\n",
        "bad_af3_import.py": "import alphafold3\n",
        "bad_af3_from.py": "from alphafold3.model import run_inference\n",
        "bad_attr_call.py": "def f(obj):\n    return obj.alphagenome_score()\n",
    }
    for filename, source in dirty_cases.items():
        dirty_path = tmp_path / filename
        dirty_path.write_text(source, encoding="utf-8")
        audit = audit_zero_leakage_ast([clean_mod, dirty_path])
        assert audit.passed is False, filename
        assert len(audit.violations) >= 1, filename
        assert len(audit.audited_files) == 2


def test_deduplicate_tiling_max_packing_and_holm_adjusted_pvalues() -> None:
    assert deduplicate_tiling_max_packing([], []) == ()

    # Earliest-end greedy must skip long spanning interval [1, 100] and pick 3 disjoint intervals.
    idx_greedy = deduplicate_tiling_max_packing([1, 2, 15, 30], [100, 10, 25, 40])
    assert idx_greedy == (1, 2, 3)

    # Overlapping tiling with 1-based closed boundary touching ([1, 20] and [21, 40] are disjoint).
    starts = [1, 5, 10, 21, 25, 41]
    ends = [20, 24, 29, 40, 44, 60]
    idx_tiling = deduplicate_tiling_max_packing(starts, ends)
    assert idx_tiling == (0, 3, 5)
    selected = sorted((starts[i], ends[i]) for i in idx_tiling)
    for (s_a, e_a), (s_b, _e_b) in zip(selected, selected[1:], strict=False):
        assert s_a <= e_a < s_b

    # Identical intervals yield exactly 1 selected index.
    assert len(deduplicate_tiling_max_packing([10, 10], [25, 25])) == 1

    # Exact Holm-Bonferroni step-down adjustment in [0.0, 1.0].
    assert compute_holm_adjusted_pvalues([]) == ()
    assert compute_holm_adjusted_pvalues([0.007]) == pytest.approx((0.007,), abs=1e-12)
    assert compute_holm_adjusted_pvalues([0.001, 0.04, 0.02, 0.50]) == pytest.approx(
        (0.004, 0.08, 0.06, 0.50),
        abs=1e-12,
    )
    # Step-down monotonicity enforcement: [0.01*3=0.03, max(0.03, 0.012*2)=0.03, max(0.03, 0.03*1)=0.03].
    assert compute_holm_adjusted_pvalues([0.01, 0.012, 0.03]) == pytest.approx(
        (0.03, 0.03, 0.03),
        abs=1e-12,
    )
    # Clamping at 1.0.
    assert compute_holm_adjusted_pvalues([0.6, 0.8]) == pytest.approx((1.0, 1.0), abs=1e-12)


def test_build_stage5a_unresolved_dimensions_disclosures() -> None:
    entries = build_stage5a_unresolved_dimensions(
        mantri_2026_available=False,
        stmn2_aso_available=False,
        u7smopt_available=False,
    )
    assert len(entries) >= 3
    assert all(isinstance(entry, UnresolvedDimensionEntry) for entry in entries)

    def _entry_text(e: UnresolvedDimensionEntry) -> str:
        return f"{e.dimension} {e.measured_metric} {e.value} {e.notes}".lower()

    mantri = [e for e in entries if "mantri" in _entry_text(e)]
    stmn2 = [e for e in entries if "stmn2" in _entry_text(e)]
    u7 = [e for e in entries if "u7smopt" in _entry_text(e)]

    assert len(mantri) >= 1
    assert len(stmn2) >= 1
    assert len(u7) >= 1

    assert all(e.status == "UNRESOLVED" for e in mantri)
    assert all(e.status == "UNRESOLVED" for e in stmn2)
    assert all(e.status == "UNRESOLVED" for e in u7)
    assert any("controlled" in _entry_text(e) for e in mantri)


def _build_synthetic_gate_inputs() -> tuple[
    CisAdapterAuditReport,
    DevHoldoutPreflightMetrics,
    dict[str, BlindCohortEvalMetrics],
    MultiTissueSafetySummary,
    Stage5AGovernanceAudit,
    SingleTouchTestReceipt,
]:
    cis_audit = CisAdapterAuditReport(
        rel_l2_m=1e-5,
        rel_l2_P=1e-5,
        rel_l2_psi=1e-5,
        max_alpha_conservation_err=1e-15,
        null_max_abs_diff=1e-15,
        max_abs_swap_err_m=1e-15,
        max_abs_swap_err_P=1e-15,
        max_abs_swap_err_psi=1e-15,
        min_m=0.01,
        min_P=0.01,
        all_finite=True,
        is_qssa=False,
        etd2rk_runtime_ms=5.0,
        radau_runtime_ms=40.0,
        passed=True,
    )
    dev_preflight = DevHoldoutPreflightMetrics(
        split_name="dev_holdout_h6_k562",
        n_pooled=4224,
        n_h6=2109,
        n_k562=2115,
        pooled_coverage=0.35,
        h6_coverage=0.36,
        k562_coverage=0.34,
        pooled_retained_precision=0.72,
        pooled_spearman_rho=0.45,
        h6_spearman_rho=0.46,
        k562_spearman_rho=0.42,
        delta_rho_vs_zero_fb=0.06,
        delta_rho_vs_zero_fb_ci95_lo=0.02,
        delta_rho_vs_static_comp=0.05,
        delta_rho_vs_static_comp_ci95_lo=0.01,
        delta_rho_vs_sign_shuffled=0.07,
        delta_rho_vs_sign_shuffled_ci95_lo=0.03,
        hard_abstain_ok=True,
        vault_reads_count=0,
        passed=True,
    )
    rel_lim = ReliabilityEvalMetrics(
        split_name="lim2020_tango",
        n_total=34,
        n_retained=12,
        coverage=12 / 34,
        base_hit_rate=0.40,
        retained_hit_precision=0.75,
        precision_lift_vs_base=0.35,
        high_conf_n_retained=5,
        high_conf_coverage=5 / 34,
        high_conf_precision=0.80,
        retained_mean_rescue=0.32,
        abstained_mean_rescue=0.05,
        hard_abstain_ok=True,
        permutation_max_abs_diff=0.0,
    )
    rel_keuss = ReliabilityEvalMetrics(
        split_name="keuss2026_unc13a",
        n_total=24,
        n_retained=8,
        coverage=8 / 24,
        base_hit_rate=0.35,
        retained_hit_precision=0.625,
        precision_lift_vs_base=0.275,
        high_conf_n_retained=3,
        high_conf_coverage=3 / 24,
        high_conf_precision=0.80,
        retained_mean_rescue=0.28,
        abstained_mean_rescue=0.04,
        hard_abstain_ok=True,
        permutation_max_abs_diff=0.0,
    )
    blind_cohorts = {
        "lim2020_tango": BlindCohortEvalMetrics(
            cohort_name="lim2020_tango",
            n_raw_targeting=90,
            n_max_pack_indep=34,
            one_sided_fisher_p=0.001,
            holm_adjusted_fisher_p=0.003,
            spearman_rho_dynamic=0.52,
            spearman_rho_static_comp=0.41,
            spearman_rho_zero_fb=0.39,
            spearman_rho_sign_shuffled=0.35,
            spearman_rho_random_tiling=0.02,
            prec_at_25pct_dynamic=0.78,
            prec_at_25pct_random=0.38,
            spatial_block_perm_p=0.004,
            top_k_vs_nt_control_delta=None,
            tdp43_abundance_control_ok=None,
            reliability_metrics=rel_lim,
        ),
        "keuss2026_unc13a": BlindCohortEvalMetrics(
            cohort_name="keuss2026_unc13a",
            n_raw_targeting=24,
            n_max_pack_indep=12,
            one_sided_fisher_p=None,
            holm_adjusted_fisher_p=None,
            spearman_rho_dynamic=0.44,
            spearman_rho_static_comp=0.32,
            spearman_rho_zero_fb=0.30,
            spearman_rho_sign_shuffled=0.28,
            spearman_rho_random_tiling=0.01,
            prec_at_25pct_dynamic=0.67,
            prec_at_25pct_random=0.33,
            spatial_block_perm_p=0.03,
            top_k_vs_nt_control_delta=0.29,
            tdp43_abundance_control_ok=True,
            reliability_metrics=rel_keuss,
        ),
    }
    safety_summary = MultiTissueSafetySummary(
        n_screened=58,
        n_eligible=50,
        n_ineligible=8,
        n_retained_ineligible=0,
        gtex_genes_indexed=1000,
        hpa_genes_indexed=1000,
        gnomad_genes_indexed=1000,
        gencode_windows_indexed=5000,
        mantri_2026_status=MANTRI_2026_STATUS,
        passed=True,
    )
    governance_audit = Stage5AGovernanceAudit(
        ast_audit=ZeroLeakageAstAudit(
            audited_files=("cis_adapter.py", "steric_planner.py", "reliability.py", "safety.py"),
            banned_tokens=EVAL_ONLY_BANNED_IMPORT_TOKENS,
            violations=(),
            passed=True,
        ),
        allow_training_on_eval_only_outputs=False,
        d037_confirmation_chroms_in_fit=0,
        gse245324_local_touched=False,
        k562_treated_rows_in_fit=0,
        lim2020_cd274_chr9_blind_eval_only=True,
        benchmark_source_hash=EXPECTED_BENCHMARK_SOURCE_HASH,
        expected_benchmark_source_hash=EXPECTED_BENCHMARK_SOURCE_HASH,
        vault_seal_sha256=EXPECTED_VAULT_SEAL_SHA256,
        expected_vault_seal_sha256=EXPECTED_VAULT_SEAL_SHA256,
        passed=True,
    )
    receipt_hash = hashlib.sha256(b"synthetic-m18a-single-touch-receipt").hexdigest()
    receipt = SingleTouchTestReceipt(
        schema_version=GATE_GS5A_SCHEMA_VERSION,
        evaluated_utc="2026-12-14T19:00:00Z",
        checkpoint_path="checkpoints/m18a_planner.pt",
        checkpoint_sha256=hashlib.sha256(b"ckpt").hexdigest(),
        manifest_sha256=EXPECTED_VAULT_SEAL_SHA256,
        test_sample_ids=("lim2020_tango", "keuss2026_unc13a"),
        test_gene_count=4,
        confirmation_locked_touched=False,
        receipt_sha256=receipt_hash,
    )
    return cis_audit, dev_preflight, blind_cohorts, safety_summary, governance_audit, receipt


def test_write_single_touch_gs5a_report_overwrite_guard_and_gate_evaluation(tmp_path: Path) -> None:
    cis_audit, dev_preflight, blind_cohorts, safety_summary, governance_audit, receipt = (
        _build_synthetic_gate_inputs()
    )
    posthoc = AlphaGenomePostHocComparison(
        usage_policy="EVAL_ONLY_NEVER_TRAIN",
        status="NOT_RUN",
        n_loci_queried=0,
        summary_notes=("Post-hoc AVI audit strictly separated from planner.",),
    )

    # 1. Dev-only preflight evaluation passes and writes cleanly.
    dev_report = evaluate_gate_gs5a(
        eval_mode="dev_only",
        cis_adapter_audit=cis_audit,
        dev_holdout_preflight=dev_preflight,
        blind_cohorts={},
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=posthoc,
        test_receipt=None,
        cfg=GateGS5AConfig(),
        notes=("dev_only preflight",),
    )
    assert isinstance(dev_report, GateGS5AReport)
    assert dev_report.schema_version == GATE_GS5A_SCHEMA_VERSION
    assert dev_report.eval_mode == "dev_only"
    assert dev_report.overall_status == "PASS"
    assert len(dev_report.subgate_statuses) >= 4
    assert "FAIL" not in dev_report.subgate_statuses.values()
    dev_payload = gate_gs5a_report_to_dict(dev_report)
    assert json.loads(json.dumps(dev_payload))["eval_mode"] == "dev_only"

    dev_out = tmp_path / "gs5a_dev_preflight.json"
    written_dev = write_single_touch_gs5a_report(dev_report, dev_out)
    assert written_dev == dev_out
    assert dev_out.exists()

    # 2. Single-touch unblind report passes all 5 sub-gates, writes once with SHA-256 receipt, and refuses overwrite.
    unblind_report = evaluate_gate_gs5a(
        eval_mode="single_touch_unblind",
        cis_adapter_audit=cis_audit,
        dev_holdout_preflight=dev_preflight,
        blind_cohorts=blind_cohorts,
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=posthoc,
        test_receipt=receipt,
        cfg=GateGS5AConfig(),
        notes=("single_touch_unblind evaluation",),
    )
    assert unblind_report.schema_version == GATE_GS5A_SCHEMA_VERSION
    assert unblind_report.eval_mode == "single_touch_unblind"
    assert unblind_report.overall_status == "PASS"
    assert len(unblind_report.subgate_statuses) >= 5
    assert all(status == "PASS" for status in unblind_report.subgate_statuses.values())
    assert unblind_report.test_receipt == receipt
    unblind_dict = gate_gs5a_report_to_dict(unblind_report)
    serialized = json.dumps(unblind_dict)
    assert receipt.receipt_sha256 in serialized

    unblind_out = tmp_path / "gs5a_single_touch_unblind.json"
    written_unblind = write_single_touch_gs5a_report(unblind_report, unblind_out)
    assert written_unblind == unblind_out
    original_bytes = unblind_out.read_bytes()
    parsed = json.loads(original_bytes.decode("utf-8"))
    assert parsed["eval_mode"] == "single_touch_unblind"
    assert parsed["test_receipt"]["receipt_sha256"] == receipt.receipt_sha256

    with pytest.raises(Stage5ASingleTouchGuardError):
        write_single_touch_gs5a_report(unblind_report, unblind_out)

    assert unblind_out.read_bytes() == original_bytes

    # 3. Non-relaxed threshold enforcement even when sub-object `.passed` stays True (anti-rubber-stamp checks).
    # G-S5A.1 breach: rel_l2_m >= 1e-3 with passed=True.
    bad_cis = replace(cis_audit, rel_l2_m=2e-3, passed=True)
    rep_bad_cis = evaluate_gate_gs5a(
        eval_mode="single_touch_unblind",
        cis_adapter_audit=bad_cis,
        dev_holdout_preflight=dev_preflight,
        blind_cohorts=blind_cohorts,
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=posthoc,
        test_receipt=receipt,
    )
    assert rep_bad_cis.overall_status == "FAIL"
    assert "FAIL" in rep_bad_cis.subgate_statuses.values()

    # G-S5A.2 breach: k562_coverage < 0.25 with passed=True.
    bad_dev_cov = replace(dev_preflight, k562_coverage=0.10, passed=True)
    rep_bad_cov = evaluate_gate_gs5a(
        eval_mode="dev_only",
        cis_adapter_audit=cis_audit,
        dev_holdout_preflight=bad_dev_cov,
        blind_cohorts={},
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=posthoc,
        test_receipt=None,
    )
    assert rep_bad_cov.overall_status == "FAIL"
    assert "FAIL" in rep_bad_cov.subgate_statuses.values()

    # G-S5A.2 blinding breach: vault_reads_count > 0 in dev_only with passed=True.
    bad_dev_vault = replace(dev_preflight, vault_reads_count=1, passed=True)
    try:
        rep_bad_vault = evaluate_gate_gs5a(
            eval_mode="dev_only",
            cis_adapter_audit=cis_audit,
            dev_holdout_preflight=bad_dev_vault,
            blind_cohorts={},
            safety_summary=safety_summary,
            governance_audit=governance_audit,
            alphagenome_posthoc=posthoc,
            test_receipt=None,
        )
    except Stage5AGovernanceViolationError:
        pass
    else:
        assert rep_bad_vault.overall_status == "FAIL"

    # G-S5A.3 breach: Lim 2020 holm_adjusted_fisher_p >= 0.01.
    bad_lim_cohorts = dict(blind_cohorts)
    bad_lim_cohorts["lim2020_tango"] = replace(
        blind_cohorts["lim2020_tango"],
        holm_adjusted_fisher_p=0.05,
    )
    rep_bad_lim = evaluate_gate_gs5a(
        eval_mode="single_touch_unblind",
        cis_adapter_audit=cis_audit,
        dev_holdout_preflight=dev_preflight,
        blind_cohorts=bad_lim_cohorts,
        safety_summary=safety_summary,
        governance_audit=governance_audit,
        alphagenome_posthoc=posthoc,
        test_receipt=receipt,
    )
    assert rep_bad_lim.overall_status == "FAIL"
    assert "FAIL" in rep_bad_lim.subgate_statuses.values()

    # G-S5A.3 / G-S5A.5 breach: missing test_receipt in single_touch_unblind mode.
    try:
        rep_no_receipt = evaluate_gate_gs5a(
            eval_mode="single_touch_unblind",
            cis_adapter_audit=cis_audit,
            dev_holdout_preflight=dev_preflight,
            blind_cohorts=blind_cohorts,
            safety_summary=safety_summary,
            governance_audit=governance_audit,
            alphagenome_posthoc=posthoc,
            test_receipt=None,
        )
    except (Stage5AGovernanceViolationError, ValueError):
        pass
    else:
        assert rep_no_receipt.overall_status == "FAIL"

    # G-S5A.4 breach: n_retained_ineligible > 0 even if passed=True is tampered.
    failed_safety = replace(safety_summary, n_retained_ineligible=1, passed=True)
    report_fail_safety = evaluate_gate_gs5a(
        eval_mode="single_touch_unblind",
        cis_adapter_audit=cis_audit,
        dev_holdout_preflight=dev_preflight,
        blind_cohorts=blind_cohorts,
        safety_summary=failed_safety,
        governance_audit=governance_audit,
        alphagenome_posthoc=posthoc,
        test_receipt=receipt,
    )
    assert report_fail_safety.overall_status == "FAIL"

    # G-S5A.5 hard governance invariants (EVAL_ONLY_NEVER_TRAIN, D037, vault seal) with passed=True tampered.
    for bad_gov in (
        replace(governance_audit, allow_training_on_eval_only_outputs=True, passed=True),
        replace(governance_audit, d037_confirmation_chroms_in_fit=1, passed=True),
        replace(governance_audit, gse245324_local_touched=True, passed=True),
        replace(governance_audit, vault_seal_sha256="0" * 64, passed=True),
        replace(governance_audit, k562_treated_rows_in_fit=1, passed=True),
    ):
        try:
            rep_bad_gov = evaluate_gate_gs5a(
                eval_mode="single_touch_unblind",
                cis_adapter_audit=cis_audit,
                dev_holdout_preflight=dev_preflight,
                blind_cohorts=blind_cohorts,
                safety_summary=safety_summary,
                governance_audit=bad_gov,
                alphagenome_posthoc=posthoc,
                test_receipt=receipt,
            )
        except Stage5AGovernanceViolationError:
            pass
        else:
            assert rep_bad_gov.overall_status == "FAIL"
            assert "FAIL" in rep_bad_gov.subgate_statuses.values()
