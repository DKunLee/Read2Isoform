"""Blind unit and invariant tests for `read2iso.stage4.amplitude` and `eval_gs4a` (`M16-T3`).

Authored strictly from `docs/milestones/M16-stage4a-kinetics.md`,
`src/read2iso/stage4/amplitude.pyi`, and `src/read2iso/stage4/eval_gs4a.pyi`
without reading any `src/*.py` bodies.
"""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt
from read2iso.stage3.eval_gs3 import UnresolvedDimensionEntry
from read2iso.stage4.amplitude import (
    AMPLITUDE_SWAP_TOL,
    ORACLE_DIAGNOSTIC_MARKER,
    AmplitudeContrastRecord,
    AmplitudeSplitMetrics,
    AmplitudeSwapAuditReport,
    ControlOnlyAmplitudeCalibrator,
    ControlOnlyAmplitudeConfig,
    ControlOnlyGeneStats,
    OracleAmplitudeDiagnostic,
    audit_amplitude_swap_equivariance,
    compute_control_only_stats,
    compute_oracle_amplitude_diagnostic,
    evaluate_amplitude_predictions,
)
from read2iso.stage4.eval_gs4a import (
    GATE_GS4A_SCHEMA_VERSION,
    GateGS4AConfig,
    GateGS4AReport,
    KineticsGovernanceAudit,
    SingleTouchGuardError,
    build_stage4a_unresolved_dimensions,
    evaluate_gate_gs4a,
    gate_gs4a_report_to_dict,
    write_single_touch_gs4a_report,
)
from read2iso.stage4.kinetics_data import GSE268768_PROVENANCE_LABEL
from read2iso.stage4.synthesis_decay import (
    ChronosEvalSummary,
    KineticEvalSummary,
    NmdDirectionEvalSummary,
    PlausiblePathAuditReport,
)

EXPECTED_BENCHMARK_HASH = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"


def _softmax(x: np.ndarray) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float64)
    z = arr - np.max(arr)
    e = np.exp(z)
    return e / np.sum(e)


# ---------------------------------------------------------------------------
# compute_control_only_stats
# ---------------------------------------------------------------------------


def _ctrl_sample(
    cell_context: str,
    gene_id: str,
    probs: list[float],
    total_reads: float,
    *,
    is_control: bool = True,
) -> dict[str, object]:
    p = np.asarray(probs, dtype=np.float64)
    p = p / p.sum()
    return {
        "is_control": is_control,
        "cell_context": cell_context,
        "gene_id": gene_id,
        "p_ctrl": p,
        "probs": p,
        "counts": p * total_reads,
        "total_reads": total_reads,
        "n_reads": total_reads,
    }


def test_compute_control_only_stats_valid_and_rejects_treated() -> None:
    samples = [
        # Uniform-ish gene in HepG2 (high entropy, low top1_prob)
        _ctrl_sample("HepG2", "ENSG00000100001", [0.52, 0.48], 200.0),
        _ctrl_sample("HepG2", "ENSG00000100001", [0.48, 0.52], 220.0),
        _ctrl_sample("HepG2", "ENSG00000100001", [0.50, 0.50], 210.0),
        # Peaked gene in HepG2 (low entropy, high top1_prob)
        _ctrl_sample("HepG2", "ENSG00000100002", [0.95, 0.05], 400.0),
        _ctrl_sample("HepG2", "ENSG00000100002", [0.94, 0.06], 380.0),
        # Shifted K562 control samples
        _ctrl_sample("K562", "ENSG00000100001", [0.85, 0.15], 80.0),
        _ctrl_sample("K562", "ENSG00000100001", [0.80, 0.20], 90.0),
    ]

    stats = compute_control_only_stats(samples)
    assert set(stats.keys()) == {"HepG2", "K562"}
    g1_hep = stats["HepG2"]["ENSG00000100001"]
    g2_hep = stats["HepG2"]["ENSG00000100002"]
    g1_k562 = stats["K562"]["ENSG00000100001"]

    assert isinstance(g1_hep, ControlOnlyGeneStats)
    assert g1_hep.cell_context == "HepG2"
    assert g1_hep.gene_id == "ENSG00000100001"
    assert g1_hep.n_ctrl == 3
    assert g1_hep.entropy > g2_hep.entropy
    assert g1_hep.norm_entropy > g2_hep.norm_entropy
    assert g1_hep.top1_prob < g2_hep.top1_prob
    assert g1_hep.mean_reads > g1_k562.mean_reads > 0.0
    assert g1_hep.ctrl_log_var >= 0.0
    assert g1_hep.basal_var >= 0.0
    assert 0.0 <= g1_hep.norm_entropy <= 1.0 + 1e-9

    # Single control replicate (n_ctrl == 1) must produce valid finite stats without division errors.
    single_stats = compute_control_only_stats([_ctrl_sample("HepG2", "ENSG00000100009", [0.6, 0.4], 120.0)])
    g_single = single_stats["HepG2"]["ENSG00000100009"]
    assert g_single.n_ctrl == 1
    assert math.isfinite(g_single.entropy) and g_single.entropy >= 0.0
    assert math.isfinite(g_single.ctrl_log_var) and g_single.ctrl_log_var >= 0.0
    assert math.isfinite(g_single.basal_var) and g_single.basal_var >= 0.0
    assert math.isclose(g_single.mean_reads, 120.0, rel_tol=1e-9)

    # Any sample with is_control=False MUST raise ValueError.
    contaminated = [*samples, _ctrl_sample("K562", "ENSG00000100001", [0.3, 0.7], 150.0, is_control=False)]
    with pytest.raises(ValueError):
        compute_control_only_stats(contaminated)


# ---------------------------------------------------------------------------
# ControlOnlyAmplitudeCalibrator: zero-K562 guard, Wiener shrinkage, equivariance
# ---------------------------------------------------------------------------


def _make_control_stats_pair(*, shifted_k562: bool) -> dict[str, dict[str, ControlOnlyGeneStats]]:
    hepg2: dict[str, ControlOnlyGeneStats] = {}
    k562: dict[str, ControlOnlyGeneStats] = {}
    for i in range(6):
        gid = f"ENSG0000020000{i}"
        base = ControlOnlyGeneStats(
            cell_context="HepG2",
            gene_id=gid,
            n_ctrl=6,
            entropy=0.40 + 0.08 * i,
            norm_entropy=0.55 + 0.06 * i,
            ctrl_log_var=0.05 + 0.02 * i,
            basal_var=0.004 + 0.002 * i,
            mean_reads=250.0 + 40.0 * i,
            top1_prob=0.60 + 0.04 * i,
        )
        hepg2[gid] = base
        if shifted_k562:
            k562[gid] = ControlOnlyGeneStats(
                cell_context="K562",
                gene_id=gid,
                n_ctrl=6,
                entropy=base.entropy + 0.65,
                norm_entropy=min(0.99, base.norm_entropy + 0.30),
                ctrl_log_var=base.ctrl_log_var + 0.45,
                basal_var=base.basal_var + 0.05,
                mean_reads=base.mean_reads * 0.15,
                top1_prob=max(0.25, base.top1_prob - 0.30),
            )
        else:
            k562[gid] = replace(base, cell_context="K562")
    return {"HepG2": hepg2, "K562": k562}


def _make_contrast_records(
    *,
    cell_context: str,
    regime: str = "train",
    n_records: int = 18,
    true_gamma: float = 0.80,
    include_p_trt: bool = True,
    include_p_zo1: bool = False,
    seed: int = 31,
) -> list[AmplitudeContrastRecord]:
    rng = np.random.default_rng(seed)
    records: list[AmplitudeContrastRecord] = []
    for i in range(n_records):
        gene_slot = i % 6
        k = (gene_slot % 4) + 2  # consistent isoform count K in {2, 3, 4, 5} per gene
        gid = f"ENSG0000020000{gene_slot}"
        anchor = rng.normal(0.0, 0.7, size=k)
        delta_eta = rng.normal(0.0, 0.8, size=k)
        delta_eta = delta_eta - delta_eta.mean()
        p_ctrl = _softmax(anchor)
        p_ms = _softmax(anchor + 0.2 * delta_eta)
        p_trt = _softmax(anchor + true_gamma * delta_eta) if include_p_trt else None
        p_zo1 = _softmax(anchor + 0.7 * delta_eta) if include_p_zo1 else None
        records.append(
            AmplitudeContrastRecord(
                sample_id=f"{cell_context}_S{i:03d}",
                gene_id=gid,
                perturbation_id=f"RBP_{i % 4}",
                cell_context=cell_context,
                regime=regime,
                ident_weight=0.5 + 0.2 * (i % 3),
                anchor_logits=anchor,
                delta_eta=delta_eta,
                p_ctrl=p_ctrl,
                p_ms=p_ms,
                p_trt=p_trt,
                p_zo1=p_zo1,
            )
        )
    return records


def test_calibrator_fit_enforces_zero_k562_and_requires_p_trt() -> None:
    stats = _make_control_stats_pair(shifted_k562=True)
    hepg2_train = _make_contrast_records(cell_context="HepG2", regime="train", n_records=18, true_gamma=0.80)
    k562_rec = _make_contrast_records(cell_context="K562", regime="Transport", n_records=1, true_gamma=0.50)[0]

    cfg = ControlOnlyAmplitudeConfig(
        ref_context="HepG2",
        hidden_dim=16,
        epochs=10,
        lr=1e-2,
        weight_decay=1e-4,
        prior_lambda=0.1,
        gamma_min=0.05,
        gamma_max=3.0,
        seed=42,
    )
    cal = ControlOnlyAmplitudeCalibrator(cfg)
    assert cal.is_fitted is False

    # Calling predict_gamma / apply_calibration before fit MUST raise an error.
    with pytest.raises((RuntimeError, ValueError)):
        cal.predict_gamma(hepg2_train[:1], stats)
    with pytest.raises((RuntimeError, ValueError)):
        cal.apply_calibration(hepg2_train[:1], stats)

    # Passing any K562 (non-ref_context) record MUST raise ValueError.
    with pytest.raises(ValueError):
        cal.fit([*hepg2_train, k562_rec], stats)

    # Passing any val or test regime record MUST raise ValueError (strict 0 val/test rows in fit).
    val_rec = replace(hepg2_train[0], sample_id="HepG2_VAL_0", regime="val")
    with pytest.raises(ValueError):
        cal.fit([*hepg2_train, val_rec], stats)
    test_rec = replace(hepg2_train[0], sample_id="HepG2_TEST_0", regime="test")
    with pytest.raises(ValueError):
        cal.fit([*hepg2_train, test_rec], stats)

    # Passing any record with p_trt=None MUST raise ValueError.
    missing_trt = replace(hepg2_train[0], p_trt=None)
    with pytest.raises(ValueError):
        cal.fit([missing_trt, *hepg2_train[1:]], stats)

    # Empty train_records MUST raise ValueError.
    with pytest.raises(ValueError):
        cal.fit([], stats)

    # Fitting strictly on HepG2 train records succeeds with 0 K562 treated rows.
    fitted = cal.fit(hepg2_train, stats)
    assert fitted is cal
    assert cal.is_fitted is True
    assert cal.fit_contexts_seen == frozenset({"HepG2"})
    assert cal.k562_treated_rows_in_fit == 0
    assert math.isfinite(cal.alpha_wiener)
    assert cal.alpha_wiener >= 0.0


def test_calibrator_wiener_attenuation_and_calibration_formula() -> None:
    stats_shifted = _make_control_stats_pair(shifted_k562=True)
    stats_identical = _make_control_stats_pair(shifted_k562=False)
    hepg2_train = _make_contrast_records(cell_context="HepG2", regime="train", n_records=24, true_gamma=0.85, seed=7)

    cfg = ControlOnlyAmplitudeConfig(
        ref_context="HepG2",
        hidden_dim=16,
        epochs=25,
        lr=2e-2,
        weight_decay=1e-4,
        prior_lambda=0.05,
        gamma_min=0.05,
        gamma_max=3.0,
        seed=42,
    )
    cal = ControlOnlyAmplitudeCalibrator(cfg).fit(hepg2_train, stats_shifted)

    # Evaluate identical isoform contrast features (with p_trt=None, inference mode) under HepG2 vs K562
    probe_hepg2 = _make_contrast_records(
        cell_context="HepG2",
        regime="val",
        n_records=6,
        true_gamma=0.85,
        include_p_trt=False,
        seed=99,
    )
    probe_k562 = [
        replace(rec, sample_id=f"K562_PROBE_{i}", cell_context="K562", regime="Transport")
        for i, rec in enumerate(probe_hepg2)
    ]

    # When K562 control stats are identical to HepG2 (d2_ctrl == 0), gamma matches HepG2 identically.
    g_hep_id = cal.predict_gamma(probe_hepg2, stats_identical)
    g_k562_id = cal.predict_gamma(probe_k562, stats_identical)
    for r_h, r_k in zip(probe_hepg2, probe_k562, strict=True):
        gh = g_hep_id[(r_h.sample_id, r_h.gene_id)]
        gk = g_k562_id[(r_k.sample_id, r_k.gene_id)]
        assert math.isclose(gh, gk, rel_tol=1e-12, abs_tol=1e-12)

    # When K562 control stats are strongly shifted (d2_ctrl > 0), Wiener attenuation strictly shrinks gamma.
    gammas_h, pis_h = cal.apply_calibration(probe_hepg2, stats_shifted)
    gammas_k, pis_k = cal.apply_calibration(probe_k562, stats_shifted)
    assert cal.alpha_wiener > 0.0
    for r_h, r_k in zip(probe_hepg2, probe_k562, strict=True):
        kh = (r_h.sample_id, r_h.gene_id)
        kk = (r_k.sample_id, r_k.gene_id)
        gh = gammas_h[kh]
        gk = gammas_k[kk]
        assert cfg.gamma_min <= gk <= cfg.gamma_max
        assert cfg.gamma_min <= gh <= cfg.gamma_max
        assert gk < gh, f"Expected Wiener attenuation gamma_k562 ({gk}) < gamma_hepg2 ({gh})"

        # Exact softmax calibration formula
        expected_pi_h = _softmax(r_h.anchor_logits + gh * r_h.delta_eta)
        expected_pi_k = _softmax(r_k.anchor_logits + gk * r_k.delta_eta)
        np.testing.assert_allclose(pis_h[kh], expected_pi_h, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pis_k[kk], expected_pi_k, rtol=1e-12, atol=1e-12)
        assert math.isclose(float(pis_k[kk].sum()), 1.0, abs_tol=1e-12)
        assert float(pis_k[kk].min()) >= 0.0


def test_audit_amplitude_swap_equivariance_strict_float64() -> None:
    stats = _make_control_stats_pair(shifted_k562=True)
    hepg2_train = _make_contrast_records(cell_context="HepG2", regime="train", n_records=16, true_gamma=0.80, seed=11)
    cal = ControlOnlyAmplitudeCalibrator(
        ControlOnlyAmplitudeConfig(hidden_dim=16, epochs=15, lr=1e-2, seed=42)
    ).fit(hepg2_train, stats)

    audit_records = [
        *_make_contrast_records(cell_context="HepG2", regime="val", n_records=6, true_gamma=0.80, include_p_trt=False, seed=21),
        *_make_contrast_records(cell_context="K562", regime="Transport", n_records=6, true_gamma=0.50, include_p_trt=False, seed=22),
    ]
    report = audit_amplitude_swap_equivariance(
        cal,
        audit_records,
        stats,
        tol=AMPLITUDE_SWAP_TOL,
        seed=42,
    )
    assert isinstance(report, AmplitudeSwapAuditReport)
    assert report.n_records_audited == len(audit_records)
    assert report.max_gamma_swap_err < 1e-12
    assert report.max_pi_swap_err < 1e-12
    assert report.max_pair_reversal_err < 1e-12
    assert report.passed is True

    # Independent explicit permutation check on apply_calibration
    rec = audit_records[-1]
    perm = np.arange(len(rec.anchor_logits))[::-1]
    rec_perm = replace(
        rec,
        anchor_logits=rec.anchor_logits[perm],
        delta_eta=rec.delta_eta[perm],
        p_ctrl=rec.p_ctrl[perm],
        p_ms=rec.p_ms[perm],
        p_trt=rec.p_trt[perm] if rec.p_trt is not None else None,
    )
    g1, pi1 = cal.apply_calibration([rec], stats)
    g2, pi2 = cal.apply_calibration([rec_perm], stats)
    key = (rec.sample_id, rec.gene_id)
    assert abs(g1[key] - g2[key]) < 1e-12
    np.testing.assert_allclose(pi2[key], pi1[key][perm], rtol=0.0, atol=1e-12)


def test_evaluate_amplitude_predictions_and_oracle_diagnostic() -> None:
    records = _make_contrast_records(
        cell_context="K562",
        regime="Transport",
        n_records=18,
        true_gamma=0.50,
        include_p_trt=True,
        include_p_zo1=True,
        seed=55,
    )
    gammas = {(r.sample_id, r.gene_id): 0.50 for r in records}

    metrics = evaluate_amplitude_predictions(
        records,
        gammas,
        split_name="Transport",
        n_bootstrap=100,
        seed=42,
    )
    assert isinstance(metrics, AmplitudeSplitMetrics)
    assert metrics.split_name == "Transport"
    assert metrics.n_contrasts == len(records)
    assert metrics.n_genes == 6
    assert math.isclose(metrics.mean_gamma, 0.50, rel_tol=1e-9)
    assert metrics.calibrated_jsd < metrics.raw_jsd
    assert math.isclose(metrics.jsd_gain_vs_raw, metrics.raw_jsd - metrics.calibrated_jsd, rel_tol=1e-9, abs_tol=1e-12)
    assert metrics.jsd_gain_vs_raw > 0.0
    assert metrics.paired_bootstrap_ci_low_vs_raw <= metrics.paired_bootstrap_ci_high_vs_raw
    assert metrics.paired_bootstrap_ci_low_vs_meanshift <= metrics.paired_bootstrap_ci_high_vs_meanshift
    assert metrics.zo1_systema_pearson is not None and math.isfinite(metrics.zo1_systema_pearson)

    # Without p_zo1, zo1_systema_pearson should be None.
    records_no_zo1 = [replace(r, p_zo1=None) for r in records]
    metrics_no_zo1 = evaluate_amplitude_predictions(
        records_no_zo1,
        gammas,
        split_name="Transport",
        n_bootstrap=50,
        seed=42,
    )
    assert metrics_no_zo1.zo1_systema_pearson is None

    # Oracle diagnostic MUST carry ORACLE_DIAGNOSTIC_ONLY marker.
    oracle = compute_oracle_amplitude_diagnostic(
        records,
        control_only_jsd=metrics.calibrated_jsd,
        target_context="K562",
        split_name="Transport",
    )
    assert isinstance(oracle, OracleAmplitudeDiagnostic)
    assert oracle.diagnostic_marker == "ORACLE_DIAGNOSTIC_ONLY"
    assert oracle.diagnostic_marker == ORACLE_DIAGNOSTIC_MARKER
    assert oracle.target_context == "K562"
    assert oracle.split_name == "Transport"
    assert math.isclose(oracle.oracle_scalar_gamma, 0.50, abs_tol=0.05)
    assert oracle.oracle_jsd >= 0.0
    assert math.isclose(oracle.gap_to_oracle_jsd, oracle.control_only_jsd - oracle.oracle_jsd, rel_tol=1e-9, abs_tol=1e-12)


# ---------------------------------------------------------------------------
# Gate G-S4A evaluation, unresolved dimensions, serialization, single-touch guard
# ---------------------------------------------------------------------------


def _passing_path_audit() -> PlausiblePathAuditReport:
    return PlausiblePathAuditReport(
        n_trajectories=100,
        n_timepoints=6,
        violation_count=0,
        max_bound_violation=0.0,
        min_predicted_abundance=0.01,
        passed=True,
    )


def _passing_chronos_eval() -> ChronosEvalSummary:
    return ChronosEvalSummary(
        tria_n_train=20000,
        tria_n_val=5000,
        tria_val_spearman_hepg2=0.58,
        tria_val_spearman_mean47=0.64,
        tria_dpcr_monotonicity_audit=_passing_path_audit(),
        penta_n_train=18000,
        penta_n_val=4500,
        penta_val_spearman_mean47=0.52,
        penta_val_spearman_hepg2_all=0.35,
        penta_val_spearman_hepg2_expressed=0.48,
        penta_hepg2_nonzero_fraction=0.65,
        device_used="cpu",
    )


def _passing_nanonasc_eval() -> KineticEvalSummary:
    return KineticEvalSummary(
        n_transcripts=12000,
        n_val_chrom=3000,
        r_delta_3h=0.82,
        r_synth_3h=0.84,
        r_delta_g2m=0.79,
        r_synth_g2m=0.81,
        r_delta_actd_orthogonal=0.72,
        n_actd_evaluated=4000,
        r_delta_denovo_val_chrom=0.55,
        r_synth_denovo_seq_only_val_chrom=0.45,
        r_synth_denovo_steady_state_val_chrom=0.78,
        pairwise_direction_accuracy=0.80,
        pairwise_spearman_ntr_diff=0.65,
        n_pairwise_evaluated=1500,
        plausible_path_audit=_passing_path_audit(),
    )


def _passing_nmd_summary(split_label: str = "hepg2_loro") -> NmdDirectionEvalSummary:
    return NmdDirectionEvalSummary(
        split_label=split_label,
        n_contrasts_all=400,
        n_contrasts_core_nmd=120,
        n_contrasts_core_exosome=80,
        raw_dir_acc_all=0.78,
        stage4_dir_acc_all=0.82,
        raw_dir_acc_core_nmd=0.82,
        stage4_dir_acc_core_nmd=0.86,
        raw_dir_acc_core_exosome=0.76,
        stage4_dir_acc_core_exosome=0.80,
        mean_jsd_raw=0.050,
        mean_jsd_stage4=0.044,
    )


def _passing_split_metrics(split_name: str) -> AmplitudeSplitMetrics:
    return AmplitudeSplitMetrics(
        split_name=split_name,
        n_contrasts=300,
        n_genes=120,
        mean_gamma=0.75 if split_name == "val" else 0.55,
        raw_jsd=0.060,
        calibrated_jsd=0.050,
        meanshift_jsd=0.070,
        jsd_gain_vs_raw=0.010,
        raw_rec_vs_meanshift=0.143,
        calibrated_rec_vs_meanshift=0.286,
        raw_systema_pearson=0.42,
        calibrated_systema_pearson=0.48,
        zo1_systema_pearson=0.45,
        paired_bootstrap_ci_low_vs_raw=0.005,
        paired_bootstrap_ci_high_vs_raw=0.015,
        paired_bootstrap_ci_low_vs_meanshift=0.010,
        paired_bootstrap_ci_high_vs_meanshift=0.030,
    )


def _passing_swap_audit() -> AmplitudeSwapAuditReport:
    return AmplitudeSwapAuditReport(
        n_records_audited=50,
        max_gamma_swap_err=1e-15,
        max_pi_swap_err=2e-15,
        max_pair_reversal_err=1e-15,
        tolerance=AMPLITUDE_SWAP_TOL,
        passed=True,
    )


def _passing_oracle() -> OracleAmplitudeDiagnostic:
    return OracleAmplitudeDiagnostic(
        diagnostic_marker=ORACLE_DIAGNOSTIC_MARKER,
        target_context="K562",
        split_name="Transport",
        oracle_scalar_gamma=0.48,
        oracle_jsd=0.046,
        oracle_rec_vs_meanshift=0.34,
        oracle_systema_pearson=0.51,
        control_only_jsd=0.050,
        gap_to_oracle_jsd=0.004,
        notes="Diagnostic upper bound only; never used in production predictions.",
    )


def _passing_governance() -> KineticsGovernanceAudit:
    return KineticsGovernanceAudit(
        d037_confirmation_locked_touched=False,
        d037_excluded_transcript_count=420,
        allow_training_on_eval_only_outputs=False,
        eval_only_blocked_models=("AlphaFold 3", "AlphaGenome", "AlphaGenome Atlas", "AlphaGenome 2"),
        include_nuisance_at_eval=False,
        k562_treated_rows_in_amplitude_fit=0,
        val_rows_in_amplitude_fit=0,
        gse268768_provenance=GSE268768_PROVENANCE_LABEL,
        benchmark_source_hash=EXPECTED_BENCHMARK_HASH,
        expected_benchmark_source_hash=EXPECTED_BENCHMARK_HASH,
        passed=True,
    )


def _passing_receipt() -> SingleTouchTestReceipt:
    return SingleTouchTestReceipt(
        schema_version=1,
        evaluated_utc="2026-12-06T12:00:00Z",
        checkpoint_path="results/m16/model.pt",
        checkpoint_sha256="a" * 64,
        manifest_sha256="b" * 64,
        test_sample_ids=("K562_TEST_01", "K562_TEST_02"),
        test_gene_count=120,
        confirmation_locked_touched=False,
        receipt_sha256="c" * 64,
    )


def _passing_amplitude_splits(*, include_test: bool) -> dict[str, AmplitudeSplitMetrics]:
    splits = {
        "val": _passing_split_metrics("val"),
        "Transport": _passing_split_metrics("Transport"),
    }
    if include_test:
        splits["Zero_shot_c"] = _passing_split_metrics("Zero_shot_c")
        splits["Unseen_p"] = _passing_split_metrics("Unseen_p")
        splits["test"] = _passing_split_metrics("test")
    return splits


def test_evaluate_gate_gs4a_passes_when_all_subgates_met_and_serializes() -> None:
    chronos = _passing_chronos_eval()
    nanonasc = _passing_nanonasc_eval()
    amp_splits = _passing_amplitude_splits(include_test=True)

    unresolved = build_stage4a_unresolved_dimensions(
        nanonasc_eval=nanonasc,
        chronos_eval=chronos,
        amplitude_metrics_by_split=amp_splits,
    )
    assert isinstance(unresolved, tuple)
    assert len(unresolved) >= 1
    assert all(isinstance(u, UnresolvedDimensionEntry) for u in unresolved)
    assert all(u.status in {"RESOLVED", "PARTIAL", "UNRESOLVED"} for u in unresolved)

    report = evaluate_gate_gs4a(
        eval_mode="single_touch_test",
        chronos_eval=chronos,
        nanonasc_eval=nanonasc,
        nmd_hepg2_loro=_passing_nmd_summary("hepg2_loro"),
        nmd_k562_test=_passing_nmd_summary("k562_test"),
        amplitude_metrics_by_split=amp_splits,
        amplitude_swap_audit=_passing_swap_audit(),
        oracle_diagnostics=(_passing_oracle(),),
        governance_audit=_passing_governance(),
        test_receipt=_passing_receipt(),
        cfg=GateGS4AConfig(),
        notes=("All sub-gates passing on synthetic audit.",),
    )
    assert isinstance(report, GateGS4AReport)
    assert report.schema_version == GATE_GS4A_SCHEMA_VERSION
    assert report.eval_mode == "single_touch_test"
    assert report.overall_status == "PASS"
    assert len(report.subgate_statuses) == 5
    assert all(status == "PASS" for status in report.subgate_statuses.values())
    assert len(report.unresolved_dimensions) >= 1

    payload = gate_gs4a_report_to_dict(report)
    assert isinstance(payload, dict)
    assert payload["overall_status"] == "PASS"
    assert payload["eval_mode"] == "single_touch_test"
    # Must serialize cleanly to strict JSON with no non-serializable numpy/dataclass objects.
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["overall_status"] == "PASS"


@pytest.mark.parametrize(
    "failure_case",
    [
        "gs4a1_r_delta_3h",
        "gs4a1_r_synth_3h",
        "gs4a1_r_delta_g2m",
        "gs4a1_r_synth_g2m",
        "gs4a1_r_actd",
        "gs4a2_tria_mean",
        "gs4a2_tria_hepg2",
        "gs4a2_penta_mean",
        "gs4a2_dpcr_path_violation",
        "gs4a2_nanonasc_path_violation",
        "gs4a3_loro_all_low",
        "gs4a3_loro_core_nmd_low",
        "gs4a3_regression_vs_raw",
        "gs4a4_val_rec_nonpositive",
        "gs4a4_transport_jsd_gain_nonpositive",
        "gs4a4_test_jsd_gain_nonpositive",
        "gs4a4_swap_err_exceeds_tol",
        "gs4a4_swap_err_exceeds_tol_even_if_passed_true",
        "gs4a4_k562_rows_nonzero",
        "gs4a4_k562_rows_nonzero_even_if_passed_true",
        "gs4a5_d037_touched",
        "gs4a5_d037_touched_even_if_passed_true",
        "gs4a5_val_rows_nonzero_even_if_passed_true",
        "gs4a5_eval_only_training",
        "gs4a5_include_nuisance",
        "gs4a5_benchmark_hash_mismatch",
        "gs4a5_missing_test_receipt",
    ],
)
def test_evaluate_gate_gs4a_fails_if_any_subgate_fails(failure_case: str) -> None:
    """R03-honest gate contract: never relax thresholds; ANY failing sub-gate forces overall FAIL."""
    chronos = _passing_chronos_eval()
    nanonasc = _passing_nanonasc_eval()
    nmd_hepg2 = _passing_nmd_summary("hepg2_loro")
    amp_splits = _passing_amplitude_splits(include_test=True)
    swap_audit = _passing_swap_audit()
    gov = _passing_governance()
    receipt: SingleTouchTestReceipt | None = _passing_receipt()

    if failure_case == "gs4a1_r_delta_3h":
        nanonasc = replace(nanonasc, r_delta_3h=0.69)
    elif failure_case == "gs4a1_r_synth_3h":
        nanonasc = replace(nanonasc, r_synth_3h=0.68)
    elif failure_case == "gs4a1_r_delta_g2m":
        nanonasc = replace(nanonasc, r_delta_g2m=0.65)
    elif failure_case == "gs4a1_r_synth_g2m":
        nanonasc = replace(nanonasc, r_synth_g2m=0.66)
    elif failure_case == "gs4a1_r_actd":
        nanonasc = replace(nanonasc, r_delta_actd_orthogonal=0.60)
    elif failure_case == "gs4a2_tria_mean":
        chronos = replace(chronos, tria_val_spearman_mean47=0.49)
    elif failure_case == "gs4a2_tria_hepg2":
        chronos = replace(chronos, tria_val_spearman_hepg2=0.44)
    elif failure_case == "gs4a2_penta_mean":
        chronos = replace(chronos, penta_val_spearman_mean47=0.39)
    elif failure_case == "gs4a2_dpcr_path_violation":
        bad_path = replace(_passing_path_audit(), violation_count=1, max_bound_violation=0.05, passed=False)
        chronos = replace(chronos, tria_dpcr_monotonicity_audit=bad_path)
    elif failure_case == "gs4a2_nanonasc_path_violation":
        bad_path = replace(_passing_path_audit(), violation_count=2, max_bound_violation=0.10, passed=False)
        nanonasc = replace(nanonasc, plausible_path_audit=bad_path)
    elif failure_case == "gs4a3_loro_all_low":
        nmd_hepg2 = replace(nmd_hepg2, raw_dir_acc_all=0.70, stage4_dir_acc_all=0.74)
    elif failure_case == "gs4a3_loro_core_nmd_low":
        nmd_hepg2 = replace(nmd_hepg2, raw_dir_acc_core_nmd=0.75, stage4_dir_acc_core_nmd=0.79)
    elif failure_case == "gs4a3_regression_vs_raw":
        nmd_hepg2 = replace(nmd_hepg2, raw_dir_acc_all=0.86, stage4_dir_acc_all=0.80)
    elif failure_case == "gs4a4_val_rec_nonpositive":
        amp_splits["val"] = replace(amp_splits["val"], calibrated_rec_vs_meanshift=0.0)
    elif failure_case == "gs4a4_transport_jsd_gain_nonpositive":
        amp_splits["Transport"] = replace(amp_splits["Transport"], jsd_gain_vs_raw=-0.002)
    elif failure_case == "gs4a4_test_jsd_gain_nonpositive":
        amp_splits["test"] = replace(amp_splits["test"], jsd_gain_vs_raw=0.0)
    elif failure_case == "gs4a4_swap_err_exceeds_tol":
        swap_audit = replace(swap_audit, max_gamma_swap_err=1e-6, passed=False)
    elif failure_case == "gs4a4_swap_err_exceeds_tol_even_if_passed_true":
        swap_audit = replace(swap_audit, max_gamma_swap_err=1e-6, passed=True)
    elif failure_case == "gs4a4_k562_rows_nonzero":
        gov = replace(gov, k562_treated_rows_in_amplitude_fit=1, passed=False)
    elif failure_case == "gs4a4_k562_rows_nonzero_even_if_passed_true":
        gov = replace(gov, k562_treated_rows_in_amplitude_fit=1, passed=True)
    elif failure_case == "gs4a5_d037_touched":
        gov = replace(gov, d037_confirmation_locked_touched=True, passed=False)
    elif failure_case == "gs4a5_d037_touched_even_if_passed_true":
        gov = replace(gov, d037_confirmation_locked_touched=True, passed=True)
    elif failure_case == "gs4a5_val_rows_nonzero_even_if_passed_true":
        gov = replace(gov, val_rows_in_amplitude_fit=1, passed=True)
    elif failure_case == "gs4a5_eval_only_training":
        gov = replace(gov, allow_training_on_eval_only_outputs=True, passed=True)
    elif failure_case == "gs4a5_include_nuisance":
        gov = replace(gov, include_nuisance_at_eval=True, passed=True)
    elif failure_case == "gs4a5_benchmark_hash_mismatch":
        gov = replace(gov, benchmark_source_hash="0" * 64, passed=True)
    elif failure_case == "gs4a5_missing_test_receipt":
        receipt = None

    report = evaluate_gate_gs4a(
        eval_mode="single_touch_test",
        chronos_eval=chronos,
        nanonasc_eval=nanonasc,
        nmd_hepg2_loro=nmd_hepg2,
        nmd_k562_test=_passing_nmd_summary("k562_test"),
        amplitude_metrics_by_split=amp_splits,
        amplitude_swap_audit=swap_audit,
        oracle_diagnostics=(_passing_oracle(),),
        governance_audit=gov,
        test_receipt=receipt,
        cfg=GateGS4AConfig(),
    )
    assert report.overall_status == "FAIL", f"Expected overall_status == 'FAIL' for {failure_case}"
    assert any(status == "FAIL" for status in report.subgate_statuses.values())


def test_write_single_touch_gs4a_report_guard_and_val_only_overwrite(tmp_path: Path) -> None:
    # 1) val_only mode permits repeated writes (preflight overwrite allowed).
    val_report = evaluate_gate_gs4a(
        eval_mode="val_only",
        chronos_eval=_passing_chronos_eval(),
        nanonasc_eval=_passing_nanonasc_eval(),
        nmd_hepg2_loro=_passing_nmd_summary("hepg2_loro"),
        nmd_k562_test=None,
        amplitude_metrics_by_split=_passing_amplitude_splits(include_test=False),
        amplitude_swap_audit=_passing_swap_audit(),
        oracle_diagnostics=(_passing_oracle(),),
        governance_audit=_passing_governance(),
        test_receipt=None,
        cfg=GateGS4AConfig(),
    )
    assert val_report.overall_status == "PASS"
    val_path = tmp_path / "m16-val-preflight.json"
    p1 = write_single_touch_gs4a_report(val_report, val_path)
    assert p1 == val_path
    assert val_path.exists()
    p2 = write_single_touch_gs4a_report(val_report, val_path)
    assert p2 == val_path
    loaded_val = json.loads(val_path.read_text(encoding="utf-8"))
    assert loaded_val["eval_mode"] == "val_only"

    # 2) single_touch_test mode writes once, then refuses overwrite with SingleTouchGuardError.
    test_report = evaluate_gate_gs4a(
        eval_mode="single_touch_test",
        chronos_eval=_passing_chronos_eval(),
        nanonasc_eval=_passing_nanonasc_eval(),
        nmd_hepg2_loro=_passing_nmd_summary("hepg2_loro"),
        nmd_k562_test=_passing_nmd_summary("k562_test"),
        amplitude_metrics_by_split=_passing_amplitude_splits(include_test=True),
        amplitude_swap_audit=_passing_swap_audit(),
        oracle_diagnostics=(_passing_oracle(),),
        governance_audit=_passing_governance(),
        test_receipt=_passing_receipt(),
        cfg=GateGS4AConfig(),
    )
    test_path = tmp_path / "m16-gate-gs4a-report.json"
    written = write_single_touch_gs4a_report(test_report, test_path)
    assert written == test_path
    assert test_path.exists()
    original_bytes = test_path.read_bytes()
    parsed = json.loads(original_bytes.decode("utf-8"))
    assert parsed["eval_mode"] == "single_touch_test"
    assert parsed["overall_status"] == "PASS"

    # Second write MUST raise SingleTouchGuardError and leave original report intact.
    with pytest.raises(SingleTouchGuardError):
        write_single_touch_gs4a_report(test_report, test_path)
    assert test_path.read_bytes() == original_bytes
