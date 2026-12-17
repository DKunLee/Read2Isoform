"""Blind adversarial test suite for `population_decoder` & `eval_gs4` (`M17-T3`).

Authored strictly from `docs/milestones/M17-stage4b-closed-loop.md`,
`src/read2iso/stage4/population_decoder.pyi`, and `src/read2iso/stage4/eval_gs4.pyi`
without inspecting any `src/**/*.py` file.
"""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from read2iso.stage4.population_decoder import (
    LONGCELL_MIN_CELLS,
    POPULATION_MEAN_TOL,
    PopulationDecoderConfig,
    compute_energy_distance,
    compute_isoform_wasserstein_1,
    decode_control_covariance_copula,
    decode_mean_preserving_population,
    evaluate_longcell_population_decoder,
    fit_control_covariance,
    load_longcell_gene_matrices,
    measure_logit_recentering_jensen_bias,
)

EXPECTED_BENCHMARK_HASH = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"


def _make_synthetic_cell_counts(
    *, n_cells: int, k_iso: int, seed: int, scale: float = 20.0
) -> np.ndarray:
    """Generate nonnegative single-cell isoform count matrix `(n_cells, k_iso)` with dispersion."""
    rng = np.random.default_rng(seed)
    base = np.linspace(0.5, 2.5, k_iso, dtype=np.float64)
    counts = np.exp(rng.normal(0.0, 0.9, size=(n_cells, k_iso))) * base[None, :] * (scale / 3.0)
    counts[rng.uniform(0.0, 1.0, size=(n_cells, k_iso)) < 0.15] = 0.0
    return counts.astype(np.float64)


class TestMeanPreservingPopulationDecoder:
    """Tests for `fit_control_covariance`, exact abundance-space decoding, and Jensen bias."""

    def test_constants_and_control_covariance_validation(self) -> None:
        assert POPULATION_MEAN_TOL <= 1e-12
        assert LONGCELL_MIN_CELLS >= 2

        counts = _make_synthetic_cell_counts(n_cells=60, k_iso=4, seed=1)
        iso_ids = ("ISO_0", "ISO_1", "ISO_2", "ISO_3")
        params = fit_control_covariance("GENE_A", iso_ids, counts)
        assert params.gene_id == "GENE_A"
        assert params.isoform_ids == iso_ids
        assert params.n_ctrl_cells == 60
        assert params.log_cov.shape == (4, 4)
        assert np.allclose(params.log_cov, params.log_cov.T, atol=1e-12)
        eigvals = np.linalg.eigvalsh(params.log_cov)
        assert np.all(eigvals > 0.0)
        assert params.zero_inflation.shape == (4,)
        assert np.all((params.zero_inflation >= 0.0) & (params.zero_inflation <= 1.0))

        # Validation error guards (1D, < 2 cells, negative, NaN, isoform count mismatch)
        bad_neg = counts.copy()
        bad_neg[0, 0] = -1.0
        bad_nan = counts.copy()
        bad_nan[1, 1] = np.nan
        for bad_isos, bad_arr in [
            (iso_ids, counts[0]),
            (iso_ids, counts[:1]),
            (iso_ids, bad_neg),
            (iso_ids, bad_nan),
            (("ISO_0", "ISO_1"), counts),
        ]:
            with pytest.raises(ValueError):
                fit_control_covariance("GENE_A", bad_isos, bad_arr)

    def test_exact_mean_conservation_nonnegativity_and_zero_abundance_edge_case(self) -> None:
        counts = _make_synthetic_cell_counts(n_cells=80, k_iso=4, seed=2)
        iso_ids = ("ISO_0", "ISO_1", "ISO_2", "ISO_3")
        cov_params = fit_control_covariance("GENE_MEAN", iso_ids, counts)
        cfg = PopulationDecoderConfig(clip_log_factor=4.0, min_dispersion=1e-3, ridge_cov=1e-4, seed=7)

        # Unscaled exact conservation (< 1e-12) for bulk_mean <= 1000.0 (float64 ULP safe)
        bulk_mean = np.array([0.02, 5.5, 240.0, 950.0], dtype=np.float64)
        res = decode_mean_preserving_population(bulk_mean, cov_params, n_cells=500, cfg=cfg, seed=11)
        assert res.gene_id == "GENE_MEAN"
        assert res.cell_abundances.shape == (500, 4)
        assert res.cell_psi.shape == (500, 4)
        assert res.min_abundance >= 0.0
        assert np.all(res.cell_abundances >= 0.0)
        assert np.all(np.isfinite(res.cell_abundances))
        assert res.max_abs_mean_err < 1e-12
        empirical_mean = np.mean(res.cell_abundances, axis=0)
        assert float(np.max(np.abs(empirical_mean - bulk_mean))) < 1e-12
        assert np.allclose(res.cell_psi.sum(axis=1), 1.0, atol=1e-12)
        assert math.isfinite(res.mean_shannon_entropy) and res.mean_shannon_entropy >= 0.0
        assert math.isfinite(res.mean_psi_variance) and res.mean_psi_variance >= 0.0

        # Large-scale abundance check using relative tolerance (float64 ULP at 12500.0 is 1.82e-12)
        bulk_large = np.array([1.0, 500.0, 12500.0, 25000.0], dtype=np.float64)
        res_hi = decode_mean_preserving_population(bulk_large, cov_params, n_cells=500, cfg=cfg, seed=14)
        assert res_hi.min_abundance >= 0.0
        assert np.allclose(np.mean(res_hi.cell_abundances, axis=0), bulk_large, rtol=1e-12, atol=1e-12)

        # Partial zero-abundance edge case: mu_k == 0 -> x_{n,k} == 0 for every cell n
        bulk_with_zeros = np.array([0.0, 18.25, 0.0, 4.75], dtype=np.float64)
        res_z = decode_mean_preserving_population(bulk_with_zeros, cov_params, n_cells=300, cfg=cfg, seed=12)
        assert np.all(res_z.cell_abundances[:, 0] == 0.0)
        assert np.all(res_z.cell_abundances[:, 2] == 0.0)
        assert res_z.min_abundance >= 0.0
        assert res_z.max_abs_mean_err < 1e-12
        assert float(np.max(np.abs(np.mean(res_z.cell_abundances, axis=0) - bulk_with_zeros))) < 1e-12

        # All-zero bulk_mean edge case: abundances == 0 and cell_psi remains finite
        bulk_all_zero = np.zeros(4, dtype=np.float64)
        res_zero = decode_mean_preserving_population(bulk_all_zero, cov_params, n_cells=100, cfg=cfg, seed=13)
        assert np.all(res_zero.cell_abundances == 0.0)
        assert res_zero.min_abundance >= 0.0
        assert res_zero.max_abs_mean_err < 1e-12
        assert np.all(np.isfinite(res_zero.cell_psi))
        assert np.all((res_zero.cell_psi >= 0.0) & (res_zero.cell_psi <= 1.0))

        # Validation errors on decode (n_cells < 2, negative, NaN, K mismatch)
        for bad_mu, n_c in [
            (bulk_mean, 1),
            (np.array([-0.1, 1.0, 2.0, 3.0]), 20),
            (np.array([np.nan, 1.0, 2.0, 3.0]), 20),
            (np.array([1.0, 2.0]), 20),
        ]:
            with pytest.raises(ValueError):
                decode_mean_preserving_population(bad_mu, cov_params, n_cells=n_c)

    def test_measure_logit_recentering_jensen_bias_strictly_positive_under_dispersion(self) -> None:
        bulk_psi = np.array([0.82, 0.13, 0.05], dtype=np.float64)
        log_cov = np.array([[1.4, 0.1, -0.1], [0.1, 1.2, 0.0], [-0.1, 0.0, 1.6]], dtype=np.float64)
        bias = measure_logit_recentering_jensen_bias(bulk_psi, log_cov, n_cells=4000, seed=0)
        assert math.isfinite(bias) and bias > 1e-3
        assert measure_logit_recentering_jensen_bias(bulk_psi, np.zeros((3, 3)), n_cells=500, seed=0) < 1e-12


class TestLongcellLoaderAndPopulationEval:
    """Tests for 5-col & R-indexed 6-col `Longcell` TSV parsing and distributional evaluation."""

    def test_load_longcell_gene_matrices_5col_and_r_indexed_6col(self, tmp_path: Path) -> None:
        header = "cell\tgene\tisoform\texprs\ttranssymbol\n"
        # Gene G1 (4 cells, 2 isoforms), Gene G2 (3 cells, 2 isoforms), Gene G_SPARSE (1 cell -> dropped)
        rows = [
            ("C1", "G1", "G1_I1", "10", "G1-201"), ("C1", "G1", "G1_I2", "5", "G1-202"),
            ("C2", "G1", "G1_I1", "8", "G1-201"), ("C2", "G1", "G1_I2", "2", "G1-202"),
            ("C3", "G1", "G1_I1", "6", "G1-201"), ("C4", "G1", "G1_I2", "9", "G1-202"),
            ("C1", "G2", "G2_I1", "4", "G2-201"), ("C2", "G2", "G2_I1", "7", "G2-201"),
            ("C2", "G2", "G2_I2", "3", "G2-202"), ("C3", "G2", "G2_I2", "11", "G2-202"),
            ("C1", "G_SPARSE", "GS_I1", "15", "GS-201"),
        ]
        tsv_5, tsv_6 = tmp_path / "jurkat_5col.tsv", tmp_path / "jurkat_6col_r.tsv"
        tsv_5.write_text(header + "".join("\t".join(r) + "\n" for r in rows), encoding="utf-8")
        tsv_6.write_text(
            header + "".join(f"{i}\t" + "\t".join(r) + "\n" for i, r in enumerate(rows, start=1)),
            encoding="utf-8",
        )
        mats_5 = load_longcell_gene_matrices(tsv_5, min_cells=3)
        mats_6 = load_longcell_gene_matrices(tsv_6, min_cells=3)
        assert set(mats_5.keys()) == {"G1", "G2"} and set(mats_6.keys()) == {"G1", "G2"}
        for gene in ("G1", "G2"):
            assert mats_5[gene][0] == mats_6[gene][0] and np.array_equal(mats_5[gene][1], mats_6[gene][1])
        iso_g1, arr_g1 = mats_5["G1"]
        assert arr_g1.shape == (4, 2)
        assert float(arr_g1[:, iso_g1.index("G1_I1")].sum()) == pytest.approx(24.0)
        assert float(arr_g1[:, iso_g1.index("G1_I2")].sum()) == pytest.approx(16.0)

    def test_distances_copula_and_evaluate_longcell_population_decoder(self) -> None:
        rng = np.random.default_rng(77)
        a = rng.dirichlet(np.array([4.0, 1.5, 1.0]), size=80)
        b = rng.dirichlet(np.array([1.0, 4.0, 2.0]), size=90)

        assert compute_energy_distance(a, a) < 1e-12
        e_ab = compute_energy_distance(a, b)
        e_ba = compute_energy_distance(b, a)
        assert e_ab > 0.0
        assert abs(e_ab - e_ba) < 1e-12

        assert compute_isoform_wasserstein_1(a, a) < 1e-12
        w_ab = compute_isoform_wasserstein_1(a, b)
        w_ba = compute_isoform_wasserstein_1(b, a)
        assert w_ab > 0.0
        assert abs(w_ab - w_ba) < 1e-12
        # Analytical 2-isoform extreme check: all [1,0] vs all [0,1] -> mean W1 == 1.0
        p0 = np.tile(np.array([1.0, 0.0]), (20, 1))
        p1 = np.tile(np.array([0.0, 1.0]), (20, 1))
        assert compute_isoform_wasserstein_1(p0, p1) == pytest.approx(1.0, abs=1e-12)

        # Evaluate full Longcell benchmark vs analytical control-covariance copula
        ctrl_g1 = _make_synthetic_cell_counts(n_cells=120, k_iso=3, seed=101, scale=25.0)
        ctrl_g2 = _make_synthetic_cell_counts(n_cells=100, k_iso=4, seed=102, scale=30.0)
        tgt_g1 = _make_synthetic_cell_counts(n_cells=110, k_iso=3, seed=103, scale=35.0)
        tgt_g2 = _make_synthetic_cell_counts(n_cells=95, k_iso=4, seed=104, scale=20.0)

        cov_g1 = fit_control_covariance("G1", ("I0", "I1", "I2"), ctrl_g1)
        copula_res = decode_control_covariance_copula(tgt_g1.mean(axis=0), cov_g1, n_cells=110, seed=0)
        assert copula_res.cell_abundances.shape == (110, 3)
        assert np.all(copula_res.cell_abundances >= 0.0)
        assert np.all(np.isfinite(copula_res.cell_psi))

        ctrl_matrices = {"G1": (("I0", "I1", "I2"), ctrl_g1), "G2": (("J0", "J1", "J2", "J3"), ctrl_g2)}
        target_matrices = {"G1": (("I0", "I1", "I2"), tgt_g1), "G2": (("J0", "J1", "J2", "J3"), tgt_g2)}
        metrics = evaluate_longcell_population_decoder(
            ctrl_matrices, target_matrices, cohort_name="jurkat_synthetic", cfg=PopulationDecoderConfig(seed=0)
        )
        assert metrics.cohort_name == "jurkat_synthetic" and metrics.n_genes == 2 and metrics.n_cells_evaluated > 0
        assert metrics.max_abs_mean_err < 1e-12 and metrics.min_abundance >= 0.0
        assert metrics.passed_mean_conservation is True and metrics.logit_recentering_bias_observed > 0.0
        for val in (
            metrics.decoder_energy_distance, metrics.copula_energy_distance,
            metrics.decoder_wasserstein_1, metrics.copula_wasserstein_1,
            metrics.decoder_entropy_mae, metrics.copula_entropy_mae,
        ):
            assert math.isfinite(val) and val >= 0.0


def _status_str(status: object) -> str:
    return str(getattr(status, "value", status)).upper()


def _make_dummy_receipt(receipt_cls: type, tmp_path: Path) -> object:
    """Construct a valid `SingleTouchTestReceipt` dynamically from dataclass fields."""
    kwargs: dict[str, object] = {}
    for field in dataclasses.fields(receipt_cls):
        if field.default is not dataclasses.MISSING or field.default_factory is not dataclasses.MISSING:
            continue
        name = field.name.lower()
        ann = str(field.type)
        if "bool" in ann:
            kwargs[field.name] = False if "touched" in name else True
        elif "int" in ann:
            kwargs[field.name] = 100
        elif "float" in ann:
            kwargs[field.name] = 1.0
        elif "path" in name and "Path" in ann and "str" not in ann:
            kwargs[field.name] = tmp_path / "test.tsv.gz"
        elif "sha256" in name or "hash" in name or "digest" in name:
            kwargs[field.name] = "a" * 64
        elif "time" in name or "utc" in name or "date" in name:
            kwargs[field.name] = "2026-12-14T00:00:00Z"
        elif "path" in name or "file" in name:
            kwargs[field.name] = str(tmp_path / "test.tsv.gz")
        elif "tuple" in ann:
            kwargs[field.name] = ()
        elif "dict" in ann or "mapping" in ann:
            kwargs[field.name] = {}
        else:
            kwargs[field.name] = f"dummy_{field.name}"
    return receipt_cls(**kwargs)


def _build_passing_gs4_inputs() -> dict[str, object]:
    """Build cleanly passing inputs across G-S4.1..G-S4.5 for `eval_gs4` contract tests."""
    from read2iso.stage4.closed_loop_ode import StiffSolverAuditReport, TrajectoryEvalMetrics
    from read2iso.stage4.eval_gs4 import Stage4BGovernanceAudit
    from read2iso.stage4.population_decoder import SingleCellEvalMetrics
    from read2iso.stage4.signed_feedback import FeedbackAblationMetrics, FeedbackSwapAuditReport

    stiff = StiffSolverAuditReport(
        rel_l2_m=2.0e-5, rel_l2_P=1.5e-5, rel_l2_psi=7.0e-7,
        max_abs_swap_err_m=1.0e-15, max_abs_swap_err_P=1.0e-15, max_abs_swap_err_psi=1.0e-15,
        min_m=0.0, min_P=0.0, all_finite=True,
        etd2rk_runtime_ms=80.0, radau_runtime_ms=250.0, passed=True,
    )
    val_fb = FeedbackAblationMetrics(
        split_name="val", n_contrasts=500, n_genes=120,
        dynamic_jsd=0.095, static_comp_jsd=0.098, zero_feedback_jsd=0.102,
        feedback_sign_shuffled_jsd=0.108, meanshift_jsd=0.101, dynamic_rec_vs_meanshift=0.059,
        dynamic_systema_pearson=0.31, static_comp_systema_pearson=0.29,
        zero_feedback_systema_pearson=0.25, feedback_sign_shuffled_systema_pearson=0.18,
        jsd_gain_vs_zero_fb=0.007, ci_low_vs_zero_fb=0.004, ci_high_vs_zero_fb=0.010,
        jsd_gain_vs_static_comp=0.003, ci_low_vs_static_comp=0.001, ci_high_vs_static_comp=0.005,
        jsd_gain_vs_sign_shuffled=0.013, ci_low_vs_sign_shuffled=0.009, ci_high_vs_sign_shuffled=0.017,
        systema_gain_vs_sign_shuffled=0.13,
        repressor_dynamic_jsd=0.090, repressor_zero_fb_jsd=0.105, repressor_direction_acc=0.78,
        nmd_dynamic_jsd=0.088, nmd_direction_acc=0.81,
    )
    transport_fb = dataclasses.replace(val_fb, split_name="transport", dynamic_rec_vs_meanshift=0.0023)
    test_fb = dataclasses.replace(val_fb, split_name="test")
    swap_audit = FeedbackSwapAuditReport(
        n_records_audited=64, max_dynamic_swap_err=2.0e-15,
        max_static_swap_err=2.0e-15, tolerance=1e-12, passed=True,
    )
    xu_val = TrajectoryEvalMetrics(
        cohort_name="xu_val", n_genes=80, n_timepoints=4,
        model_mae=0.049, model_jsd=0.031, day0_mae=0.062, day0_jsd=0.045,
        eq3_decoupled_mae=0.055, eq3_decoupled_jsd=0.038,
        linear_ar_mae=0.058, linear_ar_jsd=0.041,
        mae_gain_vs_eq3=0.006, jsd_gain_vs_eq3=0.007, d037_clean=True,
    )
    gse = dataclasses.replace(xu_val, cohort_name="gse245323")
    schubert = dataclasses.replace(xu_val, cohort_name="schubert")
    pop = SingleCellEvalMetrics(
        cohort_name="jurkat", n_genes=50, n_cells_evaluated=5688,
        decoder_energy_distance=0.04, copula_energy_distance=0.06,
        decoder_wasserstein_1=0.05, copula_wasserstein_1=0.07,
        decoder_entropy_mae=0.03, copula_entropy_mae=0.05,
        max_abs_mean_err=1e-15, min_abundance=0.0,
        logit_recentering_bias_observed=0.042, passed_mean_conservation=True,
    )
    gov = Stage4BGovernanceAudit(
        d037_confirmation_locked_touched=False, gse245324_local_touched=False,
        d037_excluded_gene_count=20, allow_training_on_eval_only_outputs=False,
        eval_only_blocked_models=("AlphaFold 3", "AlphaGenome", "AlphaGenome Atlas", "AlphaGenome 2"),
        include_nuisance_at_eval=False, k562_treated_rows_in_fit=0, val_rows_in_fit=0,
        schubert_zero_shot_only=True, benchmark_source_hash=EXPECTED_BENCHMARK_HASH,
        expected_benchmark_source_hash=EXPECTED_BENCHMARK_HASH, passed=True,
    )
    return {
        "stiff_solver_audit": stiff,
        "feedback_metrics_by_split": {"val": val_fb, "transport": transport_fb, "test": test_fb},
        "feedback_swap_audit": swap_audit,
        "trajectory_metrics": {"xu_val": xu_val, "gse245323": gse, "schubert": schubert},
        "population_metrics": pop,
        "governance_audit": gov,
    }


class TestEvalGS4Contract:
    """Contract tests for `read2iso.stage4.eval_gs4` (imports inside methods for Wave 1/Wave 2 staging)."""

    def test_single_touch_guard_refuses_overwrite_and_serializes_receipt(self, tmp_path: Path) -> None:
        from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt
        from read2iso.stage4.eval_gs4 import (
            GATE_GS4_SCHEMA_VERSION,
            Stage4BSingleTouchGuardError,
            evaluate_gate_gs4,
            gate_gs4_report_to_dict,
            write_single_touch_gs4_report,
        )

        inputs = _build_passing_gs4_inputs()
        receipt = _make_dummy_receipt(SingleTouchTestReceipt, tmp_path)
        report = evaluate_gate_gs4(eval_mode="single_touch_test", test_receipt=receipt, **inputs)

        assert report.schema_version == GATE_GS4_SCHEMA_VERSION
        assert report.eval_mode == "single_touch_test"
        assert report.test_receipt is receipt
        assert _status_str(report.overall_status) == "PASS"
        assert len(report.subgate_statuses) == 5

        out_path = tmp_path / "m17-gate-gs4-report.json"
        written = write_single_touch_gs4_report(report, out_path)
        assert written == out_path
        assert out_path.exists()
        payload = json.loads(out_path.read_text(encoding="utf-8"))
        expected_payload = json.loads(json.dumps(gate_gs4_report_to_dict(report)))
        assert payload == expected_payload

        # Second write to existing single_touch_test report MUST raise Stage4BSingleTouchGuardError
        with pytest.raises(Stage4BSingleTouchGuardError):
            write_single_touch_gs4_report(report, out_path)

        # val_only preflight report is distinct and allows rewriting
        val_report = evaluate_gate_gs4(eval_mode="val_only", test_receipt=None, **inputs)
        assert "FAIL" not in _status_str(val_report.overall_status)
        val_path = tmp_path / "m17-val-only.json"
        write_single_touch_gs4_report(val_report, val_path)
        write_single_touch_gs4_report(val_report, val_path)

    def test_unresolved_dimensions_disclose_sequential_ab_and_crispore_seq(self) -> None:
        from read2iso.stage4.eval_gs4 import build_stage4b_unresolved_dimensions, evaluate_gate_gs4

        inputs = _build_passing_gs4_inputs()
        entries = build_stage4b_unresolved_dimensions(
            feedback_metrics_by_split=inputs["feedback_metrics_by_split"],
            trajectory_metrics=inputs["trajectory_metrics"],
            population_metrics=inputs["population_metrics"],
        )
        assert len(entries) >= 2
        blob = " | ".join(str(e).lower() for e in entries)
        assert ("a -> b" in blob) or ("sequential" in blob) or ("exogenous" in blob)
        assert "crispore" in blob
        assert ("unresolved" in blob) or ("unavailable" in blob)

        report = evaluate_gate_gs4(eval_mode="val_only", **inputs)
        assert len(report.unresolved_dimensions) >= 2

    def test_governance_and_subgate_violations_fail_gate_gs4(self) -> None:
        from read2iso.stage4.eval_gs4 import evaluate_gate_gs4

        base = _build_passing_gs4_inputs()
        gov_ok = base["governance_audit"]

        # Keep passed=True on mutated governance fixtures so evaluate_gate_gs4 MUST check fields itself
        gov_breaches = [
            dataclasses.replace(gov_ok, d037_confirmation_locked_touched=True, passed=True),
            dataclasses.replace(gov_ok, gse245324_local_touched=True, passed=True),
            dataclasses.replace(gov_ok, allow_training_on_eval_only_outputs=True, passed=True),
            dataclasses.replace(gov_ok, k562_treated_rows_in_fit=1, passed=True),
            dataclasses.replace(gov_ok, val_rows_in_fit=1, passed=True),
            dataclasses.replace(gov_ok, include_nuisance_at_eval=True, passed=True),
            dataclasses.replace(gov_ok, schubert_zero_shot_only=False, passed=True),
            dataclasses.replace(gov_ok, benchmark_source_hash="0" * 64, passed=True),
        ]
        for bad_gov in gov_breaches:
            rep = evaluate_gate_gs4(eval_mode="val_only", **{**base, "governance_audit": bad_gov})
            assert "FAIL" in _status_str(rep.overall_status)

        # single_touch_test without test_receipt MUST raise ValueError or fail overall_status
        try:
            rep_no_rcpt = evaluate_gate_gs4(eval_mode="single_touch_test", test_receipt=None, **base)
        except ValueError:
            pass
        else:
            assert "FAIL" in _status_str(rep_no_rcpt.overall_status)

        # G-S4.1..G-S4.4 breaches (keeping caller passed=True / passed_mean_conservation=True)
        bad_val_fb = dataclasses.replace(
            base["feedback_metrics_by_split"]["val"], jsd_gain_vs_sign_shuffled=-0.01, ci_low_vs_sign_shuffled=-0.02
        )
        bad_swap = dataclasses.replace(base["feedback_swap_audit"], max_dynamic_swap_err=1e-6, passed=True)
        bad_xu = dataclasses.replace(base["trajectory_metrics"]["xu_val"], mae_gain_vs_eq3=-0.005)
        subgate_breaches = [
            {"stiff_solver_audit": dataclasses.replace(base["stiff_solver_audit"], rel_l2_psi=5e-3, passed=True)},
            {"feedback_metrics_by_split": {**base["feedback_metrics_by_split"], "val": bad_val_fb}},
            {"feedback_swap_audit": bad_swap},
            {"trajectory_metrics": {**base["trajectory_metrics"], "xu_val": bad_xu}},
            {"population_metrics": dataclasses.replace(base["population_metrics"], max_abs_mean_err=1e-5, passed_mean_conservation=True)},
        ]
        for override in subgate_breaches:
            rep = evaluate_gate_gs4(eval_mode="val_only", **{**base, **override})
            assert "FAIL" in _status_str(rep.overall_status)
