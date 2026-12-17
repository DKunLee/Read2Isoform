"""Blind contract and adversarial tests for `read2iso.stage1r.calibration_eval` (M12-T2 / M12-C2).

Written strictly against `src/read2iso/stage1r/calibration_eval.pyi`,
`src/read2iso/stage1r/{bench,observation_v2,tokenizer_v2}.pyi`, and
`docs/milestones/M12-stage1r-ingest.md` with direct per-module imports and zero skips.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.calibration_eval import (
    CrossPlatformPairResult,
    EMAuditSummary,
    GateGS1RReport,
    GateGS1RThresholds,
    IdentifiabilityAuditSummary,
    SwitchRecoverySummary,
    assemble_gate_gs1r_report,
    audit_identifiability_and_isomatch,
    audit_phase2_em_records,
    evaluate_cross_platform_pair,
    evaluate_switch_and_j_recovery,
    fit_training_only_calibrators,
    load_gate_gs1r_report,
    save_gate_gs1r_report,
)
from read2iso.stage1r.observation_v2 import (
    CaptureCalibrationConfig,
    PlatformCaptureCalibrator,
    PlatformType,
    RegularizedEMConfig,
)
from read2iso.stage1r.tokenizer_v2 import (
    CatalogTranscriptEntry,
    DesignIdentifiabilityReport,
    IsoMatchIndex,
    compute_design_identifiability,
)
from read2iso.tokenizer import TranscriptStructure


def _make_record(
    matrix: np.ndarray,
    *,
    gene_id: str = "GENE1",
    sample_id: str = "S1",
    time: float = 0.0,
    replicate: int = 0,
) -> ReadLikelihoods:
    csr = sparse.csr_array(np.asarray(matrix, dtype=np.float64))
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=time, replicate=replicate, a=csr)


def _make_tx(
    tx_id: str,
    exons: tuple[tuple[int, int], ...],
    *,
    gene_id: str = "ENSG00000100001",
    chrom: str = "chr1",
    strand: str = "+",
) -> TranscriptStructure:
    return TranscriptStructure(
        transcript_id=tx_id,
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,  # type: ignore[arg-type]
        exons=exons,
    )


def _platform_capture_curve(platform: PlatformType, lengths: np.ndarray, gc: np.ndarray) -> np.ndarray:
    """Smooth realistic length + GC capture efficiency curve per long-read platform."""
    log_l = np.log(lengths / 2000.0)
    gc_c = gc - 0.50
    if platform == "PACBIO_KINNEX":
        log_eff = 0.75 * log_l - 0.20 * (log_l**2) + 2.2 * gc_c
    elif platform == "ONT_CDNA":
        log_eff = -0.65 * log_l - 0.15 * (log_l**2) - 1.8 * gc_c
    elif platform == "ONT_DRNA":
        log_eff = -0.95 * log_l - 0.10 * (log_l**2) + 0.9 * gc_c
    else:
        log_eff = np.zeros_like(lengths, dtype=np.float64)
    eff = np.exp(log_eff)
    return eff / np.exp(np.mean(np.log(eff)))


def _simulate_gene_reads(
    rng: np.random.Generator,
    true_pi: np.ndarray,
    capture_w: np.ndarray,
    n_reads: int,
    *,
    ambiguity: float = 0.08,
) -> np.ndarray:
    """Generate a column-stochastic read-likelihood matrix under capture bias `capture_w`.

    Read types follow `Q @ theta` where `theta_k ∝ capture_w[k] * true_pi[k]` and `Q` has
    unit column sums, so the exact MLE of read fractions is `theta` and capture-corrected
    EM recovers `true_pi`.
    """
    k = true_pi.shape[0]
    theta = true_pi * capture_w
    theta = theta / np.sum(theta)
    if k == 1 or ambiguity <= 0.0:
        q_mat = np.eye(k, dtype=np.float64)
    else:
        off = ambiguity / (k - 1)
        q_mat = np.full((k, k), off, dtype=np.float64)
        np.fill_diagonal(q_mat, 1.0 - ambiguity)
    mix_probs = q_mat @ theta
    counts = rng.multinomial(n_reads, mix_probs)
    rows = [np.tile(q_mat[t_idx], (int(cnt), 1)) for t_idx, cnt in enumerate(counts) if cnt > 0]
    return np.vstack(rows)


def _matrix_with_exact_kappa(target_kappa: float, n_rows_per_vec: int = 20) -> np.ndarray:
    """Construct a non-negative 2-column matrix with exact condition number `target_kappa`."""
    cos_t = (target_kappa**2 - 1.0) / (target_kappa**2 + 1.0)
    sin_t = (2.0 * target_kappa) / (target_kappa**2 + 1.0)
    base = np.array([[1.0, cos_t], [0.0, sin_t]], dtype=np.float64)
    return np.repeat(base, n_rows_per_vec, axis=0)


class TestTrainingOnlyCalibratorFit:
    def test_fit_training_only_calibrators_succeeds_on_train_split(self) -> None:
        rng = np.random.default_rng(12345)
        n_ctrl = 64
        lengths = np.exp(rng.uniform(np.log(400.0), np.log(8000.0), size=n_ctrl))
        gc = rng.uniform(0.30, 0.72, size=n_ctrl)
        ref_abund = rng.uniform(0.5, 5.0, size=n_ctrl)
        ref_abund /= np.sum(ref_abund)

        counts_by_platform: dict[PlatformType, np.ndarray] = {}
        for platform in ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX"):
            eff = _platform_capture_curve(platform, lengths, gc)
            counts_by_platform[platform] = 50000.0 * ref_abund * eff

        split_roles: dict[str, SplitRole] = {
            "lb_train_1": "train",
            "lb_train_2": "train",
            "lb_val_1": "val",
            "schubert_test_1": "test",
            "conf_chr8_1": "confirmation_locked",
        }
        calibrators = fit_training_only_calibrators(
            counts_by_platform,
            ref_abund,
            lengths,
            gc,
            config=CaptureCalibrationConfig(n_length_knots=4, n_gc_knots=4, ridge_lambda=1e-3),
            training_sample_ids=("lb_train_1", "lb_train_2"),
            sample_split_roles=split_roles,
        )

        assert set(calibrators.keys()) == {"ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX"}
        for platform, cal in calibrators.items():
            assert isinstance(cal, PlatformCaptureCalibrator)
            assert cal.platform == platform
            pred_w = cal.capture_weights(lengths, gc)
            assert pred_w.shape == (n_ctrl,)
            assert np.all(np.isfinite(pred_w))
            assert np.all(pred_w > 0.0)
            true_w = _platform_capture_curve(platform, lengths, gc)
            # Log-weights should correlate strongly with ground-truth capture curves
            corr = float(np.corrcoef(np.log(pred_w), np.log(true_w))[0, 1])
            assert corr > 0.98

    @pytest.mark.parametrize("forbidden_role", ["val", "test", "confirmation_locked"])
    def test_fit_training_only_calibrators_rejects_non_train_roles(self, forbidden_role: SplitRole) -> None:
        lengths = np.array([500.0, 1200.0, 2500.0, 4500.0, 7000.0], dtype=np.float64)
        gc = np.array([0.35, 0.45, 0.50, 0.60, 0.68], dtype=np.float64)
        ref = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
        counts: dict[PlatformType, np.ndarray] = {"ONT_CDNA": np.array([100.0, 120.0, 110.0, 90.0, 80.0])}

        with pytest.raises(ValueError):
            fit_training_only_calibrators(
                counts,
                ref,
                lengths,
                gc,
                training_sample_ids=("s_train", "s_leak"),
                sample_split_roles={"s_train": "train", "s_leak": forbidden_role},
            )

    def test_fit_training_only_calibrators_rejects_unknown_sample_or_missing_ids(self) -> None:
        lengths = np.array([500.0, 1200.0, 2500.0, 4500.0, 7000.0], dtype=np.float64)
        gc = np.array([0.35, 0.45, 0.50, 0.60, 0.68], dtype=np.float64)
        ref = np.array([0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
        counts: dict[PlatformType, np.ndarray] = {"ONT_CDNA": np.array([100.0, 120.0, 110.0, 90.0, 80.0])}

        # Unknown sample ID not present in sample_split_roles
        with pytest.raises(ValueError):
            fit_training_only_calibrators(
                counts,
                ref,
                lengths,
                gc,
                training_sample_ids=("s_train", "s_unknown"),
                sample_split_roles={"s_train": "train"},
            )

        # sample_split_roles provided without training_sample_ids
        with pytest.raises(ValueError):
            fit_training_only_calibrators(
                counts,
                ref,
                lengths,
                gc,
                training_sample_ids=None,
                sample_split_roles={"s_train": "train"},
            )

        # Empty training_counts_by_platform
        with pytest.raises(ValueError):
            fit_training_only_calibrators({}, ref, lengths, gc)


class TestCrossPlatformPairEvaluation:
    def test_cross_platform_calibration_reduces_mae_below_002_and_detects_failure(self) -> None:
        rng = np.random.default_rng(2026)

        # 1. Fit calibrators strictly on synthetic training controls (disjoint from evaluated genes)
        n_ctrl = 80
        ctrl_lengths = np.exp(rng.uniform(np.log(400.0), np.log(8000.0), size=n_ctrl))
        ctrl_gc = rng.uniform(0.30, 0.72, size=n_ctrl)
        ctrl_ref = rng.uniform(0.5, 3.0, size=n_ctrl)
        ctrl_ref /= np.sum(ctrl_ref)

        train_counts: dict[PlatformType, np.ndarray] = {
            "ONT_CDNA": 100000.0 * ctrl_ref * _platform_capture_curve("ONT_CDNA", ctrl_lengths, ctrl_gc),
            "PACBIO_KINNEX": 100000.0 * ctrl_ref * _platform_capture_curve("PACBIO_KINNEX", ctrl_lengths, ctrl_gc),
        }
        calibrators = fit_training_only_calibrators(
            train_counts,
            ctrl_ref,
            ctrl_lengths,
            ctrl_gc,
            config=CaptureCalibrationConfig(n_length_knots=4, n_gc_knots=4, ridge_lambda=1e-4),
            training_sample_ids=("ctrl_train",),
            sample_split_roles={"ctrl_train": "train"},
        )

        # 2. Simulate 12 held-out multi-isoform genes with strong length + GC contrast across isoforms
        records_a: dict[str, ReadLikelihoods] = {}
        records_b: dict[str, ReadLikelihoods] = {}
        gene_lengths: dict[str, np.ndarray] = {}
        gene_gc: dict[str, np.ndarray] = {}

        for g_idx in range(12):
            gid = f"ENSG_HELDOUT_{g_idx:03d}"
            # 3 isoforms per gene: short/low-GC, medium/mid-GC, long/high-GC
            lengths = np.array(
                [
                    550.0 + 40.0 * (g_idx % 4),
                    1900.0 + 100.0 * (g_idx % 3),
                    5800.0 + 200.0 * (g_idx % 4),
                ],
                dtype=np.float64,
            )
            gc = np.array([0.34, 0.50, 0.68], dtype=np.float64)
            true_pi = rng.dirichlet([2.0, 2.0, 2.0])

            w_a = _platform_capture_curve("ONT_CDNA", lengths, gc)
            w_b = _platform_capture_curve("PACBIO_KINNEX", lengths, gc)

            mat_a = _simulate_gene_reads(rng, true_pi, w_a, n_reads=15000, ambiguity=0.05)
            mat_b = _simulate_gene_reads(rng, true_pi, w_b, n_reads=15000, ambiguity=0.05)

            records_a[gid] = _make_record(mat_a, gene_id=gid, sample_id="S_ONT")
            records_b[gid] = _make_record(mat_b, gene_id=gid, sample_id="S_PB")
            gene_lengths[gid] = lengths
            gene_gc[gid] = gc

        em_cfg = RegularizedEMConfig(prior_strength=1e-4, damping=1.0, min_prob=1e-8, tol=1e-11, max_iter=2000)

        # Passing calibrated pair
        res_pass = evaluate_cross_platform_pair(
            "schubert_ood",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            gene_lengths,
            gene_gc,
            calibrators["ONT_CDNA"],
            calibrators["PACBIO_KINNEX"],
            em_config=em_cfg,
            max_mae=0.02,
        )
        assert isinstance(res_pass, CrossPlatformPairResult)
        assert res_pass.split_name == "schubert_ood"
        assert res_pass.platform_a == "ONT_CDNA"
        assert res_pass.platform_b == "PACBIO_KINNEX"
        assert res_pass.n_genes == 12
        assert res_pass.n_isoforms_evaluated == 36
        assert res_pass.raw_mae > 0.05
        assert res_pass.calibrated_mae < 0.02
        assert res_pass.calibrated_mae < res_pass.raw_mae
        assert res_pass.calibrated_pearson_r > 0.97
        assert res_pass.passed is True

        # Failing uncalibrated pair (None calibrators leave raw platform bias intact)
        res_fail = evaluate_cross_platform_pair(
            "schubert_ood_uncalibrated",
            "ONT_CDNA",
            "PACBIO_KINNEX",
            records_a,
            records_b,
            gene_lengths,
            gene_gc,
            None,
            None,
            em_config=em_cfg,
            max_mae=0.02,
        )
        assert res_fail.calibrated_mae > 0.05
        assert res_fail.passed is False

    def test_cross_platform_pair_validation_errors(self) -> None:
        mat2 = np.array([[1.0, 0.1], [0.1, 1.0]], dtype=np.float64)
        mat3 = np.array([[1.0, 0.1, 0.0], [0.0, 0.1, 1.0]], dtype=np.float64)
        r_a = {"G1": _make_record(mat2, gene_id="G1", sample_id="A")}
        r_b_disjoint = {"G2": _make_record(mat2, gene_id="G2", sample_id="B")}
        r_b_mismatch = {"G1": _make_record(mat3, gene_id="G1", sample_id="B")}
        r_b_ok = {"G1": _make_record(mat2, gene_id="G1", sample_id="B")}
        lengths = {"G1": np.array([1000.0, 2000.0])}
        gc = {"G1": np.array([0.45, 0.55])}

        # No shared genes
        with pytest.raises(ValueError):
            evaluate_cross_platform_pair("s", "ONT_CDNA", "PACBIO_KINNEX", r_a, r_b_disjoint, lengths, gc, None, None)

        # Shared gene has mismatched isoform column count
        with pytest.raises(ValueError):
            evaluate_cross_platform_pair("s", "ONT_CDNA", "PACBIO_KINNEX", r_a, r_b_mismatch, lengths, gc, None, None)

        # Missing length/GC metadata
        with pytest.raises(ValueError):
            evaluate_cross_platform_pair("s", "ONT_CDNA", "PACBIO_KINNEX", r_a, r_b_ok, {}, gc, None, None)
        with pytest.raises(ValueError):
            evaluate_cross_platform_pair("s", "ONT_CDNA", "PACBIO_KINNEX", r_a, r_b_ok, lengths, {}, None, None)

        # Non-positive max_mae
        with pytest.raises(ValueError):
            evaluate_cross_platform_pair("s", "ONT_CDNA", "PACBIO_KINNEX", r_a, r_b_ok, lengths, gc, None, None, max_mae=0.0)
        with pytest.raises(ValueError):
            evaluate_cross_platform_pair("s", "ONT_CDNA", "PACBIO_KINNEX", r_a, r_b_ok, lengths, gc, None, None, max_mae=-0.01)


class TestPhase2EMAudit:
    def test_audit_phase2_em_records_zero_collapses_monotone_and_kkt(self) -> None:
        rng = np.random.default_rng(7)
        records = []
        weights: dict[tuple[str, str], np.ndarray] = {}
        for idx in range(6):
            k = 3 + (idx % 3)
            true_pi = rng.dirichlet(np.ones(k))
            w = rng.uniform(0.5, 2.0, size=k)
            mat = _simulate_gene_reads(rng, true_pi, w, n_reads=400, ambiguity=0.15)
            gid = f"GENE_{idx}"
            sid = f"SAMPLE_{idx % 2}"
            records.append(_make_record(mat, gene_id=gid, sample_id=sid))
            weights[(gid, sid)] = w

        em_cfg = RegularizedEMConfig(prior_strength=1e-2, damping=0.9, min_prob=1e-6, tol=1e-11, max_iter=3000)
        summary, results = audit_phase2_em_records(
            records,
            capture_weights_by_key=weights,
            em_config=em_cfg,
            max_kkt_residual=1e-10,
        )

        assert isinstance(summary, EMAuditSummary)
        assert summary.n_gene_samples == len(records)
        assert summary.n_converged == len(records)
        assert summary.total_collapses == 0
        assert summary.total_monotone_violations == 0
        assert summary.max_kkt_residual <= 1e-10
        assert summary.passed is True
        assert len(results) == len(records)

        for rec in records:
            res = results[(rec.gene_id, rec.sample_id)]
            assert np.isclose(float(np.sum(res.pi)), 1.0, atol=1e-12)
            assert np.all(np.isfinite(res.pi))
            assert res.collapsed_supported_isoforms == 0
            assert res.monotone_violations == 0
            assert res.kkt_residual <= 1e-10

    def test_audit_phase2_em_records_honestly_fails_when_unconverged(self) -> None:
        # Strongly skewed ambiguous gene with max_iter=1 cannot meet tol=1e-12
        mat = np.vstack(
            [
                np.repeat([[1.0, 0.4, 0.1]], 100, axis=0),
                np.repeat([[0.3, 1.0, 0.5]], 20, axis=0),
                np.repeat([[0.1, 0.2, 1.0]], 5, axis=0),
            ]
        )
        rec = _make_record(mat, gene_id="G_SLOW", sample_id="S1")
        em_cfg = RegularizedEMConfig(prior_strength=1e-3, damping=0.5, min_prob=1e-6, tol=1e-12, max_iter=1)
        summary, _ = audit_phase2_em_records([rec], em_config=em_cfg, max_kkt_residual=1e-12)
        assert summary.n_gene_samples == 1
        assert summary.passed is False


class TestSwitchAndJRecovery:
    def test_switch_and_j_recovery_exceeds_090_and_excludes_unidentifiable(self) -> None:
        cond_a: dict[str, np.ndarray] = {}
        cond_b: dict[str, np.ndarray] = {}
        gt_delta: dict[str, np.ndarray] = {}
        ident: dict[str, DesignIdentifiabilityReport] = {}

        # 10 identifiable controls with clear isoform switches & pairwise J flips
        ident_mat = np.vstack([np.eye(3, dtype=np.float64)] * 20)
        for i in range(10):
            gid = f"CTRL_IDENT_{i:02d}"
            # Ground truth: isoform 0 drops by 0.50, isoform 1 rises by 0.50
            if i % 2 == 0:
                pi_a = np.array([0.75, 0.15, 0.10], dtype=np.float64)
                pi_b = np.array([0.20, 0.70, 0.10], dtype=np.float64)
                delta = np.array([-0.55, 0.55, 0.0], dtype=np.float64)
            else:
                pi_a = np.array([0.15, 0.70, 0.15], dtype=np.float64)
                pi_b = np.array([0.65, 0.20, 0.15], dtype=np.float64)
                delta = np.array([0.50, -0.50, 0.0], dtype=np.float64)
            cond_a[gid] = pi_a
            cond_b[gid] = pi_b
            gt_delta[gid] = delta
            ident[gid] = compute_design_identifiability(ident_mat, gene_id=gid)
            assert ident[gid].status == "IDENTIFIABLE"

        # 3 unidentifiable genes with deliberately inverted predictions -> MUST be excluded!
        unident_mat = np.array([[1.0, 1.0, 0.0]] * 20 + [[0.0, 0.0, 1.0]] * 20, dtype=np.float64)
        for j in range(3):
            gid = f"CTRL_UNIDENT_{j:02d}"
            cond_a[gid] = np.array([0.10, 0.80, 0.10], dtype=np.float64)
            cond_b[gid] = np.array([0.80, 0.10, 0.10], dtype=np.float64)
            # Opposite sign from observed delta -> would wreck accuracy if not excluded
            gt_delta[gid] = np.array([-0.70, 0.70, 0.0], dtype=np.float64)
            ident[gid] = compute_design_identifiability(unident_mat, gene_id=gid)
            assert ident[gid].status == "UNIDENTIFIABLE"

        summary = evaluate_switch_and_j_recovery(
            "schubert_e3_vs_isob11",
            cond_a,
            cond_b,
            gt_delta,
            ident,
            switch_threshold=0.10,
            pair_margin=0.05,
            min_recovery=0.90,
        )
        assert isinstance(summary, SwitchRecoverySummary)
        assert summary.benchmark_name == "schubert_e3_vs_isob11"
        assert summary.n_identifiable_controls == 10
        assert summary.n_unidentifiable_excluded == 3
        assert summary.isoform_switch_recovery > 0.90
        assert summary.pairwise_j_recovery > 0.90
        assert summary.combined_recovery > 0.90
        assert summary.passed is True

    def test_switch_and_j_recovery_fails_on_inverted_identifiable_controls(self) -> None:
        ident_mat = np.vstack([np.eye(3, dtype=np.float64)] * 15)
        cond_a = {
            "G1": np.array([0.80, 0.10, 0.10]),
            "G2": np.array([0.10, 0.80, 0.10]),
        }
        cond_b = {
            "G1": np.array([0.10, 0.80, 0.10]),
            "G2": np.array([0.80, 0.10, 0.10]),
        }
        # Ground truth is completely inverted from estimated cond_b - cond_a
        gt_delta = {
            "G1": np.array([0.70, -0.70, 0.0]),
            "G2": np.array([-0.70, 0.70, 0.0]),
        }
        ident = {gid: compute_design_identifiability(ident_mat, gene_id=gid) for gid in ("G1", "G2")}

        summary = evaluate_switch_and_j_recovery(
            "inverted_negative_ctrl",
            cond_a,
            cond_b,
            gt_delta,
            ident,
            min_recovery=0.90,
        )
        assert summary.n_identifiable_controls == 2
        assert summary.n_unidentifiable_excluded == 0
        assert summary.isoform_switch_recovery < 0.50
        assert summary.pairwise_j_recovery < 0.50
        assert summary.combined_recovery < 0.50
        assert summary.passed is False


class TestIdentifiabilityAndIsoMatchAudit:
    def test_audit_identifiability_100pct_honest_flagging_and_isomatch(self) -> None:
        # 1. Well-conditioned IDENTIFIABLE
        rec_ok = _make_record(np.vstack([np.eye(3)] * 10), gene_id="G_OK", sample_id="S1")
        # 2. CONDITIONALLY_IDENTIFIABLE (kappa=500 in [100, 1e4))
        rec_cond = _make_record(_matrix_with_exact_kappa(500.0), gene_id="G_COND", sample_id="S1")
        # 3. Rank-deficient: col 2 = 0.5 * col 0 + 0.5 * col 1 -> dim(ker G) == 1
        mat_rank_def = np.array(
            [[1.0, 0.0, 0.5]] * 15 + [[0.0, 1.0, 0.5]] * 15,
            dtype=np.float64,
        )
        rec_rank_def = _make_record(mat_rank_def, gene_id="G_RANK_DEF", sample_id="S1")
        # 4. Exact duplicate columns -> dim(ker G) == 1, collinear pair (0, 1)
        mat_dup = np.array([[1.0, 1.0, 0.0]] * 15 + [[0.0, 0.0, 1.0]] * 15, dtype=np.float64)
        rec_dup = _make_record(mat_dup, gene_id="G_DUP_COL", sample_id="S1")
        # 5. High kappa_design >= 1e4 -> UNIDENTIFIABLE
        rec_high_kappa = _make_record(_matrix_with_exact_kappa(5.0e4), gene_id="G_HIGH_KAPPA", sample_id="S1")
        # 6. Zero-support column -> UNIDENTIFIABLE
        mat_zero = np.array([[1.0, 0.0, 0.0]] * 10 + [[0.0, 1.0, 0.0]] * 10, dtype=np.float64)
        rec_zero = _make_record(mat_zero, gene_id="G_ZERO_COL", sample_id="S1")

        records = (rec_ok, rec_cond, rec_rank_def, rec_dup, rec_high_kappa, rec_zero)

        # Multi-catalog entries across GENCODE v44, Xu 2026, and GSE245324
        catalog_entries = (
            # Group 1 (3 catalogs): same internal introns ((200, 500), (600, 900)), different TSS/TES
            CatalogTranscriptEntry("GENCODE_v44", _make_tx("ENST0001", ((100, 200), (500, 600), (900, 1200)))),
            CatalogTranscriptEntry("Xu_2026", _make_tx("XU_TX_01", ((80, 200), (500, 600), (900, 1300)))),
            CatalogTranscriptEntry("GSE245324", _make_tx("GSE_TX_01", ((110, 200), (500, 600), (900, 1150)))),
            # Group 2 (2 catalogs): exon-skipping isoform ((200, 900),)
            CatalogTranscriptEntry("GENCODE_v44", _make_tx("ENST0002", ((100, 200), (900, 1200)))),
            CatalogTranscriptEntry("Xu_2026", _make_tx("XU_TX_02", ((90, 200), (900, 1250)))),
            # Group 3 (1 catalog): novel cryptic exon isoform
            CatalogTranscriptEntry("GSE245324", _make_tx("GSE_CRYPTIC", ((100, 200), (350, 420), (900, 1200)))),
        )

        summary, reports, isomatch = audit_identifiability_and_isomatch(
            records,
            catalog_entries,
            kappa_warn_threshold=100.0,
            kappa_unidentifiable_threshold=1.0e4,
        )

        assert isinstance(summary, IdentifiabilityAuditSummary)
        assert isinstance(isomatch, IsoMatchIndex)
        assert summary.n_gene_samples == 6
        assert summary.n_identifiable == 1
        assert summary.n_conditionally_identifiable == 1
        assert summary.n_unidentifiable == 4
        assert summary.n_nullspace_positive >= 3  # rank_def, dup, zero_col
        assert summary.n_high_kappa >= 1
        assert summary.honest_flagging_rate == pytest.approx(1.0)
        assert summary.passed is True

        # Check individual verdicts
        assert reports[("G_OK", "S1")].status == "IDENTIFIABLE"
        assert reports[("G_COND", "S1")].status == "CONDITIONALLY_IDENTIFIABLE"
        assert reports[("G_RANK_DEF", "S1")].status == "UNIDENTIFIABLE"
        assert reports[("G_RANK_DEF", "S1")].nullspace_dim > 0
        assert reports[("G_DUP_COL", "S1")].status == "UNIDENTIFIABLE"
        assert reports[("G_DUP_COL", "S1")].nullspace_dim > 0
        assert (0, 1) in reports[("G_DUP_COL", "S1")].collinear_pairs
        assert reports[("G_HIGH_KAPPA", "S1")].status == "UNIDENTIFIABLE"
        assert reports[("G_HIGH_KAPPA", "S1")].kappa_design >= 1.0e4
        assert reports[("G_ZERO_COL", "S1")].status == "UNIDENTIFIABLE"

        # Check IsoMatch harmonization summary
        assert set(summary.isomatch_catalogs) == {"GENCODE_v44", "Xu_2026", "GSE245324"}
        assert summary.isomatch_total_transcripts == 6
        assert summary.isomatch_canonical_groups == 3
        assert summary.isomatch_multi_catalog_groups == 2
        assert len(isomatch.groups) == 3


class TestGateGS1RReportAssemblyAndPersistence:
    @staticmethod
    def _passing_components() -> tuple[
        tuple[CrossPlatformPairResult, ...],
        EMAuditSummary,
        tuple[SwitchRecoverySummary, ...],
        IdentifiabilityAuditSummary,
    ]:
        cp = (
            CrossPlatformPairResult(
                split_name="longbench_val",
                platform_a="ONT_CDNA",
                platform_b="PACBIO_KINNEX",
                n_genes=120,
                n_isoforms_evaluated=360,
                raw_mae=0.075,
                calibrated_mae=0.014,
                raw_pearson_r=0.88,
                calibrated_pearson_r=0.985,
                passed=True,
            ),
            CrossPlatformPairResult(
                split_name="schubert_ood",
                platform_a="ONT_DRNA",
                platform_b="PACBIO_KINNEX",
                n_genes=95,
                n_isoforms_evaluated=285,
                raw_mae=0.068,
                calibrated_mae=0.017,
                raw_pearson_r=0.89,
                calibrated_pearson_r=0.981,
                passed=True,
            ),
        )
        em = EMAuditSummary(
            n_gene_samples=450,
            n_converged=450,
            total_collapses=0,
            total_monotone_violations=0,
            max_kkt_residual=2.5e-12,
            passed=True,
        )
        sw = (
            SwitchRecoverySummary(
                benchmark_name="sirv_set4_controls",
                n_identifiable_controls=40,
                n_unidentifiable_excluded=6,
                isoform_switch_recovery=0.95,
                pairwise_j_recovery=0.94,
                combined_recovery=0.945,
                passed=True,
            ),
        )
        ident = IdentifiabilityAuditSummary(
            n_gene_samples=450,
            n_identifiable=310,
            n_conditionally_identifiable=80,
            n_unidentifiable=60,
            n_nullspace_positive=45,
            n_high_kappa=55,
            honest_flagging_rate=1.0,
            isomatch_catalogs=("GENCODE_v44", "GSE245324", "Xu_2026"),
            isomatch_total_transcripts=1200,
            isomatch_canonical_groups=750,
            isomatch_multi_catalog_groups=320,
            passed=True,
        )
        return cp, em, sw, ident

    def test_assemble_all_pass_and_json_round_trip(self, tmp_path: Path) -> None:
        cp, em, sw, ident = self._passing_components()
        report = assemble_gate_gs1r_report(
            cp,
            em,
            sw,
            ident,
            leakage_violations=0,
            notes=("M12 live Gate G-S1R pass",),
        )
        assert isinstance(report, GateGS1RReport)
        assert report.overall_passed is True
        assert len(report.criterion_passed) >= 5
        assert all(report.criterion_passed.values())
        assert report.leakage_violations == 0
        assert report.thresholds.max_cross_platform_mae == pytest.approx(0.02)
        assert report.thresholds.max_em_collapses == 0
        assert report.thresholds.max_monotone_violations == 0
        assert report.thresholds.max_kkt_residual == pytest.approx(1e-10)
        assert report.thresholds.min_switch_j_recovery == pytest.approx(0.90)
        assert report.thresholds.require_100pct_identifiability_flagging is True
        assert report.thresholds.max_leakage_violations == 0

        out_path = tmp_path / "m12-gate-gs1r-report.json"
        digest = save_gate_gs1r_report(out_path, report)
        assert len(digest) == 64
        assert digest == hashlib.sha256(out_path.read_bytes()).hexdigest()

        # Deterministic serialization
        out_path_2 = tmp_path / "m12-gate-gs1r-report-2.json"
        digest_2 = save_gate_gs1r_report(out_path_2, report)
        assert digest == digest_2

        loaded = load_gate_gs1r_report(out_path)
        assert loaded == report

        # Frozen immutability check
        with pytest.raises(dataclasses.FrozenInstanceError):
            loaded.overall_passed = False  # type: ignore[misc]

    def test_assemble_honestly_fails_each_individual_criterion_c1_through_c5(self) -> None:
        cp, em, sw, ident = self._passing_components()
        baseline = assemble_gate_gs1r_report(cp, em, sw, ident, leakage_violations=0)
        assert baseline.overall_passed is True
        all_keys = set(baseline.criterion_passed.keys())

        # C1 failure: calibrated_mae exceeds 0.02 (even if caller falsely stamped passed=True on the pair)
        cp_bad = (
            cp[0],
            dataclasses.replace(cp[1], calibrated_mae=0.031, passed=False),
        )
        rep_c1 = assemble_gate_gs1r_report(cp_bad, em, sw, ident, leakage_violations=0)
        assert rep_c1.overall_passed is False
        failed_c1 = {k for k, v in rep_c1.criterion_passed.items() if not v}
        assert len(failed_c1) == 1

        # C2 failure: EM collapse > 0, monotone violation > 0, or KKT > 1e-10
        for em_bad in (
            dataclasses.replace(em, total_collapses=1, passed=False),
            dataclasses.replace(em, total_monotone_violations=1, passed=False),
            dataclasses.replace(em, max_kkt_residual=1e-8, passed=False),
        ):
            rep_c2 = assemble_gate_gs1r_report(cp, em_bad, sw, ident, leakage_violations=0)
            assert rep_c2.overall_passed is False
            failed_c2 = {k for k, v in rep_c2.criterion_passed.items() if not v}
            assert len(failed_c2) == 1

        # C3 failure: switch/J recovery below 0.90
        sw_bad = (dataclasses.replace(sw[0], isoform_switch_recovery=0.82, pairwise_j_recovery=0.85, combined_recovery=0.835, passed=False),)
        rep_c3 = assemble_gate_gs1r_report(cp, em, sw_bad, ident, leakage_violations=0)
        assert rep_c3.overall_passed is False
        failed_c3 = {k for k, v in rep_c3.criterion_passed.items() if not v}
        assert len(failed_c3) == 1

        # C4 failure: identifiability honest flagging rate < 1.0
        ident_bad = dataclasses.replace(ident, honest_flagging_rate=0.95, passed=False)
        rep_c4 = assemble_gate_gs1r_report(cp, em, sw, ident_bad, leakage_violations=0)
        assert rep_c4.overall_passed is False
        failed_c4 = {k for k, v in rep_c4.criterion_passed.items() if not v}
        assert len(failed_c4) == 1

        # C5 failure: leakage_violations > 0
        rep_c5 = assemble_gate_gs1r_report(cp, em, sw, ident, leakage_violations=1)
        assert rep_c5.overall_passed is False
        failed_c5 = {k for k, v in rep_c5.criterion_passed.items() if not v}
        assert len(failed_c5) == 1

        # The 5 distinct failure modes must map to 5 distinct criterion keys
        distinct_failed = failed_c1 | failed_c2 | failed_c3 | failed_c4 | failed_c5
        assert len(distinct_failed) == 5
        assert distinct_failed.issubset(all_keys)

    def test_assemble_honors_custom_thresholds_over_component_flags(self) -> None:
        cp, em, sw, ident = self._passing_components()
        # Tightening max_cross_platform_mae to 0.01 must fail even though cp[0].passed=True (mae=0.014)
        strict_thresholds = GateGS1RThresholds(max_cross_platform_mae=0.01)
        rep = assemble_gate_gs1r_report(cp, em, sw, ident, leakage_violations=0, thresholds=strict_thresholds)
        assert rep.overall_passed is False
        assert rep.thresholds == strict_thresholds

        # Tightening min_switch_j_recovery to 0.99 must fail even though sw[0].passed=True (0.945)
        strict_sw = GateGS1RThresholds(min_switch_j_recovery=0.99)
        rep_sw = assemble_gate_gs1r_report(cp, em, sw, ident, leakage_violations=0, thresholds=strict_sw)
        assert rep_sw.overall_passed is False

    def test_load_gate_gs1r_report_rejects_malformed_json(self, tmp_path: Path) -> None:
        bad_json = tmp_path / "corrupt.json"
        bad_json.write_text(json.dumps({"schema_version": "bad", "unexpected": True}), encoding="utf-8")
        with pytest.raises(ValueError):
            load_gate_gs1r_report(bad_json)
