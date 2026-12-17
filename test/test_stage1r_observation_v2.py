"""Blind contract and adversarial tests for `read2iso.stage1r.observation_v2` (M11-T2 / M11-C2).

Written strictly against `src/read2iso/stage1r/observation_v2.pyi` and
`docs/milestones/M11-stage1r-engine.md` with direct per-module imports and zero skips.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.observation import Alignment, CoverageModel, KeptRead
from read2iso.stage1r.observation_v2 import (
    ArtifactFilterConfig,
    CaptureCalibrationConfig,
    PlatformCaptureCalibrator,
    PlatformType,
    ReadArtifactCall,
    RegularizedEMConfig,
    RegularizedEMResult,
    SpearfishHit,
    build_calibrated_gene_likelihoods,
    classify_read_artifacts,
    fit_regularized_phase2_em,
    parse_spearfish_paf,
    parse_spearfish_tsv,
    spearfish_hits_to_kept_reads,
)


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


def _platform_capture_efficiency(platform: PlatformType, lengths: np.ndarray, gc: np.ndarray) -> np.ndarray:
    """Synthetic realistic platform-dependent length + GC capture efficiency curves."""
    log_l = np.log(lengths / 2000.0)
    gc_c = gc - 0.50
    if platform == "PACBIO_KINNEX":
        # Strongly under-captures short (<1.25 kb) and very long transcripts; moderate GC preference.
        log_eff = -0.9 * np.maximum(0.0, np.log(1250.0 / lengths)) - 0.25 * (log_l**2) + 1.8 * gc_c
    elif platform == "ONT_CDNA":
        # Mildly favors shorter transcripts, under-captures >5 kb, slight negative GC slope.
        log_eff = -0.55 * log_l - 0.8 * np.maximum(0.0, np.log(lengths / 5000.0)) - 1.5 * gc_c
    elif platform == "ONT_DRNA":
        # 3'-biased length dropoff, distinct GC response.
        log_eff = -0.85 * log_l - 0.15 * (log_l**2) + 0.6 * gc_c
    else:
        log_eff = np.zeros_like(lengths, dtype=np.float64)
    eff = np.exp(log_eff)
    return eff / np.exp(np.mean(np.log(eff)))


class TestSpearfishAdapters:
    def test_parse_spearfish_tsv_and_convert_to_kept_reads(self, tmp_path: Path) -> None:
        tsv_path = tmp_path / "hits.tsv"
        tsv_path.write_text(
            "\n".join(
                [
                    "read_name\ttranscript_id\tstart\tend\tdelta_score\tread_length\tmapq",
                    "r1\tTX1\t10\t510\t0.0\t500\t60",
                    "r1\tTX2\t20\t520\t-2.0\t500\t40",
                    "r2\tTX2\t0\t400\t0.0\t400\t60",
                    "r3\tTX_UNKNOWN\t0\t300\t0.0\t300\t60",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        hits = parse_spearfish_tsv(tsv_path)
        assert len(hits) == 4
        assert hits[0].read_name == "r1"
        assert hits[0].transcript_id == "TX1"
        assert hits[0].start == 10
        assert hits[0].end == 510
        assert hits[0].delta_score == pytest.approx(0.0)
        assert hits[0].read_length == 500
        assert hits[0].mapq == 60

        tx_to_idx = {"TX1": 0, "TX2": 1}
        kept = spearfish_hits_to_kept_reads(hits, tx_to_idx, score_prob_denom=2.0, min_delta_score=-5.0)
        by_name = {kr.name: kr for kr in kept}
        assert set(by_name.keys()) == {"r1", "r2"}
        assert len(by_name["r1"].alignments) == 2
        w_by_tx = {a.transcript: a.weight for a in by_name["r1"].alignments}
        assert w_by_tx[0] == pytest.approx(1.0, rel=1e-12)
        assert w_by_tx[1] == pytest.approx(math.exp(-1.0), rel=1e-12)
        assert len(by_name["r2"].alignments) == 1
        assert by_name["r2"].alignments[0].weight == pytest.approx(1.0, rel=1e-12)

        # Threshold filtering drops secondary hit with delta_score == -2.0
        kept_strict = spearfish_hits_to_kept_reads(hits, tx_to_idx, score_prob_denom=2.0, min_delta_score=-1.0)
        by_name_strict = {kr.name: kr for kr in kept_strict}
        assert len(by_name_strict["r1"].alignments) == 1
        assert by_name_strict["r1"].alignments[0].transcript == 0

        # Default arguments succeed cleanly
        kept_default = spearfish_hits_to_kept_reads(hits, tx_to_idx)
        assert len(kept_default) >= 1

    def test_parse_spearfish_paf_ds_and_as_tags(self, tmp_path: Path) -> None:
        paf_ds = tmp_path / "hits_ds.paf"
        paf_ds.write_text(
            "\n".join(
                [
                    "r1\t600\t0\t600\t+\tTX1\t1500\t100\t700\t580\t600\t60\tds:f:0.0",
                    "r1\t600\t0\t600\t+\tTX2\t1500\t120\t720\t560\t600\t50\tds:f:-3.5",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        hits_ds = parse_spearfish_paf(paf_ds)
        assert len(hits_ds) == 2
        assert hits_ds[0].delta_score == pytest.approx(0.0)
        assert hits_ds[1].delta_score == pytest.approx(-3.5)

        paf_as = tmp_path / "hits_as.paf"
        paf_as.write_text(
            "\n".join(
                [
                    "r2\t500\t0\t500\t+\tTX1\t1200\t50\t550\t490\t500\t60\tAS:i:200",
                    "r2\t500\t0\t500\t+\tTX2\t1200\t60\t560\t480\t500\t55\tAS:i:195",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        hits_as = parse_spearfish_paf(paf_as)
        assert len(hits_as) == 2
        deltas = sorted(h.delta_score for h in hits_as)
        assert deltas[-1] == pytest.approx(0.0)
        assert deltas[0] < 0.0

    def test_spearfish_invalid_inputs_raise_value_error(self) -> None:
        valid_hit = SpearfishHit(read_name="r1", transcript_id="TX1", start=0, end=100, delta_score=0.0, read_length=100, mapq=60)
        with pytest.raises(ValueError):
            spearfish_hits_to_kept_reads((valid_hit,), {"TX1": 0}, score_prob_denom=0.0)
        with pytest.raises(ValueError):
            spearfish_hits_to_kept_reads((valid_hit,), {"TX1": 0}, score_prob_denom=-1.0)

        for bad_kwargs in (
            {"start": 100, "end": 100},
            {"start": 120, "end": 100},
            {"delta_score": 0.5},
            {"read_length": 0},
            {"mapq": -1},
        ):
            base: dict[str, object] = {
                "read_name": "r_bad",
                "transcript_id": "TX1",
                "start": 0,
                "end": 100,
                "delta_score": 0.0,
                "read_length": 100,
                "mapq": 60,
            }
            base.update(bad_kwargs)
            with pytest.raises(ValueError):
                bad_hit = SpearfishHit(**base)  # type: ignore[arg-type]
                spearfish_hits_to_kept_reads((bad_hit,), {"TX1": 0}, score_prob_denom=1.0)


class TestArtifactClassification:
    def test_classify_read_artifacts_explicit_config_and_conservation(self) -> None:
        cfg = ArtifactFilterConfig(
            min_repeat_len_for_rt_switch=6,
            min_polya_a_fraction=0.75,
            polya_window_nt=20,
            min_canonical_junction_support=2,
        )
        read_names = ("r_clean", "r_rt", "r_polya", "r_lowsup")
        calls = classify_read_artifacts(
            read_names,
            junction_direct_repeat_lengths={"r_clean": 2, "r_rt": 8, "r_polya": 1, "r_lowsup": 1},
            downstream_genomic_sequences={
                "r_clean": "ACGTACGTACGTACGTACGT",
                "r_rt": "GCTAGCTAGCTAGCTAGCTA",
                "r_polya": "AAAAAAAAAAAAAAAAAAAA",
                "r_lowsup": "CGTACGTACGTACGTACGTA",
            },
            canonical_junction_support={"r_clean": 5, "r_rt": 5, "r_polya": 5, "r_lowsup": 0},
            config=cfg,
        )

        # Conservation: exact 1-to-1 output without dropping reads
        assert len(calls) == len(read_names)
        assert tuple(c.read_name for c in calls) == read_names
        by_name = {c.read_name: c for c in calls}

        assert by_name["r_clean"].artifact_class == "CLEAN"
        assert by_name["r_clean"].is_artifact is False

        assert by_name["r_rt"].artifact_class == "RT_TEMPLATE_SWITCH"
        assert by_name["r_rt"].is_artifact is True

        assert by_name["r_polya"].artifact_class == "INTERNAL_POLYA_PRIMING"
        assert by_name["r_polya"].is_artifact is True

        assert by_name["r_lowsup"].artifact_class == "NONCANONICAL_LOW_SUPPORT"
        assert by_name["r_lowsup"].is_artifact is True

    def test_classify_read_artifacts_default_config(self) -> None:
        calls = classify_read_artifacts(("r1", "r2"))
        assert len(calls) == 2
        assert all(isinstance(c, ReadArtifactCall) and c.artifact_class == "CLEAN" and not c.is_artifact for c in calls)


class TestPlatformCaptureCalibrator:
    def test_cross_platform_bias_mae_drops_from_ge_008_to_lt_002(self) -> None:
        rng = np.random.default_rng(2026)

        # Training transcripts (disjoint from held-out evaluation genes)
        n_train = 80
        train_lengths = np.exp(rng.uniform(np.log(500.0), np.log(8000.0), size=n_train))
        train_gc = rng.uniform(0.32, 0.68, size=n_train)
        train_ref = rng.dirichlet(np.ones(n_train) * 2.0)

        platforms: tuple[PlatformType, ...] = ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX")
        cfg = CaptureCalibrationConfig(
            n_length_knots=6,
            n_gc_knots=5,
            ridge_lambda=1e-3,
            min_weight=0.05,
            max_weight=20.0,
        )

        calibrators: dict[PlatformType, PlatformCaptureCalibrator] = {}
        for plat in platforms:
            eff = _platform_capture_efficiency(plat, train_lengths, train_gc)
            obs_counts = 100_000.0 * train_ref * eff
            cal = PlatformCaptureCalibrator.fit(
                platform=plat,
                transcript_lengths=train_lengths,
                transcript_gc=train_gc,
                observed_counts=obs_counts,
                reference_abundances=train_ref,
                config=cfg,
            )
            calibrators[plat] = cal

        # Disjoint held-out multi-isoform genes spanning short (<1.25kb) to long (>5kb) isoforms
        n_genes = 20
        raw_estimates: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}
        div_estimates: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}
        mul_estimates: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}

        for _ in range(n_genes):
            k_iso = 4
            lengths = np.array([700.0, 1600.0, 3500.0, 6800.0]) * rng.uniform(0.9, 1.1, size=k_iso)
            gc = np.array([0.36, 0.46, 0.54, 0.64]) + rng.uniform(-0.02, 0.02, size=k_iso)
            true_pi = rng.dirichlet(np.ones(k_iso) * 1.5)

            for plat in platforms:
                eff = _platform_capture_efficiency(plat, lengths, gc)
                obs = true_pi * eff
                raw_pi = obs / obs.sum()
                raw_estimates[plat].append(raw_pi)

                w = calibrators[plat].capture_weights(lengths, gc)
                assert np.all(np.isfinite(w))
                assert np.all(w >= cfg.min_weight - 1e-12)
                assert np.all(w <= cfg.max_weight + 1e-12)

                pi_div = (obs / w) / np.sum(obs / w)
                pi_mul = (obs * w) / np.sum(obs * w)
                div_estimates[plat].append(pi_div)
                mul_estimates[plat].append(pi_mul)

        pairs = (("ONT_CDNA", "PACBIO_KINNEX"), ("ONT_DRNA", "PACBIO_KINNEX"), ("ONT_CDNA", "ONT_DRNA"))
        raw_maes = [
            float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(raw_estimates[p1], raw_estimates[p2], strict=True)]))
            for p1, p2 in pairs
        ]
        # Verify synthetic fixture actually has >= 0.08 uncalibrated cross-platform shift
        assert max(raw_maes) >= 0.08

        div_maes = [
            float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(div_estimates[p1], div_estimates[p2], strict=True)]))
            for p1, p2 in pairs
        ]
        mul_maes = [
            float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(mul_estimates[p1], mul_estimates[p2], strict=True)]))
            for p1, p2 in pairs
        ]
        # One consistent convention across all three platforms must reduce all pairwise MAEs to < 0.02
        assert min(max(div_maes), max(mul_maes)) < 0.02

    def test_cross_platform_end_to_end_calibrate_likelihoods_into_em_mae_lt_002(self) -> None:
        rng = np.random.default_rng(2027)
        n_train = 80
        train_lengths = np.exp(rng.uniform(np.log(500.0), np.log(8000.0), size=n_train))
        train_gc = rng.uniform(0.32, 0.68, size=n_train)
        train_ref = rng.dirichlet(np.ones(n_train) * 2.0)

        platforms: tuple[PlatformType, ...] = ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX")
        cfg = CaptureCalibrationConfig(
            n_length_knots=6,
            n_gc_knots=5,
            ridge_lambda=1e-3,
            min_weight=0.05,
            max_weight=20.0,
        )

        calibrators: dict[PlatformType, PlatformCaptureCalibrator] = {}
        corr_signs: list[float] = []
        for plat in platforms:
            eff = _platform_capture_efficiency(plat, train_lengths, train_gc)
            obs_counts = 100_000.0 * train_ref * eff
            cal = PlatformCaptureCalibrator.fit(
                platform=plat,
                transcript_lengths=train_lengths,
                transcript_gc=train_gc,
                observed_counts=obs_counts,
                reference_abundances=train_ref,
                config=cfg,
            )
            calibrators[plat] = cal
            w_train = cal.capture_weights(train_lengths, train_gc)
            corr = float(np.corrcoef(np.log(w_train), np.log(eff))[0, 1])
            assert abs(corr) > 0.90
            corr_signs.append(float(np.sign(corr)))

        # All three platforms must share one consistent sign convention.
        assert len(set(corr_signs)) == 1
        w_is_efficiency = corr_signs[0] > 0.0

        em_cfg = RegularizedEMConfig(
            prior_strength=0.1,
            damping=1.0,
            min_prob=1e-8,
            tol=1e-11,
            max_iter=3000,
        )

        # Held-out multi-isoform genes with ambiguous reads where platform column bias
        # distorts uncalibrated likelihoods and `calibrate_likelihoods` restores canonical A.
        n_genes = 15
        raw_em_pi: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}
        cal_em_pi: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}

        for _ in range(n_genes):
            k_iso = 3
            lengths = np.array([700.0, 2200.0, 6500.0]) * rng.uniform(0.92, 1.08, size=k_iso)
            gc = np.array([0.36, 0.50, 0.64]) + rng.uniform(-0.02, 0.02, size=k_iso)
            true_pi = rng.dirichlet(np.array([2.5, 2.5, 2.5]))

            # Normalized read-type conditional distribution Q (rows = read types, cols = isoforms, col sums = 1)
            q_mat = np.array(
                [
                    [0.70, 0.15, 0.15],
                    [0.15, 0.70, 0.15],
                    [0.15, 0.15, 0.70],
                ],
                dtype=np.float64,
            )
            mix_probs = q_mat @ true_pi
            counts_by_type = np.maximum(1, np.round(2000.0 * mix_probs).astype(int))
            a_canonical = np.vstack([np.tile(q_mat[i], (int(counts_by_type[i]), 1)) for i in range(k_iso)])

            for plat in platforms:
                eff = _platform_capture_efficiency(plat, lengths, gc)
                # Uncalibrated likelihood columns carry inverse of the calibrator's multiplicative correction.
                a_uncal = a_canonical / eff[None, :] if w_is_efficiency else a_canonical * eff[None, :]
                rec_uncal = _make_record(a_uncal, gene_id="G_E2E", sample_id=plat)

                res_raw = fit_regularized_phase2_em(rec_uncal, config=em_cfg)
                raw_em_pi[plat].append(res_raw.pi)

                rec_cal = calibrators[plat].calibrate_likelihoods(rec_uncal, lengths, gc)
                res_cal = fit_regularized_phase2_em(rec_cal, config=em_cfg)
                assert res_cal.converged is True
                assert res_cal.monotone_violations == 0
                assert res_cal.collapsed_supported_isoforms == 0
                assert res_cal.kkt_residual <= em_cfg.tol
                cal_em_pi[plat].append(res_cal.pi)

        pairs = (("ONT_CDNA", "PACBIO_KINNEX"), ("ONT_DRNA", "PACBIO_KINNEX"), ("ONT_CDNA", "ONT_DRNA"))
        raw_maes = [
            float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(raw_em_pi[p1], raw_em_pi[p2], strict=True)]))
            for p1, p2 in pairs
        ]
        cal_maes = [
            float(np.mean([np.mean(np.abs(a - b)) for a, b in zip(cal_em_pi[p1], cal_em_pi[p2], strict=True)]))
            for p1, p2 in pairs
        ]
        assert max(raw_maes) >= 0.08
        assert max(cal_maes) < 0.02

    def test_calibrate_likelihoods_scales_columns_without_mutating_input(self) -> None:
        rng = np.random.default_rng(7)
        lengths = np.linspace(600.0, 6000.0, 20)
        gc = np.linspace(0.35, 0.65, 20)
        ref = np.full(20, 1.0 / 20.0)
        obs = 5000.0 * ref * _platform_capture_efficiency("PACBIO_KINNEX", lengths, gc)

        # Default config succeeds cleanly
        cal = PlatformCaptureCalibrator.fit("PACBIO_KINNEX", lengths, gc, obs, ref)

        gene_l = np.array([800.0, 2500.0, 5500.0])
        gene_gc = np.array([0.40, 0.50, 0.60])
        w = cal.capture_weights(gene_l, gene_gc)
        assert w.shape == (3,)
        assert np.all(w > 0.0)

        raw_mat = rng.uniform(0.1, 1.0, size=(12, 3))
        rec = _make_record(raw_mat, gene_id="G_CAL", sample_id="S_CAL")
        before = rec.a.toarray().copy()

        calibrated = cal.calibrate_likelihoods(rec, gene_l, gene_gc)
        assert calibrated is not rec
        assert calibrated.gene_id == rec.gene_id
        assert calibrated.sample_id == rec.sample_id
        assert calibrated.a.shape == rec.a.shape
        np.testing.assert_allclose(rec.a.toarray(), before, rtol=0.0, atol=0.0)
        np.testing.assert_allclose(calibrated.a.toarray(), before * w[None, :], rtol=1e-12, atol=1e-12)

    def test_calibrator_fit_rejects_invalid_inputs(self) -> None:
        lengths = np.array([500.0, 1000.0, 2000.0, 4000.0, 6000.0])
        gc = np.array([0.4, 0.45, 0.5, 0.55, 0.6])
        obs = np.array([100.0, 200.0, 300.0, 250.0, 150.0])
        ref = np.array([0.1, 0.2, 0.3, 0.25, 0.15])

        # Shape mismatch
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", lengths[:-1], gc, obs, ref)
        # Non-positive length
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", np.array([0.0, 1000.0, 2000.0, 4000.0, 6000.0]), gc, obs, ref)
        # GC outside [0, 1]
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", lengths, np.array([-0.1, 0.4, 0.5, 0.6, 0.7]), obs, ref)
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", lengths, np.array([0.4, 0.5, 0.6, 0.7, 1.1]), obs, ref)
        # Negative counts or abundances
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", lengths, gc, np.array([-1.0, 200.0, 300.0, 250.0, 150.0]), ref)
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", lengths, gc, obs, np.array([-0.1, 0.2, 0.3, 0.25, 0.15]))
        # Fewer than 4 positive-abundance training points
        with pytest.raises(ValueError):
            PlatformCaptureCalibrator.fit("ONT_CDNA", lengths[:3], gc[:3], obs[:3], ref[:3])


class TestRegularizedPhase2EM:
    def test_em_default_config_and_kkt_monotonicity_invariants(self) -> None:
        mat = np.array(
            [
                [0.9, 0.1, 0.0],
                [0.85, 0.15, 0.0],
                [0.1, 0.8, 0.1],
                [0.0, 0.2, 0.8],
                [0.0, 0.1, 0.9],
            ],
            dtype=np.float64,
        )
        rec = _make_record(mat)
        res = fit_regularized_phase2_em(rec)
        assert isinstance(res, RegularizedEMResult)
        assert res.pi.shape == (3,)
        assert np.all(np.isfinite(res.pi))
        assert abs(float(np.sum(res.pi)) - 1.0) <= 1e-12
        assert res.monotone_violations == 0
        assert res.collapsed_supported_isoforms == 0
        assert res.converged is True
        assert res.kkt_residual < 1e-10

    def test_em_zero_collapse_under_extreme_imbalance_and_ambiguity(self) -> None:
        # 500 reads strongly favoring isoform 0, plus 1 weak ambiguous read touching isoforms 1 & 2
        rows = [[1.0, 0.0, 0.0]] * 500 + [[0.9, 0.05, 0.05], [0.0, 0.6, 0.4]]
        rec = _make_record(np.asarray(rows, dtype=np.float64))
        cfg = RegularizedEMConfig(
            prior_strength=0.5,
            damping=0.8,
            min_prob=1e-6,
            tol=1e-11,
            max_iter=5000,
        )
        res = fit_regularized_phase2_em(rec, config=cfg)

        assert res.converged is True
        assert res.kkt_residual <= cfg.tol
        assert res.monotone_violations == 0
        assert res.collapsed_supported_isoforms == 0
        assert abs(float(np.sum(res.pi)) - 1.0) <= 1e-12
        # Every supported isoform must stay >= cfg.min_prob
        assert np.all(res.pi >= cfg.min_prob)

    def test_em_damping_invariance_and_single_isoform_edge_case(self) -> None:
        rng = np.random.default_rng(123)
        mat = rng.uniform(0.05, 1.0, size=(60, 4))
        rec = _make_record(mat)
        prior = np.array([0.4, 0.3, 0.2, 0.1], dtype=np.float64)

        cfg_full = RegularizedEMConfig(prior_strength=1.0, damping=1.0, min_prob=1e-8, tol=1e-11, max_iter=5000)
        cfg_damp = RegularizedEMConfig(prior_strength=1.0, damping=0.5, min_prob=1e-8, tol=1e-11, max_iter=5000)
        res_full = fit_regularized_phase2_em(rec, prior_pi=prior, config=cfg_full)
        res_damp = fit_regularized_phase2_em(rec, prior_pi=prior, config=cfg_damp)

        assert res_full.converged is True
        assert res_damp.converged is True
        assert res_full.monotone_violations == 0
        assert res_damp.monotone_violations == 0
        np.testing.assert_allclose(res_full.pi, res_damp.pi, rtol=1e-7, atol=1e-7)

        # Single-isoform (K=1) edge case
        rec_k1 = _make_record(np.ones((5, 1), dtype=np.float64))
        res_k1 = fit_regularized_phase2_em(rec_k1, config=cfg_full)
        assert res_k1.converged is True
        assert res_k1.kkt_residual <= cfg_full.tol
        assert res_k1.pi.shape == (1,)
        assert res_k1.pi[0] == pytest.approx(1.0, abs=1e-12)

    def test_em_rejects_invalid_prior_and_config(self) -> None:
        rec = _make_record(np.array([[0.8, 0.2], [0.3, 0.7]], dtype=np.float64))

        for bad_prior in (
            np.array([0.5, 0.3, 0.2]),
            np.array([-0.1, 1.1]),
            np.array([0.0, 0.0]),
            np.array([np.nan, 0.5]),
        ):
            with pytest.raises(ValueError):
                fit_regularized_phase2_em(rec, prior_pi=bad_prior)

        for bad_cfg_kwargs in (
            {"prior_strength": 0.0},
            {"prior_strength": -1.0},
            {"damping": 0.0},
            {"damping": 1.5},
            {"min_prob": 0.0},
            {"min_prob": -1e-6},
            {"tol": 0.0},
            {"max_iter": 0},
        ):
            base: dict[str, object] = {
                "prior_strength": 1.0,
                "damping": 1.0,
                "min_prob": 1e-6,
                "tol": 1e-11,
                "max_iter": 100,
            }
            base.update(bad_cfg_kwargs)
            with pytest.raises(ValueError):
                cfg = RegularizedEMConfig(**base)  # type: ignore[arg-type]
                fit_regularized_phase2_em(rec, config=cfg)


class TestBuildCalibratedGeneLikelihoods:
    def test_artifact_vs_isoform_unk_accounting_conservation(self) -> None:
        kept_reads = (
            KeptRead("r_known_1", (Alignment(0, 10, 500, 1.0), Alignment(1, 10, 500, 0.2))),
            KeptRead("r_known_2", (Alignment(1, 20, 600, 1.0),)),
            KeptRead("r_unk_iso", (Alignment(2, 0, 400, 1.0),)),
            KeptRead("r_artifact", (Alignment(0, 5, 300, 1.0),)),
        )
        tx_ids = ("TX0", "TX1", "TX_NOVEL")
        lengths = np.array([1500.0, 2200.0, 1800.0])
        cov = CoverageModel.fit(kept_reads, lengths)

        artifact_calls = {
            "r_known_1": ReadArtifactCall("r_known_1", "CLEAN", False, "clean"),
            "r_known_2": ReadArtifactCall("r_known_2", "CLEAN", False, "clean"),
            "r_unk_iso": ReadArtifactCall("r_unk_iso", "CLEAN", False, "clean"),
            "r_artifact": ReadArtifactCall("r_artifact", "RT_TEMPLATE_SWITCH", True, "repeat>=6"),
        }

        record, accounting = build_calibrated_gene_likelihoods(
            kept_reads,
            tx_ids,
            gene_id="GENE_ACC",
            sample_id="SAMPLE_1",
            time=1.5,
            replicate=2,
            transcript_lengths=lengths,
            coverage_model=cov,
            artifact_calls=artifact_calls,
            unk_transcript_indices=(2,),
            include_unk_column=True,
        )

        assert isinstance(record, ReadLikelihoods)
        assert record.gene_id == "GENE_ACC"
        assert record.sample_id == "SAMPLE_1"
        assert record.time == pytest.approx(1.5)
        assert record.replicate == 2
        assert record.n_reads == len(kept_reads)

        # Verify exact CSR shape and routing into the UNK column when include_unk_column=True.
        arr = record.a.toarray()
        assert arr.shape[0] == len(kept_reads)
        assert arr.shape[1] in {len(tx_ids), len(tx_ids) + 1}
        unk_col = arr.shape[1] - 1
        # Clean known reads (rows 0, 1) carry positive mass on known isoforms and 0 on UNK column.
        assert arr[0, 0] > 0.0
        assert arr[0, 1] > 0.0
        assert arr[0, unk_col] == pytest.approx(0.0)
        assert arr[1, 1] > 0.0
        assert arr[1, unk_col] == pytest.approx(0.0)
        # Novel/UNK isoform read (row 2) and artifact read (row 3) route strictly into UNK column.
        assert arr[2, unk_col] > 0.0
        assert np.all(arr[2, :unk_col] == 0.0)
        assert arr[3, unk_col] > 0.0
        assert np.all(arr[3, :unk_col] == 0.0)

        # D037 Artifact vs Isoform UNK conservation
        for key in ("clean_known_reads", "isoform_unk_reads", "artifact_unk_reads", "total_reads"):
            assert key in accounting
        assert accounting["total_reads"] == len(kept_reads)
        assert (
            accounting["clean_known_reads"]
            + accounting["isoform_unk_reads"]
            + accounting["artifact_unk_reads"]
            == accounting["total_reads"]
        )
        assert accounting["clean_known_reads"] == 2
        assert accounting["isoform_unk_reads"] == 1
        assert accounting["artifact_unk_reads"] == 1

    def test_include_unk_column_true_vs_false_exact_shape_and_csr_values(self) -> None:
        kept_reads = (
            KeptRead("r_k0", (Alignment(0, 0, 300, 1.0), Alignment(1, 0, 300, 0.25))),
            KeptRead("r_k1", (Alignment(1, 0, 300, 0.8),)),
            KeptRead("r_art", (Alignment(0, 0, 300, 1.0),)),
        )
        tx_ids = ("TX0", "TX1")
        artifact_calls = {
            "r_k0": ReadArtifactCall("r_k0", "CLEAN", False, "clean"),
            "r_k1": ReadArtifactCall("r_k1", "CLEAN", False, "clean"),
            "r_art": ReadArtifactCall("r_art", "INTERNAL_POLYA_PRIMING", True, "polya"),
        }

        rec_with_unk, acc_with_unk = build_calibrated_gene_likelihoods(
            kept_reads,
            tx_ids,
            gene_id="G_UNK",
            sample_id="S1",
            artifact_calls=artifact_calls,
            unk_transcript_indices=(),
            include_unk_column=True,
        )
        arr_unk = rec_with_unk.a.toarray()
        assert arr_unk.shape == (3, 3)
        assert arr_unk[0, 0] == pytest.approx(1.0)
        assert arr_unk[0, 1] == pytest.approx(0.25)
        assert arr_unk[0, 2] == pytest.approx(0.0)
        assert arr_unk[1, 0] == pytest.approx(0.0)
        assert arr_unk[1, 1] == pytest.approx(0.8)
        assert arr_unk[1, 2] == pytest.approx(0.0)
        assert arr_unk[2, 0] == pytest.approx(0.0)
        assert arr_unk[2, 1] == pytest.approx(0.0)
        assert arr_unk[2, 2] > 0.0
        assert acc_with_unk["clean_known_reads"] == 2
        assert acc_with_unk["artifact_unk_reads"] == 1

        rec_no_unk, acc_no_unk = build_calibrated_gene_likelihoods(
            kept_reads,
            tx_ids,
            gene_id="G_NO_UNK",
            sample_id="S1",
            artifact_calls=artifact_calls,
            unk_transcript_indices=(),
            include_unk_column=False,
        )
        arr_no_unk = rec_no_unk.a.toarray()
        assert arr_no_unk.shape == (2, 2)
        np.testing.assert_allclose(arr_no_unk, np.array([[1.0, 0.25], [0.0, 0.8]], dtype=np.float64), rtol=1e-12, atol=1e-12)
        assert acc_no_unk["total_reads"] == 3
        assert acc_no_unk["clean_known_reads"] == 2
        assert acc_no_unk["artifact_unk_reads"] == 1

    def test_build_calibrated_gene_likelihoods_applies_platform_calibrator_scaling(self) -> None:
        train_lengths = np.linspace(600.0, 6000.0, 20)
        train_gc = np.linspace(0.35, 0.65, 20)
        train_ref = np.full(20, 1.0 / 20.0)
        train_obs = 5000.0 * train_ref * _platform_capture_efficiency("PACBIO_KINNEX", train_lengths, train_gc)
        cal = PlatformCaptureCalibrator.fit("PACBIO_KINNEX", train_lengths, train_gc, train_obs, train_ref)

        kept_reads = (
            KeptRead("r0", (Alignment(0, 0, 400, 1.0), Alignment(1, 0, 400, 0.5))),
            KeptRead("r1", (Alignment(1, 0, 400, 0.8), Alignment(2, 0, 400, 0.4))),
        )
        tx_ids = ("TX0", "TX1", "TX2")
        gene_lengths = np.array([800.0, 2400.0, 5800.0])
        gene_gc = np.array([0.38, 0.50, 0.62])
        expected_w = cal.capture_weights(gene_lengths, gene_gc)

        rec_uncal, _ = build_calibrated_gene_likelihoods(
            kept_reads,
            tx_ids,
            gene_id="G_SCALE",
            sample_id="S1",
            transcript_lengths=gene_lengths,
            transcript_gc=gene_gc,
            calibrator=None,
            include_unk_column=False,
        )
        rec_cal, _ = build_calibrated_gene_likelihoods(
            kept_reads,
            tx_ids,
            gene_id="G_SCALE",
            sample_id="S1",
            transcript_lengths=gene_lengths,
            transcript_gc=gene_gc,
            calibrator=cal,
            include_unk_column=False,
        )
        assert rec_uncal.a.shape == (2, 3)
        assert rec_cal.a.shape == (2, 3)
        np.testing.assert_allclose(rec_cal.a.toarray(), rec_uncal.a.toarray() * expected_w[None, :], rtol=1e-12, atol=1e-12)

    def test_build_calibrated_gene_likelihoods_defaults(self) -> None:
        kept_reads = (
            KeptRead("r1", (Alignment(0, 0, 200, 1.0),)),
            KeptRead("r2", (Alignment(1, 0, 200, 1.0),)),
        )
        record, accounting = build_calibrated_gene_likelihoods(
            kept_reads,
            ("TX0", "TX1"),
            gene_id="G_DEF",
            sample_id="S_DEF",
        )
        assert isinstance(record, ReadLikelihoods)
        assert accounting["total_reads"] == 2
        assert (
            accounting["clean_known_reads"]
            + accounting["isoform_unk_reads"]
            + accounting["artifact_unk_reads"]
            == 2
        )

    def test_regularized_phase2_em_handles_ieee754_subnormal_rows(self) -> None:
        """Exact per-row max scaling prevents float64 underflow/overflow down to 4.94e-324 subnormals."""
        base = np.array(
            [
                [0.8, 0.2],
                [0.8, 0.2],
                [0.1, 0.9],
                [0.25, 0.75],
            ],
            dtype=np.float64,
        )
        subnormal = base.copy()
        subnormal[0, :] = np.array([4.0e-323, 1.0e-323], dtype=np.float64)
        subnormal[1, :] = np.array([4.9406564584124654e-324, 0.0], dtype=np.float64)

        rec_base = _make_record(base, gene_id="G_BASE", sample_id="S_SUB")
        rec_sub = _make_record(subnormal, gene_id="G_SUB", sample_id="S_SUB")
        cfg = RegularizedEMConfig(prior_strength=0.1, damping=0.8, min_prob=1e-8, tol=1e-11, max_iter=10_000)

        res_base = fit_regularized_phase2_em(rec_base, config=cfg)
        res_sub = fit_regularized_phase2_em(rec_sub, config=cfg)

        assert res_sub.converged is True
        assert res_sub.monotone_violations == 0
        assert res_sub.collapsed_supported_isoforms == 0
        assert np.isfinite(res_sub.data_ll)
        assert np.isfinite(res_sub.penalized_ll)
        assert np.isfinite(res_sub.kkt_residual)
        assert res_sub.kkt_residual <= cfg.tol
        assert np.all(np.isfinite(res_sub.pi))
        assert math.isclose(float(np.sum(res_sub.pi)), 1.0, abs_tol=1e-12)
        assert res_base.converged is True
