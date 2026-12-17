"""Validation CLI for `read2iso.stage1r.observation_v2` (`M11-T2`, `M11-C2`, `D038`).

Validates:
1. `spearfish` TSV/PAF parsers and `KeptRead` -> canonical `ReadLikelihoods` conversion.
2. RT template-switching / internal poly(A) / noncanonical artifact filtering preserving `D037`
   `Artifact` vs. `Isoform` `UNK` conservation, plus `CoverageModel` untrained-transcript handling
   and `build_calibrated_gene_likelihoods(..., calibrator=...)`.
3. Training-only length+GC `PlatformCaptureCalibrator` reducing cross-platform
   (`ONT_CDNA` <-> `ONT_DRNA` <-> `PACBIO_KINNEX`) synthetic bias MAE from `>= 0.08` to `< 0.02`
   end-to-end via `fit_regularized_phase2_em(..., capture_weights=...)` and `calibrate_likelihoods`.
4. Collapse-proof damped Dirichlet-regularized Phase-2 EM (`0` boundary collapses, `0` monotone
   violations, KKT residual `< 1e-10`) on synthetic stress tests and local `GSE245324` dev panel
   (`data/real/m9/`, explicitly excluding all `36` `D037` confirmation genes).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import sys
import tempfile
import tomllib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from read2iso.likelihoods import ReadLikelihoods  # noqa: E402
from read2iso.observation import Alignment, CoverageModel, KeptRead, gene_likelihoods, read_bam  # noqa: E402
from read2iso.stage1r.observation_v2 import (  # noqa: E402
    ArtifactFilterConfig,
    CaptureCalibrationConfig,
    PlatformCaptureCalibrator,
    PlatformType,
    RegularizedEMConfig,
    build_calibrated_gene_likelihoods,
    classify_read_artifacts,
    fit_regularized_phase2_em,
    parse_spearfish_paf,
    parse_spearfish_tsv,
    spearfish_hits_to_kept_reads,
)

DEFAULT_CONFIG_PATH = Path("configs/m11_observation_v2.toml")
_GENE_ID_RE = re.compile(r'gene_id "([^"]+)"')


def _resolve_dir(primary: str, fallback: str) -> Path:
    p = Path(primary)
    if p.exists():
        return p
    fb = Path(fallback)
    if fb.exists():
        return fb
    raise FileNotFoundError(f"neither {p} nor fallback {fb} exists")


def _validate_spearfish_adapters() -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        tsv_path = tmp / "hits.tsv"
        tsv_path.write_text(
            "read_name\ttranscript_id\tstart\tend\tdelta_score\tread_length\tmapq\n"
            "r1\tTX0\t10\t510\t0.0\t500\t60\n"
            "r1\tTX1\t15\t515\t-1.5\t500\t40\n"
            "r2\tTX1\t20\t420\t0.0\t400\t60\n",
            encoding="utf-8",
        )
        tsv_hits = parse_spearfish_tsv(tsv_path)
        assert len(tsv_hits) == 3

        paf_path = tmp / "hits.paf"
        paf_path.write_text(
            "r1\t500\t0\t500\t+\tTX0\t1200\t10\t510\t490\t500\t60\tAS:i:980\tde:f:0.01\n"
            "r1\t500\t0\t500\t+\tTX1\t1200\t15\t515\t485\t500\t40\tAS:i:977\tde:f:0.02\n"
            "r2\t400\t0\t400\t+\tTX1\t1200\t20\t420\t395\t400\t60\tds:f:0.0\n",
            encoding="utf-8",
        )
        paf_hits = parse_spearfish_paf(paf_path)
        assert len(paf_hits) == 3
        assert paf_hits[0].delta_score == 0.0
        assert np.isclose(paf_hits[1].delta_score, -3.0)

        tx_map = {"TX0": 0, "TX1": 1}
        kept_tsv = spearfish_hits_to_kept_reads(tsv_hits, tx_map, score_prob_denom=3.0)
        kept_paf = spearfish_hits_to_kept_reads(paf_hits, tx_map, score_prob_denom=3.0)
        assert len(kept_tsv) == 2
        assert len(kept_paf) == 2

        rec_tsv, acc_tsv = build_calibrated_gene_likelihoods(
            kept_tsv, ("TX0", "TX1"), gene_id="G_ADAPT", sample_id="S_TSV"
        )
        rec_paf, acc_paf = build_calibrated_gene_likelihoods(
            kept_paf, ("TX0", "TX1"), gene_id="G_ADAPT", sample_id="S_PAF"
        )
        assert rec_tsv.n_reads == 2 and rec_tsv.n_isoforms == 2
        assert rec_paf.n_reads == 2 and rec_paf.n_isoforms == 2
        assert acc_tsv["total_reads"] == 2 and acc_paf["total_reads"] == 2

    return {"tsv_hits": len(tsv_hits), "paf_hits": len(paf_hits), "passed": True}


def _validate_artifact_and_coverage_conservation(
    art_cfg: ArtifactFilterConfig,
    cal_cfg: CaptureCalibrationConfig,
) -> dict[str, Any]:
    reads = (
        KeptRead("r_clean_known_1", (Alignment(0, 0, 500, 1.0), Alignment(1, 0, 500, 0.5))),
        KeptRead("r_clean_known_2", (Alignment(1, 50, 600, 1.0),)),
        KeptRead("r_isoform_unk", (Alignment(2, 10, 450, 1.0),)),
        KeptRead("r_rt_switch", (Alignment(0, 0, 500, 1.0),)),
        KeptRead("r_polya_prime", (Alignment(1, 0, 500, 1.0),)),
        KeptRead("r_noncanon", (Alignment(0, 0, 400, 1.0),)),
    )
    calls = classify_read_artifacts(
        [r.name for r in reads],
        junction_direct_repeat_lengths={"r_rt_switch": art_cfg.min_repeat_len_for_rt_switch + 2, "r_clean_known_1": 2},
        downstream_genomic_sequences={"r_polya_prime": "A" * 18 + "CG", "r_clean_known_2": "ACGT" * 5},
        canonical_junction_support={"r_noncanon": 0, "r_clean_known_1": 5},
        config=art_cfg,
    )
    call_map = {c.read_name: c for c in calls}
    assert call_map["r_rt_switch"].artifact_class == "RT_TEMPLATE_SWITCH"
    assert call_map["r_polya_prime"].artifact_class == "INTERNAL_POLYA_PRIMING"
    assert call_map["r_noncanon"].artifact_class == "NONCANONICAL_LOW_SUPPORT"
    assert call_map["r_clean_known_1"].artifact_class == "CLEAN"
    assert call_map["r_isoform_unk"].artifact_class == "CLEAN"

    rec_unk, acc_unk = build_calibrated_gene_likelihoods(
        reads,
        ("TX0", "TX1"),
        gene_id="G_ART",
        sample_id="S_ART",
        artifact_calls=call_map,
        unk_transcript_indices=(2,),
        include_unk_column=True,
    )
    assert acc_unk["clean_known_reads"] == 2
    assert acc_unk["isoform_unk_reads"] == 1
    assert acc_unk["artifact_unk_reads"] == 3
    assert acc_unk["total_reads"] == 6
    assert acc_unk["clean_known_reads"] + acc_unk["isoform_unk_reads"] + acc_unk["artifact_unk_reads"] == acc_unk["total_reads"]
    assert rec_unk.n_reads == 6 and rec_unk.n_isoforms == 3

    dense = rec_unk.a.toarray()
    for row_i in (3, 4, 5):
        assert dense[row_i, 0] == 0.0 and dense[row_i, 1] == 0.0 and dense[row_i, 2] > 0.0

    # Verify CoverageModel multiplies cov_val unconditionally (untrained transcript 1 yields 0 and is skipped).
    cov_train_reads = (KeptRead("tr0", (Alignment(0, 0, 500, 1.0),)),)
    cov_model = CoverageModel.fit(cov_train_reads, np.array([1000, 1000, 1000], dtype=np.int64))
    assert cov_model.has_support(0) and not cov_model.has_support(1)
    cov_eval_reads = (
        KeptRead("r_trained", (Alignment(0, 0, 500, 1.0),)),
        KeptRead("r_untrained", (Alignment(1, 0, 500, 1.0),)),
    )
    rec_cov, acc_cov = build_calibrated_gene_likelihoods(
        cov_eval_reads, ("TX0", "TX1"), gene_id="G_COV", sample_id="S_COV", coverage_model=cov_model
    )
    assert rec_cov.n_reads == 1 and acc_cov["clean_known_reads"] == 1 and acc_cov["total_reads"] == 1
    expected_cov_val = cov_model.value(0, 0, 500)
    assert np.isclose(rec_cov.a.toarray()[0, 0], expected_cov_val)

    # Verify calibrator scaling inside build_calibrated_gene_likelihoods.
    cal = PlatformCaptureCalibrator.fit(
        "ONT_CDNA",
        np.array([500.0, 1500.0, 3000.0, 6000.0]),
        np.array([0.40, 0.48, 0.52, 0.60]),
        np.array([400.0, 300.0, 200.0, 100.0]),
        np.array([0.25, 0.25, 0.25, 0.25]),
        config=cal_cfg,
    )
    tx_len = np.array([800.0, 5000.0])
    tx_gc = np.array([0.45, 0.55])
    rec_cal, _ = build_calibrated_gene_likelihoods(
        reads[:2],
        ("TX0", "TX1"),
        gene_id="G_CAL",
        sample_id="S_CAL",
        transcript_lengths=tx_len,
        transcript_gc=tx_gc,
        calibrator=cal,
    )
    rec_uncal, _ = build_calibrated_gene_likelihoods(reads[:2], ("TX0", "TX1"), gene_id="G_CAL", sample_id="S_CAL")
    weights = cal.capture_weights(tx_len, tx_gc)
    assert np.allclose(rec_cal.a.toarray(), rec_uncal.a.toarray() * weights[None, :])

    return {"accounting": dict(acc_unk), "coverage_filtered_reads": rec_cov.n_reads, "passed": True}


def _true_platform_efficiency(platform: PlatformType, lengths: np.ndarray, gc: np.ndarray) -> np.ndarray:
    """Realistic synthetic length+GC capture efficiency curves for ONT_CDNA, ONT_DRNA, and PACBIO_KINNEX."""
    log_l = np.log(lengths)
    if platform == "PACBIO_KINNEX":
        len_eff = 0.25 + 1.45 / (1.0 + np.exp(-2.8 * (log_l - np.log(1250.0))))
        gc_eff = np.exp(-1.5 * (gc - 0.52) ** 2)
    elif platform == "ONT_CDNA":
        len_eff = 0.30 + 1.30 / (1.0 + np.exp(2.4 * (log_l - np.log(3200.0))))
        gc_eff = np.exp(-5.0 * (gc - 0.48) ** 2)
    elif platform == "ONT_DRNA":
        len_eff = 0.55 + 0.85 / (1.0 + np.exp(1.6 * (log_l - np.log(4200.0))))
        gc_eff = np.exp(-0.5 * (gc - 0.50) ** 2)
    else:
        len_eff = np.ones_like(lengths)
        gc_eff = np.ones_like(gc)
    return len_eff * gc_eff


def _validate_cross_platform_calibration(
    rng: np.random.Generator,
    cal_cfg: CaptureCalibrationConfig,
    em_cfg: RegularizedEMConfig,
    *,
    n_training_controls: int,
    n_eval_genes: int,
    reads_per_eval_gene: int,
    uncalibrated_mae_min: float,
    calibrated_mae_max: float,
    max_kkt_residual: float,
) -> dict[str, Any]:
    platforms: tuple[PlatformType, ...] = ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX")

    ctrl_lengths = np.exp(rng.uniform(np.log(400.0), np.log(8000.0), size=n_training_controls))
    ctrl_gc = rng.uniform(0.30, 0.70, size=n_training_controls)
    ctrl_ref = rng.dirichlet(np.ones(n_training_controls))

    calibrators: dict[PlatformType, PlatformCaptureCalibrator] = {}
    for plat in platforms:
        true_w = _true_platform_efficiency(plat, ctrl_lengths, ctrl_gc)
        expected_p = (ctrl_ref * true_w) / float(np.sum(ctrl_ref * true_w))
        obs_counts = rng.multinomial(200_000, expected_p).astype(np.float64)
        calibrators[plat] = PlatformCaptureCalibrator.fit(
            plat, ctrl_lengths, ctrl_gc, obs_counts, ctrl_ref, config=cal_cfg
        )

    uncal_estimates: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}
    cal_estimates: dict[PlatformType, list[np.ndarray]] = {p: [] for p in platforms}
    max_em_kkt = 0.0

    for g_idx in range(n_eval_genes):
        k = 3
        iso_lengths = np.array(
            [rng.uniform(500.0, 1000.0), rng.uniform(1800.0, 3000.0), rng.uniform(4500.0, 7500.0)],
            dtype=np.float64,
        )
        iso_gc = np.array(
            [rng.uniform(0.33, 0.42), rng.uniform(0.46, 0.54), rng.uniform(0.58, 0.67)],
            dtype=np.float64,
        )
        true_pi = rng.dirichlet(np.array([2.0, 2.0, 2.0]))

        for plat in platforms:
            true_w = _true_platform_efficiency(plat, iso_lengths, iso_gc)
            obs_theta = (true_pi * true_w) / float(np.sum(true_pi * true_w))
            iso_draws = rng.choice(k, size=reads_per_eval_gene, p=obs_theta)

            rows: list[int] = []
            cols: list[int] = []
            data: list[float] = []
            for r_idx, true_iso in enumerate(iso_draws):
                if rng.random() < 0.30:
                    for j in range(k):
                        rows.append(r_idx)
                        cols.append(j)
                        data.append(1.0 / float(k))
                else:
                    rows.append(r_idx)
                    cols.append(int(true_iso))
                    data.append(1.0)

            a_mat = sparse.csr_array((data, (rows, cols)), shape=(reads_per_eval_gene, k), dtype=np.float64)
            rec = ReadLikelihoods(gene_id=f"EVAL_{g_idx}", sample_id=plat, time=0.0, replicate=0, a=a_mat)

            em_raw = fit_regularized_phase2_em(rec, config=em_cfg)
            uncal_estimates[plat].append(em_raw.pi)

            # Path (a): End-to-end capture-weighted EM inside observation_v2 (no manual post-hoc division).
            pred_w = calibrators[plat].capture_weights(iso_lengths, iso_gc)
            assert np.all(pred_w >= cal_cfg.min_weight) and np.all(pred_w <= cal_cfg.max_weight)
            em_cal = fit_regularized_phase2_em(rec, config=em_cfg, capture_weights=pred_w)
            assert em_cal.converged and em_cal.monotone_violations == 0 and em_cal.collapsed_supported_isoforms == 0
            assert em_cal.kkt_residual < max_kkt_residual
            max_em_kkt = max(max_em_kkt, em_cal.kkt_residual)
            cal_estimates[plat].append(em_cal.pi)

            # Path (b): Column-scaled calibrate_likelihoods -> fit_regularized_phase2_em.
            cal_rec = calibrators[plat].calibrate_likelihoods(rec, iso_lengths, iso_gc)
            assert np.allclose(cal_rec.a.toarray(), rec.a.toarray() * pred_w[None, :])
            em_col_scaled = fit_regularized_phase2_em(cal_rec, config=em_cfg)
            assert em_col_scaled.converged and em_col_scaled.monotone_violations == 0
            assert em_col_scaled.collapsed_supported_isoforms == 0 and em_col_scaled.kkt_residual < max_kkt_residual

    pairs = (("ONT_CDNA", "ONT_DRNA"), ("ONT_CDNA", "PACBIO_KINNEX"), ("ONT_DRNA", "PACBIO_KINNEX"))
    uncal_pair_mae: dict[str, float] = {}
    cal_pair_mae: dict[str, float] = {}
    for p1, p2 in pairs:
        key = f"{p1}_vs_{p2}"
        uncal_pair_mae[key] = float(np.mean(np.abs(np.vstack(uncal_estimates[p1]) - np.vstack(uncal_estimates[p2]))))
        cal_pair_mae[key] = float(np.mean(np.abs(np.vstack(cal_estimates[p1]) - np.vstack(cal_estimates[p2]))))

    mean_uncal_mae = float(np.mean(list(uncal_pair_mae.values())))
    mean_cal_mae = float(np.mean(list(cal_pair_mae.values())))
    max_cal_mae = float(np.max(list(cal_pair_mae.values())))

    assert mean_uncal_mae >= uncalibrated_mae_min, (
        f"expected uncalibrated cross-platform MAE >= {uncalibrated_mae_min}, got {mean_uncal_mae:.4f}"
    )
    assert max_cal_mae < calibrated_mae_max, (
        f"expected calibrated cross-platform MAE < {calibrated_mae_max}, got max={max_cal_mae:.4f}"
    )

    return {
        "uncalibrated_pair_mae": uncal_pair_mae,
        "calibrated_pair_mae": cal_pair_mae,
        "mean_uncalibrated_mae": mean_uncal_mae,
        "mean_calibrated_mae": mean_cal_mae,
        "max_calibrated_mae": max_cal_mae,
        "max_em_kkt_residual": max_em_kkt,
        "passed": True,
    }


def _validate_synthetic_em_stress(
    rng: np.random.Generator,
    em_cfg: RegularizedEMConfig,
    max_kkt_residual: float,
) -> dict[str, Any]:
    cases: list[tuple[str, ReadLikelihoods, np.ndarray | None]] = [
        (
            "zero_reads",
            ReadLikelihoods("G_ZERO", "S0", 0.0, 0, sparse.csr_array((0, 4), dtype=np.float64)),
            None,
        ),
        (
            "extreme_imbalance_with_unsupported_col",
            ReadLikelihoods(
                "G_IMB",
                "S0",
                0.0,
                0,
                sparse.csr_array(
                    ([1.0] * 999 + [0.99, 0.005, 0.005], (list(range(999)) + [999, 999, 999], [0] * 999 + [0, 1, 2])),
                    shape=(1000, 4),
                ),
            ),
            None,
        ),
    ]

    a_dense = rng.uniform(0.2, 1.0, size=(2000, 5))
    a_dense[:, 1] = a_dense[:, 0] + rng.uniform(0.0, 1e-3, size=2000)
    cases.append(
        (
            "near_collinear_5iso",
            ReadLikelihoods("G_COLLIN", "S0", 0.0, 0, sparse.csr_array(a_dense)),
            np.array([0.4, 0.25, 0.15, 0.1, 0.1], dtype=np.float64),
        )
    )

    a_hi = rng.uniform(0.05, 1.0, size=(5000, 4))
    a_hi[:4950, 3] = 0.0
    cases.append(("high_depth_rare_isoform", ReadLikelihoods("G_HIGH", "S0", 0.0, 0, sparse.csr_array(a_hi)), None))

    total_collapses = 0
    total_monotone_violations = 0
    max_kkt = 0.0
    for name, rec, prior_pi in cases:
        res = fit_regularized_phase2_em(rec, prior_pi=prior_pi, config=em_cfg)
        assert res.converged, f"stress case {name} did not converge (kkt={res.kkt_residual})"
        assert res.monotone_violations == 0, f"stress case {name} had {res.monotone_violations} monotone violations"
        assert res.collapsed_supported_isoforms == 0, f"stress case {name} collapsed supported isoforms"
        assert res.kkt_residual < max_kkt_residual, f"stress case {name} KKT residual {res.kkt_residual} >= {max_kkt_residual}"
        assert np.all(np.isfinite(res.pi)) and abs(float(np.sum(res.pi)) - 1.0) < 1e-12
        total_collapses += res.collapsed_supported_isoforms
        total_monotone_violations += res.monotone_violations
        max_kkt = max(max_kkt, res.kkt_residual)

    return {
        "n_cases": len(cases),
        "total_collapses": total_collapses,
        "total_monotone_violations": total_monotone_violations,
        "max_kkt_residual": max_kkt,
        "passed": True,
    }


def _load_gene_chromosomes(gff_path: Path) -> dict[str, str]:
    gene_chrom: dict[str, str] = {}
    with gzip.open(gff_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 9 and parts[2] == "transcript":
                match = _GENE_ID_RE.search(parts[8])
                if match:
                    gene_chrom[match.group(1)] = parts[0]
    return gene_chrom


def _partition_dev_and_confirmation_genes(
    gene_set_path: Path,
    shortlist_path: Path,
    gene_chrom: Mapping[str, str],
    conf_chroms: set[str],
) -> tuple[dict[str, list[str]], list[str]]:
    with shortlist_path.open("r", encoding="utf-8") as fh:
        reporting_genes = {row["gene_id"] for row in csv.DictReader(fh, delimiter="\t") if row["split"] == "reporting"}

    dev_gene_isoforms_str: dict[str, list[str]] = {}
    excluded_genes: list[str] = []
    with gene_set_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gid = row["gene_id"]
            if gid in reporting_genes or gene_chrom.get(gid, "") in conf_chroms:
                excluded_genes.append(gid)
            else:
                dev_gene_isoforms_str[gid] = [tx.strip() for tx in row["isoform_ids"].split(",") if tx.strip()]
    return dev_gene_isoforms_str, excluded_genes


def _evaluate_dev_panel_records(
    records: list[ReadLikelihoods],
    excluded_set: set[str],
    em_cfg: RegularizedEMConfig,
    max_kkt_residual: float,
) -> dict[str, Any]:
    total_collapses = 0
    total_monotone_violations = 0
    n_converged = 0
    max_kkt = 0.0
    total_reads_evaluated = 0

    for rec in records:
        assert rec.gene_id not in excluded_set
        res = fit_regularized_phase2_em(rec, config=em_cfg)
        assert res.converged, f"GSE245324 dev gene {rec.gene_id} did not converge (kkt={res.kkt_residual})"
        assert res.monotone_violations == 0, f"GSE245324 dev gene {rec.gene_id} had monotone violations"
        assert res.collapsed_supported_isoforms == 0, f"GSE245324 dev gene {rec.gene_id} collapsed supported isoforms"
        assert res.kkt_residual < max_kkt_residual, (
            f"GSE245324 dev gene {rec.gene_id} KKT residual {res.kkt_residual} >= {max_kkt_residual}"
        )
        assert np.all(np.isfinite(res.pi)) and abs(float(np.sum(res.pi)) - 1.0) < 1e-12
        total_collapses += res.collapsed_supported_isoforms
        total_monotone_violations += res.monotone_violations
        n_converged += int(res.converged)
        max_kkt = max(max_kkt, res.kkt_residual)
        total_reads_evaluated += rec.n_reads

    assert total_reads_evaluated > 0, "expected > 0 reads evaluated across GSE245324 dev panel"
    return {
        "total_reads_evaluated": total_reads_evaluated,
        "converged_genes": n_converged,
        "total_collapses": total_collapses,
        "total_monotone_violations": total_monotone_violations,
        "max_kkt_residual": max_kkt,
    }


def _validate_gse245324_dev_panel(
    cfg_panel: Mapping[str, Any],
    em_cfg: RegularizedEMConfig,
    *,
    max_kkt_residual: float,
    expected_excluded: int,
    expected_dev: int,
) -> dict[str, Any]:
    m9_dir = _resolve_dir(cfg_panel["m9_dir"], cfg_panel["m9_fallback_dir"])
    gse_dir = _resolve_dir(cfg_panel["gse_dir"], cfg_panel["gse_fallback_dir"])
    bam_path = m9_dir / cfg_panel["bam_relpath"]

    gene_chrom = _load_gene_chromosomes(gse_dir / "GSE245324_ONT_annotation.gff.gz")
    dev_gene_isoforms_str, excluded_genes = _partition_dev_and_confirmation_genes(
        Path(cfg_panel["gene_set_tsv"]),
        Path(cfg_panel["shortlist_tsv"]),
        gene_chrom,
        set(cfg_panel["confirmation_chroms"]),
    )
    assert len(excluded_genes) == expected_excluded, (
        f"expected {expected_excluded} excluded D037 confirmation genes, got {len(excluded_genes)}"
    )
    assert len(dev_gene_isoforms_str) == expected_dev, (
        f"expected {expected_dev} dev genes, got {len(dev_gene_isoforms_str)}"
    )
    assert set(dev_gene_isoforms_str).isdisjoint(set(excluded_genes))

    with (gse_dir / "ref" / "tx2gene.tsv").open("r", encoding="utf-8") as fh:
        tx2gene = {row["transcript_id"]: row["gene_id"] for row in csv.DictReader(fh, delimiter="\t")}

    bam = read_bam(bam_path)
    tx_to_idx = {tx: i for i, tx in enumerate(bam.transcripts)}
    transcript_gene = [tx2gene.get(tx, "") for tx in bam.transcripts]
    dev_gene_isoforms = {
        gid: [tx_to_idx[tx] for tx in tx_list if tx in tx_to_idx]
        for gid, tx_list in dev_gene_isoforms_str.items()
    }
    dev_gene_isoforms = {gid: idxs for gid, idxs in dev_gene_isoforms.items() if idxs}
    assert len(dev_gene_isoforms) == expected_dev, (
        f"expected {expected_dev} mapped dev genes in BAM, got {len(dev_gene_isoforms)}"
    )

    gl = gene_likelihoods(
        reads=bam.reads,
        gene_isoforms=dev_gene_isoforms,
        transcript_gene=transcript_gene,
        sample_id=str(cfg_panel["sample_id"]),
        time=5.0,
        replicate=3,
        include_unk=True,
    )
    assert len(gl.records) == expected_dev, f"expected {expected_dev} dev gene records, got {len(gl.records)}"

    metrics = _evaluate_dev_panel_records(gl.records, set(excluded_genes), em_cfg, max_kkt_residual)
    return {
        "sample_id": str(cfg_panel["sample_id"]),
        "bam_path": str(bam_path),
        "excluded_confirmation_genes": len(excluded_genes),
        "dev_genes_evaluated": len(gl.records),
        **metrics,
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="m11_validate_obs_v2.py",
        description="Validate M11-T2 observation_v2 adapters, artifact filter, calibrator, and regularized EM.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to M11 observation_v2 TOML config (default: configs/m11_observation_v2.toml).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with args.config.open("rb") as fh:
        cfg = tomllib.load(fh)

    val_cfg = cfg["validation"]
    rng = np.random.default_rng(int(val_cfg["seed"]))

    art_cfg = ArtifactFilterConfig(**cfg["artifact_filter"])
    cal_sec = cfg["capture_calibration"]
    cal_cfg = CaptureCalibrationConfig(
        n_length_knots=int(cal_sec["n_length_knots"]),
        n_gc_knots=int(cal_sec["n_gc_knots"]),
        ridge_lambda=float(cal_sec["ridge_lambda"]),
        min_weight=float(cal_sec["min_weight"]),
        max_weight=float(cal_sec["max_weight"]),
    )
    em_cfg = RegularizedEMConfig(**cfg["regularized_em"])

    report = {
        "spearfish_adapters": _validate_spearfish_adapters(),
        "artifact_and_coverage": _validate_artifact_and_coverage_conservation(art_cfg, cal_cfg),
        "cross_platform_calibration": _validate_cross_platform_calibration(
            rng,
            cal_cfg,
            em_cfg,
            n_training_controls=int(cal_sec["n_training_controls"]),
            n_eval_genes=int(cal_sec["n_eval_genes"]),
            reads_per_eval_gene=int(cal_sec["reads_per_eval_gene"]),
            uncalibrated_mae_min=float(val_cfg["uncalibrated_mae_min"]),
            calibrated_mae_max=float(val_cfg["calibrated_mae_max"]),
            max_kkt_residual=float(val_cfg["max_kkt_residual"]),
        ),
        "synthetic_em_stress": _validate_synthetic_em_stress(
            rng, em_cfg, max_kkt_residual=float(val_cfg["max_kkt_residual"])
        ),
        "gse245324_dev_panel": _validate_gse245324_dev_panel(
            cfg["gse245324_dev_panel"],
            em_cfg,
            max_kkt_residual=float(val_cfg["max_kkt_residual"]),
            expected_excluded=int(val_cfg["expected_excluded_confirmation_genes"]),
            expected_dev=int(val_cfg["expected_dev_genes"]),
        ),
    }
    report["all_passed"] = all(section["passed"] for section in report.values())
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
