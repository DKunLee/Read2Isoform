#!/usr/bin/env python3
"""CLI runner for Gate `G-S1R` calibration, EM, switch/J recovery, and identifiability audit (`M12-T2`, `D038`).

Supports:
  - `--synthetic-smoke`: Deterministic end-to-end synthetic Gate `G-S1R` verification exercising
    training-only `PlatformCaptureCalibrator`, cross-platform MAE `< 0.02`, zero Phase-2 EM collapses,
    `> 0.90` switch & pairwise `J` recovery on identifiable controls, `100%` honest `ker G` / `kappa_design`
    flagging + multi-catalog `IsoMatchIndex`, and canonical JSON report round-trip.
  - `--input-dir <DIR>`: Real cohort evaluation over a structured Gate `G-S1R` bundle directory containing
    `bundle.json` (split roles, training calibration controls, cross-platform pairs, switch benchmarks,
    catalog entries) and per-sample `ReadLikelihoods` `.npz` archives.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tomllib
from pathlib import Path
from typing import Any, get_args

import numpy as np
from scipy import sparse

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.likelihoods import ReadLikelihoods, load_dataset  # noqa: E402
from read2iso.stage1r.bench import SplitRole, audit_no_leakage, load_manifest  # noqa: E402
from read2iso.stage1r.calibration_eval import (  # noqa: E402
    CrossPlatformPairResult,
    GateGS1RReport,
    GateGS1RThresholds,
    assemble_gate_gs1r_report,
    audit_identifiability_and_isomatch,
    audit_phase2_em_records,
    evaluate_cross_platform_pair,
    evaluate_switch_and_j_recovery,
    fit_training_only_calibrators,
    load_gate_gs1r_report,
    save_gate_gs1r_report,
)
from read2iso.stage1r.observation_v2 import (  # noqa: E402
    CaptureCalibrationConfig,
    PlatformType,
    RegularizedEMConfig,
    fit_regularized_phase2_em,
)
from read2iso.stage1r.tokenizer_v2 import (  # noqa: E402
    CatalogTranscriptEntry,
    DesignIdentifiabilityReport,
    IdentifiabilityStatus,
)
from read2iso.tokenizer import TranscriptStructure  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/m12_gate_gs1r.toml")
_VALID_SPLIT_ROLES: frozenset[str] = frozenset(get_args(SplitRole))


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Gate G-S1R config not found: {config_path}")
    with config_path.open("rb") as fh:
        return tomllib.load(fh)


def _build_configs(
    cfg: dict[str, Any],
) -> tuple[GateGS1RThresholds, CaptureCalibrationConfig, RegularizedEMConfig]:
    th_cfg = cfg.get("thresholds", {})
    thresholds = GateGS1RThresholds(
        max_cross_platform_mae=float(th_cfg.get("max_cross_platform_mae", 0.02)),
        max_em_collapses=int(th_cfg.get("max_em_collapses", 0)),
        max_monotone_violations=int(th_cfg.get("max_monotone_violations", 0)),
        max_kkt_residual=float(th_cfg.get("max_kkt_residual", 1e-10)),
        min_switch_j_recovery=float(th_cfg.get("min_switch_j_recovery", 0.90)),
        require_100pct_identifiability_flagging=bool(th_cfg.get("require_100pct_identifiability_flagging", True)),
        max_leakage_violations=int(th_cfg.get("max_leakage_violations", 0)),
    )

    cal_cfg_raw = cfg.get("capture_calibration", {})
    cal_cfg = CaptureCalibrationConfig(
        n_length_knots=int(cal_cfg_raw.get("n_length_knots", 6)),
        n_gc_knots=int(cal_cfg_raw.get("n_gc_knots", 5)),
        ridge_lambda=float(cal_cfg_raw.get("ridge_lambda", 1e-3)),
        min_weight=float(cal_cfg_raw.get("min_weight", 0.05)),
        max_weight=float(cal_cfg_raw.get("max_weight", 20.0)),
    )

    em_cfg_raw = cfg.get("regularized_em", {})
    em_cfg = RegularizedEMConfig(
        prior_strength=float(em_cfg_raw.get("prior_strength", 0.1)),
        damping=float(em_cfg_raw.get("damping", 0.8)),
        min_prob=float(em_cfg_raw.get("min_prob", 1e-8)),
        tol=float(em_cfg_raw.get("tol", 1e-11)),
        max_iter=int(em_cfg_raw.get("max_iter", 10_000)),
    )
    return thresholds, cal_cfg, em_cfg


def _synthetic_platform_efficiency(platform: PlatformType, lengths: np.ndarray, gc: np.ndarray) -> np.ndarray:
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


def _simulate_gene_likelihoods(
    rng: np.random.Generator,
    gene_id: str,
    sample_id: str,
    obs_theta: np.ndarray,
    n_reads: int,
    *,
    ambiguity_prob: float = 0.25,
) -> ReadLikelihoods:
    k = int(obs_theta.shape[0])
    iso_draws = rng.choice(k, size=n_reads, p=obs_theta)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for r_idx, true_iso in enumerate(iso_draws):
        if rng.random() < ambiguity_prob:
            for j in range(k):
                rows.append(r_idx)
                cols.append(j)
                data.append(1.0 / float(k))
        else:
            rows.append(r_idx)
            cols.append(int(true_iso))
            data.append(1.0)
    mat = sparse.csr_array((data, (rows, cols)), shape=(n_reads, k), dtype=np.float64)
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=mat)


def _build_synthetic_catalog_entries() -> tuple[CatalogTranscriptEntry, ...]:
    gencode_tx = TranscriptStructure(
        transcript_id="ENST00000519716.5",
        gene_id="ENSG00000130477",
        chrom="chr19",
        strand="+",
        exons=((1000, 1200), (2000, 2150), (3000, 3400)),
    )
    refseq_tx = TranscriptStructure(
        transcript_id="NM_001080421.3",
        gene_id="UNC13A",
        chrom="19",
        strand="+",
        exons=((1020, 1200), (2000, 2150), (3000, 3380)),
    )
    chess_tx = TranscriptStructure(
        transcript_id="CHS.26512.1",
        gene_id="CHS.26512",
        chrom="CHR19",
        strand="+",
        exons=((995, 1200), (2000, 2150), (3000, 3440)),
    )
    novel_skip_tx = TranscriptStructure(
        transcript_id="NOVEL_SMOKE_001",
        gene_id="ENSG00000130477",
        chrom="chr19",
        strand="+",
        exons=((1000, 1200), (3000, 3400)),
    )
    return (
        CatalogTranscriptEntry("GENCODE", gencode_tx),
        CatalogTranscriptEntry("RefSeq", refseq_tx),
        CatalogTranscriptEntry("CHESS", chess_tx),
        CatalogTranscriptEntry("NOVEL", novel_skip_tx),
    )


def _combine_condition_identifiability(
    rep_a: DesignIdentifiabilityReport,
    rep_b: DesignIdentifiabilityReport,
) -> DesignIdentifiabilityReport:
    """Combine condition A and B `DesignIdentifiabilityReport` verdicts conservatively for switch scoring."""
    if rep_a.gene_id != rep_b.gene_id:
        raise ValueError(f"cannot combine identifiability for distinct genes {rep_a.gene_id!r} vs {rep_b.gene_id!r}")
    if rep_a.n_isoforms != rep_b.n_isoforms:
        raise ValueError(
            f"isoform count mismatch for gene {rep_a.gene_id!r} across switch conditions: "
            f"{rep_a.n_isoforms} vs {rep_b.n_isoforms}"
        )

    statuses = (rep_a.status, rep_b.status)
    status: IdentifiabilityStatus
    if "UNIDENTIFIABLE" in statuses:
        status = "UNIDENTIFIABLE"
    elif "CONDITIONALLY_IDENTIFIABLE" in statuses:
        status = "CONDITIONALLY_IDENTIFIABLE"
    else:
        status = "IDENTIFIABLE"

    worst_sv = rep_a.singular_values if rep_a.kappa_design >= rep_b.kappa_design else rep_b.singular_values
    return DesignIdentifiabilityReport(
        gene_id=rep_a.gene_id,
        n_reads=min(rep_a.n_reads, rep_b.n_reads),
        n_isoforms=rep_a.n_isoforms,
        numerical_rank=min(rep_a.numerical_rank, rep_b.numerical_rank),
        nullspace_dim=max(rep_a.nullspace_dim, rep_b.nullspace_dim),
        kappa_design=max(rep_a.kappa_design, rep_b.kappa_design),
        singular_values=worst_sv,
        collinear_pairs=tuple(sorted(set(rep_a.collinear_pairs) | set(rep_b.collinear_pairs))),
        zero_support_isoforms=tuple(sorted(set(rep_a.zero_support_isoforms) | set(rep_b.zero_support_isoforms))),
        status=status,
    )


def run_synthetic_smoke(cfg: dict[str, Any]) -> GateGS1RReport:
    """Execute deterministic end-to-end synthetic Gate `G-S1R` smoke evaluation."""
    thresholds, cal_cfg, em_cfg = _build_configs(cfg)
    seed = int(cfg.get("gate_gs1r", {}).get("seed", 20261204))
    smoke_cfg = cfg.get("synthetic_smoke", {})
    sw_cfg = cfg.get("switch_recovery", {})
    id_cfg = cfg.get("identifiability", {})

    n_training_controls = int(smoke_cfg.get("n_training_controls", 120))
    n_eval_genes = int(smoke_cfg.get("n_eval_genes", 30))
    reads_per_eval_gene = int(smoke_cfg.get("reads_per_eval_gene", 1500))
    n_switch_controls = int(smoke_cfg.get("n_switch_controls", 24))
    n_unidentifiable_controls = int(smoke_cfg.get("n_unidentifiable_controls", 4))
    reads_per_switch_gene = int(smoke_cfg.get("reads_per_switch_gene", 1200))

    switch_threshold = float(sw_cfg.get("switch_threshold", 0.05))
    pair_margin = float(sw_cfg.get("pair_margin", 0.05))
    kappa_warn = float(id_cfg.get("kappa_warn_threshold", 100.0))
    kappa_unid = float(id_cfg.get("kappa_unidentifiable_threshold", 1e6))

    rng = np.random.default_rng(seed)
    platforms: tuple[PlatformType, ...] = ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX")

    # 1. Training-only calibrator fit with strict split-role verification.
    sample_split_roles: dict[str, SplitRole] = {
        "SMOKE_TRAIN_ONT_CDNA": "train",
        "SMOKE_TRAIN_ONT_DRNA": "train",
        "SMOKE_TRAIN_PACBIO": "train",
        "SMOKE_VAL_SAMPLE": "val",
        "SMOKE_TEST_SAMPLE": "test",
        "SMOKE_CONF_LOCKED": "confirmation_locked",
    }
    training_sample_ids = ("SMOKE_TRAIN_ONT_CDNA", "SMOKE_TRAIN_ONT_DRNA", "SMOKE_TRAIN_PACBIO")

    ctrl_lengths = np.exp(rng.uniform(np.log(400.0), np.log(8000.0), size=n_training_controls))
    ctrl_gc = rng.uniform(0.30, 0.70, size=n_training_controls)
    ctrl_ref = rng.dirichlet(np.ones(n_training_controls))

    training_counts_by_platform: dict[PlatformType, np.ndarray] = {}
    for plat in platforms:
        true_w = _synthetic_platform_efficiency(plat, ctrl_lengths, ctrl_gc)
        expected_p = (ctrl_ref * true_w) / float(np.sum(ctrl_ref * true_w))
        training_counts_by_platform[plat] = rng.multinomial(250_000, expected_p).astype(np.float64)

    calibrators = fit_training_only_calibrators(
        training_counts_by_platform=training_counts_by_platform,
        reference_abundances=ctrl_ref,
        transcript_lengths=ctrl_lengths,
        transcript_gc=ctrl_gc,
        config=cal_cfg,
        training_sample_ids=training_sample_ids,
        sample_split_roles=sample_split_roles,
    )

    # 2. Held-out cross-platform evaluation across all 3 platform pairs.
    records_by_platform: dict[PlatformType, dict[str, ReadLikelihoods]] = {p: {} for p in platforms}
    gene_lengths: dict[str, np.ndarray] = {}
    gene_gc: dict[str, np.ndarray] = {}
    all_em_records: list[ReadLikelihoods] = []
    capture_weights_by_key: dict[tuple[str, str], np.ndarray] = {}

    for g_idx in range(n_eval_genes):
        gene_id = f"SMOKE_CP_GENE_{g_idx:03d}"
        iso_lengths = np.array(
            [rng.uniform(500.0, 1000.0), rng.uniform(1800.0, 3000.0), rng.uniform(4500.0, 7500.0)],
            dtype=np.float64,
        )
        iso_gc = np.array(
            [rng.uniform(0.33, 0.42), rng.uniform(0.46, 0.54), rng.uniform(0.58, 0.67)],
            dtype=np.float64,
        )
        gene_lengths[gene_id] = iso_lengths
        gene_gc[gene_id] = iso_gc
        true_pi = rng.dirichlet(np.array([2.0, 2.0, 2.0]))

        for plat in platforms:
            true_w = _synthetic_platform_efficiency(plat, iso_lengths, iso_gc)
            obs_theta = (true_pi * true_w) / float(np.sum(true_pi * true_w))
            sample_id = f"SMOKE_TEST_{plat}"
            rec = _simulate_gene_likelihoods(rng, gene_id, sample_id, obs_theta, reads_per_eval_gene)
            records_by_platform[plat][gene_id] = rec
            all_em_records.append(rec)
            capture_weights_by_key[(gene_id, sample_id)] = calibrators[plat].capture_weights(iso_lengths, iso_gc)

    pair_defs: tuple[tuple[PlatformType, PlatformType], ...] = (
        ("ONT_CDNA", "ONT_DRNA"),
        ("ONT_CDNA", "PACBIO_KINNEX"),
        ("ONT_DRNA", "PACBIO_KINNEX"),
    )
    cross_platform_results: list[CrossPlatformPairResult] = []
    for plat_a, plat_b in pair_defs:
        cross_platform_results.append(
            evaluate_cross_platform_pair(
                split_name="synthetic_heldout_test",
                platform_a=plat_a,
                platform_b=plat_b,
                records_a=records_by_platform[plat_a],
                records_b=records_by_platform[plat_b],
                gene_lengths=gene_lengths,
                gene_gc=gene_gc,
                calibrator_a=calibrators[plat_a],
                calibrator_b=calibrators[plat_b],
                em_config=em_cfg,
                max_mae=thresholds.max_cross_platform_mae,
            )
        )

    # 3. Switch & pairwise J controls (identifiable + deliberately unidentifiable collinear genes).
    cond_a_pi: dict[str, np.ndarray] = {}
    cond_b_pi: dict[str, np.ndarray] = {}
    gt_delta_pi: dict[str, np.ndarray] = {}
    switch_ident_key_pairs: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}

    for s_idx in range(n_switch_controls):
        gene_id = f"SMOKE_SW_IDENT_{s_idx:03d}"
        pi_a_true = np.array([0.70, 0.20, 0.10], dtype=np.float64)
        pi_b_true = np.array([0.15, 0.65, 0.20], dtype=np.float64)
        if s_idx % 2 == 1:
            pi_a_true, pi_b_true = pi_b_true, pi_a_true
        rec_a = _simulate_gene_likelihoods(rng, gene_id, "SMOKE_CTRL_A", pi_a_true, reads_per_switch_gene)
        rec_b = _simulate_gene_likelihoods(rng, gene_id, "SMOKE_CTRL_B", pi_b_true, reads_per_switch_gene)
        em_a = fit_regularized_phase2_em(rec_a, config=em_cfg)
        em_b = fit_regularized_phase2_em(rec_b, config=em_cfg)
        cond_a_pi[gene_id] = em_a.pi
        cond_b_pi[gene_id] = em_b.pi
        gt_delta_pi[gene_id] = pi_b_true - pi_a_true
        all_em_records.extend((rec_a, rec_b))
        switch_ident_key_pairs[gene_id] = ((gene_id, "SMOKE_CTRL_A"), (gene_id, "SMOKE_CTRL_B"))

    for u_idx in range(n_unidentifiable_controls):
        gene_id = f"SMOKE_SW_UNIDENT_{u_idx:03d}"
        # Rank-deficient matrix: columns 0 and 1 are identical -> dim(ker G) = 1 -> UNIDENTIFIABLE.
        dense_unid = np.tile(np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64), (40, 1))
        rec_unid_a = ReadLikelihoods(
            gene_id=gene_id,
            sample_id="SMOKE_UNIDENT_A",
            time=0.0,
            replicate=0,
            a=sparse.csr_array(dense_unid),
        )
        rec_unid_b = ReadLikelihoods(
            gene_id=gene_id,
            sample_id="SMOKE_UNIDENT_B",
            time=0.0,
            replicate=0,
            a=sparse.csr_array(dense_unid),
        )
        cond_a_pi[gene_id] = np.array([0.34, 0.33, 0.33], dtype=np.float64)
        cond_b_pi[gene_id] = np.array([0.33, 0.34, 0.33], dtype=np.float64)
        gt_delta_pi[gene_id] = np.array([0.40, -0.40, 0.0], dtype=np.float64)
        all_em_records.extend((rec_unid_a, rec_unid_b))
        switch_ident_key_pairs[gene_id] = ((gene_id, "SMOKE_UNIDENT_A"), (gene_id, "SMOKE_UNIDENT_B"))

    # 4. Audit Phase-2 EM health across all records.
    em_audit, _ = audit_phase2_em_records(
        all_em_records,
        capture_weights_by_key=capture_weights_by_key,
        em_config=em_cfg,
        max_kkt_residual=thresholds.max_kkt_residual,
    )

    # 5. Audit identifiability & multi-catalog IsoMatch harmonization across all records (both A and B).
    ident_audit, ident_reports, _ = audit_identifiability_and_isomatch(
        all_em_records,
        _build_synthetic_catalog_entries(),
        kappa_warn_threshold=kappa_warn,
        kappa_unidentifiable_threshold=kappa_unid,
    )

    ident_by_gene = {
        gene_id: _combine_condition_identifiability(ident_reports[key_a], ident_reports[key_b])
        for gene_id, (key_a, key_b) in switch_ident_key_pairs.items()
    }
    switch_summary = evaluate_switch_and_j_recovery(
        benchmark_name="synthetic_spikein_isogenic_smoke",
        condition_a_pi=cond_a_pi,
        condition_b_pi=cond_b_pi,
        ground_truth_delta_pi=gt_delta_pi,
        identifiability_by_gene=ident_by_gene,
        switch_threshold=switch_threshold,
        pair_margin=pair_margin,
        min_recovery=thresholds.min_switch_j_recovery,
    )

    return assemble_gate_gs1r_report(
        cross_platform_results=cross_platform_results,
        em_audit=em_audit,
        switch_recovery_results=(switch_summary,),
        identifiability_audit=ident_audit,
        leakage_violations=0,
        thresholds=thresholds,
        notes=(
            "synthetic_smoke=true",
            f"seed={seed}",
        ),
    )


def _resolve_contained_path(input_dir_resolved: Path, raw_rel: object, label: str) -> Path:
    """Resolve a relative bundle path strictly inside `input_dir_resolved` (blocking traversal and symlink escape)."""
    if not isinstance(raw_rel, str) or not raw_rel.strip():
        raise ValueError(f"{label} must be a non-empty relative path string, got {raw_rel!r}")
    rel_path = Path(raw_rel)
    if rel_path.is_absolute() or ".." in rel_path.parts:
        raise ValueError(f"{label} must be a relative path without '..' traversal, got {raw_rel!r}")
    resolved = (input_dir_resolved / rel_path).resolve()
    if resolved == input_dir_resolved or not resolved.is_relative_to(input_dir_resolved):
        raise ValueError(f"{label} escapes input_dir {input_dir_resolved}: {raw_rel!r}")
    if not resolved.is_file():
        raise FileNotFoundError(f"{label} file not found inside input_dir: {resolved}")
    return resolved


def _load_records_by_gene(npz_path: Path) -> tuple[list[ReadLikelihoods], dict[str, ReadLikelihoods]]:
    records, _ = load_dataset(npz_path)
    by_gene: dict[str, ReadLikelihoods] = {}
    for rec in records:
        if rec.gene_id in by_gene:
            raise ValueError(f"duplicate gene_id {rec.gene_id!r} inside single-sample dataset {npz_path}")
        by_gene[rec.gene_id] = rec
    return records, by_gene


def _require_non_neg_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _resolve_bundle_split_roles(
    bundle: dict[str, Any],
    input_dir_resolved: Path,
) -> tuple[int, dict[str, SplitRole]]:
    manifest_rel = bundle.get("manifest_path")
    if manifest_rel is not None:
        manifest_path = _resolve_contained_path(input_dir_resolved, manifest_rel, "manifest_path")
        manifest = load_manifest(manifest_path)
        leak_rep = audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)
        extra_leak = _require_non_neg_int(bundle.get("leakage_violations", 0), "leakage_violations")
        return extra_leak + len(leak_rep.violations), {a.sample_id: a.role for a in manifest.assignments}

    raw_roles = bundle.get("sample_split_roles")
    if not isinstance(raw_roles, dict) or not raw_roles:
        raise ValueError(
            "bundle.json must provide either a verified 'manifest_path' or a non-empty 'sample_split_roles' "
            "mapping with explicit 'leakage_violations'"
        )
    if "leakage_violations" not in bundle:
        raise ValueError(
            "bundle.json without 'manifest_path' must provide an explicit audited 'leakage_violations' count"
        )
    leakage_violations = _require_non_neg_int(bundle["leakage_violations"], "leakage_violations")
    validated_roles: dict[str, SplitRole] = {}
    for sid, role in raw_roles.items():
        if not isinstance(sid, str) or not sid.strip():
            raise ValueError(f"invalid sample_id in sample_split_roles: {sid!r}")
        if not isinstance(role, str) or role not in _VALID_SPLIT_ROLES:
            raise ValueError(
                f"invalid split role {role!r} for sample {sid!r}; expected one of {sorted(_VALID_SPLIT_ROLES)}"
            )
        validated_roles[sid] = role  # type: ignore[assignment]
    return leakage_violations, validated_roles


def _register_records_checked(
    records: list[ReadLikelihoods],
    source_path: Path,
    all_records_map: dict[tuple[str, str], ReadLikelihoods],
    record_sources: dict[tuple[str, str], Path],
) -> None:
    for rec in records:
        key = (rec.gene_id, rec.sample_id)
        if key in all_records_map and record_sources[key] != source_path:
            raise ValueError(
                f"conflicting duplicate (gene_id, sample_id)={key!r} across distinct .npz files: "
                f"{record_sources[key]} and {source_path}"
            )
        all_records_map[key] = rec
        record_sources[key] = source_path


def _register_pair_records(
    records: list[ReadLikelihoods],
    source_path: Path,
    platform: PlatformType,
    calibrators: dict[PlatformType, Any],
    gene_lengths: dict[str, np.ndarray],
    gene_gc: dict[str, np.ndarray],
    all_records_map: dict[tuple[str, str], ReadLikelihoods],
    record_sources: dict[tuple[str, str], Path],
    capture_weights_by_key: dict[tuple[str, str], np.ndarray],
) -> None:
    _register_records_checked(records, source_path, all_records_map, record_sources)
    cal = calibrators.get(platform)
    if cal is None:
        return
    for rec in records:
        key = (rec.gene_id, rec.sample_id)
        if rec.gene_id in gene_lengths and rec.gene_id in gene_gc:
            weights = cal.capture_weights(gene_lengths[rec.gene_id], gene_gc[rec.gene_id])
            if key in capture_weights_by_key and not np.allclose(capture_weights_by_key[key], weights):
                raise ValueError(f"conflicting platform capture_weights for (gene_id, sample_id)={key!r}")
            capture_weights_by_key[key] = weights


def _parse_bundle_catalog_entries(raw_entries: list[dict[str, Any]]) -> tuple[CatalogTranscriptEntry, ...]:
    return tuple(
        CatalogTranscriptEntry(
            catalog=str(c["catalog"]),
            structure=TranscriptStructure(
                transcript_id=str(c["transcript_id"]),
                gene_id=str(c["gene_id"]),
                chrom=str(c["chrom"]),
                strand=c["strand"],
                exons=tuple((int(e[0]), int(e[1])) for e in c["exons"]),
            ),
        )
        for c in raw_entries
    )


def _build_switch_identifiability_map(
    recs_a: dict[str, ReadLikelihoods],
    recs_b: dict[str, ReadLikelihoods],
    gt_genes: set[str],
    ident_reports: dict[tuple[str, str], DesignIdentifiabilityReport],
) -> dict[str, DesignIdentifiabilityReport]:
    combined: dict[str, DesignIdentifiabilityReport] = {}
    for gene_id in sorted(gt_genes):
        if gene_id not in recs_a or gene_id not in recs_b:
            raise ValueError(f"switch benchmark control gene {gene_id!r} missing from condition A or B records")
        rec_a = recs_a[gene_id]
        rec_b = recs_b[gene_id]
        rep_a = ident_reports[(rec_a.gene_id, rec_a.sample_id)]
        rep_b = ident_reports[(rec_b.gene_id, rec_b.sample_id)]
        combined[gene_id] = _combine_condition_identifiability(rep_a, rep_b)
    return combined


def run_from_input_dir(cfg: dict[str, Any], input_dir: Path) -> GateGS1RReport:
    """Execute Gate `G-S1R` evaluation from a structured real-cohort `--input-dir` bundle."""
    input_dir_resolved = input_dir.resolve()
    bundle_path = input_dir_resolved / "bundle.json"
    if not bundle_path.is_file():
        raise FileNotFoundError(
            f"Expected Gate G-S1R evaluation bundle at {bundle_path}. "
            "Pass --synthetic-smoke for a self-contained synthetic smoke run."
        )

    thresholds, cal_cfg, em_cfg = _build_configs(cfg)
    sw_cfg = cfg.get("switch_recovery", {})
    id_cfg = cfg.get("identifiability", {})
    switch_threshold = float(sw_cfg.get("switch_threshold", 0.05))
    pair_margin = float(sw_cfg.get("pair_margin", 0.05))
    kappa_warn = float(id_cfg.get("kappa_warn_threshold", 100.0))
    kappa_unid = float(id_cfg.get("kappa_unidentifiable_threshold", 1e6))

    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    leakage_violations, sample_split_roles = _resolve_bundle_split_roles(bundle, input_dir_resolved)

    cal_sec = bundle["calibration_training"]
    training_sample_ids = cal_sec.get("training_sample_ids")
    if not isinstance(training_sample_ids, list) or not training_sample_ids:
        raise ValueError("bundle['calibration_training']['training_sample_ids'] must be a non-empty list of sample IDs")
    train_counts: dict[PlatformType, np.ndarray] = {
        plat: np.asarray(vals, dtype=np.float64) for plat, vals in cal_sec["counts_by_platform"].items()
    }
    calibrators = fit_training_only_calibrators(
        training_counts_by_platform=train_counts,
        reference_abundances=np.asarray(cal_sec["reference_abundances"], dtype=np.float64),
        transcript_lengths=np.asarray(cal_sec["transcript_lengths"], dtype=np.float64),
        transcript_gc=np.asarray(cal_sec["transcript_gc"], dtype=np.float64),
        config=cal_cfg,
        training_sample_ids=training_sample_ids,
        sample_split_roles=sample_split_roles,
    )

    gene_lengths = {g: np.asarray(v, dtype=np.float64) for g, v in bundle["gene_lengths"].items()}
    gene_gc = {g: np.asarray(v, dtype=np.float64) for g, v in bundle["gene_gc"].items()}

    all_records_map: dict[tuple[str, str], ReadLikelihoods] = {}
    record_sources: dict[tuple[str, str], Path] = {}
    capture_weights_by_key: dict[tuple[str, str], np.ndarray] = {}
    cross_platform_results: list[CrossPlatformPairResult] = []
    for pair in bundle.get("cross_platform_pairs", []):
        plat_a: PlatformType = pair["platform_a"]
        plat_b: PlatformType = pair["platform_b"]
        path_a = _resolve_contained_path(input_dir_resolved, pair["records_a_npz"], "records_a_npz")
        path_b = _resolve_contained_path(input_dir_resolved, pair["records_b_npz"], "records_b_npz")
        recs_a_list, recs_a = _load_records_by_gene(path_a)
        recs_b_list, recs_b = _load_records_by_gene(path_b)
        _register_pair_records(
            recs_a_list, path_a, plat_a, calibrators, gene_lengths, gene_gc, all_records_map, record_sources, capture_weights_by_key
        )
        _register_pair_records(
            recs_b_list, path_b, plat_b, calibrators, gene_lengths, gene_gc, all_records_map, record_sources, capture_weights_by_key
        )
        cross_platform_results.append(
            evaluate_cross_platform_pair(
                split_name=str(pair["split_name"]),
                platform_a=plat_a,
                platform_b=plat_b,
                records_a=recs_a,
                records_b=recs_b,
                gene_lengths=gene_lengths,
                gene_gc=gene_gc,
                calibrator_a=calibrators.get(plat_a),
                calibrator_b=calibrators.get(plat_b),
                em_config=em_cfg,
                max_mae=thresholds.max_cross_platform_mae,
            )
        )

    for npz_rel in bundle.get("extra_record_npz", []):
        extra_path = _resolve_contained_path(input_dir_resolved, npz_rel, "extra_record_npz")
        recs_list, _ = _load_records_by_gene(extra_path)
        _register_records_checked(recs_list, extra_path, all_records_map, record_sources)

    loaded_switches: list[tuple[str, dict[str, ReadLikelihoods], dict[str, ReadLikelihoods], dict[str, np.ndarray]]] = []
    for sw in bundle.get("switch_benchmarks", []):
        path_a = _resolve_contained_path(input_dir_resolved, sw["condition_a_npz"], "condition_a_npz")
        path_b = _resolve_contained_path(input_dir_resolved, sw["condition_b_npz"], "condition_b_npz")
        recs_a_list, recs_a = _load_records_by_gene(path_a)
        recs_b_list, recs_b = _load_records_by_gene(path_b)
        _register_records_checked(recs_a_list, path_a, all_records_map, record_sources)
        _register_records_checked(recs_b_list, path_b, all_records_map, record_sources)
        gt = {g: np.asarray(v, dtype=np.float64) for g, v in sw["ground_truth_delta_pi"].items()}
        loaded_switches.append((str(sw["benchmark_name"]), recs_a, recs_b, gt))

    all_records = tuple(all_records_map.values())
    em_audit, em_results = audit_phase2_em_records(
        all_records,
        capture_weights_by_key=capture_weights_by_key,
        em_config=em_cfg,
        max_kkt_residual=thresholds.max_kkt_residual,
    )
    ident_audit, ident_reports, _ = audit_identifiability_and_isomatch(
        all_records,
        _parse_bundle_catalog_entries(bundle.get("catalog_entries", [])),
        kappa_warn_threshold=kappa_warn,
        kappa_unidentifiable_threshold=kappa_unid,
    )

    switch_results = [
        evaluate_switch_and_j_recovery(
            benchmark_name=bench_name,
            condition_a_pi={g: em_results[(rec.gene_id, rec.sample_id)].pi for g, rec in recs_a.items()},
            condition_b_pi={g: em_results[(rec.gene_id, rec.sample_id)].pi for g, rec in recs_b.items()},
            ground_truth_delta_pi=gt,
            identifiability_by_gene=_build_switch_identifiability_map(recs_a, recs_b, set(gt.keys()), ident_reports),
            switch_threshold=switch_threshold,
            pair_margin=pair_margin,
            min_recovery=thresholds.min_switch_j_recovery,
        )
        for bench_name, recs_a, recs_b, gt in loaded_switches
    ]

    return assemble_gate_gs1r_report(
        cross_platform_results=cross_platform_results,
        em_audit=em_audit,
        switch_recovery_results=switch_results,
        identifiability_audit=ident_audit,
        leakage_violations=leakage_violations,
        thresholds=thresholds,
        notes=(f"input_dir={input_dir}",),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Gate G-S1R calibration and falsification evaluation (M12-T2).")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to Gate G-S1R TOML config (default: configs/m12_gate_gs1r.toml).",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Directory containing real Gate G-S1R evaluation bundle.json and .npz files.",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Output path for canonical GateGS1RReport JSON (overrides config).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run deterministic end-to-end synthetic Gate G-S1R smoke evaluation.",
    )
    args = parser.parse_args(argv)

    if not args.synthetic_smoke and args.input_dir is None:
        parser.error("Provide either --synthetic-smoke or --input-dir <path>.")
    if args.synthetic_smoke and args.input_dir is not None:
        parser.error("--synthetic-smoke and --input-dir are mutually exclusive.")

    cfg = _load_config(args.config)
    output_report = (
        args.output_report
        if args.output_report is not None
        else Path(cfg.get("gate_gs1r", {}).get("output_report", "reports/m12-gate-gs1r-report.json"))
    )

    if args.synthetic_smoke:
        report = run_synthetic_smoke(cfg)
    else:
        assert args.input_dir is not None
        report = run_from_input_dir(cfg, args.input_dir)

    report_sha256 = save_gate_gs1r_report(output_report, report)
    reloaded = load_gate_gs1r_report(output_report)
    file_sha256 = hashlib.sha256(output_report.read_bytes()).hexdigest()
    if file_sha256 != report_sha256 or reloaded != report:
        raise RuntimeError(f"GateGS1RReport round-trip verification failed for {output_report}")

    summary = {
        "mode": "synthetic_smoke" if args.synthetic_smoke else "input_dir",
        "report_path": str(output_report),
        "report_sha256": report_sha256,
        "schema_version": report.schema_version,
        "overall_passed": report.overall_passed,
        "criterion_passed": dict(report.criterion_passed),
        "n_cross_platform_pairs": len(report.cross_platform_results),
        "em_gene_samples": report.em_audit.n_gene_samples,
        "n_switch_benchmarks": len(report.switch_recovery_results),
        "identifiability_gene_samples": report.identifiability_audit.n_gene_samples,
        "isomatch_canonical_groups": report.identifiability_audit.isomatch_canonical_groups,
        "leakage_violations": report.leakage_violations,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
