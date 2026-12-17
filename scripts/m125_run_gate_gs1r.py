#!/usr/bin/env python3
"""CLI runner for M12.5 Gate `G-S1R` hierarchical Empirical-Bayes calibration and evaluation (`M12.5-T2`, `D038`/`D040`).

Supports:
  - `--synthetic-smoke`: Deterministic end-to-end synthetic cohort exercising
    `fit_hierarchical_calibrators`, `D037` exclusion audit, Level-1 fallback on unseen/locked
    transcripts, `evaluate_hierarchical_cross_platform_pair` (`< 0.02` MAE),
    `audit_phase2_em_records`, `evaluate_switch_and_j_recovery`,
    `audit_identifiability_and_isomatch`, `assemble_gate_gs1r_report`, and canonical JSON
    round-trips for both calibrator and report.
  - Default (live mode): Fits `HierarchicalCaptureCalibrator` strictly on the 5 `LongBench`
    `train` cell lines (`H1975`, `H211`, `H2228`, `H526`, `HCC827`) with `D037`-locked genes
    unconditionally excluded, and evaluates `C1` (`H69` held-out + `Schubert` zero-shot OOD),
    `C2` (Phase-2 EM across all registered real records), `C3` (`LongBench Sequins` + curated
    orthogonal cross-platform `Schubert` 3/3 replicate-concordant switches + `FMR1` rescue),
    `C4` (identifiability + 3-catalog `IsoMatchIndex`), and `C5` (manifest + `D037` EB audit).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import sys
import tempfile
import tomllib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy import sparse

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.likelihoods import ReadLikelihoods  # noqa: E402
from read2iso.stage1r.bench import SplitRole, audit_no_leakage, load_manifest  # noqa: E402
from read2iso.stage1r.calibration_eval import (  # noqa: E402
    CrossPlatformPairResult,
    GateGS1RReport,
    GateGS1RThresholds,
    SwitchRecoverySummary,
    assemble_gate_gs1r_report,
    audit_identifiability_and_isomatch,
    audit_phase2_em_records,
    evaluate_switch_and_j_recovery,
    load_gate_gs1r_report,
    save_gate_gs1r_report,
)
from read2iso.stage1r.capture_v2 import (  # noqa: E402
    HierarchicalCaptureCalibrator,
    HierarchicalCaptureConfig,
    TranscriptNuisanceFeatures,
    evaluate_hierarchical_cross_platform_pair,
    extract_transcript_nuisance_features,
    fit_hierarchical_calibrators,
    load_hierarchical_calibrator,
    resolve_d037_forbidden_genes,
    save_hierarchical_calibrator,
    strip_ensembl_version,
)
from read2iso.stage1r.ingest import load_compact_likelihoods_npz  # noqa: E402
from read2iso.stage1r.observation_v2 import (  # noqa: E402
    PlatformType,
    RegularizedEMConfig,
    RegularizedEMResult,
    fit_regularized_phase2_em,
)
from read2iso.stage1r.tokenizer_v2 import (  # noqa: E402
    CatalogTranscriptEntry,
    DesignIdentifiabilityReport,
    IdentifiabilityStatus,
)
from read2iso.tokenizer import TranscriptStructure  # noqa: E402

DEFAULT_CONFIG_PATH = Path("configs/m125_gate_gs1r.toml")
PROTECTED_M12_REPORT_PATH = Path("reports/m12-gate-gs1r-report.json")
FMR1_ENSEMBL_BASE = "ENSG00000102081"
_PLATFORMS: tuple[PlatformType, ...] = ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX")
_PAIR_DEFS: tuple[tuple[PlatformType, PlatformType], ...] = (("ONT_CDNA", "ONT_DRNA"), ("ONT_CDNA", "PACBIO_KINNEX"), ("ONT_DRNA", "PACBIO_KINNEX"))
_FORBIDDEN_TRAIN_CELL_LINES: frozenset[str] = frozenset({"H69", "H146", "SHP77"})
_LONGBENCH_COUNT_PREFIXES: tuple[tuple[str, PlatformType], ...] = (("ont", "ONT_CDNA"), ("dRNA", "ONT_DRNA"), ("pb", "PACBIO_KINNEX"))
_LONGBENCH_NPZ_SUFFIXES: tuple[tuple[str, PlatformType, str], ...] = (
    ("ont_cdna", "ONT_CDNA", "ONT_CDNA"),
    ("ont_drna", "ONT_DRNA", "ONT_DRNA"),
    ("pacbio_kinnex", "PACBIO_KINNEX", "PB_KINNEX"),
)
_SEQUIN_BENCHMARK_SPECS: tuple[tuple[str, PlatformType, str], ...] = (
    ("pacbio_kinnex", "PACBIO_KINNEX", "LongBench_Sequins_MIX_A_vs_MIX_B_PacBio_Kinnex"),
    ("ont_cdna", "ONT_CDNA", "LongBench_Sequins_MIX_A_vs_MIX_B_ONT_cDNA"),
    ("ont_drna", "ONT_DRNA", "LongBench_Sequins_MIX_A_vs_MIX_B_ONT_dRNA"),
)
_GSE245324_RUN_IDS: tuple[str, ...] = tuple(f"gse245324_SRR263819{idx}" for idx in range(23, 32))
_SCHUBERT_KEYS: tuple[tuple[str, int, str], ...] = tuple(
    (cond, rep, plat_tag) for cond in ("e3", "isob11") for rep in (1, 2, 3) for plat_tag in ("ont", "kinnex")
)
_RE_GTF_GENE_ID = re.compile(r'gene_id\s+"([^"]+)"')
_RE_GTF_TX_ID = re.compile(r'transcript_id\s+"([^"]+)"')


@dataclass
class _RecordRegistry:
    """Mutable registry collecting deduplicated `ReadLikelihoods` and hierarchical capture weights."""

    records_map: dict[tuple[str, str], ReadLikelihoods] = field(default_factory=dict)
    sources: dict[tuple[str, str], Path] = field(default_factory=dict)
    capture_weights: dict[tuple[str, str], np.ndarray] = field(default_factory=dict)

    def register_genes(
        self,
        gene_ids: Sequence[str],
        recs_by_gene: Mapping[str, ReadLikelihoods],
        g2t: Mapping[str, tuple[str, ...]],
        source_path: Path,
        platform: PlatformType,
        calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator],
        features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
    ) -> None:
        cal = calibrators.get(platform)
        for gene_id in gene_ids:
            rec = recs_by_gene[gene_id]
            key = (rec.gene_id, rec.sample_id)
            if key in self.records_map and self.sources[key] != source_path:
                raise ValueError(f"Conflicting duplicate key={key!r} across {self.sources[key]} and {source_path}")
            self.records_map[key] = rec
            self.sources[key] = source_path
            if cal is not None and key not in self.capture_weights:
                tx_ids = g2t[gene_id]
                self.capture_weights[key] = cal.capture_weights(
                    tx_ids, features_by_tx, gene_ids=[gene_id] * len(tx_ids), allow_level2=True
                )

    def sorted_records(self) -> tuple[ReadLikelihoods, ...]:
        return tuple(self.records_map[key] for key in sorted(self.records_map.keys()))


@dataclass(frozen=True)
class _LiveSettings:
    """Validated paths and hyperparameters for live Gate `G-S1R` execution."""

    thresholds: GateGS1RThresholds
    hcap_cfg: HierarchicalCaptureConfig
    em_cfg: RegularizedEMConfig
    manifest_path: Path
    compact_npz_dir: Path
    longbench_counts_dir: Path
    ref_fasta: Path
    gencode_gtf: Path
    xu_gtf: Path
    gse245324_gff: Path
    sequins_tsv: Path
    train_cell_lines: tuple[str, ...]
    heldout_cell_line: str
    switch_threshold: float
    pair_margin: float
    schubert_consensus_delta: float
    schubert_min_rep_delta: float
    schubert_min_reads: int
    schubert_max_reads: int
    kappa_warn: float
    kappa_unid: float
    max_genes_per_pair: int


@dataclass
class _LiveContext:
    """Shared live-evaluation state passed across Gate `G-S1R` stages."""

    settings: _LiveSettings
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator]
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures]
    registry: _RecordRegistry = field(default_factory=_RecordRegistry)
    notes: list[str] = field(default_factory=list)

    def register(
        self,
        gene_ids: Sequence[str],
        recs: Mapping[str, ReadLikelihoods],
        g2t: Mapping[str, tuple[str, ...]],
        source_path: Path,
        platform: PlatformType,
    ) -> None:
        self.registry.register_genes(gene_ids, recs, g2t, source_path, platform, self.calibrators, self.features_by_tx)

    def eval_pair(
        self,
        split_name: str,
        plat_a: PlatformType,
        plat_b: PlatformType,
        recs_a: Mapping[str, ReadLikelihoods],
        recs_b: Mapping[str, ReadLikelihoods],
        g2t_a: Mapping[str, tuple[str, ...]],
        g2t_b: Mapping[str, tuple[str, ...]],
        *,
        allow_level2: bool = True,
    ) -> CrossPlatformPairResult:
        return evaluate_hierarchical_cross_platform_pair(
            split_name, plat_a, plat_b, recs_a, recs_b, g2t_a, g2t_b, self.calibrators[plat_a], self.calibrators[plat_b],
            self.features_by_tx, allow_level2=allow_level2, em_config=self.settings.em_cfg, max_mae=self.settings.thresholds.max_cross_platform_mae,
        )


def _load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.is_file():
        raise FileNotFoundError(f"M12.5 Gate G-S1R config not found: {config_path}")
    with config_path.open("rb") as fh:
        return tomllib.load(fh)


def _build_configs(cfg: dict[str, Any]) -> tuple[GateGS1RThresholds, HierarchicalCaptureConfig, RegularizedEMConfig]:
    th = cfg.get("thresholds", {})
    thresholds = GateGS1RThresholds(
        max_cross_platform_mae=float(th.get("max_cross_platform_mae", 0.02)),
        max_em_collapses=int(th.get("max_em_collapses", 0)),
        max_monotone_violations=int(th.get("max_monotone_violations", 0)),
        max_kkt_residual=float(th.get("max_kkt_residual", 1e-10)),
        min_switch_j_recovery=float(th.get("min_switch_j_recovery", 0.90)),
        require_100pct_identifiability_flagging=bool(th.get("require_100pct_identifiability_flagging", True)),
        max_leakage_violations=int(th.get("max_leakage_violations", 0)),
    )
    hc = cfg.get("hierarchical_capture", {})
    hcap_cfg = HierarchicalCaptureConfig(
        short_hinge_nt=float(hc.get("short_hinge_nt", 700.0)),
        long_hinge_nt=float(hc.get("long_hinge_nt", 4000.0)),
        ridge_lambda=float(hc.get("ridge_lambda", 0.01)),
        eb_tau=float(hc.get("eb_tau", 0.5)),
        min_expr_prop=float(hc.get("min_expr_prop", 0.02)),
        min_gene_reads=float(hc.get("min_gene_reads", 100.0)),
        log_eps=float(hc.get("log_eps", 0.001)),
        min_weight=float(hc.get("min_weight", 0.1)),
        max_weight=float(hc.get("max_weight", 10.0)),
        max_isoforms_per_gene=int(hc.get("max_isoforms_per_gene", 25)),
        terminal_window_nt=int(hc.get("terminal_window_nt", 250)),
        polya_window_nt=int(hc.get("polya_window_nt", 20)),
        polya_min_a_fraction=float(hc.get("polya_min_a_fraction", 0.75)),
    )
    em = cfg.get("regularized_em", {})
    em_cfg = RegularizedEMConfig(
        prior_strength=float(em.get("prior_strength", 0.1)),
        damping=float(em.get("damping", 0.8)),
        min_prob=float(em.get("min_prob", 1e-8)),
        tol=float(em.get("tol", 1e-11)),
        max_iter=int(em.get("max_iter", 10_000)),
    )
    return thresholds, hcap_cfg, em_cfg


def _parse_live_settings(cfg: dict[str, Any], max_genes_per_pair: int) -> _LiveSettings:
    if max_genes_per_pair <= 0:
        raise ValueError(f"max_genes_per_pair must be > 0, got {max_genes_per_pair}")
    thresholds, hcap_cfg, em_cfg = _build_configs(cfg)
    gs = cfg.get("gate_gs1r", {})
    sw = cfg.get("switch_recovery", {})
    idc = cfg.get("identifiability", {})
    dp = cfg.get("data_paths", {})
    return _LiveSettings(
        thresholds=thresholds,
        hcap_cfg=hcap_cfg,
        em_cfg=em_cfg,
        manifest_path=Path(gs.get("manifest_path", "reports/m12-isoperturbbench-v1-manifest.json")),
        compact_npz_dir=Path(dp.get("compact_npz_dir", "data/m12_ingest/compact_npz")),
        longbench_counts_dir=Path(dp.get("longbench_counts_dir", "data/m12_ingest/processed/longbench_counts")),
        ref_fasta=Path(dp.get("ref_fasta", "data/m12_ingest/refs/gencode_v44_spikeins.fa.gz")),
        gencode_gtf=Path(dp.get("gencode_gtf", "data/m12_ingest/refs/gencode.v44.annotation.gtf.gz")),
        xu_gtf=Path(dp.get("xu_gtf", "data/m12_ingest/processed/xu2026/extracted/final_transcripts.gtf")),
        gse245324_gff=Path(dp.get("gse245324_gff", "data/gse245324/GSE245324_ONT_annotation.gff.gz")),
        sequins_tsv=Path(dp.get("sequins_tsv", "data/m12_ingest/refs/sequins/rnasequin_isoforms_2.4.tsv")),
        train_cell_lines=tuple(dp.get("train_cell_lines", ("H1975", "H211", "H2228", "H526", "HCC827"))),
        heldout_cell_line=str(dp.get("heldout_cell_line", "H69")),
        switch_threshold=float(sw.get("switch_threshold", 0.05)),
        pair_margin=float(sw.get("pair_margin", 0.05)),
        schubert_consensus_delta=float(sw.get("schubert_consensus_delta", 0.10)),
        schubert_min_rep_delta=float(sw.get("schubert_min_rep_delta", 0.05)),
        schubert_min_reads=int(sw.get("schubert_min_reads", 100)),
        schubert_max_reads=int(sw.get("schubert_max_reads", 5000)),
        kappa_warn=float(idc.get("kappa_warn_threshold", 100.0)),
        kappa_unid=float(idc.get("kappa_unidentifiable_threshold", 1e6)),
        max_genes_per_pair=max_genes_per_pair,
    )


def _calibrators_equal(orig: HierarchicalCaptureCalibrator, got: HierarchicalCaptureCalibrator) -> bool:
    return bool(
        got.platform == orig.platform
        and got.config == orig.config
        and got.feature_names == orig.feature_names
        and math.isclose(got.level1_intercept, orig.level1_intercept, rel_tol=1e-12, abs_tol=1e-12)
        and np.allclose(got.feature_mean, orig.feature_mean, rtol=1e-12, atol=1e-12)
        and np.allclose(got.feature_std, orig.feature_std, rtol=1e-12, atol=1e-12)
        and np.allclose(got.level1_coef, orig.level1_coef, rtol=1e-12, atol=1e-12)
        and dict(got.level2_log_residuals) == dict(orig.level2_log_residuals)
        and dict(got.level2_obs_counts) == dict(orig.level2_obs_counts)
        and got.excluded_gene_ids == orig.excluded_gene_ids
        and got.training_sample_ids == orig.training_sample_ids
    )


def _verify_calibrator_roundtrip(
    expected: Mapping[PlatformType, HierarchicalCaptureCalibrator],
    calibrator_path: Path,
    expected_sha256: str,
) -> dict[PlatformType, HierarchicalCaptureCalibrator]:
    file_sha256 = hashlib.sha256(calibrator_path.read_bytes()).hexdigest()
    if file_sha256 != expected_sha256:
        raise RuntimeError(f"Calibrator SHA-256 mismatch at {calibrator_path}: {file_sha256} != {expected_sha256}")
    reloaded = load_hierarchical_calibrator(calibrator_path)
    if set(reloaded.keys()) != set(expected.keys()):
        raise RuntimeError(f"Calibrator platform mismatch: {sorted(reloaded.keys())} != {sorted(expected.keys())}")
    for plat, orig in expected.items():
        if not _calibrators_equal(orig, reloaded[plat]):
            raise RuntimeError(f"Calibrator field mismatch after round-trip for platform {plat}")
    return reloaded


def _combine_identifiability_reports(reports: Sequence[DesignIdentifiabilityReport]) -> DesignIdentifiabilityReport:
    if not reports:
        raise ValueError("reports must be non-empty")
    first = reports[0]
    for rep in reports[1:]:
        if rep.gene_id != first.gene_id or rep.n_isoforms != first.n_isoforms:
            raise ValueError(f"Mismatched identifiability reports for {first.gene_id!r} vs {rep.gene_id!r}")
    statuses = {rep.status for rep in reports}
    status: IdentifiabilityStatus = (
        "UNIDENTIFIABLE"
        if "UNIDENTIFIABLE" in statuses
        else "CONDITIONALLY_IDENTIFIABLE"
        if "CONDITIONALLY_IDENTIFIABLE" in statuses
        else "IDENTIFIABLE"
    )
    worst_rep = max(reports, key=lambda r: float(r.kappa_design))
    return DesignIdentifiabilityReport(
        gene_id=first.gene_id,
        n_reads=min(rep.n_reads for rep in reports),
        n_isoforms=first.n_isoforms,
        numerical_rank=min(rep.numerical_rank for rep in reports),
        nullspace_dim=max(rep.nullspace_dim for rep in reports),
        kappa_design=max(float(rep.kappa_design) for rep in reports),
        singular_values=worst_rep.singular_values,
        collinear_pairs=tuple(sorted({pair for rep in reports for pair in rep.collinear_pairs})),
        zero_support_isoforms=tuple(sorted({idx for rep in reports for idx in rep.zero_support_isoforms})),
        status=status,
    )


def _open_text_maybe_gz(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open("r", encoding="utf-8")


def _extract_attr(attr_str: str, key: str, compiled_gtf: re.Pattern[str]) -> str | None:
    match = compiled_gtf.search(attr_str)
    if match is not None:
        return match.group(1).strip()
    for part in attr_str.split(";"):
        part = part.strip()
        if not part:
            continue
        if "=" in part and " " not in part.split("=", 1)[0]:
            k, v = part.split("=", 1)
            if k.strip() == key:
                return v.strip().strip('"').strip("'")
        else:
            pieces = part.split(None, 1)
            if len(pieces) == 2 and pieces[0].strip() == key:
                return pieces[1].strip().strip('"').strip("'")
    return None


def _merge_sorted_exons(raw_exons: list[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    if not raw_exons:
        return ()
    ordered = sorted(raw_exons)
    merged: list[tuple[int, int]] = [ordered[0]]
    for start0, end0 in ordered[1:]:
        prev_start, prev_end = merged[-1]
        if start0 <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end0))
        else:
            merged.append((start0, end0))
    return tuple(merged)


def _ingest_gtf_row(
    parts: list[str],
    gene_chromosomes: dict[str, str],
    tx_meta: dict[str, tuple[str, str, Literal["+", "-"]]],
    tx_exons: dict[str, list[tuple[int, int]]],
) -> None:
    feature = parts[2]
    if feature not in ("gene", "transcript", "exon"):
        return
    chrom = parts[0].strip()
    attrs = parts[8]
    gid = _extract_attr(attrs, "gene_id", _RE_GTF_GENE_ID)
    if gid:
        gene_chromosomes.setdefault(gid, chrom)
        gene_chromosomes.setdefault(strip_ensembl_version(gid), chrom)
    if feature != "exon":
        return
    strand_raw = parts[6].strip()
    if strand_raw not in ("+", "-"):
        return
    try:
        start0, end0 = int(parts[3]) - 1, int(parts[4])
    except ValueError:
        return
    if start0 < 0 or end0 <= start0:
        return
    tid = _extract_attr(attrs, "transcript_id", _RE_GTF_TX_ID) or _extract_attr(attrs, "Parent", _RE_GTF_TX_ID)
    if not tid:
        return
    strand: Literal["+", "-"] = "+" if strand_raw == "+" else "-"
    tx_meta.setdefault(tid, (gid if gid else tid, chrom, strand))
    tx_exons[tid].append((start0, end0))


def _parse_gtf_catalog(path: Path, catalog_name: str) -> tuple[tuple[CatalogTranscriptEntry, ...], dict[str, str]]:
    """Self-contained GTF/GFF exon parser returning `(CatalogTranscriptEntry, ...)` and `gene_id -> chrom` map."""
    if not path.is_file():
        raise FileNotFoundError(f"Annotation catalog not found for {catalog_name}: {path}")
    gene_chromosomes: dict[str, str] = {}
    tx_meta: dict[str, tuple[str, str, Literal["+", "-"]]] = {}
    tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)

    with _open_text_maybe_gz(path) as fh:
        for raw_line in fh:
            if not raw_line or raw_line[0] == "#":
                continue
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) >= 9:
                _ingest_gtf_row(parts, gene_chromosomes, tx_meta, tx_exons)

    entries = tuple(
        CatalogTranscriptEntry(
            catalog=catalog_name,
            structure=TranscriptStructure(
                transcript_id=tid,
                gene_id=tx_meta[tid][0],
                chrom=tx_meta[tid][1],
                strand=tx_meta[tid][2],
                exons=exons,
            ),
        )
        for tid in sorted(tx_exons.keys())
        if (exons := _merge_sorted_exons(tx_exons[tid]))
    )
    return entries, gene_chromosomes


def _resolve_tname_ids(tname: str, features_by_tx: Mapping[str, TranscriptNuisanceFeatures]) -> tuple[str, str] | None:
    if "|" in tname:
        tokens = tname.split("|")
        tid = tokens[0].strip()
        gid = tokens[1].strip() if len(tokens) > 1 and tokens[1].strip() else ""
    else:
        tid, gid = tname, ""
    if not gid:
        feat = features_by_tx.get(tid)
        gid = feat.gene_id if feat is not None else ""
    return (tid, gid) if (tid and gid) else None


def _load_longbench_count_matrix(
    path: Path,
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
) -> dict[str, dict[str, float]]:
    if not path.is_file():
        raise FileNotFoundError(f"LongBench count matrix not found: {path}")
    raw_by_gene: dict[str, dict[str, float]] = defaultdict(dict)
    gene_totals: dict[str, float] = defaultdict(float)

    with _open_text_maybe_gz(path) as fh:
        if not fh.readline():
            raise ValueError(f"Empty LongBench count matrix: {path}")
        for raw_line in fh:
            parts = raw_line.rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            count = float(parts[2])
            if not math.isfinite(count) or count < 0.0:
                raise ValueError(f"Invalid count {parts[2]!r} for {parts[0]!r} in {path}")
            resolved = _resolve_tname_ids(parts[0].strip(), features_by_tx)
            if resolved is None:
                continue
            tid, gid = resolved
            raw_by_gene[gid][tid] = count
            gene_totals[gid] += count

    return {gid: tx_counts for gid, tx_counts in raw_by_gene.items() if gene_totals[gid] > 0.0}


def _build_longbench_train_contexts(
    counts_dir: Path,
    train_cell_lines: Sequence[str],
    heldout_cell_line: str,
    manifest_roles: Mapping[str, SplitRole],
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
) -> tuple[
    dict[str, dict[PlatformType, dict[str, dict[str, float]]]],
    dict[str, SplitRole],
    dict[tuple[str, PlatformType], str],
]:
    if not train_cell_lines:
        raise ValueError("train_cell_lines must be non-empty")
    heldout_upper = heldout_cell_line.strip().upper()
    counts_by_context: dict[str, dict[PlatformType, dict[str, dict[str, float]]]] = {}
    sample_split_roles: dict[str, SplitRole] = dict(manifest_roles)
    sample_id_map: dict[tuple[str, PlatformType], str] = {}

    for raw_cl in train_cell_lines:
        cl = raw_cl.strip()
        cl_upper = cl.upper()
        if cl_upper == heldout_upper or cl_upper in _FORBIDDEN_TRAIN_CELL_LINES or "SCHUBERT" in cl_upper:
            raise ValueError(f"Split-leakage guard: forbidden cell line {cl!r} in train_cell_lines")
        cl_lower = cl.lower()
        base_sid = f"longbench_{cl_lower}_ont_cdna"
        if manifest_roles.get(base_sid) != "train":
            raise ValueError(f"Manifest entry {base_sid!r} missing or non-train: {manifest_roles.get(base_sid)!r}")

        context_id = f"longbench_{cl_lower}"
        sample_split_roles[context_id] = "train"
        plat_counts: dict[PlatformType, dict[str, dict[str, float]]] = {}
        for prefix, platform in _LONGBENCH_COUNT_PREFIXES:
            exact_sid = f"longbench_{cl_lower}_{platform.lower()}"
            if exact_sid in manifest_roles:
                if manifest_roles[exact_sid] != "train":
                    raise ValueError(f"Manifest entry {exact_sid!r} has non-train role {manifest_roles[exact_sid]!r}")
                sample_id_map[(context_id, platform)] = exact_sid
            else:
                sample_id_map[(context_id, platform)] = base_sid
            plat_counts[platform] = _load_longbench_count_matrix(
                counts_dir / f"{prefix}_bulk_{cl}_matrix.tsv.gz", features_by_tx
            )
        counts_by_context[context_id] = plat_counts
    return counts_by_context, sample_split_roles, sample_id_map


def _load_sequins_truth(sequins_tsv: Path) -> dict[str, tuple[float, float]]:
    if not sequins_tsv.is_file():
        raise FileNotFoundError(f"Sequins isoform ground-truth TSV not found: {sequins_tsv}")
    truth: dict[str, tuple[float, float]] = {}
    with sequins_tsv.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            name = (row.get("NAME") or "").strip()
            if name:
                truth[name] = (float(row["MIX_A"]), float(row["MIX_B"]))
    if not truth:
        raise ValueError(f"No Sequins isoform rows parsed from {sequins_tsv}")
    return truth


def _load_npz_as_gene_map(npz_path: Path) -> tuple[dict[str, ReadLikelihoods], dict[str, tuple[str, ...]], str]:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Compact likelihoods archive not found: {npz_path}")
    records, g2t, _ = load_compact_likelihoods_npz(npz_path)
    by_gene: dict[str, ReadLikelihoods] = {}
    for rec in records:
        if rec.gene_id in by_gene:
            raise ValueError(f"Duplicate gene_id {rec.gene_id!r} inside {npz_path}")
        by_gene[rec.gene_id] = rec
    return by_gene, g2t, records[0].sample_id


def _select_shared_pair_genes(
    recs_a: Mapping[str, ReadLikelihoods],
    recs_b: Mapping[str, ReadLikelihoods],
    g2t_a: Mapping[str, tuple[str, ...]],
    g2t_b: Mapping[str, tuple[str, ...]],
    *,
    max_genes: int,
    min_reads: int,
    max_reads: int,
) -> list[str]:
    primary: list[tuple[int, str]] = []
    fallback: list[tuple[int, str]] = []
    for gene_id in sorted(set(recs_a.keys()) & set(recs_b.keys())):
        ra, rb = recs_a[gene_id], recs_b[gene_id]
        if ra.n_isoforms < 2 or rb.n_isoforms != ra.n_isoforms or g2t_a.get(gene_id) != g2t_b.get(gene_id):
            continue
        min_r, max_r = min(ra.n_reads, rb.n_reads), max(ra.n_reads, rb.n_reads)
        if min_reads <= min_r and max_r <= max_reads:
            primary.append((min_r, gene_id))
        elif min_r >= 2 and max_r <= max_reads:
            fallback.append((min_r, gene_id))
    chosen = primary if primary else fallback
    chosen.sort(key=lambda item: (-item[0], item[1]))
    return [gene_id for _, gene_id in chosen[:max_genes]]


def _select_sample_audit_genes(
    recs: Mapping[str, ReadLikelihoods],
    *,
    max_genes: int,
    min_reads: int,
    max_reads: int,
) -> list[str]:
    primary = sorted(
        ((r.n_reads, g) for g, r in recs.items() if r.n_isoforms >= 2 and min_reads <= r.n_reads <= max_reads),
        key=lambda item: (-item[0], item[1]),
    )
    if len(primary) >= max_genes:
        return [g for _, g in primary[:max_genes]]
    selected = [g for _, g in primary]
    fallback = sorted(
        ((r.n_reads, g) for g, r in recs.items() if r.n_isoforms >= 2 and 2 <= r.n_reads < min_reads),
        key=lambda item: (-item[0], item[1]),
    )
    return selected + [g for _, g in fallback[: max(0, max_genes - len(selected))]]


def _extract_fmr1_reads(recs_by_gene: Mapping[str, ReadLikelihoods]) -> int:
    return sum(int(rec.n_reads) for gid, rec in recs_by_gene.items() if strip_ensembl_version(gid) == FMR1_ENSEMBL_BASE)


def _discover_schubert_consensus_switches(
    eligible_genes: Sequence[str],
    schubert_recs: Mapping[tuple[str, int, str], Mapping[str, ReadLikelihoods]],
    schubert_g2t: Mapping[tuple[str, int, str], Mapping[str, tuple[str, ...]]],
    disc_plat_tag: str,
    disc_platform: PlatformType,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator],
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
    em_cfg: RegularizedEMConfig,
    em_cache: dict[tuple[str, str], RegularizedEMResult],
    *,
    min_rep_delta: float,
    consensus_delta: float,
) -> dict[str, np.ndarray]:
    """Exact rep1 -> rep2 -> rep3 short-circuit discovery of 3/3 sign-concordant switches."""
    cal = calibrators.get(disc_platform)

    def _get_pi(cond: str, rep: int, gene_id: str) -> np.ndarray:
        rec = schubert_recs[(cond, rep, disc_plat_tag)][gene_id]
        key = (rec.gene_id, rec.sample_id)
        cached = em_cache.get(key)
        if cached is None:
            tx_ids = schubert_g2t[(cond, rep, disc_plat_tag)][gene_id]
            weights = (
                cal.capture_weights(tx_ids, features_by_tx, gene_ids=[gene_id] * len(tx_ids), allow_level2=True)
                if cal is not None
                else None
            )
            cached = fit_regularized_phase2_em(rec, config=em_cfg, capture_weights=weights)
            em_cache[key] = cached
        return cached.pi

    gt_delta_by_gene: dict[str, np.ndarray] = {}
    for gene_id in eligible_genes:
        d1 = _get_pi("isob11", 1, gene_id) - _get_pi("e3", 1, gene_id)
        if float(np.max(np.abs(d1))) < min_rep_delta:
            continue
        d2 = _get_pi("isob11", 2, gene_id) - _get_pi("e3", 2, gene_id)
        pos12 = (d1 >= min_rep_delta) & (d2 >= min_rep_delta)
        neg12 = (d1 <= -min_rep_delta) & (d2 <= -min_rep_delta)
        if not bool(np.any(pos12 | neg12)):
            continue
        d3 = _get_pi("isob11", 3, gene_id) - _get_pi("e3", 3, gene_id)
        concordant = (pos12 & (d3 >= min_rep_delta)) | (neg12 & (d3 <= -min_rep_delta))
        if not bool(np.any(concordant)):
            continue
        mean_delta = (d1 + d2 + d3) / 3.0
        if bool(np.any(np.abs(mean_delta[concordant]) >= consensus_delta)):
            gt_delta_by_gene[gene_id] = mean_delta
    return gt_delta_by_gene


# ---------------------------------------------------------------------------
# Synthetic smoke mode helpers
# ---------------------------------------------------------------------------


def _synthetic_level1_log_eff(
    platform: PlatformType,
    feat: TranscriptNuisanceFeatures,
    cfg: HierarchicalCaptureConfig,
) -> float:
    log_len = math.log(float(feat.length))
    vec = np.array(
        [
            log_len - math.log(2000.0),
            max(0.0, math.log(cfg.short_hinge_nt) - log_len),
            max(0.0, log_len - math.log(cfg.long_hinge_nt)),
            feat.gc - 0.50,
            feat.gc5 - feat.gc3,
            feat.internal_polya_density - 0.05,
        ],
        dtype=np.float64,
    )
    betas: dict[PlatformType, np.ndarray] = {
        "PACBIO_KINNEX": np.array([0.35, -1.60, 0.25, 0.60, 0.40, 0.50], dtype=np.float64),
        "ONT_CDNA": np.array([-0.30, 0.90, -0.75, -0.80, -0.50, -1.20], dtype=np.float64),
        "ONT_DRNA": np.array([-0.05, 0.70, 0.50, 0.20, 0.10, 0.70], dtype=np.float64),
    }
    beta = betas.get(platform, np.zeros(6, dtype=np.float64))
    return float(np.dot(beta, vec))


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
    return (
        CatalogTranscriptEntry(
            "GENCODE",
            TranscriptStructure("ENST00000519716.5", "ENSG00000130477", "chr19", "+", ((1000, 1200), (2000, 2150), (3000, 3400))),
        ),
        CatalogTranscriptEntry(
            "RefSeq",
            TranscriptStructure("NM_001080421.3", "UNC13A", "19", "+", ((1020, 1200), (2000, 2150), (3000, 3380))),
        ),
        CatalogTranscriptEntry(
            "CHESS",
            TranscriptStructure("CHS.26512.1", "CHS.26512", "CHR19", "+", ((995, 1200), (2000, 2150), (3000, 3440))),
        ),
        CatalogTranscriptEntry(
            "NOVEL",
            TranscriptStructure("NOVEL_SMOKE_001", "ENSG00000130477", "chr19", "+", ((1000, 1200), (3000, 3400))),
        ),
    )


def _build_smoke_features(
    rng: np.random.Generator,
    n_train_genes: int,
    n_unseen_genes: int,
) -> tuple[
    dict[str, TranscriptNuisanceFeatures],
    dict[str, tuple[str, ...]],
    dict[str, str],
    dict[tuple[PlatformType, str], float],
    list[str],
    tuple[tuple[str, str], ...],
    list[str],
]:
    features_by_tx: dict[str, TranscriptNuisanceFeatures] = {}
    gene_to_txs: dict[str, tuple[str, ...]] = {}
    gene_chromosomes: dict[str, str] = {}
    true_u: dict[tuple[PlatformType, str], float] = {}

    def _add_gene(gene_id: str, chrom: str, *, include_level2: bool) -> None:
        lengths = (int(rng.uniform(420, 680)), int(rng.uniform(1500, 2800)), int(rng.uniform(4300, 7200)))
        tids: list[str] = []
        for idx, length in enumerate(lengths):
            tid = f"{gene_id}_T{idx}"
            gc = float(rng.uniform(0.32, 0.68))
            features_by_tx[tid] = TranscriptNuisanceFeatures(
                transcript_id=tid,
                gene_id=gene_id,
                length=length,
                gc=gc,
                gc5=float(np.clip(gc + rng.uniform(-0.08, 0.08), 0.15, 0.85)),
                gc3=float(np.clip(gc + rng.uniform(-0.08, 0.08), 0.15, 0.85)),
                internal_polya_density=float(rng.uniform(0.0, 0.25)),
                chromosome=chrom,
            )
            tids.append(tid)
            raw_u = rng.normal(0.0, 0.28, size=len(_PLATFORMS)) if include_level2 else np.zeros(len(_PLATFORMS))
            raw_u = raw_u - float(np.mean(raw_u))
            for plat, val in zip(_PLATFORMS, raw_u, strict=True):
                true_u[(plat, tid)] = float(val)
        gene_to_txs[gene_id] = tuple(tids)
        gene_chromosomes[gene_id] = chrom

    train_gene_ids = [f"SMOKE_TR_{i:03d}" for i in range(n_train_genes)]
    for idx, gid in enumerate(train_gene_ids):
        _add_gene(gid, ("chr1", "chr2", "chr19")[idx % 3], include_level2=True)
    d037_specs = (
        ("SMOKE_LOCKED_CHR8", "chr8"),
        ("SMOKE_LOCKED_CHR9", "chr9"),
        ("SMOKE_LOCKED_CHR18", "chr18"),
        ("ENSG00000009307.16", "chr1"),
    )
    for gid, chrom in d037_specs:
        _add_gene(gid, chrom, include_level2=True)
    unseen_gene_ids = [f"SMOKE_UNSEEN_{i:03d}" for i in range(n_unseen_genes)]
    for gid in unseen_gene_ids:
        _add_gene(gid, "chr3", include_level2=False)
    return features_by_tx, gene_to_txs, gene_chromosomes, true_u, train_gene_ids, d037_specs, unseen_gene_ids


def _simulate_smoke_train_counts(
    rng: np.random.Generator,
    hcap_cfg: HierarchicalCaptureConfig,
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
    gene_to_txs: Mapping[str, tuple[str, ...]],
    true_u: Mapping[tuple[PlatformType, str], float],
    train_pool_genes: Sequence[str],
    n_train_contexts: int,
) -> tuple[dict[str, dict[PlatformType, dict[str, dict[str, float]]]], dict[str, SplitRole]]:
    counts_by_context: dict[str, dict[PlatformType, dict[str, dict[str, float]]]] = {}
    sample_split_roles: dict[str, SplitRole] = {
        "SMOKE_VAL_CTX": "val",
        "SMOKE_TEST_CTX": "test",
        "SMOKE_CONF_CTX": "confirmation_locked",
    }
    for c_idx in range(n_train_contexts):
        ctx = f"SMOKE_TRAIN_CTX_{c_idx}"
        sample_split_roles[ctx] = "train"
        counts_by_context[ctx] = {plat: {} for plat in _PLATFORMS}
        for gid in train_pool_genes:
            tids = gene_to_txs[gid]
            true_pi = rng.dirichlet(np.array([2.5, 2.5, 2.5]))
            for plat in _PLATFORMS:
                true_w = np.array(
                    [math.exp(_synthetic_level1_log_eff(plat, features_by_tx[t], hcap_cfg) + true_u[(plat, t)]) for t in tids],
                    dtype=np.float64,
                )
                obs_p = (true_pi * true_w) / float(np.sum(true_pi * true_w))
                draws = rng.multinomial(3000, obs_p).astype(np.float64)
                counts_by_context[ctx][plat][gid] = {t: float(v) for t, v in zip(tids, draws, strict=True)}
    return counts_by_context, sample_split_roles


def _audit_smoke_calibrators(
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator],
    tx_to_gene: Mapping[str, str],
    d037_forbidden: frozenset[str],
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
    gene_to_txs: Mapping[str, tuple[str, ...]],
    unseen_gene_ids: Sequence[str],
    d037_specs: Sequence[tuple[str, str]],
    output_calibrator: Path | None,
) -> tuple[list[str], str, str]:
    d037_eb_violations: list[str] = []
    unseen_tids = [t for gid in unseen_gene_ids for t in gene_to_txs[gid]]
    locked_tids = [t for gid, _ in d037_specs for t in gene_to_txs[gid]]
    locked_gids = [gid for gid, _ in d037_specs for _ in gene_to_txs[gid]]

    for plat, cal in calibrators.items():
        d037_eb_violations.extend(f"{plat}:{tid}" for tid in cal.audit_no_forbidden_genes(tx_to_gene, d037_forbidden))
        if not np.allclose(
            cal.capture_weights(unseen_tids, features_by_tx, allow_level2=True),
            cal.capture_weights(unseen_tids, features_by_tx, allow_level2=False),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise RuntimeError(f"Unseen transcript Level-1 fallback mismatch on {plat}")
        if not np.allclose(
            cal.capture_weights(locked_tids, features_by_tx, gene_ids=locked_gids, allow_level2=True),
            cal.capture_weights(locked_tids, features_by_tx, gene_ids=locked_gids, allow_level2=False),
            rtol=1e-12,
            atol=1e-12,
        ):
            raise RuntimeError(f"D037 locked gene Level-1 fallback mismatch on {plat}")

    if output_calibrator is not None:
        cal_sha256 = save_hierarchical_calibrator(output_calibrator, calibrators)
        _verify_calibrator_roundtrip(calibrators, output_calibrator, cal_sha256)
        return d037_eb_violations, str(output_calibrator), cal_sha256
    with tempfile.TemporaryDirectory(prefix="m125_smoke_cal_") as tmpdir:
        tmp_path = Path(tmpdir) / "smoke_calibrator.json"
        cal_sha256 = save_hierarchical_calibrator(tmp_path, calibrators)
        _verify_calibrator_roundtrip(calibrators, tmp_path, cal_sha256)
        return d037_eb_violations, "<temporary-roundtrip>", cal_sha256


def _evaluate_smoke_cross_platform(
    rng: np.random.Generator,
    hcap_cfg: HierarchicalCaptureConfig,
    em_cfg: RegularizedEMConfig,
    thresholds: GateGS1RThresholds,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator],
    features_by_tx: Mapping[str, TranscriptNuisanceFeatures],
    gene_to_txs: Mapping[str, tuple[str, ...]],
    true_u: Mapping[tuple[PlatformType, str], float],
    eval_gene_ids: Sequence[str],
    reads_per_eval_gene: int,
) -> tuple[list[CrossPlatformPairResult], list[str], list[ReadLikelihoods], dict[tuple[str, str], np.ndarray]]:
    recs_by_plat: dict[PlatformType, dict[str, ReadLikelihoods]] = {p: {} for p in _PLATFORMS}
    g2t_by_plat: dict[PlatformType, dict[str, tuple[str, ...]]] = {p: {} for p in _PLATFORMS}
    all_em_records: list[ReadLikelihoods] = []
    capture_weights_by_key: dict[tuple[str, str], np.ndarray] = {}

    for gid in eval_gene_ids:
        tids = gene_to_txs[gid]
        true_pi = rng.dirichlet(np.array([2.5, 2.5, 2.5]))
        for plat in _PLATFORMS:
            true_w = np.array(
                [math.exp(_synthetic_level1_log_eff(plat, features_by_tx[t], hcap_cfg) + true_u[(plat, t)]) for t in tids],
                dtype=np.float64,
            )
            obs_theta = (true_pi * true_w) / float(np.sum(true_pi * true_w))
            sample_id = f"SMOKE_HELDOUT_{plat}"
            rec = _simulate_gene_likelihoods(rng, gid, sample_id, obs_theta, reads_per_eval_gene)
            recs_by_plat[plat][gid], g2t_by_plat[plat][gid] = rec, tids
            all_em_records.append(rec)
            capture_weights_by_key[(gid, sample_id)] = calibrators[plat].capture_weights(
                tids, features_by_tx, gene_ids=[gid] * len(tids), allow_level2=True
            )

    results: list[CrossPlatformPairResult] = []
    ablation_notes: list[str] = []
    for plat_a, plat_b in _PAIR_DEFS:
        ra, rb, ga, gb = recs_by_plat[plat_a], recs_by_plat[plat_b], g2t_by_plat[plat_a], g2t_by_plat[plat_b]
        ca, cb, max_mae = calibrators[plat_a], calibrators[plat_b], thresholds.max_cross_platform_mae
        pair_res = evaluate_hierarchical_cross_platform_pair(
            f"synthetic_heldout_{plat_a}_vs_{plat_b}",
            plat_a, plat_b, ra, rb, ga, gb, ca, cb, features_by_tx,
            allow_level2=True, em_config=em_cfg, max_mae=max_mae,
        )
        l1_res = evaluate_hierarchical_cross_platform_pair(
            f"synthetic_heldout_level1_{plat_a}_vs_{plat_b}",
            plat_a, plat_b, ra, rb, ga, gb, ca, cb, features_by_tx,
            allow_level2=False, em_config=em_cfg, max_mae=max_mae,
        )
        results.append(pair_res)
        ablation_notes.append(
            f"smoke_ablation[{plat_a}_vs_{plat_b}]: raw_mae={pair_res.raw_mae:.5f}, "
            f"level1_mae={l1_res.calibrated_mae:.5f}, hierarchical_mae={pair_res.calibrated_mae:.5f}"
        )
    return results, ablation_notes, all_em_records, capture_weights_by_key


def _build_smoke_switch_controls(
    rng: np.random.Generator,
    em_cfg: RegularizedEMConfig,
    n_switch_controls: int,
    n_unidentifiable_controls: int,
    reads_per_switch_gene: int,
) -> tuple[
    list[ReadLikelihoods],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, tuple[tuple[str, str], tuple[str, str]]],
]:
    records: list[ReadLikelihoods] = []
    cond_a_pi: dict[str, np.ndarray] = {}
    cond_b_pi: dict[str, np.ndarray] = {}
    gt_delta_pi: dict[str, np.ndarray] = {}
    key_pairs: dict[str, tuple[tuple[str, str], tuple[str, str]]] = {}

    for s_idx in range(n_switch_controls):
        gene_id = f"SMOKE_SW_IDENT_{s_idx:03d}"
        pi_a_true = np.array([0.70, 0.20, 0.10], dtype=np.float64)
        pi_b_true = np.array([0.15, 0.65, 0.20], dtype=np.float64)
        if s_idx % 2 == 1:
            pi_a_true, pi_b_true = pi_b_true, pi_a_true
        rec_a = _simulate_gene_likelihoods(rng, gene_id, "SMOKE_CTRL_A", pi_a_true, reads_per_switch_gene)
        rec_b = _simulate_gene_likelihoods(rng, gene_id, "SMOKE_CTRL_B", pi_b_true, reads_per_switch_gene)
        cond_a_pi[gene_id] = fit_regularized_phase2_em(rec_a, config=em_cfg).pi
        cond_b_pi[gene_id] = fit_regularized_phase2_em(rec_b, config=em_cfg).pi
        gt_delta_pi[gene_id] = pi_b_true - pi_a_true
        records.extend((rec_a, rec_b))
        key_pairs[gene_id] = ((gene_id, "SMOKE_CTRL_A"), (gene_id, "SMOKE_CTRL_B"))

    dense_unid = np.tile(np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64), (40, 1))
    for u_idx in range(n_unidentifiable_controls):
        gene_id = f"SMOKE_SW_UNIDENT_{u_idx:03d}"
        rec_a = ReadLikelihoods(gene_id=gene_id, sample_id="SMOKE_UNIDENT_A", time=0.0, replicate=0, a=sparse.csr_array(dense_unid))
        rec_b = ReadLikelihoods(gene_id=gene_id, sample_id="SMOKE_UNIDENT_B", time=0.0, replicate=0, a=sparse.csr_array(dense_unid))
        cond_a_pi[gene_id] = np.array([0.34, 0.33, 0.33], dtype=np.float64)
        cond_b_pi[gene_id] = np.array([0.33, 0.34, 0.33], dtype=np.float64)
        gt_delta_pi[gene_id] = np.array([0.40, -0.40, 0.0], dtype=np.float64)
        records.extend((rec_a, rec_b))
        key_pairs[gene_id] = ((gene_id, "SMOKE_UNIDENT_A"), (gene_id, "SMOKE_UNIDENT_B"))
    return records, cond_a_pi, cond_b_pi, gt_delta_pi, key_pairs


def run_synthetic_smoke(
    cfg: dict[str, Any],
    *,
    output_calibrator: Path | None = None,
) -> tuple[GateGS1RReport, str, str]:
    """Execute deterministic end-to-end synthetic M12.5 Gate `G-S1R` smoke evaluation."""
    thresholds, hcap_cfg, em_cfg = _build_configs(cfg)
    seed = int(cfg.get("gate_gs1r", {}).get("seed", 20261204))
    smoke_cfg = cfg.get("synthetic_smoke", {})
    sw_cfg = cfg.get("switch_recovery", {})
    id_cfg = cfg.get("identifiability", {})
    rng = np.random.default_rng(seed)

    features_by_tx, gene_to_txs, gene_chroms, true_u, train_gids, d037_specs, unseen_gids = _build_smoke_features(
        rng, int(smoke_cfg.get("n_train_genes", 40)), int(smoke_cfg.get("n_unseen_genes", 6))
    )
    d037_forbidden = resolve_d037_forbidden_genes(("chr8", "chr9", "chr18"), ("ENSG00000009307.16",), gene_chroms)
    counts_by_ctx, split_roles = _simulate_smoke_train_counts(
        rng, hcap_cfg, features_by_tx, gene_to_txs, true_u, train_gids + [g for g, _ in d037_specs], int(smoke_cfg.get("n_train_contexts", 5))
    )
    calibrators = fit_hierarchical_calibrators(
        counts_by_ctx, sample_split_roles=split_roles, features_by_transcript=features_by_tx, forbidden_gene_ids=d037_forbidden, config=hcap_cfg
    )
    tx_to_gene = {tid: feat.gene_id for tid, feat in features_by_tx.items()}
    d037_violations, cal_path_label, cal_sha256 = _audit_smoke_calibrators(
        calibrators, tx_to_gene, d037_forbidden, features_by_tx, gene_to_txs, unseen_gids, d037_specs, output_calibrator
    )

    n_eval = int(smoke_cfg.get("n_eval_genes", 24))
    cp_results, ablation_notes, cp_records, cap_weights = _evaluate_smoke_cross_platform(
        rng, hcap_cfg, em_cfg, thresholds, calibrators, features_by_tx, gene_to_txs, true_u,
        train_gids[: min(n_eval, len(train_gids))] + unseen_gids, int(smoke_cfg.get("reads_per_eval_gene", 2500)),
    )
    sw_records, cond_a_pi, cond_b_pi, gt_delta_pi, key_pairs = _build_smoke_switch_controls(
        rng,
        em_cfg,
        int(smoke_cfg.get("n_switch_controls", 24)),
        int(smoke_cfg.get("n_unidentifiable_controls", 4)),
        int(smoke_cfg.get("reads_per_switch_gene", 1200)),
    )
    all_records = cp_records + sw_records
    em_audit, _ = audit_phase2_em_records(
        all_records, capture_weights_by_key=cap_weights, em_config=em_cfg, max_kkt_residual=thresholds.max_kkt_residual
    )
    ident_audit, ident_reports, _ = audit_identifiability_and_isomatch(
        all_records, _build_synthetic_catalog_entries(),
        kappa_warn_threshold=float(id_cfg.get("kappa_warn_threshold", 100.0)),
        kappa_unidentifiable_threshold=float(id_cfg.get("kappa_unidentifiable_threshold", 1e6)),
    )
    ident_by_gene = {
        gid: _combine_identifiability_reports((ident_reports[ka], ident_reports[kb]))
        for gid, (ka, kb) in key_pairs.items()
    }
    switch_summary = evaluate_switch_and_j_recovery(
        "synthetic_hierarchical_switch_smoke",
        cond_a_pi,
        cond_b_pi,
        gt_delta_pi,
        ident_by_gene,
        switch_threshold=float(sw_cfg.get("switch_threshold", 0.05)),
        pair_margin=float(sw_cfg.get("pair_margin", 0.05)),
        min_recovery=thresholds.min_switch_j_recovery,
    )
    notes = (
        "synthetic_smoke=true", f"seed={seed}", f"d037_eb_violations={len(d037_violations)}",
        f"unseen_level1_fallback_verified=true (n_unseen_genes={len(unseen_gids)})", f"calibrator_roundtrip_sha256={cal_sha256}", *ablation_notes,
    )
    report = assemble_gate_gs1r_report(
        cp_results, em_audit, (switch_summary,), ident_audit, leakage_violations=len(d037_violations), thresholds=thresholds, notes=notes
    )
    return report, cal_path_label, cal_sha256


# ---------------------------------------------------------------------------
# Live mode helpers
# ---------------------------------------------------------------------------


def _evaluate_live_h69_pairs(
    ctx: _LiveContext,
) -> tuple[
    list[CrossPlatformPairResult],
    dict[PlatformType, dict[str, ReadLikelihoods]],
    dict[PlatformType, dict[str, tuple[str, ...]]],
    dict[PlatformType, Path],
    dict[PlatformType, str],
    dict[str, tuple[PlatformType, PlatformType, list[str]]],
]:
    st = ctx.settings
    heldout_lower = st.heldout_cell_line.lower()
    h69_recs: dict[PlatformType, dict[str, ReadLikelihoods]] = {}
    h69_g2t: dict[PlatformType, dict[str, tuple[str, ...]]] = {}
    h69_paths: dict[PlatformType, Path] = {}
    h69_sids: dict[PlatformType, str] = {}
    for file_suffix, plat, _ in _LONGBENCH_NPZ_SUFFIXES:
        npz_path = st.compact_npz_dir / f"longbench_{heldout_lower}_{file_suffix}.a_srk.npz"
        h69_recs[plat], h69_g2t[plat], h69_sids[plat] = _load_npz_as_gene_map(npz_path)
        h69_paths[plat] = npz_path

    pair_specs: tuple[tuple[PlatformType, PlatformType, str], ...] = (
        ("ONT_CDNA", "ONT_DRNA", f"longbench_{heldout_lower}_heldout_ONT_CDNA_vs_ONT_DRNA"),
        ("ONT_CDNA", "PACBIO_KINNEX", f"longbench_{heldout_lower}_heldout_ONT_CDNA_vs_PB_KINNEX"),
        ("ONT_DRNA", "PACBIO_KINNEX", f"longbench_{heldout_lower}_heldout_ONT_DRNA_vs_PB_KINNEX"),
    )
    results: list[CrossPlatformPairResult] = []
    pair_genes: dict[str, tuple[PlatformType, PlatformType, list[str]]] = {}

    for plat_a, plat_b, split_name in pair_specs:
        sel = _select_shared_pair_genes(
            h69_recs[plat_a], h69_recs[plat_b], h69_g2t[plat_a], h69_g2t[plat_b],
            max_genes=st.max_genes_per_pair, min_reads=st.schubert_min_reads, max_reads=st.schubert_max_reads,
        )
        pair_genes[split_name] = (plat_a, plat_b, sel)
        ctx.register(sel, h69_recs[plat_a], h69_g2t[plat_a], h69_paths[plat_a], plat_a)
        ctx.register(sel, h69_recs[plat_b], h69_g2t[plat_b], h69_paths[plat_b], plat_b)
        sub_a, sub_b = {g: h69_recs[plat_a][g] for g in sel}, {g: h69_recs[plat_b][g] for g in sel}
        g2t_a, g2t_b = {g: h69_g2t[plat_a][g] for g in sel}, {g: h69_g2t[plat_b][g] for g in sel}
        hier_res = ctx.eval_pair(split_name, plat_a, plat_b, sub_a, sub_b, g2t_a, g2t_b, allow_level2=True)
        l1_res = ctx.eval_pair(f"{split_name}_level1_only", plat_a, plat_b, sub_a, sub_b, g2t_a, g2t_b, allow_level2=False)
        results.append(hier_res)
        ctx.notes.append(
            f"H69_level1_ablation[{split_name}]: n_genes={hier_res.n_genes}, "
            f"raw_mae={hier_res.raw_mae:.5f}, level1_only_mae={l1_res.calibrated_mae:.5f}, "
            f"hierarchical_mae={hier_res.calibrated_mae:.5f}, hierarchical_r={hier_res.calibrated_pearson_r:.5f}"
        )
    return results, h69_recs, h69_g2t, h69_paths, h69_sids, pair_genes


def _evaluate_live_schubert_ood_and_c3(
    ctx: _LiveContext,
) -> tuple[list[CrossPlatformPairResult], dict[tuple[str, int, str], str], dict[str, np.ndarray], dict[str, np.ndarray], int]:
    st = ctx.settings
    sch_recs: dict[tuple[str, int, str], dict[str, ReadLikelihoods]] = {}
    sch_g2t: dict[tuple[str, int, str], dict[str, tuple[str, ...]]] = {}
    sch_paths: dict[tuple[str, int, str], Path] = {}
    sch_sids: dict[tuple[str, int, str], str] = {}
    fmr1_reads: dict[tuple[str, str], list[int]] = {("e3", "kinnex"): [], ("isob11", "kinnex"): [], ("e3", "ont"): [], ("isob11", "ont"): []}

    for cond, rep, plat_tag in _SCHUBERT_KEYS:
        npz_path = st.compact_npz_dir / f"schubert_{cond}_rep{rep}_{plat_tag}.a_srk.npz"
        recs_map, g2t_map, sid = _load_npz_as_gene_map(npz_path)
        sch_recs[(cond, rep, plat_tag)], sch_g2t[(cond, rep, plat_tag)] = recs_map, g2t_map
        sch_paths[(cond, rep, plat_tag)], sch_sids[(cond, rep, plat_tag)] = npz_path, sid
        fmr1_reads[(cond, plat_tag)].append(_extract_fmr1_reads(recs_map))

    ctx.notes.append(
        f"Schubert FMR1 ({FMR1_ENSEMBL_BASE}) CRISPR rescue across 3 biological replicates: "
        f"PacBio Kinnex E3={fmr1_reads[('e3', 'kinnex')]} vs IsoB11={fmr1_reads[('isob11', 'kinnex')]} reads; "
        f"ONT cDNA E3={fmr1_reads[('e3', 'ont')]} vs IsoB11={fmr1_reads[('isob11', 'ont')]} reads."
    )

    ood_results: list[CrossPlatformPairResult] = []
    for cond in ("e3", "isob11"):
        for rep in (1, 2, 3):
            recs_ont, recs_pb = sch_recs[(cond, rep, "ont")], sch_recs[(cond, rep, "kinnex")]
            g2t_ont, g2t_pb = sch_g2t[(cond, rep, "ont")], sch_g2t[(cond, rep, "kinnex")]
            sel = _select_shared_pair_genes(
                recs_ont, recs_pb, g2t_ont, g2t_pb, max_genes=st.max_genes_per_pair, min_reads=st.schubert_min_reads, max_reads=st.schubert_max_reads
            )
            ctx.register(sel, recs_ont, g2t_ont, sch_paths[(cond, rep, "ont")], "ONT_CDNA")
            ctx.register(sel, recs_pb, g2t_pb, sch_paths[(cond, rep, "kinnex")], "PACBIO_KINNEX")
            ood_results.append(
                ctx.eval_pair(
                    f"schubert_{cond}_rep{rep}_ood_ONT_CDNA_vs_PB_KINNEX",
                    "ONT_CDNA",
                    "PACBIO_KINNEX",
                    {g: recs_ont[g] for g in sel},
                    {g: recs_pb[g] for g in sel},
                    {g: g2t_ont[g] for g in sel},
                    {g: g2t_pb[g] for g in sel},
                )
            )

    common_genes = set.intersection(*(set(sch_recs[k].keys()) for k in _SCHUBERT_KEYS))
    eligible_c3 = [
        gid
        for gid in sorted(common_genes)
        if len(sch_g2t[("e3", 1, "ont")][gid]) >= 2
        and all(sch_g2t[k][gid] == sch_g2t[("e3", 1, "ont")][gid] for k in _SCHUBERT_KEYS)
        and all(st.schubert_min_reads <= sch_recs[k][gid].n_reads <= st.schubert_max_reads for k in _SCHUBERT_KEYS)
    ]
    em_cache: dict[tuple[str, str], RegularizedEMResult] = {}
    ont_gt = _discover_schubert_consensus_switches(
        eligible_c3, sch_recs, sch_g2t, "ont", "ONT_CDNA", ctx.calibrators, ctx.features_by_tx, st.em_cfg, em_cache,
        min_rep_delta=st.schubert_min_rep_delta, consensus_delta=st.schubert_consensus_delta,
    )
    pb_gt = _discover_schubert_consensus_switches(
        eligible_c3, sch_recs, sch_g2t, "kinnex", "PACBIO_KINNEX", ctx.calibrators, ctx.features_by_tx, st.em_cfg, em_cache,
        min_rep_delta=st.schubert_min_rep_delta, consensus_delta=st.schubert_consensus_delta,
    )
    c3_genes = sorted(set(ont_gt.keys()) | set(pb_gt.keys()))
    for cond, rep, plat_tag in _SCHUBERT_KEYS:
        plat: PlatformType = "ONT_CDNA" if plat_tag == "ont" else "PACBIO_KINNEX"
        ctx.register(c3_genes, sch_recs[(cond, rep, plat_tag)], sch_g2t[(cond, rep, plat_tag)], sch_paths[(cond, rep, plat_tag)], plat)
    return ood_results, sch_sids, ont_gt, pb_gt, len(eligible_c3)


def _register_live_h1975_and_sequins(
    ctx: _LiveContext,
    h69_recs: Mapping[PlatformType, Mapping[str, ReadLikelihoods]],
    h69_g2t: Mapping[PlatformType, Mapping[str, tuple[str, ...]]],
    h69_paths: Mapping[PlatformType, Path],
) -> tuple[dict[PlatformType, str], dict[PlatformType, dict[str, np.ndarray]]]:
    st = ctx.settings
    sequins_truth = _load_sequins_truth(st.sequins_tsv)
    h1975_sids: dict[PlatformType, str] = {}
    sequin_gt: dict[PlatformType, dict[str, np.ndarray]] = {}

    for file_suffix, plat, _ in _LONGBENCH_NPZ_SUFFIXES:
        npz_path = st.compact_npz_dir / f"longbench_h1975_{file_suffix}.a_srk.npz"
        recs_map, g2t_map, sid = _load_npz_as_gene_map(npz_path)
        h1975_sids[plat] = sid
        audit_genes = _select_sample_audit_genes(
            recs_map, max_genes=min(500, st.max_genes_per_pair), min_reads=st.schubert_min_reads, max_reads=st.schubert_max_reads
        )
        shared_seq: dict[str, np.ndarray] = {}
        for gid in sorted(set(recs_map.keys()) & set(h69_recs[plat].keys())):
            if not gid.startswith(("R1_", "R2_")):
                continue
            txs = g2t_map.get(gid)
            if txs is None or txs != h69_g2t[plat].get(gid) or len(txs) < 2 or not all(t in sequins_truth for t in txs):
                continue
            mix_a = np.array([sequins_truth[t][0] for t in txs], dtype=np.float64)
            mix_b = np.array([sequins_truth[t][1] for t in txs], dtype=np.float64)
            if float(np.sum(mix_a)) > 0.0 and float(np.sum(mix_b)) > 0.0:
                shared_seq[gid] = (mix_b / float(np.sum(mix_b))) - (mix_a / float(np.sum(mix_a)))

        sequin_gt[plat] = shared_seq
        ctx.register(sorted(set(audit_genes) | set(shared_seq.keys())), recs_map, g2t_map, npz_path, plat)
        ctx.register(sorted(shared_seq.keys()), h69_recs[plat], h69_g2t[plat], h69_paths[plat], plat)
    return h1975_sids, sequin_gt


def _register_live_extra_cohorts(ctx: _LiveContext) -> None:
    st = ctx.settings
    specs: list[tuple[Path, PlatformType, int, int]] = [
        (st.compact_npz_dir / "SRR33369387.a_srk.npz", "ONT_CDNA", min(500, st.max_genes_per_pair), st.schubert_min_reads),
        (st.compact_npz_dir / "SRR36191941.a_srk.npz", "ONT_CDNA", min(500, st.max_genes_per_pair), st.schubert_min_reads),
        *((st.compact_npz_dir / f"{run_id}.a_srk.npz", "ONT_CDNA", min(250, st.max_genes_per_pair), 10) for run_id in _GSE245324_RUN_IDS),
    ]
    for npz_path, plat, max_audit, min_r in specs:
        recs_map, g2t_map, _ = _load_npz_as_gene_map(npz_path)
        sel = _select_sample_audit_genes(recs_map, max_genes=max_audit, min_reads=min_r, max_reads=st.schubert_max_reads)
        ctx.register(sel, recs_map, g2t_map, npz_path, plat)


def _append_h69_identifiable_notes(
    ctx: _LiveContext,
    h69_recs: Mapping[PlatformType, Mapping[str, ReadLikelihoods]],
    h69_g2t: Mapping[PlatformType, Mapping[str, tuple[str, ...]]],
    h69_sids: Mapping[PlatformType, str],
    h69_pair_genes: Mapping[str, tuple[PlatformType, PlatformType, list[str]]],
    ident_reports: Mapping[tuple[str, str], DesignIdentifiabilityReport],
) -> None:
    for split_name, (plat_a, plat_b, sel_genes) in h69_pair_genes.items():
        sid_a, sid_b = h69_sids[plat_a], h69_sids[plat_b]
        ident_genes = [
            g for g in sel_genes if ident_reports[(g, sid_a)].status == "IDENTIFIABLE" and ident_reports[(g, sid_b)].status == "IDENTIFIABLE"
        ]
        if not ident_genes:
            ctx.notes.append(f"H69_identifiable_only[{split_name}]: n_genes=0")
            continue
        pair = ctx.eval_pair(
            f"{split_name}_identifiable_only",
            plat_a,
            plat_b,
            {g: h69_recs[plat_a][g] for g in ident_genes},
            {g: h69_recs[plat_b][g] for g in ident_genes},
            {g: h69_g2t[plat_a][g] for g in ident_genes},
            {g: h69_g2t[plat_b][g] for g in ident_genes},
        )
        ctx.notes.append(
            f"H69_identifiable_only[{split_name}]: n_genes={pair.n_genes}, "
            f"raw_mae={pair.raw_mae:.5f}, calibrated_mae={pair.calibrated_mae:.5f}, calibrated_r={pair.calibrated_pearson_r:.5f}"
        )


def _evaluate_live_switch_benchmarks(
    ctx: _LiveContext,
    sequin_gt: Mapping[PlatformType, Mapping[str, np.ndarray]],
    h1975_sids: Mapping[PlatformType, str],
    h69_sids: Mapping[PlatformType, str],
    sch_sids: Mapping[tuple[str, int, str], str],
    ont_gt: Mapping[str, np.ndarray],
    pb_gt: Mapping[str, np.ndarray],
    em_results: Mapping[tuple[str, str], RegularizedEMResult],
    ident_reports: Mapping[tuple[str, str], DesignIdentifiabilityReport],
) -> list[SwitchRecoverySummary]:
    st = ctx.settings
    summaries: list[SwitchRecoverySummary] = []
    for _, plat, bench_name in _SEQUIN_BENCHMARK_SPECS:
        gt_map = sequin_gt.get(plat, {})
        if not gt_map:
            continue
        sid_a, sid_b = h1975_sids[plat], h69_sids[plat]
        summaries.append(
            evaluate_switch_and_j_recovery(
                bench_name,
                {g: em_results[(g, sid_a)].pi for g in gt_map},
                {g: em_results[(g, sid_b)].pi for g in gt_map},
                gt_map,
                {g: _combine_identifiability_reports((ident_reports[(g, sid_a)], ident_reports[(g, sid_b)])) for g in gt_map},
                switch_threshold=st.switch_threshold,
                pair_margin=st.pair_margin,
                min_recovery=st.thresholds.min_switch_j_recovery,
            )
        )

    for bench_name, gt_map, eval_tag in (
        ("Schubert_E3_vs_IsoB11_ONT3of3_Consensus_Scored_PB_Kinnex", ont_gt, "kinnex"),
        ("Schubert_E3_vs_IsoB11_PB3of3_Consensus_Scored_ONT_cDNA", pb_gt, "ont"),
    ):
        if not gt_map:
            ctx.notes.append(f"Schubert_C3[{bench_name}]: 0 concordant genes discovered")
            continue
        cond_a = {g: np.mean([em_results[(g, sch_sids[("e3", r, eval_tag)])].pi for r in (1, 2, 3)], axis=0) for g in gt_map}
        cond_b = {g: np.mean([em_results[(g, sch_sids[("isob11", r, eval_tag)])].pi for r in (1, 2, 3)], axis=0) for g in gt_map}
        ident_map = {g: _combine_identifiability_reports([ident_reports[(g, sch_sids[k])] for k in _SCHUBERT_KEYS]) for g in gt_map}
        summaries.append(
            evaluate_switch_and_j_recovery(
                bench_name,
                cond_a,
                cond_b,
                gt_map,
                ident_map,
                switch_threshold=st.switch_threshold,
                pair_margin=st.pair_margin,
                min_recovery=st.thresholds.min_switch_j_recovery,
            )
        )
    return summaries


def run_live(
    cfg: dict[str, Any],
    *,
    max_genes_per_pair: int,
    output_calibrator: Path,
) -> tuple[GateGS1RReport, str, str, int]:
    """Execute live M12.5 Gate `G-S1R` evaluation on persisted `M12` artifacts."""
    settings = _parse_live_settings(cfg, max_genes_per_pair)

    manifest = load_manifest(settings.manifest_path)
    manifest_leakage = len(audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy).violations)
    manifest_roles: dict[str, SplitRole] = {a.sample_id: a.role for a in manifest.assignments}
    gencode_entries, gene_chromosomes = _parse_gtf_catalog(settings.gencode_gtf, "GENCODE_v44")
    d037_forbidden = resolve_d037_forbidden_genes(
        tuple(sorted(manifest.policy.confirmation_chromosomes)),
        tuple(sorted(manifest.policy.reporting_gene_ids)),
        gene_chromosomes,
    )
    features_by_tx = extract_transcript_nuisance_features(
        settings.ref_fasta,
        terminal_window_nt=settings.hcap_cfg.terminal_window_nt,
        polya_window_nt=settings.hcap_cfg.polya_window_nt,
        polya_min_a_fraction=settings.hcap_cfg.polya_min_a_fraction,
        gene_chromosomes=gene_chromosomes,
    )
    tx_to_gene = {tid: feat.gene_id for tid, feat in features_by_tx.items()}

    counts_by_ctx, train_roles, sample_id_map = _build_longbench_train_contexts(
        settings.longbench_counts_dir, settings.train_cell_lines, settings.heldout_cell_line, manifest_roles, features_by_tx
    )
    calibrators = fit_hierarchical_calibrators(
        counts_by_ctx,
        sample_split_roles=train_roles,
        features_by_transcript=features_by_tx,
        forbidden_gene_ids=d037_forbidden,
        sample_id_map=sample_id_map,
        config=settings.hcap_cfg,
    )
    d037_eb_violations = [
        f"{plat}:{tid}" for plat, cal in calibrators.items() for tid in cal.audit_no_forbidden_genes(tx_to_gene, d037_forbidden)
    ]
    cal_sha256 = save_hierarchical_calibrator(output_calibrator, calibrators)
    _verify_calibrator_roundtrip(calibrators, output_calibrator, cal_sha256)

    ctx = _LiveContext(
        settings=settings,
        calibrators=calibrators,
        features_by_tx=features_by_tx,
        notes=[
            (
                "Live M12.5 Gate G-S1R evaluation with hierarchical Empirical-Bayes capture calibration "
                f"(train_cell_lines={','.join(settings.train_cell_lines)}; heldout={settings.heldout_cell_line}; "
                f"d037_forbidden_ids={len(d037_forbidden)}; d037_eb_violations={len(d037_eb_violations)})."
            ),
            f"calibrator_path={output_calibrator}; calibrator_sha256={cal_sha256}",
        ],
    )

    h69_results, h69_recs, h69_g2t, h69_paths, h69_sids, h69_pair_genes = _evaluate_live_h69_pairs(ctx)
    ood_results, sch_sids, ont_gt, pb_gt, n_schubert_elig = _evaluate_live_schubert_ood_and_c3(ctx)
    h1975_sids, sequin_gt = _register_live_h1975_and_sequins(ctx, h69_recs, h69_g2t, h69_paths)
    _register_live_extra_cohorts(ctx)

    all_records = ctx.registry.sorted_records()
    em_audit, em_results = audit_phase2_em_records(
        all_records,
        capture_weights_by_key=ctx.registry.capture_weights,
        em_config=settings.em_cfg,
        max_kkt_residual=settings.thresholds.max_kkt_residual,
    )
    xu_entries, _ = _parse_gtf_catalog(settings.xu_gtf, "Xu_2026")
    gse_entries, _ = _parse_gtf_catalog(settings.gse245324_gff, "GSE245324")
    ident_audit, ident_reports, _ = audit_identifiability_and_isomatch(
        all_records,
        (*gencode_entries, *xu_entries, *gse_entries),
        kappa_warn_threshold=settings.kappa_warn,
        kappa_unidentifiable_threshold=settings.kappa_unid,
    )
    _append_h69_identifiable_notes(ctx, h69_recs, h69_g2t, h69_sids, h69_pair_genes, ident_reports)
    h69_recs.clear()

    switch_results = _evaluate_live_switch_benchmarks(
        ctx, sequin_gt, h1975_sids, h69_sids, sch_sids, ont_gt, pb_gt, em_results, ident_reports
    )
    ctx.notes.append(
        f"IsoPerturbBench v1 manifest={settings.manifest_path} sha256={manifest.manifest_sha256}; "
        f"manifest_leakage_violations={manifest_leakage}; d037_eb_violations={len(d037_eb_violations)}; "
        f"schubert_c3_eligible={n_schubert_elig}, ont_3of3_concordant={len(ont_gt)}, pb_3of3_concordant={len(pb_gt)}."
    )

    report = assemble_gate_gs1r_report(
        cross_platform_results=h69_results + ood_results,
        em_audit=em_audit,
        switch_recovery_results=switch_results,
        identifiability_audit=ident_audit,
        leakage_violations=manifest_leakage + len(d037_eb_violations),
        thresholds=settings.thresholds,
        notes=tuple(ctx.notes),
    )
    return report, str(output_calibrator), cal_sha256, len(d037_eb_violations)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run M12.5 Gate G-S1R hierarchical Empirical-Bayes calibration and falsification evaluation."
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M12.5 Gate G-S1R TOML config.")
    parser.add_argument("--output-report", type=Path, default=None, help="Output path for GateGS1RReport JSON.")
    parser.add_argument("--output-calibrator", type=Path, default=None, help="Output path for calibrator JSON bundle.")
    parser.add_argument("--synthetic-smoke", action="store_true", help="Run deterministic synthetic Gate G-S1R smoke check.")
    parser.add_argument("--max-genes-per-pair", type=int, default=1000, help="Max shared multi-isoform genes per pair (default: 1000).")
    args = parser.parse_args(argv)

    cfg = _load_config(args.config)
    gs_cfg = cfg.get("gate_gs1r", {})
    if args.synthetic_smoke:
        report, cal_path_str, cal_sha256 = run_synthetic_smoke(cfg, output_calibrator=args.output_calibrator)
        d037_eb_violations = report.leakage_violations
        if args.output_report is None:
            with tempfile.TemporaryDirectory(prefix="m125_smoke_report_") as tmpdir:
                tmp_report = Path(tmpdir) / "m125-smoke-report.json"
                report_sha256 = save_gate_gs1r_report(tmp_report, report)
                reloaded = load_gate_gs1r_report(tmp_report)
                if hashlib.sha256(tmp_report.read_bytes()).hexdigest() != report_sha256 or reloaded != report:
                    raise RuntimeError(f"GateGS1RReport round-trip verification failed for {tmp_report}")
                report_path_str = "<ephemeral-smoke-tempdir>"
        else:
            output_report = args.output_report
            if output_report.resolve() == PROTECTED_M12_REPORT_PATH.resolve():
                raise ValueError(f"Refusing to overwrite frozen M12 report: {PROTECTED_M12_REPORT_PATH}")
            report_sha256 = save_gate_gs1r_report(output_report, report)
            reloaded = load_gate_gs1r_report(output_report)
            if hashlib.sha256(output_report.read_bytes()).hexdigest() != report_sha256 or reloaded != report:
                raise RuntimeError(f"GateGS1RReport round-trip verification failed for {output_report}")
            report_path_str = str(output_report)
    else:
        output_report = (
            args.output_report
            if args.output_report is not None
            else Path(gs_cfg.get("output_report", "reports/m125-gate-gs1r-report.json"))
        )
        if output_report.resolve() == PROTECTED_M12_REPORT_PATH.resolve():
            raise ValueError(f"Refusing to overwrite frozen M12 report: {PROTECTED_M12_REPORT_PATH}")
        output_calibrator = (
            args.output_calibrator
            if args.output_calibrator is not None
            else Path(gs_cfg.get("output_calibrator", "data/m12_ingest/calibrators/m125_hierarchical_calibrator.json"))
        )
        report, cal_path_str, cal_sha256, d037_eb_violations = run_live(
            cfg, max_genes_per_pair=int(args.max_genes_per_pair), output_calibrator=output_calibrator
        )
        report_sha256 = save_gate_gs1r_report(output_report, report)
        reloaded = load_gate_gs1r_report(output_report)
        if hashlib.sha256(output_report.read_bytes()).hexdigest() != report_sha256 or reloaded != report:
            raise RuntimeError(f"GateGS1RReport round-trip verification failed for {output_report}")
        report_path_str = str(output_report)

    summary = {
        "mode": "synthetic_smoke" if args.synthetic_smoke else "live",
        "report_path": report_path_str,
        "report_sha256": report_sha256,
        "calibrator_path": cal_path_str,
        "calibrator_sha256": cal_sha256,
        "schema_version": report.schema_version,
        "overall_passed": report.overall_passed,
        "criterion_passed": dict(report.criterion_passed),
        "n_cross_platform_pairs": len(report.cross_platform_results),
        "em_gene_samples": report.em_audit.n_gene_samples,
        "n_switch_benchmarks": len(report.switch_recovery_results),
        "identifiability_gene_samples": report.identifiability_audit.n_gene_samples,
        "isomatch_canonical_groups": report.identifiability_audit.isomatch_canonical_groups,
        "leakage_violations": report.leakage_violations,
        "d037_eb_violations": d037_eb_violations,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if report.overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
