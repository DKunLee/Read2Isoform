"""CLI entry point for M09 5-day companion dynamical validation on GSE245323 (D035).

Reads `configs/m9_fiveday.toml` (`[dataset]`, `[model]`, `[baseline]`, `[paths]`),
optionally downloads `GSE245323_RAW.tar` when `--download` is specified, builds the
1-to-1 FSM 5-day cohort with `M9-S1` base-ID confirmation masking, enforces the
resolved `Q3` `< 200` development-gene escalation gate after printing the
`{10.0, 15.0, 20.0}` diagnostic survival table, and executes all three `D035`
dynamical tests (`Day 2` holdout, 2D vs. 4-day, finite-kappa lag).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import resource
import sys
import tempfile
import time
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from read2iso.benchmark import source_hash
from read2iso.forecast.baselines import BaselineFitConfig, assert_confirmation_masked
from read2iso.forecast.features import (
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
    load_safe_sqanti_annotations,
)
from read2iso.forecast.fiveday import (
    _DAY2_MODEL_ORDER,
    _FOURDAY_MODEL_ORDER,
    GSE245323_URL,
    FiveDayCohort,
    M09FiveDayReport,
    MultiHorizonBootstrapComparison,
    MultiHorizonMetrics,
    _horizon_label,
    _run_m09_fiveday_validation_with_artifacts,
    assert_fiveday_confirmation_masked,
    audit_and_load_gse245323_rsem,
    build_fiveday_cohort,
)
from read2iso.forecast.model import SeqCoordODEConfig
from read2iso.tokenizer import (
    GeneTokenization,
    SplicingTokenizer,
    load_layer_a_cohort,
    parse_gff_structures,
)

DEFAULT_CONFIG_TOML = Path("configs/m9_fiveday.toml")

__all__ = [
    "DEFAULT_CONFIG_TOML",
    "build_parser",
    "main",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `m9_fiveday_gse245323.py`."""
    parser = argparse.ArgumentParser(
        prog="m9_fiveday_gse245323.py",
        description=(
            "Audit GSE245323 24-sample RSEM matrices and run M09 5-day continuous-time "
            "dynamical validation (Day-2 interpolation, 2D vs. 4-day, finite-kappa lag)."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_TOML,
        help="Path to M09 5-day validation TOML configuration file (default: configs/m9_fiveday.toml).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download GSE245323_RAW.tar to `[paths].tar_path` if not already present.",
    )
    parser.add_argument("--tar-path", type=Path, default=None, help="Optional override for `[paths].tar_path`.")
    parser.add_argument("--extract-dir", type=Path, default=None, help="Optional override for `[paths].extract_dir`.")
    parser.add_argument("--cohort-npz", type=Path, default=None, help="Optional override for `[paths].cohort_npz`.")
    parser.add_argument("--gff", type=Path, default=None, help="Optional override for `[paths].gff_path`.")
    parser.add_argument(
        "--classification",
        type=Path,
        default=None,
        help="Optional override for `[paths].classification_path`.",
    )
    parser.add_argument("--fasta", type=Path, default=None, help="Optional override for `[paths].fasta_path`.")
    parser.add_argument("--fai", type=Path, default=None, help="Optional override for `[paths].fai_path`.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional override for `[paths].output_dir`.")
    parser.add_argument(
        "--mapping-audit-tsv",
        type=Path,
        default=None,
        help="Optional override for `[paths].mapping_audit_tsv`.",
    )
    parser.add_argument("--day2-tsv", type=Path, default=None, help="Optional override for `[paths].day2_tsv`.")
    parser.add_argument("--fourday-tsv", type=Path, default=None, help="Optional override for `[paths].fourday_tsv`.")
    return parser


def _resolve_path(override: Path | None, raw_paths: Mapping[str, object], key: str) -> Path:
    if override is not None:
        return override
    if key not in raw_paths:
        raise KeyError(f"Missing required path key {key!r} in config [paths].")
    return Path(str(raw_paths[key]))


def _sanitize_json(obj: object) -> object:
    """Recursively convert numpy/Path types and replace non-finite floats with `None` for RFC JSON."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _peak_rss_mib() -> tuple[int, float]:
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_max, float(ru_max) / (1024.0 * 1024.0)
    return ru_max, float(ru_max) / 1024.0


def _download_with_sha256(url: str, dest_path: Path) -> tuple[int, str]:
    """Stream `url` to `dest_path` atomically and return `(n_bytes, sha256_hex)`."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    hasher = hashlib.sha256()
    total_bytes = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as out_fh:
            tmp_path = Path(out_fh.name)
            with urllib.request.urlopen(url) as resp:  # noqa: S310
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_fh.write(chunk)
                    hasher.update(chunk)
                    total_bytes += len(chunk)
            out_fh.flush()
            os.fsync(out_fh.fileno())
        os.replace(tmp_path, dest_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
    return total_bytes, hasher.hexdigest()


def _file_sha256(path: Path) -> tuple[int, str]:
    hasher = hashlib.sha256()
    total_bytes = 0
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(1024 * 1024)
            if not chunk:
                break
            hasher.update(chunk)
            total_bytes += len(chunk)
    return total_bytes, hasher.hexdigest()


def _pack_str_csr(groups: Sequence[tuple[str, ...]]) -> tuple[np.ndarray, np.ndarray]:
    indptr = np.zeros((len(groups) + 1,), dtype=np.int64)
    flat_items: list[str] = []
    pos = 0
    for idx, grp in enumerate(groups):
        flat_items.extend(grp)
        pos += len(grp)
        indptr[idx + 1] = pos
    flat_arr = np.asarray(flat_items, dtype=str) if flat_items else np.array([], dtype="U1")
    return indptr, flat_arr


def _save_fiveday_cohort_npz(path: Path, cohort: FiveDayCohort) -> None:
    """Persist `FiveDayCohort` to a pickle-free compressed `.npz` (`allow_pickle=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    genes = cohort.genes
    n_genes = len(genes)
    n_samples = len(cohort.sample_ids)

    iso_indptr, iso_flat = _pack_str_csr([g.isoform_ids for g in genes])
    enst_indptr, enst_flat = _pack_str_csr([g.mapped_enst_ids for g in genes])
    mode_indptr, mode_flat = _pack_str_csr([g.mapping_match_modes for g in genes])
    tok_indptr, tok_flat = _pack_str_csr([g.token_names for g in genes])

    cg_indptr = np.zeros((n_genes + 1,), dtype=np.int64)
    for idx, g in enumerate(genes):
        cg_indptr[idx + 1] = cg_indptr[idx] + len(g.token_names)

    if n_genes > 0:
        token_counts_flat = np.hstack([g.token_counts for g in genes]).astype(np.float64, copy=False)
        token_tpm_flat = np.hstack([g.token_tpm for g in genes]).astype(np.float64, copy=False)
        day0_pooled_flat = np.concatenate([g.day0_pooled_counts for g in genes]).astype(np.float64, copy=False)
    else:
        token_counts_flat = np.zeros((n_samples, 0), dtype=np.float64)
        token_tpm_flat = np.zeros((n_samples, 0), dtype=np.float64)
        day0_pooled_flat = np.zeros((0,), dtype=np.float64)

    def _str_vec(vals: list[str]) -> np.ndarray:
        return np.asarray(vals, dtype=str) if vals else np.array([], dtype="U1")

    np.savez_compressed(
        path,
        sample_ids=np.asarray(cohort.sample_ids, dtype=str),
        sample_times=np.asarray(cohort.sample_times, dtype=np.float64),
        sample_replicates=np.asarray(cohort.sample_replicates, dtype=np.int64),
        confirmation_targets_masked=np.array(cohort.confirmation_targets_masked, dtype=np.bool_),
        gene_id=_str_vec([g.gene_id for g in genes]),
        base_gene_id=_str_vec([g.base_gene_id for g in genes]),
        chrom=_str_vec([g.chrom for g in genes]),
        strand=_str_vec([g.strand for g in genes]),
        split=_str_vec([g.split for g in genes]),
        m2_split=_str_vec([g.m2_split for g in genes]),
        is_encoder_train_excluded=np.asarray([g.is_encoder_train_excluded for g in genes], dtype=np.bool_),
        has_unk=np.asarray([g.has_unk for g in genes], dtype=np.bool_),
        targets_masked=np.asarray([g.targets_masked for g in genes], dtype=np.bool_),
        day0_oov_observed_tx_count=np.asarray([g.day0_oov_observed_tx_count for g in genes], dtype=np.int64),
        isoform_ids_indptr=iso_indptr,
        isoform_ids_flat=iso_flat,
        mapped_enst_ids_indptr=enst_indptr,
        mapped_enst_ids_flat=enst_flat,
        mapping_match_modes_indptr=mode_indptr,
        mapping_match_modes_flat=mode_flat,
        token_names_indptr=tok_indptr,
        token_names_flat=tok_flat,
        cg_indptr=cg_indptr,
        token_counts_flat=token_counts_flat,
        token_tpm_flat=token_tpm_flat,
        day0_pooled_counts_flat=day0_pooled_flat,
    )


def _save_fiveday_oof_npz(
    path: Path,
    dev_gene_ids: Sequence[str],
    fold_map: Mapping[str, int],
    full_pos_times: np.ndarray,
    day2_oof: Mapping[str, Mapping[str, np.ndarray]],
    fourday_oof: Mapping[str, Mapping[str, np.ndarray]],
) -> None:
    """Persist pickle-free Day-2 holdout and 4-horizon OOF predictions (`allow_pickle=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_genes = len(dev_gene_ids)
    cg_indptr = np.zeros((n_genes + 1,), dtype=np.int64)
    folds = np.empty((n_genes,), dtype=np.int64)
    for idx, gid in enumerate(dev_gene_ids):
        folds[idx] = int(fold_map[gid])
        c_g = int(day2_oof["B0"][gid].shape[1])
        cg_indptr[idx + 1] = cg_indptr[idx] + c_g

    arrays: dict[str, np.ndarray] = {
        "gene_ids": np.asarray(list(dev_gene_ids), dtype=str) if dev_gene_ids else np.array([], dtype="U1"),
        "folds": folds,
        "cg_indptr": cg_indptr,
        "fourday_eval_times": np.asarray(full_pos_times, dtype=np.float64),
        "day2_model_names": np.asarray(list(_DAY2_MODEL_ORDER), dtype=str),
        "fourday_model_names": np.asarray(list(_FOURDAY_MODEL_ORDER), dtype=str),
    }

    for m_name in _DAY2_MODEL_ORDER:
        flat_d2 = np.concatenate([day2_oof[m_name][gid][0] for gid in dev_gene_ids]).astype(np.float64)
        arrays[f"day2__{m_name}__pi_flat"] = flat_d2

    for m_name in _FOURDAY_MODEL_ORDER:
        stacked = np.hstack([fourday_oof[m_name][gid] for gid in dev_gene_ids]).astype(np.float64)
        arrays[f"fourday__{m_name}__pi_flat"] = stacked

    np.savez_compressed(path, **arrays)


def _write_mapping_audit_tsv(path: Path, cohort: FiveDayCohort) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = cohort.audit.per_gene_rows
    if not rows:
        fieldnames = [
            "gene_id",
            "base_gene_id",
            "chrom",
            "split",
            "status",
            "n_gse245324_isoforms",
            "n_matched_fsm",
            "n_retained_isoforms",
            "has_unk",
            "n_tokens",
            "n_exact_tx_matches",
            "n_base_id_tx_matches",
            "representation_mode",
        ]
    else:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_day2_tsv(path: Path, report: M09FiveDayReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", *(f.name for f in dataclasses.fields(MultiHorizonMetrics))]
    rows: list[dict[str, object]] = []
    for m_name in _DAY2_MODEL_ORDER:
        if m_name not in report.day2_metrics_by_model:
            continue
        row: dict[str, object] = {"model": m_name}
        row.update(dataclasses.asdict(report.day2_metrics_by_model[m_name]))
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_fourday_tsv(path: Path, report: M09FiveDayReport, full_pos_times: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", *(f.name for f in dataclasses.fields(MultiHorizonMetrics))]
    horizon_order = [*(_horizon_label(float(t)) for t in full_pos_times), "combined"]
    rows: list[dict[str, object]] = []
    for m_name in _FOURDAY_MODEL_ORDER:
        if m_name not in report.fourday_metrics_by_model:
            continue
        h_map = report.fourday_metrics_by_model[m_name]
        for h_name in horizon_order:
            if h_name not in h_map:
                continue
            row: dict[str, object] = {"model": m_name}
            row.update(dataclasses.asdict(h_map[h_name]))
            rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _comparison_to_dict(comp: MultiHorizonBootstrapComparison) -> dict[str, object]:
    raw = dataclasses.asdict(comp)
    raw["ci95_multinomial_ll_per_read"] = list(comp.ci95_multinomial_ll_per_read)
    raw["ci95_dm_ll_per_read"] = list(comp.ci95_dm_ll_per_read)
    raw["ci95_gap_closed"] = list(comp.ci95_gap_closed)
    raw["ci95_mean_ae_all"] = list(comp.ci95_mean_ae_all)
    return raw


def _print_q3_survival_table(cohort: FiveDayCohort, gate: int) -> None:
    audit = cohort.audit
    print("[M09 Q3] GSE245323 Development-Gene Survival Diagnostics (read-only):")
    print("  min_sample_count\tsurviving_dev_genes")
    for key in ("10.0", "15.0", "20.0"):
        cnt = audit.dev_gene_counts_by_min_sample_count.get(key, 0)
        print(f"  {key}\t{cnt}")
    print(
        f"  active_n_dev_genes={audit.n_dev_genes} "
        f"(site_level={audit.n_site_level_dev}, isoform_level={audit.n_isoform_level_dev}), "
        f"n_conf_masked={audit.n_conf_genes_masked}, escalation_gate={gate}"
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Execute M09 GSE245323 5-day dynamical validation CLI."""
    t0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    with open(args.config, "rb") as fh:
        raw_cfg = tomllib.load(fh)

    dataset_cfg = dict(raw_cfg.get("dataset", {}))
    model_cfg = SeqCoordODEConfig(**raw_cfg["model"])
    baseline_cfg = BaselineFitConfig(**raw_cfg["baseline"])
    raw_paths = dict(raw_cfg["paths"])

    url = str(dataset_cfg.get("url", GSE245323_URL))
    min_sample_count = float(dataset_cfg.get("min_sample_count", 20.0))
    min_day0_share = float(dataset_cfg.get("min_day0_share", 0.05))
    min_dev_gate = int(dataset_cfg.get("min_dev_genes_escalation_gate", 200))

    tar_path = _resolve_path(args.tar_path, raw_paths, "tar_path")
    extract_dir = _resolve_path(args.extract_dir, raw_paths, "extract_dir")
    cohort_npz = _resolve_path(args.cohort_npz, raw_paths, "cohort_npz")
    gff_path = _resolve_path(args.gff, raw_paths, "gff_path")
    classification_path = _resolve_path(args.classification, raw_paths, "classification_path")
    fasta_path = _resolve_path(args.fasta, raw_paths, "fasta_path")
    fai_path = _resolve_path(args.fai, raw_paths, "fai_path")
    output_dir = _resolve_path(args.output_dir, raw_paths, "output_dir")
    mapping_audit_tsv = _resolve_path(args.mapping_audit_tsv, raw_paths, "mapping_audit_tsv")
    day2_tsv = _resolve_path(args.day2_tsv, raw_paths, "day2_tsv")
    fourday_tsv = _resolve_path(args.fourday_tsv, raw_paths, "fourday_tsv")

    download_info: dict[str, object] = {"downloaded": False, "url": url, "bytes": None, "sha256": None}
    if args.download and not tar_path.exists():
        n_bytes, sha_hex = _download_with_sha256(url, tar_path)
        download_info = {"downloaded": True, "url": url, "bytes": n_bytes, "sha256": sha_hex}
        print(f"[M09] Downloaded {tar_path} ({n_bytes} bytes, sha256={sha_hex})")

    if tar_path.exists():
        rsem_input_path = tar_path
        if download_info["sha256"] is None:
            n_bytes, sha_hex = _file_sha256(tar_path)
            download_info["bytes"] = n_bytes
            download_info["sha256"] = sha_hex
    elif extract_dir.exists() and extract_dir.is_dir():
        rsem_input_path = extract_dir
    else:
        raise FileNotFoundError(
            f"Neither tar_path ({tar_path}) nor extract_dir ({extract_dir}) exists. "
            "Pass --download to fetch GSE245323_RAW.tar or provide an existing archive/directory."
        )

    gse245324_cohort = load_layer_a_cohort(cohort_npz)
    assert_confirmation_masked(gse245324_cohort)

    dev_records_24 = [rec for rec in gse245324_cohort.genes if rec.split == "development"]
    dev_txs = {tx for rec in dev_records_24 for tx in rec.isoform_ids}
    structures_by_tx = parse_gff_structures(gff_path, target_transcripts=dev_txs)
    sqanti_rows = load_safe_sqanti_annotations(classification_path)
    tokenizer = SplicingTokenizer()

    gse245324_toks: dict[str, GeneTokenization] = {}
    gse245324_feats: dict[str, GeneFeatureBundle] = {}
    with IndexedFasta(fasta_path, fai_path) as fasta:
        for rec in dev_records_24:
            gene_structs = [structures_by_tx[tx] for tx in rec.isoform_ids]
            tok = tokenizer.tokenize_gene(gene_structs)
            feat = build_gene_feature_bundle(rec, tok, gene_structs, sqanti_rows, fasta)
            gse245324_toks[rec.gene_id] = tok
            gse245324_feats[rec.gene_id] = feat

    rsem_dataset = audit_and_load_gse245323_rsem(rsem_input_path)
    fiveday_cohort, fiveday_toks, fiveday_feats = build_fiveday_cohort(
        gse245324_cohort,
        gse245324_toks,
        gse245324_feats,
        classification_path,
        rsem_dataset,
        min_sample_count=min_sample_count,
        min_day0_share=min_day0_share,
    )
    assert_fiveday_confirmation_masked(fiveday_cohort)
    _write_mapping_audit_tsv(mapping_audit_tsv, fiveday_cohort)
    _print_q3_survival_table(fiveday_cohort, min_dev_gate)

    # Resolved Q3 Escalation Gate: never silently lower min_sample_count below 20.0.
    if fiveday_cohort.audit.n_dev_genes < min_dev_gate:
        diag = dict(fiveday_cohort.audit.dev_gene_counts_by_min_sample_count)
        raise RuntimeError(
            f"M09 Q3 escalation gate triggered: surviving development genes ({fiveday_cohort.audit.n_dev_genes}) "
            f"< min_dev_genes_escalation_gate ({min_dev_gate}) at min_sample_count={min_sample_count}. "
            f"Read-only survival diagnostics: {diag!r}. Mapping audit written to {mapping_audit_tsv}."
        )

    report, day2_oof, fourday_oof, fold_map = _run_m09_fiveday_validation_with_artifacts(
        fiveday_cohort,
        fiveday_toks,
        fiveday_feats,
        rsem_dataset,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
    )

    full_pos_times = np.unique(fiveday_cohort.sample_times[fiveday_cohort.sample_times > 0.0])
    dev_gene_ids = [rec.gene_id for rec in fiveday_cohort.genes if rec.split == "development"]

    _save_fiveday_cohort_npz(output_dir / "fiveday_cohort.npz", fiveday_cohort)
    _save_fiveday_oof_npz(
        output_dir / "oof_predictions.npz",
        dev_gene_ids,
        fold_map,
        full_pos_times,
        day2_oof,
        fourday_oof,
    )
    _write_day2_tsv(day2_tsv, report)
    _write_fourday_tsv(fourday_tsv, report, full_pos_times)

    wall_seconds = float(time.perf_counter() - t0)
    ru_max, peak_mib = _peak_rss_mib()
    validation_payload = {
        "mapping_audit": dict(report.mapping_audit),
        "cellstate_full_fold_summaries": list(report.cellstate_full_fold_summaries),
        "cellstate_day2_holdout_summaries": list(report.cellstate_day2_holdout_summaries),
        "day2_c_interpolation_errors": {k: dict(v) for k, v in report.day2_c_interpolation_errors.items()},
        "day2_metrics_by_model": {k: dataclasses.asdict(v) for k, v in report.day2_metrics_by_model.items()},
        "day2_comparisons": {k: _comparison_to_dict(v) for k, v in report.day2_comparisons.items()},
        "fourday_metrics_by_model": {
            m: {h: dataclasses.asdict(hm) for h, hm in h_map.items()}
            for m, h_map in report.fourday_metrics_by_model.items()
        },
        "fourday_comparisons": {k: _comparison_to_dict(v) for k, v in report.fourday_comparisons.items()},
        "learned_kappa_summaries": {k: dict(v) for k, v in report.learned_kappa_summaries.items()},
        "tpm_sensitivity_summary": {k: dict(v) for k, v in report.tpm_sensitivity_summary.items()},
        "gate_g3_fiveday": dataclasses.asdict(report.gate_g3_fiveday),
        "dm_concentration_day2_cv": float(report.dm_concentration_day2_cv),
        "dm_concentration_fourday_cv": float(report.dm_concentration_fourday_cv),
        "confirmation_targets_masked": fiveday_cohort.confirmation_targets_masked,
        "config": {
            "dataset": {
                "url": url,
                "min_sample_count": min_sample_count,
                "min_day0_share": min_day0_share,
                "min_dev_genes_escalation_gate": min_dev_gate,
            },
            "model": dataclasses.asdict(model_cfg),
            "baseline": dataclasses.asdict(baseline_cfg),
            "paths": {
                "tar_path": str(tar_path),
                "extract_dir": str(extract_dir),
                "rsem_input_used": str(rsem_input_path),
                "cohort_npz": str(cohort_npz),
                "gff_path": str(gff_path),
                "classification_path": str(classification_path),
                "fasta_path": str(fasta_path),
                "fai_path": str(fai_path),
                "output_dir": str(output_dir),
                "mapping_audit_tsv": str(mapping_audit_tsv),
                "day2_tsv": str(day2_tsv),
                "fourday_tsv": str(fourday_tsv),
            },
        },
        "provenance": {
            "source_sha256": source_hash(),
            "rsem_source_files": list(rsem_dataset.source_files),
            "download": download_info,
            "wall_clock_seconds": wall_seconds,
            "peak_rss_raw": ru_max,
            "peak_rss_mib": peak_mib,
        },
    }
    _write_json(output_dir / "fiveday_validation.json", validation_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
