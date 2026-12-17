"""CLI entry point for M09 Option B lean Tier 0b 5-fold CV, checkpoints, and M10 freeze manifest.

Reads `configs/m9_lean_freeze.toml` (`[model]`, `[baseline]`, `[paths]`), verifies
`assert_confirmation_masked`, runs `run_m09_tier0b_lean_ablation_cv`, persists weights-only
fold checkpoints (`M9-S5`), verifies exact `0.0` checkpoint round-trip drift on every
persisted fold, writes `oof_predictions.npz`, `lean_ablation_summary.json`,
`reports/m9-tier0b-lean-cv.tsv`, and writes `results/m9/m10_frozen_manifest.json` unless
`--skip-freeze` is passed.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import resource
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from read2iso.benchmark import source_hash
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    HorizonMetrics,
    PairedBootstrapComparison,
    assert_confirmation_masked,
)
from read2iso.forecast.evaluate import (
    _M09_MODEL_ORDER,
    M09LeanAblationReport,
    _run_m09_tier0b_lean_ablation_cv_with_artifacts,
    freeze_m10_model_manifest,
)
from read2iso.forecast.features import (
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
    load_safe_sqanti_annotations,
)
from read2iso.forecast.model import SeqCoordODEConfig, load_seq_coord_ode_checkpoint
from read2iso.tokenizer import (
    GeneCohortRecord,
    GeneTokenization,
    SplicingTokenizer,
    load_layer_a_cohort,
    parse_gff_structures,
)

DEFAULT_CONFIG_TOML = Path("configs/m9_lean_freeze.toml")

__all__ = [
    "DEFAULT_CONFIG_TOML",
    "build_parser",
    "main",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `m9_tier0b_lean_and_freeze.py`."""
    parser = argparse.ArgumentParser(
        prog="m9_tier0b_lean_and_freeze.py",
        description=(
            "Run M09 Option B lean Tier 0b 5-fold Layer A CV, persist weights-only "
            "fold checkpoints, and write the pre-registered M10 frozen model manifest."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_TOML,
        help="Path to M09 lean ablation TOML configuration file (default: configs/m9_lean_freeze.toml).",
    )
    parser.add_argument(
        "--skip-freeze",
        action="store_true",
        help="Skip writing the frozen M10 model manifest after running lean ablation CV.",
    )
    parser.add_argument("--cohort-npz", type=Path, default=None, help="Optional override for `[paths].cohort_npz`.")
    parser.add_argument("--counts-csv", type=Path, default=None, help="Optional override for `[paths].counts_csv_path`.")
    parser.add_argument("--tx2gene", type=Path, default=None, help="Optional override for `[paths].tx2gene_path`.")
    parser.add_argument("--gff", type=Path, default=None, help="Optional override for `[paths].gff_path`.")
    parser.add_argument(
        "--classification",
        type=Path,
        default=None,
        help="Optional override for `[paths].classification_path`.",
    )
    parser.add_argument("--fasta", type=Path, default=None, help="Optional override for `[paths].fasta_path`.")
    parser.add_argument("--fai", type=Path, default=None, help="Optional override for `[paths].fai_path`.")
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional override for `[paths].checkpoint_dir`.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional override for `[paths].output_dir`.")
    parser.add_argument("--cv-tsv", type=Path, default=None, help="Optional override for `[paths].cv_tsv`.")
    parser.add_argument(
        "--frozen-manifest-json",
        type=Path,
        default=None,
        help="Optional override for `[paths].frozen_manifest_json`.",
    )
    return parser


def _resolve_path(override: Path | None, raw_paths: Mapping[str, object], key: str) -> Path:
    if override is not None:
        return override
    if key not in raw_paths:
        raise KeyError(f"Missing required path key {key!r} in config [paths].")
    return Path(str(raw_paths[key]))


def _sanitize_json(obj: object) -> object:
    """Recursively convert numpy types and replace non-finite floats with `None` for RFC JSON."""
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


def _comparison_to_dict(comp: PairedBootstrapComparison) -> dict[str, object]:
    raw = dataclasses.asdict(comp)
    raw["ci95_multinomial_ll_per_read"] = list(comp.ci95_multinomial_ll_per_read)
    raw["ci95_dm_ll_per_read"] = list(comp.ci95_dm_ll_per_read)
    raw["ci95_gap_closed"] = list(comp.ci95_gap_closed)
    raw["ci95_mean_ae_all"] = list(comp.ci95_mean_ae_all)
    return raw


def _peak_rss_mib() -> tuple[int, float]:
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_max, float(ru_max) / (1024.0 * 1024.0)
    return ru_max, float(ru_max) / 1024.0


def _save_oof_predictions_npz(
    path: Path,
    dev_gene_ids: Sequence[str],
    fold_map: Mapping[str, int],
    oof_preds: Mapping[str, Mapping[str, GeneForecastPrediction]],
) -> None:
    """Persist pickle-free out-of-fold predictions (`allow_pickle=False`)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_genes = len(dev_gene_ids)
    cg_indptr = np.zeros((n_genes + 1,), dtype=np.int64)
    folds = np.empty((n_genes,), dtype=np.int64)
    for idx, gid in enumerate(dev_gene_ids):
        folds[idx] = int(fold_map[gid])
        c_g = oof_preds["B0"][gid].pi_day3.shape[0]
        cg_indptr[idx + 1] = cg_indptr[idx] + c_g

    arrays: dict[str, np.ndarray] = {
        "gene_ids": np.asarray(list(dev_gene_ids), dtype=str) if dev_gene_ids else np.array([], dtype="U1"),
        "folds": folds,
        "cg_indptr": cg_indptr,
        "model_names": np.asarray(list(_M09_MODEL_ORDER), dtype=str),
    }
    for model_name in _M09_MODEL_ORDER:
        d3_flat = np.concatenate([oof_preds[model_name][gid].pi_day3 for gid in dev_gene_ids]).astype(np.float64)
        d5_flat = np.concatenate([oof_preds[model_name][gid].pi_day5 for gid in dev_gene_ids]).astype(np.float64)
        arrays[f"{model_name}__pi_day3_flat"] = d3_flat
        arrays[f"{model_name}__pi_day5_flat"] = d5_flat

    np.savez_compressed(path, **arrays)


def _write_cv_tsv(path: Path, report: M09LeanAblationReport) -> None:
    """Write per-(model, horizon) evaluation metrics table to TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", *(f.name for f in dataclasses.fields(HorizonMetrics))]
    rows: list[dict[str, object]] = []
    for model_name in _M09_MODEL_ORDER:
        h_map = report.metrics_by_model[model_name]
        for h_name in ("day3", "day5", "combined"):
            hm = h_map[h_name]
            row: dict[str, object] = {"model": model_name}
            row.update(dataclasses.asdict(hm))
            rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _verify_all_persisted_checkpoints(
    report: M09LeanAblationReport,
    dev_records: Sequence[GeneCohortRecord],
    fold_map: Mapping[str, int],
    oof_preds: Mapping[str, Mapping[str, GeneForecastPrediction]],
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
) -> dict[str, object]:
    """Reload every persisted fold checkpoint via `weights_only=True` and enforce exact `0.0` drift."""
    records_by_fold: dict[int, list[GeneCohortRecord]] = {}
    for rec in dev_records:
        records_by_fold.setdefault(int(fold_map[rec.gene_id]), []).append(rec)

    max_diff = 0.0
    n_verified = 0
    for model_name, ckpt_paths in report.checkpoint_paths_by_model.items():
        for fold_idx, pt_path in enumerate(ckpt_paths):
            loaded_model, manifest = load_seq_coord_ode_checkpoint(pt_path, verify_sha256=True)
            if manifest.fold != fold_idx:
                raise RuntimeError(
                    f"Checkpoint fold mismatch for {pt_path}: manifest.fold={manifest.fold}, expected {fold_idx}."
                )
            fold_recs = records_by_fold.get(fold_idx, [])
            site_recs = [r for r in fold_recs if tokenizations[r.gene_id].representation_mode == "site_level"]
            iso_recs = [r for r in fold_recs if tokenizations[r.gene_id].representation_mode != "site_level"]
            probes = (site_recs[:2] + iso_recs[:2]) or fold_recs[:2]
            for rec in probes:
                gid = rec.gene_id
                reloaded_pred = loaded_model.predict_gene(rec, tokenizations[gid], features[gid], fold=fold_idx)
                orig_pred = oof_preds[model_name][gid]
                diff_d3 = float(np.max(np.abs(reloaded_pred.pi_day3 - orig_pred.pi_day3)))
                diff_d5 = float(np.max(np.abs(reloaded_pred.pi_day5 - orig_pred.pi_day5)))
                drift = max(diff_d3, diff_d5)
                if drift > max_diff:
                    max_diff = drift
                if drift != 0.0:
                    raise RuntimeError(
                        f"Non-zero checkpoint round-trip drift ({drift:.3e}) for {pt_path} on gene {gid!r}."
                    )
            n_verified += 1

    return {
        "n_checkpoints_verified": n_verified,
        "max_roundtrip_diff": max_diff,
        "exact_zero_drift": max_diff == 0.0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Execute M09 Option B lean Tier 0b ablation CV and M10 manifest freeze CLI."""
    t0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    with open(args.config, "rb") as fh:
        raw_cfg = tomllib.load(fh)

    model_cfg = SeqCoordODEConfig(**raw_cfg["model"])
    baseline_cfg = BaselineFitConfig(**raw_cfg["baseline"])
    raw_paths = dict(raw_cfg["paths"])

    cohort_npz = _resolve_path(args.cohort_npz, raw_paths, "cohort_npz")
    counts_csv_path = _resolve_path(args.counts_csv, raw_paths, "counts_csv_path")
    tx2gene_path = _resolve_path(args.tx2gene, raw_paths, "tx2gene_path")
    gff_path = _resolve_path(args.gff, raw_paths, "gff_path")
    classification_path = _resolve_path(args.classification, raw_paths, "classification_path")
    fasta_path = _resolve_path(args.fasta, raw_paths, "fasta_path")
    fai_path = _resolve_path(args.fai, raw_paths, "fai_path")
    checkpoint_dir = _resolve_path(args.checkpoint_dir, raw_paths, "checkpoint_dir")
    output_dir = _resolve_path(args.output_dir, raw_paths, "output_dir")
    cv_tsv = _resolve_path(args.cv_tsv, raw_paths, "cv_tsv")
    frozen_manifest_json = _resolve_path(args.frozen_manifest_json, raw_paths, "frozen_manifest_json")

    cohort = load_layer_a_cohort(cohort_npz)
    assert_confirmation_masked(cohort)

    dev_records = [rec for rec in cohort.genes if rec.split == "development"]
    dev_txs = {tx for rec in dev_records for tx in rec.isoform_ids}
    structures_by_tx = parse_gff_structures(gff_path, target_transcripts=dev_txs)
    sqanti_rows = load_safe_sqanti_annotations(classification_path)
    tokenizer = SplicingTokenizer()

    tokenizations: dict[str, GeneTokenization] = {}
    features: dict[str, GeneFeatureBundle] = {}
    with IndexedFasta(fasta_path, fai_path) as fasta:
        for rec in dev_records:
            gene_structs = [structures_by_tx[tx] for tx in rec.isoform_ids]
            tok = tokenizer.tokenize_gene(gene_structs)
            feat = build_gene_feature_bundle(rec, tok, gene_structs, sqanti_rows, fasta)
            tokenizations[rec.gene_id] = tok
            features[rec.gene_id] = feat

    report, oof_preds, fold_map = _run_m09_tier0b_lean_ablation_cv_with_artifacts(
        cohort,
        tokenizations,
        features,
        counts_csv_path=counts_csv_path,
        tx2gene_path=tx2gene_path,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
        checkpoint_dir=checkpoint_dir,
    )

    roundtrip_audit = _verify_all_persisted_checkpoints(
        report,
        dev_records,
        fold_map,
        oof_preds,
        tokenizations,
        features,
    )

    dev_gene_ids = [rec.gene_id for rec in dev_records]
    _save_oof_predictions_npz(output_dir / "oof_predictions.npz", dev_gene_ids, fold_map, oof_preds)
    _write_cv_tsv(cv_tsv, report)

    frozen_manifest: dict[str, object] | None = None
    if not args.skip_freeze:
        frozen_manifest = freeze_m10_model_manifest(
            report,
            output_manifest_path=frozen_manifest_json,
        )

    wall_seconds = float(time.perf_counter() - t0)
    ru_max, peak_mib = _peak_rss_mib()
    summary_payload: dict[str, object] = {
        "metrics_by_model": {
            m: {h: dataclasses.asdict(hm) for h, hm in h_map.items()}
            for m, h_map in report.metrics_by_model.items()
        },
        "subgroup_metrics_by_model": {
            m: {sub: dict(vals) for sub, vals in sub_map.items()}
            for m, sub_map in report.subgroup_metrics_by_model.items()
        },
        "comparisons": {
            "lean_vs_b1_combined": _comparison_to_dict(report.lean_vs_b1_combined),
            "lean_vs_b2_combined": _comparison_to_dict(report.lean_vs_b2_combined),
            "lean_vs_b2_tier0a_combined": _comparison_to_dict(report.lean_vs_b2_tier0a_combined),
            "lean_vs_tier0a_combined": _comparison_to_dict(report.lean_vs_tier0a_combined),
            "lean_vs_full_combined": _comparison_to_dict(report.lean_vs_full_combined),
            "lean_vs_a2_lean_combined": _comparison_to_dict(report.lean_vs_a2_lean_combined),
        },
        "gate_g3_lean": dataclasses.asdict(report.gate_g3_lean),
        "gate_g3_tier0a": dataclasses.asdict(report.gate_g3_tier0a),
        "gate_g4_lean": {
            **dataclasses.asdict(report.gate_g4_lean),
            "delta_unk_mae_ci95": list(report.gate_g4_lean.delta_unk_mae_ci95),
            "s3_delta_mae_ci95": list(report.gate_g4_lean.s3_delta_mae_ci95),
        },
        "gate_g4_tier0a": {
            **dataclasses.asdict(report.gate_g4_tier0a),
            "delta_unk_mae_ci95": list(report.gate_g4_tier0a.delta_unk_mae_ci95),
            "s3_delta_mae_ci95": list(report.gate_g4_tier0a.s3_delta_mae_ci95),
        },
        "dm_concentration": float(report.dm_concentration),
        "checkpoint_paths_by_model": {m: list(paths) for m, paths in report.checkpoint_paths_by_model.items()},
        "checkpoint_roundtrip_audit": roundtrip_audit,
        "fold_summaries": list(report.fold_summaries),
        "frozen_manifest_skipped": bool(args.skip_freeze),
        "selected_model": frozen_manifest["selected_model"] if frozen_manifest is not None else None,
        "n_development_genes": len(dev_records),
        "n_confirmation_genes": sum(1 for rec in cohort.genes if rec.split == "confirmation"),
        "confirmation_targets_masked": cohort.confirmation_targets_masked,
        "config": {
            "model": dataclasses.asdict(model_cfg),
            "baseline": dataclasses.asdict(baseline_cfg),
            "paths": {
                "cohort_npz": str(cohort_npz),
                "counts_csv_path": str(counts_csv_path),
                "tx2gene_path": str(tx2gene_path),
                "gff_path": str(gff_path),
                "classification_path": str(classification_path),
                "fasta_path": str(fasta_path),
                "fai_path": str(fai_path),
                "checkpoint_dir": str(checkpoint_dir),
                "output_dir": str(output_dir),
                "cv_tsv": str(cv_tsv),
                "frozen_manifest_json": str(frozen_manifest_json),
            },
        },
        "provenance": {
            "source_sha256": source_hash(),
            "wall_clock_seconds": wall_seconds,
            "peak_rss_raw": ru_max,
            "peak_rss_mib": peak_mib,
        },
    }
    _write_json(output_dir / "lean_ablation_summary.json", summary_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
