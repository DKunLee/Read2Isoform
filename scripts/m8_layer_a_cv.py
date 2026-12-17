"""CLI entry point for M08 5-fold Layer A CV (Gates G2, G3, G4) and Simulations S1-S3.

Reads `configs/m8_forecast.toml` (`[model]` -> `SeqCoordODEConfig`, `[baseline]` ->
`BaselineFitConfig`, `[simulations]`, and `[paths]`), verifies `assert_confirmation_masked`
on `results/m7/layer_a_cohort.npz`, executes `run_m08_layer_a_cv` and `run_simulations_s1_s3`,
and writes `results/m8/layer_a_cv/{oof_predictions.npz, gate_g2_g3_g4_summary.json,
simulations_s1_s3.json}`, `reports/m8-layer-a-cv.tsv`, and `reports/m8-simulations-s1-s3.tsv`
(`Safeguards M8-S2, M8-S3, & M8-S4`).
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
    _M08_MODEL_ORDER,
    M08LayerACVReport,
    _run_m08_layer_a_cv_with_artifacts,
    run_simulations_s1_s3,
)
from read2iso.forecast.features import (
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
    load_safe_sqanti_annotations,
)
from read2iso.forecast.model import SeqCoordODEConfig
from read2iso.tokenizer import (
    GeneTokenization,
    SplicingTokenizer,
    load_layer_a_cohort,
    parse_gff_structures,
)

DEFAULT_CONFIG_TOML = Path("configs/m8_forecast.toml")

__all__ = [
    "DEFAULT_CONFIG_TOML",
    "build_parser",
    "main",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `m8_layer_a_cv.py`."""
    parser = argparse.ArgumentParser(
        prog="m8_layer_a_cv.py",
        description=(
            "Run deterministic M08 5-fold chromosome-grouped Layer A CV (Gates G2, G3, G4) "
            "and Dirichlet-multinomial simulations S1-S3."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_TOML,
        help="Path to M08 Layer A TOML configuration file (default: configs/m8_forecast.toml).",
    )
    parser.add_argument(
        "--cohort-npz",
        type=Path,
        default=None,
        help="Optional override for `[paths].cohort_npz`.",
    )
    parser.add_argument(
        "--counts-csv",
        type=Path,
        default=None,
        help="Optional override for `[paths].counts_csv_path`.",
    )
    parser.add_argument(
        "--tx2gene",
        type=Path,
        default=None,
        help="Optional override for `[paths].tx2gene_path`.",
    )
    parser.add_argument(
        "--gff",
        type=Path,
        default=None,
        help="Optional override for `[paths].gff_path`.",
    )
    parser.add_argument(
        "--classification",
        type=Path,
        default=None,
        help="Optional override for `[paths].classification_path`.",
    )
    parser.add_argument(
        "--fasta",
        type=Path,
        default=None,
        help="Optional override for `[paths].fasta_path`.",
    )
    parser.add_argument(
        "--fai",
        type=Path,
        default=None,
        help="Optional override for `[paths].fai_path`.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for `[paths].output_dir`.",
    )
    parser.add_argument(
        "--cv-tsv",
        type=Path,
        default=None,
        help="Optional override for `[paths].cv_tsv`.",
    )
    parser.add_argument(
        "--simulations-tsv",
        type=Path,
        default=None,
        help="Optional override for `[paths].simulations_tsv`.",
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
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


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
        "model_names": np.asarray(list(_M08_MODEL_ORDER), dtype=str),
    }
    for model_name in _M08_MODEL_ORDER:
        d3_flat = np.concatenate([oof_preds[model_name][gid].pi_day3 for gid in dev_gene_ids]).astype(np.float64)
        d5_flat = np.concatenate([oof_preds[model_name][gid].pi_day5 for gid in dev_gene_ids]).astype(np.float64)
        arrays[f"{model_name}__pi_day3_flat"] = d3_flat
        arrays[f"{model_name}__pi_day5_flat"] = d5_flat

    np.savez_compressed(path, **arrays)


def _write_cv_tsv(path: Path, report: M08LayerACVReport) -> None:
    """Write per-(model, horizon) evaluation metrics table to TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["model", *(f.name for f in dataclasses.fields(HorizonMetrics))]
    rows: list[dict[str, object]] = []
    for model_name in _M08_MODEL_ORDER:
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


def _write_simulations_tsv(path: Path, sims: Mapping[str, object]) -> None:
    """Write tidy summary TSV for Simulations S1-S3."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["simulation", "regime", "metric", "value"]
    rows: list[dict[str, object]] = []

    s1 = sims["s1"]
    assert isinstance(s1, Mapping)
    for reg_name in ("planted", "negative_control"):
        reg = s1[reg_name]
        assert isinstance(reg, Mapping)
        for k, v in reg.items():
            if not isinstance(v, (list, dict)):
                rows.append({"simulation": "S1", "regime": reg_name, "metric": k, "value": v})

    s2 = sims["s2"]
    assert isinstance(s2, Mapping)
    for sched_name, sched_dict in s2.items():
        assert isinstance(sched_dict, Mapping)
        for k, v in sched_dict.items():
            if not isinstance(v, (list, dict)):
                rows.append({"simulation": "S2", "regime": str(sched_name), "metric": k, "value": v})

    s3 = sims["s3"]
    assert isinstance(s3, Mapping)
    for k, v in s3.items():
        if not isinstance(v, (list, dict)):
            rows.append({"simulation": "S3", "regime": "vocab_dropout", "metric": k, "value": v})

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: Sequence[str] | None = None) -> int:
    """Execute M08 5-fold chromosome-grouped Layer A CV and Simulations S1-S3 CLI."""
    t0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    with open(args.config, "rb") as fh:
        raw_cfg = tomllib.load(fh)

    model_cfg = SeqCoordODEConfig(**raw_cfg["model"])
    baseline_cfg = BaselineFitConfig(**raw_cfg["baseline"])
    sim_cfg = dict(raw_cfg.get("simulations", {}))
    raw_paths = dict(raw_cfg["paths"])

    cohort_npz = _resolve_path(args.cohort_npz, raw_paths, "cohort_npz")
    counts_csv_path = _resolve_path(args.counts_csv, raw_paths, "counts_csv_path")
    tx2gene_path = _resolve_path(args.tx2gene, raw_paths, "tx2gene_path")
    gff_path = _resolve_path(args.gff, raw_paths, "gff_path")
    classification_path = _resolve_path(args.classification, raw_paths, "classification_path")
    fasta_path = _resolve_path(args.fasta, raw_paths, "fasta_path")
    fai_path = _resolve_path(args.fai, raw_paths, "fai_path")
    output_dir = _resolve_path(args.output_dir, raw_paths, "output_dir")
    cv_tsv = _resolve_path(args.cv_tsv, raw_paths, "cv_tsv")
    simulations_tsv = _resolve_path(args.simulations_tsv, raw_paths, "simulations_tsv")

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

    report, oof_preds, fold_map = _run_m08_layer_a_cv_with_artifacts(
        cohort,
        tokenizations,
        features,
        counts_csv_path=counts_csv_path,
        tx2gene_path=tx2gene_path,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
    )
    sims = run_simulations_s1_s3(
        cohort,
        tokenizations,
        features,
        model_cfg=model_cfg,
        seed=int(sim_cfg.get("seed", model_cfg.seed)),
    )

    dev_gene_ids = [rec.gene_id for rec in dev_records]
    _save_oof_predictions_npz(output_dir / "oof_predictions.npz", dev_gene_ids, fold_map, oof_preds)
    _write_cv_tsv(cv_tsv, report)
    _write_simulations_tsv(simulations_tsv, sims)
    _write_json(output_dir / "simulations_s1_s3.json", sims)

    wall_seconds = float(time.perf_counter() - t0)
    ru_max, peak_mib = _peak_rss_mib()
    g2 = report.gate_g2
    g3 = report.gate_g3
    g4 = report.gate_g4
    summary_payload = {
        "gate_g2": {
            "passed": g2.passed,
            "beats_b1": g2.beats_b1,
            "matches_or_beats_b2_gap": g2.matches_or_beats_b2_gap,
            "beats_a2_shuffled": g2.beats_a2_shuffled,
            "full_vs_b1_day3": _comparison_to_dict(g2.full_vs_b1_day3),
            "full_vs_b1_day5": _comparison_to_dict(g2.full_vs_b1_day5),
            "full_vs_b1_combined": _comparison_to_dict(g2.full_vs_b1_combined),
            "full_vs_b2_day3": _comparison_to_dict(g2.full_vs_b2_day3),
            "full_vs_b2_day5": _comparison_to_dict(g2.full_vs_b2_day5),
            "full_vs_b2_combined": _comparison_to_dict(g2.full_vs_b2_combined),
            "full_vs_b2_tier0a_combined": _comparison_to_dict(g2.full_vs_b2_tier0a_combined),
            "full_vs_a1_combined": _comparison_to_dict(g2.full_vs_a1_combined),
            "full_vs_a2_combined": _comparison_to_dict(g2.full_vs_a2_combined),
            "finite_vs_instantaneous_combined": _comparison_to_dict(g2.finite_vs_instantaneous_combined),
        },
        "gate_g3": dataclasses.asdict(g3),
        "gate_g4": {
            **dataclasses.asdict(g4),
            "delta_unk_mae_ci95": list(g4.delta_unk_mae_ci95),
            "s3_delta_mae_ci95": list(g4.s3_delta_mae_ci95),
        },
        "metrics_by_model": {
            m: {h: dataclasses.asdict(hm) for h, hm in h_map.items()}
            for m, h_map in report.metrics_by_model.items()
        },
        "dm_concentration": float(report.dm_concentration),
        "cellstate_fold_summaries": list(report.cellstate_fold_summaries),
        "fold_summaries": list(report.fold_summaries),
        "n_development_genes": len(dev_records),
        "n_confirmation_genes": sum(1 for rec in cohort.genes if rec.split == "confirmation"),
        "confirmation_targets_masked": cohort.confirmation_targets_masked,
        "config": {
            "model": dataclasses.asdict(model_cfg),
            "baseline": dataclasses.asdict(baseline_cfg),
            "simulations": sim_cfg,
            "paths": {
                "cohort_npz": str(cohort_npz),
                "counts_csv_path": str(counts_csv_path),
                "tx2gene_path": str(tx2gene_path),
                "gff_path": str(gff_path),
                "classification_path": str(classification_path),
                "fasta_path": str(fasta_path),
                "fai_path": str(fai_path),
                "output_dir": str(output_dir),
                "cv_tsv": str(cv_tsv),
                "simulations_tsv": str(simulations_tsv),
            },
        },
        "provenance": {
            "source_sha256": source_hash(),
            "wall_clock_seconds": wall_seconds,
            "peak_rss_raw": ru_max,
            "peak_rss_mib": peak_mib,
        },
    }
    _write_json(output_dir / "gate_g2_g3_g4_summary.json", summary_payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
