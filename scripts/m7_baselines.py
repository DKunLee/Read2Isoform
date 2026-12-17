"""CLI entry point for M07 5-fold chromosome-grouped CV across baselines B0-B2 (Gate G1).

Reads `configs/m7_baselines.toml` (`[fit]` -> `BaselineFitConfig(**raw["fit"])` and `[paths]`)
plus `results/m7/layer_a_cohort.npz`, executes 5-fold chromosome-grouped CV on CPU, and writes
pickle-free out-of-fold predictions (`results/m7/cv_baselines/oof_predictions.npz`), metrics
and bootstrap tables (`reports/m7-baselines-cv.tsv`,
`results/m7/cv_baselines/gate_g1_summary.json`), and provenance metadata (`source_sha256`,
`config`, wall-clock seconds, peak RSS).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import resource
import sys
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from read2iso.benchmark import source_hash
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GateG1Result,
    GeneForecastPrediction,
    HorizonMetrics,
    PairedBootstrapComparison,
    _run_m07_chromosome_cv_with_artifacts,
    assert_confirmation_masked,
    paired_gene_bootstrap,
)
from read2iso.forecast.features import (
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
    load_safe_sqanti_annotations,
)
from read2iso.tokenizer import (
    GeneTokenization,
    SplicingTokenizer,
    load_layer_a_cohort,
    parse_gff_structures,
)

DEFAULT_CONFIG_TOML = Path("configs/m7_baselines.toml")
_MODEL_ORDER: tuple[str, ...] = ("B0", "B1_uniform", "B1", "B1_UNK", "B2_tier0a", "B2")
_LADDER_PAIRS: tuple[tuple[str, str], ...] = (
    ("B1_uniform", "B0"),
    ("B1", "B1_uniform"),
    ("B1_UNK", "B1"),
    ("B2_tier0a", "B1_UNK"),
    ("B2", "B2_tier0a"),
    ("B2", "B1"),
)


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `m7_baselines.py`."""
    parser = argparse.ArgumentParser(
        prog="m7_baselines.py",
        description=(
            "Run deterministic 5-fold chromosome-grouped CV across M07 baselines B0-B2 "
            "and evaluate Gate G1."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_TOML,
        help="Path to M07 TOML configuration file (default: configs/m7_baselines.toml).",
    )
    parser.add_argument(
        "--cohort-npz",
        type=Path,
        default=None,
        help="Optional override for `[paths].cohort_npz`.",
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
        "--summary-tsv",
        type=Path,
        default=None,
        help="Optional override for `[paths].summary_tsv`.",
    )
    return parser


def _resolve_path(override: Path | None, raw_paths: dict[str, object], key: str) -> Path:
    if override is not None:
        return override
    if key not in raw_paths:
        raise KeyError(f"Missing required path key {key!r} in config [paths].")
    return Path(str(raw_paths[key]))


def _save_oof_predictions_npz(
    path: Path,
    dev_gene_ids: Sequence[str],
    fold_map: dict[str, int],
    oof_preds: dict[str, dict[str, GeneForecastPrediction]],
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
        "model_names": np.asarray(list(_MODEL_ORDER), dtype=str),
    }
    for model_name in _MODEL_ORDER:
        d3_flat = np.concatenate([oof_preds[model_name][gid].pi_day3 for gid in dev_gene_ids]).astype(np.float64)
        d5_flat = np.concatenate([oof_preds[model_name][gid].pi_day5 for gid in dev_gene_ids]).astype(np.float64)
        arrays[f"{model_name}__pi_day3_flat"] = d3_flat
        arrays[f"{model_name}__pi_day5_flat"] = d5_flat

    np.savez_compressed(path, **arrays)


def _write_summary_tsv(path: Path, gate_result: GateG1Result) -> None:
    """Write per-(model, horizon) evaluation metrics table to TSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        *(f.name for f in dataclasses.fields(HorizonMetrics)),
    ]
    rows: list[dict[str, object]] = []
    for model_name in _MODEL_ORDER:
        h_map = gate_result.metrics_by_model[model_name]
        for h_name in ("day3", "day5", "combined"):
            hm = h_map[h_name]
            row: dict[str, object] = {"model": model_name}
            row.update(dataclasses.asdict(hm))
            rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _comparison_to_dict(comp: PairedBootstrapComparison) -> dict[str, object]:
    raw = dataclasses.asdict(comp)
    raw["ci95_multinomial_ll_per_read"] = list(comp.ci95_multinomial_ll_per_read)
    raw["ci95_dm_ll_per_read"] = list(comp.ci95_dm_ll_per_read)
    raw["ci95_gap_closed"] = list(comp.ci95_gap_closed)
    raw["ci95_mean_ae_all"] = list(comp.ci95_mean_ae_all)
    return raw


def _peak_rss_mib() -> tuple[int, float]:
    """Return `(ru_maxrss_raw, peak_rss_mib)` handling macOS bytes vs Linux KiB."""
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_max, float(ru_max) / (1024.0 * 1024.0)
    return ru_max, float(ru_max) / 1024.0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute M07 5-fold chromosome-grouped baseline CV CLI."""
    t0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    with open(args.config, "rb") as fh:
        raw_cfg = tomllib.load(fh)

    fit_cfg = BaselineFitConfig(**raw_cfg["fit"])
    raw_paths = dict(raw_cfg["paths"])

    cohort_npz = _resolve_path(args.cohort_npz, raw_paths, "cohort_npz")
    gff_path = _resolve_path(args.gff, raw_paths, "gff_path")
    classification_path = _resolve_path(args.classification, raw_paths, "classification_path")
    fasta_path = _resolve_path(args.fasta, raw_paths, "fasta_path")
    fai_path = _resolve_path(args.fai, raw_paths, "fai_path")
    output_dir = _resolve_path(args.output_dir, raw_paths, "output_dir")
    summary_tsv = _resolve_path(args.summary_tsv, raw_paths, "summary_tsv")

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

    gate_result, oof_preds, fold_map, common_dm_phi, fold_summaries = _run_m07_chromosome_cv_with_artifacts(
        cohort,
        tokenizations,
        features,
        fit_cfg,
    )

    ladder_comparisons: dict[str, dict[str, dict[str, object]]] = {}
    for cand, ref in _LADDER_PAIRS:
        comp_map = paired_gene_bootstrap(
            dev_records,
            oof_preds[cand],
            oof_preds[ref],
            b0_preds=oof_preds["B0"],
            candidate_name=cand,
            reference_name=ref,
            dm_concentration=common_dm_phi,
            cfg=fit_cfg,
        )
        ladder_comparisons[f"{cand}_vs_{ref}"] = {
            h_name: _comparison_to_dict(comp_map[h_name]) for h_name in ("day3", "day5", "combined")
        }

    oof_npz_path = output_dir / "oof_predictions.npz"
    dev_gene_ids = [rec.gene_id for rec in dev_records]
    _save_oof_predictions_npz(oof_npz_path, dev_gene_ids, fold_map, oof_preds)
    _write_summary_tsv(summary_tsv, gate_result)

    wall_seconds = float(time.perf_counter() - t0)
    ru_max, peak_mib = _peak_rss_mib()
    summary_payload = {
        "gate_g1_passed": gate_result.passed,
        "b2_vs_b1_day3": _comparison_to_dict(gate_result.b2_vs_b1_day3),
        "b2_vs_b1_day5": _comparison_to_dict(gate_result.b2_vs_b1_day5),
        "b2_vs_b1_combined": _comparison_to_dict(gate_result.b2_vs_b1_combined),
        "b2_vs_b2_tier0a_combined": _comparison_to_dict(gate_result.b2_vs_b2_tier0a_combined),
        "ladder_comparisons": ladder_comparisons,
        "metrics_by_model": {
            m: {h: dataclasses.asdict(hm) for h, hm in h_map.items()}
            for m, h_map in gate_result.metrics_by_model.items()
        },
        "dm_concentration": float(common_dm_phi),
        "fold_summaries": fold_summaries,
        "n_development_genes": len(dev_records),
        "n_confirmation_genes": sum(1 for rec in cohort.genes if rec.split == "confirmation"),
        "confirmation_targets_masked": cohort.confirmation_targets_masked,
        "config": {
            "fit": dataclasses.asdict(fit_cfg),
            "paths": {
                "cohort_npz": str(cohort_npz),
                "gff_path": str(gff_path),
                "classification_path": str(classification_path),
                "fasta_path": str(fasta_path),
                "fai_path": str(fai_path),
                "output_dir": str(output_dir),
                "summary_tsv": str(summary_tsv),
            },
        },
        "provenance": {
            "source_sha256": source_hash(),
            "wall_clock_seconds": wall_seconds,
            "peak_rss_raw": ru_max,
            "peak_rss_mib": peak_mib,
            "platform": sys.platform,
        },
    }

    summary_json_path = output_dir / "gate_g1_summary.json"
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_json_path, "w", encoding="utf-8") as fh:
        json.dump(summary_payload, fh, indent=2, sort_keys=False)
        fh.write("\n")

    b2_c = gate_result.metrics_by_model["B2"]["combined"]
    b1_c = gate_result.metrics_by_model["B1"]["combined"]
    print(
        f"m7_baselines: dev_genes={len(dev_records)}, gate_g1_passed={gate_result.passed}, "
        f"B1_gap={b1_c.gap_closed:.4f}, B2_gap={b2_c.gap_closed:.4f}, "
        f"dLL_comb={gate_result.b2_vs_b1_combined.delta_multinomial_ll_per_read:+.6f} "
        f"[{gate_result.b2_vs_b1_combined.ci95_multinomial_ll_per_read[0]:+.6f}, "
        f"{gate_result.b2_vs_b1_combined.ci95_multinomial_ll_per_read[1]:+.6f}], "
        f"wall={wall_seconds:.2f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
