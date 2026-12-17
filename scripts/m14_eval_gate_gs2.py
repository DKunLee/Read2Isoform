#!/usr/bin/env python3
"""M14 Stage 2-B Single-Touch `test` `Gate G-S2` Evaluation CLI (`M14-T4`, `D037`/`D038`/`D040`).

Executes a single-touch, `R03`-honest `Gate G-S2` evaluation on the frozen `val`-selected
`IsoGemma-CisTrans` checkpoint:
  1. Verifies `D037`/`D038` governance (`allow_training_on_eval_only_outputs == False`,
     zero `confirmation_locked` access).
  2. Ingests `IsoPerturbBench v1` + enabled `Longcell`, `LongBench`, and `Option A`
     (`train_tsvs` -> `train`; `test_tsvs` -> `test` strictly in `mode="eval_test"`).
  3. Fits `MeanShiftBaseline`, `RhaisterBaseline`, `HelixStaticCisRBPBaseline`, and
     `FlashzoiStaticBaseline` strictly on `train`.
  4. Evaluates `IsoGemmaCisTrans`, `MarginalOnlyAblation` (`Delta J = 0`), and all four fitted
     baselines strictly on `test` with `include_nuisance=False` (`D040`).
  5. Audits `CPU float64` `< 1e-12` swap equivariance (fail-fast if violated).
  6. Loads the strictly evaluation-only `AlphaGenome` / `Atlas` AVI comparator cache via
     `load_eval_only_alphagenome_cache(..., mode="eval_test")` when available.
  7. Calls `evaluate_gate_gs2(...)` and atomically writes the canonical JSON report including
     the cryptographic `SingleTouchTestReceipt`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from m14_prepare_features import (  # noqa: E402
    apply_multi_cohort_cis_embeddings,
    compute_cis_cache_coverage,
    filter_dataset_d037_chromosomes,
    ingest_supplementary_test,
    ingest_supplementary_train_val,
    resolve_cli_path,
    resolve_repo_path,
)

from read2iso.stage1r.bench import SplitRole  # noqa: E402
from read2iso.stage1r.capture_v2 import HierarchicalCaptureCalibrator, load_hierarchical_calibrator  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    GeneLayerBSample,
    IdentifiabilityWeightConfig,
    IsoGemmaCisTrans,
    OpenWeightLicenseRegistry,
    SplitGuardMode,
    Stage2DataConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    SwapEquivarianceReport,
    audit_swap_equivariance,
    load_stage2_checkpoint,
    load_stage2_split_dataset,
)
from read2iso.stage2.baselines import (  # noqa: E402
    BaselineConfig,
    BaselinePrediction,
    FlashzoiStaticBaseline,
    HelixStaticCisRBPBaseline,
    MarginalOnlyAblation,
    MeanShiftBaseline,
    RhaisterBaseline,
    predict_isogemma_dataset,
)
from read2iso.stage2.eval_gs2 import (  # noqa: E402
    EVAL_ONLY_CACHE_MARKER,
    GATE_GS2_SCHEMA_VERSION,
    AlphaGenomeEvalRecord,
    CrypticExonLocusSpec,
    EvalOnlyAlphaGenomeGuard,
    GateGS2Report,
    evaluate_gate_gs2,
    load_eval_only_alphagenome_cache,
)
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    PerturbationDescriptor,
    build_perturbation_descriptors,
    merge_stage2_datasets,
)

DEFAULT_CONFIG_PATH = Path("configs/m14_stage2b.toml")


def _load_toml_config(config_path: Path) -> dict[str, Any]:
    resolved = resolve_repo_path(config_path)
    with resolved.open("rb") as fh:
        return tomllib.load(fh)


def _canonical_json_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_write_json(output_path: Path, payload: Mapping[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _parse_cryptic_exon_loci(cfg: Mapping[str, Any]) -> tuple[CrypticExonLocusSpec, ...]:
    raw_loci = cfg.get("cryptic_exon_loci", ())
    loci: list[CrypticExonLocusSpec] = []
    for item in raw_loci:
        loci.append(
            CrypticExonLocusSpec(
                locus_id=str(item["locus_id"]),
                gene_symbol=str(item["gene_symbol"]),
                gene_id=str(item["gene_id"]),
                perturbation_id=str(item["perturbation_id"]),
                chrom=str(item["chrom"]),
                pos_1based=int(item["pos_1based"]),
                ref=str(item["ref"]),
                alt=str(item["alt"]),
                window_start_1based=int(item["window_start_1based"]),
                window_end_1based=int(item["window_end_1based"]),
                expected_direction=str(item["expected_direction"]),  # type: ignore[arg-type]
                tissue_ontology=str(item["tissue_ontology"]),
                is_d037_confirmation_chrom=bool(item.get("is_d037_confirmation_chrom", False)),
                notes=str(item.get("notes", "")),
            )
        )
    return tuple(loci)


def _build_data_config(
    cfg: Mapping[str, Any],
    *,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
    max_genes_per_shard: int | None,
    cis_in_dim: int,
    iso_in_dim: int,
    unk_in_dim: int,
) -> Stage2DataConfig:
    data_raw = cfg["data"]
    ident_raw = data_raw["identifiability"]
    ident_cfg = IdentifiabilityWeightConfig(
        kappa_good=float(ident_raw["kappa_good"]),
        kappa_bad=float(ident_raw["kappa_bad"]),
        unidentifiable_weight=float(ident_raw["unidentifiable_weight"]),
        decay_power=float(ident_raw["decay_power"]),
    )
    resolved_max_genes = (
        int(max_genes_per_shard)
        if max_genes_per_shard is not None
        else int(data_raw["max_genes_per_shard"])
    )
    return Stage2DataConfig(
        allowed_roles=allowed_roles,
        mode=mode,
        max_genes_per_shard=resolved_max_genes,
        max_reads_per_gene=int(data_raw["max_reads_per_gene"]),
        min_reads_per_gene=int(data_raw["min_reads_per_gene"]),
        apply_capture_calibration=bool(data_raw["apply_capture_calibration"]),
        allow_level2_calibration=bool(data_raw["allow_level2_calibration"]),
        cis_in_dim=cis_in_dim,
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
        identifiability_config=ident_cfg,
        seed=int(data_raw["seed"]),
    )


def _pick_audit_sample(
    dataset: Stage2Dataset,
    descriptors: Mapping[str, PerturbationDescriptor],
) -> tuple[GeneLayerBSample, PerturbationDescriptor]:
    candidates = sorted(
        dataset.samples,
        key=lambda s: (
            s.identifiability_weight > 0.0,
            len(s.active_pairs) > 0,
            int(s.b_tilde.shape[1]) > 0,
            not s.is_control,
            s.likelihoods.n_reads,
        ),
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("No test samples available for CPU float64 swap equivariance check.")
    chosen = candidates[0]
    return chosen, descriptors[chosen.sample_id]


def _audit_model_swap_cpu_f64(
    model: IsoGemmaCisTrans,
    sample: GeneLayerBSample,
    desc: PerturbationDescriptor,
    *,
    tol: float,
) -> SwapEquivarianceReport:
    model_f64 = IsoGemmaCisTrans(model.config, dtype=torch.float64)
    model_f64.load_state_dict({k: v.detach().cpu().to(dtype=torch.float64) for k, v in model.state_dict().items()}, strict=True)
    model_f64.eval()
    cell_t = torch.from_numpy(np.ascontiguousarray(desc.cell_state_vector, dtype=np.float64))
    pert_t = torch.from_numpy(np.ascontiguousarray(desc.pert_vector, dtype=np.float64))
    return audit_swap_equivariance(model_f64, sample, cell_t, pert_t, tol=tol)


def _load_alphagenome_eval_records(
    args: argparse.Namespace,
    default_ag_path: Path,
) -> tuple[tuple[AlphaGenomeEvalRecord, ...], dict[str, Any]]:
    ag_guard = EvalOnlyAlphaGenomeGuard(allow_training_on_eval_only_outputs=False)
    if args.alphagenome_cache is not None:
        ag_path = resolve_repo_path(args.alphagenome_cache)
        if not ag_path.is_file():
            raise FileNotFoundError(f"Explicit --alphagenome-cache file does not exist: {ag_path}")
        records = load_eval_only_alphagenome_cache(ag_path, mode="eval_test", guard=ag_guard)
        return records, {
            "status": "LOADED",
            "path": str(ag_path),
            "usage_policy": EVAL_ONLY_CACHE_MARKER,
            "n_records": len(records),
        }
    if default_ag_path.is_file():
        records = load_eval_only_alphagenome_cache(default_ag_path, mode="eval_test", guard=ag_guard)
        return records, {
            "status": "LOADED",
            "path": str(default_ag_path),
            "usage_policy": EVAL_ONLY_CACHE_MARKER,
            "n_records": len(records),
        }
    return (), {
        "status": "NOT_AVAILABLE",
        "path": str(default_ag_path),
        "usage_policy": EVAL_ONLY_CACHE_MARKER,
        "n_records": 0,
    }


def _load_train_and_test_datasets(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    *,
    paths: Mapping[str, Path],
    primary_model: IsoGemmaCisTrans,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator] | None,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
) -> tuple[
    Stage2Dataset,
    Stage2Dataset,
    CachedEmbeddingStore | None,
    dict[str, Any],
    dict[str, Any],
]:
    cis_in_dim = int(primary_model.config.cis.cis_in_dim)
    iso_in_dim = int(primary_model.config.iso_in_dim)
    unk_in_dim = int(primary_model.config.unk_in_dim)
    max_matrix_genes = (
        int(args.max_matrix_genes)
        if args.max_matrix_genes is not None
        else int(cfg["data"].get("max_matrix_genes", 256))
    )

    train_data_cfg = _build_data_config(
        cfg,
        allowed_roles=frozenset({"train"}),
        mode="train",
        max_genes_per_shard=args.max_genes_per_shard,
        cis_in_dim=cis_in_dim,
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
    )
    test_data_cfg = _build_data_config(
        cfg,
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        max_genes_per_shard=args.max_genes_per_shard,
        cis_in_dim=cis_in_dim,
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
    )

    train_store_ds = load_stage2_split_dataset(paths["store_root"], split_guard, calibrators=calibrators, config=train_data_cfg)
    test_store_ds = load_stage2_split_dataset(paths["store_root"], split_guard, calibrators=calibrators, config=test_data_cfg)
    if len(train_store_ds) == 0:
        raise RuntimeError(f"Zero train samples loaded for baseline fitting from {paths['store_root']}.")
    if len(test_store_ds) == 0:
        raise RuntimeError(f"Zero test samples loaded for single-touch Gate G-S2 evaluation from {paths['store_root']}.")

    supp_train_ds, _, supp_train_info = ingest_supplementary_train_val(
        cfg,
        longcell_dir=paths["longcell_dir"],
        longbench_dir=paths["longbench_dir"],
        option_a_dir=paths["option_a_dir"],
        prepared_dir=paths["output_dir"] / "prepared_tables",
        split_guard=split_guard,
        train_data_cfg=train_data_cfg,
        val_data_cfg=None,
        max_matrix_genes=max_matrix_genes,
    )
    supp_test_ds, supp_test_info = ingest_supplementary_test(
        cfg,
        option_a_dir=paths["option_a_dir"],
        split_guard=split_guard,
        test_data_cfg=test_data_cfg,
        max_matrix_genes=max_matrix_genes,
    )

    train_dataset = (
        merge_stage2_datasets([train_store_ds, *supp_train_ds], split_guard=split_guard) if supp_train_ds else train_store_ds
    )
    test_dataset = (
        merge_stage2_datasets([test_store_ds, *supp_test_ds], split_guard=split_guard) if supp_test_ds else test_store_ds
    )
    train_dataset, _ = filter_dataset_d037_chromosomes(train_dataset, paths["gtf_path"], split_guard)
    test_dataset, _ = filter_dataset_d037_chromosomes(test_dataset, paths["gtf_path"], split_guard)

    cache_audit: dict[str, Any] = {
        "flashzoi_cache_loaded": False,
        "flashzoi_cache_coverage": None,
        "cellgemma_cache_loaded": False,
    }
    if args.flashzoi_cache is not None:
        fz_path = resolve_repo_path(args.flashzoi_cache)
        if not fz_path.is_file():
            raise FileNotFoundError(f"Explicit --flashzoi-cache file does not exist: {fz_path}")
        flashzoi_store = CachedEmbeddingStore.load(fz_path, registry=registry)
        coverage = {
            "train": compute_cis_cache_coverage(train_dataset, flashzoi_store),
            "test": compute_cis_cache_coverage(test_dataset, flashzoi_store),
        }
        cache_audit["flashzoi_cache_loaded"] = True
        cache_audit["flashzoi_cache_path"] = str(fz_path)
        cache_audit["flashzoi_cache_sha256"] = flashzoi_store.manifest.weights_sha256
        cache_audit["flashzoi_cache_coverage"] = coverage
        strict_cis = not bool(args.allow_partial_cis_cache)
        train_dataset = apply_multi_cohort_cis_embeddings(train_dataset, flashzoi_store, split_guard=split_guard, strict=strict_cis)
        test_dataset = apply_multi_cohort_cis_embeddings(test_dataset, flashzoi_store, split_guard=split_guard, strict=strict_cis)

    cellgemma_store: CachedEmbeddingStore | None = None
    if args.cellgemma_cache is not None:
        cg_path = resolve_repo_path(args.cellgemma_cache)
        if not cg_path.is_file():
            raise FileNotFoundError(f"Explicit --cellgemma-cache file does not exist: {cg_path}")
        cellgemma_store = CachedEmbeddingStore.load(cg_path, registry=registry)
        cache_audit["cellgemma_cache_loaded"] = True
        cache_audit["cellgemma_cache_path"] = str(cg_path)
        cache_audit["cellgemma_cache_sha256"] = cellgemma_store.manifest.weights_sha256

    supp_summary = {**supp_train_info, "option_a_test": supp_test_info}
    return train_dataset, test_dataset, cellgemma_store, supp_summary, cache_audit


def _serialize_gate_report(report: GateGS2Report) -> dict[str, Any]:
    split_summaries_json: dict[str, dict[str, Any]] = {}
    for split_key, model_map in sorted(report.split_summaries.items()):
        split_summaries_json[split_key] = {
            model_name: asdict(summary) for model_name, summary in sorted(model_map.items())
        }
    return {
        "schema_version": report.schema_version,
        "overall_status": report.overall_status,
        "subgate_statuses": dict(report.subgate_statuses),
        "split_summaries": split_summaries_json,
        "paired_bootstrap_cis": [asdict(ci) for ci in report.paired_bootstrap_cis],
        "alphagenome_eval_records": [asdict(rec) for rec in report.alphagenome_eval_records],
        "cryptic_exon_loci": [asdict(loc) for loc in report.cryptic_exon_loci],
        "test_receipt": {
            "schema_version": report.test_receipt.schema_version,
            "evaluated_utc": report.test_receipt.evaluated_utc,
            "checkpoint_path": report.test_receipt.checkpoint_path,
            "checkpoint_sha256": report.test_receipt.checkpoint_sha256,
            "manifest_sha256": report.test_receipt.manifest_sha256,
            "test_sample_ids": list(report.test_receipt.test_sample_ids),
            "test_gene_count": report.test_receipt.test_gene_count,
            "confirmation_locked_touched": report.test_receipt.confirmation_locked_touched,
            "receipt_sha256": report.test_receipt.receipt_sha256,
        },
        "notes": list(report.notes),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-touch Gate G-S2 test evaluation CLI for frozen val-selected IsoGemma-CisTrans checkpoint.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to M14 Stage 2-B TOML config (default: configs/m14_stage2b.toml).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to frozen val-selected primary IsoGemmaCisTrans .pt checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-sha256",
        type=str,
        default=None,
        help="Expected SHA-256 hex digest of primary checkpoint weights (verified via load_stage2_checkpoint).",
    )
    parser.add_argument(
        "--marginal-checkpoint",
        type=Path,
        default=None,
        help="Optional path to trained zero_delta_j MarginalOnlyAblation .pt checkpoint.",
    )
    parser.add_argument(
        "--marginal-checkpoint-sha256",
        type=str,
        default=None,
        help="Optional expected SHA-256 hex digest of --marginal-checkpoint.",
    )
    parser.add_argument(
        "--alphagenome-cache",
        type=Path,
        default=None,
        help="Optional path to strictly eval-only AlphaGenome/Atlas JSON cache (loaded in mode='eval_test').",
    )
    parser.add_argument(
        "--output-report",
        type=Path,
        default=None,
        help="Output path for canonical Gate G-S2 JSON report (default: from config paths.gate_gs2_report_path).",
    )
    parser.add_argument("--max-genes-per-shard", type=int, default=None, help="Override max genes loaded per shard.")
    parser.add_argument("--max-matrix-genes", type=int, default=None, help="Override max genes per supplementary TSV.")
    parser.add_argument("--flashzoi-cache", type=Path, default=None, help="Optional verified Flashzoi cis cache (.npz).")
    parser.add_argument("--cellgemma-cache", type=Path, default=None, help="Optional verified CellGemma trans cache (.npz).")
    parser.add_argument(
        "--allow-partial-cis-cache",
        action="store_true",
        help="Opt-in fallback allowing partial Flashzoi cis cache coverage (default: strict=True complete coverage).",
    )
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 calibrator JSON path.")
    parser.add_argument("--longcell-dir", type=Path, default=None, help="Override persisted Longcell processed directory.")
    parser.add_argument("--longbench-counts-dir", type=Path, default=None, help="Override persisted LongBench counts directory.")
    parser.add_argument("--option-a-dir", type=Path, default=None, help="Override optional Option A processed TSV directory.")
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Override paired gene bootstrap replicates.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic evaluation seed.")
    return parser.parse_args(argv)


def _resolve_all_paths(args: argparse.Namespace, cfg: Mapping[str, Any]) -> dict[str, Path]:
    paths_cfg = cfg["paths"]
    return {
        "store_root": resolve_cli_path(args.store_root, paths_cfg, "store_root", require_exists_if_override=True, expect_dir=True),
        "manifest_path": resolve_cli_path(args.manifest_path, paths_cfg, "manifest_path", require_exists_if_override=True),
        "calibrator_path": resolve_cli_path(args.calibrator_path, paths_cfg, "calibrator_path", require_exists_if_override=True),
        "gtf_path": resolve_repo_path(paths_cfg["gtf_path"]),
        "longcell_dir": resolve_cli_path(args.longcell_dir, paths_cfg, "longcell_dir", require_exists_if_override=True, expect_dir=True),
        "longbench_dir": resolve_cli_path(
            args.longbench_counts_dir, paths_cfg, "longbench_counts_dir", require_exists_if_override=True, expect_dir=True
        ),
        "option_a_dir": resolve_cli_path(args.option_a_dir, paths_cfg, "option_a_dir", require_exists_if_override=True, expect_dir=True),
        "output_dir": resolve_repo_path(paths_cfg["output_dir"]),
        "default_ag_path": resolve_repo_path(paths_cfg["alphagenome_eval_cache_path"]),
        "output_report": resolve_cli_path(args.output_report, paths_cfg, "gate_gs2_report_path"),
    }


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = _load_toml_config(args.config)
    gov_cfg = cfg["governance"]
    base_cfg_raw = cfg["baselines"]
    eval_cfg_raw = cfg["evaluation"]

    if bool(gov_cfg["allow_training_on_eval_only_outputs"]):
        raise ValueError("D037/D038 violation: governance.allow_training_on_eval_only_outputs must be false.")

    paths = _resolve_all_paths(args, cfg)
    checkpoint_path = resolve_repo_path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Primary checkpoint file does not exist: {checkpoint_path}")

    registry = OpenWeightLicenseRegistry()
    split_guard = Stage2SplitGuard.from_manifest(paths["manifest_path"])
    split_guard.assert_roles_allowed(frozenset({"train"}), mode="train")
    split_guard.assert_roles_allowed(frozenset({"test"}), mode="eval_test")

    primary_model, primary_manifest = load_stage2_checkpoint(
        checkpoint_path,
        expected_sha256=args.checkpoint_sha256,
        map_location="cpu",
    )
    primary_model.eval()
    verified_ckpt_sha256 = primary_manifest.state_sha256

    if args.marginal_checkpoint is not None:
        marginal_ckpt_path = resolve_repo_path(args.marginal_checkpoint)
        if not marginal_ckpt_path.is_file():
            raise FileNotFoundError(f"Explicit --marginal-checkpoint file does not exist: {marginal_ckpt_path}")
        marginal_model, marginal_manifest = load_stage2_checkpoint(
            marginal_ckpt_path,
            expected_sha256=args.marginal_checkpoint_sha256,
            map_location="cpu",
        )
        marginal_model.eval()
        marginal_source = {
            "kind": "trained_zero_delta_j_checkpoint",
            "checkpoint_path": str(marginal_ckpt_path),
            "checkpoint_sha256": marginal_manifest.state_sha256,
        }
    else:
        marginal_model = primary_model
        marginal_source = {
            "kind": "primary_model_zero_delta_j_projection",
            "checkpoint_path": str(checkpoint_path),
            "checkpoint_sha256": verified_ckpt_sha256,
        }

    calibrators: dict[PlatformType, HierarchicalCaptureCalibrator] | None = None
    if paths["calibrator_path"].is_file():
        calibrators = load_hierarchical_calibrator(paths["calibrator_path"])

    train_dataset, test_dataset, cellgemma_store, supp_summary, cache_audit = _load_train_and_test_datasets(
        args,
        cfg,
        paths=paths,
        primary_model=primary_model,
        calibrators=calibrators,
        split_guard=split_guard,
        registry=registry,
    )

    state_dim = int(primary_model.config.trans.state_dim)
    pert_dim = int(primary_model.config.trans.pert_dim)
    train_descriptors = build_perturbation_descriptors(
        train_dataset.samples,
        cell_embedding_store=cellgemma_store,
        pert_embedding_store=cellgemma_store,
        state_dim=state_dim,
        pert_dim=pert_dim,
    )
    test_descriptors = build_perturbation_descriptors(
        test_dataset.samples,
        cell_embedding_store=cellgemma_store,
        pert_embedding_store=cellgemma_store,
        state_dim=state_dim,
        pert_dim=pert_dim,
    )

    eval_seed = int(args.seed) if args.seed is not None else int(eval_cfg_raw["seed"])
    baseline_cfg = BaselineConfig(
        ridge_alpha=float(base_cfg_raw["ridge_alpha"]),
        shrinkage_tau=float(base_cfg_raw["shrinkage_tau"]),
        max_abs_delta=float(base_cfg_raw["max_abs_delta"]),
        seed=int(base_cfg_raw.get("seed", eval_seed)),
    )

    mean_shift = MeanShiftBaseline(baseline_cfg).fit(train_dataset, descriptors=train_descriptors)
    rhaister = RhaisterBaseline(baseline_cfg).fit(train_dataset, descriptors=train_descriptors)
    helix_static = HelixStaticCisRBPBaseline(baseline_cfg).fit(train_dataset, descriptors=train_descriptors)
    flashzoi_static = FlashzoiStaticBaseline(baseline_cfg).fit(train_dataset, descriptors=train_descriptors)

    primary_model_name = str(eval_cfg_raw["primary_model_name"])
    marginal_model_name = str(eval_cfg_raw["marginal_model_name"])
    marginal_ablation = MarginalOnlyAblation(marginal_model, model_name=marginal_model_name)

    predictions_by_model: dict[str, dict[tuple[str, str], BaselinePrediction]] = {
        primary_model_name: predict_isogemma_dataset(
            primary_model,
            test_dataset,
            test_descriptors,
            model_name=primary_model_name,
            zero_delta_j=False,
        ),
        marginal_ablation.model_name: marginal_ablation.predict_dataset(test_dataset, descriptors=test_descriptors),
        mean_shift.model_name: mean_shift.predict_dataset(test_dataset, descriptors=test_descriptors),
        rhaister.model_name: rhaister.predict_dataset(test_dataset, descriptors=test_descriptors),
        helix_static.model_name: helix_static.predict_dataset(test_dataset, descriptors=test_descriptors),
        flashzoi_static.model_name: flashzoi_static.predict_dataset(test_dataset, descriptors=test_descriptors),
    }

    ag_records, ag_cache_info = _load_alphagenome_eval_records(args, paths["default_ag_path"])
    cryptic_loci = _parse_cryptic_exon_loci(cfg)
    n_bootstrap = int(args.n_bootstrap) if args.n_bootstrap is not None else int(eval_cfg_raw["n_bootstrap"])
    split_name = str(eval_cfg_raw.get("split_name", "test"))

    swap_sample, swap_desc = _pick_audit_sample(test_dataset, test_descriptors)
    swap_tol = float(eval_cfg_raw.get("swap_equivariance_tol", 1e-12))
    swap_audit = _audit_model_swap_cpu_f64(primary_model, swap_sample, swap_desc, tol=swap_tol)
    if not swap_audit.passed:
        raise AssertionError(
            f"Primary checkpoint failed CPU float64 swap equivariance audit on Gate G-S2: "
            f"max_overall_err={swap_audit.max_overall_err} >= {swap_tol}"
        )

    gate_report = evaluate_gate_gs2(
        test_dataset=test_dataset,
        predictions_by_model=predictions_by_model,
        primary_model_name=primary_model_name,
        split_guard=split_guard,
        checkpoint_path=checkpoint_path,
        checkpoint_sha256=verified_ckpt_sha256,
        split_name=split_name,
        alphagenome_records=ag_records,
        cryptic_exon_loci=cryptic_loci,
        n_bootstrap=n_bootstrap,
        seed=eval_seed,
    )

    report_body: dict[str, Any] = {
        "schema_version": GATE_GS2_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "governance": {
            "allow_training_on_eval_only_outputs": False,
            "confirmation_locked_touched": False,
            "include_nuisance_at_eval": False,
            "alphagenome_cache": ag_cache_info,
            "manifest_path": str(paths["manifest_path"]),
            "manifest_sha256": split_guard.manifest.manifest_sha256,
        },
        "caches": cache_audit,
        "supplementary_matrices": supp_summary,
        "models": {
            "primary_model_name": primary_model_name,
            "primary_checkpoint_path": str(checkpoint_path),
            "primary_checkpoint_sha256": verified_ckpt_sha256,
            "marginal_source": marginal_source,
            "baselines_fitted_strictly_on_train": [
                mean_shift.model_name,
                rhaister.model_name,
                helix_static.model_name,
                flashzoi_static.model_name,
            ],
            "train_fit_sample_count": len(train_dataset),
            "train_fit_contrast_count": len(train_dataset.contrast_pairs),
            "test_eval_sample_count": len(test_dataset),
            "test_eval_contrast_count": len(test_dataset.contrast_pairs),
        },
        "cpu_float64_swap_audit": asdict(swap_audit),
        "gate_gs2": _serialize_gate_report(gate_report),
    }
    report_payload: dict[str, Any] = {
        **report_body,
        "report_sha256": _canonical_json_sha256(report_body),
    }

    _atomic_write_json(paths["output_report"], report_payload)

    print(
        json.dumps(
            {
                "overall_status": gate_report.overall_status,
                "subgate_statuses": dict(gate_report.subgate_statuses),
                "output_report": str(paths["output_report"]),
                "report_sha256": report_payload["report_sha256"],
                "receipt_sha256": gate_report.test_receipt.receipt_sha256,
                "confirmation_locked_touched": gate_report.test_receipt.confirmation_locked_touched,
                "swap_audit_passed": swap_audit.passed,
                "swap_audit_max_err": swap_audit.max_overall_err,
                "alphagenome_records": len(ag_records),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
