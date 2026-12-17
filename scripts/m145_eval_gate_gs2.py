#!/usr/bin/env python3
"""M14.5 Stage 2-C Single-Touch `test` `Gate G-S2` Evaluation CLI (`M14.5-T3`, `D037`/`D038`/`D040`/`D042`).

Executes a single-touch, `R03`-honest `Gate G-S2` evaluation on the frozen `val`-selected
Stage 2-C `IsoGemma-CisTrans` checkpoint:
  1. Verifies `D037`/`D038` governance (`allow_training_on_eval_only_outputs == False`,
     `include_nuisance_at_eval == False`, zero `confirmation_locked` access).
  2. Loads frozen `val`-selected `IsoGemmaCisTrans` and matched `J = 0` `MarginalOnlyAblation`
     checkpoints (`load_stage2_checkpoint`, SHA-256 verified) plus optional `Flashzoi` cis and
     post-LoRA `CellGemma` trans `CachedEmbeddingStore`s.
  3. Loads the M14.5 `train`/`val`/`test` corpus (and optional `Schubert` `IsoPerturbBench v1`
     `test` split with `bind_control_anchors` and `D037` chromosome filtering).
  4. Audits `audit_multi_axis_disjointness` across `(train, val, test)` (fail-fast if violated)
     and `CPU float64 < 1e-12` `audit_swap_equivariance` (fail-fast if violated).
  5. Fits `MeanShiftBaseline`, `RhaisterBaseline`, `HelixStaticCisRBPBaseline`, and
     `FlashzoiStaticBaseline` strictly on `train`.
  6. Predicts on `test` strictly with `include_nuisance=False` (`D040`).
  7. Loads strictly evaluation-only `AlphaGenome Atlas` AVI comparator cache via
     `load_eval_only_alphagenome_cache(..., mode="eval_test")`.
  8. Runs `evaluate_gate_gs2(...)`, adds honest per-cohort breakdowns (`ENCODE K562`,
     `ENCODE TARDBP/SF3B4 MoA`, `Schubert FMR1`), and atomically writes
     `reports/m145-gate-gs2-report.json` with cryptographic `SingleTouchTestReceipt` SHA-256.
"""

from __future__ import annotations

import argparse
import json
import sys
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
    atomic_write_json,
    canonical_json_sha256,
    compute_cis_cache_coverage,
    filter_dataset_d037_chromosomes,
    load_toml_config,
    resolve_cli_path,
    resolve_repo_path,
)
from m145_build_perturb_corpus import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    assert_control_bound_anchors,
    build_encode_corpus_config,
    build_multi_axis_policy,
    load_corpus_split_tsv_gz,
    verify_m145_governance,
)

from read2iso.stage1r.capture_v2 import HierarchicalCaptureCalibrator, load_hierarchical_calibrator  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    GeneLayerBSample,
    IdentifiabilityWeightConfig,
    IsoGemmaCisTrans,
    OpenWeightLicenseRegistry,
    Stage2DataConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    SwapEquivarianceReport,
    audit_swap_equivariance,
    build_within_platform_contrasts,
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
from read2iso.stage2.encode_perturb import (  # noqa: E402
    audit_multi_axis_disjointness,
    bind_control_anchors,
    normalize_rbp_symbol,
)
from read2iso.stage2.eval_gs2 import (  # noqa: E402
    EVAL_ONLY_CACHE_MARKER,
    GATE_GS2_SCHEMA_VERSION,
    AlphaGenomeEvalRecord,
    CrypticExonLocusSpec,
    EvalOnlyAlphaGenomeGuard,
    GateGS2Report,
    compute_delta_j_metrics,
    compute_normalized_recovery,
    evaluate_gate_gs2,
    load_eval_only_alphagenome_cache,
)
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    PerturbationDescriptor,
    build_perturbation_descriptors,
    merge_stage2_datasets,
)

# ---------------------------------------------------------------------------
# Helpers: Cryptic Loci, Schubert Test Loading, Swap Audit, Per-Cohort Breakdown
# ---------------------------------------------------------------------------


def _parse_cryptic_exon_loci(cfg: Mapping[str, Any]) -> tuple[CrypticExonLocusSpec, ...]:
    return tuple(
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
        for item in cfg.get("cryptic_exon_loci", ())
    )


def _load_optional_schubert_test_dataset(
    cfg: Mapping[str, Any],
    *,
    store_root: Path,
    calibrator_path: Path,
    gtf_path: Path,
    split_guard: Stage2SplitGuard,
    cis_in_dim: int,
    iso_in_dim: int,
    unk_in_dim: int,
    skip_schubert: bool,
) -> tuple[Stage2Dataset | None, dict[str, Any]]:
    eval_cfg = cfg["eval_gs2"]
    if skip_schubert or not bool(eval_cfg.get("include_schubert_test", True)):
        return None, {"status": "SKIPPED", "n_samples": 0, "n_contrasts": 0}
    if not store_root.is_dir():
        return None, {"status": "NOT_AVAILABLE", "reason": f"Store root not found: {store_root}", "n_samples": 0, "n_contrasts": 0}

    calibrators: dict[PlatformType, HierarchicalCaptureCalibrator] | None = load_hierarchical_calibrator(calibrator_path) if calibrator_path.is_file() else None
    ident_raw = eval_cfg["identifiability"]
    test_data_cfg = Stage2DataConfig(
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        max_genes_per_shard=int(eval_cfg.get("schubert_max_genes_per_shard", 64)),
        max_reads_per_gene=int(eval_cfg.get("schubert_max_reads_per_gene", 128)),
        min_reads_per_gene=int(eval_cfg.get("schubert_min_reads_per_gene", 8)),
        apply_capture_calibration=bool(eval_cfg.get("apply_capture_calibration", True)),
        allow_level2_calibration=bool(eval_cfg.get("allow_level2_calibration", True)),
        cis_in_dim=cis_in_dim,
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
        identifiability_config=IdentifiabilityWeightConfig(
            kappa_good=float(ident_raw["kappa_good"]),
            kappa_bad=float(ident_raw["kappa_bad"]),
            unidentifiable_weight=float(ident_raw["unidentifiable_weight"]),
            decay_power=float(ident_raw["decay_power"]),
        ),
        seed=int(eval_cfg.get("seed", 1337)),
    )
    ds = load_stage2_split_dataset(store_root, split_guard, calibrators=calibrators, config=test_data_cfg)
    if len(ds) == 0:
        return None, {"status": "NOT_AVAILABLE", "reason": "No test samples in store.", "n_samples": 0, "n_contrasts": 0}
    ds = bind_control_anchors(ds)
    ds, dropped_chrom = filter_dataset_d037_chromosomes(ds, gtf_path, split_guard)
    assert_control_bound_anchors(ds, split_label="schubert_test")
    return ds, {
        "status": "OK",
        "store_root": str(store_root),
        "n_samples": len(ds),
        "n_genes": len(ds.gene_ids()),
        "n_contrasts": len(ds.contrast_pairs),
        "d037_chrom_filtered_genes": len(dropped_chrom),
        "control_anchors_bound": True,
    }


def _pick_audit_sample(dataset: Stage2Dataset, descriptors: Mapping[str, PerturbationDescriptor]) -> tuple[GeneLayerBSample, PerturbationDescriptor]:
    candidates = sorted(
        dataset.samples,
        key=lambda s: (s.identifiability_weight > 0.0, len(s.active_pairs) > 0, int(s.b_tilde.shape[1]) > 0, not s.is_control, s.likelihoods.n_reads),
        reverse=True,
    )
    if not candidates:
        raise RuntimeError("No test samples available for CPU float64 swap equivariance audit.")
    return candidates[0], descriptors[candidates[0].sample_id]


def _audit_model_swap_cpu_f64(model: IsoGemmaCisTrans, sample: GeneLayerBSample, desc: PerturbationDescriptor, *, tol: float) -> SwapEquivarianceReport:
    model_f64 = IsoGemmaCisTrans(model.config, dtype=torch.float64)
    model_f64.load_state_dict({k: v.detach().cpu().to(dtype=torch.float64) for k, v in model.state_dict().items()}, strict=True)
    model_f64.eval()
    return audit_swap_equivariance(
        model_f64,
        sample,
        torch.from_numpy(np.ascontiguousarray(desc.cell_state_vector, dtype=np.float64)),
        torch.from_numpy(np.ascontiguousarray(desc.pert_vector, dtype=np.float64)),
        tol=tol,
    )


def _load_alphagenome_eval_records(override_path: Path | None, default_ag_path: Path) -> tuple[tuple[AlphaGenomeEvalRecord, ...], dict[str, Any]]:
    ag_guard = EvalOnlyAlphaGenomeGuard(allow_training_on_eval_only_outputs=False)
    target = resolve_repo_path(override_path) if override_path is not None else default_ag_path
    if override_path is not None and not target.is_file():
        raise FileNotFoundError(f"Explicit --alphagenome-cache file does not exist: {target}")
    if target.is_file():
        records = load_eval_only_alphagenome_cache(target, mode="eval_test", guard=ag_guard)
        return records, {"status": "LOADED", "path": str(target), "usage_policy": EVAL_ONLY_CACHE_MARKER, "n_records": len(records)}
    return (), {"status": "NOT_AVAILABLE", "path": str(target), "usage_policy": EVAL_ONLY_CACHE_MARKER, "n_records": 0}


def _empirical_probs_for_sample(sample: GeneLayerBSample) -> np.ndarray:
    emp = np.asarray(sample.likelihoods.a.sum(axis=0), dtype=np.float64).ravel()
    total = float(np.sum(emp))
    if total <= 0.0:
        return np.full(emp.shape, 1.0 / float(max(1, emp.size)), dtype=np.float64)
    p = np.clip(emp / total, 1e-12, 1.0)
    return p / float(np.sum(p))


def _jsd_between(p: np.ndarray, q: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.0)
    p_c = p_c / float(np.sum(p_c))
    q_c = np.clip(np.asarray(q, dtype=np.float64), 1e-12, 1.0)
    q_c = q_c / float(np.sum(q_c))
    m = 0.5 * (p_c + q_c)
    return max(0.0, 0.5 * float(np.sum(p_c * np.log(p_c / m))) + 0.5 * float(np.sum(q_c * np.log(q_c / m))))


def _evaluate_single_cohort(
    cohort_key: str,
    samples: Sequence[GeneLayerBSample],
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    *,
    primary_model_name: str,
    marginal_model_name: str,
    meanshift_name: str,
    rhaister_name: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    if not samples:
        return {
            "status": "NOT_AVAILABLE",
            "n_samples": 0,
            "n_identifiable_samples": 0,
            "n_contrasts": 0,
            "n_unique_genes": 0,
            "unique_rbps": [],
            "cell_contexts": [],
            "models": {},
        }

    sub_ds = Stage2Dataset(samples=list(samples), contrast_pairs=build_within_platform_contrasts(samples))
    sub_keys = {(s.sample_id, s.gene_id) for s in sub_ds.samples}
    ident_pairs = [p for p in sub_ds.contrast_pairs if float(p.treated.identifiability_weight) > 0.0]
    weights = {f"{p.treated.sample_id}::{p.gene_id}": float(p.treated.identifiability_weight) for p in ident_pairs}

    err_by_model: dict[str, dict[str, float]] = {}
    for m_name, pred_map in predictions_by_model.items():
        err_by_model[m_name] = {
            f"{p.treated.sample_id}::{p.gene_id}": _jsd_between(
                _empirical_probs_for_sample(p.treated), pred_map[(p.treated.sample_id, p.gene_id)].pi_biological
            )
            for p in ident_pairs
            if (p.treated.sample_id, p.gene_id) in pred_map
        }

    marginal_sub = {k: v for k, v in predictions_by_model[marginal_model_name].items() if k in sub_keys}
    models_out: dict[str, Any] = {}
    for m_name, pred_map in sorted(predictions_by_model.items()):
        errs = err_by_model[m_name]
        w_den = sum(weights[k] for k in errs)
        models_out[m_name] = {
            "mean_contrast_jsd": (sum(weights[k] * errs[k] for k in errs) / w_den) if w_den > 0.0 else None,
            "normalized_recovery_vs_meanshift": asdict(
                compute_normalized_recovery(
                    errs, err_by_model[meanshift_name], split_name=cohort_key, model_name=m_name, baseline_name=meanshift_name, weights=weights
                )
            )
            if errs and err_by_model.get(meanshift_name)
            else None,
            "normalized_recovery_vs_rhaister": asdict(
                compute_normalized_recovery(
                    errs, err_by_model[rhaister_name], split_name=cohort_key, model_name=m_name, baseline_name=rhaister_name, weights=weights
                )
            )
            if errs and err_by_model.get(rhaister_name)
            else None,
            "delta_j_metrics": asdict(
                compute_delta_j_metrics(
                    sub_ds,
                    {k: v for k, v in pred_map.items() if k in sub_keys},
                    model_name=m_name,
                    marginal_predictions=marginal_sub if m_name == primary_model_name else None,
                    n_bootstrap=min(n_bootstrap, 500),
                    seed=seed,
                )
            ),
        }

    return {
        "status": "OK" if ident_pairs else "NO_IDENTIFIABLE_CONTRASTS",
        "n_samples": len(sub_ds),
        "n_identifiable_samples": sum(1 for s in sub_ds.samples if float(s.identifiability_weight) > 0.0),
        "n_contrasts": len(sub_ds.contrast_pairs),
        "n_identifiable_contrasts": len(ident_pairs),
        "n_unique_genes": len(sub_ds.gene_ids()),
        "unique_rbps": sorted({normalize_rbp_symbol(s.perturbation_id) for s in sub_ds.samples if not s.is_control}),
        "cell_contexts": sorted({s.cell_context for s in sub_ds.samples}),
        "models": models_out,
    }


def _compute_per_cohort_breakdown(
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    *,
    primary_model_name: str,
    marginal_model_name: str,
    meanshift_name: str,
    rhaister_name: str,
    n_bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    buckets: dict[str, list[GeneLayerBSample]] = {"encode_k562": [], "encode_tardbp_sf3b4_moa": [], "schubert_fmr1": []}
    for sample in test_dataset.samples:
        if sample.cohort_id.strip().lower().startswith("encode"):
            key = "encode_k562" if sample.cell_context.strip().upper() == "K562" else "encode_tardbp_sf3b4_moa"
        else:
            key = "schubert_fmr1"
        buckets[key].append(sample)

    return {
        k: _evaluate_single_cohort(
            k,
            samples,
            predictions_by_model,
            primary_model_name=primary_model_name,
            marginal_model_name=marginal_model_name,
            meanshift_name=meanshift_name,
            rhaister_name=rhaister_name,
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        for k, samples in buckets.items()
    }


def _load_checkpoints(args: argparse.Namespace) -> tuple[IsoGemmaCisTrans, str, IsoGemmaCisTrans, dict[str, Any]]:
    ckpt_path = resolve_repo_path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Primary checkpoint file does not exist: {ckpt_path}")
    primary_model, primary_manifest = load_stage2_checkpoint(ckpt_path, expected_sha256=args.checkpoint_sha256, map_location="cpu")
    primary_model.eval()
    verified_sha = primary_manifest.state_sha256

    if args.marginal_checkpoint is not None:
        m_path = resolve_repo_path(args.marginal_checkpoint)
        if not m_path.is_file():
            raise FileNotFoundError(f"Explicit --marginal-checkpoint file does not exist: {m_path}")
        marginal_model, m_manifest = load_stage2_checkpoint(m_path, expected_sha256=args.marginal_checkpoint_sha256, map_location="cpu")
        marginal_model.eval()
        return (
            primary_model,
            verified_sha,
            marginal_model,
            {"kind": "trained_zero_delta_j_checkpoint", "checkpoint_path": str(m_path), "checkpoint_sha256": m_manifest.state_sha256},
        )
    return (
        primary_model,
        verified_sha,
        primary_model,
        {"kind": "primary_model_zero_delta_j_projection", "checkpoint_path": str(ckpt_path), "checkpoint_sha256": verified_sha},
    )


def _attach_optional_caches(
    args: argparse.Namespace,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    test_dataset: Stage2Dataset,
    *,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
) -> tuple[Stage2Dataset, Stage2Dataset, Stage2Dataset, CachedEmbeddingStore | None, dict[str, Any]]:
    cache_audit: dict[str, Any] = {"flashzoi_cache_loaded": False, "flashzoi_cache_coverage": None, "cellgemma_cache_loaded": False}
    if args.flashzoi_cache is not None:
        fz_path = resolve_repo_path(args.flashzoi_cache)
        if not fz_path.is_file():
            raise FileNotFoundError(f"Explicit --flashzoi-cache file does not exist: {fz_path}")
        fz_store = CachedEmbeddingStore.load(fz_path, registry=registry)
        cov = {
            "train": compute_cis_cache_coverage(train_dataset, fz_store),
            "val": compute_cis_cache_coverage(val_dataset, fz_store),
            "test": compute_cis_cache_coverage(test_dataset, fz_store),
        }
        strict_cis = not bool(args.allow_partial_cis_cache)
        train_dataset = apply_multi_cohort_cis_embeddings(train_dataset, fz_store, split_guard=split_guard, strict=strict_cis)
        val_dataset = apply_multi_cohort_cis_embeddings(val_dataset, fz_store, split_guard=split_guard, strict=strict_cis)
        test_dataset = apply_multi_cohort_cis_embeddings(test_dataset, fz_store, split_guard=split_guard, strict=strict_cis)
        cache_audit.update(
            {
                "flashzoi_cache_loaded": True,
                "flashzoi_cache_path": str(fz_path),
                "flashzoi_cache_sha256": fz_store.manifest.weights_sha256,
                "flashzoi_cache_coverage": cov,
            }
        )

    cg_store: CachedEmbeddingStore | None = None
    if args.cellgemma_cache is not None:
        cg_path = resolve_repo_path(args.cellgemma_cache)
        if not cg_path.is_file():
            raise FileNotFoundError(f"Explicit --cellgemma-cache file does not exist: {cg_path}")
        cg_store = CachedEmbeddingStore.load(cg_path, registry=registry)
        cache_audit.update({"cellgemma_cache_loaded": True, "cellgemma_cache_path": str(cg_path), "cellgemma_cache_sha256": cg_store.manifest.weights_sha256})
    return train_dataset, val_dataset, test_dataset, cg_store, cache_audit


def _serialize_gate_report(report: GateGS2Report) -> dict[str, Any]:
    return {
        "schema_version": report.schema_version,
        "overall_status": report.overall_status,
        "subgate_statuses": dict(report.subgate_statuses),
        "split_summaries": {sk: {mn: asdict(s) for mn, s in sorted(mm.items())} for sk, mm in sorted(report.split_summaries.items())},
        "paired_bootstrap_cis": [asdict(ci) for ci in report.paired_bootstrap_cis],
        "alphagenome_eval_records": [asdict(rec) for rec in report.alphagenome_eval_records],
        "cryptic_exon_loci": [asdict(loc) for loc in report.cryptic_exon_loci],
        "test_receipt": asdict(report.test_receipt),
        "notes": list(report.notes),
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M14.5 Stage 2-C Single-Touch test Gate G-S2 Evaluation CLI.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M14.5 Stage 2-C TOML config.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to frozen val-selected primary IsoGemmaCisTrans .pt checkpoint.")
    parser.add_argument("--checkpoint-sha256", type=str, default=None, help="Optional expected SHA-256 hex digest of primary checkpoint.")
    parser.add_argument("--marginal-checkpoint", type=Path, default=None, help="Optional path to trained zero_delta_j MarginalOnlyAblation .pt checkpoint.")
    parser.add_argument("--marginal-checkpoint-sha256", type=str, default=None, help="Optional expected SHA-256 hex digest of --marginal-checkpoint.")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Override M14.5 corpus directory containing train/val/test .tsv.gz.")
    parser.add_argument("--flashzoi-cache", type=Path, default=None, help="Optional verified Flashzoi cis cache (.npz).")
    parser.add_argument("--cellgemma-cache", type=Path, default=None, help="Optional verified post-LoRA CellGemma trans cache (.npz).")
    parser.add_argument("--allow-partial-cis-cache", action="store_true", help="Opt-in fallback allowing partial Flashzoi cis cache coverage.")
    parser.add_argument("--alphagenome-cache", type=Path, default=None, help="Optional path to strictly eval-only AlphaGenome Atlas AVI JSON cache.")
    parser.add_argument("--output-report", type=Path, default=None, help="Output path for reports/m145-gate-gs2-report.json.")
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root (Schubert test).")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 calibrator JSON path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--skip-schubert-test", action="store_true", help="Evaluate on M14.5 ENCODE test split without merging Schubert store.")
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Override paired gene bootstrap replicates.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic evaluation seed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    gov_cfg, ec_cfg, base_cfg_raw, eval_cfg = cfg["governance"], cfg["encode_corpus"], cfg["baselines"], cfg["eval_gs2"]
    if bool(eval_cfg.get("include_nuisance_at_eval", False)):
        raise ValueError("D040 violation: eval_gs2.include_nuisance_at_eval must be false.")

    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    store_root = resolve_cli_path(args.store_root, gov_cfg, "store_root", require_exists_if_override=True, expect_dir=True)
    calibrator_path = resolve_cli_path(args.calibrator_path, gov_cfg, "calibrator_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    corpus_dir = resolve_cli_path(args.corpus_dir, ec_cfg, "output_dir", require_exists_if_override=True, expect_dir=True)
    output_report = resolve_cli_path(args.output_report, eval_cfg, "report_path")

    registry, split_guard, gov_summary = verify_m145_governance(cfg, manifest_path, allow_test_role=True)
    policy = build_multi_axis_policy(cfg, min_train_rbps=1, min_val_rbps=1)
    primary_model, verified_sha, marginal_model, marginal_source = _load_checkpoints(args)

    eval_seed = int(args.seed) if args.seed is not None else int(eval_cfg["seed"])
    build_cfg = build_encode_corpus_config(
        cfg,
        cis_in_dim=int(primary_model.config.cis.cis_in_dim),
        iso_in_dim=int(primary_model.config.iso_in_dim),
        unk_in_dim=int(primary_model.config.unk_in_dim),
        seed=eval_seed,
    )
    train_dataset = load_corpus_split_tsv_gz(
        corpus_dir / "train.tsv.gz", role="train", mode="train", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path
    )
    val_dataset = load_corpus_split_tsv_gz(corpus_dir / "val.tsv.gz", role="val", mode="val", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path)
    encode_test = load_corpus_split_tsv_gz(
        corpus_dir / "test.tsv.gz", role="test", mode="eval_test", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path
    )

    schubert_ds, schubert_info = _load_optional_schubert_test_dataset(
        cfg,
        store_root=store_root,
        calibrator_path=calibrator_path,
        gtf_path=gtf_path,
        split_guard=split_guard,
        cis_in_dim=build_cfg.cis_in_dim,
        iso_in_dim=build_cfg.iso_in_dim,
        unk_in_dim=build_cfg.unk_in_dim,
        skip_schubert=bool(args.skip_schubert_test),
    )
    test_dataset = merge_stage2_datasets([encode_test, schubert_ds], split_guard=split_guard) if schubert_ds is not None else encode_test
    for label, ds in (("train", train_dataset), ("val", val_dataset), ("test", test_dataset)):
        assert_control_bound_anchors(ds, split_label=label)

    split_audit = audit_multi_axis_disjointness(train_dataset, val_dataset, test_dataset, split_guard=split_guard, policy=policy)
    if not split_audit.passed:
        raise RuntimeError(f"Multi-axis disjointness audit FAILED prior to Gate G-S2: {list(split_audit.reasons)}")

    train_dataset, val_dataset, test_dataset, cg_store, cache_audit = _attach_optional_caches(
        args,
        train_dataset,
        val_dataset,
        test_dataset,
        split_guard=split_guard,
        registry=registry,
    )
    state_dim, pert_dim = int(primary_model.config.trans.state_dim), int(primary_model.config.trans.pert_dim)
    train_descs = build_perturbation_descriptors(
        train_dataset.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=state_dim, pert_dim=pert_dim
    )
    test_descs = build_perturbation_descriptors(
        test_dataset.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=state_dim, pert_dim=pert_dim
    )

    swap_sample, swap_desc = _pick_audit_sample(test_dataset, test_descs)
    swap_tol = float(eval_cfg.get("swap_equivariance_tol", 1e-12))
    swap_audit = _audit_model_swap_cpu_f64(primary_model, swap_sample, swap_desc, tol=swap_tol)
    if not swap_audit.passed:
        raise AssertionError(f"Primary checkpoint failed CPU float64 swap audit: max_overall_err={swap_audit.max_overall_err} >= {swap_tol}")

    b_cfg = BaselineConfig(
        ridge_alpha=float(base_cfg_raw["ridge_alpha"]),
        shrinkage_tau=float(base_cfg_raw["shrinkage_tau"]),
        max_abs_delta=float(base_cfg_raw["max_abs_delta"]),
        seed=int(base_cfg_raw.get("seed", eval_seed)),
    )
    mean_shift = MeanShiftBaseline(b_cfg).fit(train_dataset, descriptors=train_descs)
    rhaister = RhaisterBaseline(b_cfg).fit(train_dataset, descriptors=train_descs)
    helix_static = HelixStaticCisRBPBaseline(b_cfg).fit(train_dataset, descriptors=train_descs)
    flashzoi_static = FlashzoiStaticBaseline(b_cfg).fit(train_dataset, descriptors=train_descs)

    primary_name, marginal_name = str(eval_cfg["primary_model_name"]), str(eval_cfg["marginal_model_name"])
    marginal_ablation = MarginalOnlyAblation(marginal_model, model_name=marginal_name)
    preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = {
        primary_name: predict_isogemma_dataset(primary_model, test_dataset, test_descs, model_name=primary_name, zero_delta_j=False),
        marginal_ablation.model_name: marginal_ablation.predict_dataset(test_dataset, descriptors=test_descs),
        mean_shift.model_name: mean_shift.predict_dataset(test_dataset, descriptors=test_descs),
        rhaister.model_name: rhaister.predict_dataset(test_dataset, descriptors=test_descs),
        helix_static.model_name: helix_static.predict_dataset(test_dataset, descriptors=test_descs),
        flashzoi_static.model_name: flashzoi_static.predict_dataset(test_dataset, descriptors=test_descs),
    }

    ag_records, ag_info = _load_alphagenome_eval_records(args.alphagenome_cache, resolve_repo_path(eval_cfg["alphagenome_eval_cache"]))
    n_bootstrap = int(args.n_bootstrap) if args.n_bootstrap is not None else int(eval_cfg["n_bootstrap"])
    gate_report = evaluate_gate_gs2(
        test_dataset=test_dataset,
        predictions_by_model=preds,
        primary_model_name=primary_name,
        split_guard=split_guard,
        checkpoint_path=resolve_repo_path(args.checkpoint),
        checkpoint_sha256=verified_sha,
        split_name=str(eval_cfg.get("split_name", "test")),
        alphagenome_records=ag_records,
        cryptic_exon_loci=_parse_cryptic_exon_loci(cfg),
        n_bootstrap=n_bootstrap,
        seed=eval_seed,
    )
    per_cohort = _compute_per_cohort_breakdown(
        test_dataset,
        preds,
        primary_model_name=primary_name,
        marginal_model_name=marginal_ablation.model_name,
        meanshift_name=mean_shift.model_name,
        rhaister_name=rhaister.model_name,
        n_bootstrap=n_bootstrap,
        seed=eval_seed,
    )

    report_body: dict[str, Any] = {
        "schema_version": GATE_GS2_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "corpus_dir": str(corpus_dir),
        "governance": {**gov_summary, "include_nuisance_at_eval": False, "alphagenome_cache": ag_info},
        "multi_axis_split_audit": asdict(split_audit),
        "schubert_test_cohort": schubert_info,
        "caches": cache_audit,
        "models": {
            "primary_model_name": primary_name,
            "primary_checkpoint_path": str(resolve_repo_path(args.checkpoint)),
            "primary_checkpoint_sha256": verified_sha,
            "marginal_source": marginal_source,
            "baselines_fitted_strictly_on_train": [mean_shift.model_name, rhaister.model_name, helix_static.model_name, flashzoi_static.model_name],
            "train_fit_sample_count": len(train_dataset),
            "train_fit_contrast_count": len(train_dataset.contrast_pairs),
            "val_sample_count": len(val_dataset),
            "val_contrast_count": len(val_dataset.contrast_pairs),
            "test_eval_sample_count": len(test_dataset),
            "test_eval_contrast_count": len(test_dataset.contrast_pairs),
        },
        "cpu_float64_swap_audit": asdict(swap_audit),
        "per_cohort_breakdown": per_cohort,
        "gate_gs2": _serialize_gate_report(gate_report),
    }
    report_payload = {**report_body, "report_sha256": canonical_json_sha256(report_body)}
    atomic_write_json(output_report, report_payload)

    print(
        json.dumps(
            {
                "overall_status": gate_report.overall_status,
                "subgate_statuses": dict(gate_report.subgate_statuses),
                "output_report": str(output_report),
                "report_sha256": report_payload["report_sha256"],
                "receipt_sha256": gate_report.test_receipt.receipt_sha256,
                "confirmation_locked_touched": gate_report.test_receipt.confirmation_locked_touched,
                "multi_axis_audit_passed": split_audit.passed,
                "swap_audit_passed": swap_audit.passed,
                "swap_audit_max_err": swap_audit.max_overall_err,
                "alphagenome_records": len(ag_records),
                "cohorts": {k: v["status"] for k, v in per_cohort.items()},
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
