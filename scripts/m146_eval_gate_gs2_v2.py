#!/usr/bin/env python3
"""M14.6 Stage 2-D `Gate G-S2 v2` Evaluation CLI (`--val-only` preflight & single-touch `test` + `Transport`).

Supports two strictly isolated modes under `D037`/`D038`/`D040`/`D045`/`D046`:
  1. `--val-only`: evaluates the frozen `IsoGemmaCisTransV2` + matched `J=0` checkpoints strictly
     on `val` (ZERO `test`, `Transport`, `confirmation_locked`, or `AlphaGenome` eval-test access),
     writing `outputs.val_report_path`.
  2. Default single-touch `test` + `Transport` evaluation:
     - **Refuses re-touch**: fails fast with `FileExistsError` if `reports/m146-gate-gs2-v2-report.json`
       already exists on disk (cryptographic `SingleTouchTestReceipt` invariant).
     - Verifies `D037`/`D038` governance, `include_nuisance_at_eval == False`, `0` scrambled genes,
       `audit_multi_axis_disjointness`, and `CPU float64 < 1e-12` `audit_v2_swap_equivariance`.
     - Fits `SignedDualKernelRetriever`, `MeanShiftBaseline`, `RhaisterBaseline`,
       `HelixStaticCisRBPBaseline`, `FlashzoiStaticBaseline`, and `Zo1IsoOperator` strictly on `train`.
     - Calibrates 5-fold cross-fit PAVA `SelectiveReliabilityHead` strictly on `val`, evaluates on `test`.
     - Loads strictly eval-only `AlphaGenome Atlas` AVI cache via
       `load_eval_only_alphagenome_cache(..., mode="eval_test")`.
     - Runs Goodarzi `A -> B -> C -> D` `run_goodarzi_causal_chain_audit` when Stage 3 `K_iso` bundle
       is present.
     - Calls `evaluate_gate_gs2_v2(...)` and atomically writes `reports/m146-gate-gs2-v2-report.json`.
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
    assert_control_bound_anchors,
    build_encode_corpus_config,
    build_multi_axis_policy,
)
from m145_eval_gate_gs2 import _load_alphagenome_eval_records, _parse_cryptic_exon_loci  # noqa: E402
from m146_build_aligned_corpus import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_aligned_corpus_split_tsv_gz,
    load_aligned_vocab,
    load_kd_efficacy_records,
    verify_m146_governance,
)
from m146_train_stage2d import (  # noqa: E402
    build_retriever_config,
    build_stage2d_kiso_kernel,
    harmonize_cis_feature_dim,
    precompute_emp_pi_map,
)

from read2iso.stage1r.capture_v2 import HierarchicalCaptureCalibrator, load_hierarchical_calibrator  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    IdentifiabilityWeightConfig,
    OpenWeightLicenseRegistry,
    Stage2DataConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    load_stage2_split_dataset,
)
from read2iso.stage2.baselines import (  # noqa: E402
    BaselineConfig,
    BaselinePrediction,
    FlashzoiStaticBaseline,
    HelixStaticCisRBPBaseline,
    MeanShiftBaseline,
    RhaisterBaseline,
)
from read2iso.stage2.encode_perturb import (  # noqa: E402
    audit_multi_axis_disjointness,
    bind_control_anchors,
    normalize_rbp_symbol,
)
from read2iso.stage2.eval_gs2 import AlphaGenomeEvalRecord  # noqa: E402
from read2iso.stage2.eval_gs2_v2 import (  # noqa: E402
    GATE_GS2_V2_SCHEMA_VERSION,
    evaluate_gate_gs2_v2,
    serialize_gate_gs2_v2_report,
)
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    PerturbationDescriptor,
    build_perturbation_descriptors,
    merge_stage2_datasets,
)
from read2iso.stage2.rebuild_corpus import (  # noqa: E402
    KdEfficacyRecord,
    TranscriptVocabMap,
    verify_transcript_vocab_alignment,
)
from read2iso.stage2.retrieval_v2 import (  # noqa: E402
    DonorRetrievalFeatures,
    IsoGemmaCisTransV2,
    SignedDualKernelRetriever,
    audit_v2_swap_equivariance,
    load_stage2d_checkpoint,
)
from read2iso.stage3.eval_gs3 import CausalChainAuditReport, run_goodarzi_causal_chain_audit  # noqa: E402
from read2iso.stage3.feedback import Zo1IsoOperator, Zo1IsoOperatorConfig  # noqa: E402

# ---------------------------------------------------------------------------
# Helpers: Schubert Loader, Checkpoint Loader, Model Predictions
# ---------------------------------------------------------------------------


def _load_optional_schubert_test(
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
    eval_cfg = cfg["eval_gs2_v2"]
    if skip_schubert or not bool(eval_cfg.get("include_schubert_test", True)):
        return None, {"status": "SKIPPED", "n_samples": 0, "n_contrasts": 0}
    if not store_root.is_dir():
        raise FileNotFoundError(f"Configured Schubert store_root does not exist: {store_root}")
    apply_cal = bool(eval_cfg.get("apply_capture_calibration", True))
    if apply_cal and not calibrator_path.is_file():
        raise FileNotFoundError(f"Configured calibrator_path not found (apply_capture_calibration=True): {calibrator_path}")
    calibrators: dict[PlatformType, HierarchicalCaptureCalibrator] | None = (
        load_hierarchical_calibrator(calibrator_path) if apply_cal else None
    )
    ident_raw = eval_cfg["identifiability"]
    data_cfg = Stage2DataConfig(
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        max_genes_per_shard=int(eval_cfg.get("schubert_max_genes_per_shard", 64)),
        max_reads_per_gene=int(eval_cfg.get("schubert_max_reads_per_gene", 128)),
        min_reads_per_gene=int(eval_cfg.get("schubert_min_reads_per_gene", 8)),
        apply_capture_calibration=apply_cal,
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
    ds = load_stage2_split_dataset(store_root, split_guard, calibrators=calibrators, config=data_cfg)
    if len(ds) == 0:
        return None, {"status": "NOT_AVAILABLE", "reason": "No test samples in store.", "n_samples": 0, "n_contrasts": 0}
    ds = bind_control_anchors(ds)
    if not gtf_path.is_file():
        raise FileNotFoundError(f"Configured gtf_path not found for D037 chromosome audit: {gtf_path}")
    ds, dropped = filter_dataset_d037_chromosomes(ds, gtf_path, split_guard)
    assert_control_bound_anchors(ds, split_label="schubert_test")
    return ds, {
        "status": "OK",
        "store_root": str(store_root),
        "n_samples": len(ds),
        "n_genes": len(ds.gene_ids()),
        "n_contrasts": len(ds.contrast_pairs),
        "d037_chrom_filtered_genes": len(dropped),
    }


def _load_v2_checkpoints(
    primary_ckpt: Path,
    marginal_ckpt: Path | None,
) -> tuple[IsoGemmaCisTransV2, str, IsoGemmaCisTransV2, dict[str, Any]]:
    primary_model, primary_manifest = load_stage2d_checkpoint(primary_ckpt, map_location="cpu")
    primary_model.eval()
    if marginal_ckpt is not None and marginal_ckpt.is_file():
        marginal_model, m_manifest = load_stage2d_checkpoint(marginal_ckpt, map_location="cpu")
        marginal_model.eval()
        return (
            primary_model,
            primary_manifest.state_sha256,
            marginal_model,
            {
                "kind": "trained_zero_delta_j_checkpoint",
                "checkpoint_path": str(marginal_ckpt),
                "checkpoint_sha256": m_manifest.state_sha256,
            },
        )
    return (
        primary_model,
        primary_manifest.state_sha256,
        primary_model,
        {
            "kind": "primary_model_zero_delta_j_projection",
            "checkpoint_path": str(primary_ckpt),
            "checkpoint_sha256": primary_manifest.state_sha256,
        },
    )


def _predict_all_models_on_split(
    *,
    dataset: Stage2Dataset,
    descriptors: Mapping[str, PerturbationDescriptor],
    donors: Mapping[tuple[str, str], DonorRetrievalFeatures],
    kd_records: Mapping[str, KdEfficacyRecord] | None,
    primary_model: IsoGemmaCisTransV2,
    marginal_model: IsoGemmaCisTransV2,
    primary_name: str,
    marginal_name: str,
    zo1_model: Zo1IsoOperator | None,
    zo1_name: str,
    baselines: Mapping[str, Any],
) -> dict[str, dict[tuple[str, str], BaselinePrediction]]:
    preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = {
        primary_name: primary_model.predict_dataset(
            dataset, descriptors, donors, kd_records=kd_records, model_name=primary_name, zero_delta_j=False
        ),
        marginal_name: marginal_model.predict_dataset(
            dataset, descriptors, donors, kd_records=kd_records, model_name=marginal_name, zero_delta_j=True
        ),
    }
    for b_name, b_model in baselines.items():
        preds[b_name] = b_model.predict_dataset(dataset, descriptors=descriptors)
    if zo1_model is not None:
        zo1_preds, _ = zo1_model.predict_dataset(dataset)
        preds[zo1_name] = zo1_preds
    return preds


def _attach_caches_to_splits(
    datasets: Mapping[str, Stage2Dataset],
    *,
    fz_path: Path,
    cg_path: Path,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
    allow_partial_cis: bool,
) -> tuple[dict[str, Stage2Dataset], CachedEmbeddingStore, dict[str, Any]]:
    if not fz_path.is_file():
        raise FileNotFoundError(f"Configured Flashzoi cis embedding cache not found: {fz_path}")
    if not cg_path.is_file():
        raise FileNotFoundError(f"Configured CellGemma trans embedding cache not found: {cg_path}")

    updated = dict(datasets)
    fz_store = CachedEmbeddingStore.load(fz_path, registry=registry)
    cov = {k: compute_cis_cache_coverage(ds, fz_store) for k, ds in updated.items()}
    for k in list(updated.keys()):
        updated[k] = harmonize_cis_feature_dim(
            apply_multi_cohort_cis_embeddings(
                updated[k], fz_store, split_guard=split_guard, strict=(not allow_partial_cis)
            ),
            int(fz_store.manifest.embedding_dim),
        )
    cg_store = CachedEmbeddingStore.load(cg_path, registry=registry)
    audit: dict[str, Any] = {
        "flashzoi_loaded": True,
        "flashzoi_path": str(fz_path),
        "flashzoi_sha256": fz_store.manifest.weights_sha256,
        "flashzoi_coverage": cov,
        "cellgemma_loaded": True,
        "cellgemma_path": str(cg_path),
        "cellgemma_sha256": cg_store.manifest.weights_sha256,
    }
    return updated, cg_store, audit


def _fit_train_baselines(
    train_ds: Stage2Dataset,
    train_descs: Mapping[str, PerturbationDescriptor],
    cfg: Mapping[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    b_raw = cfg["baselines"]
    b_cfg = BaselineConfig(
        ridge_alpha=float(b_raw["ridge_alpha"]),
        shrinkage_tau=float(b_raw["shrinkage_tau"]),
        max_abs_delta=float(b_raw["max_abs_delta"]),
        seed=int(b_raw.get("seed", seed)),
    )
    out: dict[str, Any] = {}
    for cls in (MeanShiftBaseline, RhaisterBaseline, HelixStaticCisRBPBaseline, FlashzoiStaticBaseline):
        m = cls(b_cfg).fit(train_ds, descriptors=train_descs)
        out[m.model_name] = m
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M14.6 Stage 2-D Gate G-S2 v2 Evaluation CLI (--val-only & single-touch test).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to configs/m146_stage2d.toml.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override primary IsoGemmaCisTransV2 .pt checkpoint.")
    parser.add_argument("--marginal-checkpoint", type=Path, default=None, help="Override matched J=0 MarginalOnlyAblation .pt checkpoint.")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Override M14.6 aligned corpus directory.")
    parser.add_argument("--flashzoi-cache", type=Path, default=None, help="Override Flashzoi cis cache (.npz).")
    parser.add_argument("--cellgemma-cache", type=Path, default=None, help="Override CellGemma trans cache (.npz).")
    parser.add_argument("--stage3-bundle", type=Path, default=None, help="Override M15 stage3_bundle.json path.")
    parser.add_argument("--alphagenome-cache", type=Path, default=None, help="Override strictly eval-only AlphaGenome Atlas AVI JSON cache.")
    parser.add_argument("--output-report", type=Path, default=None, help="Override output JSON report path.")
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 calibrator JSON path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--val-only", action="store_true", help="Run val preflight without touching test or writing test receipt.")
    parser.add_argument("--skip-schubert-test", action="store_true", help="Skip merging Schubert IsoPerturbBench v1 test split.")
    parser.add_argument("--skip-transport", action="store_true", help="Skip held-out K562 Transport regime evaluation.")
    parser.add_argument("--allow-partial-cis-cache", action="store_true", help="Allow partial Flashzoi cis cache coverage.")
    parser.add_argument("--min-identifiable-genes", type=int, default=None, help="Override power-gate min_identifiable_genes.")
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Override paired gene bootstrap replicates.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic evaluation seed.")
    return parser.parse_args(argv)


def _load_eval_datasets_and_audit(
    *,
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    val_only: bool,
    corpus_dir: Path,
    store_root: Path,
    calibrator_path: Path,
    gtf_path: Path,
    split_guard: Stage2SplitGuard,
    vocab: TranscriptVocabMap,
    eval_seed: int,
) -> tuple[dict[str, Stage2Dataset], dict[str, Any], dict[str, Any] | None]:
    eval_cfg = cfg["eval_gs2_v2"]
    build_cfg = build_encode_corpus_config(cfg, seed=eval_seed)
    train_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "train.tsv.gz", role="train", mode="train", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=True,
    )
    val_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "val.tsv.gz", role="val", mode="val", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=True,
    )
    splits_map: dict[str, Stage2Dataset] = {"train": train_ds, "val": val_ds}
    if val_only:
        return splits_map, {"status": "SKIPPED_VAL_ONLY"}, None

    encode_test, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "test.tsv.gz", role="test", mode="eval_test", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=True,
    )
    schubert_ds, schubert_info = _load_optional_schubert_test(
        cfg, store_root=store_root, calibrator_path=calibrator_path, gtf_path=gtf_path,
        split_guard=split_guard, cis_in_dim=build_cfg.cis_in_dim, iso_in_dim=build_cfg.iso_in_dim,
        unk_in_dim=build_cfg.unk_in_dim, skip_schubert=bool(args.skip_schubert_test),
    )
    test_ds = merge_stage2_datasets([encode_test, schubert_ds], split_guard=split_guard) if schubert_ds is not None else encode_test
    assert_control_bound_anchors(test_ds, split_label="test")
    policy = build_multi_axis_policy(cfg, min_train_rbps=1, min_val_rbps=1)
    split_audit = audit_multi_axis_disjointness(train_ds, val_ds, test_ds, split_guard=split_guard, policy=policy)
    if not split_audit.passed:
        raise RuntimeError(f"Multi-axis disjointness audit FAILED prior to Gate G-S2 v2: {list(split_audit.reasons)}")
    splits_map["test"] = test_ds

    transport_path = corpus_dir / "transport.tsv.gz"
    if (not args.skip_transport) and bool(eval_cfg.get("include_transport_eval", True)):
        if not transport_path.is_file():
            raise FileNotFoundError(
                f"Enabled Transport evaluation split not found: {transport_path} (pass --skip-transport to disable)"
            )
        transport_ds, _ = load_aligned_corpus_split_tsv_gz(
            transport_path, role="test", mode="eval_test", split_guard=split_guard,
            build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=True,
        )
        splits_map["transport"] = transport_ds
    return splits_map, schubert_info, asdict(split_audit)


def _fit_zo1_if_available(
    train_ds: Stage2Dataset,
    kiso_kernel: Any,
    cfg: Mapping[str, Any],
    *,
    zo1_name: str,
    eval_seed: int,
) -> Zo1IsoOperator | None:
    if kiso_kernel is None:
        return None
    z_raw = cfg["zo1_operator"]
    return Zo1IsoOperator(
        Zo1IsoOperatorConfig(
            ridge_lambda=float(z_raw["ridge_lambda"]),
            rank_r=int(z_raw["rank_r"]),
            axis_p_shrinkage_tau=float(z_raw["axis_p_shrinkage_tau"]),
            axis_c_weight=float(z_raw["axis_c_weight"]),
            axis_p_weight=float(z_raw["axis_p_weight"]),
            max_abs_delta=float(z_raw["max_abs_delta"]),
            use_basal_scaling=bool(z_raw["use_basal_scaling"]),
            seed=int(z_raw.get("seed", eval_seed)),
        ),
        kernel_name=zo1_name,
    ).fit(train_ds, kiso_kernel.isoform_rewired_kernel, kiso_kernel.gene_ids)


def _prepare_donors_and_predictions(
    *,
    cfg: Mapping[str, Any],
    val_only: bool,
    splits_map: Mapping[str, Stage2Dataset],
    descs_by_split: Mapping[str, Mapping[str, PerturbationDescriptor]],
    kd_records: Mapping[str, KdEfficacyRecord] | None,
    kiso_kernel: Any,
    primary_model: IsoGemmaCisTransV2,
    marginal_model: IsoGemmaCisTransV2,
    eval_seed: int,
) -> tuple[
    dict[tuple[str, str], DonorRetrievalFeatures],
    dict[tuple[str, str], DonorRetrievalFeatures],
    dict[str, dict[tuple[str, str], BaselinePrediction]],
    dict[tuple[str, str], BaselinePrediction],
    dict[str, dict[tuple[str, str], BaselinePrediction]] | None,
    Any,
    bool,
]:
    eval_cfg = cfg["eval_gs2_v2"]
    train_ds, val_ds = splits_map["train"], splits_map["val"]
    eval_key = "val" if val_only else "test"
    eval_ds = splits_map[eval_key]
    transport_ds = None if val_only else splits_map.get("transport")

    retriever = SignedDualKernelRetriever(build_retriever_config(cfg)).fit(
        train_ds,
        descs_by_split["train"],
        ppi_kernel=kiso_kernel.isoform_rewired_kernel if kiso_kernel is not None else None,
        ppi_gene_ids=kiso_kernel.gene_ids if kiso_kernel is not None else (),
        train_emp_pi=precompute_emp_pi_map(train_ds),
    )
    val_donors = retriever.retrieve_dataset(val_ds, descs_by_split["val"], exclude_self_pert=False)
    eval_donors = val_donors if val_only else retriever.retrieve_dataset(eval_ds, descs_by_split["test"], exclude_self_pert=False)
    transport_donors = (
        retriever.retrieve_dataset(transport_ds, descs_by_split["transport"], exclude_self_pert=False)
        if transport_ds is not None
        else None
    )

    swap_tol = float(eval_cfg.get("swap_equivariance_tol", 1e-12))
    swap_audit = audit_v2_swap_equivariance(
        primary_model, eval_ds.samples, descs_by_split[eval_key], eval_donors, kd_records=kd_records, tol=swap_tol
    )
    if not swap_audit.passed:
        raise AssertionError(f"Primary IsoGemmaCisTransV2 failed CPU float64 swap audit: {swap_audit.max_overall_err} >= {swap_tol}")

    baselines = _fit_train_baselines(train_ds, descs_by_split["train"], cfg, seed=eval_seed)
    primary_name, marginal_name, zo1_name = (
        str(eval_cfg["primary_model_name"]),
        str(eval_cfg["marginal_model_name"]),
        str(eval_cfg["zo1_model_name"]),
    )
    zo1_model = _fit_zo1_if_available(train_ds, kiso_kernel, cfg, zo1_name=zo1_name, eval_seed=eval_seed)
    eval_preds = _predict_all_models_on_split(
        dataset=eval_ds, descriptors=descs_by_split[eval_key], donors=eval_donors, kd_records=kd_records,
        primary_model=primary_model, marginal_model=marginal_model, primary_name=primary_name,
        marginal_name=marginal_name, zo1_model=zo1_model, zo1_name=zo1_name, baselines=baselines,
    )
    val_primary_preds = (
        eval_preds[primary_name]
        if val_only
        else primary_model.predict_dataset(
            val_ds, descs_by_split["val"], val_donors, kd_records=kd_records, model_name=primary_name, zero_delta_j=False
        )
    )
    transport_preds = (
        _predict_all_models_on_split(
            dataset=transport_ds, descriptors=descs_by_split["transport"], donors=transport_donors, kd_records=kd_records,
            primary_model=primary_model, marginal_model=marginal_model, primary_name=primary_name,
            marginal_name=marginal_name, zo1_model=zo1_model, zo1_name=zo1_name, baselines=baselines,
        )
        if (transport_ds is not None and transport_donors is not None)
        else None
    )
    return val_donors, eval_donors, eval_preds, val_primary_preds, transport_preds, swap_audit, (zo1_model is not None)


def _run_eval_and_build_envelope(
    *,
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    val_only: bool,
    splits_map: Mapping[str, Stage2Dataset],
    cg_store: CachedEmbeddingStore | None,
    cache_audit: Mapping[str, Any],
    corpus_dir: Path,
    s3_path: Path,
    vocab: TranscriptVocabMap,
    split_guard: Stage2SplitGuard,
    gov_summary: Mapping[str, Any],
    split_audit_dict: dict[str, Any] | None,
    schubert_info: Mapping[str, Any],
    primary_ckpt: Path,
    primary_sha: str,
    primary_model: IsoGemmaCisTransV2,
    marginal_model: IsoGemmaCisTransV2,
    marginal_source: Mapping[str, Any],
    eval_seed: int,
) -> tuple[dict[str, Any], Any, Any]:
    eval_cfg, inp_cfg = cfg["eval_gs2_v2"], cfg["inputs"]
    train_ds, val_ds = splits_map["train"], splits_map["val"]
    eval_ds = splits_map["val" if val_only else "test"]
    transport_ds = None if val_only else splits_map.get("transport")

    d_trans = int(primary_model.config.d_trans)
    descs_by_split = {
        k: build_perturbation_descriptors(
            ds.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=d_trans, pert_dim=d_trans
        )
        for k, ds in splits_map.items()
    }
    kd_path = corpus_dir / "kd_efficacy.json"
    if not kd_path.is_file():
        raise FileNotFoundError(f"Required Stage 2-D KD efficacy metadata not found: {kd_path}")
    kd_records = load_kd_efficacy_records(kd_path)
    if not s3_path.is_file():
        raise FileNotFoundError(f"Required M15 Stage 3 bundle not found: {s3_path}")
    kiso_kernel, deltas_by_gene, kiso_info = build_stage2d_kiso_kernel(
        stage3_bundle_path=s3_path, train_dataset=train_ds, vocab=vocab, cfg=cfg
    )
    val_donors, eval_donors, eval_preds, val_primary_preds, transport_preds, swap_audit, zo1_included = (
        _prepare_donors_and_predictions(
            cfg=cfg, val_only=val_only, splits_map=splits_map, descs_by_split=descs_by_split,
            kd_records=kd_records, kiso_kernel=kiso_kernel, primary_model=primary_model,
            marginal_model=marginal_model, eval_seed=eval_seed,
        )
    )

    ag_records: tuple[AlphaGenomeEvalRecord, ...] = ()
    ag_info: dict[str, Any] = {"status": "SKIPPED_VAL_ONLY", "n_records": 0}
    if not val_only:
        ag_records, ag_info = _load_alphagenome_eval_records(
            args.alphagenome_cache, resolve_repo_path(inp_cfg["alphagenome_eval_cache"])
        )
    primary_name, zo1_name = str(eval_cfg["primary_model_name"]), str(eval_cfg["zo1_model_name"])
    causal_audit: CausalChainAuditReport | None = (
        run_goodarzi_causal_chain_audit(eval_ds, eval_preds[primary_name], kiso_kernel, deltas_by_gene)
        if (kiso_kernel is not None and deltas_by_gene)
        else None
    )

    gate_v2_report = evaluate_gate_gs2_v2(
        test_dataset=eval_ds,
        predictions_by_model=eval_preds,
        primary_model_name=primary_name,
        split_guard=split_guard,
        checkpoint_path=primary_ckpt,
        checkpoint_sha256=primary_sha,
        train_contexts=frozenset(s.cell_context for s in train_ds.samples),
        train_perturbations=frozenset(normalize_rbp_symbol(s.perturbation_id) for s in train_ds.samples if not s.is_control),
        split_name=("val" if val_only else str(eval_cfg.get("split_name", "test"))),
        zo1_model_name=(zo1_name if zo1_included else None),
        donors_by_key=eval_donors,
        val_dataset=val_ds,
        val_primary_predictions=val_primary_preds,
        val_donors_by_key=val_donors,
        transport_dataset=transport_ds,
        transport_predictions_by_model=transport_preds,
        alphagenome_records=ag_records,
        cryptic_exon_loci=_parse_cryptic_exon_loci(cfg),
        causal_chain_audit=causal_audit,
        min_identifiable_genes=(
            int(args.min_identifiable_genes)
            if args.min_identifiable_genes is not None
            else int(eval_cfg.get("min_identifiable_genes", 200))
        ),
        n_bootstrap=int(args.n_bootstrap) if args.n_bootstrap is not None else int(eval_cfg.get("n_bootstrap", 2000)),
        seed=eval_seed,
    )
    payload_body: dict[str, Any] = {
        "schema_version": GATE_GS2_V2_SCHEMA_VERSION,
        "mode": "val_only_preflight" if val_only else "single_touch_test",
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "corpus_dir": str(corpus_dir),
        "vocab_sha256": vocab.vocab_sha256,
        "governance": {**gov_summary, "include_nuisance_at_eval": False, "alphagenome_cache": ag_info},
        "multi_axis_split_audit": split_audit_dict,
        "schubert_test_cohort": dict(schubert_info),
        "caches": dict(cache_audit),
        "kiso_kernel": kiso_info,
        "models": {
            "primary_model_name": primary_name,
            "primary_checkpoint_path": str(primary_ckpt),
            "primary_checkpoint_sha256": primary_sha,
            "marginal_source": dict(marginal_source),
            "zo1_included": zo1_included,
        },
        "cpu_float64_swap_audit": asdict(swap_audit),
        "gate_gs2_v2": serialize_gate_gs2_v2_report(gate_v2_report),
    }
    return payload_body, gate_v2_report, swap_audit


def _require_configured_eval_inputs(
    *,
    args: argparse.Namespace,
    eval_cfg: Mapping[str, Any],
    val_only: bool,
    manifest_path: Path,
    gtf_path: Path,
    corpus_dir: Path,
    fz_path: Path,
    cg_path: Path,
    s3_path: Path,
    primary_ckpt: Path,
    store_root: Path,
    calibrator_path: Path,
) -> None:
    """Fail fast with FileNotFoundError BEFORE touching test or writing any single-touch receipt."""
    required_files: list[tuple[str, Path]] = [
        ("manifest_path", manifest_path),
        ("gtf_path", gtf_path),
        ("aligned_vocab.json", corpus_dir / "aligned_vocab.json"),
        ("train.tsv.gz", corpus_dir / "train.tsv.gz"),
        ("val.tsv.gz", corpus_dir / "val.tsv.gz"),
        ("kd_efficacy.json", corpus_dir / "kd_efficacy.json"),
        ("flashzoi_cache_path", fz_path),
        ("cellgemma_cache_path", cg_path),
        ("stage3_bundle_path", s3_path),
        ("primary_checkpoint_path", primary_ckpt),
    ]
    if not val_only:
        required_files.append(("test.tsv.gz", corpus_dir / "test.tsv.gz"))
        if (not args.skip_transport) and bool(eval_cfg.get("include_transport_eval", True)):
            required_files.append(("transport.tsv.gz", corpus_dir / "transport.tsv.gz"))
        if (not args.skip_schubert_test) and bool(eval_cfg.get("include_schubert_test", True)):
            if not store_root.is_dir():
                raise FileNotFoundError(f"Configured IsoPerturbBench store_root not found: {store_root}")
            if bool(eval_cfg.get("apply_capture_calibration", True)):
                required_files.append(("calibrator_path", calibrator_path))

    if not corpus_dir.is_dir():
        raise FileNotFoundError(f"Configured corpus_dir not found: {corpus_dir}")
    for label, path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation input {label} not found: {path}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    gov_cfg, inp_cfg, out_cfg, eval_cfg = cfg["governance"], cfg["inputs"], cfg["outputs"], cfg["eval_gs2_v2"]
    if bool(eval_cfg.get("include_nuisance_at_eval", False)):
        raise ValueError("D040 violation: eval_gs2_v2.include_nuisance_at_eval must be false.")

    val_only = bool(args.val_only)
    output_report = resolve_cli_path(args.output_report, out_cfg, "val_report_path" if val_only else "test_report_path")
    if (not val_only) and output_report.exists():
        raise FileExistsError(
            f"SingleTouchTestReceipt guard: refusing to re-touch held-out test split because "
            f"output report already exists at {output_report}"
        )

    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    store_root = resolve_cli_path(args.store_root, gov_cfg, "store_root", require_exists_if_override=True, expect_dir=True)
    calibrator_path = resolve_cli_path(args.calibrator_path, gov_cfg, "calibrator_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    corpus_dir = resolve_cli_path(args.corpus_dir, out_cfg, "corpus_dir", require_exists_if_override=True, expect_dir=True)
    fz_path = resolve_cli_path(args.flashzoi_cache, inp_cfg, "flashzoi_cache_path", require_exists_if_override=True)
    cg_path = resolve_cli_path(args.cellgemma_cache, inp_cfg, "cellgemma_cache_path", require_exists_if_override=True)
    s3_path = resolve_cli_path(args.stage3_bundle, inp_cfg, "stage3_bundle_path", require_exists_if_override=True)
    primary_ckpt = resolve_cli_path(args.checkpoint, out_cfg, "primary_checkpoint_path", require_exists_if_override=True)
    marginal_ckpt = resolve_cli_path(args.marginal_checkpoint, out_cfg, "marginal_checkpoint_path", require_exists_if_override=True)

    _require_configured_eval_inputs(
        args=args, eval_cfg=eval_cfg, val_only=val_only, manifest_path=manifest_path, gtf_path=gtf_path,
        corpus_dir=corpus_dir, fz_path=fz_path, cg_path=cg_path, s3_path=s3_path,
        primary_ckpt=primary_ckpt, store_root=store_root, calibrator_path=calibrator_path,
    )

    registry, split_guard, gov_summary = verify_m146_governance(cfg, manifest_path, allow_test_role=(not val_only))
    primary_model, primary_sha, marginal_model, marginal_source = _load_v2_checkpoints(primary_ckpt, marginal_ckpt)
    eval_seed = int(args.seed) if args.seed is not None else int(eval_cfg["seed"])
    vocab: TranscriptVocabMap = load_aligned_vocab(corpus_dir / "aligned_vocab.json")

    splits_map, schubert_info, split_audit_dict = _load_eval_datasets_and_audit(
        args=args, cfg=cfg, val_only=val_only, corpus_dir=corpus_dir, store_root=store_root,
        calibrator_path=calibrator_path, gtf_path=gtf_path, split_guard=split_guard, vocab=vocab, eval_seed=eval_seed,
    )
    for label, ds in splits_map.items():
        ok, bad = verify_transcript_vocab_alignment(ds, vocab)
        if not ok:
            raise AssertionError(f"Vocab alignment check failed on {label}: {bad[:10]}")

    allow_partial_cis = bool(args.allow_partial_cis_cache) or bool(eval_cfg.get("allow_partial_cis_cache", True))
    splits_map, cg_store, cache_audit = _attach_caches_to_splits(
        splits_map, fz_path=fz_path, cg_path=cg_path, split_guard=split_guard, registry=registry, allow_partial_cis=allow_partial_cis
    )
    payload_body, gate_v2_report, swap_audit = _run_eval_and_build_envelope(
        args=args, cfg=cfg, val_only=val_only, splits_map=splits_map, cg_store=cg_store, cache_audit=cache_audit,
        corpus_dir=corpus_dir, s3_path=s3_path, vocab=vocab, split_guard=split_guard, gov_summary=gov_summary,
        split_audit_dict=split_audit_dict, schubert_info=schubert_info, primary_ckpt=primary_ckpt, primary_sha=primary_sha,
        primary_model=primary_model, marginal_model=marginal_model, marginal_source=marginal_source, eval_seed=eval_seed,
    )
    full_payload = {**payload_body, "envelope_sha256": canonical_json_sha256(payload_body)}
    atomic_write_json(output_report, full_payload)

    print(
        json.dumps(
            {
                "mode": payload_body["mode"],
                "overall_status": gate_v2_report.overall_status,
                "identifiable_gene_count": gate_v2_report.identifiable_gene_count,
                "identifiable_power_status": gate_v2_report.identifiable_power_status,
                "subgate_statuses": dict(gate_v2_report.canonical_gs2_report.subgate_statuses),
                "transport_included": gate_v2_report.transport_included,
                "swap_audit_passed": swap_audit.passed,
                "swap_audit_max_err": swap_audit.max_overall_err,
                "receipt_sha256": gate_v2_report.canonical_gs2_report.test_receipt.receipt_sha256,
                "report_sha256": gate_v2_report.report_sha256,
                "output_report": str(output_report),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
