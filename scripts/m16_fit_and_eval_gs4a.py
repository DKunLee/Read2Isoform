#!/usr/bin/env python3
"""M16 Stage 4-A Fit & Gate G-S4A Evaluation CLI (`--val-only` preflight & single-touch `test`).

Executes `R03`-honest Stage 4-A training and `Gate G-S4A` evaluation under `D037`/`D038`/`D045`/`D047`/`D048`:
  1. **Single-Touch Guard**: in default `single_touch_test` mode (without `--val-only`), immediately
     raises `SingleTouchGuardError` BEFORE any heavy compute if the target report already exists.
  2. **Strict Split Hygiene**:
     - `--val-only` NEVER opens or touches `test.tsv.gz`; loads ONLY `train.tsv.gz`, `val.tsv.gz`,
       and `transport.tsv.gz`.
     - Uses the M14.6 Stage 2-D refined CellGemma cache (`cellgemma_stage2d_refined_trans_embeddings.npz`).
     - Extracts control-only basal stats strictly from untreated controls (`is_control=True`).
     - Fits `ControlOnlyAmplitudeCalibrator` strictly on `HepG2` `train` contrasts ONLY
       (`0` `val` rows, `0` `K562` treated rows, `0` `test` rows).
  3. **End-to-End Stage 4-A Evaluation**:
     - `Stage4KineticModel.fit_and_evaluate` on the SHA-256-verified `Stage4KineticsBundle`.
     - `NmdExosomeDecayHead` out-of-sample LORO-CV on `HepG2` NMD/exosome RBPs (+ disjoint `K562`
       `test` zero-shot in `single_touch_test` mode).
     - Side-by-side `val`, `Transport` (+ `test`, `Zero_shot_c`, `Unseen_p` in `single_touch_test` mode)
       amplitude calibration metrics, `< 1e-12` swap equivariance audit, and `ORACLE_DIAGNOSTIC_ONLY`.
     - Independent `KineticsGovernanceAudit`, SHA-256 `SingleTouchTestReceipt`, and atomic JSON output.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from m14_prepare_features import (  # noqa: E402
    apply_multi_cohort_cis_embeddings,
    canonical_json_sha256,
    load_toml_config,
    resolve_repo_path,
)
from m145_build_perturb_corpus import build_encode_corpus_config  # noqa: E402
from m146_build_aligned_corpus import (  # noqa: E402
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

from read2iso import benchmark  # noqa: E402
from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage2 import OpenWeightLicenseRegistry, Stage2Dataset, Stage2SplitGuard  # noqa: E402
from read2iso.stage2.baselines import BaselineConfig, BaselinePrediction, MeanShiftBaseline  # noqa: E402
from read2iso.stage2.encode_perturb import normalize_rbp_symbol  # noqa: E402
from read2iso.stage2.eval_gs2 import (  # noqa: E402
    SingleTouchTestReceipt,
    _empirical_isoform_proportions,
    _jensen_shannon_divergence,
)
from read2iso.stage2.features import CachedEmbeddingStore, PerturbationDescriptor, build_perturbation_descriptors  # noqa: E402
from read2iso.stage2.rebuild_corpus import KdEfficacyRecord, TranscriptVocabMap, verify_transcript_vocab_alignment  # noqa: E402
from read2iso.stage2.retrieval_v2 import (  # noqa: E402
    SignedDualKernelRetriever,
    load_stage2d_checkpoint,
)
from read2iso.stage3.eval_gs3 import classify_contrast_regime  # noqa: E402
from read2iso.stage3.feedback import Zo1IsoOperator, Zo1IsoOperatorConfig  # noqa: E402
from read2iso.stage4.amplitude import (  # noqa: E402
    AmplitudeContrastRecord,
    AmplitudeSplitMetrics,
    ControlOnlyAmplitudeCalibrator,
    ControlOnlyAmplitudeConfig,
    OracleAmplitudeDiagnostic,
    audit_amplitude_swap_equivariance,
    compute_control_only_stats,
    compute_oracle_amplitude_diagnostic,
    evaluate_amplitude_predictions,
)
from read2iso.stage4.eval_gs4a import (  # noqa: E402
    GATE_GS4A_SCHEMA_VERSION,
    GateGS4AConfig,
    KineticsGovernanceAudit,
    SingleTouchGuardError,
    evaluate_gate_gs4a,
    write_single_touch_gs4a_report,
)
from read2iso.stage4.kinetics_data import (  # noqa: E402
    CHRONOS_PENTA_SEQ_LEN,
    CHRONOS_TRIA_SEQ_LEN,
    CORE_EXOSOME_DECAY_RBPS,
    CORE_NMD_RBPS,
    GSE268768_PROVENANCE_LABEL,
    NMD_EXOSOME_RBPS,
    GencodeTranscriptStructure,
    Stage4KineticsBundle,
    load_stage4_kinetics_bundle,
    parse_gencode_transcript_structures,
)
from read2iso.stage4.synthesis_decay import (  # noqa: E402
    ChronosCnnConfig,
    NmdDirectionEvalSummary,
    NmdExosomeConfig,
    ResidualKineticConfig,
    Stage4KineticModel,
    fit_predict_nmd_exosome_direction,
)

DEFAULT_CONFIG_PATH = Path("configs/m16_stage4a.toml")
_DIR_NORM_TOL: float = 1e-12


def _load_m16_toml(config_path: Path) -> dict[str, Any]:
    resolved = resolve_repo_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"M16 config file not found: {resolved}")
    with resolved.open("rb") as fh:
        return tomllib.load(fh)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="M16 Stage 4-A Fit & Gate G-S4A Evaluation CLI (--val-only preflight & single-touch test)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to configs/m16_stage4a.toml (default: configs/m16_stage4a.toml).",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Run val + Transport preflight without touching test.tsv.gz or writing a single-touch test receipt.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override for output Gate G-S4A JSON report path.",
    )
    return parser.parse_args(argv)


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _require_inputs(paths: Sequence[tuple[str, Path, bool]]) -> None:
    for label, path, is_dir in paths:
        if is_dir and not path.is_dir():
            raise FileNotFoundError(f"Required directory {label} not found: {path}")
        if (not is_dir) and not path.is_file():
            raise FileNotFoundError(f"Required file {label} not found: {path}")


def _attach_stage2d_caches(
    splits_map: Mapping[str, Stage2Dataset],
    *,
    flashzoi_path: Path,
    refined_cellgemma_path: Path,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
) -> tuple[dict[str, Stage2Dataset], CachedEmbeddingStore]:
    fz_store = CachedEmbeddingStore.load(flashzoi_path, registry=registry)
    cg_store = CachedEmbeddingStore.load(refined_cellgemma_path, registry=registry)
    updated: dict[str, Stage2Dataset] = {}
    for split_key, ds in splits_map.items():
        updated[split_key] = harmonize_cis_feature_dim(
            apply_multi_cohort_cis_embeddings(ds, fz_store, split_guard=split_guard, strict=False),
            int(fz_store.manifest.embedding_dim),
        )
    return updated, cg_store


def _load_m146_splits_and_predictions(
    *,
    m146_cfg: Mapping[str, Any],
    corpus_dir: Path,
    gtf_path: Path,
    flashzoi_path: Path,
    refined_cellgemma_path: Path,
    stage3_bundle_path: Path,
    primary_ckpt: Path,
    split_guard: Stage2SplitGuard,
    registry: OpenWeightLicenseRegistry,
    val_only: bool,
) -> tuple[
    dict[str, Stage2Dataset],
    dict[str, dict[tuple[str, str], BaselinePrediction]],
    dict[str, dict[tuple[str, str], BaselinePrediction]],
    dict[str, dict[tuple[str, str], BaselinePrediction]] | None,
    dict[str, KdEfficacyRecord],
    TranscriptVocabMap,
    str,
]:
    eval_seed = int(m146_cfg["eval_gs2_v2"].get("seed", 1337))
    build_cfg = build_encode_corpus_config(m146_cfg, seed=eval_seed)
    vocab = load_aligned_vocab(corpus_dir / "aligned_vocab.json")
    kd_records = load_kd_efficacy_records(corpus_dir / "kd_efficacy.json")

    train_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "train.tsv.gz",
        role="train",
        mode="train",
        split_guard=split_guard,
        build_cfg=build_cfg,
        fixed_vocab=vocab,
        gtf_path=gtf_path,
        restore_diagonal_identifiability=True,
    )
    val_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "val.tsv.gz",
        role="val",
        mode="val",
        split_guard=split_guard,
        build_cfg=build_cfg,
        fixed_vocab=vocab,
        gtf_path=gtf_path,
        restore_diagonal_identifiability=True,
    )
    transport_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "transport.tsv.gz",
        role="test",
        mode="eval_test",
        split_guard=split_guard,
        build_cfg=build_cfg,
        fixed_vocab=vocab,
        gtf_path=gtf_path,
        restore_diagonal_identifiability=True,
    )
    splits_map: dict[str, Stage2Dataset] = {
        "train": train_ds,
        "val": val_ds,
        "transport": transport_ds,
    }
    if not val_only:
        test_ds, _ = load_aligned_corpus_split_tsv_gz(
            corpus_dir / "test.tsv.gz",
            role="test",
            mode="eval_test",
            split_guard=split_guard,
            build_cfg=build_cfg,
            fixed_vocab=vocab,
            gtf_path=gtf_path,
            restore_diagonal_identifiability=True,
        )
        splits_map["test"] = test_ds

    for label, ds in splits_map.items():
        ok, bad = verify_transcript_vocab_alignment(ds, vocab)
        if not ok:
            raise AssertionError(f"Vocab alignment check failed on {label}: {bad[:10]}")

    splits_map, cg_store = _attach_stage2d_caches(
        splits_map,
        flashzoi_path=flashzoi_path,
        refined_cellgemma_path=refined_cellgemma_path,
        split_guard=split_guard,
        registry=registry,
    )
    primary_model, primary_manifest = load_stage2d_checkpoint(primary_ckpt, map_location="cpu")
    primary_model.eval()
    d_trans = int(primary_model.config.d_trans)

    descs_by_split: dict[str, dict[str, PerturbationDescriptor]] = {
        k: build_perturbation_descriptors(
            ds.samples,
            cell_embedding_store=cg_store,
            pert_embedding_store=cg_store,
            state_dim=d_trans,
            pert_dim=d_trans,
        )
        for k, ds in splits_map.items()
    }
    kiso_kernel, _, _ = build_stage2d_kiso_kernel(
        stage3_bundle_path=stage3_bundle_path,
        train_dataset=splits_map["train"],
        vocab=vocab,
        cfg=m146_cfg,
    )
    retriever = SignedDualKernelRetriever(build_retriever_config(m146_cfg)).fit(
        splits_map["train"],
        descs_by_split["train"],
        ppi_kernel=kiso_kernel.isoform_rewired_kernel if kiso_kernel is not None else None,
        ppi_gene_ids=kiso_kernel.gene_ids if kiso_kernel is not None else (),
        train_emp_pi=precompute_emp_pi_map(splits_map["train"]),
    )
    b_raw = m146_cfg["baselines"]
    ms_model = MeanShiftBaseline(
        BaselineConfig(
            ridge_alpha=float(b_raw["ridge_alpha"]),
            shrinkage_tau=float(b_raw["shrinkage_tau"]),
            max_abs_delta=float(b_raw["max_abs_delta"]),
            seed=int(b_raw.get("seed", eval_seed)),
        )
    ).fit(splits_map["train"], descriptors=descs_by_split["train"])

    zo1_model: Zo1IsoOperator | None = None
    if kiso_kernel is not None:
        z_raw = m146_cfg["zo1_operator"]
        zo1_model = Zo1IsoOperator(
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
            kernel_name=str(m146_cfg["eval_gs2_v2"].get("zo1_model_name", "Zo1IsoOperator")),
        ).fit(splits_map["train"], kiso_kernel.isoform_rewired_kernel, kiso_kernel.gene_ids)

    primary_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = {}
    ms_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = {}
    zo1_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] | None = {} if zo1_model is not None else None
    primary_name = str(m146_cfg["eval_gs2_v2"].get("primary_model_name", "IsoGemmaCisTransV2"))

    for split_key, ds in splits_map.items():
        donors = retriever.retrieve_dataset(
            ds,
            descs_by_split[split_key],
            exclude_self_pert=(split_key == "train"),
        )
        primary_preds[split_key] = primary_model.predict_dataset(
            ds,
            descs_by_split[split_key],
            donors,
            kd_records=kd_records,
            model_name=primary_name,
            zero_delta_j=False,
        )
        ms_preds[split_key] = ms_model.predict_dataset(ds, descriptors=descs_by_split[split_key])
        if zo1_model is not None and zo1_preds is not None:
            z_pred, _ = zo1_model.predict_dataset(ds)
            zo1_preds[split_key] = z_pred

    return splits_map, primary_preds, ms_preds, zo1_preds, kd_records, vocab, primary_manifest.state_sha256


def _extract_untreated_control_samples(datasets: Sequence[Stage2Dataset]) -> list[dict[str, object]]:
    seen: set[tuple[str, str, str]] = set()
    control_samples: list[dict[str, object]] = []
    for ds in datasets:
        for sample in ds.samples:
            if not sample.is_control:
                continue
            dedup_key = (sample.cell_context, sample.sample_id, sample.gene_id)
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            control_samples.append(
                {
                    "is_control": True,
                    "cell_context": sample.cell_context,
                    "gene_id": sample.gene_id,
                    "p_ctrl": _empirical_isoform_proportions(sample.likelihoods),
                    "total_reads": float(sample.likelihoods.n_reads),
                }
            )
    return control_samples


def _build_amplitude_records(
    ds: Stage2Dataset,
    primary_preds: Mapping[tuple[str, str], BaselinePrediction],
    ms_preds: Mapping[tuple[str, str], BaselinePrediction],
    zo1_preds: Mapping[tuple[str, str], BaselinePrediction] | None,
    *,
    fixed_regime: str | None,
    train_perts: frozenset[str],
    train_contexts: frozenset[str],
) -> list[AmplitudeContrastRecord]:
    records: list[AmplitudeContrastRecord] = []
    for pair in ds.contrast_pairs:
        t_s, c_s = pair.treated, pair.control
        key = (t_s.sample_id, t_s.gene_id)
        if key not in primary_preds or key not in ms_preds:
            continue
        anc = np.asarray(t_s.anchor_logits, dtype=np.float64)
        delta_eta = np.asarray(primary_preds[key].biological_logits, dtype=np.float64) - anc
        p_ctrl = _empirical_isoform_proportions(c_s.likelihoods)
        p_trt = _empirical_isoform_proportions(t_s.likelihoods)
        p_ms = np.asarray(ms_preds[key].pi_biological, dtype=np.float64)
        p_zo1 = (
            np.asarray(zo1_preds[key].pi_biological, dtype=np.float64)
            if (zo1_preds is not None and key in zo1_preds)
            else None
        )
        regime = (
            fixed_regime
            if fixed_regime is not None
            else classify_contrast_regime(
                t_s.perturbation_id,
                t_s.cell_context,
                train_perturbations=train_perts,
                train_cell_contexts=train_contexts,
            )
        )
        records.append(
            AmplitudeContrastRecord(
                sample_id=t_s.sample_id,
                gene_id=t_s.gene_id,
                perturbation_id=t_s.perturbation_id,
                cell_context=t_s.cell_context,
                regime=regime,
                ident_weight=float(min(t_s.identifiability_weight, c_s.identifiability_weight)),
                anchor_logits=anc,
                delta_eta=delta_eta,
                p_ctrl=p_ctrl,
                p_ms=p_ms,
                p_trt=p_trt,
                p_zo1=p_zo1,
            )
        )
    return records


def _build_nmd_records(
    datasets: Sequence[Stage2Dataset],
    primary_preds_by_ds: Sequence[Mapping[tuple[str, str], BaselinePrediction]],
    *,
    cell_context_filter: str,
    gencode_structs: Mapping[str, GencodeTranscriptStructure],
    bundle: Stage4KineticsBundle,
    kd_records: Mapping[str, KdEfficacyRecord],
) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for ds, preds in zip(datasets, primary_preds_by_ds, strict=True):
        for pair in ds.contrast_pairs:
            t_s, c_s = pair.treated, pair.control
            if t_s.cell_context != cell_context_filter:
                continue
            rbp = normalize_rbp_symbol(t_s.perturbation_id)
            if rbp not in NMD_EXOSOME_RBPS:
                continue
            key = (t_s.sample_id, t_s.gene_id)
            if key in seen or key not in preds:
                continue
            seen.add(key)

            anc = np.asarray(t_s.anchor_logits, dtype=np.float64)
            de = np.asarray(preds[key].biological_logits, dtype=np.float64) - anc
            k_len = int(de.shape[0])
            ptc_vec = np.zeros(k_len, dtype=np.float32)
            ld_vec: list[float | None] = [None] * k_len
            ls_vec: list[float | None] = [None] * k_len
            for idx, tid in enumerate(t_s.transcript_ids[:k_len]):
                base_tid = strip_ensembl_version(tid)
                struct = gencode_structs.get(base_tid)
                if struct is not None and struct.is_ptc_nmd:
                    ptc_vec[idx] = 1.0
                ld_val = bundle.tid_to_log_delta.get(tid, bundle.tid_to_log_delta.get(base_tid))
                ls_val = bundle.tid_to_log_synth.get(tid, bundle.tid_to_log_synth.get(base_tid))
                ld_vec[idx] = float(ld_val) if ld_val is not None else None
                ls_vec[idx] = float(ls_val) if ls_val is not None else None

            kd_rec = kd_records.get(t_s.sample_id)
            out.append(
                {
                    "sample_id": t_s.sample_id,
                    "gene_id": t_s.gene_id,
                    "rbp": rbp,
                    "anchor_logits": anc,
                    "delta_eta": de,
                    "p_ctrl": _empirical_isoform_proportions(c_s.likelihoods),
                    "p_trt": _empirical_isoform_proportions(t_s.likelihoods),
                    "ptc_vec": ptc_vec,
                    "log_delta_vec": ld_vec,
                    "log_synth_vec": ls_vec,
                    "is_core_nmd": rbp in CORE_NMD_RBPS,
                    "is_core_exosome": rbp in CORE_EXOSOME_DECAY_RBPS,
                    "kd_eff": float(kd_rec.kd_efficacy_score) if kd_rec is not None else 1.0,
                }
            )
    return out


def _score_nmd_predictions(
    records: Sequence[Mapping[str, object]],
    stage4_delta_etas: Mapping[tuple[str, str], np.ndarray],
    *,
    split_label: str,
    min_abs_shift: float = 0.05,
) -> NmdDirectionEvalSummary:
    if not records:
        return NmdDirectionEvalSummary(
            split_label=split_label,
            n_contrasts_all=0,
            n_contrasts_core_nmd=0,
            n_contrasts_core_exosome=0,
            raw_dir_acc_all=0.0,
            stage4_dir_acc_all=0.0,
            raw_dir_acc_core_nmd=0.0,
            stage4_dir_acc_core_nmd=0.0,
            raw_dir_acc_core_exosome=0.0,
            stage4_dir_acc_core_exosome=0.0,
            mean_jsd_raw=0.0,
            mean_jsd_stage4=0.0,
        )

    raw_all: list[float] = []
    s4_all: list[float] = []
    raw_nmd: list[float] = []
    s4_nmd: list[float] = []
    raw_exo: list[float] = []
    s4_exo: list[float] = []
    jsd_raw: list[float] = []
    jsd_s4: list[float] = []

    for rec in records:
        key = (str(rec["sample_id"]), str(rec["gene_id"]))
        if key not in stage4_delta_etas:
            raise KeyError(f"Missing Stage 4 NMD/exosome prediction for {key!r} on {split_label}.")
        anc = np.asarray(rec["anchor_logits"], dtype=np.float64)
        de_raw = np.asarray(rec["delta_eta"], dtype=np.float64)
        de_s4 = np.asarray(stage4_delta_etas[key], dtype=np.float64)
        p_ctrl = np.asarray(rec["p_ctrl"], dtype=np.float64)
        p_trt = np.asarray(rec["p_trt"], dtype=np.float64)
        ptc_vec = np.asarray(rec["ptc_vec"], dtype=np.int32)

        p_raw = _softmax_f64(anc + de_raw)
        p_s4 = _softmax_f64(anc + de_s4)
        true_dp = p_trt - p_ctrl
        raw_dp = p_raw - p_ctrl
        s4_dp = p_s4 - p_ctrl

        is_core_nmd = bool(rec["is_core_nmd"])
        is_core_exo = bool(rec["is_core_exosome"])
        for k_idx in range(len(true_dp)):
            if abs(float(true_dp[k_idx])) < min_abs_shift:
                continue
            r_hit = 1.0 if float(true_dp[k_idx] * raw_dp[k_idx]) > 0.0 else 0.0
            s_hit = 1.0 if float(true_dp[k_idx] * s4_dp[k_idx]) > 0.0 else 0.0
            raw_all.append(r_hit)
            s4_all.append(s_hit)
            if is_core_nmd and int(ptc_vec[k_idx]) == 1:
                raw_nmd.append(r_hit)
                s4_nmd.append(s_hit)
            if is_core_exo:
                raw_exo.append(r_hit)
                s4_exo.append(s_hit)
        jsd_raw.append(_jensen_shannon_divergence(p_trt, p_raw))
        jsd_s4.append(_jensen_shannon_divergence(p_trt, p_s4))

    return NmdDirectionEvalSummary(
        split_label=split_label,
        n_contrasts_all=len(raw_all),
        n_contrasts_core_nmd=len(raw_nmd),
        n_contrasts_core_exosome=len(raw_exo),
        raw_dir_acc_all=float(np.mean(raw_all)) if raw_all else 0.0,
        stage4_dir_acc_all=float(np.mean(s4_all)) if s4_all else 0.0,
        raw_dir_acc_core_nmd=float(np.mean(raw_nmd)) if raw_nmd else 0.0,
        stage4_dir_acc_core_nmd=float(np.mean(s4_nmd)) if s4_nmd else 0.0,
        raw_dir_acc_core_exosome=float(np.mean(raw_exo)) if raw_exo else 0.0,
        stage4_dir_acc_core_exosome=float(np.mean(s4_exo)) if s4_exo else 0.0,
        mean_jsd_raw=float(np.mean(jsd_raw)),
        mean_jsd_stage4=float(np.mean(jsd_s4)),
    )


def _run_nmd_evaluations(
    *,
    splits_map: Mapping[str, Stage2Dataset],
    primary_preds: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    vocab: TranscriptVocabMap,
    gtf_path: Path,
    bundle: Stage4KineticsBundle,
    kd_records: Mapping[str, KdEfficacyRecord],
    nmd_cfg: NmdExosomeConfig,
    val_only: bool,
) -> tuple[NmdDirectionEvalSummary, NmdDirectionEvalSummary | None]:
    target_tids = frozenset(
        strip_ensembl_version(tid)
        for txs in vocab.transcripts_by_gene.values()
        for tid in txs
    )
    gencode_structs = parse_gencode_transcript_structures(gtf_path, target_tids)

    hepg2_nmd = _build_nmd_records(
        [splits_map["train"], splits_map["val"]],
        [primary_preds["train"], primary_preds["val"]],
        cell_context_filter="HepG2",
        gencode_structs=gencode_structs,
        bundle=bundle,
        kd_records=kd_records,
    )
    by_rbp: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in hepg2_nmd:
        by_rbp[str(rec["rbp"])].append(rec)

    if len(by_rbp) < 2:
        raise ValueError(f"HepG2 NMD/exosome LORO-CV requires at least 2 distinct RBPs, found {len(by_rbp)}.")

    loro_preds: dict[tuple[str, str], np.ndarray] = {}
    for held_rbp in sorted(by_rbp.keys()):
        eval_fold = by_rbp[held_rbp]
        train_fold = [r for r in hepg2_nmd if str(r["rbp"]) != held_rbp]
        loro_preds.update(fit_predict_nmd_exosome_direction(train_fold, eval_fold, cfg=nmd_cfg))

    nmd_hepg2_loro = _score_nmd_predictions(hepg2_nmd, loro_preds, split_label="hepg2_loro")
    if val_only or "test" not in splits_map:
        return nmd_hepg2_loro, None

    k562_test_nmd = _build_nmd_records(
        [splits_map["test"]],
        [primary_preds["test"]],
        cell_context_filter="K562",
        gencode_structs=gencode_structs,
        bundle=bundle,
        kd_records=kd_records,
    )
    if hepg2_nmd and k562_test_nmd:
        test_preds = fit_predict_nmd_exosome_direction(hepg2_nmd, k562_test_nmd, cfg=nmd_cfg)
    else:
        test_preds = {}
    nmd_k562_test = _score_nmd_predictions(k562_test_nmd, test_preds, split_label="k562_test")
    return nmd_hepg2_loro, nmd_k562_test


def _build_gate_config(cfg: Mapping[str, Any]) -> GateGS4AConfig:
    g = cfg["gate_gs4a"]
    return GateGS4AConfig(
        min_nanonasc_spearman_3h=float(g["min_nanonasc_spearman_3h"]),
        min_nanonasc_spearman_g2m=float(g["min_nanonasc_spearman_g2m"]),
        min_actd_spearman=float(g["min_actd_spearman"]),
        min_chronos_tria_mean_spearman=float(g["min_chronos_tria_mean_spearman"]),
        min_chronos_tria_hepg2_spearman=float(g["min_chronos_tria_hepg2_spearman"]),
        min_chronos_penta_mean_spearman=float(g["min_chronos_penta_mean_spearman"]),
        max_path_violations=int(g["max_path_violations"]),
        min_nmd_loro_all_acc=float(g["min_nmd_loro_all_acc"]),
        min_nmd_loro_core_nmd_acc=float(g["min_nmd_loro_core_nmd_acc"]),
        max_amplitude_swap_err=float(g["max_amplitude_swap_err"]),
    )


def _run_stage4_kinetics(cfg: Mapping[str, Any], bundle: Stage4KineticsBundle) -> tuple[Any, Any]:
    cnn_raw = cfg["chronos_cnn"]
    kin_raw = cfg["residual_kinetic"]
    kernel_sizes = tuple(int(k) for k in cnn_raw["kernel_sizes"])
    tria_cfg = ChronosCnnConfig(
        seq_len=CHRONOS_TRIA_SEQ_LEN,
        kmer_dim=int(cnn_raw["kmer_dim"]),
        channels=int(cnn_raw["channels"]),
        kernel_sizes=kernel_sizes,
        hidden_dim=int(cnn_raw["hidden_dim"]),
        dropout=float(cnn_raw["dropout"]),
        epochs=int(cnn_raw["epochs"]),
        batch_size=int(cnn_raw["batch_size"]),
        lr=float(cnn_raw["lr"]),
        weight_decay=float(cnn_raw["weight_decay"]),
        n_seeds=int(cnn_raw["n_seeds"]),
        seed=int(cnn_raw["seed"]),
        prefer_mps=bool(cnn_raw["prefer_mps"]),
    )
    penta_cfg = ChronosCnnConfig(
        seq_len=CHRONOS_PENTA_SEQ_LEN,
        kmer_dim=int(cnn_raw["kmer_dim"]),
        channels=int(cnn_raw["channels"]),
        kernel_sizes=kernel_sizes,
        hidden_dim=int(cnn_raw["hidden_dim"]),
        dropout=float(cnn_raw["dropout"]),
        epochs=int(cnn_raw["epochs"]),
        batch_size=int(cnn_raw["batch_size"]),
        lr=float(cnn_raw["lr"]),
        weight_decay=float(cnn_raw["weight_decay"]),
        n_seeds=int(cnn_raw["n_seeds"]),
        seed=int(cnn_raw["seed"]) + 1000,
        prefer_mps=bool(cnn_raw["prefer_mps"]),
    )
    kinetic_cfg = ResidualKineticConfig(
        hidden_dim=int(kin_raw["hidden_dim"]),
        depth=int(kin_raw["depth"]),
        dropout=float(kin_raw["dropout"]),
        epochs=int(kin_raw["epochs"]),
        batch_size=int(kin_raw["batch_size"]),
        lr=float(kin_raw["lr"]),
        weight_decay=float(kin_raw["weight_decay"]),
        n_seeds=int(kin_raw["n_seeds"]),
        seed=int(kin_raw["seed"]),
    )
    model = Stage4KineticModel(tria_cfg=tria_cfg, penta_cfg=penta_cfg, kinetic_cfg=kinetic_cfg)
    chronos_eval, nanonasc_eval, _ = model.fit_and_evaluate(bundle.nanonasc, bundle.chronos)
    return chronos_eval, nanonasc_eval


def _run_amplitude_calibration(
    *,
    cfg: Mapping[str, Any],
    splits_map: Mapping[str, Stage2Dataset],
    primary_preds: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    ms_preds: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    zo1_preds: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]] | None,
    val_only: bool,
) -> tuple[
    dict[str, AmplitudeSplitMetrics],
    Any,
    tuple[OracleAmplitudeDiagnostic, ...],
    int,
    int,
]:
    amp_raw = cfg["amplitude"]
    amp_cfg = ControlOnlyAmplitudeConfig(
        ref_context=str(amp_raw["ref_context"]),
        hidden_dim=int(amp_raw["hidden_dim"]),
        epochs=int(amp_raw["epochs"]),
        lr=float(amp_raw["lr"]),
        weight_decay=float(amp_raw["weight_decay"]),
        prior_lambda=float(amp_raw["prior_lambda"]),
        gamma_min=float(amp_raw["gamma_min"]),
        gamma_max=float(amp_raw["gamma_max"]),
        seed=int(amp_raw["seed"]),
    )
    n_bootstrap = int(amp_raw.get("n_bootstrap", 2000))
    swap_tol = float(amp_raw.get("swap_tol", 1e-12))

    # Untreated control-only stats (zero treated samples ever enter compute_control_only_stats).
    # Keep fit stats strictly train-only, val/Transport stats test-free, and include test controls only on test.
    train_control_stats = compute_control_only_stats(_extract_untreated_control_samples([splits_map["train"]]))
    val_transport_control_stats = compute_control_only_stats(
        _extract_untreated_control_samples([splits_map["train"], splits_map["val"], splits_map["transport"]])
    )

    train_ds = splits_map["train"]
    train_contexts = frozenset(s.cell_context for s in train_ds.samples)
    train_perts = frozenset(normalize_rbp_symbol(s.perturbation_id) for s in train_ds.samples if not s.is_control)

    train_records = _build_amplitude_records(
        train_ds,
        primary_preds["train"],
        ms_preds["train"],
        zo1_preds["train"] if zo1_preds is not None else None,
        fixed_regime="train",
        train_perts=train_perts,
        train_contexts=train_contexts,
    )
    fit_records = [
        r for r in train_records if r.cell_context == amp_cfg.ref_context and r.regime == "train" and r.p_trt is not None
    ]
    val_rows_in_fit = sum(1 for r in fit_records if r.regime != "train")
    if val_rows_in_fit != 0:
        raise AssertionError(f"Amplitude fit hygiene violation: val_rows_in_fit={val_rows_in_fit}")

    calibrator = ControlOnlyAmplitudeCalibrator(amp_cfg).fit(fit_records, train_control_stats)
    if calibrator.k562_treated_rows_in_fit != 0:
        raise AssertionError(
            f"D047 waiver violation: k562_treated_rows_in_fit={calibrator.k562_treated_rows_in_fit} != 0"
        )

    val_records = _build_amplitude_records(
        splits_map["val"],
        primary_preds["val"],
        ms_preds["val"],
        zo1_preds["val"] if zo1_preds is not None else None,
        fixed_regime="val",
        train_perts=train_perts,
        train_contexts=train_contexts,
    )
    transport_records = _build_amplitude_records(
        splits_map["transport"],
        primary_preds["transport"],
        ms_preds["transport"],
        zo1_preds["transport"] if zo1_preds is not None else None,
        fixed_regime="Transport",
        train_perts=train_perts,
        train_contexts=train_contexts,
    )

    metrics_by_split: dict[str, AmplitudeSplitMetrics] = {}
    val_gammas = calibrator.predict_gamma(val_records, val_transport_control_stats)
    metrics_by_split["val"] = evaluate_amplitude_predictions(
        val_records, val_gammas, split_name="val", n_bootstrap=n_bootstrap, seed=amp_cfg.seed
    )
    tr_gammas = calibrator.predict_gamma(transport_records, val_transport_control_stats)
    metrics_by_split["Transport"] = evaluate_amplitude_predictions(
        transport_records, tr_gammas, split_name="Transport", n_bootstrap=n_bootstrap, seed=amp_cfg.seed
    )

    oracles: list[OracleAmplitudeDiagnostic] = [
        compute_oracle_amplitude_diagnostic(
            transport_records,
            control_only_jsd=metrics_by_split["Transport"].calibrated_jsd,
            target_context="K562",
            split_name="Transport",
        )
    ]

    audit_pool: list[AmplitudeContrastRecord] = [*val_records[:32], *transport_records[:32]]
    audit_control_stats = val_transport_control_stats
    if not val_only and "test" in splits_map:
        test_control_stats = compute_control_only_stats(
            _extract_untreated_control_samples(
                [splits_map["train"], splits_map["val"], splits_map["transport"], splits_map["test"]]
            )
        )
        test_records = _build_amplitude_records(
            splits_map["test"],
            primary_preds["test"],
            ms_preds["test"],
            zo1_preds["test"] if zo1_preds is not None else None,
            fixed_regime=None,
            train_perts=train_perts,
            train_contexts=train_contexts,
        )
        test_gammas = calibrator.predict_gamma(test_records, test_control_stats)
        metrics_by_split["test"] = evaluate_amplitude_predictions(
            test_records, test_gammas, split_name="test", n_bootstrap=n_bootstrap, seed=amp_cfg.seed
        )
        for regime_name in ("Zero_shot_c", "Unseen_p"):
            sub_records = [r for r in test_records if r.regime == regime_name]
            if sub_records:
                metrics_by_split[regime_name] = evaluate_amplitude_predictions(
                    sub_records, test_gammas, split_name=regime_name, n_bootstrap=n_bootstrap, seed=amp_cfg.seed
                )
        oracles.append(
            compute_oracle_amplitude_diagnostic(
                test_records,
                control_only_jsd=metrics_by_split["test"].calibrated_jsd,
                target_context="K562",
                split_name="test",
            )
        )
        audit_pool.extend(test_records[:32])
        audit_control_stats = test_control_stats

    swap_audit = audit_amplitude_swap_equivariance(
        calibrator,
        audit_pool,
        audit_control_stats,
        tol=swap_tol,
        seed=amp_cfg.seed,
    )
    return metrics_by_split, swap_audit, tuple(oracles), calibrator.k562_treated_rows_in_fit, val_rows_in_fit


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = _load_m16_toml(args.config)
    gov_cfg, m146_in, out_cfg = cfg["governance"], cfg["m146_inputs"], cfg["outputs"]

    val_only = bool(args.val_only)
    eval_mode: Literal["val_only", "single_touch_test"] = "val_only" if val_only else "single_touch_test"
    output_path = (
        resolve_repo_path(args.output)
        if args.output is not None
        else resolve_repo_path(out_cfg["val_report_path" if val_only else "test_report_path"])
    )

    # CRITICAL SINGLE-TOUCH GUARD: fail BEFORE loading data or running any compute.
    if eval_mode == "single_touch_test" and output_path.exists():
        raise SingleTouchGuardError(
            f"SingleTouchGuardError: refusing to re-touch held-out test split because {output_path} already exists."
        )

    if bool(gov_cfg.get("allow_training_on_eval_only_outputs", False)):
        raise ValueError("D037/D038 violation: governance.allow_training_on_eval_only_outputs must be false.")
    if bool(gov_cfg.get("include_nuisance_at_eval", False)):
        raise ValueError("D040 violation: governance.include_nuisance_at_eval must be false.")

    m146_config_path = resolve_repo_path(m146_in["m146_config_path"])
    bundle_path = resolve_repo_path(out_cfg["kinetics_bundle_json"])
    refined_cg_path = resolve_repo_path(m146_in["refined_cellgemma_cache_path"])
    fz_path = resolve_repo_path(m146_in["flashzoi_cache_path"])
    s3_path = resolve_repo_path(m146_in["stage3_bundle_path"])
    primary_ckpt = resolve_repo_path(m146_in["primary_checkpoint_path"])
    corpus_dir = resolve_repo_path(m146_in["corpus_dir"])

    m146_cfg = load_toml_config(m146_config_path)
    manifest_path = resolve_repo_path(m146_cfg["governance"]["manifest_path"])
    gtf_path = resolve_repo_path(cfg["raw_paths"]["gencode_gtf_gz"])

    required: list[tuple[str, Path, bool]] = [
        ("kinetics_bundle_json", bundle_path, False),
        ("m146_config_path", m146_config_path, False),
        ("manifest_path", manifest_path, False),
        ("gencode_gtf_gz", gtf_path, False),
        ("refined_cellgemma_cache_path", refined_cg_path, False),
        ("flashzoi_cache_path", fz_path, False),
        ("stage3_bundle_path", s3_path, False),
        ("primary_checkpoint_path", primary_ckpt, False),
        ("corpus_dir", corpus_dir, True),
        ("aligned_vocab.json", corpus_dir / "aligned_vocab.json", False),
        ("kd_efficacy.json", corpus_dir / "kd_efficacy.json", False),
        ("train.tsv.gz", corpus_dir / "train.tsv.gz", False),
        ("val.tsv.gz", corpus_dir / "val.tsv.gz", False),
        ("transport.tsv.gz", corpus_dir / "transport.tsv.gz", False),
    ]
    if not val_only:
        required.append(("test.tsv.gz", corpus_dir / "test.tsv.gz", False))
    _require_inputs(required)

    # Transport uses role="test" in M14.6 corpus tables while test.tsv.gz is strictly excluded in --val-only mode.
    registry, split_guard, gov_summary = verify_m146_governance(m146_cfg, manifest_path, allow_test_role=True)
    bundle = load_stage4_kinetics_bundle(bundle_path)

    splits_map, primary_preds, ms_preds, zo1_preds, kd_records, vocab, primary_sha = _load_m146_splits_and_predictions(
        m146_cfg=m146_cfg,
        corpus_dir=corpus_dir,
        gtf_path=gtf_path,
        flashzoi_path=fz_path,
        refined_cellgemma_path=refined_cg_path,
        stage3_bundle_path=s3_path,
        primary_ckpt=primary_ckpt,
        split_guard=split_guard,
        registry=registry,
        val_only=val_only,
    )

    chronos_eval, nanonasc_eval = _run_stage4_kinetics(cfg, bundle)

    nmd_raw = cfg["nmd_exosome"]
    nmd_cfg = NmdExosomeConfig(
        hidden_dim=int(nmd_raw["hidden_dim"]),
        dropout=float(nmd_raw["dropout"]),
        epochs=int(nmd_raw["epochs"]),
        lr=float(nmd_raw["lr"]),
        weight_decay=float(nmd_raw["weight_decay"]),
        seed=int(nmd_raw["seed"]),
    )
    nmd_hepg2_loro, nmd_k562_test = _run_nmd_evaluations(
        splits_map=splits_map,
        primary_preds=primary_preds,
        vocab=vocab,
        gtf_path=gtf_path,
        bundle=bundle,
        kd_records=kd_records,
        nmd_cfg=nmd_cfg,
        val_only=val_only,
    )

    amp_metrics, swap_audit, oracle_diags, k562_fit_rows, val_fit_rows = _run_amplitude_calibration(
        cfg=cfg,
        splits_map=splits_map,
        primary_preds=primary_preds,
        ms_preds=ms_preds,
        zo1_preds=zo1_preds,
        val_only=val_only,
    )

    actual_bench_hash = benchmark.source_hash()
    expected_bench_hash = str(gov_cfg["expected_benchmark_source_hash"])
    blocked_models = tuple(str(m) for m in gov_cfg["eval_only_blocked_models"])
    d037_touched = bool(bundle.confirmation_locked_touched) or bool(gov_summary.get("confirmation_locked_touched", False))
    gov_passed = (
        (not d037_touched)
        and (not bool(gov_cfg["allow_training_on_eval_only_outputs"]))
        and (not bool(gov_cfg["include_nuisance_at_eval"]))
        and k562_fit_rows == 0
        and val_fit_rows == 0
        and bundle.nanonasc.gse268768_provenance == GSE268768_PROVENANCE_LABEL
        and actual_bench_hash == expected_bench_hash
    )
    governance_audit = KineticsGovernanceAudit(
        d037_confirmation_locked_touched=d037_touched,
        d037_excluded_transcript_count=int(bundle.nanonasc.d037_excluded_count),
        allow_training_on_eval_only_outputs=bool(gov_cfg["allow_training_on_eval_only_outputs"]),
        eval_only_blocked_models=blocked_models,
        include_nuisance_at_eval=bool(gov_cfg["include_nuisance_at_eval"]),
        k562_treated_rows_in_amplitude_fit=int(k562_fit_rows),
        val_rows_in_amplitude_fit=int(val_fit_rows),
        gse268768_provenance=bundle.nanonasc.gse268768_provenance,
        benchmark_source_hash=actual_bench_hash,
        expected_benchmark_source_hash=expected_bench_hash,
        passed=gov_passed,
    )

    test_receipt: SingleTouchTestReceipt | None = None
    if eval_mode == "single_touch_test":
        test_ds = splits_map["test"]
        test_sample_ids = tuple(sorted({s.sample_id for s in test_ds.samples}))
        test_gene_count = len(test_ds.gene_ids())
        evaluated_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        receipt_body = {
            "schema_version": GATE_GS4A_SCHEMA_VERSION,
            "evaluated_utc": evaluated_utc,
            "checkpoint_path": str(primary_ckpt),
            "checkpoint_sha256": primary_sha,
            "manifest_sha256": str(gov_summary["manifest_sha256"]),
            "kinetics_bundle_sha256": bundle.bundle_sha256,
            "test_sample_ids": list(test_sample_ids),
            "test_gene_count": test_gene_count,
            "confirmation_locked_touched": d037_touched,
        }
        test_receipt = SingleTouchTestReceipt(
            schema_version=GATE_GS4A_SCHEMA_VERSION,
            evaluated_utc=evaluated_utc,
            checkpoint_path=str(primary_ckpt),
            checkpoint_sha256=primary_sha,
            manifest_sha256=str(gov_summary["manifest_sha256"]),
            test_sample_ids=test_sample_ids,
            test_gene_count=test_gene_count,
            confirmation_locked_touched=d037_touched,
            receipt_sha256=canonical_json_sha256(receipt_body),
        )

    notes = (
        f"config_path={args.config}",
        f"kinetics_bundle_sha256={bundle.bundle_sha256}",
        f"refined_cellgemma_cache_path={refined_cg_path}",
        f"primary_checkpoint_sha256={primary_sha}",
    )
    report = evaluate_gate_gs4a(
        eval_mode=eval_mode,
        chronos_eval=chronos_eval,
        nanonasc_eval=nanonasc_eval,
        nmd_hepg2_loro=nmd_hepg2_loro,
        nmd_k562_test=nmd_k562_test,
        amplitude_metrics_by_split=amp_metrics,
        amplitude_swap_audit=swap_audit,
        oracle_diagnostics=oracle_diags,
        governance_audit=governance_audit,
        test_receipt=test_receipt,
        cfg=_build_gate_config(cfg),
        notes=notes,
    )
    written_path = write_single_touch_gs4a_report(report, output_path)

    print(
        json.dumps(
            {
                "eval_mode": report.eval_mode,
                "overall_status": report.overall_status,
                "subgate_statuses": dict(report.subgate_statuses),
                "k562_treated_rows_in_amplitude_fit": report.governance_audit.k562_treated_rows_in_amplitude_fit,
                "val_rows_in_amplitude_fit": report.governance_audit.val_rows_in_amplitude_fit,
                "swap_audit_passed": report.amplitude_swap_audit.passed,
                "receipt_sha256": report.test_receipt.receipt_sha256 if report.test_receipt is not None else None,
                "output_path": str(written_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
