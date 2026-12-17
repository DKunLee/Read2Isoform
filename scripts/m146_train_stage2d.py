#!/usr/bin/env python3
"""M14.6 Stage 2-D Training CLI (`IsoGemmaCisTransV2` + matched `J=0` + optional Colab GPU LoRA refine).

Workflow (strictly `train`/`val` only — ZERO `test` or `confirmation_locked` access):
  1. Verifies `D037`/`D038` governance (`allow_training_on_eval_only_outputs == False`).
  2. Loads aligned `train`/`val` splits (`aligned_vocab.json`, `0` scrambled genes, diagonal RSEM
     identifiability restored) and leak-free `kd_efficacy.json`.
  3. Attaches cached `Flashzoi` cis and `CellGemma` trans `CachedEmbeddingStore`s and builds
     leak-free `M15` `K_iso` PPI kernel (`experimental + database >= 0.7`, `train` controls only).
  4. Optional `--lora-refine`: refines `google/cellgemma-e4b` (`Apache 2.0`) `bf16` LoRA adapters
     on Colab GPU (`H100 -> A100 -> L4`), saves `weights_only=True` LoRA adapter + SHA-256
     manifest, and exports refined post-LoRA trans `CachedEmbeddingStore`.
  5. Fits `SignedDualKernelRetriever` strictly on `train` (leave-self-out on `train`, standard
     retrieval on `val`).
  6. Trains both primary `IsoGemmaCisTransV2` (`zero_delta_j=False`) and fair matched
     `MarginalOnlyAblation` (`zero_delta_j=True`) via `Stage2DTrainer`, saving `weights_only=True`
     SHA-256 checkpoints.
  7. Runs `CPU float64 < 1e-12` `audit_v2_swap_equivariance` (site-swap & pair-reversal) and
     emits a `val`-only diagnostic summary JSON (`outputs.train_summary_path`).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, replace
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
    load_toml_config,
    resolve_cli_path,
    resolve_repo_path,
)
from m15_build_stage3_bundle import (  # noqa: E402
    deserialize_leak_free_edges,
    deserialize_structural_deltas,
    deserialize_structural_profiles,
    load_stage3_bundle,
)
from m145_build_perturb_corpus import build_encode_corpus_config  # noqa: E402
from m145_train_lora_colab import _HFCellGemmaLoRAEncoder, _init_hf_lora_encoder, detect_gpu_tier  # noqa: E402
from m146_build_aligned_corpus import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    load_aligned_corpus_split_tsv_gz,
    load_aligned_vocab,
    load_kd_efficacy_records,
    verify_m146_governance,
)

from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage2 import OpenWeightLicenseRegistry, Stage2Dataset, build_within_platform_contrasts  # noqa: E402
from read2iso.stage2.baselines import (  # noqa: E402
    BaselineConfig,
    BaselinePrediction,
    FlashzoiStaticBaseline,
    HelixStaticCisRBPBaseline,
    MeanShiftBaseline,
    RhaisterBaseline,
)
from read2iso.stage2.eval_gs2 import _empirical_isoform_proportions, _jensen_shannon_divergence  # noqa: E402
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    PerturbationDescriptor,
    build_perturbation_descriptors,
)
from read2iso.stage2.lora_train import (  # noqa: E402
    build_cellgemma_prompt_specs,
    format_cellgemma_perturbation_prompt,
    save_lora_adapter_weights,
)
from read2iso.stage2.rebuild_corpus import KdEfficacyRecord, TranscriptVocabMap  # noqa: E402
from read2iso.stage2.retrieval_v2 import (  # noqa: E402
    IsoGemmaCisTransV2,
    IsoGemmaV2Config,
    SignedDualKernelConfig,
    SignedDualKernelRetriever,
    Stage2DRunReport,
    Stage2DTrainConfig,
    Stage2DTrainer,
    audit_v2_swap_equivariance,
)
from read2iso.stage3.domains_idr import IsoformStructuralDelta  # noqa: E402
from read2iso.stage3.feedback import Zo1IsoOperator, Zo1IsoOperatorConfig  # noqa: E402
from read2iso.stage3.ppi_rewire import (  # noqa: E402
    GeneIsoformPpiKernel,
    IsoformPpiRewiringConfig,
    build_gene_isoform_ppi_kernel,
)

# ---------------------------------------------------------------------------
# Reusable Stage 2-D Helpers (K_iso Kernel, Config Builders, LoRA Refinement)
# ---------------------------------------------------------------------------


def harmonize_cis_feature_dim(dataset: Stage2Dataset, target_d_cis: int) -> Stage2Dataset:
    """Ensure uniform `site_choice0_features`/`site_choice1_features` width `target_d_cis` across partial cis caches.

    Uncached fallback samples with `d_old < target_d_cis` are right-padded with zeros (preserving exact
    `c0 <-> c1` site-swap equivariance and leaving all cached `Flashzoi` samples untouched).
    """
    if target_d_cis <= 0:
        raise ValueError(f"target_d_cis must be > 0, got {target_d_cis}")
    needs_update = any(
        int(s.site_choice0_features.shape[1]) != target_d_cis or int(s.site_choice1_features.shape[1]) != target_d_cis
        for s in dataset.samples
        if int(s.b_tilde.shape[1]) > 0
    )
    if not needs_update:
        return dataset

    def _fit_width(arr: np.ndarray) -> np.ndarray:
        a = np.asarray(arr, dtype=np.float64)
        cur = int(a.shape[1])
        if cur == target_d_cis:
            return a
        out = np.zeros((int(a.shape[0]), target_d_cis), dtype=np.float64)
        copy_w = min(cur, target_d_cis)
        out[:, :copy_w] = a[:, :copy_w]
        return out

    updated_samples = [
        replace(
            s,
            site_choice0_features=_fit_width(s.site_choice0_features),
            site_choice1_features=_fit_width(s.site_choice1_features),
        )
        if (
            int(s.b_tilde.shape[1]) > 0
            and (
                int(s.site_choice0_features.shape[1]) != target_d_cis
                or int(s.site_choice1_features.shape[1]) != target_d_cis
            )
        )
        else s
        for s in dataset.samples
    ]
    return Stage2Dataset(samples=updated_samples, contrast_pairs=build_within_platform_contrasts(updated_samples))


def _compute_train_control_usage(train_dataset: Stage2Dataset) -> dict[str, np.ndarray]:
    control_usage_num: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in train_dataset.samples:
        if s.is_control and s.likelihoods.n_reads > 0:
            k_known = len(s.transcript_ids)
            emp = _empirical_isoform_proportions(s.likelihoods)[:k_known]
            if float(np.sum(emp)) > 0.0:
                control_usage_num[s.gene_id].append(emp / float(np.sum(emp)))
    out: dict[str, np.ndarray] = {}
    for gid, vecs in control_usage_num.items():
        first_len = vecs[0].shape[0]
        matching = [v for v in vecs if v.shape[0] == first_len]
        if matching:
            mean_v = np.mean(np.stack(matching, axis=0), axis=0, dtype=np.float64)
            s_v = float(np.sum(mean_v))
            if s_v > 0.0:
                out[gid] = mean_v / s_v
    return out


def _estimate_isoform_survival_by_gene(
    all_genes: set[str],
    tx_order_by_gene: Mapping[str, tuple[str, ...]],
    deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for gid in sorted(all_genes):
        tx_ids = tx_order_by_gene.get(gid, ())
        g_deltas = deltas_by_gene.get(gid) or deltas_by_gene.get(strip_ensembl_version(gid)) or {}
        surv_map: dict[str, float] = {}
        for idx, tx_id in enumerate(tx_ids):
            if tx_id in g_deltas:
                d = g_deltas[tx_id]
                plddt_factor = min(1.0, max(0.35, float(d.mean_retained_plddt) / 100.0))
                surv_map[tx_id] = float(min(max((0.95 - 0.80 * d.structural_disruption_score) * plddt_factor, 0.05), 0.98))
            else:
                surv_map[tx_id] = float(max(0.25, 0.90 - 0.15 * idx))
        out[gid] = surv_map
    return out


def build_stage2d_kiso_kernel(
    *,
    stage3_bundle_path: Path | None,
    train_dataset: Stage2Dataset,
    vocab: TranscriptVocabMap,
    cfg: Mapping[str, Any],
) -> tuple[GeneIsoformPpiKernel | None, dict[str, dict[str, IsoformStructuralDelta]], dict[str, Any]]:
    """Build leak-free `M15` `K_iso` kernel strictly from `train` controls + `STRING v12 (exp+db)`."""
    if stage3_bundle_path is None or not stage3_bundle_path.is_file():
        return None, {}, {"status": "NOT_AVAILABLE", "path": str(stage3_bundle_path) if stage3_bundle_path else None}

    bundle_payload = load_stage3_bundle(stage3_bundle_path)
    leak_free_edges, hygiene_audit = deserialize_leak_free_edges(bundle_payload)
    deltas_by_gene = deserialize_structural_deltas(bundle_payload)
    profiles = deserialize_structural_profiles(bundle_payload)

    all_genes: set[str] = (
        {e.gene_a for e in leak_free_edges}
        | {e.gene_b for e in leak_free_edges}
        | set(vocab.transcripts_by_gene.keys())
        | set(deltas_by_gene.keys())
        | {p.gene_id for p in profiles}
    )
    tx_order_by_gene: dict[str, tuple[str, ...]] = {g: tuple(txs) for g, txs in vocab.transcripts_by_gene.items()}
    for gid, tx_map in deltas_by_gene.items():
        tx_order_by_gene.setdefault(gid, tuple(sorted(tx_map.keys())))

    rew_raw = cfg.get("ppi_rewiring", {})
    rew_cfg = IsoformPpiRewiringConfig(
        nmd_weight=float(rew_raw.get("nmd_weight", 0.45)),
        domain_weight=float(rew_raw.get("domain_weight", 0.40)),
        topology_weight=float(rew_raw.get("topology_weight", 0.15)),
        min_retention=float(rew_raw.get("min_retention", 0.05)),
        max_retention=float(rew_raw.get("max_retention", 1.0)),
        reactome_boost=float(rew_raw.get("reactome_boost", 0.05)),
    )
    kernel = build_gene_isoform_ppi_kernel(
        sorted(all_genes),
        leak_free_edges,
        _estimate_isoform_survival_by_gene(all_genes, tx_order_by_gene, deltas_by_gene),
        deltas_by_gene,
        tx_order_by_gene,
        hygiene_audit=hygiene_audit,
        config=rew_cfg,
        control_isoform_usage_by_gene=_compute_train_control_usage(train_dataset),
    )
    k_sha = hashlib.sha256(np.ascontiguousarray(kernel.isoform_rewired_kernel, dtype=np.float64).tobytes()).hexdigest()
    return (
        kernel,
        deltas_by_gene,
        {
            "status": "OK",
            "bundle_path": str(stage3_bundle_path),
            "n_genes": len(kernel.gene_ids),
            "n_retained_edges": hygiene_audit.n_retained_edges,
            "forbidden_channels_excluded": hygiene_audit.forbidden_channels_excluded,
            "k_iso_sha256": k_sha,
        },
    )


def build_retriever_config(cfg: Mapping[str, Any]) -> SignedDualKernelConfig:
    r = cfg["retriever"]
    return SignedDualKernelConfig(
        tau_gene=float(r["tau_gene"]),
        tau_kiso=float(r["tau_kiso"]),
        tau_cg=float(r["tau_cg"]),
        tau_axis_c=float(r["tau_axis_c"]),
        cg_power=float(r["cg_power"]),
        eps_smooth=float(r["eps_smooth"]),
        use_basal_scaling=bool(r["use_basal_scaling"]),
        max_abs_delta=float(r["max_abs_delta"]),
        seed=int(r["seed"]),
    )


def build_model_v2_config(cfg: Mapping[str, Any], *, d_cis: int, d_iso: int, d_trans: int) -> IsoGemmaV2Config:
    m = cfg["model_v2"]
    return IsoGemmaV2Config(
        d_cis=int(d_cis),
        d_iso=int(d_iso),
        d_trans=int(d_trans),
        d_hidden=int(m["d_hidden"]),
        rank_h=int(m["rank_h"]),
        rank_j=int(m["rank_j"]),
        rank_iso=int(m["rank_iso"]),
        p_drop_kiso=float(m["p_drop_kiso"]),
        p_drop_cg=float(m["p_drop_cg"]),
        p_drop_axis_c=float(m["p_drop_axis_c"]),
        h_max=float(m["h_max"]),
        j_max=float(m["j_max"]),
        iso_max=float(m["iso_max"]),
        allow_training_on_eval_only_outputs=False,
    )


def precompute_emp_pi_map(dataset: Stage2Dataset) -> dict[tuple[str, str], np.ndarray]:
    return {
        (s.sample_id, s.gene_id): _empirical_isoform_proportions(s.likelihoods)
        for s in dataset.samples
        if s.likelihoods.n_reads > 0
    }


def _train_lora_contrast_epochs(
    *,
    encoder: _HFCellGemmaLoRAEncoder,
    tokenizer: Any,
    train_dataset: Stage2Dataset,
    d_trans: int,
    lora_cfg: Mapping[str, Any],
    device: torch.device,
) -> float:
    prompts_train = build_cellgemma_prompt_specs(train_dataset.samples)
    emp_train = precompute_emp_pi_map(train_dataset)
    # Group identifiable train contrasts by unique (prompt_text, control_prompt_text) so each LLM forward pass
    # supervises across all expressed target genes simultaneously (fast + low-variance perturbation gradients).
    obs_by_prompt_gene: dict[tuple[str, str], dict[str, list[np.ndarray]]] = defaultdict(lambda: defaultdict(list))
    k_by_gene: dict[str, int] = {}
    for pair in train_dataset.contrast_pairs:
        if min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight)) <= 0.0:
            continue
        t_k = (pair.treated.sample_id, pair.treated.gene_id)
        c_k = (pair.control.sample_id, pair.control.gene_id)
        if t_k in emp_train and c_k in emp_train:
            spec = prompts_train[pair.treated.sample_id]
            obs_by_prompt_gene[(spec.prompt_text, spec.control_prompt_text)][pair.gene_id].append(
                emp_train[t_k] - emp_train[c_k]
            )
            k_by_gene[pair.gene_id] = int(emp_train[t_k].shape[0])

    prompt_targets: list[tuple[str, str, list[tuple[str, torch.Tensor]]]] = []
    for (p_txt, c_txt), g_shifts in sorted(obs_by_prompt_gene.items()):
        g_list = [
            (gid.replace(".", "_"), torch.from_numpy(np.mean(np.stack(arrs, axis=0), axis=0)).to(device=device, dtype=torch.float32))
            for gid, arrs in sorted(g_shifts.items())
        ]
        if g_list:
            prompt_targets.append((p_txt, c_txt, g_list))
    if not prompt_targets:
        return 0.0

    gene_proj = torch.nn.ModuleDict(
        {
            g.replace(".", "_"): torch.nn.Linear(d_trans, k_g, bias=False, device=device, dtype=torch.float32)
            for g, k_g in sorted(k_by_gene.items())
        }
    )
    lora_params = [p for p in encoder.parameters() if p.requires_grad]
    head_params = list(gene_proj.parameters())
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": float(lora_cfg["lora_learning_rate"])},
            {"params": head_params, "lr": float(lora_cfg["head_learning_rate"])},
        ],
        weight_decay=float(lora_cfg["weight_decay"]),
    )

    epochs, batch_sz = int(lora_cfg["epochs"]), max(1, int(lora_cfg["contrasts_per_batch"]))
    max_len, seed = int(lora_cfg["max_prompt_length"]), int(lora_cfg["seed"])
    rng = np.random.default_rng(seed)
    encoder.train()
    last_loss = 0.0
    for _ep in range(epochs):
        order = rng.permutation(len(prompt_targets))
        ep_losses: list[float] = []
        for start in range(0, len(order), batch_sz):
            batch_items = [prompt_targets[int(idx)] for idx in order[start : start + batch_sz]]
            unique_texts = sorted({p for p, _, _ in batch_items} | {c for _, c, _ in batch_items})
            embs = encoder.encode_texts(tokenizer, unique_texts, device=device, max_length=max_len)
            emb_by_text = {txt: embs[i] for i, txt in enumerate(unique_texts)}
            loss_terms: list[torch.Tensor] = []
            for p_txt, c_txt, g_list in batch_items:
                diff = emb_by_text[p_txt] - emb_by_text[c_txt]
                for g_key, target_t in g_list:
                    loss_terms.append(torch.mean((gene_proj[g_key](diff) - target_t) ** 2))
            optimizer.zero_grad(set_to_none=True)
            loss = torch.stack(loss_terms).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + head_params, max_norm=float(lora_cfg["max_grad_norm"]))
            optimizer.step()
            ep_losses.append(float(loss.detach().item()))
        last_loss = float(np.mean(ep_losses)) if ep_losses else last_loss
    return last_loss


def _export_refined_trans_store(
    *,
    encoder: _HFCellGemmaLoRAEncoder,
    tokenizer: Any,
    datasets_for_export: Sequence[Stage2Dataset],
    cellgemma_id: str,
    adapter_sha256: str,
    max_len: int,
    device: torch.device,
    registry: OpenWeightLicenseRegistry,
    refined_cache_out_path: Path,
    extra_prompt_metadata: Sequence[Mapping[str, Any]] = (),
) -> CachedEmbeddingStore:
    encoder.eval()
    all_samples = [s for ds in datasets_for_export for s in ds.samples]
    all_prompts = build_cellgemma_prompt_specs(all_samples)
    unique_export_keys: dict[str, tuple[str, str, bool]] = {}
    for s in all_samples:
        spec = all_prompts[s.sample_id]
        unique_export_keys.setdefault(f"{s.cohort_id}::{s.cell_context}", (spec.control_prompt_text, spec.control_prompt_text, True))
        if not s.is_control:
            unique_export_keys.setdefault(
                f"{s.cohort_id}::{s.cell_context}::{s.perturbation_id}", (spec.prompt_text, spec.control_prompt_text, False)
            )
    for rec in extra_prompt_metadata:
        coh = str(rec["cohort_id"])
        ctx = str(rec["cell_context"])
        pert = str(rec["perturbation_id"])
        moa = str(rec.get("moa_family", "other_RBP"))
        is_ctrl = bool(rec.get("is_control", False))
        c_txt = format_cellgemma_perturbation_prompt(ctx, "non_targeting_control", "control", is_control=True)
        unique_export_keys.setdefault(f"{coh}::{ctx}", (c_txt, c_txt, True))
        if not is_ctrl:
            p_txt = format_cellgemma_perturbation_prompt(ctx, pert, moa, is_control=False)
            unique_export_keys.setdefault(f"{coh}::{ctx}::{pert}", (p_txt, c_txt, False))

    embeddings: dict[str, np.ndarray] = {}
    with torch.no_grad():
        all_texts = sorted({t for pair in unique_export_keys.values() for t in (pair[0], pair[1])})
        text_to_vec: dict[str, np.ndarray] = {}
        for start in range(0, len(all_texts), 32):
            chunk = all_texts[start : start + 32]
            vecs = encoder.encode_texts(tokenizer, chunk, device=device, max_length=max_len).detach().cpu().to(torch.float64).numpy()
            for txt, vec in zip(chunk, vecs, strict=True):
                text_to_vec[txt] = vec
        for key, (p_txt, c_txt, is_ctrl) in sorted(unique_export_keys.items()):
            embeddings[key] = (
                text_to_vec[c_txt].copy()
                if is_ctrl
                else (text_to_vec[p_txt] - text_to_vec[c_txt]).astype(np.float64, copy=False)
            )

    refined_store = CachedEmbeddingStore(
        backbone_model_id=cellgemma_id,
        backbone_role="trans",
        embeddings=embeddings,
        metadata={"source": "m146_stage2d_lora_refined", "adapter_sha256": adapter_sha256},
        registry=registry,
    )
    refined_store.save(refined_cache_out_path)
    return refined_store


def _run_optional_colab_lora_refinement(
    *,
    cfg: Mapping[str, Any],
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    all_datasets_for_export: Sequence[Stage2Dataset],
    d_trans: int,
    registry: OpenWeightLicenseRegistry,
    adapter_out_path: Path,
    refined_cache_out_path: Path,
    extra_prompt_metadata: Sequence[Mapping[str, Any]] = (),
) -> tuple[CachedEmbeddingStore, dict[str, Any]]:
    """Optional Colab GPU CUDA `bf16` `google/cellgemma-e4b` LoRA refinement (lazy HF/PEFT import)."""
    _ = val_dataset
    lora_cfg = cfg["lora_refine"]
    if bool(lora_cfg.get("allow_training_on_eval_only_outputs", False)):
        raise ValueError("D037/D038 violation: lora_refine.allow_training_on_eval_only_outputs must be false.")

    cellgemma_id = str(lora_cfg["cellgemma_model_id"])
    registry.assert_trainable(cellgemma_id, allow_training_on_eval_only_outputs=False)
    try:
        transformers_mod = importlib.import_module("transformers")
        peft_mod = importlib.import_module("peft")
    except ImportError as exc:
        raise ImportError("--lora-refine requires Colab GPU packages `transformers>=5.24.0` and `peft` (D041).") from exc

    req_dev = str(lora_cfg.get("device", "cuda"))
    device = torch.device("cuda" if (req_dev == "cuda" and torch.cuda.is_available()) else "cpu")
    gpu_tier, gpu_meta = detect_gpu_tier(device)
    encoder, tokenizer = _init_hf_lora_encoder(
        cellgemma_id=cellgemma_id, colab_cfg=lora_cfg, pert_dim=d_trans, device=device,
        transformers_mod=transformers_mod, peft_mod=peft_mod,
    )
    assert isinstance(encoder, _HFCellGemmaLoRAEncoder)
    last_loss = _train_lora_contrast_epochs(
        encoder=encoder, tokenizer=tokenizer, train_dataset=train_dataset, d_trans=d_trans, lora_cfg=lora_cfg, device=device
    )
    adapter_manifest = save_lora_adapter_weights(
        adapter_out_path,
        encoder,
        base_model_id=cellgemma_id,
        lora_rank=int(lora_cfg["lora_rank"]),
        lora_alpha=float(lora_cfg["lora_alpha"]),
        target_modules=tuple(str(m) for m in lora_cfg["lora_target_modules"]),
        metadata={"stage": "m146_stage2d_lora_refine", "gpu_tier": gpu_tier, "final_loss": last_loss},
        registry=registry,
    )
    refined_store = _export_refined_trans_store(
        encoder=encoder,
        tokenizer=tokenizer,
        datasets_for_export=all_datasets_for_export,
        cellgemma_id=cellgemma_id,
        adapter_sha256=adapter_manifest.adapter_sha256,
        max_len=int(lora_cfg["max_prompt_length"]),
        device=device,
        registry=registry,
        refined_cache_out_path=refined_cache_out_path,
        extra_prompt_metadata=extra_prompt_metadata,
    )
    return refined_store, {
        "status": "OK",
        "gpu": gpu_meta,
        "adapter_path": str(adapter_out_path),
        "adapter_sha256": adapter_manifest.adapter_sha256,
        "refined_cache_path": str(refined_cache_out_path),
        "refined_cache_sha256": refined_store.manifest.weights_sha256,
        "final_loss": last_loss,
    }


def _compute_val_diagnostics(
    *,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    train_descs: Mapping[str, PerturbationDescriptor],
    val_descs: Mapping[str, PerturbationDescriptor],
    val_preds_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    cfg: Mapping[str, Any],
    kiso_kernel: GeneIsoformPpiKernel | None,
) -> dict[str, Any]:
    b_raw = cfg["baselines"]
    b_cfg = BaselineConfig(
        ridge_alpha=float(b_raw["ridge_alpha"]),
        shrinkage_tau=float(b_raw["shrinkage_tau"]),
        max_abs_delta=float(b_raw["max_abs_delta"]),
        seed=int(b_raw["seed"]),
    )
    all_preds: dict[str, Mapping[tuple[str, str], BaselinePrediction]] = dict(val_preds_by_model)
    for cls in (MeanShiftBaseline, RhaisterBaseline, HelixStaticCisRBPBaseline, FlashzoiStaticBaseline):
        model = cls(b_cfg).fit(train_dataset, descriptors=train_descs)
        all_preds[model.model_name] = model.predict_dataset(val_dataset, descriptors=val_descs)

    if kiso_kernel is not None:
        z_raw = cfg["zo1_operator"]
        zo1 = Zo1IsoOperator(
            Zo1IsoOperatorConfig(
                ridge_lambda=float(z_raw["ridge_lambda"]),
                rank_r=int(z_raw["rank_r"]),
                axis_p_shrinkage_tau=float(z_raw["axis_p_shrinkage_tau"]),
                axis_c_weight=float(z_raw["axis_c_weight"]),
                axis_p_weight=float(z_raw["axis_p_weight"]),
                max_abs_delta=float(z_raw["max_abs_delta"]),
                use_basal_scaling=bool(z_raw["use_basal_scaling"]),
                seed=int(z_raw["seed"]),
            ),
            kernel_name="Zo1IsoOperator",
        ).fit(train_dataset, kiso_kernel.isoform_rewired_kernel, kiso_kernel.gene_ids)
        zo1_preds, _ = zo1.predict_dataset(val_dataset)
        all_preds["Zo1IsoOperator"] = zo1_preds

    emp_val = precompute_emp_pi_map(val_dataset)
    ident_pairs = [
        p
        for p in val_dataset.contrast_pairs
        if min(float(p.treated.identifiability_weight), float(p.control.identifiability_weight)) > 0.0
    ]
    jsd_by_model: dict[str, float] = {}
    for m_name, pmap in sorted(all_preds.items()):
        w_sum = j_sum = 0.0
        for pair in ident_pairs:
            key = (pair.treated.sample_id, pair.treated.gene_id)
            if key not in pmap or key not in emp_val:
                continue
            w = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
            w_sum += w
            j_sum += w * _jensen_shannon_divergence(pmap[key].pi_biological, emp_val[key])
        jsd_by_model[m_name] = (j_sum / w_sum) if w_sum > 0.0 else 0.0

    ms_jsd = jsd_by_model.get("MeanShiftBaseline", 0.0)
    rh_jsd = jsd_by_model.get("RhaisterBaseline", 0.0)
    prim_jsd = jsd_by_model.get("IsoGemmaCisTransV2", 0.0)
    return {
        "n_val_contrasts": len(ident_pairs),
        "val_contrast_jsd_by_model": jsd_by_model,
        "primary_rec_vs_meanshift": (1.0 - prim_jsd / ms_jsd) if ms_jsd > 1e-12 else 0.0,
        "primary_rec_vs_rhaister": (1.0 - prim_jsd / rh_jsd) if rh_jsd > 1e-12 else 0.0,
    }


def _serialize_run_report(rep: Stage2DRunReport) -> dict[str, Any]:
    return {
        "run_id": rep.run_id,
        "best_epoch": rep.best_epoch,
        "best_val_contrast_jsd": rep.best_val_contrast_jsd if math.isfinite(rep.best_val_contrast_jsd) else None,
        "n_epochs_ran": len(rep.epoch_history),
        "epoch_history": [asdict(e) for e in rep.epoch_history],
        "swap_audit": asdict(rep.swap_audit) if rep.swap_audit is not None else None,
        "checkpoint_path": rep.checkpoint_path,
        "checkpoint_sha256": rep.checkpoint_sha256,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M14.6 Stage 2-D Training CLI (IsoGemmaCisTransV2 + matched J=0).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to configs/m146_stage2d.toml.")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Override M14.6 aligned corpus directory.")
    parser.add_argument("--flashzoi-cache", type=Path, default=None, help="Override Flashzoi cis cache (.npz).")
    parser.add_argument("--cellgemma-cache", type=Path, default=None, help="Override CellGemma trans cache (.npz).")
    parser.add_argument("--stage3-bundle", type=Path, default=None, help="Override M15 stage3_bundle.json path.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override Stage 2-D training output directory.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--lora-refine", action="store_true", help="Run Colab GPU CUDA bf16 CellGemma E4B LoRA refinement.")
    parser.add_argument(
        "--extra-prompt-metadata",
        type=Path,
        default=None,
        help="Optional JSON list of {cohort_id, cell_context, perturbation_id, moa_family, is_control} for frozen post-LoRA text export only.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate.")
    parser.add_argument("--device", type=str, default=None, help="Override training device (auto/cpu/cuda/mps).")
    parser.add_argument("--dtype", type=str, default=None, choices=("float32", "float64", "bfloat16"), help="Override dtype.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic seed.")
    parser.add_argument("--skip-marginal", action="store_true", help="Skip training matched J=0 MarginalOnlyAblation.")
    parser.add_argument("--allow-partial-cis-cache", action="store_true", help="Allow partial Flashzoi cis cache coverage.")
    parser.add_argument("--dry-run", action="store_true", help="Validate config & paths without training.")
    return parser.parse_args(argv)


def _build_train_kwargs(args: argparse.Namespace, tr_cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "epochs": int(args.epochs) if args.epochs is not None else int(tr_cfg["epochs"]),
        "batch_size": int(args.batch_size) if args.batch_size is not None else int(tr_cfg["batch_size"]),
        "learning_rate": float(args.lr) if args.lr is not None else float(tr_cfg["learning_rate"]),
        "weight_decay": float(tr_cfg["weight_decay"]),
        "jsd_weight": float(tr_cfg["jsd_weight"]),
        "kl_weight": float(tr_cfg["kl_weight"]),
        "delta_j_l2_weight": float(tr_cfg["delta_j_l2_weight"]),
        "delta_j_supervision_weight": float(tr_cfg["delta_j_supervision_weight"]),
        "max_grad_norm": float(tr_cfg["max_grad_norm"]),
        "early_stop_patience": int(tr_cfg["early_stop_patience"]),
        "device": str(args.device) if args.device is not None else str(tr_cfg["device"]),
        "dtype": str(args.dtype) if args.dtype is not None else str(tr_cfg["dtype"]),
        "seed": int(args.seed) if args.seed is not None else int(tr_cfg["seed"]),
        "verify_swap_after_train": bool(tr_cfg.get("verify_swap_after_train", True)),
        "swap_tol": float(tr_cfg.get("swap_tol", 1e-12)),
        "allow_training_on_eval_only_outputs": False,
    }


def _train_primary_and_marginal(
    *,
    model_cfg: IsoGemmaV2Config,
    base_train_kwargs: Mapping[str, Any],
    train_ds: Stage2Dataset,
    val_ds: Stage2Dataset,
    train_descs: Mapping[str, PerturbationDescriptor],
    val_descs: Mapping[str, PerturbationDescriptor],
    train_donors: Mapping[tuple[str, str], Any],
    val_donors: Mapping[tuple[str, str], Any],
    kd_records: Mapping[str, KdEfficacyRecord] | None,
    train_emp_pi: Mapping[tuple[str, str], np.ndarray],
    val_emp_pi: Mapping[tuple[str, str], np.ndarray],
    primary_ckpt: Path,
    marginal_ckpt: Path,
    retriever_sha: str,
    vocab_sha: str,
    train_marginal: bool,
) -> tuple[Stage2DRunReport, Any, Stage2DRunReport | None, Any, dict[str, Mapping[tuple[str, str], BaselinePrediction]]]:
    swap_tol = float(base_train_kwargs["swap_tol"])
    primary_model = IsoGemmaCisTransV2(model_cfg)
    primary_report = Stage2DTrainer(Stage2DTrainConfig(**base_train_kwargs, zero_delta_j=False)).fit(
        primary_model, train_ds, val_ds, train_descs, val_descs, train_donors, val_donors,
        train_kd_records=kd_records, val_kd_records=kd_records, train_emp_pi=train_emp_pi, val_emp_pi=val_emp_pi,
        checkpoint_path=primary_ckpt, retriever_sha256=retriever_sha, vocab_sha256=vocab_sha, run_id="m146_stage2d_full",
    )
    primary_swap = primary_report.swap_audit or audit_v2_swap_equivariance(
        primary_model, val_ds.samples, val_descs, val_donors, kd_records=kd_records, tol=swap_tol
    )
    if not primary_swap.passed:
        raise AssertionError(f"Primary IsoGemmaCisTransV2 failed CPU float64 swap audit: {primary_swap.max_overall_err}")

    val_preds: dict[str, Mapping[tuple[str, str], BaselinePrediction]] = {
        "IsoGemmaCisTransV2": primary_model.predict_dataset(
            val_ds, val_descs, val_donors, kd_records=kd_records, model_name="IsoGemmaCisTransV2", zero_delta_j=False
        )
    }
    marginal_report: Stage2DRunReport | None = None
    marginal_swap = None
    if train_marginal:
        marginal_model = IsoGemmaCisTransV2(model_cfg)
        marginal_report = Stage2DTrainer(Stage2DTrainConfig(**base_train_kwargs, zero_delta_j=True)).fit(
            marginal_model, train_ds, val_ds, train_descs, val_descs, train_donors, val_donors,
            train_kd_records=kd_records, val_kd_records=kd_records, train_emp_pi=train_emp_pi, val_emp_pi=val_emp_pi,
            checkpoint_path=marginal_ckpt, retriever_sha256=retriever_sha, vocab_sha256=vocab_sha, run_id="m146_stage2d_marginal_j0",
        )
        marginal_swap = marginal_report.swap_audit or audit_v2_swap_equivariance(
            marginal_model, val_ds.samples, val_descs, val_donors, kd_records=kd_records, tol=swap_tol
        )
        if not marginal_swap.passed:
            raise AssertionError(f"Marginal J=0 IsoGemmaCisTransV2 failed CPU float64 swap audit: {marginal_swap.max_overall_err}")
        val_preds["MarginalOnlyAblation"] = marginal_model.predict_dataset(
            val_ds, val_descs, val_donors, kd_records=kd_records, model_name="MarginalOnlyAblation", zero_delta_j=True
        )
    return primary_report, primary_swap, marginal_report, marginal_swap, val_preds


def _attach_train_val_caches(
    *,
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    train_ds: Stage2Dataset,
    val_ds: Stage2Dataset,
    fz_path: Path,
    cg_path: Path,
    split_guard: Any,
    registry: OpenWeightLicenseRegistry,
) -> tuple[Stage2Dataset, Stage2Dataset, CachedEmbeddingStore | None, dict[str, Any], dict[str, Any]]:
    tr_cfg, out_cfg = cfg["training"], cfg["outputs"]
    cache_audit: dict[str, Any] = {"flashzoi_loaded": False, "cellgemma_loaded": False}
    if fz_path.is_file():
        fz_store = CachedEmbeddingStore.load(fz_path, registry=registry)
        strict_cis = not (bool(args.allow_partial_cis_cache) or bool(tr_cfg.get("allow_partial_cis_cache", True)))
        cov = {"train": compute_cis_cache_coverage(train_ds, fz_store), "val": compute_cis_cache_coverage(val_ds, fz_store)}
        train_ds = harmonize_cis_feature_dim(
            apply_multi_cohort_cis_embeddings(train_ds, fz_store, split_guard=split_guard, strict=strict_cis),
            int(fz_store.manifest.embedding_dim),
        )
        val_ds = harmonize_cis_feature_dim(
            apply_multi_cohort_cis_embeddings(val_ds, fz_store, split_guard=split_guard, strict=strict_cis),
            int(fz_store.manifest.embedding_dim),
        )
        cache_audit.update(
            {
                "flashzoi_loaded": True,
                "flashzoi_path": str(fz_path),
                "flashzoi_sha256": fz_store.manifest.weights_sha256,
                "flashzoi_coverage": cov,
            }
        )

    cg_store: CachedEmbeddingStore | None = CachedEmbeddingStore.load(cg_path, registry=registry) if cg_path.is_file() else None
    d_trans = int(cg_store.manifest.embedding_dim) if cg_store is not None else int(cfg["model_v2"]["d_trans"])
    lora_info: dict[str, Any] = {"status": "SKIPPED"}
    if args.lora_refine:
        extra_prompts: list[Mapping[str, Any]] = []
        if getattr(args, "extra_prompt_metadata", None) is not None and args.extra_prompt_metadata.is_file():
            extra_prompts = list(json.loads(args.extra_prompt_metadata.read_text(encoding="utf-8")))
        cg_store, lora_info = _run_optional_colab_lora_refinement(
            cfg=cfg, train_dataset=train_ds, val_dataset=val_ds, all_datasets_for_export=(train_ds, val_ds),
            d_trans=d_trans, registry=registry, adapter_out_path=resolve_repo_path(out_cfg["lora_adapter_path"]),
            refined_cache_out_path=resolve_repo_path(out_cfg["refined_cellgemma_cache_path"]),
            extra_prompt_metadata=extra_prompts,
        )
    if cg_store is not None:
        cache_audit.update({"cellgemma_loaded": True, "cellgemma_sha256": cg_store.manifest.weights_sha256, "cellgemma_dim": cg_store.manifest.embedding_dim})
    return train_ds, val_ds, cg_store, cache_audit, lora_info


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    gov_cfg, inp_cfg, out_cfg, tr_cfg = cfg["governance"], cfg["inputs"], cfg["outputs"], cfg["training"]
    if bool(tr_cfg.get("allow_training_on_eval_only_outputs", False)):
        raise ValueError("D037/D038 violation: training.allow_training_on_eval_only_outputs must be false.")

    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    corpus_dir = resolve_cli_path(args.corpus_dir, out_cfg, "corpus_dir", require_exists_if_override=True, expect_dir=True)
    fz_path = resolve_cli_path(args.flashzoi_cache, inp_cfg, "flashzoi_cache_path", require_exists_if_override=True)
    cg_path = resolve_cli_path(args.cellgemma_cache, inp_cfg, "cellgemma_cache_path", require_exists_if_override=True)
    s3_path = resolve_cli_path(args.stage3_bundle, inp_cfg, "stage3_bundle_path", require_exists_if_override=True)
    train_dir = resolve_cli_path(args.output_dir, out_cfg, "training_dir")

    registry, split_guard, gov_summary = verify_m146_governance(cfg, manifest_path, allow_test_role=False)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "corpus_dir": str(corpus_dir),
                    "vocab_exists": (corpus_dir / "aligned_vocab.json").is_file(),
                    "train_exists": (corpus_dir / "train.tsv.gz").is_file(),
                    "val_exists": (corpus_dir / "val.tsv.gz").is_file(),
                    "flashzoi_cache_exists": fz_path.is_file(),
                    "cellgemma_cache_exists": cg_path.is_file(),
                    "stage3_bundle_exists": s3_path.is_file(),
                    "lora_refine": bool(args.lora_refine),
                    "output_dir": str(train_dir),
                    "governance": gov_summary,
                },
                sort_keys=True,
            )
        )
        return 0

    vocab = load_aligned_vocab(corpus_dir / "aligned_vocab.json")
    build_cfg = build_encode_corpus_config(cfg)
    train_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "train.tsv.gz", role="train", mode="train", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=True,
    )
    val_ds, _ = load_aligned_corpus_split_tsv_gz(
        corpus_dir / "val.tsv.gz", role="val", mode="val", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=True,
    )
    if any(s.cell_context.strip().upper() == "K562" for ds in (train_ds, val_ds) for s in ds.samples):
        raise RuntimeError("K562 leak detected in train/val during training.")

    kd_path = corpus_dir / "kd_efficacy.json"
    kd_records: dict[str, KdEfficacyRecord] | None = load_kd_efficacy_records(kd_path) if kd_path.is_file() else None
    train_ds, val_ds, cg_store, cache_audit, lora_info = _attach_train_val_caches(
        args=args, cfg=cfg, train_ds=train_ds, val_ds=val_ds, fz_path=fz_path, cg_path=cg_path, split_guard=split_guard, registry=registry
    )
    d_cis = int(train_ds.samples[0].site_choice0_features.shape[1])
    d_iso = int(train_ds.samples[0].isoform_features.shape[1])
    d_trans = int(cg_store.manifest.embedding_dim) if cg_store is not None else int(cfg["model_v2"]["d_trans"])

    train_descs = build_perturbation_descriptors(
        train_ds.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=d_trans, pert_dim=d_trans
    )
    val_descs = build_perturbation_descriptors(
        val_ds.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=d_trans, pert_dim=d_trans
    )
    kiso_kernel, _, kiso_info = build_stage2d_kiso_kernel(
        stage3_bundle_path=s3_path if s3_path.is_file() else None, train_dataset=train_ds, vocab=vocab, cfg=cfg
    )
    train_emp_pi, val_emp_pi = precompute_emp_pi_map(train_ds), precompute_emp_pi_map(val_ds)
    retriever_cfg = build_retriever_config(cfg)
    retriever = SignedDualKernelRetriever(retriever_cfg).fit(
        train_ds, train_descs,
        ppi_kernel=kiso_kernel.isoform_rewired_kernel if kiso_kernel is not None else None,
        ppi_gene_ids=kiso_kernel.gene_ids if kiso_kernel is not None else (),
        train_emp_pi=train_emp_pi,
    )
    train_donors = retriever.retrieve_dataset(train_ds, train_descs, exclude_self_pert=True)
    val_donors = retriever.retrieve_dataset(val_ds, val_descs, exclude_self_pert=False)
    retriever_sha = canonical_json_sha256({"config": asdict(retriever_cfg), "vocab_sha256": vocab.vocab_sha256, "kiso": kiso_info})

    model_cfg = build_model_v2_config(cfg, d_cis=d_cis, d_iso=d_iso, d_trans=d_trans)
    ckpt_dir = train_dir / "checkpoints"
    primary_ckpt = ckpt_dir / Path(out_cfg["primary_checkpoint_path"]).name
    marginal_ckpt = ckpt_dir / Path(out_cfg["marginal_checkpoint_path"]).name
    primary_report, primary_swap, marginal_report, marginal_swap, val_preds = _train_primary_and_marginal(
        model_cfg=model_cfg,
        base_train_kwargs=_build_train_kwargs(args, tr_cfg),
        train_ds=train_ds, val_ds=val_ds, train_descs=train_descs, val_descs=val_descs,
        train_donors=train_donors, val_donors=val_donors, kd_records=kd_records,
        train_emp_pi=train_emp_pi, val_emp_pi=val_emp_pi, primary_ckpt=primary_ckpt, marginal_ckpt=marginal_ckpt,
        retriever_sha=retriever_sha, vocab_sha=vocab.vocab_sha256,
        train_marginal=(not args.skip_marginal) and bool(tr_cfg.get("train_marginal_ablation", True)),
    )
    val_summary = _compute_val_diagnostics(
        train_dataset=train_ds, val_dataset=val_ds, train_descs=train_descs, val_descs=val_descs,
        val_preds_by_model=val_preds, cfg=cfg, kiso_kernel=kiso_kernel,
    )
    summary_body: dict[str, Any] = {
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "governance": gov_summary,
        "vocab_sha256": vocab.vocab_sha256,
        "retriever_sha256": retriever_sha,
        "caches": cache_audit,
        "kiso_kernel": kiso_info,
        "lora_refinement": lora_info,
        "model_config": asdict(model_cfg),
        "primary_run": _serialize_run_report(primary_report),
        "primary_swap_audit": asdict(primary_swap),
        "marginal_run": _serialize_run_report(marginal_report) if marginal_report is not None else None,
        "marginal_swap_audit": asdict(marginal_swap) if marginal_swap is not None else None,
        "val_summary": val_summary,
    }
    summary_payload = {**summary_body, "summary_sha256": canonical_json_sha256(summary_body)}
    summary_out = train_dir / Path(out_cfg["train_summary_path"]).name
    atomic_write_json(summary_out, summary_payload)
    print(
        json.dumps(
            {
                "status": "OK",
                "primary_checkpoint_path": str(primary_ckpt),
                "primary_checkpoint_sha256": primary_report.checkpoint_sha256,
                "marginal_checkpoint_path": str(marginal_ckpt) if marginal_report is not None else None,
                "marginal_checkpoint_sha256": marginal_report.checkpoint_sha256 if marginal_report is not None else None,
                "primary_swap_passed": primary_swap.passed,
                "primary_swap_max_err": primary_swap.max_overall_err,
                "val_rec_vs_meanshift": val_summary["primary_rec_vs_meanshift"],
                "val_rec_vs_rhaister": val_summary["primary_rec_vs_rhaister"],
                "summary_path": str(summary_out),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
