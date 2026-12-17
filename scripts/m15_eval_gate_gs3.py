#!/usr/bin/env python3
"""M15 Stage 3 Single-Touch `Gate G-S3` Evaluation CLI (`M15-T3`, `D037`/`D038`/`D040`/`D044`/`D045`).

Executes `Stage 3` (`Iso2Struct-PPI`) evaluation in three clean modes:
  - `--offline-smoke`: 100% offline deterministic synthetic end-to-end verification (zero network,
    zero external files required) exercising every `Stage 3` module and `Gate G-S3` sub-gate.
  - `--val-only`: diagnostic evaluation on `val` (`xu_val` + M14.5 `val`) writing a diagnostic
    report (`outputs.val_report_path`) without touching `test` or writing the final single-touch
    `test` report.
  - Default live single-touch `test`: loads M14.5 `train`/`val`/`test` + frozen
    `m145_isogemma_lora_full_best.pt` + Flashzoi/CellGemma caches strictly with
    `include_nuisance=False`, verifies `D037` isolation + `< 1e-12` CPU `float64` swap equivariance
    + `< 1e-12` PPI site-swap invariance, fits `ProteoformSurvivalModel` strictly on `xu_train`,
    fits `Iso2StructPpiFeedbackModel` (`K_iso` and `K_static`) strictly on `train` with `val`-only
    hyperparameter selection, fits `Zo1IsoOperator` (`K_iso` vs. `gene_string_exp_db`) strictly on
    `train`, fits parsimonious `SelectiveReliabilityHead` strictly on `val` out-of-fold, runs
    single-touch `evaluate_gate_gs3` on `test`, and atomically writes
    `reports/m15-gate-gs3-report.json`.
"""

from __future__ import annotations

import argparse
import hashlib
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
import scipy.sparse as sp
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
    resolve_cli_path,
    resolve_repo_path,
)
from m15_build_stage3_bundle import (  # noqa: E402
    DEFAULT_CONFIG_PATH,
    build_offline_smoke_bundle,
    deserialize_leak_free_edges,
    deserialize_structural_deltas,
    deserialize_structural_profiles,
    deserialize_xu_observations,
    load_stage3_bundle,
    load_stage3_toml_config,
    verify_stage3_governance,
)
from m145_build_perturb_corpus import (  # noqa: E402
    _parse_corpus_tsv_by_cohort,
    assert_control_bound_anchors,
    build_encode_corpus_config,
    build_multi_axis_policy,
    filter_dataset_d037_chromosomes,
    load_corpus_split_tsv_gz,
)
from m145_eval_gate_gs2 import (  # noqa: E402
    _audit_model_swap_cpu_f64,
    _load_optional_schubert_test_dataset,
    _pick_audit_sample,
)

from read2iso.likelihoods import ReadLikelihoods  # noqa: E402
from read2iso.stage1r.bench import (  # noqa: E402
    DatasetRecord,
    IsoPerturbManifest,
    PerturbationSample,
    SplitAssignment,
    SplitPolicy,
    build_split_assignments,
    compute_manifest_sha256,
)
from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    GeneLayerBSample,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    OpenWeightLicenseRegistry,
    Stage2Dataset,
    Stage2SplitGuard,
    build_within_platform_contrasts,
    load_stage2_checkpoint,
)
from read2iso.stage2.backbones import CisTrunkConfig, TransBackboneConfig  # noqa: E402
from read2iso.stage2.baselines import BaselinePrediction, predict_isogemma_dataset  # noqa: E402
from read2iso.stage2.encode_perturb import (  # noqa: E402
    audit_multi_axis_disjointness,
    build_encode_stage2_dataset,
)
from read2iso.stage2.eval_gs2 import _empirical_isoform_proportions, _jensen_shannon_divergence  # noqa: E402
from read2iso.stage2.features import (  # noqa: E402
    CachedEmbeddingStore,
    build_perturbation_descriptors,
    merge_stage2_datasets,
)
from read2iso.stage3.domains_idr import IsoformStructuralDelta, run_idr_safety_audit  # noqa: E402
from read2iso.stage3.eval_gs3 import (  # noqa: E402
    GATE_GS3_SCHEMA_VERSION,
    evaluate_gate_gs3,
    gate_gs3_report_to_dict,
)
from read2iso.stage3.feedback import (  # noqa: E402
    Iso2StructFeedbackConfig,
    Iso2StructPpiFeedbackModel,
    ReliabilityFeatures,
    ReliabilityHeadConfig,
    SelectiveReliabilityHead,
    Zo1IsoOperator,
    Zo1IsoOperatorConfig,
    Zo1OperatorDiagnostics,
    compute_systema_pearson_delta_pert,
    project_logits_to_simplex,
)
from read2iso.stage3.ppi_rewire import (  # noqa: E402
    GeneIsoformPpiKernel,
    IsoformPpiRewiringConfig,
    build_gene_isoform_ppi_kernel,
    verify_ppi_site_swap_invariance,
)
from read2iso.stage3.proteoform import (  # noqa: E402
    ProteoformSurvivalConfig,
    ProteoformSurvivalModel,
    evaluate_proteoform_concordance,
)

# ---------------------------------------------------------------------------
# Stage 3 Diagnostics & Reliability Feature Helpers
# ---------------------------------------------------------------------------


def _is_strictly_diagonal_likelihoods(likelihoods: ReadLikelihoods) -> bool:
    """Return True iff `likelihoods` has reads and every read maps to at most 1 isoform (zero ambiguity)."""
    if int(likelihoods.n_reads) <= 0:
        return False
    mat = likelihoods.a.tocsr()
    row_nnz = mat.indptr[1:] - mat.indptr[:-1]
    return int(row_nnz.size) > 0 and int(row_nnz.max()) <= 1


def _restore_diagonal_rsem_identifiability(dataset: Stage2Dataset) -> Stage2Dataset:
    """Restore `identifiability_weight=1.0` on strictly diagonal RSEM samples with `n_reads > 0`.

    On diagonal RSEM expected-count tables (every read maps to exactly one isoform, zero
    multi-mapping ambiguity), the empirical isoform simplex is strictly identifiable even when
    unexpressed isoforms have zero observed reads. Non-diagonal ambiguous designs are left untouched.
    """
    sample_map: dict[tuple[str, str], GeneLayerBSample] = {}
    new_samples: list[GeneLayerBSample] = []
    changed = False
    for s in dataset.samples:
        key = (s.sample_id, s.gene_id)
        if float(s.identifiability_weight) <= 0.0 and _is_strictly_diagonal_likelihoods(s.likelihoods):
            updated = replace(s, identifiability_weight=1.0)
            new_samples.append(updated)
            sample_map[key] = updated
            changed = True
        else:
            new_samples.append(s)
            sample_map[key] = s
    if not changed:
        return dataset
    new_pairs = tuple(
        replace(
            p,
            treated=sample_map[(p.treated.sample_id, p.treated.gene_id)],
            control=sample_map[(p.control.sample_id, p.control.gene_id)],
        )
        for p in dataset.contrast_pairs
    )
    return Stage2Dataset(samples=tuple(new_samples), contrast_pairs=new_pairs)


def _compute_zo1_diagnostics(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    masses: Mapping[tuple[str, str], tuple[float, float]],
    *,
    kernel_name: str,
    train_mu_by_gene: Mapping[str, np.ndarray] | None = None,
) -> Zo1OperatorDiagnostics:
    """Compute exact JSD, Perturbed Mean gain, and Systema `Pearson Delta_pert` for a `Zo1IsoOperator`."""
    ident_pairs = [
        p
        for p in dataset.contrast_pairs
        if min(float(p.treated.identifiability_weight), float(p.control.identifiability_weight)) > 0.0
    ]
    eval_pairs = ident_pairs if ident_pairs else list(dataset.contrast_pairs)
    if not eval_pairs:
        return Zo1OperatorDiagnostics(
            kernel_name=kernel_name,
            n_contrasts=0,
            n_donor_free_contrasts=0,
            mean_axis_p_mass=0.0,
            mean_axis_c_mass=0.0,
            mean_jsd=0.0,
            perturbed_mean_jsd=0.0,
            jsd_gain_vs_perturbed_mean=0.0,
            systema_pearson_delta_pert=0.0,
            perturbed_mean_systema_pearson=0.0,
        )

    emp_cache: dict[tuple[str, str], np.ndarray] = {}
    for pair in eval_pairs:
        for s in (pair.treated, pair.control):
            key = (s.sample_id, s.gene_id)
            if key not in emp_cache:
                emp_cache[key] = _empirical_isoform_proportions(s.likelihoods)

    deltas_by_gene: dict[str, list[np.ndarray]] = defaultdict(list)
    for pair in eval_pairs:
        t_key = (pair.treated.sample_id, pair.treated.gene_id)
        c_key = (pair.control.sample_id, pair.control.gene_id)
        deltas_by_gene[pair.gene_id].append(emp_cache[t_key] - emp_cache[c_key])
    mu_obs_by_gene = {
        gid: np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float64) for gid, vecs in deltas_by_gene.items()
    }

    weights: list[float] = []
    jsd_terms: list[float] = []
    pm_jsd_terms: list[float] = []
    p_masses: list[float] = []
    c_masses: list[float] = []
    n_donor_free = 0

    pred_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pm_pi_map: dict[tuple[str, str], np.ndarray] = {}
    obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
    ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pert_map: dict[tuple[str, str], str] = {}

    for idx, pair in enumerate(eval_pairs):
        t_key = (pair.treated.sample_id, pair.treated.gene_id)
        c_key = (pair.control.sample_id, pair.control.gene_id)
        w_raw = min(float(pair.treated.identifiability_weight), float(pair.control.identifiability_weight))
        w_eff = w_raw if w_raw > 0.0 else 1.0
        obs_pi = emp_cache[t_key]
        ctrl_pi = emp_cache[c_key]
        pred_pi = np.asarray(predictions[t_key].pi_biological, dtype=np.float64)

        # Out-of-sample Perturbed Mean JSD reference (train-fit mu when available; never cheats on eval labels)
        if train_mu_by_gene is not None:
            anchor = np.asarray(pair.treated.anchor_logits, dtype=np.float64)
            mu_tr = train_mu_by_gene.get(pair.gene_id)
            if mu_tr is not None and mu_tr.shape == anchor.shape:
                pm_jsd_pi = project_logits_to_simplex(anchor + mu_tr)
            else:
                pm_jsd_pi = project_logits_to_simplex(anchor)
        else:
            pm_jsd_pi = np.clip(ctrl_pi + mu_obs_by_gene[pair.gene_id], 1e-12, 1.0)
            pm_jsd_pi = pm_jsd_pi / float(np.sum(pm_jsd_pi))

        # Exact unclipped Systema Perturbed Mean reference (`ctrl_pi + mu_obs`) -> identically 0.0000
        pm_sys_pi = ctrl_pi + mu_obs_by_gene[pair.gene_id]

        ax_p, ax_c = masses.get(t_key, (0.0, 0.0))
        p_masses.append(float(ax_p))
        c_masses.append(float(ax_c))
        if ax_p <= 0.0 and ax_c <= 0.0:
            n_donor_free += 1

        weights.append(w_eff)
        jsd_terms.append(w_eff * _jensen_shannon_divergence(pred_pi, obs_pi))
        pm_jsd_terms.append(w_eff * _jensen_shannon_divergence(pm_jsd_pi, obs_pi))

        u_key = (f"{idx}:{pair.treated.sample_id}", pair.gene_id)
        pred_pi_map[u_key] = pred_pi
        pm_pi_map[u_key] = pm_sys_pi
        obs_pi_map[u_key] = obs_pi
        ctrl_pi_map[u_key] = ctrl_pi
        pert_map[u_key] = pair.treated.perturbation_id

    w_sum = math.fsum(weights)
    mean_jsd = math.fsum(jsd_terms) / w_sum
    pm_mean_jsd = math.fsum(pm_jsd_terms) / w_sum
    sys_pearson = compute_systema_pearson_delta_pert(pred_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
    pm_pearson = compute_systema_pearson_delta_pert(pm_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)

    return Zo1OperatorDiagnostics(
        kernel_name=kernel_name,
        n_contrasts=len(eval_pairs),
        n_donor_free_contrasts=n_donor_free,
        mean_axis_p_mass=float(math.fsum(p_masses) / float(len(p_masses))),
        mean_axis_c_mass=float(math.fsum(c_masses) / float(len(c_masses))),
        mean_jsd=float(mean_jsd),
        perturbed_mean_jsd=float(pm_mean_jsd),
        jsd_gain_vs_perturbed_mean=float(pm_mean_jsd - mean_jsd),
        systema_pearson_delta_pert=float(sys_pearson),
        perturbed_mean_systema_pearson=float(pm_pearson),
    )


def _extract_reliability_inputs(
    dataset: Stage2Dataset,
    primary_preds: Mapping[tuple[str, str], BaselinePrediction],
    static_preds: Mapping[tuple[str, str], BaselinePrediction],
    zo1_masses: Mapping[tuple[str, str], tuple[float, float]],
    fb_masses: Mapping[tuple[str, str], float],
    deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
) -> tuple[list[ReliabilityFeatures], list[float], list[float], list[str]]:
    """Build zero-leakage `ReliabilityFeatures` plus candidate/baseline errors for `SelectiveReliabilityHead`."""
    ident_pairs = [
        p
        for p in dataset.contrast_pairs
        if min(float(p.treated.identifiability_weight), float(p.control.identifiability_weight)) > 0.0
    ]
    eval_pairs = ident_pairs if ident_pairs else list(dataset.contrast_pairs)

    features: list[ReliabilityFeatures] = []
    cand_errors: list[float] = []
    base_errors: list[float] = []
    group_ids: list[str] = []

    for pair in eval_pairs:
        s = pair.treated
        key = (s.sample_id, s.gene_id)
        pred = primary_preds[key]
        stat = static_preds[key]
        anchor_pi = project_logits_to_simplex(s.anchor_logits)
        pred_pi = np.asarray(pred.pi_biological, dtype=np.float64)
        pred_res_norm = float(np.linalg.norm(pred_pi - anchor_pi))

        zo_p, zo_c = zo1_masses.get(key, (0.0, 0.0))
        ax_p = max(float(zo_p), float(fb_masses.get(key, 0.0)))
        ax_c = float(zo_c)
        is_donor_free = ax_p <= 0.0 and ax_c <= 0.0

        g_deltas = deltas_by_gene.get(s.gene_id) or deltas_by_gene.get(strip_ensembl_version(s.gene_id)) or {}
        idr_risk = 0.0
        if g_deltas:
            idr_vals = [float(d.idr_disruption) for d in g_deltas.values()]
            idr_risk = float(min(max(math.fsum(idr_vals) / float(len(idr_vals)), 0.0), 1.0))

        obs_pi = _empirical_isoform_proportions(s.likelihoods)
        cand_err = _jensen_shannon_divergence(pred_pi, obs_pi)
        base_err = _jensen_shannon_divergence(np.asarray(stat.pi_biological, dtype=np.float64), obs_pi)

        features.append(
            ReliabilityFeatures(
                sample_id=s.sample_id,
                gene_id=s.gene_id,
                perturbation_id=s.perturbation_id,
                pred_residual_norm=pred_res_norm,
                axis_p_kernel_mass=ax_p,
                axis_c_kernel_mass=ax_c,
                is_donor_free=is_donor_free,
                identifiability_weight=float(min(max(s.identifiability_weight, 0.0), 1.0)),
                idr_risk_flag=idr_risk,
            )
        )
        cand_errors.append(cand_err)
        base_errors.append(base_err)
        group_ids.append(s.gene_id)

    return features, cand_errors, base_errors, group_ids


def _build_stage3_ppi_kernel(
    *,
    train_dataset: Stage2Dataset,
    val_dataset: Stage2Dataset,
    eval_dataset: Stage2Dataset,
    bundle_payload: Mapping[str, Any],
    proteoform_model: ProteoformSurvivalModel,
    cfg: Mapping[str, Any],
) -> tuple[GeneIsoformPpiKernel, dict[str, dict[str, IsoformStructuralDelta]], dict[str, str]]:
    """Construct symmetric `K_static` & `K_iso` kernels strictly from control/basal usage (zero treated leakage)."""
    leak_free_edges, hygiene_audit = deserialize_leak_free_edges(bundle_payload)
    deltas_by_gene = deserialize_structural_deltas(bundle_payload)
    profiles = deserialize_structural_profiles(bundle_payload)

    sym_by_gene = {p.gene_id: p.gene_symbol for p in profiles}
    tx_order_by_gene: dict[str, tuple[str, ...]] = {}
    control_usage_num: dict[str, list[np.ndarray]] = defaultdict(list)

    all_genes: set[str] = {e.gene_a for e in leak_free_edges} | {e.gene_b for e in leak_free_edges}
    for ds in (train_dataset, val_dataset, eval_dataset):
        for s in ds.samples:
            all_genes.add(s.gene_id)
            if s.gene_id not in tx_order_by_gene and s.transcript_ids:
                tx_order_by_gene[s.gene_id] = tuple(s.transcript_ids)
            if ds is train_dataset and s.is_control and s.likelihoods.n_reads > 0:
                k_known = len(s.transcript_ids)
                emp = _empirical_isoform_proportions(s.likelihoods)[:k_known]
                if float(np.sum(emp)) > 0.0:
                    control_usage_num[s.gene_id].append(emp / float(np.sum(emp)))

    for gid, tx_map in deltas_by_gene.items():
        all_genes.add(gid)
        tx_order_by_gene.setdefault(gid, tuple(sorted(tx_map.keys())))

    # Estimate proteoform survival per transcript from fitted ProteoformSurvivalModel (Xu observations if matched,
    # or deterministic survival proxy derived from rigid-domain disruption when corpus transcripts differ from PB IDs).
    xu_obs = deserialize_xu_observations(bundle_payload)
    xu_surv_by_tx: dict[str, float] = {}
    xu_rna_frac_by_tx: dict[str, float] = {}
    for obs in xu_obs:
        pred = proteoform_model.predict_one(obs.record, obs.ejc_nmd)
        xu_surv_by_tx[obs.record.transcript_id] = float(pred.survival_prob)
        xu_rna_frac_by_tx[obs.record.transcript_id] = float(obs.record.rna_gene_fraction)

    isoform_survival_by_gene: dict[str, dict[str, float]] = {}
    for gid in sorted(all_genes):
        tx_ids = tx_order_by_gene.get(gid, ())
        g_deltas = deltas_by_gene.get(gid) or deltas_by_gene.get(strip_ensembl_version(gid)) or {}
        surv_map: dict[str, float] = {}
        for idx, tx_id in enumerate(tx_ids):
            if tx_id in xu_surv_by_tx:
                surv_map[tx_id] = xu_surv_by_tx[tx_id]
            elif tx_id in g_deltas:
                d = g_deltas[tx_id]
                plddt_factor = min(1.0, max(0.35, float(d.mean_retained_plddt) / 100.0))
                surv_map[tx_id] = float(
                    min(max((0.95 - 0.80 * d.structural_disruption_score) * plddt_factor, 0.05), 0.98)
                )
            else:
                surv_map[tx_id] = float(max(0.25, 0.90 - 0.15 * idx))
        isoform_survival_by_gene[gid] = surv_map

    control_usage_by_gene: dict[str, np.ndarray] = {}
    for gid, vecs in control_usage_num.items():
        first_len = vecs[0].shape[0]
        matching = [v for v in vecs if v.shape[0] == first_len]
        if matching:
            mean_v = np.mean(np.stack(matching, axis=0), axis=0, dtype=np.float64)
            s_v = float(np.sum(mean_v))
            if s_v > 0.0:
                control_usage_by_gene[gid] = mean_v / s_v
    for gid in sorted(all_genes):
        if gid in control_usage_by_gene:
            continue
        tx_ids = tx_order_by_gene.get(gid, ())
        if not tx_ids:
            continue
        xu_fracs = np.array([xu_rna_frac_by_tx.get(tid, 0.0) for tid in tx_ids], dtype=np.float64)
        if float(np.sum(xu_fracs)) > 0.0:
            control_usage_by_gene[gid] = xu_fracs / float(np.sum(xu_fracs))

    rew_raw = cfg["ppi_rewiring"]
    rew_cfg = IsoformPpiRewiringConfig(
        nmd_weight=float(rew_raw.get("nmd_weight", 0.45)),
        domain_weight=float(rew_raw.get("domain_weight", 0.40)),
        topology_weight=float(rew_raw.get("topology_weight", 0.15)),
        min_retention=float(rew_raw.get("min_retention", 0.05)),
        max_retention=float(rew_raw.get("max_retention", 1.0)),
        reactome_boost=float(rew_raw.get("reactome_boost", 0.05)),
    )
    gene_ids_sorted = sorted(all_genes)
    kernel = build_gene_isoform_ppi_kernel(
        gene_ids_sorted,
        leak_free_edges,
        isoform_survival_by_gene,
        deltas_by_gene,
        tx_order_by_gene,
        hygiene_audit=hygiene_audit,
        config=rew_cfg,
        control_isoform_usage_by_gene=control_usage_by_gene,
    )
    return kernel, deltas_by_gene, sym_by_gene


# ---------------------------------------------------------------------------
# Offline Smoke Synthetic Stage 2 Corpus & SplitGuard Builder
# ---------------------------------------------------------------------------


def _make_synthetic_likelihoods(
    probs: np.ndarray, *, gene_id: str, sample_id: str, n_reads: int = 80
) -> ReadLikelihoods:
    k_total = int(probs.shape[0])
    counts = np.maximum(1, np.round(probs * n_reads).astype(np.int64))
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    r_idx = 0
    for col_idx, cnt in enumerate(counts):
        for _ in range(int(cnt)):
            rows.append(r_idx)
            cols.append(col_idx)
            vals.append(1.0)
            r_idx += 1
    mat = sp.csr_matrix((np.asarray(vals, dtype=np.float64), (rows, cols)), shape=(r_idx, k_total))
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=mat)


def _build_offline_smoke_stage2_env(
    bundle_payload: Mapping[str, Any],
    *,
    seed: int = 1337,
) -> tuple[Stage2SplitGuard, Stage2Dataset, Stage2Dataset, Stage2Dataset, IsoGemmaCisTrans, str]:
    """Construct self-contained synthetic `train`/`val`/`test` datasets spanning all 3 regimes + `IsoGemmaCisTrans`."""
    rng = np.random.default_rng(seed)
    profiles = deserialize_structural_profiles(bundle_payload)
    genes = [(p.gene_id, p.gene_symbol) for p in profiles[:12]]
    deltas = deserialize_structural_deltas(bundle_payload)

    # 2 binary splicing sites (4 isoforms) with entries in {-0.5, +0.5} and active pair (0, 1).
    b_tilde = np.array([[-0.5, -0.5], [-0.5, 0.5], [0.5, -0.5], [0.5, 0.5]], dtype=np.float64)
    active_pairs = ((0, 1),)
    pair_distances = np.array([150.0], dtype=np.float64)
    unk_features = np.zeros((8,), dtype=np.float64)

    # Perturbations clustered by spliceosome complexes so PPI neighbor transfer has genuine signal.
    train_specs = (
        ("S_TR_CTRL_H", "HepG2", "CTRL", "control", True),
        ("S_TR_SF3B1_H", "HepG2", "SF3B1_KD", "SF3B", False),
        ("S_TR_U2AF1_H", "HepG2", "U2AF1_KD", "SF3B", False),
        ("S_TR_SRSF1_H", "HepG2", "SRSF1_KD", "SR", False),
        ("S_TR_SRSF3_H", "HepG2", "SRSF3_KD", "SR", False),
        ("S_TR_HNRNPA1_H", "HepG2", "HNRNPA1_KD", "HNRNP", False),
        ("S_TR_NONO_H", "HepG2", "NONO_KD", "PARASPECKLE", False),
        ("S_TR_PRPF8_H", "HepG2", "PRPF8_KD", "U5", False),
    )
    val_specs = (
        ("S_VA_CTRL_H", "HepG2", "CTRL", "control", True),
        ("S_VA_U2AF2_H", "HepG2", "U2AF2_KD", "SF3B", False),
        ("S_VA_SRSF7_H", "HepG2", "SRSF7_KD", "SR", False),
        ("S_VA_HNRNPC_H", "HepG2", "HNRNPC_KD", "HNRNP", False),
    )
    # Test covers all 3 regimes:
    # - Transport: SF3B1_KD / SRSF1_KD in held-out cell context K562
    # - Unseen_p: SF3B4_KD / PTBP1_KD / SFPQ_KD in seen context HepG2
    # - Zero_shot_c: TARDBP_KD / EFTUD2_KD in unseen context K562
    test_specs = (
        ("S_TE_CTRL_H", "HepG2", "CTRL", "control", True),
        ("S_TE_CTRL_K", "K562", "CTRL", "control", True),
        ("S_TE_SF3B1_K", "K562", "SF3B1_KD", "SF3B", False),
        ("S_TE_SRSF1_K", "K562", "SRSF1_KD", "SR", False),
        ("S_TE_SF3B4_H", "HepG2", "SF3B4_KD", "SF3B", False),
        ("S_TE_PTBP1_H", "HepG2", "PTBP1_KD", "HNRNP", False),
        ("S_TE_SFPQ_H", "HepG2", "SFPQ_KD", "PARASPECKLE", False),
        ("S_TE_TARDBP_K", "K562", "TARDBP_KD", "PARASPECKLE", False),
        ("S_TE_EFTUD2_K", "K562", "EFTUD2_KD", "U5", False),
    )

    moa_shift = {
        "SF3B": np.array([-0.55, 0.70, 0.25, -0.40], dtype=np.float64),
        "SR": np.array([0.45, -0.50, 0.55, -0.50], dtype=np.float64),
        "HNRNP": np.array([-0.35, -0.25, 0.80, -0.20], dtype=np.float64),
        "PARASPECKLE": np.array([0.30, 0.45, -0.55, -0.20], dtype=np.float64),
        "U5": np.array([-0.40, 0.35, -0.35, 0.40], dtype=np.float64),
    }

    def _build_ds(specs: Sequence[tuple[str, str, str, str, bool]], batch_tag: str) -> Stage2Dataset:
        samples: list[GeneLayerBSample] = []
        for g_idx, (gid, _sym) in enumerate(genes):
            tx_ids = tuple(sorted(deltas.get(gid, {}).keys()))[:4]
            if len(tx_ids) < 4:
                tx_ids = tuple(f"{gid}_T{i + 1}" for i in range(4))
            base_logits = np.array([0.65, 0.15, -0.20, -0.60], dtype=np.float64) + 0.05 * ((g_idx % 3) - 1)
            base_logits = base_logits - float(np.mean(base_logits))
            c0 = rng.normal(0.0, 0.2, size=(2, 16)).astype(np.float64)
            c1 = rng.normal(0.0, 0.2, size=(2, 16)).astype(np.float64)
            iso_f = rng.normal(0.0, 0.2, size=(4, 8)).astype(np.float64)
            iso_f = iso_f - np.mean(iso_f, axis=0, keepdims=True)

            for sid, ctx, pert, moa, is_ctrl in specs:
                if is_ctrl:
                    logits = base_logits
                else:
                    # Shared complex shift + subtle gene-specific structural coupling
                    shift = moa_shift.get(moa, np.zeros((4,), dtype=np.float64)) * (0.9 + 0.1 * (g_idx % 3))
                    logits = base_logits + shift
                probs = project_logits_to_simplex(logits)
                lik = _make_synthetic_likelihoods(probs, gene_id=gid, sample_id=sid, n_reads=100)
                ident = compute_design_identifiability(lik)
                samples.append(
                    GeneLayerBSample(
                        sample_id=sid,
                        cohort_id="offline_smoke_encode",
                        cell_context=ctx,
                        perturbation_id=pert,
                        moa_family=moa,
                        platform="ILLUMINA_SR",
                        batch_id=f"{batch_tag}_{ctx}",
                        is_control=is_ctrl,
                        gene_id=gid,
                        transcript_ids=tx_ids,
                        has_unk=False,
                        likelihoods=lik,
                        identifiability=ident,
                        identifiability_weight=1.0,
                        anchor_logits=base_logits.copy(),
                        b_tilde=b_tilde.copy(),
                        active_pairs=active_pairs,
                        site_choice0_features=c0.copy(),
                        site_choice1_features=c1.copy(),
                        pair_distances=pair_distances.copy(),
                        isoform_features=iso_f.copy(),
                        unk_features=unk_features.copy(),
                    )
                )
        return Stage2Dataset(samples=samples, contrast_pairs=build_within_platform_contrasts(samples))

    train_ds = _build_ds(train_specs, "B_TR")
    val_ds = _build_ds(val_specs, "B_VA")
    test_ds = _build_ds(test_specs, "B_TE")

    # Build a valid D037-clean IsoPerturbManifest (disjoint manifest perturbation groups + untouched confirmation_locked).
    train_pert_set = {s[2] for s in train_specs if not s[4]}
    manifest_samples = [
        PerturbationSample(
            sample_id=sid,
            cohort_id="offline_smoke_encode",
            cell_context=ctx,
            perturbation_id=pert,
            moa_family=moa,
            platform="ILLUMINA_SR",
            chromosomes=("chr1",),
            gene_ids=(genes[0][0],),
            is_control=is_ctrl,
        )
        for sid, ctx, pert, moa, is_ctrl in (*train_specs, *val_specs)
    ]
    manifest_samples.extend(
        PerturbationSample(
            sample_id=sid,
            cohort_id="offline_smoke_encode",
            cell_context=ctx,
            perturbation_id=pert,
            moa_family=moa,
            platform="ILLUMINA_SR",
            chromosomes=("chr1",),
            gene_ids=(genes[0][0],),
            is_control=is_ctrl,
        )
        for sid, ctx, pert, moa, is_ctrl in test_specs
        if is_ctrl or pert not in train_pert_set
    )
    manifest_samples.append(
        PerturbationSample(
            sample_id="S_LOCKED_CHR8",
            cohort_id="gse245324_local",
            cell_context="cortical_neuron",
            perturbation_id="LOCKED_CTRL",
            moa_family="locked",
            platform="ONT_CDNA",
            chromosomes=("chr8",),
            gene_ids=("ENSG00000104435.14",),
            is_control=True,
        )
    )
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset({"ENSG00000104435.14"}),
        heldout_cell_contexts=frozenset({"K562"}),
        heldout_perturbations=frozenset({"SF3B4_KD", "PTBP1_KD", "SFPQ_KD", "TARDBP_KD", "EFTUD2_KD"}),
        heldout_moa_families=frozenset(),
        val_fraction=0.25,
        seed=seed,
        allow_training_on_eval_only_outputs=False,
    )
    assignments = build_split_assignments(manifest_samples, policy)
    train_ids = {s[0] for s in train_specs}
    val_ids = {s[0] for s in val_specs}
    fixed_assignments = tuple(
        SplitAssignment(
            sample_id=a.sample_id,
            role=(
                "confirmation_locked"
                if a.sample_id == "S_LOCKED_CHR8"
                else ("train" if a.sample_id in train_ids else ("val" if a.sample_id in val_ids else "test"))
            ),
            reason=a.reason,
        )
        for a in assignments
    )
    ds_rec = DatasetRecord(
        cohort_id="offline_smoke_encode",
        title="Offline Smoke Stage 3 Cohort",
        citation_id="SMOKE_2026",
        access_status="PUBLIC_VERIFIED",
        accessions=("SMOKE001",),
        repository="local_synthetic",
        platforms=("ILLUMINA_SR",),
        modalities=("RNA-seq",),
        organism="Homo sapiens",
        n_samples=len(manifest_samples),
        n_perturbations=12,
        license_note="MIT",
        provenance_url="https://example.org/offline-smoke",
    )
    m_sha = compute_manifest_sha256("1.0", (ds_rec,), manifest_samples, policy, fixed_assignments)
    manifest = IsoPerturbManifest(
        schema_version="1.0",
        created_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        datasets=(ds_rec,),
        samples=tuple(manifest_samples),
        policy=policy,
        assignments=fixed_assignments,
        manifest_sha256=m_sha,
    )
    split_guard = Stage2SplitGuard(
        manifest=manifest,
        forbidden_gene_ids=frozenset({"ENSG00000104435.14", "ENSG00000104435"}),
        gene_chromosomes={"ENSG00000104435.14": "chr8", **{gid: "chr1" for gid, _ in genes}},
    )

    torch.manual_seed(seed)
    model_cfg = IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(state_dim=16, pert_dim=16, hidden_dim=32, z_trans_dim=16, n_layers=1, seed=seed),
        cis=CisTrunkConfig(cis_in_dim=16, z_trans_dim=16, hidden_dim=32, seed=seed),
        iso_in_dim=8,
        unk_in_dim=8,
    )
    model = IsoGemmaCisTrans(model_cfg, dtype=torch.float32)
    model.eval()
    ckpt_sha = hashlib.sha256(f"offline_smoke_isogemma_seed_{seed}".encode()).hexdigest()
    return split_guard, train_ds, val_ds, test_ds, model, ckpt_sha


# ---------------------------------------------------------------------------
# Live Dataset & Checkpoint Loading
# ---------------------------------------------------------------------------


def _load_aligned_corpus_split(
    tsv_gz_path: Path,
    *,
    role: str,
    mode: str,
    split_guard: Stage2SplitGuard,
    build_cfg: Any,
    gtf_path: Path,
    fixed_tx_by_gene: Mapping[str, tuple[str, ...]] | None = None,
) -> Stage2Dataset:
    """Load an M14.5 corpus split aligned to `train`-defined transcript orderings (zero val/test leakage)."""
    if fixed_tx_by_gene is None:
        raw_ds = load_corpus_split_tsv_gz(
            tsv_gz_path,
            role=role,  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
            split_guard=split_guard,
            build_cfg=build_cfg,
            gtf_path=gtf_path,
        )
        return _restore_diagonal_rsem_identifiability(raw_ds)

    split_guard.assert_roles_allowed(frozenset({role}), mode=mode)  # type: ignore[arg-type]
    counts_by_cohort, meta_by_cohort, genes_by_cohort, plat_by_cohort = _parse_corpus_tsv_by_cohort(
        tsv_gz_path, role=role  # type: ignore[arg-type]
    )
    datasets: list[Stage2Dataset] = []
    for cohort_id in sorted(counts_by_cohort):
        c_map = counts_by_cohort[cohort_id]
        sids = sorted(c_map.keys())
        first_sid = sids[0] if sids else None
        aligned_counts: dict[str, dict[str, dict[str, float]]] = {}
        for sid in sids:
            g_out: dict[str, dict[str, float]] = {}
            for gid, tx_dict in c_map[sid].items():
                target_txs = fixed_tx_by_gene.get(gid)
                if target_txs is not None:
                    d = {tx: float(tx_dict.get(tx, 0.0)) for tx in target_txs}
                    if sid == first_sid:
                        for tx in target_txs:
                            if d[tx] == 0.0:
                                # Keeps train transcript slot present while rounding to 0 reads
                                d[tx] = 1e-9
                    g_out[gid] = d
                else:
                    g_out[gid] = dict(tx_dict)
            aligned_counts[sid] = g_out
        ds = build_encode_stage2_dataset(
            aligned_counts,
            meta_by_cohort[cohort_id],
            selected_gene_ids=sorted(genes_by_cohort[cohort_id]),
            split_guard=split_guard,
            allowed_roles=frozenset({role}),  # type: ignore[arg-type]
            mode=mode,  # type: ignore[arg-type]
            cohort_id=cohort_id,
            platform=plat_by_cohort[cohort_id],
            config=build_cfg,
        )
        if len(ds) > 0:
            datasets.append(ds)
    if not datasets:
        raise RuntimeError(f"Reloading {tsv_gz_path} produced zero valid Stage2 samples.")
    merged = merge_stage2_datasets(datasets, split_guard=split_guard) if len(datasets) > 1 else datasets[0]
    if gtf_path.is_file():
        merged, _ = filter_dataset_d037_chromosomes(merged, gtf_path, split_guard)
    assert_control_bound_anchors(merged, split_label=role)
    return _restore_diagonal_rsem_identifiability(merged)


def _load_live_stage2_env(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    *,
    val_only: bool,
) -> tuple[
    OpenWeightLicenseRegistry,
    Stage2SplitGuard,
    dict[str, Any],
    Stage2Dataset,
    Stage2Dataset,
    Stage2Dataset,
    IsoGemmaCisTrans,
    Path,
    str,
    CachedEmbeddingStore | None,
    dict[str, Any],
]:
    gov_cfg, m145_refs = cfg["governance"], cfg["m145"]
    m145_cfg = load_stage3_toml_config(resolve_repo_path(gov_cfg["m145_config_path"]))
    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    store_root = resolve_cli_path(args.store_root, gov_cfg, "store_root", require_exists_if_override=True, expect_dir=True)
    calibrator_path = resolve_cli_path(args.calibrator_path, gov_cfg, "calibrator_path", require_exists_if_override=True)
    corpus_dir = resolve_cli_path(args.corpus_dir, m145_refs, "corpus_dir", require_exists_if_override=True, expect_dir=True)
    ckpt_path = resolve_cli_path(args.checkpoint, m145_refs, "checkpoint_path", require_exists_if_override=True)

    registry, split_guard, gov_summary = verify_stage3_governance(cfg, manifest_path, offline_smoke=False)
    assert split_guard is not None
    split_guard.assert_roles_allowed(frozenset({"train"}), mode="train")
    split_guard.assert_roles_allowed(frozenset({"val"}), mode="val")
    if not val_only:
        split_guard.assert_roles_allowed(frozenset({"test"}), mode="eval_test")

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Frozen Stage 2 checkpoint not found: {ckpt_path}")
    primary_model, ckpt_manifest = load_stage2_checkpoint(ckpt_path, map_location="cpu")
    primary_model.eval()
    verified_sha = ckpt_manifest.state_sha256

    eval_seed = int(args.seed) if args.seed is not None else int(cfg["eval_gs3"]["seed"])
    build_cfg = build_encode_corpus_config(
        m145_cfg,
        cis_in_dim=int(primary_model.config.cis.cis_in_dim),
        iso_in_dim=int(primary_model.config.iso_in_dim),
        unk_in_dim=int(primary_model.config.unk_in_dim),
        seed=eval_seed,
    )
    train_ds = _load_aligned_corpus_split(
        corpus_dir / "train.tsv.gz", role="train", mode="train", split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path
    )
    train_tx_by_gene: dict[str, tuple[str, ...]] = {}
    for s in train_ds.samples:
        train_tx_by_gene.setdefault(s.gene_id, s.transcript_ids)

    val_ds = _load_aligned_corpus_split(
        corpus_dir / "val.tsv.gz",
        role="val",
        mode="val",
        split_guard=split_guard,
        build_cfg=build_cfg,
        gtf_path=gtf_path,
        fixed_tx_by_gene=train_tx_by_gene,
    )
    if val_only:
        eval_ds = val_ds
    else:
        encode_test = _load_aligned_corpus_split(
            corpus_dir / "test.tsv.gz",
            role="test",
            mode="eval_test",
            split_guard=split_guard,
            build_cfg=build_cfg,
            gtf_path=gtf_path,
            fixed_tx_by_gene=train_tx_by_gene,
        )
        schubert_ds, _ = _load_optional_schubert_test_dataset(
            m145_cfg,
            store_root=store_root,
            calibrator_path=calibrator_path,
            gtf_path=gtf_path,
            split_guard=split_guard,
            cis_in_dim=build_cfg.cis_in_dim,
            iso_in_dim=build_cfg.iso_in_dim,
            unk_in_dim=build_cfg.unk_in_dim,
            skip_schubert=bool(args.skip_schubert_test) or not bool(m145_refs.get("include_schubert_test", True)),
        )
        eval_ds = merge_stage2_datasets([encode_test, schubert_ds], split_guard=split_guard) if schubert_ds is not None else encode_test

    for label, ds in (("train", train_ds), ("val", val_ds), ("eval", eval_ds)):
        assert_control_bound_anchors(ds, split_label=label)

    if not val_only:
        policy = build_multi_axis_policy(m145_cfg, min_train_rbps=1, min_val_rbps=1)
        split_audit = audit_multi_axis_disjointness(train_ds, val_ds, eval_ds, split_guard=split_guard, policy=policy)
        if not split_audit.passed:
            raise RuntimeError(f"Multi-axis disjointness audit FAILED: {list(split_audit.reasons)}")

    cache_audit: dict[str, Any] = {"flashzoi_cache_loaded": False, "cellgemma_cache_loaded": False}
    fz_path = resolve_cli_path(args.flashzoi_cache, m145_refs, "flashzoi_cache_path", require_exists_if_override=True)
    if fz_path.is_file():
        fz_store = CachedEmbeddingStore.load(fz_path, registry=registry)
        strict_cis = not bool(m145_refs.get("allow_partial_cis_cache", True))
        cache_audit.update(
            {
                "flashzoi_cache_loaded": True,
                "flashzoi_cache_path": str(fz_path),
                "flashzoi_cache_sha256": fz_store.manifest.weights_sha256,
                "flashzoi_coverage_eval": compute_cis_cache_coverage(eval_ds, fz_store),
            }
        )
        train_ds = apply_multi_cohort_cis_embeddings(train_ds, fz_store, split_guard=split_guard, strict=strict_cis)
        val_ds = apply_multi_cohort_cis_embeddings(val_ds, fz_store, split_guard=split_guard, strict=strict_cis)
        eval_ds = apply_multi_cohort_cis_embeddings(eval_ds, fz_store, split_guard=split_guard, strict=strict_cis)

    cg_store: CachedEmbeddingStore | None = None
    cg_path = resolve_cli_path(args.cellgemma_cache, m145_refs, "cellgemma_cache_path", require_exists_if_override=True)
    if cg_path.is_file():
        cg_store = CachedEmbeddingStore.load(cg_path, registry=registry)
        cache_audit.update(
            {
                "cellgemma_cache_loaded": True,
                "cellgemma_cache_path": str(cg_path),
                "cellgemma_cache_sha256": cg_store.manifest.weights_sha256,
            }
        )

    return registry, split_guard, gov_summary, train_ds, val_ds, eval_ds, primary_model, ckpt_path, verified_sha, cg_store, cache_audit


# ---------------------------------------------------------------------------
# End-to-End Stage 3 Gate G-S3 Runner
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M15 Stage 3 Single-Touch Gate G-S3 Evaluation CLI.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to configs/m15_stage3_ppi.toml.")
    parser.add_argument("--bundle", type=Path, default=None, help="Path to data/m15_stage3/stage3_bundle.json.")
    parser.add_argument("--val-only", action="store_true", help="Diagnostic val pass (does not touch test or write final test report).")
    parser.add_argument("--offline-smoke", action="store_true", help="100% offline deterministic synthetic Gate G-S3 verification.")
    parser.add_argument("--output-report", type=Path, default=None, help="Override output JSON report path.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Override frozen Stage 2 checkpoint .pt path.")
    parser.add_argument("--corpus-dir", type=Path, default=None, help="Override M14.5 corpus directory.")
    parser.add_argument("--flashzoi-cache", type=Path, default=None, help="Override Flashzoi cis cache .npz path.")
    parser.add_argument("--cellgemma-cache", type=Path, default=None, help="Override CellGemma trans cache .npz path.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench manifest JSON path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 calibrator JSON path.")
    parser.add_argument("--skip-schubert-test", action="store_true", help="Skip merging Schubert IsoPerturbBench test split.")
    parser.add_argument("--n-bootstrap", type=int, default=None, help="Override paired gene bootstrap replicate count.")
    parser.add_argument("--seed", type=int, default=None, help="Override deterministic evaluation seed.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_stage3_toml_config(args.config)
    eval_cfg, out_cfg = cfg["eval_gs3"], cfg["outputs"]

    if bool(eval_cfg.get("include_nuisance_at_eval", False)):
        raise ValueError("D040 violation: eval_gs3.include_nuisance_at_eval must be false.")

    eval_seed = int(args.seed) if args.seed is not None else int(eval_cfg.get("seed", 1337))
    n_bootstrap = int(args.n_bootstrap) if args.n_bootstrap is not None else (200 if args.offline_smoke else int(eval_cfg.get("n_bootstrap", 2000)))
    swap_tol = float(cfg["m145"].get("swap_equivariance_tol", 1e-12))

    if args.offline_smoke and args.output_report is None:
        smoke_name = "offline_smoke_gate_gs3_val_report.json" if args.val_only else "offline_smoke_gate_gs3_report.json"
        output_report = resolve_repo_path(Path("data/m15_stage3") / smoke_name)
    else:
        default_out_key = "val_report_path" if args.val_only else "report_path"
        output_report = resolve_cli_path(args.output_report, out_cfg, default_out_key)

    if args.offline_smoke:
        registry, _, gov_summary = verify_stage3_governance(cfg, None, offline_smoke=True)
        bundle_payload = (
            load_stage3_bundle(args.bundle)
            if args.bundle is not None
            else build_offline_smoke_bundle(cfg, registry=registry)
        )
        split_guard, train_ds, val_ds, test_ds, primary_model, verified_sha = _build_offline_smoke_stage2_env(
            bundle_payload, seed=eval_seed
        )
        eval_ds = val_ds if args.val_only else test_ds
        ckpt_path = Path("offline_smoke/m145_isogemma_smoke.pt")
        cg_store: CachedEmbeddingStore | None = None
        cache_audit: dict[str, Any] = {"offline_smoke": True}
    else:
        bundle_path = resolve_cli_path(args.bundle, out_cfg, "bundle_path", require_exists_if_override=True)
        bundle_payload = load_stage3_bundle(bundle_path)
        (
            registry,
            split_guard,
            gov_summary,
            train_ds,
            val_ds,
            eval_ds,
            primary_model,
            ckpt_path,
            verified_sha,
            cg_store,
            cache_audit,
        ) = _load_live_stage2_env(args, cfg, val_only=bool(args.val_only))

    # 1. Build descriptors & verify < 1e-12 CPU float64 Stage 2 swap equivariance
    state_dim = int(primary_model.config.trans.state_dim)
    pert_dim = int(primary_model.config.trans.pert_dim)
    train_descs = build_perturbation_descriptors(
        train_ds.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=state_dim, pert_dim=pert_dim
    )
    val_descs = build_perturbation_descriptors(
        val_ds.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=state_dim, pert_dim=pert_dim
    )
    eval_descs = (
        val_descs
        if eval_ds is val_ds
        else build_perturbation_descriptors(
            eval_ds.samples, cell_embedding_store=cg_store, pert_embedding_store=cg_store, state_dim=state_dim, pert_dim=pert_dim
        )
    )
    swap_sample, swap_desc = _pick_audit_sample(eval_ds, eval_descs)
    swap_audit = _audit_model_swap_cpu_f64(primary_model, swap_sample, swap_desc, tol=swap_tol)
    if not swap_audit.passed:
        raise AssertionError(f"CPU float64 swap equivariance audit FAILED: max_overall_err={swap_audit.max_overall_err} >= {swap_tol}")

    # 2. Fit ProteoformSurvivalModel strictly on xu_train & evaluate on xu_val / xu_test
    xu_all = deserialize_xu_observations(bundle_payload)
    xu_train = [o for o in xu_all if o.split_role == "xu_train"]
    xu_eval_role = "xu_val" if args.val_only else "xu_test"
    xu_eval = [o for o in xu_all if o.split_role == xu_eval_role]
    if not xu_eval:
        raise ValueError(
            f"No Xu et al. 2026 observations found for split_role={xu_eval_role!r} "
            f"(refusing fallback from xu_test to xu_val)."
        )

    pm_raw = cfg["proteoform_model"]
    pf_model = ProteoformSurvivalModel(
        ProteoformSurvivalConfig(
            ejc_threshold_nt=int(pm_raw.get("ejc_threshold_nt", 50)),
            ridge_l2=float(pm_raw.get("ridge_l2", 1.0)),
            max_iter=int(pm_raw.get("max_iter", 200)),
            tol=float(pm_raw.get("tol", 1e-8)),
            seed=int(pm_raw.get("seed", eval_seed)),
            include_rna_expression=bool(pm_raw.get("include_rna_expression", True)),
            include_uniprot_canonical=bool(pm_raw.get("include_uniprot_canonical", True)),
        )
    ).fit(xu_train)
    proteoform_report = evaluate_proteoform_concordance(
        xu_eval, pf_model, split_name=xu_eval_role, n_bootstrap=n_bootstrap, seed=eval_seed
    )

    # 3. Audit UniProt IDR safety & construct leak-free K_static / K_iso kernels + verify < 1e-12 PPI site-swap invariance
    profiles = deserialize_structural_profiles(bundle_payload)
    idr_audit = run_idr_safety_audit(profiles, pass_threshold=float(eval_cfg.get("idr_safety_threshold", 0.95)))
    ppi_kernel, deltas_by_gene, _ = _build_stage3_ppi_kernel(
        train_dataset=train_ds,
        val_dataset=val_ds,
        eval_dataset=eval_ds,
        bundle_payload=bundle_payload,
        proteoform_model=pf_model,
        cfg=cfg,
    )
    ppi_swap_max_err = 0.0
    for sample in eval_ds.samples:
        if sample.gene_id in ppi_kernel.isoform_retention_by_gene and int(sample.b_tilde.shape[1]) > 0:
            err = verify_ppi_site_swap_invariance(ppi_kernel, sample.b_tilde, sample.gene_id, tol=swap_tol)
            ppi_swap_max_err = max(ppi_swap_max_err, float(err))
            break

    # 4. Frozen base Stage 2 predictions (strictly include_nuisance=False)
    base_train_preds = predict_isogemma_dataset(primary_model, train_ds, train_descs, model_name="Stage2_Base", zero_delta_j=False)
    base_val_preds = predict_isogemma_dataset(primary_model, val_ds, val_descs, model_name="Stage2_Base", zero_delta_j=False)
    base_eval_preds = (
        base_val_preds
        if eval_ds is val_ds
        else predict_isogemma_dataset(primary_model, eval_ds, eval_descs, model_name="Stage2_Base", zero_delta_j=False)
    )

    # 5. Fit Iso2StructPpiFeedbackModel (K_iso vs. K_static) strictly on train, val-selected hyperparameters
    fb_raw = cfg["feedback_model"]
    fb_cfg = Iso2StructFeedbackConfig(
        feedback_strength_grid=tuple(float(v) for v in fb_raw["feedback_strength_grid"]),
        shrinkage_tau_grid=tuple(float(v) for v in fb_raw["shrinkage_tau_grid"]),
        ridge_alpha=float(fb_raw.get("ridge_alpha", 1.0)),
        max_abs_feedback=float(fb_raw.get("max_abs_feedback", 4.0)),
        use_isoform_contrast_modulation=bool(fb_raw.get("use_isoform_contrast_modulation", True)),
        seed=int(fb_raw.get("seed", eval_seed)),
    )
    primary_fb = Iso2StructPpiFeedbackModel(fb_cfg, model_name="Iso2Struct_PPI_K_iso").fit(
        train_ds,
        base_train_preds,
        ppi_kernel,
        use_isoform_kernel=True,
        val_dataset=val_ds,
        base_val_predictions=base_val_preds,
    )
    static_fb = Iso2StructPpiFeedbackModel(fb_cfg, model_name="CellGemma_StaticSTRING_exp_db").fit(
        train_ds,
        base_train_preds,
        ppi_kernel,
        use_isoform_kernel=False,
        val_dataset=val_ds,
        base_val_predictions=base_val_preds,
    )
    val_prim_preds, val_fb_masses = primary_fb.predict_dataset(val_ds, base_val_preds)
    val_stat_preds, _ = static_fb.predict_dataset(val_ds, base_val_preds)
    eval_prim_preds, eval_fb_masses = (
        (val_prim_preds, val_fb_masses) if eval_ds is val_ds else primary_fb.predict_dataset(eval_ds, base_eval_preds)
    )
    eval_stat_preds, _ = (
        (val_stat_preds, {}) if eval_ds is val_ds else static_fb.predict_dataset(eval_ds, base_eval_preds)
    )

    # 6. Fit closed-form Zo1IsoOperator (K_iso vs. gene_string_exp_db) strictly on train
    zo_raw = cfg["zo1_operator"]
    zo_cfg = Zo1IsoOperatorConfig(
        ridge_lambda=float(zo_raw.get("ridge_lambda", 1.0)),
        rank_r=int(zo_raw.get("rank_r", 16)),
        axis_p_shrinkage_tau=float(zo_raw.get("axis_p_shrinkage_tau", 5.0)),
        axis_c_weight=float(zo_raw.get("axis_c_weight", 1.0)),
        axis_p_weight=float(zo_raw.get("axis_p_weight", 1.0)),
        max_abs_delta=float(zo_raw.get("max_abs_delta", 6.0)),
        use_basal_scaling=bool(zo_raw.get("use_basal_scaling", True)),
        seed=int(zo_raw.get("seed", eval_seed)),
    )
    zo1_k_iso = Zo1IsoOperator(zo_cfg, kernel_name="K_iso").fit(
        train_ds, ppi_kernel.isoform_rewired_kernel, ppi_kernel.gene_ids
    )
    zo1_gene_string = Zo1IsoOperator(zo_cfg, kernel_name="gene_string_exp_db").fit(
        train_ds, ppi_kernel.gene_static_kernel, ppi_kernel.gene_ids
    )
    _, val_zo1_masses = zo1_k_iso.predict_dataset(val_ds)
    eval_zo1_k_iso_preds, eval_zo1_k_iso_masses = zo1_k_iso.predict_dataset(eval_ds)
    eval_zo1_gene_preds, eval_zo1_gene_masses = zo1_gene_string.predict_dataset(eval_ds)

    zo1_k_iso_diag = _compute_zo1_diagnostics(
        eval_ds,
        eval_zo1_k_iso_preds,
        eval_zo1_k_iso_masses,
        kernel_name="K_iso",
        train_mu_by_gene=zo1_k_iso._mu_by_gene,
    )
    zo1_gene_diag = _compute_zo1_diagnostics(
        eval_ds,
        eval_zo1_gene_preds,
        eval_zo1_gene_masses,
        kernel_name="gene_string_exp_db",
        train_mu_by_gene=zo1_gene_string._mu_by_gene,
    )

    # 7. Fit parsimonious SelectiveReliabilityHead strictly on val out-of-fold & evaluate on eval_ds
    rel_raw = cfg["reliability_head"]
    rel_head = SelectiveReliabilityHead(
        ReliabilityHeadConfig(
            n_folds=int(rel_raw.get("n_folds", 5)),
            ridge_alpha=float(rel_raw.get("ridge_alpha", 1.0)),
            abstention_floor=float(rel_raw.get("abstention_floor", 0.25)),
            use_extended_features=bool(rel_raw.get("use_extended_features", False)),
            seed=int(rel_raw.get("seed", eval_seed)),
        )
    )
    val_rel_feats, val_cand_errs, _, val_groups = _extract_reliability_inputs(
        val_ds, val_prim_preds, val_stat_preds, val_zo1_masses, val_fb_masses, deltas_by_gene
    )
    rel_head.fit(val_rel_feats, val_cand_errs, group_ids=val_groups)
    eval_rel_feats, eval_cand_errs, eval_base_errs, _ = _extract_reliability_inputs(
        eval_ds, eval_prim_preds, eval_stat_preds, eval_zo1_k_iso_masses, eval_fb_masses, deltas_by_gene
    )
    eval_rel_preds = rel_head.predict(eval_rel_feats)
    selective_curve = rel_head.evaluate_curve(
        eval_rel_preds, eval_cand_errs, eval_base_errs, model_name=primary_fb.model_name
    )

    # 8. Single-touch Gate G-S3 evaluation & canonical atomic JSON output
    train_perturbations = frozenset(s.perturbation_id for s in train_ds.samples if not s.is_control)
    train_cell_contexts = frozenset(s.cell_context for s in train_ds.samples)
    complex_memberships = {
        str(k): frozenset(str(c) for c in v) for k, v in (bundle_payload.get("complex_memberships") or {}).items()
    }
    boltz2_spot_check = bundle_payload.get("boltz2_spot_check") or {"status": "NOT_AVAILABLE"}

    gate_report = evaluate_gate_gs3(
        test_dataset=eval_ds,
        primary_predictions=eval_prim_preds,
        static_string_predictions=eval_stat_preds,
        base_stage2_predictions=base_eval_preds,
        zo1_k_iso_predictions=eval_zo1_k_iso_preds,
        zo1_gene_string_predictions=eval_zo1_gene_preds,
        zo1_k_iso_diagnostics=zo1_k_iso_diag,
        zo1_gene_string_diagnostics=zo1_gene_diag,
        proteoform_concordance=proteoform_report,
        idr_safety_audit=idr_audit,
        ppi_kernel=ppi_kernel,
        structural_deltas_by_gene=deltas_by_gene,
        selective_prediction=selective_curve,
        split_guard=split_guard,
        train_perturbations=train_perturbations,
        train_cell_contexts=train_cell_contexts,
        complex_memberships=complex_memberships,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=verified_sha,
        boltz2_spot_check=boltz2_spot_check,
        n_bootstrap=n_bootstrap,
        seed=eval_seed,
    )

    report_body: dict[str, Any] = {
        "schema_version": GATE_GS3_SCHEMA_VERSION,
        "generated_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "mode": "offline_smoke" if args.offline_smoke else ("val_diagnostic" if args.val_only else "single_touch_test"),
        "split_evaluated": "val" if args.val_only else "test",
        "config_path": str(args.config),
        "governance": {**gov_summary, "include_nuisance_at_eval": False},
        "caches": cache_audit,
        "swap_audits": {
            "stage2_cpu_float64": asdict(swap_audit),
            "ppi_site_swap_max_err": ppi_swap_max_err,
            "ppi_site_swap_passed": ppi_swap_max_err < swap_tol,
        },
        "feedback_selection": {
            "k_iso_strength": primary_fb.selected_feedback_strength,
            "k_iso_tau": primary_fb.selected_shrinkage_tau,
            "static_string_strength": static_fb.selected_feedback_strength,
            "static_string_tau": static_fb.selected_shrinkage_tau,
        },
        "gate_gs3": gate_gs3_report_to_dict(gate_report),
    }
    report_payload = {**report_body, "report_sha256": canonical_json_sha256(report_body)}
    atomic_write_json(output_report, report_payload)

    print(
        json.dumps(
            {
                "mode": report_body["mode"],
                "split_evaluated": report_body["split_evaluated"],
                "overall_status": gate_report.overall_status,
                "subgate_statuses": dict(gate_report.subgate_statuses),
                "output_report": str(output_report),
                "report_sha256": report_payload["report_sha256"],
                "receipt_sha256": gate_report.test_receipt.receipt_sha256,
                "confirmation_locked_touched": gate_report.test_receipt.confirmation_locked_touched,
                "swap_audit_passed": swap_audit.passed,
                "ppi_site_swap_max_err": ppi_swap_max_err,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
