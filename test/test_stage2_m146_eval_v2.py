"""Blind contract tests for `read2iso.stage2.eval_gs2_v2` (`M14.6-T4`).

Written strictly from public `.pyi` stubs (`eval_gs2_v2.pyi`, `eval_gs2.pyi`,
`retrieval_v2.pyi`, `feedback.pyi`, `ppi_rewire.pyi`, `data.pyi`, `guards.pyi`)
and `docs/milestones/M14.6-stage2d-rebuild.md` without reading any implementation
`.py` file under `src/`.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import (
    DatasetRecord,
    IsoPerturbManifest,
    PerturbationSample,
    SplitPolicy,
    build_split_assignments,
    compute_manifest_sha256,
    save_manifest,
)
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability
from read2iso.stage2 import (
    CisTrunkConfig,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LoRAConfig,
    PlatformNuisanceConfig,
    TransBackboneConfig,
)
from read2iso.stage2.baselines import (
    BaselinePrediction,
    FlashzoiStaticBaseline,
    HelixStaticCisRBPBaseline,
    MarginalOnlyAblation,
    MeanShiftBaseline,
    RhaisterBaseline,
)
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2Dataset,
    WithinPlatformContrastPair,
    build_within_platform_contrasts,
)
from read2iso.stage2.eval_gs2 import (
    AlphaGenomeEvalRecord,
    CrypticExonLocusSpec,
    EvalOnlyAlphaGenomeGuard,
    SingleTouchTestReceipt,
)
from read2iso.stage2.eval_gs2_v2 import (
    GATE_GS2_V2_SCHEMA_VERSION,
    GateGS2V2Report,
    RegimeSplitMetrics,
    RetrievalLiftAudit,
    build_default_stage2d_unresolved_dimensions,
    classify_contrast_regime,
    compute_regime_split_metrics,
    compute_retrieval_lift_audit,
    evaluate_gate_gs2_v2,
    serialize_gate_gs2_v2_report,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage2.retrieval_v2 import DonorRetrievalFeatures
from read2iso.stage3.domains_idr import (
    GeneStructuralProfile,
    IsoformStructuralDelta,
    ProteinRegionAnnotation,
    compute_isoform_structural_delta,
)
from read2iso.stage3.eval_gs3 import (
    CausalChainAuditReport as CausalChainAudit,
)
from read2iso.stage3.eval_gs3 import (
    UnresolvedDimensionEntry as UnresolvedDimensionRow,
)
from read2iso.stage3.eval_gs3 import (
    run_goodarzi_causal_chain_audit,
)
from read2iso.stage3.feedback import (
    ReliabilityFeatures,
    ReliabilityHeadConfig,
    SelectivePredictionCurve,
    SelectiveReliabilityHead,
    compute_systema_pearson_delta_pert,
    evaluate_pava,
    pava_isotonic_regression,
    project_logits_to_simplex,
)
from read2iso.stage3.ppi_rewire import (
    RawPpiEdge,
    StringChannelHygieneConfig,
    StringChannelScores,
    build_gene_isoform_ppi_kernel,
    filter_leak_free_ppi_edges,
)

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))


def _softmax(logits: np.ndarray) -> np.ndarray:
    arr = np.asarray(logits, dtype=np.float64)
    shifted = arr - float(np.max(arr))
    exps = np.exp(shifted)
    return exps / float(np.sum(exps))


def _make_diagonal_likelihoods(
    probs: tuple[float, ...],
    *,
    gene_id: str,
    sample_id: str,
    n_reads: int = 80,
) -> ReadLikelihoods:
    p = np.asarray(probs, dtype=np.float64)
    p = p / float(np.sum(p))
    k_total = len(p)
    counts = np.maximum(1, np.round(p * n_reads).astype(np.int64))
    total = int(counts.sum())
    rows = np.arange(total, dtype=np.int64)
    cols = np.repeat(np.arange(k_total, dtype=np.int64), counts)
    mat = sparse.csr_matrix((np.ones(total, dtype=np.float64), (rows, cols)), shape=(total, k_total), dtype=np.float64)
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=mat)


def _make_sample(
    *,
    sample_id: str,
    gene_id: str,
    probs: tuple[float, ...],
    anchor_probs: tuple[float, ...],
    cohort_id: str = "encode_rbp_kd",
    cell_context: str = "K562",
    perturbation_id: str = "TARDBP",
    moa_family: str = "RBP_TDP43",
    platform: str = "ILLUMINA_SR",
    batch_id: str = "b0",
    is_control: bool = False,
    m_sites: int = 2,
    seed: int = 17,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(probs)
    lik = _make_diagonal_likelihoods(probs, gene_id=gene_id, sample_id=sample_id)
    ident = compute_design_identifiability(lik, gene_id=gene_id)

    raw_anchor = np.log(np.clip(np.asarray(anchor_probs, dtype=np.float64), 1e-8, 1.0))
    anchor_logits = (raw_anchor - float(np.mean(raw_anchor))).astype(np.float64)
    b_tilde = np.array(
        [[(-0.5 if ((k >> s) & 1) == 0 else 0.5) for s in range(m_sites)] for k in range(k_total)],
        dtype=np.float64,
    )
    active_pairs = tuple((i, j) for i in range(m_sites) for j in range(i + 1, m_sites))
    c0 = rng.normal(0.0, 0.4, size=(m_sites, 6)).astype(np.float64)
    c1 = rng.normal(0.0, 0.4, size=(m_sites, 6)).astype(np.float64)
    pair_dist = np.full((len(active_pairs),), 220.0, dtype=np.float64)
    iso_feat = rng.normal(0.0, 0.3, size=(k_total, 4)).astype(np.float64)
    iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    unk_feat = np.zeros((4,), dtype=np.float64)

    return GeneLayerBSample(
        sample_id=sample_id,
        cohort_id=cohort_id,
        cell_context=cell_context,
        perturbation_id="CTRL" if is_control else perturbation_id,
        moa_family="CTRL" if is_control else moa_family,
        platform=platform,  # type: ignore[arg-type]
        batch_id=batch_id,
        is_control=is_control,
        gene_id=gene_id,
        transcript_ids=tuple(f"{gene_id}_T{i}" for i in range(k_total)),
        has_unk=False,
        likelihoods=lik,
        identifiability=ident,
        identifiability_weight=1.0,
        anchor_logits=anchor_logits,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=c0,
        site_choice1_features=c1,
        pair_distances=pair_dist,
        isoform_features=iso_feat,
        unk_features=unk_feat,
        is_mode_b_expanded=False,
    )


def _make_pred_from_probs(
    sample: GeneLayerBSample,
    probs: tuple[float, ...] | np.ndarray,
    model_name: str,
    *,
    delta_j_val: float = 0.0,
) -> BaselinePrediction:
    p = np.asarray(probs, dtype=np.float64)
    p = p / float(np.sum(p))
    logits = np.log(np.clip(p, 1e-10, 1.0))
    logits = (logits - float(np.mean(logits))).astype(np.float64)
    return BaselinePrediction(
        sample_id=sample.sample_id,
        gene_id=sample.gene_id,
        model_name=model_name,
        biological_logits=logits,
        pi_biological=project_logits_to_simplex(logits),
        delta_h_tilde=np.zeros((sample.b_tilde.shape[1],), dtype=np.float64),
        delta_j=np.full((len(sample.active_pairs),), 0.0 if sample.is_control else delta_j_val, dtype=np.float64),
    )


def _make_donor(
    sample: GeneLayerBSample,
    *,
    kiso_mass: float,
    axis_c_mass: float,
    cg_mass: float,
) -> DonorRetrievalFeatures:
    k_total = len(sample.transcript_ids)
    z = np.zeros((k_total,), dtype=np.float64)
    return DonorRetrievalFeatures(
        sample_id=sample.sample_id,
        gene_id=sample.gene_id,
        delta_mu=z.copy(),
        delta_axis_c=z.copy(),
        delta_kiso_raw=z.copy(),
        delta_kiso_signed=z.copy(),
        delta_cg=z.copy(),
        axis_c_mass=0.0 if sample.is_control else axis_c_mass,
        kiso_mass=0.0 if sample.is_control else kiso_mass,
        cg_mass=0.0 if sample.is_control else cg_mass,
        mean_polarity_cos=0.0 if sample.is_control else 0.7,
    )


def _canonical_baseline_names() -> dict[str, str]:
    model_stub = IsoGemmaCisTrans(
        IsoGemmaCisTransConfig(
            trans=TransBackboneConfig(
                model_id="google/cellgemma-e4b",
                mode="compact_proxy",
                state_dim=6,
                pert_dim=6,
                hidden_dim=8,
                z_trans_dim=6,
                n_layers=1,
                lora=LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
                seed=7,
                allow_training_on_eval_only_outputs=False,
            ),
            cis=CisTrunkConfig(
                model_id="johahi/flashzoi-replicate-0",
                mode="compact_proxy",
                cis_in_dim=6,
                z_trans_dim=6,
                hidden_dim=8,
                n_layers=1,
                seed=7,
                allow_training_on_eval_only_outputs=False,
            ),
            nuisance=PlatformNuisanceConfig(n_platforms=2, n_batches=2, embed_dim=4),
            iso_in_dim=4,
            unk_in_dim=4,
        ),
        dtype=torch.float64,
    )
    return {
        "meanshift": MeanShiftBaseline().model_name,
        "rhaister": RhaisterBaseline().model_name,
        "marginal": MarginalOnlyAblation(model_stub).model_name,
        "helix": HelixStaticCisRBPBaseline().model_name,
        "flashzoi": FlashzoiStaticBaseline().model_name,
    }


def _build_split_guard(
    tmp_path: Path,
    *,
    clean_gene_ids: tuple[str, ...],
    test_sample_specs: tuple[tuple[str, str, str, bool], ...],
) -> Stage2SplitGuard:
    datasets = (
        DatasetRecord(
            cohort_id="encode_rbp_kd",
            title="ENCODE RBP KD",
            citation_id="encode2020",
            access_status="PUBLIC_VERIFIED",
            accessions=("ENCSR000M146E",),
            repository="ENCODE",
            platforms=("ILLUMINA_SR",),
            modalities=("short_read_rna",),
            organism="Homo sapiens",
            n_samples=len(test_sample_specs) + 3,
            n_perturbations=4,
            license_note="CC-BY-4.0",
            provenance_url="https://www.encodeproject.org/",
        ),
    )
    manifest_samples: list[PerturbationSample] = [
        PerturbationSample(
            sample_id="s_train_ctrl",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ILLUMINA_SR",
            chromosomes=("chr1",),
            gene_ids=clean_gene_ids,
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_train_ptbp1",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="PTBP1",
            moa_family="RBP_PTBP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1",),
            gene_ids=clean_gene_ids,
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="LOCKED_KD",
            moa_family="LOCKED_MOA",
            platform="ILLUMINA_SR",
            chromosomes=("chr8", "chr9", "chr18"),
            gene_ids=("ENSG00000800008", "ENSG00000800009", "ENSG00000800018"),
            is_control=False,
        ),
    ]
    for sid, ctx, pert, is_ctrl in test_sample_specs:
        if is_ctrl and ctx == "HepG2":
            continue
        manifest_samples.append(
            PerturbationSample(
                sample_id=sid,
                cohort_id="encode_rbp_kd",
                cell_context=ctx,
                perturbation_id=pert,
                moa_family="CTRL" if is_ctrl else "RBP_TDP43",
                platform="ILLUMINA_SR",
                chromosomes=("chr1",),
                gene_ids=clean_gene_ids,
                is_control=is_ctrl,
            )
        )

    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset(M02_REPORTING_GENES),
        heldout_cell_contexts=frozenset({"K562", "Schubert_iNeuron"}),
        heldout_perturbations=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1"}),
        heldout_moa_families=frozenset({"RBP_TDP43"}),
        val_fraction=0.2,
        seed=42,
        allow_training_on_eval_only_outputs=False,
    )
    assignments = build_split_assignments(manifest_samples, policy)
    digest = compute_manifest_sha256("1.0.0", datasets, manifest_samples, policy, assignments)
    manifest = IsoPerturbManifest(
        schema_version="1.0.0",
        created_utc="2026-12-05T00:00:00Z",
        datasets=datasets,
        samples=tuple(manifest_samples),
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
    )
    manifest_path = tmp_path / "m146_eval_manifest.json"
    save_manifest(manifest_path, manifest)

    gene_chroms = {gid: "chr1" for gid in clean_gene_ids}
    gene_chroms["ENSG00000800008"] = "chr8"
    gene_chroms["ENSG00000800009"] = "chr9"
    gene_chroms["ENSG00000800018"] = "chr18"
    return Stage2SplitGuard.from_manifest(manifest_path, gene_chromosomes=gene_chroms)


def _build_synthetic_stage2d_eval_bundle(
    tmp_path: Path,
    *,
    n_genes: int = 12,
) -> dict[str, object]:
    """Build a deterministic 3-regime evaluation fixture (Unseen_p, Zero_shot_c, Transport, plus Val)."""
    gene_ids = tuple(f"ENSG00000070{i:03d}" for i in range(n_genes))
    names = _canonical_baseline_names()
    primary_name = "IsoGemmaCisTransV2"
    zo1_name = "Zo1IsoOperator"

    ctrl_probs = (0.25, 0.25, 0.25, 0.25)

    def _build_regime_dataset(
        specs: tuple[tuple[str, str, str, bool, float], ...],
        seed_base: int,
    ) -> tuple[Stage2Dataset, dict[str, dict[tuple[str, str], BaselinePrediction]], dict[tuple[str, str], DonorRetrievalFeatures]]:
        samples: list[GeneLayerBSample] = []
        preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = {
            primary_name: {},
            zo1_name: {},
            names["meanshift"]: {},
            names["rhaister"]: {},
            names["marginal"]: {},
            names["helix"]: {},
            names["flashzoi"]: {},
        }
        donors: dict[tuple[str, str], DonorRetrievalFeatures] = {}

        for s_idx, (sid, ctx, pert, is_ctrl, sign) in enumerate(specs):
            for g_idx, gid in enumerate(gene_ids):
                # Perturbation- and gene-specific Delta J coordination pattern so Systema & Delta J are non-degenerate
                j_true = 0.0 if is_ctrl else sign * (2.0 + 0.18 * (g_idx + 1)) * (1.0 + 0.25 * (s_idx % 2))
                h0 = 0.0 if is_ctrl else sign * (0.35 + 0.04 * (g_idx % 5)) * (1.0 if s_idx % 2 == 0 else -0.8)
                true_logits = np.array(
                    [
                        -0.5 * h0 + 0.25 * j_true,
                        0.5 * h0 - 0.25 * j_true,
                        -0.5 * h0 - 0.25 * j_true,
                        0.5 * h0 + 0.25 * j_true,
                    ],
                    dtype=np.float64,
                )
                true_p = tuple(float(x) for x in _softmax(true_logits))
                sample = _make_sample(
                    sample_id=sid,
                    gene_id=gid,
                    probs=ctrl_probs if is_ctrl else true_p,
                    anchor_probs=ctrl_probs,
                    cell_context=ctx,
                    perturbation_id=pert,
                    is_control=is_ctrl,
                    seed=seed_base + s_idx * 100 + g_idx,
                )
                samples.append(sample)
                key = (sid, gid)

                if is_ctrl:
                    for m_name in preds:
                        preds[m_name][key] = _make_pred_from_probs(sample, ctrl_probs, m_name, delta_j_val=0.0)
                    donors[key] = _make_donor(sample, kiso_mass=0.0, axis_c_mass=0.0, cg_mass=0.0)
                else:
                    p_true_arr = np.asarray(true_p, dtype=np.float64)
                    p_ctrl_arr = np.asarray(ctrl_probs, dtype=np.float64)
                    # Primary is very close to true shift; Zo1 is moderate; baselines are weak/near-control
                    p_primary = 0.94 * p_true_arr + 0.06 * p_ctrl_arr
                    p_zo1 = 0.62 * p_true_arr + 0.38 * p_ctrl_arr
                    p_weak = 0.10 * p_true_arr + 0.90 * p_ctrl_arr
                    # Marginal ablation predicts J=0 (only marginal h0 shift)
                    marg_logits = np.array([-0.5 * h0, 0.5 * h0, -0.5 * h0, 0.5 * h0], dtype=np.float64)
                    p_marg = _softmax(marg_logits)

                    preds[primary_name][key] = _make_pred_from_probs(sample, p_primary, primary_name, delta_j_val=0.95 * j_true)
                    preds[zo1_name][key] = _make_pred_from_probs(sample, p_zo1, zo1_name, delta_j_val=0.5 * j_true)
                    preds[names["meanshift"]][key] = _make_pred_from_probs(sample, p_weak, names["meanshift"], delta_j_val=0.0)
                    preds[names["rhaister"]][key] = _make_pred_from_probs(sample, p_weak, names["rhaister"], delta_j_val=0.0)
                    preds[names["marginal"]][key] = _make_pred_from_probs(sample, p_marg, names["marginal"], delta_j_val=0.0)
                    preds[names["helix"]][key] = _make_pred_from_probs(sample, p_weak, names["helix"], delta_j_val=0.0)
                    preds[names["flashzoi"]][key] = _make_pred_from_probs(sample, p_weak, names["flashzoi"], delta_j_val=0.0)
                    donors[key] = _make_donor(
                        sample,
                        kiso_mass=1.8 if g_idx % 2 == 0 else 0.3,
                        axis_c_mass=0.9 if ctx == "K562" else 0.2,
                        cg_mass=1.1,
                    )

        ds = Stage2Dataset(samples, build_within_platform_contrasts(samples))
        return ds, preds, donors

    # Canonical disjoint test dataset spans Unseen_p (HepG2 + TARDBP/SF3B4) and Zero_shot_c (K562 + SRRM4/FMR1)
    test_specs = (
        ("s_te_hepg2_ctrl", "HepG2", "CTRL", True, 0.0),
        ("s_te_hepg2_tardbp", "HepG2", "TARDBP", False, 1.0),
        ("s_te_hepg2_sf3b4", "HepG2", "SF3B4", False, -1.0),
        ("s_te_k562_ctrl", "K562", "CTRL", True, 0.0),
        ("s_te_k562_srrm4", "K562", "SRRM4", False, 1.0),
        ("s_te_k562_fmr1", "K562", "FMR1", False, -1.0),
    )
    test_ds, test_preds, test_donors = _build_regime_dataset(test_specs, seed_base=1000)

    # Separate K562 Transport dataset (unseen K562 cell line, seen train RBPs PTBP1 & RBFOX2)
    transport_specs = (
        ("s_trp_k562_ctrl", "K562", "CTRL", True, 0.0),
        ("s_trp_k562_ptbp1", "K562", "PTBP1", False, 1.0),
        ("s_trp_k562_rbfox2", "K562", "RBFOX2", False, -1.0),
    )
    transport_ds, transport_preds, _ = _build_regime_dataset(transport_specs, seed_base=3000)

    # Separate val dataset for 5-fold cross-fit PAVA reliability head
    val_specs = (
        ("s_va_hepg2_ctrl", "HepG2", "CTRL", True, 0.0),
        ("s_va_hepg2_pcbp2", "HepG2", "PCBP2", False, 1.0),
        ("s_va_hepg2_qki", "HepG2", "QKI", False, -1.0),
    )
    val_ds, val_preds, val_donors = _build_regime_dataset(val_specs, seed_base=5000)

    guard = _build_split_guard(
        tmp_path,
        clean_gene_ids=gene_ids,
        test_sample_specs=tuple((sid, ctx, pert, is_ctrl) for sid, ctx, pert, is_ctrl, _ in test_specs),
    )
    ckpt_path = tmp_path / "best_stage2d.pt"
    ckpt_bytes = b"synthetic-stage2d-checkpoint-bytes"
    ckpt_path.write_bytes(ckpt_bytes)
    ckpt_sha = hashlib.sha256(ckpt_bytes).hexdigest()

    return {
        "gene_ids": gene_ids,
        "names": names,
        "primary_name": primary_name,
        "zo1_name": zo1_name,
        "test_dataset": test_ds,
        "test_preds": test_preds,
        "test_donors": test_donors,
        "transport_dataset": transport_ds,
        "transport_preds": transport_preds,
        "val_dataset": val_ds,
        "val_preds": val_preds,
        "val_donors": val_donors,
        "split_guard": guard,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": ckpt_sha,
        "train_contexts": frozenset({"HepG2"}),
        "train_perturbations": frozenset({"PTBP1", "RBFOX2"}),
    }


def _build_goodarzi_causal_audit(*, invert_predictions: bool = False) -> CausalChainAudit:
    gene_ids = tuple(f"ENSG0000050{i:04d}" for i in range(6))
    raw_edges = [
        RawPpiEdge(
            gene_ids[i],
            gene_ids[(i + 1) % len(gene_ids)],
            "string_v12_exp_db",
            StringChannelScores(experimental=0.85, database=0.55),
        )
        for i in range(len(gene_ids))
    ]
    edges, hygiene_audit = filter_leak_free_ppi_edges(
        raw_edges,
        config=StringChannelHygieneConfig(min_confidence=0.7, top_m_neighbors=32),
    )

    survival_by_gene: dict[str, dict[str, float]] = {}
    deltas_by_gene: dict[str, dict[str, IsoformStructuralDelta]] = {}
    tx_order: dict[str, tuple[str, ...]] = {}
    for idx, gid in enumerate(gene_ids):
        profile = GeneStructuralProfile(
            gene_id=gid,
            gene_symbol=f"SYM{idx}",
            uniprot_accession=f"Q200{idx:02d}",
            canonical_aa_length=400,
            regions=(
                ProteinRegionAnnotation(f"{gid}_DOM", "RRM", "rigid_domain", "interpro", 51, 150, mean_plddt=91.0, is_interface_core=True),
                ProteinRegionAnnotation(f"{gid}_IDR", "IDR", "idr", "uniprot", 251, 350, mean_plddt=44.0, is_interface_core=False),
            ),
            hpa_compartments=("nuclear",),
            is_membrane_protein=False,
            mean_afdb_plddt=76.0,
        )
        t0, t1, t2 = f"{gid}_T0", f"{gid}_T1", f"{gid}_T2"
        tx_order[gid] = (t0, t1, t2)
        survival_by_gene[gid] = {t0: 0.94, t1: 0.55, t2: 0.10}
        deltas_by_gene[gid] = {
            t0: compute_isoform_structural_delta(profile, t0, [(1, 400)], is_ptc_nmd=False, survival_prob=0.94),
            t1: compute_isoform_structural_delta(profile, t1, [(1, 50), (151, 400)], is_ptc_nmd=False, survival_prob=0.55),
            t2: compute_isoform_structural_delta(profile, t2, [(1, 100)], is_ptc_nmd=True, survival_prob=0.10),
        }

    ppi_kernel = build_gene_isoform_ppi_kernel(
        gene_ids=gene_ids,
        leak_free_edges=edges,
        isoform_survival_by_gene=survival_by_gene,
        structural_deltas_by_gene=deltas_by_gene,
        transcript_order_by_gene=tx_order,
        hygiene_audit=hygiene_audit,
    )

    samples: list[GeneLayerBSample] = []
    preds: dict[tuple[str, str], BaselinePrediction] = {}
    for gid in gene_ids:
        ctrl_p = (0.70, 0.20, 0.10)
        true_p = (0.20, 0.65, 0.15)
        pred_p = (0.90, 0.05, 0.05) if invert_predictions else (0.22, 0.63, 0.15)

        cs = _make_sample(
            sample_id="s_cc_ctrl",
            gene_id=gid,
            probs=ctrl_p,
            anchor_probs=ctrl_p,
            cell_context="K562",
            perturbation_id="CTRL",
            is_control=True,
            m_sites=2,
        )
        ts = _make_sample(
            sample_id="s_cc_kd",
            gene_id=gid,
            probs=true_p,
            anchor_probs=ctrl_p,
            cell_context="K562",
            perturbation_id="TARDBP",
            is_control=False,
            m_sites=2,
        )
        samples.extend([cs, ts])
        preds[(cs.sample_id, gid)] = _make_pred_from_probs(cs, ctrl_p, "IsoGemmaCisTransV2")
        preds[(ts.sample_id, gid)] = _make_pred_from_probs(ts, pred_p, "IsoGemmaCisTransV2")

    ds = Stage2Dataset(samples, build_within_platform_contrasts(samples))
    return run_goodarzi_causal_chain_audit(
        dataset=ds,
        predictions=preds,
        ppi_kernel=ppi_kernel,
        structural_deltas_by_gene=deltas_by_gene,
    )


# ---------------------------------------------------------------------------
# 1. Constants, 3-Regime Classifier & Systema Pearson Delta_pert
# ---------------------------------------------------------------------------


def test_eval_gs2_v2_constants_and_3_regime_classification() -> None:
    assert isinstance(GATE_GS2_V2_SCHEMA_VERSION, int)
    assert GATE_GS2_V2_SCHEMA_VERSION >= 1

    train_ctx = frozenset({"HepG2"})
    train_pert = frozenset({"PTBP1", "RBFOX2"})

    assert (
        classify_contrast_regime(
            cell_context="K562",
            perturbation_id="PTBP1",
            train_contexts=train_ctx,
            train_perturbations=train_pert,
        )
        == "Transport"
    )
    assert (
        classify_contrast_regime(
            cell_context="HepG2",
            perturbation_id="TARDBP",
            train_contexts=train_ctx,
            train_perturbations=train_pert,
        )
        == "Unseen_p"
    )
    assert (
        classify_contrast_regime(
            cell_context="K562",
            perturbation_id="SRRM4",
            train_contexts=train_ctx,
            train_perturbations=train_pert,
        )
        == "Zero_shot_c"
    )
    assert (
        classify_contrast_regime(
            cell_context="Schubert_iNeuron",
            perturbation_id="FMR1",
            train_contexts=train_ctx,
            train_perturbations=train_pert,
        )
        == "Zero_shot_c"
    )


def test_3_regime_metrics_and_systema_perturbed_mean_zero_identity(tmp_path: Path) -> None:
    bundle = _build_synthetic_stage2d_eval_bundle(tmp_path, n_genes=10)
    names = bundle["names"]
    primary_name = str(bundle["primary_name"])
    zo1_name = str(bundle["zo1_name"])
    test_ds: Stage2Dataset = bundle["test_dataset"]  # type: ignore[assignment]
    test_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["test_preds"]  # type: ignore[assignment]
    transport_ds: Stage2Dataset = bundle["transport_dataset"]  # type: ignore[assignment]
    transport_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["transport_preds"]  # type: ignore[assignment]

    metrics = compute_regime_split_metrics(
        test_ds,
        primary_predictions=test_preds[primary_name],
        meanshift_predictions=test_preds[names["meanshift"]],
        rhaister_predictions=test_preds[names["rhaister"]],
        zo1_predictions=test_preds[zo1_name],
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        transport_dataset=transport_ds,
        transport_primary_predictions=transport_preds[primary_name],
        transport_meanshift_predictions=transport_preds[names["meanshift"]],
        transport_rhaister_predictions=transport_preds[names["rhaister"]],
        transport_zo1_predictions=transport_preds[zo1_name],
    )

    assert set(metrics.keys()) == {"Transport", "Unseen_p", "Zero_shot_c"}
    for regime, row in metrics.items():
        assert isinstance(row, RegimeSplitMetrics)
        assert row.regime == regime
        assert row.n_contrasts > 0
        assert row.n_genes == 10
        assert row.n_perturbations == 2
        assert row.mean_jsd < row.meanshift_jsd
        assert row.mean_jsd < row.rhaister_jsd
        assert row.normalized_recovery_vs_meanshift > 0.0
        assert row.normalized_recovery_vs_rhaister > 0.0
        assert row.zo1_jsd is not None and row.mean_jsd < row.zo1_jsd
        assert row.zo1_systema_pearson is not None
        assert row.systema_pearson_delta_pert > 0.5
        # Exact Systema invariant: Perturbed Mean predictor has identically 0.0000 Pearson Delta_pert
        assert row.perturbed_mean_systema_pearson == pytest.approx(0.0, abs=1e-12)

    # Direct check of Systema Perturbed Mean == 0.0000 identity
    ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
    obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pert_map: dict[tuple[str, str], str] = {}
    by_gene_deltas: dict[str, list[np.ndarray]] = {}
    for pair in test_ds.contrast_pairs:
        key = (pair.treated.sample_id, pair.gene_id)
        c_pi = project_logits_to_simplex(pair.control.anchor_logits)
        counts = np.asarray(pair.treated.likelihoods.a.sum(axis=0)).ravel().astype(np.float64)
        o_pi = counts / float(np.sum(counts))
        ctrl_pi_map[key] = c_pi
        obs_pi_map[key] = o_pi
        pert_map[key] = pair.treated.perturbation_id
        by_gene_deltas.setdefault(pair.gene_id, []).append(o_pi - c_pi)

    mu_by_gene = {gid: np.mean(np.vstack(deltas), axis=0) for gid, deltas in by_gene_deltas.items()}
    perturbed_mean_pred = {key: ctrl_pi_map[key] + mu_by_gene[key[1]] for key in obs_pi_map}
    assert compute_systema_pearson_delta_pert(perturbed_mean_pred, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map) == pytest.approx(0.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 2. Zo1IsoOperator Residual Lift Bootstrap CI
# ---------------------------------------------------------------------------


def test_compute_retrieval_lift_audit_pass_fail_and_determinism(tmp_path: Path) -> None:
    bundle = _build_synthetic_stage2d_eval_bundle(tmp_path, n_genes=12)
    test_ds: Stage2Dataset = bundle["test_dataset"]  # type: ignore[assignment]
    test_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["test_preds"]  # type: ignore[assignment]
    primary_name = str(bundle["primary_name"])
    zo1_name = str(bundle["zo1_name"])

    # Case A: Genuine residual lift over pure Zo1IsoOperator -> PASS
    lift_pass = compute_retrieval_lift_audit(
        test_ds,
        primary_predictions=test_preds[primary_name],
        zo1_predictions=test_preds[zo1_name],
        primary_model_name=primary_name,
        zo1_model_name=zo1_name,
        n_bootstrap=300,
        seed=42,
    )
    assert isinstance(lift_pass, RetrievalLiftAudit)
    assert lift_pass.primary_model_name == primary_name
    assert lift_pass.zo1_model_name == zo1_name
    assert lift_pass.n_genes == 12
    assert lift_pass.primary_contrast_jsd < lift_pass.zo1_contrast_jsd
    assert lift_pass.jsd_lift_over_zo1 > 0.0
    assert lift_pass.systema_lift_over_zo1 >= 0.0
    assert lift_pass.paired_jsd_ci.ci_strictly_positive is True
    assert lift_pass.status == "PASS"

    # Deterministic given seed
    lift_repeat = compute_retrieval_lift_audit(
        test_ds,
        primary_predictions=test_preds[primary_name],
        zo1_predictions=test_preds[zo1_name],
        primary_model_name=primary_name,
        zo1_model_name=zo1_name,
        n_bootstrap=300,
        seed=42,
    )
    assert lift_repeat == lift_pass

    # Case B: No residual lift (primary == Zo1) -> FAIL
    lift_tie = compute_retrieval_lift_audit(
        test_ds,
        primary_predictions=test_preds[zo1_name],
        zo1_predictions=test_preds[zo1_name],
        primary_model_name=primary_name,
        zo1_model_name=zo1_name,
        n_bootstrap=300,
        seed=42,
    )
    assert lift_tie.jsd_lift_over_zo1 == pytest.approx(0.0, abs=1e-12)
    assert lift_tie.paired_jsd_ci.ci_strictly_positive is False
    assert lift_tie.status == "FAIL"


# ---------------------------------------------------------------------------
# 3. 5-Fold Cross-Fit PAVA Selective-Prediction Reliability Curves
# ---------------------------------------------------------------------------


def test_5fold_crossfit_pava_selective_prediction_curve() -> None:
    # Monotone PAVA knots check
    x = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float64)
    y = np.array([0.1, 0.4, 0.2, 0.7, 0.6, 0.95], dtype=np.float64)
    xk, yk = pava_isotonic_regression(x, y)
    assert np.all(np.diff(yk) >= -1e-12)
    y_eval = evaluate_pava(np.array([-0.5, 0.3, 1.5], dtype=np.float64), xk, yk)
    assert y_eval[0] <= y_eval[1] <= y_eval[2]

    # 5-fold cross-fit SelectiveReliabilityHead separates low-error high-support points from high-error orphans
    rng = np.random.default_rng(123)
    val_feats: list[ReliabilityFeatures] = []
    val_errs: list[float] = []
    for i in range(40):
        high_support = i < 20
        val_feats.append(
            ReliabilityFeatures(
                sample_id=f"s_val_{i % 5}",
                gene_id=f"ENSG_V_{i:03d}",
                perturbation_id=f"PERT_{i % 5}",
                pred_residual_norm=float(1.6 + rng.normal(0.0, 0.15) if high_support else 0.15 + abs(rng.normal(0.0, 0.05))),
                axis_p_kernel_mass=float(2.2 if high_support else 0.0),
                axis_c_kernel_mass=float(0.8 if high_support else 0.0),
                is_donor_free=not high_support,
            )
        )
        val_errs.append(float(0.015 + abs(rng.normal(0.0, 0.004)) if high_support else 0.18 + abs(rng.normal(0.0, 0.02))))

    head = SelectiveReliabilityHead(ReliabilityHeadConfig(n_folds=5, ridge_alpha=1.0, abstention_floor=0.45, seed=7))
    head.fit(val_feats, val_errs, group_ids=[f.perturbation_id for f in val_feats])
    assert head.is_fitted is True

    preds = head.predict(val_feats)
    base_errs = [0.22 for _ in val_errs]
    curve = head.evaluate_curve(preds, val_errs, base_errs, model_name="IsoGemmaCisTransV2")
    assert isinstance(curve, SelectivePredictionCurve)
    assert curve.n_points == 40
    assert curve.auroc_top_half > 0.75
    assert curve.spearman_rho > 0.5
    assert curve.retained_mean_error <= curve.abstained_mean_error
    assert curve.top50_recovery >= curve.full_coverage_recovery


# ---------------------------------------------------------------------------
# 4. Unresolved Dimensions Table (D045)
# ---------------------------------------------------------------------------


def test_build_default_stage2d_unresolved_dimensions_transitions() -> None:
    dims_healthy = build_default_stage2d_unresolved_dimensions(
        identifiable_gene_count=260,
        transport_n_contrasts=180,
        long_read_n_contrasts=90,
        selective_auroc=0.81,
    )
    dims_degraded = build_default_stage2d_unresolved_dimensions(
        identifiable_gene_count=48,
        transport_n_contrasts=0,
        long_read_n_contrasts=0,
        selective_auroc=None,
    )

    assert len(dims_healthy) >= 3
    assert len(dims_degraded) == len(dims_healthy)
    for row in (*dims_healthy, *dims_degraded):
        assert isinstance(row, UnresolvedDimensionRow)
        assert row.dimension and row.measured_metric and row.value and row.mitigation_milestone
        assert row.status in {"RESOLVED", "PARTIAL", "UNRESOLVED"}

    assert sum(r.status == "RESOLVED" for r in dims_healthy) > sum(r.status == "RESOLVED" for r in dims_degraded)


# ---------------------------------------------------------------------------
# 5. Full Single-Touch evaluate_gate_gs2_v2: 4/4 Sub-Gates, Power Gate, Receipts, Isolation, Goodarzi & JSON
# ---------------------------------------------------------------------------


def test_evaluate_gate_gs2_v2_pass_power_gate_fail_goodarzi_and_json_serialization(tmp_path: Path) -> None:
    bundle = _build_synthetic_stage2d_eval_bundle(tmp_path, n_genes=12)
    names = bundle["names"]
    primary_name = str(bundle["primary_name"])
    zo1_name = str(bundle["zo1_name"])
    test_ds: Stage2Dataset = bundle["test_dataset"]  # type: ignore[assignment]
    test_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["test_preds"]  # type: ignore[assignment]
    test_donors: dict[tuple[str, str], DonorRetrievalFeatures] = bundle["test_donors"]  # type: ignore[assignment]
    transport_ds: Stage2Dataset = bundle["transport_dataset"]  # type: ignore[assignment]
    transport_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["transport_preds"]  # type: ignore[assignment]
    val_ds: Stage2Dataset = bundle["val_dataset"]  # type: ignore[assignment]
    val_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["val_preds"]  # type: ignore[assignment]
    val_donors: dict[tuple[str, str], DonorRetrievalFeatures] = bundle["val_donors"]  # type: ignore[assignment]
    guard: Stage2SplitGuard = bundle["split_guard"]  # type: ignore[assignment]
    ckpt_path: Path = bundle["checkpoint_path"]  # type: ignore[assignment]
    ckpt_sha = str(bundle["checkpoint_sha256"])

    goodarzi_pass = _build_goodarzi_causal_audit(invert_predictions=False)
    goodarzi_fail = _build_goodarzi_causal_audit(invert_predictions=True)
    assert goodarzi_pass.status == "PASS"
    assert goodarzi_fail.status == "FAIL"

    ag_rec = AlphaGenomeEvalRecord(
        locus_id="UNC13A_cryptic",
        gene_symbol="UNC13A",
        source="alphagenome_atlas_avi",
        variant_key="chr19:17642430:C>G",
        tissue_ontology="UBERON:0000955",
        splice_score=None,
        avi_score=0.91,
        rna_log2fc=-1.1,
        status="OK",
        retrieved_utc="2026-12-05T00:00:00Z",
        provenance_note="eval-only",
    )
    locus = CrypticExonLocusSpec(
        locus_id="UNC13A_cryptic",
        gene_symbol="UNC13A",
        gene_id="ENSG00000130477",
        perturbation_id="TARDBP",
        chrom="chr19",
        pos_1based=17642430,
        ref="C",
        alt="G",
        window_start_1based=17640000,
        window_end_1based=17645000,
        expected_direction="cryptic_activation",
        tissue_ontology="UBERON:0000955",
        is_d037_confirmation_chrom=False,
    )

    # Case A: Honest 4/4 PASS when identifiable_gene_count (12) >= min_identifiable_genes (12)
    report_pass = evaluate_gate_gs2_v2(
        test_dataset=test_ds,
        predictions_by_model=test_preds,
        primary_model_name=primary_name,
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        split_name="test",
        zo1_model_name=zo1_name,
        donors_by_key=test_donors,
        val_dataset=val_ds,
        val_primary_predictions=val_preds[primary_name],
        val_donors_by_key=val_donors,
        transport_dataset=transport_ds,
        transport_predictions_by_model=transport_preds,
        alphagenome_records=(ag_rec,),
        cryptic_exon_loci=(locus,),
        causal_chain_audit=goodarzi_pass,
        min_identifiable_genes=12,
        n_bootstrap=250,
        seed=42,
    )

    assert isinstance(report_pass, GateGS2V2Report)
    assert report_pass.schema_version == GATE_GS2_V2_SCHEMA_VERSION
    assert report_pass.overall_status == "PASS"
    assert report_pass.identifiable_gene_count == 12
    assert report_pass.min_identifiable_genes_required == 12
    assert report_pass.identifiable_power_status == "PASS"
    assert report_pass.transport_included is True
    assert report_pass.include_nuisance_at_eval is False
    assert len(report_pass.report_sha256) == 64

    # All 4 required canonical Gate G-S2 sub-gates PASS
    canon = report_pass.canonical_gs2_report
    assert canon.overall_status == "PASS"
    for sg in ("beat_meanshift_ci", "beat_rhaister_ci", "beat_marginal_delta_j_ci", "beat_static_baselines_ci"):
        assert canon.subgate_statuses[sg] == "PASS"

    # SingleTouchTestReceipt cryptographic invariants
    receipt = canon.test_receipt
    assert isinstance(receipt, SingleTouchTestReceipt)
    assert receipt.confirmation_locked_touched is False
    assert receipt.checkpoint_sha256 == ckpt_sha
    assert receipt.manifest_sha256 == guard.manifest.manifest_sha256
    assert receipt.test_gene_count == 12
    assert len(receipt.receipt_sha256) == 64

    # 3-regime breakdown, Zo1 residual lift, 5-fold PAVA curve, Goodarzi audit, unresolved_dimensions
    assert set(report_pass.regime_metrics.keys()) == {"Transport", "Unseen_p", "Zero_shot_c"}
    for r_metrics in report_pass.regime_metrics.values():
        assert r_metrics.perturbed_mean_systema_pearson == pytest.approx(0.0, abs=1e-12)
    assert report_pass.retrieval_lift_audit is not None
    assert report_pass.retrieval_lift_audit.status == "PASS"
    assert report_pass.selective_prediction is not None
    assert isinstance(report_pass.selective_prediction, SelectivePredictionCurve)
    assert report_pass.selective_prediction.n_points > 0
    assert report_pass.causal_chain_audit == goodarzi_pass
    assert len(report_pass.unresolved_dimensions) >= 3

    # Deterministic JSON serialization with zero NaN/Inf
    serialized = serialize_gate_gs2_v2_report(report_pass)
    assert isinstance(serialized, dict)
    raw_json = json.dumps(serialized, allow_nan=False, sort_keys=True)
    reloaded = json.loads(raw_json)
    assert reloaded["overall_status"] == "PASS"
    assert reloaded["include_nuisance_at_eval"] is False
    assert reloaded["report_sha256"] == report_pass.report_sha256

    # Receipt & report SHA-256 cryptographically bind to checkpoint_sha256
    alt_sha = ("0" if ckpt_sha[0] != "0" else "1") + ckpt_sha[1:]
    report_alt_ckpt = evaluate_gate_gs2_v2(
        test_dataset=test_ds,
        predictions_by_model=test_preds,
        primary_model_name=primary_name,
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=alt_sha,
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        split_name="test",
        min_identifiable_genes=12,
        n_bootstrap=250,
        seed=42,
    )
    assert report_alt_ckpt.canonical_gs2_report.test_receipt.receipt_sha256 != receipt.receipt_sha256
    assert report_alt_ckpt.report_sha256 != report_pass.report_sha256
    assert report_alt_ckpt.retrieval_lift_audit is None
    assert report_alt_ckpt.transport_included is False

    # Case B: Power-gate enforcement -> default min_identifiable_genes (200) MUST FAIL when only 12 genes exist,
    # even though canonical Gate G-S2 passed 4/4 sub-gates!
    report_underpowered = evaluate_gate_gs2_v2(
        test_dataset=test_ds,
        predictions_by_model=test_preds,
        primary_model_name=primary_name,
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        split_name="test",
        n_bootstrap=250,
        seed=42,
    )
    assert report_underpowered.min_identifiable_genes_required == 200
    assert report_underpowered.identifiable_gene_count == 12
    assert report_underpowered.canonical_gs2_report.overall_status == "PASS"
    assert report_underpowered.identifiable_power_status == "FAIL"
    assert report_underpowered.overall_status == "FAIL"

    # Case B2: Unidentifiable rank-deficient genes (identifiability_weight == 0.0, nullspace_dim > 0)
    # MUST be excluded from identifiable_gene_count even when total gene count exceeds min_identifiable_genes!
    unident_samples: list[GeneLayerBSample] = []
    unident_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = {m: dict(pmap) for m, pmap in test_preds.items()}
    ambig_rows = np.vstack(
        [
            np.tile(np.array([[0.5, 0.5, 0.0, 0.0]], dtype=np.float64), (30, 1)),
            np.tile(np.array([[0.0, 0.0, 0.5, 0.5]], dtype=np.float64), (30, 1)),
        ]
    )
    for u_idx in range(4):
        u_gid = f"ENSG00000079{u_idx:03d}"
        for sid, ctx, pert, is_ctrl in (
            ("s_te_k562_ctrl", "K562", "CTRL", True),
            ("s_te_k562_srrm4", "K562", "SRRM4", False),
        ):
            lik_ambig = ReadLikelihoods(
                gene_id=u_gid,
                sample_id=sid,
                time=0.0,
                replicate=0,
                a=sparse.csr_matrix(ambig_rows),
            )
            ident_ambig = compute_design_identifiability(lik_ambig, gene_id=u_gid)
            assert ident_ambig.nullspace_dim >= 1
            base_u = _make_sample(
                sample_id=sid,
                gene_id=u_gid,
                probs=(0.25, 0.25, 0.25, 0.25),
                anchor_probs=(0.25, 0.25, 0.25, 0.25),
                cell_context=ctx,
                perturbation_id=pert,
                is_control=is_ctrl,
                platform="ONT_CDNA",
                seed=900 + u_idx,
            )
            u_sample = GeneLayerBSample(
                sample_id=base_u.sample_id,
                cohort_id=base_u.cohort_id,
                cell_context=base_u.cell_context,
                perturbation_id=base_u.perturbation_id,
                moa_family=base_u.moa_family,
                platform=base_u.platform,
                batch_id=base_u.batch_id,
                is_control=base_u.is_control,
                gene_id=base_u.gene_id,
                transcript_ids=base_u.transcript_ids,
                has_unk=base_u.has_unk,
                likelihoods=lik_ambig,
                identifiability=ident_ambig,
                identifiability_weight=0.0,
                anchor_logits=base_u.anchor_logits,
                b_tilde=base_u.b_tilde,
                active_pairs=base_u.active_pairs,
                site_choice0_features=base_u.site_choice0_features,
                site_choice1_features=base_u.site_choice1_features,
                pair_distances=base_u.pair_distances,
                isoform_features=base_u.isoform_features,
                unk_features=base_u.unk_features,
                is_mode_b_expanded=base_u.is_mode_b_expanded,
            )
            unident_samples.append(u_sample)
            for m_name, pmap in unident_preds.items():
                pmap[(sid, u_gid)] = _make_pred_from_probs(u_sample, (0.25, 0.25, 0.25, 0.25), m_name)

    all_mixed_samples = [*test_ds.samples, *unident_samples]
    ds_mixed_ident = Stage2Dataset(all_mixed_samples, build_within_platform_contrasts(all_mixed_samples))
    assert len(ds_mixed_ident.gene_ids()) == 16  # 12 identifiable + 4 unidentifiable
    report_mixed_power = evaluate_gate_gs2_v2(
        test_dataset=ds_mixed_ident,
        predictions_by_model=unident_preds,
        primary_model_name=primary_name,
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        split_name="test",
        min_identifiable_genes=14,
        n_bootstrap=250,
        seed=42,
    )
    assert report_mixed_power.identifiable_gene_count == 12
    assert report_mixed_power.identifiable_power_status == "FAIL"
    assert report_mixed_power.overall_status == "FAIL"

    # Case C: Honest FAIL when primary fails canonical sub-gates (e.g., matches MeanShift), even with power met
    preds_fail = dict(test_preds)
    preds_fail[primary_name] = test_preds[names["meanshift"]]
    report_fail_subgate = evaluate_gate_gs2_v2(
        test_dataset=test_ds,
        predictions_by_model=preds_fail,
        primary_model_name=primary_name,
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        split_name="test",
        causal_chain_audit=goodarzi_fail,
        min_identifiable_genes=12,
        n_bootstrap=250,
        seed=42,
    )
    assert report_fail_subgate.identifiable_power_status == "PASS"
    assert report_fail_subgate.canonical_gs2_report.overall_status == "FAIL"
    assert report_fail_subgate.overall_status == "FAIL"
    assert report_fail_subgate.causal_chain_audit is not None
    assert report_fail_subgate.causal_chain_audit.status == "FAIL"

    # Case D: Honest FAIL when Delta J sub-gate fails (primary has delta_j == 0 matching MarginalOnlyAblation)
    preds_no_dj = dict(test_preds)
    preds_no_dj[primary_name] = test_preds[names["marginal"]]
    report_fail_dj = evaluate_gate_gs2_v2(
        test_dataset=test_ds,
        predictions_by_model=preds_no_dj,
        primary_model_name=primary_name,
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
        train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
        split_name="test",
        min_identifiable_genes=12,
        n_bootstrap=250,
        seed=42,
    )
    assert report_fail_dj.canonical_gs2_report.subgate_statuses["beat_marginal_delta_j_ci"] != "PASS"
    assert report_fail_dj.overall_status != "PASS"


# ---------------------------------------------------------------------------
# 6. Strict D037 Refusal Guards (confirmation_locked, train split, eval-only AlphaGenome)
# ---------------------------------------------------------------------------


def test_evaluate_gate_gs2_v2_refuses_confirmation_locked_train_and_eval_only_leaks(tmp_path: Path) -> None:
    bundle = _build_synthetic_stage2d_eval_bundle(tmp_path, n_genes=6)
    primary_name = str(bundle["primary_name"])
    test_ds: Stage2Dataset = bundle["test_dataset"]  # type: ignore[assignment]
    test_preds: dict[str, dict[tuple[str, str], BaselinePrediction]] = bundle["test_preds"]  # type: ignore[assignment]
    guard: Stage2SplitGuard = bundle["split_guard"]  # type: ignore[assignment]
    ckpt_path: Path = bundle["checkpoint_path"]  # type: ignore[assignment]
    ckpt_sha = str(bundle["checkpoint_sha256"])
    gene_ids: tuple[str, ...] = bundle["gene_ids"]  # type: ignore[assignment]

    def _preds_with_extra(
        base: dict[str, dict[tuple[str, str], BaselinePrediction]],
        extra_samples: tuple[GeneLayerBSample, ...],
    ) -> dict[str, dict[tuple[str, str], BaselinePrediction]]:
        copied = {m: dict(pmap) for m, pmap in base.items()}
        for sample in extra_samples:
            for m_name, pmap in copied.items():
                pmap[(sample.sample_id, sample.gene_id)] = _make_pred_from_probs(sample, (0.25, 0.25, 0.25, 0.25), m_name)
        return copied

    leak_err_pattern = r"(?i)(d037|confirmation|locked|split|role|chrom|leak|train|forbidden)"

    # 1. Refuses train and confirmation_locked split names
    for forbidden_split in ("train", "confirmation_locked"):
        with pytest.raises(ValueError, match=leak_err_pattern):
            evaluate_gate_gs2_v2(
                test_dataset=test_ds,
                predictions_by_model=test_preds,
                primary_model_name=primary_name,
                split_guard=guard,
                checkpoint_path=ckpt_path,
                checkpoint_sha256=ckpt_sha,
                train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
                train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
                split_name=forbidden_split,
                min_identifiable_genes=6,
            )

    # 2. Refuses confirmation_locked sample injected into test_dataset.samples (with valid predictions populated)
    locked_sample = _make_sample(
        sample_id="s_locked_chr8",
        gene_id=gene_ids[0],
        probs=(0.25, 0.25, 0.25, 0.25),
        anchor_probs=(0.25, 0.25, 0.25, 0.25),
        cell_context="HepG2",
        perturbation_id="LOCKED_KD",
        is_control=False,
    )
    ds_locked = Stage2Dataset([*test_ds.samples, locked_sample], test_ds.contrast_pairs)
    preds_locked = _preds_with_extra(test_preds, (locked_sample,))
    with pytest.raises(ValueError, match=leak_err_pattern):
        evaluate_gate_gs2_v2(
            test_dataset=ds_locked,
            predictions_by_model=preds_locked,
            primary_model_name=primary_name,
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
            train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
            split_name="test",
            min_identifiable_genes=6,
        )

    # 3. Refuses confirmation_locked sample sneaked into contrast_pairs only (with valid predictions populated)
    locked_ctrl = _make_sample(
        sample_id="s_locked_chr8",
        gene_id=gene_ids[0],
        probs=(0.25, 0.25, 0.25, 0.25),
        anchor_probs=(0.25, 0.25, 0.25, 0.25),
        cell_context="K562",
        perturbation_id="CTRL",
        is_control=True,
    )
    k562_treated = next(s for s in test_ds.samples if (not s.is_control) and s.cell_context == "K562")
    sneaky_pair = WithinPlatformContrastPair(
        cohort_id=k562_treated.cohort_id,
        cell_context=k562_treated.cell_context,
        platform=k562_treated.platform,
        gene_id=k562_treated.gene_id,
        treated=k562_treated,
        control=locked_ctrl,
    )
    ds_sneaky = Stage2Dataset(test_ds.samples, (*test_ds.contrast_pairs, sneaky_pair))
    preds_sneaky = _preds_with_extra(test_preds, (locked_ctrl,))
    with pytest.raises(ValueError, match=leak_err_pattern):
        evaluate_gate_gs2_v2(
            test_dataset=ds_sneaky,
            predictions_by_model=preds_sneaky,
            primary_model_name=primary_name,
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
            train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
            split_name="test",
            min_identifiable_genes=6,
        )

    # 4. Refuses train sample injected into test_dataset (with valid predictions populated)
    train_leak = _make_sample(
        sample_id="s_train_ptbp1",
        gene_id=gene_ids[0],
        probs=(0.25, 0.25, 0.25, 0.25),
        anchor_probs=(0.25, 0.25, 0.25, 0.25),
        cell_context="HepG2",
        perturbation_id="PTBP1",
        is_control=False,
    )
    ds_train_leak = Stage2Dataset([*test_ds.samples, train_leak], test_ds.contrast_pairs)
    preds_train_leak = _preds_with_extra(test_preds, (train_leak,))
    with pytest.raises(ValueError, match=leak_err_pattern):
        evaluate_gate_gs2_v2(
            test_dataset=ds_train_leak,
            predictions_by_model=preds_train_leak,
            primary_model_name=primary_name,
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
            train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
            split_name="test",
            min_identifiable_genes=6,
        )

    # 4b. Refuses D037 confirmation chromosome gene (chr8) injected into test_dataset (with full contrast pair & valid predictions)
    chr8_ctrl_leak = _make_sample(
        sample_id="s_te_k562_ctrl",
        gene_id="ENSG00000800008",
        probs=(0.25, 0.25, 0.25, 0.25),
        anchor_probs=(0.25, 0.25, 0.25, 0.25),
        cell_context="K562",
        perturbation_id="CTRL",
        is_control=True,
    )
    chr8_treat_leak = _make_sample(
        sample_id="s_te_k562_srrm4",
        gene_id="ENSG00000800008",
        probs=(0.45, 0.15, 0.15, 0.25),
        anchor_probs=(0.25, 0.25, 0.25, 0.25),
        cell_context="K562",
        perturbation_id="SRRM4",
        is_control=False,
    )
    chr8_pair = WithinPlatformContrastPair(
        cohort_id=chr8_treat_leak.cohort_id,
        cell_context=chr8_treat_leak.cell_context,
        platform=chr8_treat_leak.platform,
        gene_id=chr8_treat_leak.gene_id,
        treated=chr8_treat_leak,
        control=chr8_ctrl_leak,
    )
    ds_chr8_leak = Stage2Dataset([*test_ds.samples, chr8_ctrl_leak, chr8_treat_leak], (*test_ds.contrast_pairs, chr8_pair))
    preds_chr8_leak = _preds_with_extra(test_preds, (chr8_ctrl_leak, chr8_treat_leak))
    with pytest.raises(ValueError, match=leak_err_pattern):
        evaluate_gate_gs2_v2(
            test_dataset=ds_chr8_leak,
            predictions_by_model=preds_chr8_leak,
            primary_model_name=primary_name,
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
            train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
            split_name="test",
            min_identifiable_genes=6,
        )

    # 5. Refuses empty dataset and missing primary model
    with pytest.raises(ValueError):
        evaluate_gate_gs2_v2(
            test_dataset=Stage2Dataset([]),
            predictions_by_model=test_preds,
            primary_model_name=primary_name,
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
            train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
            split_name="test",
            min_identifiable_genes=6,
        )
    with pytest.raises(ValueError):
        evaluate_gate_gs2_v2(
            test_dataset=test_ds,
            predictions_by_model={},
            primary_model_name=primary_name,
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            train_contexts=bundle["train_contexts"],  # type: ignore[arg-type]
            train_perturbations=bundle["train_perturbations"],  # type: ignore[arg-type]
            split_name="test",
            min_identifiable_genes=6,
        )

    # 6. EvalOnlyAlphaGenomeGuard enforces EVAL_ONLY_NEVER_TRAIN isolation
    with pytest.raises(ValueError):
        EvalOnlyAlphaGenomeGuard(allow_training_on_eval_only_outputs=True)
    ag_guard = EvalOnlyAlphaGenomeGuard(allow_training_on_eval_only_outputs=False)
    ag_guard.assert_eval_only_mode("eval_test")
    with pytest.raises(ValueError):
        ag_guard.assert_eval_only_mode("train")
    with pytest.raises(ValueError):
        ag_guard.assert_eval_only_mode("val")
