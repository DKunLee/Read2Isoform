"""Blind contract tests for `read2iso.stage2.baselines` and `read2iso.stage2.eval_gs2` (`M14-T5`).

Designed strictly from `docs/milestones/M14-stage2b-training.md` and the public `*.pyi` stubs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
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
    GeneLayerBSample,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LoRAConfig,
    PlatformNuisanceConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    TransBackboneConfig,
    WithinPlatformContrastPair,
    build_within_platform_contrasts,
)
from read2iso.stage2.baselines import (
    BaselineConfig,
    BaselinePrediction,
    FlashzoiStaticBaseline,
    HelixStaticCisRBPBaseline,
    MarginalOnlyAblation,
    MeanShiftBaseline,
    RhaisterBaseline,
    predict_isogemma_dataset,
)
from read2iso.stage2.eval_gs2 import (
    EVAL_ONLY_CACHE_MARKER,
    GATE_GS2_SCHEMA_VERSION,
    AlphaGenomeEvalRecord,
    CrypticExonLocusSpec,
    DeltaJMetricResult,
    EvalOnlyAlphaGenomeGuard,
    GateGS2Report,
    NormalizedRecoveryResult,
    PairedBootstrapCI,
    compute_delta_j_metrics,
    compute_normalized_recovery,
    evaluate_gate_gs2,
    load_eval_only_alphagenome_cache,
    paired_gene_bootstrap_ci,
)
from read2iso.stage2.features import PerturbationDescriptor, build_perturbation_descriptors

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _jsd(p: np.ndarray, q: np.ndarray) -> float:
    p_c = np.clip(np.asarray(p, dtype=np.float64), 1e-15, 1.0)
    q_c = np.clip(np.asarray(q, dtype=np.float64), 1e-15, 1.0)
    p_c = p_c / p_c.sum()
    q_c = q_c / q_c.sum()
    m = 0.5 * (p_c + q_c)
    return float(0.5 * np.sum(p_c * np.log(p_c / m)) + 0.5 * np.sum(q_c * np.log(q_c / m)))


def _make_likelihoods(
    dense: np.ndarray,
    *,
    gene_id: str,
    sample_id: str,
) -> ReadLikelihoods:
    return ReadLikelihoods(
        gene_id=gene_id,
        sample_id=sample_id,
        time=0.0,
        replicate=0,
        a=sparse.csr_matrix(np.asarray(dense, dtype=np.float64)),
    )


def _make_sample_from_probs(
    *,
    sample_id: str,
    gene_id: str,
    probs: tuple[float, ...],
    cohort_id: str = "schubert_2026_ineurons",
    cell_context: str = "iNeuron",
    perturbation_id: str = "FMR1_KO",
    moa_family: str = "RBP_FMR1",
    platform: str = "ONT_CDNA",
    batch_id: str = "batch_0",
    is_control: bool = False,
    n_reads: int = 40,
    m_sites: int = 2,
    cis_in_dim: int = 6,
    iso_in_dim: int = 4,
    unk_in_dim: int = 4,
    c0: np.ndarray | None = None,
    c1: np.ndarray | None = None,
    anchor_logits: np.ndarray | None = None,
    seed: int = 11,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(probs)
    p_arr = np.asarray(probs, dtype=np.float64)
    p_arr = p_arr / p_arr.sum()

    counts = np.maximum(1, np.round(p_arr * n_reads).astype(int))
    rows: list[np.ndarray] = []
    for k, cnt in enumerate(counts):
        for _ in range(int(cnt)):
            row = np.full(k_total, 0.04 / max(k_total - 1, 1), dtype=np.float64)
            row[k] = 0.96
            rows.append(row)
    dense = np.vstack(rows)
    lik = _make_likelihoods(dense, gene_id=gene_id, sample_id=sample_id)
    ident = compute_design_identifiability(lik, gene_id=gene_id)

    transcript_ids = tuple(f"ENST_{gene_id}_{i}" for i in range(k_total))
    if anchor_logits is None:
        anchor = np.zeros((k_total,), dtype=np.float64)
    else:
        anchor = np.asarray(anchor_logits, dtype=np.float64)
        anchor = anchor - anchor.mean()

    if m_sites > 0:
        b_tilde = np.array(
            [[(-0.5 if ((k >> s) & 1) == 0 else 0.5) for s in range(m_sites)] for k in range(k_total)],
            dtype=np.float64,
        )
        active_pairs = tuple((i, j) for i in range(m_sites) for j in range(i + 1, m_sites))
        site_c0 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64) if c0 is None else np.array(c0, dtype=np.float64)
        site_c1 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64) if c1 is None else np.array(c1, dtype=np.float64)
        pair_dist = np.full((len(active_pairs),), 250.0, dtype=np.float64)
    else:
        b_tilde = np.zeros((k_total, 0), dtype=np.float64)
        active_pairs = ()
        site_c0 = np.zeros((0, cis_in_dim), dtype=np.float64)
        site_c1 = np.zeros((0, cis_in_dim), dtype=np.float64)
        pair_dist = np.zeros((0,), dtype=np.float64)

    iso_feat = rng.normal(0.0, 0.4, size=(k_total, iso_in_dim)).astype(np.float64)
    if k_total > 1:
        iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    unk_feat = np.zeros((unk_in_dim,), dtype=np.float64)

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
        transcript_ids=transcript_ids,
        has_unk=False,
        likelihoods=lik,
        identifiability=ident,
        identifiability_weight=1.0,
        anchor_logits=anchor,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=site_c0,
        site_choice1_features=site_c1,
        pair_distances=pair_dist,
        isoform_features=iso_feat,
        unk_features=unk_feat,
        is_mode_b_expanded=False,
    )


def _make_compact_model(seed: int = 17, *, perturb_weights: bool = True) -> IsoGemmaCisTrans:
    cfg = IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(
            model_id="google/cellgemma-e4b",
            mode="compact_proxy",
            state_dim=6,
            pert_dim=6,
            hidden_dim=10,
            z_trans_dim=6,
            n_layers=1,
            lora=LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        cis=CisTrunkConfig(
            model_id="johahi/flashzoi-replicate-0",
            mode="compact_proxy",
            cis_in_dim=6,
            hidden_dim=8,
            n_layers=1,
            n_heads=2,
            z_trans_dim=6,
            seed=seed + 1,
            allow_training_on_eval_only_outputs=False,
        ),
        nuisance=PlatformNuisanceConfig(
            n_platforms=3,
            n_batches=3,
            embed_dim=4,
            nuisance_max_abs=1.5,
            l2_weight=1e-2,
        ),
        iso_in_dim=4,
        unk_in_dim=4,
        h_max=4.0,
        j_max=2.0,
        unk_max=3.0,
        pair_rank=2,
    )
    model = IsoGemmaCisTrans(cfg, dtype=torch.float64)
    if perturb_weights:
        gen = torch.Generator().manual_seed(seed + 100)
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:
                    p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.35)
    return model


def _build_split_guard_for_eval(tmp_path: Path, test_gene_ids: tuple[str, ...]) -> Stage2SplitGuard:
    datasets = (
        DatasetRecord(
            cohort_id="schubert_2026_ineurons",
            title="Schubert 2026 iNeurons",
            citation_id="schubert2026",
            access_status="PUBLIC_VERIFIED",
            accessions=("PRJNA000202",),
            repository="GEO",
            platforms=("ONT_CDNA",),
            modalities=("long_read_rna",),
            organism="Homo sapiens",
            n_samples=6,
            n_perturbations=3,
            license_note="CC-BY-4.0",
            provenance_url="https://example.org/schubert",
        ),
    )
    samples = (
        PerturbationSample(
            sample_id="s_train_ctrl",
            cohort_id="schubert_2026_ineurons",
            cell_context="HepG2",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=test_gene_ids,
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_train_treat",
            cohort_id="schubert_2026_ineurons",
            cell_context="HepG2",
            perturbation_id="PERT_TRAIN",
            moa_family="MOA_TRAIN",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=test_gene_ids,
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_treat",
            cohort_id="schubert_2026_ineurons",
            cell_context="HepG2",
            perturbation_id="PERT_VAL",
            moa_family="MOA_VAL",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=test_gene_ids,
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_test_ctrl",
            cohort_id="schubert_2026_ineurons",
            cell_context="K562_heldout",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=test_gene_ids,
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_test_treat",
            cohort_id="schubert_2026_ineurons",
            cell_context="K562_heldout",
            perturbation_id="TARDBP_KD",
            moa_family="RBP_TDP43",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=test_gene_ids,
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="schubert_2026_ineurons",
            cell_context="HepG2",
            perturbation_id="PERT_LOCKED",
            moa_family="MOA_LOCKED",
            platform="ONT_CDNA",
            chromosomes=("chr8", "chr9", "chr18"),
            gene_ids=("ENSG00000800008",),
            is_control=False,
        ),
    )
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset(M02_REPORTING_GENES),
        heldout_cell_contexts=frozenset({"K562_heldout"}),
        heldout_perturbations=frozenset({"TARDBP_KD"}),
        heldout_moa_families=frozenset({"RBP_TDP43"}),
        val_fraction=0.35,
        seed=7,
        allow_training_on_eval_only_outputs=False,
    )
    assignments = build_split_assignments(samples, policy)
    schema_version = "1.0.0"
    digest = compute_manifest_sha256(schema_version, datasets, samples, policy, assignments)
    manifest = IsoPerturbManifest(
        schema_version=schema_version,
        created_utc="2026-01-01T00:00:00Z",
        datasets=datasets,
        samples=samples,
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
    )
    manifest_path = tmp_path / "eval_manifest.json"
    save_manifest(manifest_path, manifest)
    gene_chromosomes = {g: "chr1" for g in test_gene_ids}
    gene_chromosomes["ENSG00000800008"] = "chr8"
    return Stage2SplitGuard.from_manifest(manifest_path, gene_chromosomes=gene_chromosomes)


def _assert_valid_prediction(pred: BaselinePrediction, sample: GeneLayerBSample, *, expect_zero_j: bool) -> None:
    k_total = sample.likelihoods.n_isoforms
    m_sites = sample.b_tilde.shape[1]
    assert pred.biological_logits.dtype == np.float64
    assert pred.pi_biological.dtype == np.float64
    assert pred.biological_logits.shape == (k_total,)
    assert pred.pi_biological.shape == (k_total,)
    assert pred.delta_h_tilde.shape == (m_sites,)
    assert pred.delta_j.shape == (len(sample.active_pairs),)
    assert np.all(np.isfinite(pred.biological_logits))
    assert np.all(np.isfinite(pred.pi_biological))
    assert np.all(pred.pi_biological >= 0.0)
    assert abs(float(np.sum(pred.pi_biological)) - 1.0) < 1e-9
    if expect_zero_j:
        assert np.all(pred.delta_j == 0.0)


# ---------------------------------------------------------------------------
# 1. All 5 Baselines + predict_isogemma_dataset
# ---------------------------------------------------------------------------


def test_baseline_config_validation() -> None:
    with pytest.raises(ValueError):
        BaselineConfig(ridge_alpha=0.0)
    with pytest.raises(ValueError):
        BaselineConfig(shrinkage_tau=-1.0)
    with pytest.raises(ValueError):
        BaselineConfig(max_abs_delta=0.0)


def test_all_five_baselines_and_predict_isogemma_contracts() -> None:
    # Build structured perturbation data:
    # - Positive cis feature difference (c1 - c0) aligns with positive site inclusion shift
    # - Perturbation PERT_POS shifts +h, PERT_NEG shifts -h (so Rhaister & Helix beat zero-shift)
    samples: list[GeneLayerBSample] = []
    for idx in range(6):
        gene_id = f"ENSG0000000200{idx}"
        sign = 1.0 if idx % 2 == 0 else -1.0
        c0 = np.full((2, 6), -0.5 * sign, dtype=np.float64)
        c1 = np.full((2, 6), 0.5 * sign, dtype=np.float64)
        ctrl = _make_sample_from_probs(
            sample_id="s_ctrl",
            gene_id=gene_id,
            probs=(0.25, 0.25, 0.25, 0.25),
            is_control=True,
            c0=c0,
            c1=c1,
            seed=20 + idx,
        )
        # Uniform-shift perturbation (shifts toward isoform 3 regardless of gene)
        treat_pos = _make_sample_from_probs(
            sample_id="s_treat_pos",
            gene_id=gene_id,
            perturbation_id="PERT_POS",
            moa_family="MOA_POS",
            probs=(0.05, 0.10, 0.10, 0.75),
            is_control=False,
            c0=c0,
            c1=c1,
            seed=40 + idx,
        )
        # Cis-coupled perturbation: inclusion tracks sign of (c1 - c0)
        cis_probs = (0.05, 0.10, 0.10, 0.75) if sign > 0 else (0.75, 0.10, 0.10, 0.05)
        treat_cis = _make_sample_from_probs(
            sample_id="s_treat_cis",
            gene_id=gene_id,
            perturbation_id="PERT_CIS",
            moa_family="MOA_CIS",
            probs=cis_probs,
            is_control=False,
            c0=c0,
            c1=c1,
            seed=60 + idx,
        )
        samples.extend([ctrl, treat_pos, treat_cis])

    ds = Stage2Dataset(samples, build_within_platform_contrasts(samples))
    descs = build_perturbation_descriptors(ds.samples, state_dim=6, pert_dim=6)

    # Zero-shift reference error on treated samples
    def _mean_treated_jsd(preds: dict[tuple[str, str], BaselinePrediction], target_samples: list[GeneLayerBSample]) -> float:
        jsds: list[float] = []
        for s in target_samples:
            emp = np.asarray(s.likelihoods.a.sum(axis=0)).ravel()
            emp = emp / emp.sum()
            jsds.append(_jsd(preds[(s.sample_id, s.gene_id)].pi_biological, emp))
        return float(np.mean(jsds))

    def _zero_shift_jsd(target_samples: list[GeneLayerBSample]) -> float:
        jsds: list[float] = []
        for s in target_samples:
            emp = np.asarray(s.likelihoods.a.sum(axis=0)).ravel()
            emp = emp / emp.sum()
            jsds.append(_jsd(_softmax(s.anchor_logits), emp))
        return float(np.mean(jsds))

    # 1. MeanShiftBaseline on uniform-shift subset
    uniform_samples = [s for s in ds.samples if s.sample_id in {"s_ctrl", "s_treat_pos"}]
    ds_uniform = Stage2Dataset(uniform_samples, build_within_platform_contrasts(uniform_samples))
    ms = MeanShiftBaseline(BaselineConfig(ridge_alpha=1.0, shrinkage_tau=1.0, max_abs_delta=4.0, seed=0)).fit(ds_uniform)
    ms_preds = ms.predict_dataset(ds_uniform)
    for s in ds_uniform.samples:
        pred = ms_preds[(s.sample_id, s.gene_id)]
        _assert_valid_prediction(pred, s, expect_zero_j=True)
        if s.is_control:
            assert np.allclose(pred.pi_biological, _softmax(s.anchor_logits), atol=1e-12)
            assert np.all(pred.delta_h_tilde == 0.0)
    treated_pos = [s for s in ds_uniform.samples if not s.is_control]
    assert _mean_treated_jsd(ms_preds, treated_pos) < _zero_shift_jsd(treated_pos)

    # 2. RhaisterBaseline distinguishes opposite perturbations even when global mean cancels
    opp_samples: list[GeneLayerBSample] = []
    for idx in range(4):
        gid = f"ENSG0000000300{idx}"
        opp_samples.append(_make_sample_from_probs(sample_id="c0", gene_id=gid, probs=(0.25, 0.25, 0.25, 0.25), is_control=True, seed=10 + idx))
        opp_samples.append(
            _make_sample_from_probs(
                sample_id="t_up",
                gene_id=gid,
                perturbation_id="PERT_UP",
                moa_family="MOA_UP",
                probs=(0.04, 0.06, 0.10, 0.80),
                is_control=False,
                seed=20 + idx,
            )
        )
        opp_samples.append(
            _make_sample_from_probs(
                sample_id="t_down",
                gene_id=gid,
                perturbation_id="PERT_DOWN",
                moa_family="MOA_DOWN",
                probs=(0.80, 0.10, 0.06, 0.04),
                is_control=False,
                seed=30 + idx,
            )
        )
    ds_opp = Stage2Dataset(opp_samples, build_within_platform_contrasts(opp_samples))
    rh = RhaisterBaseline(BaselineConfig(ridge_alpha=1.0, shrinkage_tau=1.0, max_abs_delta=4.0, seed=0)).fit(ds_opp)
    rh_preds = rh.predict_dataset(ds_opp)
    for s in ds_opp.samples:
        pred = rh_preds[(s.sample_id, s.gene_id)]
        _assert_valid_prediction(pred, s, expect_zero_j=True)
        if s.is_control:
            assert np.allclose(pred.pi_biological, _softmax(s.anchor_logits), atol=1e-12)
            assert np.all(pred.delta_h_tilde == 0.0)
    opp_treated = [s for s in ds_opp.samples if not s.is_control]
    assert _mean_treated_jsd(rh_preds, opp_treated) < _zero_shift_jsd(opp_treated)

    # Unseen MoA/perturbation falls back cleanly on RhaisterBaseline, and max_abs_delta clamps deltas
    unseen_sample = replace(opp_treated[0], sample_id="t_unseen", perturbation_id="UNSEEN_PERT", moa_family="UNSEEN_MOA")
    unseen_pred = rh.predict_sample(unseen_sample)
    _assert_valid_prediction(unseen_pred, unseen_sample, expect_zero_j=True)

    ms_clamped = MeanShiftBaseline(BaselineConfig(ridge_alpha=1.0, shrinkage_tau=1.0, max_abs_delta=0.25, seed=0)).fit(ds_uniform)
    clamped_pred = ms_clamped.predict_sample(treated_pos[0])
    assert np.all(np.abs(clamped_pred.delta_h_tilde) <= 0.25 + 1e-12)

    # 3. HelixStaticCisRBPBaseline (additive cis + RBP, Delta J = 0)
    helix = HelixStaticCisRBPBaseline(BaselineConfig(ridge_alpha=0.5, shrinkage_tau=1.0, max_abs_delta=4.0, seed=0)).fit(
        ds,
        descriptors=descs,
    )
    helix_preds = helix.predict_dataset(ds, descriptors=descs)
    for s in ds.samples:
        _assert_valid_prediction(helix_preds[(s.sample_id, s.gene_id)], s, expect_zero_j=True)
    all_treated = [s for s in ds.samples if not s.is_control]
    assert _mean_treated_jsd(helix_preds, all_treated) < _zero_shift_jsd(all_treated)

    # 4. FlashzoiStaticBaseline (sequence-only cis, z_trans = 0, Delta J = 0)
    cis_only_samples = [s for s in ds.samples if s.sample_id in {"s_ctrl", "s_treat_cis"}]
    ds_cis = Stage2Dataset(cis_only_samples, build_within_platform_contrasts(cis_only_samples))
    fz = FlashzoiStaticBaseline(BaselineConfig(ridge_alpha=0.5, shrinkage_tau=1.0, max_abs_delta=4.0, seed=0)).fit(ds_cis)
    fz_preds = fz.predict_dataset(ds_cis)
    for s in ds_cis.samples:
        _assert_valid_prediction(fz_preds[(s.sample_id, s.gene_id)], s, expect_zero_j=True)
    cis_treated = [s for s in ds_cis.samples if not s.is_control]
    assert _mean_treated_jsd(fz_preds, cis_treated) < _zero_shift_jsd(cis_treated)

    # Sequence-only invariance: changing descriptor does not change FlashzoiStaticBaseline output
    s_ref = cis_treated[0]
    alt_desc = PerturbationDescriptor(
        sample_id=s_ref.sample_id,
        cohort_id=s_ref.cohort_id,
        cell_context=s_ref.cell_context,
        perturbation_id="ALT_PERT",
        moa_family="ALT_MOA",
        is_control=False,
        cell_state_vector=np.full((6,), 9.0, dtype=np.float64),
        pert_vector=np.full((6,), -7.0, dtype=np.float64),
        control_pert_vector=np.zeros((6,), dtype=np.float64),
        source_kind="deterministic_context",
    )
    p_no_desc = fz.predict_sample(s_ref, None)
    p_alt_desc = fz.predict_sample(s_ref, alt_desc)
    assert np.allclose(p_no_desc.biological_logits, p_alt_desc.biological_logits, atol=1e-12)

    # 5. MarginalOnlyAblation & predict_isogemma_dataset (exact J=0 & include_nuisance=False)
    model = _make_compact_model(seed=17, perturb_weights=True)
    full_preds = predict_isogemma_dataset(model, ds_uniform, descs, model_name="IsoGemmaCisTrans", zero_delta_j=False)
    j0_preds = predict_isogemma_dataset(model, ds_uniform, descs, model_name="MarginalOnlyAblation", zero_delta_j=True)
    marg_ablation = MarginalOnlyAblation(model)
    marg_preds = marg_ablation.predict_dataset(ds_uniform, descriptors=descs)

    any_nonzero_j_full = False
    for s in ds_uniform.samples:
        key = (s.sample_id, s.gene_id)
        _assert_valid_prediction(full_preds[key], s, expect_zero_j=False)
        _assert_valid_prediction(j0_preds[key], s, expect_zero_j=True)
        _assert_valid_prediction(marg_preds[key], s, expect_zero_j=True)
        if np.any(np.abs(full_preds[key].delta_j) > 1e-12):
            any_nonzero_j_full = True
        assert np.allclose(j0_preds[key].delta_h_tilde, full_preds[key].delta_h_tilde, atol=1e-12)
        assert np.allclose(j0_preds[key].biological_logits, marg_preds[key].biological_logits, atol=1e-12)
        assert np.allclose(j0_preds[key].pi_biological, marg_preds[key].pi_biological, atol=1e-12)
    assert any_nonzero_j_full is True

    # Perturbing nuisance_head MUST NOT affect predict_isogemma_dataset (include_nuisance=False)
    with torch.no_grad():
        for p in model.nuisance_head.parameters():
            p.fill_(2.5)
    full_preds_after_nuis = predict_isogemma_dataset(model, ds_uniform, descs, zero_delta_j=False)
    for key, pred in full_preds.items():
        assert np.allclose(full_preds_after_nuis[key].biological_logits, pred.biological_logits, atol=1e-12)


# ---------------------------------------------------------------------------
# 2. EvalOnlyAlphaGenomeGuard & load_eval_only_alphagenome_cache
# ---------------------------------------------------------------------------


def _build_valid_alphagenome_payload() -> dict[str, object]:
    records = [
        {
            "locus_id": "UNC13A_cryptic",
            "gene_symbol": "UNC13A",
            "source": "alphagenome_api",
            "variant_key": "chr19:17642430:C>G",
            "tissue_ontology": "UBERON:0000955",
            "splice_score": 0.87,
            "avi_score": None,
            "rna_log2fc": -1.15,
            "status": "OK",
            "retrieved_utc": "2026-12-04T00:00:00Z",
            "provenance_note": "eval-only live comparator",
        },
        {
            "locus_id": "STMN2_chr8_eval_only",
            "gene_symbol": "STMN2",
            "source": "alphagenome_atlas_avi",
            "variant_key": "chr8:79611214:G>A",
            "tissue_ontology": "UBERON:0000955",
            "splice_score": None,
            "avi_score": 0.64,
            "rna_log2fc": -2.05,
            "status": "OK",
            "retrieved_utc": "2026-12-04T00:00:00Z",
            "provenance_note": "D037 chr8 zero-shot eval only",
        },
    ]
    records_sha = hashlib.sha256(
        json.dumps(records, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": GATE_GS2_SCHEMA_VERSION,
        "usage_policy": EVAL_ONLY_CACHE_MARKER,
        "allow_training_on_eval_only_outputs": False,
        "retrieved_utc": "2026-12-04T00:00:00Z",
        "records": records,
        "records_sha256": records_sha,
    }


def test_eval_only_alphagenome_guard_and_cache_loader(tmp_path: Path) -> None:
    assert EVAL_ONLY_CACHE_MARKER == "EVAL_ONLY_NEVER_TRAIN"
    assert isinstance(GATE_GS2_SCHEMA_VERSION, int) and GATE_GS2_SCHEMA_VERSION >= 1

    # allow_training_on_eval_only_outputs=True unconditionally rejected
    with pytest.raises(ValueError):
        EvalOnlyAlphaGenomeGuard(allow_training_on_eval_only_outputs=True)

    guard = EvalOnlyAlphaGenomeGuard(allow_training_on_eval_only_outputs=False)
    with pytest.raises(ValueError):
        guard.assert_eval_only_mode("train")
    with pytest.raises(ValueError):
        guard.assert_eval_only_mode("val")
    guard.assert_eval_only_mode("eval_test")

    # Valid eval_test cache loads cleanly
    valid_payload = _build_valid_alphagenome_payload()
    valid_path = tmp_path / "ag_valid.json"
    valid_path.write_text(json.dumps(valid_payload), encoding="utf-8")

    records = load_eval_only_alphagenome_cache(valid_path, mode="eval_test", guard=guard)
    assert isinstance(records, tuple)
    assert len(records) == 2
    assert isinstance(records[0], AlphaGenomeEvalRecord)
    assert records[0].locus_id == "UNC13A_cryptic"
    assert records[0].splice_score == pytest.approx(0.87)
    assert records[1].gene_symbol == "STMN2"
    assert records[1].avi_score == pytest.approx(0.64)

    # Disallowed modes rejected on loader
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(valid_path, mode="train", guard=guard)
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(valid_path, mode="val", guard=guard)

    # Missing or wrong EVAL_ONLY_NEVER_TRAIN marker rejected
    no_policy = dict(valid_payload)
    del no_policy["usage_policy"]
    no_policy_path = tmp_path / "ag_no_policy.json"
    no_policy_path.write_text(json.dumps(no_policy), encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(no_policy_path, mode="eval_test", guard=guard)

    wrong_policy = dict(valid_payload)
    wrong_policy["usage_policy"] = "TRAIN_ALLOWED"
    wrong_policy_path = tmp_path / "ag_wrong_policy.json"
    wrong_policy_path.write_text(json.dumps(wrong_policy), encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(wrong_policy_path, mode="eval_test", guard=guard)

    # Missing SHA-256 rejected
    no_sha = dict(valid_payload)
    del no_sha["records_sha256"]
    no_sha_path = tmp_path / "ag_no_sha.json"
    no_sha_path.write_text(json.dumps(no_sha), encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(no_sha_path, mode="eval_test", guard=guard)

    # Tampered SHA-256 rejected
    tampered_sha = dict(valid_payload)
    tampered_sha["records_sha256"] = "0" * 64
    tampered_path = tmp_path / "ag_tampered_sha.json"
    tampered_path.write_text(json.dumps(tampered_sha), encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(tampered_path, mode="eval_test", guard=guard)

    # Mutating a record value without updating SHA-256 must also fail
    mutated_payload = json.loads(json.dumps(valid_payload))
    mutated_payload["records"][0]["splice_score"] = 0.01
    mutated_path = tmp_path / "ag_mutated_record.json"
    mutated_path.write_text(json.dumps(mutated_payload), encoding="utf-8")
    with pytest.raises(ValueError):
        load_eval_only_alphagenome_cache(mutated_path, mode="eval_test", guard=guard)


# ---------------------------------------------------------------------------
# 3. compute_normalized_recovery
# ---------------------------------------------------------------------------


def test_compute_normalized_recovery_exact_weighted_degenerate_and_validation() -> None:
    cand = {"g1": 0.10, "g2": 0.30, "g_only_cand": 0.99}
    base = {"g1": 0.40, "g2": 0.60, "g_only_base": 0.99}

    res: NormalizedRecoveryResult = compute_normalized_recovery(
        cand,
        base,
        split_name="test",
        model_name="IsoGemmaCisTrans",
        baseline_name="MeanShiftBaseline",
    )
    assert res.n_contrasts == 2
    assert res.degenerate_baseline is False
    assert res.candidate_error == pytest.approx(0.20, abs=1e-12)
    assert res.baseline_error == pytest.approx(0.50, abs=1e-12)
    assert res.normalized_recovery == pytest.approx(1.0 - 0.20 / 0.50, abs=1e-12)

    # w_g weighting (including a zero-weighted gene)
    res_w = compute_normalized_recovery(
        {"g1": 0.10, "g2": 0.30, "g3": 100.0},
        {"g1": 0.40, "g2": 0.60, "g3": 100.0},
        split_name="test",
        model_name="IsoGemmaCisTrans",
        baseline_name="MeanShiftBaseline",
        weights={"g1": 1.0, "g2": 3.0, "g3": 0.0},
    )
    expected_e_cand = (1.0 * 0.10 + 3.0 * 0.30) / 4.0
    expected_e_base = (1.0 * 0.40 + 3.0 * 0.60) / 4.0
    assert res_w.candidate_error == pytest.approx(expected_e_cand, abs=1e-12)
    assert res_w.baseline_error == pytest.approx(expected_e_base, abs=1e-12)
    assert res_w.normalized_recovery == pytest.approx(1.0 - expected_e_cand / expected_e_base, abs=1e-12)

    # Degenerate baseline (baseline_error <= eps) -> (0.0, degenerate_baseline=True)
    res_deg = compute_normalized_recovery(
        {"g1": 0.05, "g2": 0.02},
        {"g1": 1e-15, "g2": 0.0},
        split_name="test",
        model_name="IsoGemmaCisTrans",
        baseline_name="MeanShiftBaseline",
        eps=1e-12,
    )
    assert res_deg.degenerate_baseline is True
    assert res_deg.normalized_recovery == 0.0

    # Negative / non-finite errors and empty overlap rejected
    with pytest.raises(ValueError):
        compute_normalized_recovery(
            {"g1": -0.01},
            {"g1": 0.2},
            split_name="test",
            model_name="m",
            baseline_name="b",
        )
    with pytest.raises(ValueError):
        compute_normalized_recovery(
            {"g1": float("nan")},
            {"g1": 0.2},
            split_name="test",
            model_name="m",
            baseline_name="b",
        )
    with pytest.raises(ValueError):
        compute_normalized_recovery(
            {"g1": 0.1},
            {"g1": float("inf")},
            split_name="test",
            model_name="m",
            baseline_name="b",
        )
    with pytest.raises(ValueError):
        compute_normalized_recovery(
            {"g1": 0.1},
            {"g2": 0.2},
            split_name="test",
            model_name="m",
            baseline_name="b",
        )
    with pytest.raises(ValueError):
        compute_normalized_recovery(
            {"g1": 0.1},
            {"g1": 0.2},
            split_name="test",
            model_name="m",
            baseline_name="b",
            weights={"g1": -1.0},
        )


# ---------------------------------------------------------------------------
# 4. paired_gene_bootstrap_ci
# ---------------------------------------------------------------------------


def test_paired_gene_bootstrap_ci_determinism_sign_convention_and_separation() -> None:
    genes = [f"g{i}" for i in range(12)]
    cand_high = {g: 0.80 + 0.01 * i for i, g in enumerate(genes)}
    comp_low = {g: 0.40 + 0.01 * i for i, g in enumerate(genes)}

    # higher_is_better=True: cand > comp -> positive mean_diff and ci_strictly_positive=True
    ci1: PairedBootstrapCI = paired_gene_bootstrap_ci(
        cand_high,
        comp_low,
        metric_name="recovery",
        comparator_name="MeanShift",
        higher_is_better=True,
        n_bootstrap=400,
        seed=123,
    )
    ci2 = paired_gene_bootstrap_ci(
        cand_high,
        comp_low,
        metric_name="recovery",
        comparator_name="MeanShift",
        higher_is_better=True,
        n_bootstrap=400,
        seed=123,
    )
    assert ci1 == ci2
    assert ci1.n_genes == 12
    assert ci1.mean_diff == pytest.approx(0.40, abs=1e-12)
    assert ci1.ci_low > 0.0
    assert ci1.ci_strictly_positive is True

    # higher_is_better=False (error metric): lower cand error -> positive improvement (comp - cand)
    ci_err = paired_gene_bootstrap_ci(
        comp_low,
        cand_high,
        metric_name="jsd",
        comparator_name="MeanShift",
        higher_is_better=False,
        n_bootstrap=400,
        seed=123,
    )
    assert ci_err.mean_diff == pytest.approx(0.40, abs=1e-12)
    assert ci_err.ci_low > 0.0
    assert ci_err.ci_strictly_positive is True

    # Reversal (candidate worse) -> ci_strictly_positive=False
    ci_rev = paired_gene_bootstrap_ci(
        comp_low,
        cand_high,
        metric_name="recovery",
        comparator_name="MeanShift",
        higher_is_better=True,
        n_bootstrap=400,
        seed=123,
    )
    assert ci_rev.mean_diff == pytest.approx(-0.40, abs=1e-12)
    assert ci_rev.ci_strictly_positive is False

    # Balanced +/- noise -> spans zero -> ci_strictly_positive=False
    cand_noise = {g: (0.60 if i % 2 == 0 else 0.40) for i, g in enumerate(genes)}
    comp_noise = {g: 0.50 for g in genes}
    ci_noise = paired_gene_bootstrap_ci(
        cand_noise,
        comp_noise,
        metric_name="recovery",
        comparator_name="MeanShift",
        higher_is_better=True,
        n_bootstrap=400,
        seed=123,
    )
    assert ci_noise.mean_diff == pytest.approx(0.0, abs=1e-12)
    assert ci_noise.ci_low <= 0.0 <= ci_noise.ci_high
    assert ci_noise.ci_strictly_positive is False

    # Invalid arguments rejected
    with pytest.raises(ValueError):
        paired_gene_bootstrap_ci({"g1": 0.1}, {"g2": 0.2}, metric_name="m", comparator_name="c")
    with pytest.raises(ValueError):
        paired_gene_bootstrap_ci({"g1": float("nan")}, {"g1": 0.2}, metric_name="m", comparator_name="c")
    with pytest.raises(ValueError):
        paired_gene_bootstrap_ci({"g1": 0.1}, {"g1": 0.2}, metric_name="m", comparator_name="c", n_bootstrap=0)
    with pytest.raises(ValueError):
        paired_gene_bootstrap_ci({"g1": 0.1}, {"g1": 0.2}, metric_name="m", comparator_name="c", alpha=1.0)


# ---------------------------------------------------------------------------
# 5. compute_delta_j_metrics
# ---------------------------------------------------------------------------


def _swap_site_in_sample_and_pred(
    sample: GeneLayerBSample,
    pred: BaselinePrediction,
    site_idx: int,
) -> tuple[GeneLayerBSample, BaselinePrediction]:
    """Apply an exact `0 <-> 1` label swap at `site_idx` to both sample and prediction."""
    new_b = sample.b_tilde.copy()
    new_b[:, site_idx] = -new_b[:, site_idx]
    new_c0 = sample.site_choice0_features.copy()
    new_c1 = sample.site_choice1_features.copy()
    new_c0[site_idx], new_c1[site_idx] = sample.site_choice1_features[site_idx].copy(), sample.site_choice0_features[site_idx].copy()
    swapped_sample = replace(
        sample,
        b_tilde=new_b,
        site_choice0_features=new_c0,
        site_choice1_features=new_c1,
    )

    new_h = pred.delta_h_tilde.copy()
    new_h[site_idx] = -new_h[site_idx]
    new_j = pred.delta_j.copy()
    for p_idx, (m, mp) in enumerate(sample.active_pairs):
        if m == site_idx or mp == site_idx:
            new_j[p_idx] = -new_j[p_idx]
    swapped_pred = replace(pred, delta_h_tilde=new_h, delta_j=new_j)
    return swapped_sample, swapped_pred


def test_compute_delta_j_metrics_swap_invariance_not_available_and_marginal_ci() -> None:
    # 1. Honest NOT_AVAILABLE on 0-pair dataset
    no_pair_samples = [
        _make_sample_from_probs(
            sample_id="s_np",
            gene_id=f"ENSG0000000500{i}",
            probs=(0.7, 0.3),
            m_sites=0,
            seed=10 + i,
        )
        for i in range(3)
    ]
    ds_no_pairs = Stage2Dataset(no_pair_samples)
    no_pair_preds = {
        (s.sample_id, s.gene_id): BaselinePrediction(
            sample_id=s.sample_id,
            gene_id=s.gene_id,
            model_name="IsoGemmaCisTrans",
            biological_logits=np.log(np.array([0.7, 0.3], dtype=np.float64)),
            pi_biological=np.array([0.7, 0.3], dtype=np.float64),
            delta_h_tilde=np.zeros((0,), dtype=np.float64),
            delta_j=np.zeros((0,), dtype=np.float64),
        )
        for s in no_pair_samples
    }
    res_np: DeltaJMetricResult = compute_delta_j_metrics(ds_no_pairs, no_pair_preds, model_name="IsoGemmaCisTrans")
    assert res_np.n_genes_with_pairs == 0
    assert res_np.n_active_pairs == 0
    assert res_np.status == "NOT_AVAILABLE"

    # 2. Multi-site pairwise coordination dataset: true distribution has pure pairwise coupling J > 0
    # Isoforms correspond to (s0, s1) in {(-,-), (+,-), (-,+), (+,+)}:
    # Coupled probs: (0.45, 0.05, 0.05, 0.45) -> empirical log-odds ratio > 0; marginal-only gives (0.25, 0.25, 0.25, 0.25)
    ms_samples: list[GeneLayerBSample] = []
    full_preds: dict[tuple[str, str], BaselinePrediction] = {}
    marg_preds: dict[tuple[str, str], BaselinePrediction] = {}

    for i in range(8):
        gid = f"ENSG0000000600{i}"
        j_true = 2.0 + 0.3 * i if i % 2 == 0 else -(2.0 + 0.3 * i)
        logits_true = np.array([0.25 * j_true, -0.25 * j_true, -0.25 * j_true, 0.25 * j_true], dtype=np.float64)
        pi_true = _softmax(logits_true)
        s = _make_sample_from_probs(
            sample_id="s_ms",
            gene_id=gid,
            probs=tuple(float(x) for x in pi_true),
            n_reads=80,
            m_sites=2,
            seed=100 + i,
        )
        ms_samples.append(s)
        full_preds[(s.sample_id, s.gene_id)] = BaselinePrediction(
            sample_id=s.sample_id,
            gene_id=s.gene_id,
            model_name="IsoGemmaCisTrans",
            biological_logits=logits_true,
            pi_biological=pi_true,
            delta_h_tilde=np.zeros((2,), dtype=np.float64),
            delta_j=np.array([j_true], dtype=np.float64),
        )
        marg_preds[(s.sample_id, s.gene_id)] = BaselinePrediction(
            sample_id=s.sample_id,
            gene_id=s.gene_id,
            model_name="MarginalOnlyAblation",
            biological_logits=np.zeros((4,), dtype=np.float64),
            pi_biological=np.full((4,), 0.25, dtype=np.float64),
            delta_h_tilde=np.zeros((2,), dtype=np.float64),
            delta_j=np.zeros((1,), dtype=np.float64),
        )

    ds_ms = Stage2Dataset(ms_samples)
    dj_orig = compute_delta_j_metrics(
        ds_ms,
        full_preds,
        model_name="IsoGemmaCisTrans",
        marginal_predictions=marg_preds,
        n_bootstrap=300,
        seed=42,
    )
    assert dj_orig.n_genes_with_pairs == 8
    assert dj_orig.n_active_pairs == 8
    assert dj_orig.mean_abs_delta_j > 0.0
    assert dj_orig.bootstrap_vs_marginal_ci is not None
    assert dj_orig.bootstrap_vs_marginal_ci.ci_strictly_positive is True
    assert dj_orig.status == "PASS"

    # Apply 0 <-> 1 site swap to site 0 on every gene -> metrics MUST be invariant (< 1e-12)
    swapped_samples: list[GeneLayerBSample] = []
    swapped_full: dict[tuple[str, str], BaselinePrediction] = {}
    swapped_marg: dict[tuple[str, str], BaselinePrediction] = {}
    for s in ms_samples:
        key = (s.sample_id, s.gene_id)
        s_sw, p_sw = _swap_site_in_sample_and_pred(s, full_preds[key], site_idx=0)
        _, m_sw = _swap_site_in_sample_and_pred(s, marg_preds[key], site_idx=0)
        swapped_samples.append(s_sw)
        swapped_full[key] = p_sw
        swapped_marg[key] = m_sw

    dj_swapped = compute_delta_j_metrics(
        Stage2Dataset(swapped_samples),
        swapped_full,
        model_name="IsoGemmaCisTrans",
        marginal_predictions=swapped_marg,
        n_bootstrap=300,
        seed=42,
    )
    assert dj_swapped.mean_abs_delta_j == pytest.approx(dj_orig.mean_abs_delta_j, abs=1e-12)
    if dj_orig.observed_delta_j_corr is not None and dj_swapped.observed_delta_j_corr is not None:
        assert dj_swapped.observed_delta_j_corr == pytest.approx(dj_orig.observed_delta_j_corr, abs=1e-12)
    if dj_orig.delta_j_mae is not None and dj_swapped.delta_j_mae is not None:
        assert dj_swapped.delta_j_mae == pytest.approx(dj_orig.delta_j_mae, abs=1e-12)
    assert dj_swapped.status == dj_orig.status
    assert dj_swapped.bootstrap_vs_marginal_ci == dj_orig.bootstrap_vs_marginal_ci

    # Honest FAIL when candidate does not beat marginal ablation
    dj_fail = compute_delta_j_metrics(
        ds_ms,
        marg_preds,
        model_name="WeakModel",
        marginal_predictions=full_preds,
        n_bootstrap=300,
        seed=42,
    )
    assert dj_fail.bootstrap_vs_marginal_ci is not None
    assert dj_fail.bootstrap_vs_marginal_ci.ci_strictly_positive is False
    assert dj_fail.status == "FAIL"


# ---------------------------------------------------------------------------
# 6. evaluate_gate_gs2
# ---------------------------------------------------------------------------


def _make_pred_map_from_probs(
    dataset: Stage2Dataset,
    *,
    model_name: str,
    ctrl_probs: tuple[float, ...],
    treat_probs_by_gene: dict[str, tuple[float, ...]],
    delta_j_by_gene: dict[str, float] | None = None,
) -> dict[tuple[str, str], BaselinePrediction]:
    out: dict[tuple[str, str], BaselinePrediction] = {}
    for s in dataset.samples:
        probs = np.asarray(ctrl_probs if s.is_control else treat_probs_by_gene[s.gene_id], dtype=np.float64)
        probs = probs / probs.sum()
        logits = np.log(np.clip(probs, 1e-12, 1.0))
        logits = logits - logits.mean()
        dj_val = 0.0 if (delta_j_by_gene is None or s.is_control) else delta_j_by_gene[s.gene_id]
        out[(s.sample_id, s.gene_id)] = BaselinePrediction(
            sample_id=s.sample_id,
            gene_id=s.gene_id,
            model_name=model_name,
            biological_logits=logits,
            pi_biological=probs,
            delta_h_tilde=np.zeros((s.b_tilde.shape[1],), dtype=np.float64),
            delta_j=np.full((len(s.active_pairs),), dj_val, dtype=np.float64),
        )
    return out


def test_evaluate_gate_gs2_pass_fail_not_available_and_strict_isolation(tmp_path: Path) -> None:
    gene_ids = tuple(f"ENSG0000000700{i}" for i in range(8))
    guard = _build_split_guard_for_eval(tmp_path, gene_ids)

    # Build a clean test dataset with matched within-platform (treated, control) pairs
    test_samples: list[GeneLayerBSample] = []
    true_treat_probs: dict[str, tuple[float, ...]] = {}
    weak_treat_probs: dict[str, tuple[float, ...]] = {}
    delta_j_true: dict[str, float] = {}

    for i, gid in enumerate(gene_ids):
        j_val = 2.4 + 0.2 * i
        logits_t = np.array([0.25 * j_val, -0.25 * j_val, -0.25 * j_val, 0.25 * j_val], dtype=np.float64)
        p_t = tuple(float(x) for x in _softmax(logits_t))
        true_treat_probs[gid] = p_t
        weak_treat_probs[gid] = (0.25, 0.25, 0.25, 0.25)
        delta_j_true[gid] = j_val

        ctrl = _make_sample_from_probs(
            sample_id="s_test_ctrl",
            gene_id=gid,
            cell_context="K562_heldout",
            perturbation_id="CTRL",
            moa_family="CTRL",
            probs=(0.25, 0.25, 0.25, 0.25),
            is_control=True,
            n_reads=60,
            m_sites=2,
            seed=200 + i,
        )
        treat = _make_sample_from_probs(
            sample_id="s_test_treat",
            gene_id=gid,
            cell_context="K562_heldout",
            perturbation_id="TARDBP_KD",
            moa_family="RBP_TDP43",
            probs=p_t,
            is_control=False,
            n_reads=60,
            m_sites=2,
            seed=300 + i,
        )
        test_samples.extend([ctrl, treat])

    test_ds = Stage2Dataset(test_samples, build_within_platform_contrasts(test_samples))
    assert len(test_ds.contrast_pairs) == 8

    # Canonical baseline names from the baseline classes
    model_stub = _make_compact_model(seed=5, perturb_weights=False)
    ms_name = MeanShiftBaseline().model_name
    rh_name = RhaisterBaseline().model_name
    marg_name = MarginalOnlyAblation(model_stub).model_name
    helix_name = HelixStaticCisRBPBaseline().model_name
    fz_name = FlashzoiStaticBaseline().model_name

    ckpt_path = tmp_path / "best_val.pt"
    ckpt_path.write_bytes(b"mock-checkpoint")
    ckpt_sha = hashlib.sha256(b"mock-checkpoint").hexdigest()

    ag_rec = AlphaGenomeEvalRecord(
        locus_id="UNC13A_cryptic",
        gene_symbol="UNC13A",
        source="alphagenome_api",
        variant_key="chr19:17642430:C>G",
        tissue_ontology="UBERON:0000955",
        splice_score=0.88,
        avi_score=None,
        rna_log2fc=-1.2,
        status="OK",
        retrieved_utc="2026-12-04T00:00:00Z",
        provenance_note="eval-only",
    )
    locus_spec = CrypticExonLocusSpec(
        locus_id="UNC13A_cryptic",
        gene_symbol="UNC13A",
        gene_id="ENSG00000130477",
        perturbation_id="TARDBP_KD",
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

    # Case A: R03-honest PASS across all 4 required subgates
    preds_pass = {
        "IsoGemmaCisTrans": _make_pred_map_from_probs(
            test_ds,
            model_name="IsoGemmaCisTrans",
            ctrl_probs=(0.25, 0.25, 0.25, 0.25),
            treat_probs_by_gene=true_treat_probs,
            delta_j_by_gene=delta_j_true,
        ),
        ms_name: _make_pred_map_from_probs(
            test_ds,
            model_name=ms_name,
            ctrl_probs=(0.25, 0.25, 0.25, 0.25),
            treat_probs_by_gene=weak_treat_probs,
        ),
        rh_name: _make_pred_map_from_probs(
            test_ds,
            model_name=rh_name,
            ctrl_probs=(0.25, 0.25, 0.25, 0.25),
            treat_probs_by_gene=weak_treat_probs,
        ),
        marg_name: _make_pred_map_from_probs(
            test_ds,
            model_name=marg_name,
            ctrl_probs=(0.25, 0.25, 0.25, 0.25),
            treat_probs_by_gene=weak_treat_probs,
        ),
        helix_name: _make_pred_map_from_probs(
            test_ds,
            model_name=helix_name,
            ctrl_probs=(0.25, 0.25, 0.25, 0.25),
            treat_probs_by_gene=weak_treat_probs,
        ),
        fz_name: _make_pred_map_from_probs(
            test_ds,
            model_name=fz_name,
            ctrl_probs=(0.25, 0.25, 0.25, 0.25),
            treat_probs_by_gene=weak_treat_probs,
        ),
    }
    report_pass: GateGS2Report = evaluate_gate_gs2(
        test_dataset=test_ds,
        predictions_by_model=preds_pass,
        primary_model_name="IsoGemmaCisTrans",
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        split_name="test",
        alphagenome_records=(ag_rec,),
        cryptic_exon_loci=(locus_spec,),
        n_bootstrap=250,
        seed=42,
    )
    assert report_pass.schema_version == GATE_GS2_SCHEMA_VERSION
    assert report_pass.overall_status == "PASS"
    for subgate in (
        "beat_meanshift_ci",
        "beat_rhaister_ci",
        "beat_marginal_delta_j_ci",
        "beat_static_baselines_ci",
    ):
        assert report_pass.subgate_statuses[subgate] == "PASS"

    # Cryptographic SingleTouchTestReceipt invariants
    receipt = report_pass.test_receipt
    assert receipt.schema_version == GATE_GS2_SCHEMA_VERSION
    assert receipt.confirmation_locked_touched is False
    assert receipt.checkpoint_sha256 == ckpt_sha
    assert receipt.manifest_sha256 == guard.manifest.manifest_sha256
    assert receipt.test_gene_count == len(gene_ids)
    assert set(receipt.test_sample_ids) == {"s_test_ctrl", "s_test_treat"}
    assert len(receipt.receipt_sha256) == 64
    assert all(ch in "0123456789abcdef" for ch in receipt.receipt_sha256)
    assert report_pass.alphagenome_eval_records == (ag_rec,)
    assert report_pass.cryptic_exon_loci == (locus_spec,)

    # Split summary metrics are finite and consistent
    primary_summary = report_pass.split_summaries["test"]["IsoGemmaCisTrans"]
    assert np.isfinite(primary_summary.weighted_read_nll)
    assert np.isfinite(primary_summary.mean_jsd)
    assert np.isfinite(primary_summary.mean_l1)
    assert primary_summary.normalized_recovery_vs_meanshift is not None
    assert primary_summary.normalized_recovery_vs_meanshift.normalized_recovery > 0.0
    assert primary_summary.normalized_recovery_vs_rhaister is not None
    assert primary_summary.normalized_recovery_vs_rhaister.normalized_recovery > 0.0
    assert primary_summary.delta_j_metrics.status == "PASS"

    # Receipt SHA-256 binds to checkpoint_sha256 (changing checkpoint_sha256 changes receipt_sha256)
    other_ckpt_sha = ("0" if ckpt_sha[0] != "0" else "1") + ckpt_sha[1:]
    report_other_ckpt = evaluate_gate_gs2(
        test_dataset=test_ds,
        predictions_by_model=preds_pass,
        primary_model_name="IsoGemmaCisTrans",
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=other_ckpt_sha,
        split_name="test",
        n_bootstrap=250,
        seed=42,
    )
    assert report_other_ckpt.test_receipt.receipt_sha256 != receipt.receipt_sha256

    # Case B: R03-honest FAIL when primary model does not beat comparator (no threshold relaxation)
    preds_fail = dict(preds_pass)
    preds_fail["IsoGemmaCisTrans"] = _make_pred_map_from_probs(
        test_ds,
        model_name="IsoGemmaCisTrans",
        ctrl_probs=(0.25, 0.25, 0.25, 0.25),
        treat_probs_by_gene=weak_treat_probs,
    )
    preds_fail[ms_name] = _make_pred_map_from_probs(
        test_ds,
        model_name=ms_name,
        ctrl_probs=(0.25, 0.25, 0.25, 0.25),
        treat_probs_by_gene=true_treat_probs,
    )
    report_fail = evaluate_gate_gs2(
        test_dataset=test_ds,
        predictions_by_model=preds_fail,
        primary_model_name="IsoGemmaCisTrans",
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        split_name="test",
        n_bootstrap=250,
        seed=42,
    )
    assert report_fail.subgate_statuses["beat_meanshift_ci"] == "FAIL"
    assert report_fail.overall_status == "FAIL"

    # Case C: R03-honest NOT_AVAILABLE when required comparators are absent
    preds_partial = {
        "IsoGemmaCisTrans": preds_pass["IsoGemmaCisTrans"],
        ms_name: preds_pass[ms_name],
    }
    report_na = evaluate_gate_gs2(
        test_dataset=test_ds,
        predictions_by_model=preds_partial,
        primary_model_name="IsoGemmaCisTrans",
        split_guard=guard,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        split_name="test",
        n_bootstrap=250,
        seed=42,
    )
    assert report_na.subgate_statuses["beat_meanshift_ci"] == "PASS"
    assert report_na.subgate_statuses["beat_rhaister_ci"] == "NOT_AVAILABLE"
    assert report_na.subgate_statuses["beat_marginal_delta_j_ci"] == "NOT_AVAILABLE"
    assert report_na.subgate_statuses["beat_static_baselines_ci"] == "NOT_AVAILABLE"
    assert report_na.overall_status == "NOT_AVAILABLE"

    # Case D: Strict rejection of invalid splits, empty dataset, missing primary, and confirmation_locked leakage
    with pytest.raises(ValueError):
        evaluate_gate_gs2(
            test_dataset=Stage2Dataset([]),
            predictions_by_model=preds_pass,
            primary_model_name="IsoGemmaCisTrans",
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
        )
    with pytest.raises(ValueError):
        evaluate_gate_gs2(
            test_dataset=test_ds,
            predictions_by_model={ms_name: preds_pass[ms_name]},
            primary_model_name="IsoGemmaCisTrans",
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
        )
    with pytest.raises(ValueError):
        evaluate_gate_gs2(
            test_dataset=test_ds,
            predictions_by_model=preds_pass,
            primary_model_name="IsoGemmaCisTrans",
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            split_name="train",
        )
    with pytest.raises(ValueError):
        evaluate_gate_gs2(
            test_dataset=test_ds,
            predictions_by_model=preds_pass,
            primary_model_name="IsoGemmaCisTrans",
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            split_name="confirmation_locked",
        )

    # confirmation_locked sample directly in test_dataset.samples -> MUST raise ValueError
    locked_sample = _make_sample_from_probs(
        sample_id="s_locked_chr8",
        gene_id=gene_ids[0],
        probs=(0.25, 0.25, 0.25, 0.25),
        is_control=False,
    )
    ds_with_locked = Stage2Dataset([*test_ds.samples, locked_sample], test_ds.contrast_pairs)
    with pytest.raises(ValueError):
        evaluate_gate_gs2(
            test_dataset=ds_with_locked,
            predictions_by_model=preds_pass,
            primary_model_name="IsoGemmaCisTrans",
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            split_name="test",
        )

    # confirmation_locked sample sneaked into contrast_pairs ONLY -> MUST raise ValueError
    locked_ctrl = _make_sample_from_probs(
        sample_id="s_locked_chr8",
        gene_id=gene_ids[0],
        cell_context="K562_heldout",
        perturbation_id="CTRL",
        moa_family="CTRL",
        probs=(0.25, 0.25, 0.25, 0.25),
        is_control=True,
    )
    sneaky_pair = WithinPlatformContrastPair(
        cohort_id=test_samples[1].cohort_id,
        cell_context=test_samples[1].cell_context,
        platform=test_samples[1].platform,
        gene_id=test_samples[1].gene_id,
        treated=test_samples[1],
        control=locked_ctrl,
    )
    ds_sneaky_pair = Stage2Dataset(test_ds.samples, (*test_ds.contrast_pairs, sneaky_pair))
    with pytest.raises(ValueError):
        evaluate_gate_gs2(
            test_dataset=ds_sneaky_pair,
            predictions_by_model=preds_pass,
            primary_model_name="IsoGemmaCisTrans",
            split_guard=guard,
            checkpoint_path=ckpt_path,
            checkpoint_sha256=ckpt_sha,
            split_name="test",
        )
