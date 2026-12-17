"""Blind contract tests for `read2iso.stage2.lora_train` (`M14.5-T4`).

Written strictly from public `.pyi` stubs (`lora_train.pyi`, `encode_perturb.pyi`,
`guards.pyi`, `data.pyi`, `features.pyi`, `model.pyi`, `backbones.pyi`) and
`docs/milestones/M14.5-stage2c-scaling.md` without reading any `src/**/*.py` implementation.
"""

from __future__ import annotations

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
from read2iso.stage2.backbones import (
    CisTrunkConfig,
    LoRAConfig,
    TransBackboneConfig,
)
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2Dataset,
    WithinPlatformContrastPair,
    build_within_platform_contrasts,
)
from read2iso.stage2.encode_perturb import MultiAxisSplitPolicy
from read2iso.stage2.features import (
    CachedEmbeddingStore,
    build_perturbation_descriptors,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage2.lora_train import (
    DEFAULT_CELLGEMMA_MODEL_ID,
    DEFAULT_LORA_TARGET_MODULES,
    GPU_TIER_ORDER,
    LORA_ADAPTER_SCHEMA_VERSION,
    CellGemmaPromptSpec,
    ContrastBatchPlan,
    EndToEndLoRAConfig,
    EndToEndLoRARunReport,
    EndToEndLoRATrainer,
    LoRAAdapterManifest,
    LoRAEpochMetrics,
    build_cellgemma_prompt_specs,
    build_contrast_balanced_batches,
    compute_swap_invariant_delta_j_loss,
    export_lora_adapted_trans_store,
    format_cellgemma_perturbation_prompt,
    load_lora_adapter_weights,
    save_lora_adapter_weights,
)
from read2iso.stage2.model import (
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    PlatformNuisanceConfig,
    audit_swap_equivariance,
    load_stage2_checkpoint,
)

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))


def _build_split_guard(tmp_path: Path) -> Stage2SplitGuard:
    datasets = (
        DatasetRecord(
            cohort_id="encode_rbp_kd",
            title="ENCODE RBP KD",
            citation_id="encode2020",
            access_status="PUBLIC_VERIFIED",
            accessions=("ENCSR000TST",),
            repository="ENCODE",
            platforms=("ILLUMINA_SR",),
            modalities=("short_read_rna",),
            organism="Homo sapiens",
            n_samples=6,
            n_perturbations=3,
            license_note="CC-BY-4.0",
            provenance_url="https://www.encodeproject.org/",
        ),
    )
    samples = (
        PerturbationSample(
            sample_id="s_train_ctrl",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_train_treat",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="HNRNPC",
            moa_family="RBP_HNRNP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_treat",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="PCBP2",
            moa_family="RBP_PCBP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_test_heldout",
            cohort_id="encode_rbp_kd",
            cell_context="K562",
            perturbation_id="TARDBP",
            moa_family="RBP_TDP43",
            platform="ILLUMINA_SR",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="PERT_LOCKED",
            moa_family="MOA_LOCKED",
            platform="ILLUMINA_SR",
            chromosomes=("chr8", "chr9", "chr18"),
            gene_ids=("ENSG00000800008", "ENSG00000800009", "ENSG00000800018"),
            is_control=False,
        ),
    )
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset(M02_REPORTING_GENES),
        heldout_cell_contexts=frozenset({"K562"}),
        heldout_perturbations=frozenset({"TARDBP"}),
        heldout_moa_families=frozenset({"RBP_TDP43"}),
        val_fraction=0.35,
        seed=17,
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
    manifest_path = tmp_path / "m145_lora_manifest.json"
    save_manifest(manifest_path, manifest)
    gene_chromosomes = {
        "ENSG00000001001": "chr1",
        "ENSG00000001002": "chr2",
        "ENSG00000001003": "chr3",
        "ENSG00000001004": "chr4",
        "ENSG00000800008": "chr8",
        "ENSG00000800009": "chr9",
        "ENSG00000800018": "chr18",
    }
    return Stage2SplitGuard.from_manifest(manifest_path, gene_chromosomes=gene_chromosomes)


def _make_sample(
    *,
    sample_id: str,
    gene_id: str = "ENSG00000001001",
    cohort_id: str = "encode_rbp_kd",
    cell_context: str = "HepG2",
    perturbation_id: str = "HNRNPC",
    moa_family: str = "RBP_HNRNP",
    platform: str = "ILLUMINA_SR",
    batch_id: str = "batch_0",
    is_control: bool = False,
    isoform_probs: tuple[float, ...] = (0.55, 0.25, 0.12, 0.08),
    anchor_logits: tuple[float, ...] | None = None,
    n_reads: int = 32,
    m_sites: int = 2,
    cis_in_dim: int = 6,
    iso_in_dim: int = 4,
    unk_in_dim: int = 4,
    identifiability_weight: float = 1.0,
    seed: int = 13,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(isoform_probs)
    probs = np.asarray(isoform_probs, dtype=np.float64)
    probs = probs / probs.sum()

    counts = np.maximum(1, np.round(probs * n_reads).astype(int))
    rows: list[np.ndarray] = []
    for k, cnt in enumerate(counts):
        for _ in range(int(cnt)):
            row = np.full(k_total, 0.04 / max(k_total - 1, 1), dtype=np.float64)
            row[k] = 0.96
            rows.append(row)
    dense = np.vstack(rows)
    lik = ReadLikelihoods(
        gene_id=gene_id,
        sample_id=sample_id,
        time=0.0,
        replicate=0,
        a=sparse.csr_matrix(dense),
    )
    ident = compute_design_identifiability(lik, gene_id=gene_id)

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
        c0 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64)
        c1 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64)
        pair_dist = np.full((len(active_pairs),), 250.0, dtype=np.float64)
    else:
        b_tilde = np.zeros((k_total, 0), dtype=np.float64)
        active_pairs = ()
        c0 = np.zeros((0, cis_in_dim), dtype=np.float64)
        c1 = np.zeros((0, cis_in_dim), dtype=np.float64)
        pair_dist = np.zeros((0,), dtype=np.float64)

    iso_feat = rng.normal(0.0, 0.35, size=(k_total, iso_in_dim)).astype(np.float64)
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
        transcript_ids=tuple(f"ENST_{gene_id}_{i}" for i in range(k_total)),
        has_unk=False,
        likelihoods=lik,
        identifiability=ident,
        identifiability_weight=identifiability_weight,
        anchor_logits=anchor,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=c0,
        site_choice1_features=c1,
        pair_distances=pair_dist,
        isoform_features=iso_feat,
        unk_features=unk_feat,
        is_mode_b_expanded=False,
    )


def _make_compact_model(
    *,
    state_dim: int = 6,
    pert_dim: int = 6,
    z_trans_dim: int = 6,
    cis_in_dim: int = 6,
    hidden_dim: int = 8,
    iso_in_dim: int = 4,
    unk_in_dim: int = 4,
    seed: int = 29,
) -> IsoGemmaCisTrans:
    cfg = IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(
            model_id=DEFAULT_CELLGEMMA_MODEL_ID,
            mode="compact_proxy",
            state_dim=state_dim,
            pert_dim=pert_dim,
            hidden_dim=10,
            z_trans_dim=z_trans_dim,
            n_layers=1,
            lora=LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        cis=CisTrunkConfig(
            model_id="johahi/flashzoi-replicate-0",
            mode="compact_proxy",
            cis_in_dim=cis_in_dim,
            hidden_dim=hidden_dim,
            n_layers=1,
            n_heads=2,
            z_trans_dim=z_trans_dim,
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        nuisance=PlatformNuisanceConfig(
            n_platforms=4,
            n_batches=8,
            embed_dim=4,
            nuisance_max_abs=1.0,
            l2_weight=1e-2,
        ),
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
        h_max=4.0,
        j_max=2.0,
        unk_max=2.0,
        pair_rank=4,
    )
    return IsoGemmaCisTrans(cfg, dtype=torch.float64)


def _swap_sites(
    sample: GeneLayerBSample,
    pred_delta_j: torch.Tensor,
    sites: tuple[int, ...],
) -> tuple[GeneLayerBSample, torch.Tensor]:
    """Apply simultaneous `0 <-> 1` site-label swaps at `sites` to both sample and `pred_delta_j`."""
    site_set = set(sites)
    b_tilde = sample.b_tilde.copy()
    c0 = sample.site_choice0_features.copy()
    c1 = sample.site_choice1_features.copy()
    for m in site_set:
        b_tilde[:, m] = -b_tilde[:, m]
        c0[m], c1[m] = sample.site_choice1_features[m].copy(), sample.site_choice0_features[m].copy()

    signs = []
    for m, mp in sample.active_pairs:
        s = (-1.0 if m in site_set else 1.0) * (-1.0 if mp in site_set else 1.0)
        signs.append(s)
    sign_tensor = torch.tensor(signs, dtype=pred_delta_j.dtype, device=pred_delta_j.device)
    swapped_sample = replace(
        sample,
        b_tilde=b_tilde,
        site_choice0_features=c0,
        site_choice1_features=c1,
    )
    swapped_delta_j = (pred_delta_j.detach() * sign_tensor).clone().requires_grad_(pred_delta_j.requires_grad)
    return swapped_sample, swapped_delta_j


# ---------------------------------------------------------------------------
# 1. EndToEndLoRAConfig validation & constants
# ---------------------------------------------------------------------------


def test_lora_constants_and_config_validation() -> None:
    assert isinstance(LORA_ADAPTER_SCHEMA_VERSION, int) and LORA_ADAPTER_SCHEMA_VERSION >= 1
    assert DEFAULT_CELLGEMMA_MODEL_ID == "google/cellgemma-e4b"
    assert len(DEFAULT_LORA_TARGET_MODULES) >= 1
    assert GPU_TIER_ORDER[0] == "H100"

    cfg = EndToEndLoRAConfig()
    assert cfg.allow_training_on_eval_only_outputs is False

    # Rejects eval-only training override
    with pytest.raises(ValueError):
        EndToEndLoRAConfig(allow_training_on_eval_only_outputs=True)

    # Rejects invalid numeric bounds
    invalid_kwargs: list[dict[str, object]] = [
        {"epochs": 0},
        {"contrasts_per_batch": 0},
        {"grad_accum_steps": 0},
        {"lora_learning_rate": 0.0},
        {"lora_learning_rate": -1e-4},
        {"head_learning_rate": 0.0},
        {"weight_decay": -0.01},
        {"warmup_steps": -1},
        {"max_grad_norm": 0.0},
        {"contrast_weight": -0.1},
        {"delta_j_weight": -0.1},
        {"nuisance_l2_weight": -0.1},
        {"lora_rank": 0},
        {"lora_alpha": 0.0},
        {"lora_dropout": -0.1},
        {"lora_dropout": 1.0},
        {"lora_target_modules": ()},
        {"eval_every_epochs": 0},
        {"early_stop_patience": 0},
        {"swap_tol": 0.0},
    ]
    for kwargs in invalid_kwargs:
        with pytest.raises(ValueError):
            EndToEndLoRAConfig(**kwargs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. format_cellgemma_perturbation_prompt & build_cellgemma_prompt_specs
# ---------------------------------------------------------------------------


def test_cellgemma_prompts_and_specs_control_identity_invariant() -> None:
    p_ctrl_1 = format_cellgemma_perturbation_prompt("HepG2", "CTRL", "CTRL", is_control=True)
    p_ctrl_2 = format_cellgemma_perturbation_prompt("HepG2", "NT_GUIDE", "CTRL", is_control=True)
    p_kd = format_cellgemma_perturbation_prompt("HepG2", "HNRNPC", "RBP_HNRNP", is_control=False)

    assert p_ctrl_1 == p_ctrl_2
    assert p_kd != p_ctrl_1
    assert "HepG2" in p_kd
    assert "HNRNPC" in p_kd

    s_ctrl = _make_sample(sample_id="s_ctrl", is_control=True, cell_context="HepG2")
    s_kd = _make_sample(
        sample_id="s_kd",
        is_control=False,
        cell_context="HepG2",
        perturbation_id="HNRNPC",
        moa_family="RBP_HNRNP",
    )
    specs = build_cellgemma_prompt_specs((s_ctrl, s_kd))
    assert set(specs) == {"s_ctrl", "s_kd"}
    assert isinstance(specs["s_ctrl"], CellGemmaPromptSpec)

    # Exact control identity invariant
    assert specs["s_ctrl"].is_control is True
    assert specs["s_ctrl"].prompt_text == specs["s_ctrl"].control_prompt_text

    # Non-control differs from its control prompt and shares the same cell-context control prompt
    assert specs["s_kd"].is_control is False
    assert specs["s_kd"].prompt_text != specs["s_kd"].control_prompt_text
    assert specs["s_kd"].control_prompt_text == specs["s_ctrl"].control_prompt_text


# ---------------------------------------------------------------------------
# 3. build_contrast_balanced_batches (bijection, determinism, RBP diversity)
# ---------------------------------------------------------------------------


def test_build_contrast_balanced_batches_bijection_determinism_and_diversity() -> None:
    rbps = ("HNRNPC", "PTBP1", "RBFOX2", "U2AF1")
    genes = ("ENSG00000001001", "ENSG00000001002", "ENSG00000001003")

    samples: list[GeneLayerBSample] = []
    for gi, gid in enumerate(genes):
        samples.append(
            _make_sample(
                sample_id="ctrl_hepg2",
                gene_id=gid,
                is_control=True,
                seed=100 + gi,
            )
        )
        for ri, rbp in enumerate(rbps):
            samples.append(
                _make_sample(
                    sample_id=f"kd_{rbp}",
                    gene_id=gid,
                    perturbation_id=rbp,
                    moa_family=f"MOA_{rbp}",
                    is_control=False,
                    seed=200 + gi * 10 + ri,
                )
            )
    pairs = build_within_platform_contrasts(samples)
    assert len(pairs) == len(rbps) * len(genes) == 12

    plan_a = build_contrast_balanced_batches(pairs, contrasts_per_batch=4, seed=42, epoch=0)
    plan_b = build_contrast_balanced_batches(pairs, contrasts_per_batch=4, seed=42, epoch=0)
    plan_epoch1 = build_contrast_balanced_batches(pairs, contrasts_per_batch=4, seed=42, epoch=1)

    assert isinstance(plan_a, ContrastBatchPlan)
    assert plan_a.epoch == 0
    assert plan_a.n_unique_rbps == 4
    assert plan_a.n_unique_genes == 3

    # Determinism by (seed, epoch)
    keys_a = [[(p.treated.sample_id, p.gene_id) for p in batch] for batch in plan_a.batches]
    keys_b = [[(p.treated.sample_id, p.gene_id) for p in batch] for batch in plan_b.batches]
    keys_e1 = [[(p.treated.sample_id, p.gene_id) for p in batch] for batch in plan_epoch1.batches]
    assert keys_a == keys_b
    assert keys_a != keys_e1

    # Exact bijection: every input pair appears exactly once
    flat_a: list[WithinPlatformContrastPair] = [p for batch in plan_a.batches for p in batch]
    assert len(flat_a) == len(pairs)
    assert {(p.treated.sample_id, p.control.sample_id, p.gene_id) for p in flat_a} == {
        (p.treated.sample_id, p.control.sample_id, p.gene_id) for p in pairs
    }

    # RBP round-robin diversity: each batch of size 4 with 4 balanced RBPs has all 4 distinct RBPs
    assert len(plan_a.batches) == 3
    for batch in plan_a.batches:
        assert len(batch) == 4
        batch_rbps = {p.treated.perturbation_id for p in batch}
        assert len(batch_rbps) == 4


# ---------------------------------------------------------------------------
# 4. compute_swap_invariant_delta_j_loss (zero-gates, <1e-12 swap invariance, grads)
# ---------------------------------------------------------------------------


def test_compute_swap_invariant_delta_j_loss_zero_gates() -> None:
    # Gate 1: identifiability_weight == 0.0 -> exact 0.0 + zero grad
    s_zero_w = _make_sample(sample_id="s_zw", identifiability_weight=0.0, m_sites=2)
    pred_1 = torch.tensor([0.8], dtype=torch.float64, requires_grad=True)
    loss_1 = compute_swap_invariant_delta_j_loss(pred_1, s_zero_w)
    assert float(loss_1.item()) == 0.0
    loss_1.backward()
    assert pred_1.grad is None or float(pred_1.grad.abs().max().item()) == 0.0

    # Gate 2: active_pairs empty -> exact 0.0 + zero grad
    s_no_pairs = replace(_make_sample(sample_id="s_np", m_sites=2), active_pairs=(), pair_distances=np.zeros((0,)))
    pred_2 = torch.zeros((0,), dtype=torch.float64, requires_grad=True)
    loss_2 = compute_swap_invariant_delta_j_loss(pred_2, s_no_pairs)
    assert float(loss_2.item()) == 0.0

    # Gate 3: k_known < 4 -> exact 0.0 + zero grad
    s_small_k = _make_sample(
        sample_id="s_k2",
        isoform_probs=(0.7, 0.3),
        m_sites=2,
    )
    pred_3 = torch.tensor([0.9], dtype=torch.float64, requires_grad=True)
    loss_3 = compute_swap_invariant_delta_j_loss(pred_3, s_small_k)
    assert float(loss_3.item()) == 0.0
    loss_3.backward()
    assert pred_3.grad is None or float(pred_3.grad.abs().max().item()) == 0.0


def test_compute_swap_invariant_delta_j_loss_exact_swap_invariance_and_gradient() -> None:
    # Use M_sites=3, K_known=8 (2^3) so we have 3 active pairs: (0,1), (0,2), (1,2)
    # Non-uniform asymmetric probs & anchor so obs_delta_j != 0
    probs_8 = (0.35, 0.05, 0.12, 0.18, 0.04, 0.14, 0.07, 0.05)
    anchor_8 = (0.5, -0.3, 0.2, -0.4, 0.1, 0.3, -0.2, -0.2)
    sample = _make_sample(
        sample_id="s_m3",
        isoform_probs=probs_8,
        anchor_logits=anchor_8,
        n_reads=80,
        m_sites=3,
        seed=77,
    )
    assert sample.b_tilde.shape == (8, 3)
    assert sample.active_pairs == ((0, 1), (0, 2), (1, 2))

    # Positive gradient w.r.t. pred_delta_j when pred_delta_j > obs_delta_j
    pred_hi = torch.tensor([5.0, 5.0, 5.0], dtype=torch.float64, requires_grad=True)
    loss_hi = compute_swap_invariant_delta_j_loss(pred_hi, sample)
    assert float(loss_hi.item()) > 0.0
    loss_hi.backward()
    assert pred_hi.grad is not None
    assert torch.all(pred_hi.grad > 0.0)

    # Arbitrary non-trivial pred_delta_j for swap-invariance tests
    pred_base = torch.tensor([0.65, -0.42, 0.31], dtype=torch.float64, requires_grad=True)
    loss_base = compute_swap_invariant_delta_j_loss(pred_base, sample)
    loss_base.backward()
    assert pred_base.grad is not None
    grad_base = pred_base.grad.detach().clone()

    # 1. Single-site swaps for every site m in {0, 1, 2}
    for m in (0, 1, 2):
        swapped_s, swapped_pred = _swap_sites(sample, pred_base, (m,))
        loss_sw = compute_swap_invariant_delta_j_loss(swapped_pred, swapped_s)
        assert abs(float(loss_sw.item()) - float(loss_base.item())) < 1e-12
        loss_sw.backward()
        assert swapped_pred.grad is not None
        expected_signs = torch.tensor(
            [(-1.0 if m in pair else 1.0) for pair in sample.active_pairs],
            dtype=torch.float64,
        )
        assert torch.allclose(swapped_pred.grad, grad_base * expected_signs, atol=1e-12, rtol=0.0)

    # 2. Simultaneous multi-site swaps: (0, 1), (0, 2), (1, 2), and (0, 1, 2)
    for subset in ((0, 1), (0, 2), (1, 2), (0, 1, 2)):
        swapped_s, swapped_pred = _swap_sites(sample, pred_base, subset)
        loss_sw = compute_swap_invariant_delta_j_loss(swapped_pred, swapped_s)
        assert abs(float(loss_sw.item()) - float(loss_base.item())) < 1e-12

    # 3. Pair reversal & site-index permutation invariance:
    # (a) Reversing active_pairs ordering with matching reversed pred_delta_j
    rev_order_pairs = tuple(reversed(sample.active_pairs))
    rev_order_dist = sample.pair_distances[::-1].copy()
    rev_order_sample = replace(sample, active_pairs=rev_order_pairs, pair_distances=rev_order_dist)
    rev_order_pred = torch.flip(pred_base.detach(), dims=[0]).clone().requires_grad_(True)
    loss_rev_order = compute_swap_invariant_delta_j_loss(rev_order_pred, rev_order_sample)
    assert abs(float(loss_rev_order.item()) - float(loss_base.item())) < 1e-12

    # (b) Permuting sites 0 <-> 1 reverses pair (0, 1) -> (1, 0) (kept canonical as (0, 1))
    #     and swaps pairs (0, 2) <-> (1, 2) while preserving 0 <= m < mp < M_sites.
    perm_idx = [1, 0, 2]
    perm_sample = replace(
        sample,
        b_tilde=sample.b_tilde[:, perm_idx].copy(),
        site_choice0_features=sample.site_choice0_features[perm_idx].copy(),
        site_choice1_features=sample.site_choice1_features[perm_idx].copy(),
        active_pairs=((0, 1), (1, 2), (0, 2)),
    )
    loss_perm = compute_swap_invariant_delta_j_loss(
        pred_base.detach().clone().requires_grad_(True), perm_sample
    )
    assert abs(float(loss_perm.item()) - float(loss_base.item())) < 1e-12


# ---------------------------------------------------------------------------
# 5. save_lora_adapter_weights & load_lora_adapter_weights
# ---------------------------------------------------------------------------


def test_save_and_load_lora_adapter_weights_license_tamper_and_roundtrip(tmp_path: Path) -> None:
    model = _make_compact_model(seed=31)
    # Set non-zero LoRA weights so round-trip checks non-trivial values
    with torch.no_grad():
        for name, param in model.trans_backbone.named_parameters():
            if param.requires_grad:
                param.add_(0.123456789)
                assert name  # silence unused

    # Rejects eval-only models (AlphaGenome, AlphaFold 3)
    for bad_id in ("AlphaGenome", "google/alphagenome", "AlphaGenome Atlas", "AlphaFold 3"):
        with pytest.raises(ValueError):
            save_lora_adapter_weights(
                tmp_path / "bad_adapter.pt",
                model,
                base_model_id=bad_id,
                lora_rank=2,
                lora_alpha=4.0,
                target_modules=("q_proj", "v_proj"),
            )

    adapter_path = tmp_path / "cellgemma_lora.pt"
    manifest = save_lora_adapter_weights(
        adapter_path,
        model,
        base_model_id=DEFAULT_CELLGEMMA_MODEL_ID,
        lora_rank=2,
        lora_alpha=4.0,
        target_modules=("q_proj", "v_proj"),
        metadata={"milestone": "M14.5"},
    )
    assert isinstance(manifest, LoRAAdapterManifest)
    assert manifest.schema_version == LORA_ADAPTER_SCHEMA_VERSION
    assert manifest.base_model_id == DEFAULT_CELLGEMMA_MODEL_ID
    assert manifest.lora_rank == 2
    assert manifest.lora_alpha == pytest.approx(4.0)
    assert manifest.adapter_param_count > 0
    assert len(manifest.adapter_sha256) == 64

    # Clean weights_only=True round-trip
    loaded_state, loaded_manifest = load_lora_adapter_weights(
        adapter_path,
        expected_sha256=manifest.adapter_sha256,
        map_location="cpu",
    )
    assert loaded_manifest.adapter_sha256 == manifest.adapter_sha256
    assert len(loaded_state) > 0

    model_state = model.state_dict()
    for key, tensor in loaded_state.items():
        if key in model_state:
            assert torch.equal(tensor.cpu(), model_state[key].cpu())

    # Wrong expected_sha256 MUST fail
    with pytest.raises(ValueError):
        load_lora_adapter_weights(adapter_path, expected_sha256="0" * 64)

    # Byte tampering MUST fail SHA-256 verification
    raw_bytes = bytearray(adapter_path.read_bytes())
    raw_bytes[-1] ^= 0xFF
    adapter_path.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError):
        load_lora_adapter_weights(adapter_path)


# ---------------------------------------------------------------------------
# 6. export_lora_adapted_trans_store
# ---------------------------------------------------------------------------


def test_export_lora_adapted_trans_store_zero_control_nonzero_pert_and_roundtrip(
    tmp_path: Path,
) -> None:
    model = _make_compact_model(seed=37)
    # Give LoRA adapters non-zero B weights so perturbed samples produce non-zero z_trans
    with torch.no_grad():
        for param in model.trans_backbone.trainable_parameters():
            param.fill_(0.25)

    s_ctrl = _make_sample(sample_id="s_ctrl", is_control=True, cell_context="HepG2")
    s_kd1 = _make_sample(
        sample_id="s_kd_hnrnpc",
        is_control=False,
        cell_context="HepG2",
        perturbation_id="HNRNPC",
        moa_family="RBP_HNRNP",
    )
    s_kd2 = _make_sample(
        sample_id="s_kd_ptbp1",
        is_control=False,
        cell_context="HepG2",
        perturbation_id="PTBP1",
        moa_family="RBP_PTBP",
    )
    descriptors = build_perturbation_descriptors((s_ctrl, s_kd1, s_kd2), state_dim=6, pert_dim=6)

    out_path = tmp_path / "adapted_trans_store.npz"
    store = export_lora_adapted_trans_store(model, descriptors, output_path=out_path)
    assert isinstance(store, CachedEmbeddingStore)
    assert out_path.exists()

    # Exact 0.0 vector for control sample
    vec_ctrl = store.get("s_ctrl")
    assert np.all(np.isfinite(vec_ctrl))
    assert float(np.max(np.abs(vec_ctrl))) == 0.0

    # Non-zero finite vectors for perturbed samples
    for sid in ("s_kd_hnrnpc", "s_kd_ptbp1"):
        vec = store.get(sid)
        assert np.all(np.isfinite(vec))
        assert float(np.linalg.norm(vec)) > 0.0

    # Atomic save/load round-trip equality with SHA-256 verification
    reloaded = CachedEmbeddingStore.load(out_path, expected_sha256=store.manifest.weights_sha256)
    assert reloaded.keys() == store.keys()
    for key in store.keys():
        assert np.array_equal(reloaded.get(key), store.get(key))


# ---------------------------------------------------------------------------
# 7. EndToEndLoRATrainer (diff LRs, frozen base, overlap guard, val no-nuisance,
#    zero_delta_j, atomic ckpt+adapter, post-train <1e-12 CPU float64 swap audit)
# ---------------------------------------------------------------------------


def _build_train_val_datasets() -> tuple[Stage2Dataset, Stage2Dataset]:
    train_samples = [
        _make_sample(
            sample_id="tr_ctrl",
            gene_id="ENSG00000001001",
            is_control=True,
            isoform_probs=(0.70, 0.15, 0.10, 0.05),
            anchor_logits=(0.9, -0.1, -0.3, -0.5),
            seed=1,
        ),
        _make_sample(
            sample_id="tr_hnrnpc",
            gene_id="ENSG00000001001",
            perturbation_id="HNRNPC",
            moa_family="RBP_HNRNP",
            is_control=False,
            isoform_probs=(0.15, 0.55, 0.20, 0.10),
            anchor_logits=(0.9, -0.1, -0.3, -0.5),
            seed=2,
        ),
        _make_sample(
            sample_id="tr_ptbp1",
            gene_id="ENSG00000001001",
            perturbation_id="PTBP1",
            moa_family="RBP_PTBP",
            is_control=False,
            isoform_probs=(0.20, 0.15, 0.50, 0.15),
            anchor_logits=(0.9, -0.1, -0.3, -0.5),
            seed=3,
        ),
        _make_sample(
            sample_id="tr_ctrl",
            gene_id="ENSG00000001002",
            is_control=True,
            isoform_probs=(0.60, 0.20, 0.12, 0.08),
            anchor_logits=(0.7, 0.0, -0.3, -0.4),
            seed=4,
        ),
        _make_sample(
            sample_id="tr_hnrnpc",
            gene_id="ENSG00000001002",
            perturbation_id="HNRNPC",
            moa_family="RBP_HNRNP",
            is_control=False,
            isoform_probs=(0.10, 0.60, 0.18, 0.12),
            anchor_logits=(0.7, 0.0, -0.3, -0.4),
            seed=5,
        ),
    ]
    val_samples = [
        _make_sample(
            sample_id="va_ctrl",
            gene_id="ENSG00000001001",
            is_control=True,
            isoform_probs=(0.70, 0.15, 0.10, 0.05),
            anchor_logits=(0.9, -0.1, -0.3, -0.5),
            seed=6,
        ),
        _make_sample(
            sample_id="va_pcbp2",
            gene_id="ENSG00000001001",
            perturbation_id="PCBP2",
            moa_family="RBP_PCBP",
            is_control=False,
            isoform_probs=(0.25, 0.45, 0.20, 0.10),
            anchor_logits=(0.9, -0.1, -0.3, -0.5),
            seed=7,
        ),
    ]
    return (
        Stage2Dataset(train_samples, build_within_platform_contrasts(train_samples)),
        Stage2Dataset(val_samples, build_within_platform_contrasts(val_samples)),
    )


def test_end_to_end_lora_trainer_fit_diff_lr_frozen_base_checkpoints_and_swap(
    tmp_path: Path,
) -> None:
    guard = _build_split_guard(tmp_path)
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}),
        val_rbps=frozenset({"PCBP2", "U2AF2"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )
    train_ds, val_ds = _build_train_val_datasets()
    train_desc = build_perturbation_descriptors(train_ds.samples, state_dim=6, pert_dim=6)
    val_desc = build_perturbation_descriptors(val_ds.samples, state_dim=6, pert_dim=6)

    model = _make_compact_model(seed=41)

    # Snapshot frozen base params & trainable LoRA/head params before training
    frozen_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if not param.requires_grad
    }
    trans_trainable_before = {
        name: param.detach().clone()
        for name, param in model.trans_backbone.named_parameters()
        if param.requires_grad
    }
    head_trainable_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and not name.startswith("trans_backbone.")
    }
    assert len(frozen_before) > 0
    assert len(trans_trainable_before) > 0
    assert len(head_trainable_before) > 0

    ckpt_dir = tmp_path / "lora_ckpts"
    cfg = EndToEndLoRAConfig(
        epochs=2,
        contrasts_per_batch=2,
        grad_accum_steps=1,
        lora_learning_rate=5e-3,
        head_learning_rate=2e-2,
        weight_decay=0.0,
        warmup_steps=0,
        max_grad_norm=5.0,
        contrast_weight=0.5,
        delta_j_weight=0.25,
        nuisance_l2_weight=1e-2,
        lora_rank=2,
        lora_alpha=4.0,
        lora_dropout=0.0,
        lora_target_modules=("q_proj", "v_proj"),
        device="cpu",
        dtype="float64",
        seed=42,
        eval_every_epochs=1,
        early_stop_patience=5,
        include_nuisance_in_train=True,
        zero_delta_j=False,
        verify_swap_after_train=True,
        swap_tol=1e-12,
        checkpoint_dir=str(ckpt_dir),
        allow_training_on_eval_only_outputs=False,
    )

    trainer = EndToEndLoRATrainer(model, cfg, split_guard=guard, policy=policy)
    report = trainer.fit(
        train_ds,
        val_ds,
        train_descriptors=train_desc,
        val_descriptors=val_desc,
        run_id="m145_t4_test_run",
        gpu_tier="CPU",
    )

    assert isinstance(report, EndToEndLoRARunReport)
    assert len(report.history) == 2
    assert all(m.all_finite for m in report.history)
    assert report.lora_param_count > 0
    assert report.head_param_count > 0
    assert report.frozen_param_count > 0

    # Differential learning rates applied
    assert report.history[0].lora_lr != report.history[0].head_lr

    # Frozen base weights MUST remain bit-identical
    for name, before_tensor in frozen_before.items():
        after_tensor = dict(model.named_parameters())[name].detach()
        assert torch.equal(before_tensor, after_tensor), f"Frozen param mutated: {name}"

    # Trainable LoRA params AND head params MUST update
    trans_deltas = [
        float((dict(model.trans_backbone.named_parameters())[k].detach() - v).abs().max().item())
        for k, v in trans_trainable_before.items()
    ]
    head_deltas = [
        float((dict(model.named_parameters())[k].detach() - v).abs().max().item())
        for k, v in head_trainable_before.items()
    ]
    assert max(trans_deltas) > 0.0
    assert max(head_deltas) > 0.0

    # Atomic checkpoint + LoRA adapter persisted with SHA-256 and load cleanly
    assert report.checkpoint_path is not None and report.checkpoint_sha256 is not None
    assert report.adapter_path is not None and report.adapter_sha256 is not None
    assert Path(report.checkpoint_path).exists()
    assert Path(report.adapter_path).exists()

    reloaded_model, ckpt_manifest = load_stage2_checkpoint(
        report.checkpoint_path, expected_sha256=report.checkpoint_sha256, map_location="cpu"
    )
    assert ckpt_manifest.state_sha256 == report.checkpoint_sha256
    loaded_adapter, adapter_manifest = load_lora_adapter_weights(
        report.adapter_path, expected_sha256=report.adapter_sha256, map_location="cpu"
    )
    assert adapter_manifest.adapter_sha256 == report.adapter_sha256
    assert len(loaded_adapter) > 0

    # Post-training CPU float64 < 1e-12 swap equivariance audit
    assert report.swap_report is not None
    assert report.swap_report.passed is True
    assert report.swap_report.max_overall_err < 1e-12

    # Independent audit on reloaded model in CPU float64
    probe_sample = val_ds.samples[1]
    probe_desc = val_desc[probe_sample.sample_id]
    ext_swap = audit_swap_equivariance(
        reloaded_model.to(dtype=torch.float64),
        probe_sample,
        torch.as_tensor(probe_desc.cell_state_vector, dtype=torch.float64),
        torch.as_tensor(probe_desc.pert_vector, dtype=torch.float64),
        tol=1e-12,
    )
    assert ext_swap.passed is True
    assert ext_swap.max_overall_err < 1e-12


def test_end_to_end_lora_trainer_rejects_train_val_rbp_overlap_and_d037_leak(
    tmp_path: Path,
) -> None:
    guard = _build_split_guard(tmp_path)
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}),
        val_rbps=frozenset({"PCBP2", "U2AF2"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )
    train_ds, _ = _build_train_val_datasets()

    # Construct val dataset with overlapping RBP "HNRNPC" (also in train_ds)
    leaked_val_samples = [
        _make_sample(sample_id="va_ctrl", gene_id="ENSG00000001001", is_control=True),
        _make_sample(
            sample_id="va_overlap",
            gene_id="ENSG00000001001",
            perturbation_id="hnrnpc-human",
            moa_family="RBP_HNRNP",
            is_control=False,
        ),
    ]
    leaked_val_ds = Stage2Dataset(
        leaked_val_samples, build_within_platform_contrasts(leaked_val_samples)
    )
    train_desc = build_perturbation_descriptors(train_ds.samples, state_dim=6, pert_dim=6)
    val_desc = build_perturbation_descriptors(leaked_val_ds.samples, state_dim=6, pert_dim=6)

    cfg = EndToEndLoRAConfig(
        epochs=1,
        contrasts_per_batch=2,
        device="cpu",
        dtype="float64",
        allow_training_on_eval_only_outputs=False,
    )
    trainer = EndToEndLoRATrainer(_make_compact_model(seed=43), cfg, split_guard=guard, policy=policy)
    with pytest.raises(ValueError):
        trainer.fit(
            train_ds,
            leaked_val_ds,
            train_descriptors=train_desc,
            val_descriptors=val_desc,
        )

    # D037-locked gene (chr8) in train MUST also be rejected
    locked_train_samples = [
        _make_sample(sample_id="tr_c", gene_id="ENSG00000800008", is_control=True),
        _make_sample(
            sample_id="tr_t", gene_id="ENSG00000800008", perturbation_id="HNRNPC", is_control=False
        ),
    ]
    locked_train_ds = Stage2Dataset(
        locked_train_samples, build_within_platform_contrasts(locked_train_samples)
    )
    _, clean_val_ds = _build_train_val_datasets()
    with pytest.raises(ValueError):
        trainer.fit(
            locked_train_ds,
            clean_val_ds,
            train_descriptors=build_perturbation_descriptors(
                locked_train_ds.samples, state_dim=6, pert_dim=6
            ),
            val_descriptors=build_perturbation_descriptors(
                clean_val_ds.samples, state_dim=6, pert_dim=6
            ),
        )


def test_end_to_end_lora_trainer_val_ignores_nuisance_and_supports_zero_delta_j(
    tmp_path: Path,
) -> None:
    guard = _build_split_guard(tmp_path)
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}),
        val_rbps=frozenset({"PCBP2", "U2AF2"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )
    train_ds, val_ds = _build_train_val_datasets()
    train_desc = build_perturbation_descriptors(train_ds.samples, state_dim=6, pert_dim=6)
    val_desc = build_perturbation_descriptors(val_ds.samples, state_dim=6, pert_dim=6)

    # 1. Verify val evaluation strictly uses include_nuisance=False
    model = _make_compact_model(seed=47)
    cfg = EndToEndLoRAConfig(
        epochs=1,
        contrasts_per_batch=2,
        device="cpu",
        dtype="float64",
        zero_delta_j=True,
        verify_swap_after_train=True,
        swap_tol=1e-12,
        allow_training_on_eval_only_outputs=False,
    )
    trainer = EndToEndLoRATrainer(model, cfg, split_guard=guard, policy=policy)
    m_before = trainer.evaluate_split(val_ds, val_desc, epoch=0)
    assert isinstance(m_before, LoRAEpochMetrics)

    # Perturb all nuisance_head weights aggressively -> val metrics with default include_nuisance=False MUST be identical
    with torch.no_grad():
        for param in model.nuisance_head.parameters():
            param.fill_(0.85)
    m_after = trainer.evaluate_split(val_ds, val_desc, epoch=0)
    assert m_after.val_total_loss == pytest.approx(m_before.val_total_loss, abs=1e-12)
    assert m_after.val_read_nll == pytest.approx(m_before.val_read_nll, abs=1e-12)
    assert m_after.val_mean_jsd == pytest.approx(m_before.val_mean_jsd, abs=1e-12)

    # 2. Verify zero_delta_j=True ablation runs cleanly with zero train_delta_j_loss and <1e-12 swap audit
    report_j0 = trainer.fit(
        train_ds,
        val_ds,
        train_descriptors=train_desc,
        val_descriptors=val_desc,
        run_id="m145_j0_ablation",
        gpu_tier="CPU",
    )
    assert report_j0.config.zero_delta_j is True
    assert all(m.all_finite for m in report_j0.history)
    assert all(m.train_delta_j_loss == 0.0 for m in report_j0.history)
    assert report_j0.swap_report is not None
    assert report_j0.swap_report.passed is True
    assert report_j0.swap_report.max_overall_err < 1e-12
