"""Blind architectural, mathematical invariant, and checkpoint tests for `read2iso.stage2` (`M13-T5`)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse
from torch import nn

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability
from read2iso.stage2.backbones import (
    CellGemmaLoRABackbone,
    CisTrunkConfig,
    FiLMCisJunctionTrunk,
    FiLMModulation,
    LoRAConfig,
    LoRALinear,
    TransBackboneConfig,
)
from read2iso.stage2.data import (
    GeneLayerBSample,
    WithinPlatformContrastPair,
    collate_layer_b_batch,
)
from read2iso.stage2.model import (
    STAGE2_CHECKPOINT_SCHEMA_VERSION,
    SWAP_EQUIVARIANCE_TOL,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LayerBIdentifiabilityLoss,
    LayerBLossConfig,
    PlatformNuisanceConfig,
    PlatformNuisanceHead,
    audit_finite_diff_gradients,
    audit_swap_equivariance,
    load_stage2_checkpoint,
    save_stage2_checkpoint,
)


def _make_likelihoods(
    dense: np.ndarray,
    *,
    gene_id: str = "ENSG00000001001",
    sample_id: str = "s0",
) -> ReadLikelihoods:
    return ReadLikelihoods(
        gene_id=gene_id,
        sample_id=sample_id,
        time=0.0,
        replicate=0,
        a=sparse.csr_matrix(np.asarray(dense, dtype=np.float64)),
    )


def _make_model_config(
    *,
    state_dim: int = 8,
    pert_dim: int = 6,
    z_trans_dim: int = 8,
    cis_in_dim: int = 6,
    hidden_dim: int = 12,
    iso_in_dim: int = 5,
    unk_in_dim: int = 4,
    n_platforms: int = 3,
    n_batches: int = 4,
    seed: int = 17,
) -> IsoGemmaCisTransConfig:
    return IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(
            model_id="google/cellgemma-e4b",
            mode="compact_proxy",
            state_dim=state_dim,
            pert_dim=pert_dim,
            hidden_dim=16,
            z_trans_dim=z_trans_dim,
            n_layers=2,
            lora=LoRAConfig(rank=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        cis=CisTrunkConfig(
            model_id="johahi/flashzoi-replicate-0",
            mode="compact_proxy",
            cis_in_dim=cis_in_dim,
            hidden_dim=hidden_dim,
            n_layers=2,
            n_heads=2,
            z_trans_dim=z_trans_dim,
            seed=seed + 1,
            allow_training_on_eval_only_outputs=False,
        ),
        nuisance=PlatformNuisanceConfig(
            n_platforms=n_platforms,
            n_batches=n_batches,
            embed_dim=8,
            nuisance_max_abs=1.5,
            l2_weight=1e-2,
        ),
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
        h_max=4.0,
        j_max=2.0,
        unk_max=3.0,
        pair_rank=4,
    )


def _perturb_all_trainable_weights(module: nn.Module, *, seed: int = 101, scale: float = 0.25) -> None:
    """Perturb zero-initialized weights (LoRA B, FiLM, nuisance, heads) so invariants are tested non-trivially."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in module.parameters():
            if param.requires_grad:
                noise = torch.randn(param.shape, generator=gen, dtype=param.dtype) * scale
                param.add_(noise)


def _make_sample(
    *,
    sample_id: str = "s1",
    gene_id: str = "ENSG00000001001",
    is_control: bool = False,
    m_sites: int = 3,
    k_known: int = 4,
    has_unk: bool = False,
    is_mode_b_expanded: bool = False,
    cis_in_dim: int = 6,
    iso_in_dim: int = 5,
    unk_in_dim: int = 4,
    identifiability_weight: float = 1.0,
    seed: int = 7,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = k_known + (1 if has_unk else 0)
    transcript_ids = tuple(f"ENST{gene_id}_{i}" for i in range(k_known))
    if has_unk:
        transcript_ids = transcript_ids + ("UNK",)

    # Construct a well-conditioned read-likelihood matrix (12 reads x k_total)
    dense = np.zeros((12, k_total), dtype=np.float64)
    for r in range(12):
        primary = r % k_total
        dense[r, primary] = 0.75
        dense[r, (primary + 1) % k_total] = 0.20
        if k_total > 2:
            dense[r, (primary + 2) % k_total] = 0.05
    lik = _make_likelihoods(dense, gene_id=gene_id, sample_id=sample_id)
    ident = compute_design_identifiability(lik, gene_id=gene_id)

    anchor = rng.normal(0.0, 0.3, size=(k_total,))
    anchor = anchor - anchor.mean()

    if m_sites > 0:
        b_tilde = rng.choice([-0.5, 0.5], size=(k_known, m_sites)).astype(np.float64)
        active_pairs = tuple((i, j) for i in range(m_sites) for j in range(i + 1, m_sites))
        c0 = rng.normal(0.0, 0.6, size=(m_sites, cis_in_dim)).astype(np.float64)
        c1 = rng.normal(0.0, 0.6, size=(m_sites, cis_in_dim)).astype(np.float64)
        pair_dist = rng.uniform(50.0, 5000.0, size=(len(active_pairs),)).astype(np.float64)
    else:
        b_tilde = np.zeros((k_known, 0), dtype=np.float64)
        active_pairs = ()
        c0 = np.zeros((0, cis_in_dim), dtype=np.float64)
        c1 = np.zeros((0, cis_in_dim), dtype=np.float64)
        pair_dist = np.zeros((0,), dtype=np.float64)

    iso_feat = rng.normal(0.0, 0.5, size=(k_known, iso_in_dim)).astype(np.float64)
    if k_known > 1:
        iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    unk_feat = rng.normal(0.0, 0.5, size=(unk_in_dim,)).astype(np.float64)

    return GeneLayerBSample(
        sample_id=sample_id,
        cohort_id="nanonasc_seq",
        cell_context="HepG2",
        perturbation_id="CTRL" if is_control else "PERT_A",
        moa_family="CTRL" if is_control else "SF3B",
        platform="ONT_CDNA",
        batch_id="batch_0",
        is_control=is_control,
        gene_id=gene_id,
        transcript_ids=transcript_ids,
        has_unk=has_unk,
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
        is_mode_b_expanded=is_mode_b_expanded,
    )


# ---------------------------------------------------------------------------
# LoRALinear
# ---------------------------------------------------------------------------


def test_lora_linear_frozen_base_exact_zero_init_and_gradients() -> None:
    torch.manual_seed(0)
    base = nn.Linear(10, 6, dtype=torch.float64)
    lora = LoRALinear(base, rank=3, alpha=6.0, dropout=0.0, seed=13)

    assert lora.base_linear.weight.requires_grad is False
    assert lora.base_linear.bias is not None and lora.base_linear.bias.requires_grad is False
    assert lora.lora_a.requires_grad is True
    assert lora.lora_b.requires_grad is True
    assert torch.all(lora.lora_b == 0.0)
    assert lora.scaling == pytest.approx(2.0)

    x = torch.randn(4, 10, dtype=torch.float64)
    y_lora = lora(x)
    y_base = lora.base_linear(x)
    assert torch.max(torch.abs(y_lora - y_base)).item() == 0.0

    # Gradient flows to lora_b even at zero init, and never to frozen base_linear
    y_lora.sum().backward()
    assert lora.base_linear.weight.grad is None
    assert lora.base_linear.bias.grad is None
    assert lora.lora_b.grad is not None and torch.norm(lora.lora_b.grad).item() > 0.0

    # Perturbing lora_b produces nonzero residual and gradients on both lora_a and lora_b
    lora.zero_grad()
    with torch.no_grad():
        lora.lora_b.fill_(0.15)
    y_pert = lora(x)
    assert torch.max(torch.abs(y_pert - y_base)).item() > 1e-4
    y_pert.sum().backward()
    assert lora.lora_a.grad is not None and torch.norm(lora.lora_a.grad).item() > 0.0
    assert lora.lora_b.grad is not None and torch.norm(lora.lora_b.grad).item() > 0.0
    assert lora.base_linear.weight.grad is None

    # Invalid LoRA configs fail fast
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), rank=0)
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), alpha=0.0)
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(4, 4), dropout=1.0)
    with pytest.raises(ValueError):
        LoRAConfig(rank=0)
    with pytest.raises(ValueError):
        LoRAConfig(target_modules=())


# ---------------------------------------------------------------------------
# CellGemmaLoRABackbone
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_model_id",
    [
        "AlphaGenome",
        "google-deepmind/alphagenome-atlas",
        "AlphaGenome 2",
        "AlphaFold 3",
        "unregistered/closed-model",
    ],
)
def test_cellgemma_backbone_license_guard_fail_closed(bad_model_id: str) -> None:
    cfg = TransBackboneConfig(model_id=bad_model_id, mode="compact_proxy")
    with pytest.raises(ValueError):
        CellGemmaLoRABackbone(cfg)


def test_cellgemma_backbone_rejects_eval_only_training_flag() -> None:
    cfg = TransBackboneConfig(
        model_id="google/cellgemma-e4b",
        mode="compact_proxy",
        allow_training_on_eval_only_outputs=True,
    )
    with pytest.raises(ValueError):
        CellGemmaLoRABackbone(cfg)


def test_cellgemma_backbone_counts_and_exact_control_zero_invariant() -> None:
    cfg = TransBackboneConfig(
        model_id="google/cellgemma-e4b",
        mode="compact_proxy",
        state_dim=8,
        pert_dim=6,
        hidden_dim=16,
        z_trans_dim=10,
        n_layers=2,
        lora=LoRAConfig(rank=4, alpha=8.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
        seed=11,
    )
    backbone = CellGemmaLoRABackbone(cfg, dtype=torch.float64)

    frozen_cnt = backbone.frozen_parameter_count()
    train_cnt = backbone.trainable_parameter_count()
    train_params = backbone.trainable_parameters()
    total_cnt = sum(p.numel() for p in backbone.parameters())

    assert frozen_cnt > 0
    assert train_cnt > 0
    assert len(train_params) > 0
    assert all(p.requires_grad for p in train_params)
    assert sum(p.numel() for p in train_params) == train_cnt
    assert frozen_cnt + train_cnt == total_cnt

    torch.manual_seed(5)
    c_1d = torch.randn(8, dtype=torch.float64)
    p_ctrl_1d = torch.randn(6, dtype=torch.float64)
    p_treat_1d = torch.randn(6, dtype=torch.float64)

    # Exact zero at control before perturbation
    z_ctrl_init = backbone(c_1d, p_ctrl_1d, control_pert_embedding=p_ctrl_1d)
    assert z_ctrl_init.shape == (10,)
    assert torch.max(torch.abs(z_ctrl_init)).item() == 0.0

    # Perturb all trainable LoRA + projector weights and verify exact control zero STILL holds
    _perturb_all_trainable_weights(backbone, seed=77, scale=0.5)
    z_ctrl_after = backbone(c_1d, p_ctrl_1d, control_pert_embedding=p_ctrl_1d)
    assert torch.max(torch.abs(z_ctrl_after)).item() == 0.0

    # Batch inputs also yield exact 0.0 at control and nonzero for treated
    c_2d = torch.randn(3, 8, dtype=torch.float64)
    p_ctrl_2d = torch.randn(3, 6, dtype=torch.float64)
    z_ctrl_2d = backbone(c_2d, p_ctrl_2d, control_pert_embedding=p_ctrl_2d)
    assert z_ctrl_2d.shape == (3, 10)
    assert torch.max(torch.abs(z_ctrl_2d)).item() == 0.0

    z_treat = backbone(c_1d, p_treat_1d, control_pert_embedding=p_ctrl_1d)
    assert torch.max(torch.abs(z_treat)).item() > 1e-6


# ---------------------------------------------------------------------------
# FiLMModulation & FiLMCisJunctionTrunk
# ---------------------------------------------------------------------------


def test_film_modulation_exact_identity_at_init_and_zero_cond() -> None:
    torch.manual_seed(3)
    film = FiLMModulation(hidden_dim=12, cond_dim=8, dtype=torch.float64)
    h = torch.randn(5, 12, dtype=torch.float64)
    z = torch.randn(8, dtype=torch.float64)

    # Exact identity at initialization for arbitrary nonzero z
    assert torch.max(torch.abs(film(h, z) - h)).item() == 0.0

    # Perturb weights and verify FiLM(h, 0) == h identically
    _perturb_all_trainable_weights(film, seed=31, scale=0.4)
    assert torch.max(torch.abs(film(h, z) - h)).item() > 1e-4
    assert torch.max(torch.abs(film(h, torch.zeros_like(z)) - h)).item() == 0.0


def test_film_cis_junction_trunk_license_guard_and_swap_equivariance() -> None:
    # License guard
    with pytest.raises(ValueError):
        FiLMCisJunctionTrunk(CisTrunkConfig(model_id="AlphaGenome", mode="compact_proxy"))
    with pytest.raises(ValueError):
        FiLMCisJunctionTrunk(
            CisTrunkConfig(
                model_id="johahi/flashzoi-replicate-0",
                mode="compact_proxy",
                allow_training_on_eval_only_outputs=True,
            )
        )

    cfg = CisTrunkConfig(
        model_id="johahi/flashzoi-replicate-0",
        mode="compact_proxy",
        cis_in_dim=6,
        hidden_dim=12,
        n_layers=2,
        n_heads=2,
        z_trans_dim=8,
        seed=23,
    )
    trunk = FiLMCisJunctionTrunk(cfg, dtype=torch.float64)
    _perturb_all_trainable_weights(trunk, seed=88, scale=0.35)

    torch.manual_seed(9)
    m_sites = 4
    c0 = torch.randn(m_sites, 6, dtype=torch.float64)
    c1 = torch.randn(m_sites, 6, dtype=torch.float64)
    z_trans = torch.randn(8, dtype=torch.float64)
    active_pairs = [(0, 1), (0, 2), (1, 3), (2, 3)]
    pair_dist = torch.tensor([120.0, 450.0, 900.0, 310.0], dtype=torch.float64)

    out_ref = trunk(c0, c1, z_trans, active_pairs=active_pairs, pair_distances=pair_dist)
    assert out_ref.delta_e.shape == (m_sites, 12)
    assert out_ref.mean_e.shape == (m_sites, 12)
    assert out_ref.pair_context.shape == (len(active_pairs), 12)
    assert out_ref.gene_summary.shape == (12,)
    assert torch.max(torch.abs(out_ref.delta_e)).item() > 1e-4

    # Single-site and multi-site 0 <-> 1 swaps
    for swap_subset in ([0], [1], [2], [3], [0, 2], [0, 1, 2, 3]):
        c0_s = c0.clone()
        c1_s = c1.clone()
        signs = torch.ones((m_sites, 1), dtype=torch.float64)
        for idx in swap_subset:
            c0_s[idx], c1_s[idx] = c1[idx].clone(), c0[idx].clone()
            signs[idx] = -1.0

        out_s = trunk(c0_s, c1_s, z_trans, active_pairs=active_pairs, pair_distances=pair_dist)
        assert torch.max(torch.abs(out_s.delta_e - signs * out_ref.delta_e)).item() < 1e-12
        assert torch.max(torch.abs(out_s.mean_e - out_ref.mean_e)).item() < 1e-12
        assert torch.max(torch.abs(out_s.pair_context - out_ref.pair_context)).item() < 1e-12
        assert torch.max(torch.abs(out_s.gene_summary - out_ref.gene_summary)).item() < 1e-12

    # Pair reversal (m, m') <-> (m', m) symmetry
    rev_pairs = [(mp, m) for m, mp in active_pairs]
    out_rev = trunk(c0, c1, z_trans, active_pairs=rev_pairs, pair_distances=pair_dist)
    assert torch.max(torch.abs(out_rev.pair_context - out_ref.pair_context)).item() < 1e-12

    # Site permutation invariance of gene_summary
    perm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    inv_perm = {int(old): new for new, old in enumerate(perm.tolist())}
    perm_pairs = [(inv_perm[m], inv_perm[mp]) for m, mp in active_pairs]
    out_perm = trunk(
        c0[perm],
        c1[perm],
        z_trans,
        active_pairs=perm_pairs,
        pair_distances=pair_dist,
    )
    assert torch.max(torch.abs(out_perm.gene_summary - out_ref.gene_summary)).item() < 1e-12

    # M_sites == 0 handled cleanly
    empty_c = torch.zeros((0, 6), dtype=torch.float64)
    empty_d = torch.zeros((0,), dtype=torch.float64)
    out_zero = trunk(empty_c, empty_c, z_trans, active_pairs=(), pair_distances=empty_d)
    assert out_zero.delta_e.shape == (0, 12)
    assert out_zero.mean_e.shape == (0, 12)
    assert out_zero.pair_context.shape == (0, 12)
    assert out_zero.gene_summary.shape == (12,)
    assert torch.all(torch.isfinite(out_zero.gene_summary))


# ---------------------------------------------------------------------------
# PlatformNuisanceHead
# ---------------------------------------------------------------------------


def test_platform_nuisance_head_init_centering_bounds_and_disabled_detachment() -> None:
    cfg = PlatformNuisanceConfig(
        n_platforms=3,
        n_batches=4,
        embed_dim=8,
        nuisance_max_abs=1.25,
        l2_weight=1e-2,
    )
    head = PlatformNuisanceHead(cfg, iso_in_dim=5, dtype=torch.float64)
    iso_feat = torch.randn(4, 5, dtype=torch.float64)
    iso_feat = iso_feat - iso_feat.mean(dim=0, keepdim=True)

    # Zero-initialized even when include_nuisance=True
    nu_init = head(0, 1, iso_feat, has_unk=False, include_nuisance=True)
    assert nu_init.shape == (4,)
    assert torch.max(torch.abs(nu_init)).item() == 0.0

    # Perturb weights heavily -> still zero-centered and bounded by nuisance_max_abs
    _perturb_all_trainable_weights(head, seed=55, scale=5.0)
    for has_unk, expected_k in [(False, 4), (True, 5)]:
        nu_on = head(1, 2, iso_feat, has_unk=has_unk, include_nuisance=True)
        assert nu_on.shape == (expected_k,)
        assert abs(nu_on.mean().item()) < 1e-12
        assert torch.max(torch.abs(nu_on)).item() <= cfg.nuisance_max_abs + 1e-12
        assert torch.max(torch.abs(nu_on)).item() > 1e-3

        nu_off = head(1, 2, iso_feat, has_unk=has_unk, include_nuisance=False)
        assert nu_off.shape == (expected_k,)
        assert torch.max(torch.abs(nu_off)).item() == 0.0
        assert nu_off.requires_grad is False


# ---------------------------------------------------------------------------
# IsoGemmaCisTrans & audit_swap_equivariance
# ---------------------------------------------------------------------------


def test_isogemma_cistrans_nuisance_default_and_swap_equivariance_modes() -> None:
    cfg = _make_model_config()
    model = IsoGemmaCisTrans(cfg, dtype=torch.float64)
    _perturb_all_trainable_weights(model, seed=123, scale=0.35)

    torch.manual_seed(42)
    cell_state = torch.randn(cfg.trans.state_dim, dtype=torch.float64)
    pert_emb = torch.randn(cfg.trans.pert_dim, dtype=torch.float64)

    mode_a = _make_sample(
        sample_id="s_mode_a",
        m_sites=3,
        k_known=4,
        has_unk=False,
        is_mode_b_expanded=False,
        seed=10,
    )
    mode_b = _make_sample(
        sample_id="s_mode_b",
        m_sites=3,
        k_known=4,
        has_unk=True,
        is_mode_b_expanded=True,
        seed=20,
    )
    zero_sites = _make_sample(
        sample_id="s_zero_sites",
        m_sites=0,
        k_known=3,
        has_unk=False,
        is_mode_b_expanded=False,
        seed=30,
    )

    # Default include_nuisance=False zeroes nuisance and keeps biological == observed
    pred_default = model.forward_gene(mode_b, cell_state, pert_emb, platform_idx=1, batch_idx=2)
    assert torch.max(torch.abs(pred_default.nuisance_logits)).item() == 0.0
    assert pred_default.nuisance_logits.requires_grad is False
    assert torch.max(torch.abs(pred_default.observed_logits - pred_default.biological_logits)).item() == 0.0
    assert torch.max(torch.abs(pred_default.pi_observed - pred_default.pi_biological)).item() == 0.0
    assert pred_default.delta_eta_unk is not None

    # include_nuisance=True applies non-zero nuisance offset on top of biological logits
    pred_nuis = model.forward_gene(
        mode_b,
        cell_state,
        pert_emb,
        platform_idx=1,
        batch_idx=2,
        include_nuisance=True,
    )
    assert torch.max(torch.abs(pred_nuis.nuisance_logits)).item() > 1e-4
    assert (
        torch.max(
            torch.abs(
                pred_nuis.observed_logits
                - (pred_nuis.biological_logits + pred_nuis.nuisance_logits)
            )
        ).item()
        < 1e-12
    )
    assert (
        torch.max(
            torch.abs(pred_nuis.pi_biological - torch.softmax(pred_nuis.biological_logits, dim=-1))
        ).item()
        < 1e-12
    )
    assert (
        torch.max(
            torch.abs(pred_nuis.pi_observed - torch.softmax(pred_nuis.observed_logits, dim=-1))
        ).item()
        < 1e-12
    )

    # Swap equivariance < 1e-12 across Mode A, Mode B cryptic-exon, and M_sites == 0
    assert SWAP_EQUIVARIANCE_TOL <= 1e-12
    for sample in (mode_a, mode_b, zero_sites):
        report = audit_swap_equivariance(model, sample, cell_state, pert_emb, tol=1e-12)
        assert report.passed is True, f"Failed swap audit on {sample.sample_id}: {report}"
        assert report.max_overall_err < 1e-12
        assert report.max_h_tilde_err < 1e-12
        assert report.max_j_err < 1e-12
        assert report.max_unk_err < 1e-12
        assert report.max_pi_err < 1e-12
        assert report.n_sites_tested == sample.b_tilde.shape[1]

    # forward_batch matches forward_gene
    batch = collate_layer_b_batch([mode_a, mode_b])
    cs_batch = torch.stack([cell_state, cell_state * 0.5], dim=0)
    pe_batch = torch.stack([pert_emb, pert_emb * -0.5], dim=0)
    preds = model.forward_batch(batch, cs_batch, pe_batch, include_nuisance=False)
    assert len(preds) == 2
    p0_single = model.forward_gene(
        mode_a,
        cs_batch[0],
        pe_batch[0],
        platform_idx=int(batch.platform_indices[0]),
        batch_idx=int(batch.batch_indices[0]),
        include_nuisance=False,
    )
    assert torch.max(torch.abs(preds[0].biological_logits - p0_single.biological_logits)).item() < 1e-12


def test_audit_swap_equivariance_nan_weight_forces_fail_never_masked() -> None:
    cfg = _make_model_config()
    model = IsoGemmaCisTrans(cfg, dtype=torch.float64)
    _perturb_all_trainable_weights(model, seed=19, scale=0.2)

    # Inject NaN into all cis_trunk parameters so forward_gene outputs definitely contain NaN
    with torch.no_grad():
        for param in model.cis_trunk.parameters():
            param.fill_(float("nan"))

    sample = _make_sample(m_sites=2, k_known=3, has_unk=True, is_mode_b_expanded=True)
    cell_state = torch.randn(cfg.trans.state_dim, dtype=torch.float64)
    pert_emb = torch.randn(cfg.trans.pert_dim, dtype=torch.float64)

    # Confirm NaN actually propagates into forward_gene outputs
    pred_nan = model.forward_gene(sample, cell_state, pert_emb)
    assert torch.isnan(pred_nan.biological_logits).any() or torch.isnan(pred_nan.delta_h_tilde).any()

    report = audit_swap_equivariance(model, sample, cell_state, pert_emb, tol=1e-12)
    assert report.passed is False


# ---------------------------------------------------------------------------
# LayerBIdentifiabilityLoss (D039 subnormal, w_g=0, all-zero backward, contrast)
# ---------------------------------------------------------------------------


def test_layer_b_loss_d039_subnormal_row_scaling_invariance() -> None:
    loss_fn = LayerBIdentifiabilityLoss(LayerBLossConfig(normalize_by_reads=True))

    base_matrix = np.array(
        [
            [0.70, 0.25, 0.05],
            [0.10, 0.85, 0.05],
            [0.20, 0.30, 0.50],
            [0.90, 0.00, 0.10],
            [0.00, 0.40, 0.60],
            [0.33, 0.33, 0.34],
        ],
        dtype=np.float64,
    )
    base_lik = _make_likelihoods(base_matrix)

    logits_base = torch.tensor([0.35, -0.40, 0.05], dtype=torch.float64, requires_grad=True)
    nll_base = loss_fn.read_mixture_nll(base_lik, logits_base)
    nll_base.backward()
    assert logits_base.grad is not None
    grad_base = logits_base.grad.detach().clone()
    assert torch.isfinite(nll_base)
    assert torch.all(torch.isfinite(grad_base))

    # Test heterogeneous extreme per-read scales spanning 1e-300 .. 1e+100 plus uniform extremes
    scale_vectors = [
        np.array([1e-300, 1e-180, 1e-45, 1.0, 1e45, 1e100], dtype=np.float64),
        np.full(6, 1e-300, dtype=np.float64),
        np.full(6, 1e100, dtype=np.float64),
    ]
    for scales in scale_vectors:
        scaled_lik = _make_likelihoods(base_matrix * scales[:, None])
        logits_scaled = logits_base.detach().clone().requires_grad_(True)
        nll_scaled = loss_fn.read_mixture_nll(scaled_lik, logits_scaled)
        nll_scaled.backward()
        assert logits_scaled.grad is not None
        assert torch.isfinite(nll_scaled)
        assert torch.all(torch.isfinite(logits_scaled.grad))
        assert abs(nll_scaled.item() - nll_base.item()) < 1e-12
        assert torch.max(torch.abs(logits_scaled.grad - grad_base)).item() < 1e-12


def test_layer_b_loss_zero_weight_exact_zero_grad_and_all_zero_batch_backward() -> None:
    loss_fn = LayerBIdentifiabilityLoss(
        LayerBLossConfig(contrast_weight=0.0, nuisance_l2_weight=0.0, normalize_by_reads=True)
    )

    s_good = _make_sample(sample_id="s_good", identifiability_weight=1.0, seed=1)
    s_zero = _make_sample(sample_id="s_zero", identifiability_weight=0.0, seed=2)
    batch = collate_layer_b_batch([s_good, s_zero])

    l_good = torch.tensor([0.3, -0.2, 0.1, -0.2], dtype=torch.float64, requires_grad=True)
    l_zero = torch.tensor([-0.4, 0.5, -0.1, 0.0], dtype=torch.float64, requires_grad=True)
    breakdown = loss_fn([l_good, l_zero], batch)

    # Varying the zero-weighted gene's logits MUST change loss by exact 0.0
    l_zero_alt = torch.tensor([5.0, -4.0, 2.5, -3.5], dtype=torch.float64, requires_grad=True)
    breakdown_alt = loss_fn([l_good.detach().clone().requires_grad_(True), l_zero_alt], batch)
    assert abs(breakdown.total_loss.item() - breakdown_alt.total_loss.item()) == 0.0
    assert abs(breakdown.weighted_read_nll.item() - breakdown_alt.weighted_read_nll.item()) == 0.0

    # Zero-weighted gene contributes 0.0 to weighted sum (batch mean = 0.5 * single_nll)
    single_nll = loss_fn.read_mixture_nll(s_good.likelihoods, l_good.detach())
    assert abs(breakdown.total_loss.item() - 0.5 * single_nll.item()) < 1e-12
    assert breakdown.n_identifiable_genes == 1
    assert breakdown.n_zero_weighted_genes == 1
    assert breakdown.effective_weight_sum == pytest.approx(1.0)

    breakdown.total_loss.backward()
    assert l_good.grad is not None and torch.norm(l_good.grad).item() > 1e-4
    assert l_zero.grad is None or torch.max(torch.abs(l_zero.grad)).item() == 0.0

    # All-zero-weight batch MUST stay graph-connected and allow .backward() without crashing
    s_zero_a = _make_sample(sample_id="z_a", identifiability_weight=0.0, seed=3)
    s_zero_b = _make_sample(sample_id="z_b", identifiability_weight=0.0, seed=4)
    zero_batch = collate_layer_b_batch([s_zero_a, s_zero_b])
    la = torch.tensor([0.1, -0.1, 0.2, -0.2], dtype=torch.float64, requires_grad=True)
    lb = torch.tensor([-0.3, 0.3, 0.0, 0.0], dtype=torch.float64, requires_grad=True)
    zero_bd = loss_fn([la, lb], zero_batch)
    assert zero_bd.total_loss.item() == 0.0
    assert zero_bd.total_loss.requires_grad is True
    assert zero_bd.n_identifiable_genes == 0
    assert zero_bd.n_zero_weighted_genes == 2
    assert zero_bd.effective_weight_sum == 0.0
    zero_bd.total_loss.backward()
    assert la.grad is None or torch.max(torch.abs(la.grad)).item() == 0.0
    assert lb.grad is None or torch.max(torch.abs(lb.grad)).item() == 0.0


def test_layer_b_loss_within_platform_contrast_cancels_nuisance_and_fails_on_missing_keys() -> None:
    loss_fn = LayerBIdentifiabilityLoss(
        LayerBLossConfig(contrast_weight=1.0, nuisance_l2_weight=0.0, normalize_by_reads=True)
    )

    ctrl = _make_sample(sample_id="s_ctrl", gene_id="G1", is_control=True, seed=11)
    treat = _make_sample(sample_id="s_treat", gene_id="G1", is_control=False, seed=12)
    pair = WithinPlatformContrastPair(
        cohort_id=ctrl.cohort_id,
        cell_context=ctrl.cell_context,
        platform=ctrl.platform,
        gene_id="G1",
        treated=treat,
        control=ctrl,
    )
    batch = collate_layer_b_batch([ctrl, treat], contrast_pairs=[pair])

    bio_ctrl = torch.tensor([0.2, -0.1, -0.2, 0.1], dtype=torch.float64, requires_grad=True)
    bio_treat = torch.tensor([0.7, -0.4, -0.1, -0.2], dtype=torch.float64, requires_grad=True)

    # Shared PlatformNuisanceHead offset cancels identically in within-platform Delta contrast
    nu_head = PlatformNuisanceHead(
        PlatformNuisanceConfig(n_platforms=2, n_batches=2, embed_dim=6, nuisance_max_abs=1.5),
        iso_in_dim=ctrl.isoform_features.shape[1],
        dtype=torch.float64,
    )
    _perturb_all_trainable_weights(nu_head, seed=91, scale=2.0)
    shared_nu = nu_head(
        0,
        0,
        torch.tensor(ctrl.isoform_features, dtype=torch.float64),
        has_unk=ctrl.has_unk,
        include_nuisance=True,
    )
    assert torch.max(torch.abs(shared_nu)).item() > 1e-3

    bd_bio = loss_fn(
        [bio_ctrl, bio_treat],
        batch,
        biological_logits_by_sample_gene={
            ("s_ctrl", "G1"): bio_ctrl,
            ("s_treat", "G1"): bio_treat,
        },
    )
    bd_obs = loss_fn(
        [bio_ctrl + shared_nu, bio_treat + shared_nu],
        batch,
        biological_logits_by_sample_gene={
            ("s_ctrl", "G1"): bio_ctrl + shared_nu,
            ("s_treat", "G1"): bio_treat + shared_nu,
        },
    )
    assert abs(bd_bio.contrast_loss.item() - bd_obs.contrast_loss.item()) < 1e-12

    # Nuisance L2 regularization active when nuisance_l2_weight > 0 and zero when nuisance is zero
    loss_reg = LayerBIdentifiabilityLoss(
        LayerBLossConfig(contrast_weight=0.0, nuisance_l2_weight=0.1, normalize_by_reads=True)
    )
    bd_reg_nonzero = loss_reg(
        [bio_ctrl, bio_treat],
        batch,
        nuisance_tensors=[shared_nu, shared_nu],
    )
    bd_reg_zero = loss_reg(
        [bio_ctrl, bio_treat],
        batch,
        nuisance_tensors=[torch.zeros_like(shared_nu), torch.zeros_like(shared_nu)],
    )
    assert bd_reg_nonzero.nuisance_penalty.item() > 1e-6
    assert bd_reg_zero.nuisance_penalty.item() == 0.0

    # Missing contrast key MUST fail fast
    with pytest.raises((ValueError, KeyError)):
        loss_fn(
            [bio_ctrl, bio_treat],
            batch,
            biological_logits_by_sample_gene={("s_ctrl", "G1"): bio_ctrl},
        )


# ---------------------------------------------------------------------------
# audit_finite_diff_gradients
# ---------------------------------------------------------------------------


def test_audit_finite_diff_gradients_passes_float64_and_is_non_mutating() -> None:
    cfg = _make_model_config(
        state_dim=6,
        pert_dim=4,
        z_trans_dim=6,
        cis_in_dim=4,
        hidden_dim=8,
        iso_in_dim=4,
        unk_in_dim=3,
    )
    model = IsoGemmaCisTrans(cfg, dtype=torch.float64)
    _perturb_all_trainable_weights(model, seed=202, scale=0.25)

    sample = _make_sample(
        m_sites=2,
        k_known=3,
        has_unk=True,
        is_mode_b_expanded=True,
        cis_in_dim=4,
        iso_in_dim=4,
        unk_in_dim=3,
        seed=15,
    )
    loss_fn = LayerBIdentifiabilityLoss(LayerBLossConfig(normalize_by_reads=True))

    torch.manual_seed(6)
    cell_state = torch.randn(6, dtype=torch.float64)
    pert_emb = torch.randn(4, dtype=torch.float64)

    # Snapshot model state before gradcheck
    before_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    before_req_grad = {k: p.requires_grad for k, p in model.named_parameters()}

    report = audit_finite_diff_gradients(
        model,
        loss_fn,
        sample,
        cell_state,
        pert_emb,
        eps=1e-6,
        tol_rel=1e-5,
        max_params=24,
    )
    assert report.passed is True, f"Finite-diff grad audit failed: {report}"
    assert report.max_rel_err < 1e-5
    assert report.all_finite is True
    assert report.has_nonzero_grad is True
    assert report.n_params_checked > 0

    # Caller's model MUST NOT be mutated
    for k, v in model.state_dict().items():
        assert torch.equal(v, before_state[k]), f"Parameter {k} mutated by audit_finite_diff_gradients"
    for k, p in model.named_parameters():
        assert p.requires_grad == before_req_grad[k]


# ---------------------------------------------------------------------------
# save_stage2_checkpoint & load_stage2_checkpoint
# ---------------------------------------------------------------------------


def test_stage2_checkpoint_roundtrip_tamper_and_atomic_invalid_overwrite(tmp_path: Path) -> None:
    cfg = _make_model_config()
    model = IsoGemmaCisTrans(cfg, dtype=torch.float64)
    _perturb_all_trainable_weights(model, seed=303, scale=0.3)

    ckpt_path = tmp_path / "isogemma_m13.pt"
    manifest = save_stage2_checkpoint(
        ckpt_path,
        model,
        metadata={"step": 10, "val_loss": 0.42, "tag": "m13-blind"},
    )
    assert manifest.schema_version == STAGE2_CHECKPOINT_SCHEMA_VERSION
    assert manifest.model_class == "IsoGemmaCisTrans"
    assert manifest.trans_model_id == "google/cellgemma-e4b"
    assert manifest.cis_model_id == "johahi/flashzoi-replicate-0"
    assert len(manifest.state_sha256) == 64
    assert manifest.metadata["step"] == 10

    loaded_model, loaded_manifest = load_stage2_checkpoint(
        ckpt_path,
        expected_sha256=manifest.state_sha256,
        map_location="cpu",
    )
    assert loaded_manifest.state_sha256 == manifest.state_sha256
    assert loaded_manifest.metadata == manifest.metadata

    # Exact 0.0 parameter drift & identical forward predictions
    orig_sd = model.state_dict()
    loaded_sd = loaded_model.state_dict()
    assert set(orig_sd.keys()) == set(loaded_sd.keys())
    for k in orig_sd:
        assert torch.max(torch.abs(orig_sd[k] - loaded_sd[k])).item() == 0.0

    torch.manual_seed(71)
    sample = _make_sample(m_sites=2, k_known=3, has_unk=True, is_mode_b_expanded=True, seed=51)
    cs = torch.randn(cfg.trans.state_dim, dtype=torch.float64)
    pe = torch.randn(cfg.trans.pert_dim, dtype=torch.float64)
    pred_orig = model.forward_gene(sample, cs, pe)
    pred_loaded = loaded_model.forward_gene(sample, cs, pe)
    assert (
        torch.max(torch.abs(pred_orig.biological_logits - pred_loaded.biological_logits)).item()
        == 0.0
    )

    # Wrong expected_sha256 rejected
    with pytest.raises(ValueError):
        load_stage2_checkpoint(ckpt_path, expected_sha256="f" * 64)

    # Atomic non-corrupting failure when overwriting existing valid checkpoint with NaN / Inf metadata
    for bad_val in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            save_stage2_checkpoint(
                ckpt_path,
                model,
                metadata={"step": 99, "bad_metric": bad_val},
            )
        # Original valid checkpoint MUST remain intact and load cleanly with 0.0 drift!
        intact_model, intact_manifest = load_stage2_checkpoint(
            ckpt_path,
            expected_sha256=manifest.state_sha256,
            map_location="cpu",
        )
        assert intact_manifest.metadata["step"] == 10
        for k in orig_sd:
            assert torch.max(torch.abs(orig_sd[k] - intact_model.state_dict()[k])).item() == 0.0

    # Tampering with .pt weight bytes rejected via SHA-256 verification
    tampered_pt = tmp_path / "tampered.pt"
    tampered_manifest = save_stage2_checkpoint(tampered_pt, copy.deepcopy(model))
    raw_bytes = bytearray(tampered_pt.read_bytes())
    raw_bytes[-1] ^= 0xFF
    tampered_pt.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError):
        load_stage2_checkpoint(tampered_pt)

    # Tampering with manifest JSON rejected
    tampered_json_pt = tmp_path / "tampered_json.pt"
    save_stage2_checkpoint(tampered_json_pt, copy.deepcopy(model))
    json_candidates = [p for p in tmp_path.glob("tampered_json*.json")]
    assert len(json_candidates) == 1, f"Expected manifest JSON sidecar, found {json_candidates}"
    manifest_file = json_candidates[0]
    manifest_obj = json.loads(manifest_file.read_text(encoding="utf-8"))
    manifest_obj["state_sha256"] = "0" * 64
    manifest_file.write_text(json.dumps(manifest_obj), encoding="utf-8")
    with pytest.raises(ValueError):
        load_stage2_checkpoint(tampered_json_pt)

    # Verify expected_sha256 mismatch also triggers on clean tampered_manifest check
    assert len(tampered_manifest.state_sha256) == 64
