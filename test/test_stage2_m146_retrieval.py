"""Blind contract tests for `read2iso.stage2.retrieval_v2` (`M14.6-T4`).

Written strictly from public `.pyi` stubs (`retrieval_v2.pyi`, `data.pyi`, `model.pyi`,
`rebuild_corpus.pyi`) and `docs/milestones/M14.6-stage2d-rebuild.md` without reading
any implementation `.py` file under `src/`.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability
from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2Dataset,
    build_within_platform_contrasts,
)
from read2iso.stage2.features import PerturbationDescriptor
from read2iso.stage2.model import SwapEquivarianceReport
from read2iso.stage2.rebuild_corpus import KdEfficacyRecord
from read2iso.stage2.retrieval_v2 import (
    STAGE2D_CHECKPOINT_SCHEMA_VERSION,
    V2_SWAP_TOL,
    DonorRetrievalFeatures,
    GeneSplicingGeometry,
    IsoGemmaCisTransV2,
    IsoGemmaV2Config,
    IsoGemmaV2Prediction,
    SignedDualKernelConfig,
    SignedDualKernelRetriever,
    Stage2DCheckpointManifest,
    Stage2DEpochMetrics,
    Stage2DRunReport,
    Stage2DTrainConfig,
    Stage2DTrainer,
    audit_v2_swap_equivariance,
    build_gene_splicing_geometry,
    load_stage2d_checkpoint,
    save_stage2d_checkpoint,
)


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
    anchor_logits: np.ndarray | None = None,
    cohort_id: str = "encode_rbp_kd",
    cell_context: str = "HepG2",
    perturbation_id: str = "HNRNPC",
    moa_family: str = "RBP_HNRNP",
    platform: str = "ILLUMINA_SR",
    batch_id: str = "b0",
    is_control: bool = False,
    m_sites: int = 2,
    has_unk: bool = False,
    d_cis: int = 6,
    d_iso: int = 4,
    d_unk: int = 4,
    seed: int = 19,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(probs)
    k_known = k_total - 1 if has_unk else k_total
    lik = _make_diagonal_likelihoods(probs, gene_id=gene_id, sample_id=sample_id)
    ident = compute_design_identifiability(lik, gene_id=gene_id)

    if anchor_logits is None:
        raw = np.log(np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0))
        anchor = (raw - float(np.mean(raw))).astype(np.float64)
    else:
        anchor = np.asarray(anchor_logits, dtype=np.float64)
        anchor = (anchor - float(np.mean(anchor))).astype(np.float64)

    if m_sites > 0:
        b_tilde = np.array(
            [[(-0.5 if ((k >> s) & 1) == 0 else 0.5) for s in range(m_sites)] for k in range(k_known)],
            dtype=np.float64,
        )
        active_pairs = tuple((i, j) for i in range(m_sites) for j in range(i + 1, m_sites))
        c0 = rng.normal(0.0, 0.5, size=(m_sites, d_cis)).astype(np.float64)
        c1 = rng.normal(0.0, 0.5, size=(m_sites, d_cis)).astype(np.float64)
        pair_dist = np.linspace(120.0, 120.0 + 50.0 * max(len(active_pairs) - 1, 0), len(active_pairs), dtype=np.float64)
    else:
        b_tilde = np.zeros((k_known, 0), dtype=np.float64)
        active_pairs = ()
        c0 = np.zeros((0, d_cis), dtype=np.float64)
        c1 = np.zeros((0, d_cis), dtype=np.float64)
        pair_dist = np.zeros((0,), dtype=np.float64)

    iso_feat = rng.normal(0.0, 0.5, size=(k_known, d_iso)).astype(np.float64)
    if k_known > 1:
        iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    unk_feat = rng.normal(0.0, 0.2, size=(d_unk,)).astype(np.float64)

    transcript_ids = tuple(
        ("UNK" if (has_unk and idx == k_total - 1) else f"{gene_id}_T{idx}")
        for idx in range(k_total)
    )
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
        has_unk=has_unk,
        likelihoods=lik,
        identifiability=ident,
        identifiability_weight=1.0,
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


def _make_descriptor(
    sample_id: str,
    *,
    cell_context: str = "HepG2",
    perturbation_id: str = "HNRNPC",
    is_control: bool = False,
    cell_vec: np.ndarray,
    pert_vec: np.ndarray,
    ctrl_vec: np.ndarray,
) -> PerturbationDescriptor:
    return PerturbationDescriptor(
        sample_id=sample_id,
        cohort_id="encode_rbp_kd",
        cell_context=cell_context,
        perturbation_id="CTRL" if is_control else perturbation_id,
        moa_family="CTRL" if is_control else "RBP",
        is_control=is_control,
        cell_state_vector=np.asarray(cell_vec, dtype=np.float64),
        pert_vector=np.asarray(ctrl_vec if is_control else pert_vec, dtype=np.float64),
        control_pert_vector=np.asarray(ctrl_vec, dtype=np.float64),
        source_kind="deterministic_context",
    )


def _make_donor(
    sample_id: str,
    gene_id: str,
    k_total: int,
    *,
    is_control: bool = False,
    seed: int = 31,
) -> DonorRetrievalFeatures:
    if is_control:
        z = np.zeros((k_total,), dtype=np.float64)
        return DonorRetrievalFeatures(
            sample_id=sample_id,
            gene_id=gene_id,
            delta_mu=z.copy(),
            delta_axis_c=z.copy(),
            delta_kiso_raw=z.copy(),
            delta_kiso_signed=z.copy(),
            delta_cg=z.copy(),
            axis_c_mass=0.0,
            kiso_mass=0.0,
            cg_mass=0.0,
            mean_polarity_cos=0.0,
        )
    rng = np.random.default_rng(seed)

    def _centered() -> np.ndarray:
        v = rng.normal(0.0, 0.4, size=(k_total,)).astype(np.float64)
        return v - float(np.mean(v))

    return DonorRetrievalFeatures(
        sample_id=sample_id,
        gene_id=gene_id,
        delta_mu=_centered(),
        delta_axis_c=_centered(),
        delta_kiso_raw=_centered(),
        delta_kiso_signed=_centered(),
        delta_cg=_centered(),
        axis_c_mass=0.8,
        kiso_mass=1.4,
        cg_mass=0.9,
        mean_polarity_cos=0.65,
    )


def _make_perturbed_model(
    *,
    d_cis: int = 6,
    d_iso: int = 4,
    d_trans: int = 6,
    p_drop: float = 0.0,
    seed: int = 41,
) -> IsoGemmaCisTransV2:
    cfg = IsoGemmaV2Config(
        d_cis=d_cis,
        d_iso=d_iso,
        d_trans=d_trans,
        d_hidden=12,
        rank_h=4,
        rank_j=4,
        rank_iso=4,
        p_drop_kiso=p_drop,
        p_drop_cg=p_drop,
        p_drop_axis_c=p_drop,
        h_max=4.0,
        j_max=4.0,
        iso_max=4.0,
        allow_training_on_eval_only_outputs=False,
    )
    model = IsoGemmaCisTransV2(cfg, dtype=torch.float64)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for param in model.parameters():
            param.add_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.25)
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 1. Constants & Config Validation Guards (D037 / D038)
# ---------------------------------------------------------------------------


def test_retrieval_v2_constants_and_config_guards() -> None:
    assert isinstance(STAGE2D_CHECKPOINT_SCHEMA_VERSION, int)
    assert STAGE2D_CHECKPOINT_SCHEMA_VERSION >= 1
    assert isinstance(V2_SWAP_TOL, float)
    assert 0.0 < V2_SWAP_TOL <= 1e-12

    with pytest.raises(ValueError):
        IsoGemmaV2Config(allow_training_on_eval_only_outputs=True)
    with pytest.raises(ValueError):
        Stage2DTrainConfig(allow_training_on_eval_only_outputs=True)
    with pytest.raises(ValueError):
        SignedDualKernelConfig(tau_kiso=0.0)
    with pytest.raises(ValueError):
        SignedDualKernelConfig(cg_power=0.5)
    with pytest.raises(ValueError):
        SignedDualKernelConfig(eps_smooth=0.5)
    with pytest.raises(ValueError):
        IsoGemmaV2Config(p_drop_kiso=1.0)
    with pytest.raises(ValueError):
        IsoGemmaV2Config(h_max=0.0)


# ---------------------------------------------------------------------------
# 2. Orthogonal {B_tilde, pair_B, P_perp} Decomposition Geometry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k_total", "m_sites", "has_unk"),
    [
        (4, 2, False),
        (5, 2, False),  # K > 1 + M + n_pairs -> strictly non-trivial P_perp!
        (5, 2, True),   # K_known = 4 + UNK slot
        (8, 3, False),
        (3, 0, False),  # 0 sites -> P_perp projects onto zero-mean subspace
    ],
)
def test_build_gene_splicing_geometry_orthogonality_and_no_likelihood_access(
    k_total: int,
    m_sites: int,
    has_unk: bool,
) -> None:
    probs = tuple(1.0 / k_total for _ in range(k_total))
    sample = _make_sample(
        sample_id="s_geom",
        gene_id=f"ENSG_G_{k_total}_{m_sites}_{int(has_unk)}",
        probs=probs,
        m_sites=m_sites,
        has_unk=has_unk,
        seed=100 + k_total + m_sites,
    )
    geom = build_gene_splicing_geometry(sample)
    assert isinstance(geom, GeneSplicingGeometry)
    assert geom.gene_id == sample.gene_id
    assert geom.transcript_ids == sample.transcript_ids
    assert geom.k_total == k_total
    assert geom.k_known == (k_total - 1 if has_unk else k_total)
    assert geom.m_sites == m_sites
    assert geom.n_pairs == len(sample.active_pairs)

    assert geom.b_full.shape == (k_total, m_sites)
    assert geom.pair_b.shape == (k_total, geom.n_pairs)
    assert geom.p_perp.shape == (k_total, k_total)

    # Exact float64 symmetric idempotent P_perp orthogonal to [1, B, pair_B]
    p_perp = geom.p_perp.astype(np.float64)
    assert np.all(np.isfinite(p_perp))
    assert np.allclose(p_perp, p_perp.T, atol=1e-12, rtol=0.0)
    assert np.allclose(p_perp @ p_perp, p_perp, atol=1e-12, rtol=0.0)
    assert np.allclose(p_perp @ np.ones((k_total,), dtype=np.float64), 0.0, atol=1e-12, rtol=0.0)
    if m_sites > 0:
        assert np.allclose(p_perp @ geom.b_full, 0.0, atol=1e-12, rtol=0.0)
    if geom.n_pairs > 0:
        assert np.allclose(p_perp @ geom.pair_b, 0.0, atol=1e-12, rtol=0.0)

    # For K=5, M=2 (has_unk=False), 1 + 2 + 1 = 4 basis vectors < 5 -> P_perp has trace >= 1
    if k_total == 5 and m_sites == 2 and not has_unk:
        assert float(np.trace(p_perp)) == pytest.approx(1.0, abs=1e-10)

    # Structural-only invariance: drastically changing likelihoods leaves geometry bit-identical
    alt_probs = tuple(0.85 if i == 0 else 0.15 / (k_total - 1) for i in range(k_total))
    alt_sample = replace(
        sample,
        likelihoods=_make_diagonal_likelihoods(alt_probs, gene_id=sample.gene_id, sample_id="s_geom"),
    )
    geom_alt = build_gene_splicing_geometry(alt_sample)
    assert np.array_equal(geom.b_full, geom_alt.b_full)
    assert np.array_equal(geom.pair_b, geom_alt.pair_b)
    assert np.array_equal(geom.p_perp, geom_alt.p_perp)


# ---------------------------------------------------------------------------
# 3. SignedDualKernelRetriever: Signed K_iso Polarity, Donor-Free EB Shrinkage, Axis C
# ---------------------------------------------------------------------------


def test_signed_dual_kernel_retriever_polarity_gating_eb_shrinkage_and_axis_c() -> None:
    gid = "ENSG00000001001"
    ctrl_probs = (0.25, 0.25, 0.25, 0.25)
    donor_probs = (0.65, 0.15, 0.10, 0.10)
    ctrl_anchor = np.zeros((4,), dtype=np.float64)

    # Training corpus in HepG2 with donor RBP "PTBP1"
    s_tr_ctrl = _make_sample(
        sample_id="s_tr_ctrl",
        gene_id=gid,
        probs=ctrl_probs,
        anchor_logits=ctrl_anchor,
        cell_context="HepG2",
        perturbation_id="CTRL",
        is_control=True,
    )
    s_tr_ptbp1 = _make_sample(
        sample_id="s_tr_ptbp1",
        gene_id=gid,
        probs=donor_probs,
        anchor_logits=ctrl_anchor,
        cell_context="HepG2",
        perturbation_id="PTBP1",
        is_control=False,
    )
    train_ds = Stage2Dataset([s_tr_ctrl, s_tr_ptbp1], build_within_platform_contrasts([s_tr_ctrl, s_tr_ptbp1]))

    # Query samples:
    # 1. POS_MATE: PPI-connected to PTBP1 with +1 cosine CellGemma alignment
    # 2. NEG_MATE: PPI-connected to PTBP1 with -1 cosine CellGemma alignment (repressor-activator polarity flip!)
    # 3. ORPHAN: zero PPI edges (donor-free) and orthogonal CellGemma vector -> EB shrinks to 0
    # 4. TRANSPORT_PTBP1: same RBP PTBP1 in unseen context K562 -> Axis C cross-context transfer
    s_q_pos = _make_sample(
        sample_id="s_q_pos",
        gene_id=gid,
        probs=ctrl_probs,
        anchor_logits=ctrl_anchor,
        cell_context="K562",
        perturbation_id="POS_MATE",
        is_control=False,
    )
    s_q_neg = _make_sample(
        sample_id="s_q_neg",
        gene_id=gid,
        probs=ctrl_probs,
        anchor_logits=ctrl_anchor,
        cell_context="K562",
        perturbation_id="NEG_MATE",
        is_control=False,
    )
    s_q_orphan = _make_sample(
        sample_id="s_q_orphan",
        gene_id=gid,
        probs=ctrl_probs,
        anchor_logits=ctrl_anchor,
        cell_context="K562",
        perturbation_id="ORPHAN",
        is_control=False,
    )
    s_q_transport = _make_sample(
        sample_id="s_q_transport",
        gene_id=gid,
        probs=ctrl_probs,
        anchor_logits=ctrl_anchor,
        cell_context="K562",
        perturbation_id="PTBP1",
        is_control=False,
    )
    s_q_ctrl = _make_sample(
        sample_id="s_q_ctrl",
        gene_id=gid,
        probs=ctrl_probs,
        anchor_logits=ctrl_anchor,
        cell_context="K562",
        perturbation_id="CTRL",
        is_control=True,
    )

    hepg2_cell = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    k562_cell = np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    ctrl_vec = np.zeros((6,), dtype=np.float64)
    v_ptbp1 = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v_pos = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v_neg = np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    v_orphan = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float64)

    descs = {
        "s_tr_ctrl": _make_descriptor(
            "s_tr_ctrl", cell_context="HepG2", perturbation_id="CTRL", is_control=True, cell_vec=hepg2_cell, pert_vec=ctrl_vec, ctrl_vec=ctrl_vec
        ),
        "s_tr_ptbp1": _make_descriptor(
            "s_tr_ptbp1", cell_context="HepG2", perturbation_id="PTBP1", is_control=False, cell_vec=hepg2_cell, pert_vec=v_ptbp1, ctrl_vec=ctrl_vec
        ),
        "s_q_pos": _make_descriptor(
            "s_q_pos", cell_context="K562", perturbation_id="POS_MATE", is_control=False, cell_vec=k562_cell, pert_vec=v_pos, ctrl_vec=ctrl_vec
        ),
        "s_q_neg": _make_descriptor(
            "s_q_neg", cell_context="K562", perturbation_id="NEG_MATE", is_control=False, cell_vec=k562_cell, pert_vec=v_neg, ctrl_vec=ctrl_vec
        ),
        "s_q_orphan": _make_descriptor(
            "s_q_orphan", cell_context="K562", perturbation_id="ORPHAN", is_control=False, cell_vec=k562_cell, pert_vec=v_orphan, ctrl_vec=ctrl_vec
        ),
        "s_q_transport": _make_descriptor(
            "s_q_transport", cell_context="K562", perturbation_id="PTBP1", is_control=False, cell_vec=k562_cell, pert_vec=v_ptbp1, ctrl_vec=ctrl_vec
        ),
        "s_q_ctrl": _make_descriptor(
            "s_q_ctrl", cell_context="K562", perturbation_id="CTRL", is_control=True, cell_vec=k562_cell, pert_vec=ctrl_vec, ctrl_vec=ctrl_vec
        ),
    }

    ppi_gene_ids = ("PTBP1", "POS_MATE", "NEG_MATE", "ORPHAN")
    ppi_kernel = np.array(
        [
            [0.0, 0.9, 0.9, 0.0],
            [0.9, 0.0, 0.0, 0.0],
            [0.9, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )

    retriever_lo_tau = SignedDualKernelRetriever(
        SignedDualKernelConfig(
            tau_gene=0.5,
            tau_kiso=0.5,
            tau_cg=0.5,
            tau_axis_c=0.5,
            cg_power=2.0,
            eps_smooth=0.01,
            use_basal_scaling=True,
            max_abs_delta=4.0,
            seed=7,
        )
    )
    assert retriever_lo_tau.is_fitted is False
    with pytest.raises((ValueError, RuntimeError)):
        retriever_lo_tau.retrieve_sample(s_q_pos, descs["s_q_pos"])

    retriever_lo_tau.fit(train_ds, descs, ppi_kernel=ppi_kernel, ppi_gene_ids=ppi_gene_ids)
    assert retriever_lo_tau.is_fitted is True

    d_ctrl = retriever_lo_tau.retrieve_sample(s_q_ctrl, descs["s_q_ctrl"])
    d_pos = retriever_lo_tau.retrieve_sample(s_q_pos, descs["s_q_pos"])
    d_neg = retriever_lo_tau.retrieve_sample(s_q_neg, descs["s_q_neg"])
    d_orphan = retriever_lo_tau.retrieve_sample(s_q_orphan, descs["s_q_orphan"])
    d_transport = retriever_lo_tau.retrieve_sample(s_q_transport, descs["s_q_transport"])

    # Control sample has identically zero shift vectors and zero masses
    for arr in (d_ctrl.delta_mu, d_ctrl.delta_axis_c, d_ctrl.delta_kiso_raw, d_ctrl.delta_kiso_signed, d_ctrl.delta_cg):
        assert arr.shape == (4,)
        assert arr.dtype == np.float64
        assert np.max(np.abs(arr)) == 0.0
    assert d_ctrl.axis_c_mass == 0.0
    assert d_ctrl.kiso_mass == 0.0
    assert d_ctrl.cg_mass == 0.0

    # Zero-centered float64 invariant across all non-control retrievals
    for feat in (d_pos, d_neg, d_orphan, d_transport):
        assert feat.axis_c_mass >= 0.0
        assert feat.kiso_mass >= 0.0
        assert feat.cg_mass >= 0.0
        for arr in (feat.delta_mu, feat.delta_axis_c, feat.delta_kiso_raw, feat.delta_kiso_signed, feat.delta_cg):
            assert arr.shape == (4,)
            assert arr.dtype == np.float64
            assert np.all(np.isfinite(arr))
            assert abs(float(np.mean(arr))) < 1e-10

    # Signed K_iso polarity gating resolves aligned (+1) vs anti-aligned (-1) PPI neighbors
    assert d_pos.kiso_mass > 0.0
    assert d_neg.kiso_mass > 0.0
    assert d_pos.mean_polarity_cos > 0.0
    assert d_neg.mean_polarity_cos < 0.0
    assert float(np.dot(d_pos.delta_kiso_signed, d_pos.delta_kiso_raw)) > 0.0
    assert float(np.dot(d_neg.delta_kiso_signed, d_neg.delta_kiso_raw)) < 0.0

    # Donor-free orphan shrinks strictly to 0 on K_iso and orthogonal CellGemma cosine
    assert d_orphan.kiso_mass == pytest.approx(0.0)
    assert np.allclose(d_orphan.delta_kiso_raw, 0.0, atol=1e-12)
    assert np.allclose(d_orphan.delta_kiso_signed, 0.0, atol=1e-12)
    assert d_orphan.axis_c_mass == pytest.approx(0.0)
    assert np.allclose(d_orphan.delta_axis_c, 0.0, atol=1e-12)
    assert np.allclose(d_orphan.delta_cg, 0.0, atol=1e-12)

    # Larger tau_kiso shrinks K_iso donor shift monotonically toward 0 (EB shrinkage)
    retriever_hi_tau = SignedDualKernelRetriever(
        SignedDualKernelConfig(
            tau_gene=0.5,
            tau_kiso=50.0,
            tau_cg=0.5,
            tau_axis_c=0.5,
            cg_power=2.0,
            eps_smooth=0.01,
            use_basal_scaling=True,
            max_abs_delta=4.0,
            seed=7,
        )
    ).fit(train_ds, descs, ppi_kernel=ppi_kernel, ppi_gene_ids=ppi_gene_ids)
    d_pos_hi = retriever_hi_tau.retrieve_sample(s_q_pos, descs["s_q_pos"])
    assert float(np.linalg.norm(d_pos_hi.delta_kiso_raw)) < float(np.linalg.norm(d_pos.delta_kiso_raw))

    # Axis C cross-context transfer powers K562 Transport for seen train RBP PTBP1
    assert d_transport.axis_c_mass > 0.0
    assert float(np.linalg.norm(d_transport.delta_axis_c)) > 0.0

    # Strict leave-self-out on train sample avoids self-leakage
    d_self = retriever_lo_tau.retrieve_sample(
        s_tr_ptbp1,
        descs["s_tr_ptbp1"],
        exclude_self_pert=True,
        exclude_same_context_for_axis_c=True,
    )
    assert d_self.axis_c_mass == pytest.approx(0.0)
    assert np.allclose(d_self.delta_axis_c, 0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Strictly Relative Shift (Zero HepG2 Shrinkage) & Exact Zero-at-Control
# ---------------------------------------------------------------------------


def test_strictly_relative_shift_invariance_and_zero_at_control_identity() -> None:
    model = _make_perturbed_model(d_cis=6, d_iso=4, d_trans=6, p_drop=0.0, seed=55)
    gid = "ENSG00000001001"
    hepg2_anchor = np.array([0.4, -0.2, -0.1, -0.1], dtype=np.float64)
    context_offset = np.array([-0.9, 0.7, 0.4, -0.2], dtype=np.float64)  # zero-centered K562/Schubert shift
    k562_anchor = hepg2_anchor + context_offset

    s_hepg2 = _make_sample(
        sample_id="s_hepg2_kd",
        gene_id=gid,
        probs=(0.3, 0.3, 0.2, 0.2),
        anchor_logits=hepg2_anchor,
        cell_context="HepG2",
        perturbation_id="HNRNPC",
        is_control=False,
        seed=71,
    )
    s_k562 = replace(s_hepg2, sample_id="s_k562_kd", cell_context="K562", anchor_logits=k562_anchor)

    cell_vec = np.array([0.5, -0.3, 0.2, 0.1, -0.4, 0.6], dtype=np.float64)
    ctrl_vec = np.zeros((6,), dtype=np.float64)
    pert_vec = np.array([0.8, -0.2, 0.4, -0.6, 0.3, -0.1], dtype=np.float64)
    desc_hepg2 = _make_descriptor(
        "s_hepg2_kd", cell_context="HepG2", perturbation_id="HNRNPC", is_control=False, cell_vec=cell_vec, pert_vec=pert_vec, ctrl_vec=ctrl_vec
    )
    desc_k562 = _make_descriptor(
        "s_k562_kd", cell_context="K562", perturbation_id="HNRNPC", is_control=False, cell_vec=cell_vec, pert_vec=pert_vec, ctrl_vec=ctrl_vec
    )

    donor_hepg2 = _make_donor("s_hepg2_kd", gid, 4, is_control=False, seed=81)
    donor_k562 = replace(donor_hepg2, sample_id="s_k562_kd")

    pred_hepg2 = model.forward_sample(s_hepg2, desc_hepg2, donor_hepg2, apply_evidence_dropout=False)
    pred_k562 = model.forward_sample(s_k562, desc_k562, donor_k562, apply_evidence_dropout=False)

    assert isinstance(pred_hepg2, IsoGemmaV2Prediction)
    assert float(torch.linalg.norm(pred_hepg2.delta_eta_total).item()) > 1e-4

    # Relative shift must be invariant to context anchor offset (zero absolute-level HepG2 shrinkage!)
    assert torch.allclose(pred_k562.delta_eta_total, pred_hepg2.delta_eta_total, atol=1e-12, rtol=0.0)
    logit_diff = (pred_k562.biological_logits - pred_hepg2.biological_logits).detach().cpu().numpy()
    assert np.allclose(logit_diff, context_offset, atol=1e-12, rtol=0.0)
    assert np.allclose(
        pred_k562.biological_logits.detach().cpu().numpy(),
        k562_anchor + pred_k562.delta_eta_total.detach().cpu().numpy(),
        atol=1e-12,
        rtol=0.0,
    )

    # Exact zero-at-control identity even with randomized non-zero weights
    s_ctrl = replace(s_k562, sample_id="s_k562_ctrl", perturbation_id="CTRL", moa_family="CTRL", is_control=True)
    desc_ctrl = _make_descriptor(
        "s_k562_ctrl", cell_context="K562", perturbation_id="CTRL", is_control=True, cell_vec=cell_vec, pert_vec=ctrl_vec, ctrl_vec=ctrl_vec
    )
    donor_ctrl = _make_donor("s_k562_ctrl", gid, 4, is_control=True)

    pred_ctrl = model.forward_sample(s_ctrl, desc_ctrl, donor_ctrl, apply_evidence_dropout=False)
    assert torch.max(torch.abs(pred_ctrl.delta_h_tilde)).item() == 0.0
    assert torch.max(torch.abs(pred_ctrl.delta_j)).item() == 0.0
    assert torch.max(torch.abs(pred_ctrl.delta_eta_iso)).item() == 0.0
    assert torch.max(torch.abs(pred_ctrl.delta_eta_total)).item() == 0.0
    assert np.allclose(pred_ctrl.biological_logits.detach().cpu().numpy(), k562_anchor, atol=1e-14, rtol=0.0)
    assert np.allclose(pred_ctrl.pi_biological.detach().cpu().numpy(), _softmax(k562_anchor), atol=1e-14, rtol=0.0)


# ---------------------------------------------------------------------------
# 5. Evidence Dropout (Active in train(), Deterministic in eval()) & KD Scaling
# ---------------------------------------------------------------------------


def test_evidence_dropout_train_vs_eval_and_kd_efficacy_scaling() -> None:
    model = _make_perturbed_model(d_cis=6, d_iso=4, d_trans=6, p_drop=0.5, seed=67)
    gid = "ENSG00000001002"
    anchor = np.array([0.2, -0.1, -0.05, -0.05], dtype=np.float64)
    sample = _make_sample(sample_id="s_kd", gene_id=gid, probs=(0.4, 0.3, 0.2, 0.1), anchor_logits=anchor, is_control=False, seed=68)
    desc = _make_descriptor(
        "s_kd",
        perturbation_id="HNRNPC",
        is_control=False,
        cell_vec=np.ones((6,), dtype=np.float64),
        pert_vec=np.array([0.5, -0.4, 0.3, 0.2, -0.1, 0.6], dtype=np.float64),
        ctrl_vec=np.zeros((6,), dtype=np.float64),
    )
    donor = _make_donor("s_kd", gid, 4, is_control=False, seed=69)

    # eval() mode MUST be strictly deterministic regardless of RNG seed
    model.eval()
    torch.manual_seed(1)
    eval_pred_1 = model.forward_sample(sample, desc, donor)
    torch.manual_seed(9999)
    eval_pred_2 = model.forward_sample(sample, desc, donor)
    assert torch.equal(eval_pred_1.biological_logits, eval_pred_2.biological_logits)
    assert torch.equal(eval_pred_1.delta_eta_total, eval_pred_2.delta_eta_total)

    # train() mode with apply_evidence_dropout=True MUST stochastically drop donor slots across draws
    model.train()
    torch.manual_seed(1234)
    train_draws = [
        model.forward_sample(sample, desc, donor, apply_evidence_dropout=True).biological_logits.detach().cpu().numpy()
        for _ in range(24)
    ]
    stacked = np.vstack(train_draws)
    assert float(np.max(np.std(stacked, axis=0))) > 1e-6

    # train() mode with apply_evidence_dropout=False remains deterministic
    torch.manual_seed(11)
    nodrop_1 = model.forward_sample(sample, desc, donor, apply_evidence_dropout=False)
    torch.manual_seed(22)
    nodrop_2 = model.forward_sample(sample, desc, donor, apply_evidence_dropout=False)
    assert torch.equal(nodrop_1.biological_logits, nodrop_2.biological_logits)

    # KD-efficacy scaling: kd_efficacy_score == 0.0 -> 0.0 shift; monotone norm growth 0.0 < 0.5 < 1.0
    model.eval()
    kd_zero = KdEfficacyRecord(
        sample_id="s_kd",
        perturbation_id="HNRNPC",
        cell_context="HepG2",
        is_control=False,
        target_gene_id="ENSG00000092199",
        treated_tpm=100.0,
        basal_ctrl_tpm=100.0,
        kd_log2fc=0.0,
        kd_efficacy_score=0.0,
        is_empirical=True,
    )
    kd_half = replace(kd_zero, treated_tpm=50.0, kd_log2fc=-1.0, kd_efficacy_score=0.5)
    kd_full = replace(kd_zero, treated_tpm=5.0, kd_log2fc=-4.3, kd_efficacy_score=1.0)

    pred_zero = model.forward_sample(sample, desc, donor, kd_record=kd_zero, apply_evidence_dropout=False)
    pred_half = model.forward_sample(sample, desc, donor, kd_record=kd_half, apply_evidence_dropout=False)
    pred_full = model.forward_sample(sample, desc, donor, kd_record=kd_full, apply_evidence_dropout=False)

    assert torch.max(torch.abs(pred_zero.delta_eta_total)).item() <= 1e-12
    assert np.allclose(pred_zero.biological_logits.detach().cpu().numpy(), anchor, atol=1e-12, rtol=0.0)
    norm_half = float(torch.linalg.norm(pred_half.delta_eta_total).item())
    norm_full = float(torch.linalg.norm(pred_full.delta_eta_total).item())
    assert 0.0 < norm_half < norm_full


# ---------------------------------------------------------------------------
# 6. < 1e-12 CPU float64 0 <-> 1 Site-Swap & Pair-Reversal Equivariance
# ---------------------------------------------------------------------------


def test_cpu_float64_site_swap_and_pair_reversal_equivariance_below_1e12() -> None:
    model = _make_perturbed_model(d_cis=6, d_iso=4, d_trans=6, p_drop=0.0, seed=101)
    # Include K=5, M=2 so P_perp is strictly non-trivial alongside B_tilde and pair_B!
    s_k5 = _make_sample(
        sample_id="s_swap_k5",
        gene_id="ENSG00000005001",
        probs=(0.25, 0.20, 0.20, 0.20, 0.15),
        m_sites=2,
        has_unk=False,
        seed=102,
    )
    s_k8 = _make_sample(
        sample_id="s_swap_k8",
        gene_id="ENSG00000008001",
        probs=(0.18, 0.14, 0.12, 0.11, 0.13, 0.12, 0.10, 0.10),
        m_sites=3,
        has_unk=False,
        seed=103,
    )
    cell_vec = np.array([0.2, 0.4, -0.1, 0.3, -0.5, 0.1], dtype=np.float64)
    ctrl_vec = np.zeros((6,), dtype=np.float64)
    pert_vec = np.array([-0.6, 0.5, 0.4, -0.2, 0.7, -0.3], dtype=np.float64)
    descs = {
        s_k5.sample_id: _make_descriptor(s_k5.sample_id, perturbation_id="HNRNPC", is_control=False, cell_vec=cell_vec, pert_vec=pert_vec, ctrl_vec=ctrl_vec),
        s_k8.sample_id: _make_descriptor(s_k8.sample_id, perturbation_id="PTBP1", is_control=False, cell_vec=cell_vec, pert_vec=pert_vec, ctrl_vec=ctrl_vec),
    }
    donors = {
        (s_k5.sample_id, s_k5.gene_id): _make_donor(s_k5.sample_id, s_k5.gene_id, 5, seed=104),
        (s_k8.sample_id, s_k8.gene_id): _make_donor(s_k8.sample_id, s_k8.gene_id, 8, seed=105),
    }

    # 1. Explicit manual single-site 0 <-> 1 swap on site m=0 of K=5, M=2
    base_pred = model.forward_sample(s_k5, descs[s_k5.sample_id], donors[(s_k5.sample_id, s_k5.gene_id)], apply_evidence_dropout=False)
    assert float(torch.max(torch.abs(base_pred.delta_h_tilde)).item()) > 1e-4
    assert float(torch.max(torch.abs(base_pred.delta_j)).item()) > 1e-5

    swapped_b = s_k5.b_tilde.copy()
    swapped_b[:, 0] *= -1.0
    swapped_c0 = s_k5.site_choice0_features.copy()
    swapped_c1 = s_k5.site_choice1_features.copy()
    swapped_c0[0], swapped_c1[0] = s_k5.site_choice1_features[0].copy(), s_k5.site_choice0_features[0].copy()
    s_k5_swap0 = replace(s_k5, b_tilde=swapped_b, site_choice0_features=swapped_c0, site_choice1_features=swapped_c1)

    swap0_pred = model.forward_sample(s_k5_swap0, descs[s_k5.sample_id], donors[(s_k5.sample_id, s_k5.gene_id)], apply_evidence_dropout=False)

    expected_h = base_pred.delta_h_tilde.clone()
    expected_h[0] = -expected_h[0]
    expected_j = -base_pred.delta_j  # single pair (0, 1) contains site 0 -> flips sign

    assert float(torch.max(torch.abs(swap0_pred.delta_h_tilde - expected_h)).item()) < 1e-12
    assert float(torch.max(torch.abs(swap0_pred.delta_j - expected_j)).item()) < 1e-12
    assert float(torch.max(torch.abs(swap0_pred.delta_eta_iso - base_pred.delta_eta_iso)).item()) < 1e-12
    assert float(torch.max(torch.abs(swap0_pred.biological_logits - base_pred.biological_logits)).item()) < 1e-12
    assert float(torch.max(torch.abs(swap0_pred.pi_biological - base_pred.pi_biological)).item()) < 1e-12

    # 2. Explicit manual (m, m') <-> (m', m) pair-reversal equivariance via active_pairs_override
    geom_rev = build_gene_splicing_geometry(s_k5, active_pairs_override=((1, 0),))
    rev_pred = model.forward_sample(
        s_k5,
        descs[s_k5.sample_id],
        donors[(s_k5.sample_id, s_k5.gene_id)],
        geometry=geom_rev,
        apply_evidence_dropout=False,
    )
    assert float(torch.max(torch.abs(rev_pred.delta_j - base_pred.delta_j)).item()) < 1e-12
    assert float(torch.max(torch.abs(rev_pred.delta_h_tilde - base_pred.delta_h_tilde)).item()) < 1e-12
    assert float(torch.max(torch.abs(rev_pred.delta_eta_iso - base_pred.delta_eta_iso)).item()) < 1e-12
    assert float(torch.max(torch.abs(rev_pred.pi_biological - base_pred.pi_biological)).item()) < 1e-12

    # 3. Built-in audit_v2_swap_equivariance across both K=5 (M=2) and K=8 (M=3)
    report = audit_v2_swap_equivariance(
        model,
        [s_k5, s_k8],
        descs,
        donors,
        tol=V2_SWAP_TOL,
        max_genes=10,
    )
    assert isinstance(report, SwapEquivarianceReport)
    assert report.passed is True
    assert report.max_overall_err < 1e-12
    assert report.max_h_tilde_err < 1e-12
    assert report.max_j_err < 1e-12
    assert report.max_pi_err < 1e-12
    assert report.n_sites_tested >= 5
    assert report.n_pairs_tested >= 4


# ---------------------------------------------------------------------------
# 7. Fair zero_delta_j=True MarginalOnlyAblation
# ---------------------------------------------------------------------------


def test_fair_zero_delta_j_marginal_only_ablation() -> None:
    model = _make_perturbed_model(d_cis=6, d_iso=4, d_trans=6, p_drop=0.0, seed=131)
    s_ctrl = _make_sample(sample_id="s_ctrl", gene_id="ENSG00000001001", probs=(0.25, 0.25, 0.25, 0.25), is_control=True, m_sites=2, seed=132)
    s_kd = _make_sample(sample_id="s_kd", gene_id="ENSG00000001001", probs=(0.45, 0.15, 0.10, 0.30), is_control=False, m_sites=2, seed=133)
    ds = Stage2Dataset([s_ctrl, s_kd], build_within_platform_contrasts([s_ctrl, s_kd]))

    cell_vec = np.array([0.3, -0.2, 0.5, 0.1, -0.4, 0.2], dtype=np.float64)
    ctrl_vec = np.zeros((6,), dtype=np.float64)
    pert_vec = np.array([0.7, -0.6, 0.2, 0.4, -0.3, 0.5], dtype=np.float64)
    descs = {
        "s_ctrl": _make_descriptor("s_ctrl", perturbation_id="CTRL", is_control=True, cell_vec=cell_vec, pert_vec=ctrl_vec, ctrl_vec=ctrl_vec),
        "s_kd": _make_descriptor("s_kd", perturbation_id="HNRNPC", is_control=False, cell_vec=cell_vec, pert_vec=pert_vec, ctrl_vec=ctrl_vec),
    }
    donors = {
        ("s_ctrl", s_ctrl.gene_id): _make_donor("s_ctrl", s_ctrl.gene_id, 4, is_control=True),
        ("s_kd", s_kd.gene_id): _make_donor("s_kd", s_kd.gene_id, 4, is_control=False, seed=134),
    }

    pred_full = model.forward_sample(s_kd, descs["s_kd"], donors[("s_kd", s_kd.gene_id)], zero_delta_j=False, apply_evidence_dropout=False)
    pred_marg = model.forward_sample(s_kd, descs["s_kd"], donors[("s_kd", s_kd.gene_id)], zero_delta_j=True, apply_evidence_dropout=False)

    assert float(torch.max(torch.abs(pred_full.delta_j)).item()) > 1e-5
    assert float(torch.max(torch.abs(pred_marg.delta_j)).item()) == 0.0
    # Identical marginal and orthogonal residual heads under fair ablation
    assert torch.allclose(pred_marg.delta_h_tilde, pred_full.delta_h_tilde, atol=1e-12, rtol=0.0)
    assert torch.allclose(pred_marg.delta_eta_iso, pred_full.delta_eta_iso, atol=1e-12, rtol=0.0)

    # Dataset-level inference enforces zero delta_j identically and valid simplex probabilities
    ds_preds = model.predict_dataset(ds, descs, donors, model_name="MarginalOnlyAblationV2", zero_delta_j=True)
    assert set(ds_preds.keys()) == {("s_ctrl", s_ctrl.gene_id), ("s_kd", s_kd.gene_id)}
    for pred in ds_preds.values():
        assert isinstance(pred, BaselinePrediction)
        assert pred.model_name == "MarginalOnlyAblationV2"
        assert np.all(pred.delta_j == 0.0)
        assert np.all(np.isfinite(pred.biological_logits))
        assert np.isclose(float(np.sum(pred.pi_biological)), 1.0, atol=1e-12)


# ---------------------------------------------------------------------------
# 8. weights_only=True SHA-256 Checkpoint Round-Trip & Stage2DTrainer Smoke
# ---------------------------------------------------------------------------


def test_stage2d_checkpoint_sha256_roundtrip_tamper_detection_and_trainer_smoke(tmp_path: Path) -> None:
    model_a = _make_perturbed_model(d_cis=6, d_iso=4, d_trans=6, p_drop=0.25, seed=201)
    model_b = _make_perturbed_model(d_cis=6, d_iso=4, d_trans=6, p_drop=0.25, seed=202)

    ckpt_a = tmp_path / "isogemma_v2_a.pt"
    ckpt_b = tmp_path / "isogemma_v2_b.pt"
    manifest_a = save_stage2d_checkpoint(
        ckpt_a,
        model_a,
        retriever_sha256="a" * 64,
        vocab_sha256="b" * 64,
        zero_delta_j=False,
        metadata={"milestone": "M14.6"},
    )
    save_stage2d_checkpoint(ckpt_b, model_b, retriever_sha256="a" * 64, vocab_sha256="b" * 64, zero_delta_j=False)

    assert isinstance(manifest_a, Stage2DCheckpointManifest)
    assert manifest_a.schema_version == STAGE2D_CHECKPOINT_SCHEMA_VERSION
    assert len(manifest_a.state_sha256) == 64
    assert manifest_a.retriever_sha256 == "a" * 64
    assert manifest_a.vocab_sha256 == "b" * 64
    assert manifest_a.zero_delta_j is False

    loaded_model, loaded_manifest = load_stage2d_checkpoint(ckpt_a, map_location="cpu")
    assert loaded_manifest.state_sha256 == manifest_a.state_sha256
    assert loaded_manifest.vocab_sha256 == "b" * 64

    s_kd = _make_sample(sample_id="s_ck", gene_id="ENSG00000001001", probs=(0.4, 0.3, 0.2, 0.1), is_control=False, seed=203)
    desc = _make_descriptor(
        "s_ck",
        perturbation_id="HNRNPC",
        is_control=False,
        cell_vec=np.ones((6,), dtype=np.float64),
        pert_vec=np.array([0.4, -0.3, 0.2, 0.1, -0.5, 0.3], dtype=np.float64),
        ctrl_vec=np.zeros((6,), dtype=np.float64),
    )
    donor = _make_donor("s_ck", s_kd.gene_id, 4, is_control=False, seed=204)

    model_a.eval()
    loaded_model.eval()
    p_orig = model_a.forward_sample(s_kd, desc, donor, apply_evidence_dropout=False)
    p_load = loaded_model.forward_sample(s_kd, desc, donor, apply_evidence_dropout=False)
    assert torch.allclose(p_orig.biological_logits, p_load.biological_logits, atol=1e-12, rtol=0.0)
    assert torch.allclose(p_orig.delta_j, p_load.delta_j, atol=1e-12, rtol=0.0)

    # Replacing checkpoint weights with different valid weights triggers SHA-256 tamper refusal
    ckpt_a.write_bytes(ckpt_b.read_bytes())
    with pytest.raises(ValueError):
        load_stage2d_checkpoint(ckpt_a, map_location="cpu")

    # Fast 2-epoch Stage2DTrainer smoke test (with swap audit and checkpoint persistence)
    gid = "ENSG00000001001"
    s_tr_c = _make_sample(sample_id="tr_c", gene_id=gid, probs=(0.25, 0.25, 0.25, 0.25), is_control=True, seed=210)
    s_tr_t = _make_sample(sample_id="tr_t", gene_id=gid, probs=(0.55, 0.15, 0.15, 0.15), is_control=False, perturbation_id="HNRNPC", seed=211)
    s_va_c = _make_sample(sample_id="va_c", gene_id=gid, probs=(0.25, 0.25, 0.25, 0.25), is_control=True, seed=212)
    s_va_t = _make_sample(sample_id="va_t", gene_id=gid, probs=(0.50, 0.20, 0.15, 0.15), is_control=False, perturbation_id="PCBP2", seed=213)

    tr_ds = Stage2Dataset([s_tr_c, s_tr_t], build_within_platform_contrasts([s_tr_c, s_tr_t]))
    va_ds = Stage2Dataset([s_va_c, s_va_t], build_within_platform_contrasts([s_va_c, s_va_t]))

    c_vec = np.ones((6,), dtype=np.float64)
    z_vec = np.zeros((6,), dtype=np.float64)
    tr_descs = {
        "tr_c": _make_descriptor("tr_c", is_control=True, cell_vec=c_vec, pert_vec=z_vec, ctrl_vec=z_vec),
        "tr_t": _make_descriptor(
            "tr_t",
            perturbation_id="HNRNPC",
            is_control=False,
            cell_vec=c_vec,
            pert_vec=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
            ctrl_vec=z_vec,
        ),
    }
    va_descs = {
        "va_c": _make_descriptor("va_c", is_control=True, cell_vec=c_vec, pert_vec=z_vec, ctrl_vec=z_vec),
        "va_t": _make_descriptor(
            "va_t",
            perturbation_id="PCBP2",
            is_control=False,
            cell_vec=c_vec,
            pert_vec=np.array([0.8, 0.2, 0.0, 0.0, 0.0, 0.0]),
            ctrl_vec=z_vec,
        ),
    }
    tr_donors = {
        ("tr_c", gid): _make_donor("tr_c", gid, 4, is_control=True),
        ("tr_t", gid): _make_donor("tr_t", gid, 4, is_control=False, seed=214),
    }
    va_donors = {
        ("va_c", gid): _make_donor("va_c", gid, 4, is_control=True),
        ("va_t", gid): _make_donor("va_t", gid, 4, is_control=False, seed=215),
    }

    trained_model = IsoGemmaCisTransV2(
        IsoGemmaV2Config(d_cis=6, d_iso=4, d_trans=6, d_hidden=8, rank_h=2, rank_j=2, rank_iso=2, p_drop_kiso=0.2, p_drop_cg=0.2, p_drop_axis_c=0.2),
        dtype=torch.float64,
    )
    trainer = Stage2DTrainer(
        Stage2DTrainConfig(
            epochs=2,
            batch_size=2,
            learning_rate=1e-2,
            weight_decay=1e-4,
            early_stop_patience=2,
            zero_delta_j=False,
            device="cpu",
            dtype="float64",
            seed=7,
            verify_swap_after_train=True,
            swap_tol=V2_SWAP_TOL,
            allow_training_on_eval_only_outputs=False,
        )
    )
    out_ckpt = tmp_path / "trained_v2.pt"
    run_report = trainer.fit(
        trained_model,
        tr_ds,
        va_ds,
        tr_descs,
        va_descs,
        tr_donors,
        va_donors,
        checkpoint_path=out_ckpt,
        retriever_sha256="c" * 64,
        vocab_sha256="d" * 64,
        run_id="smoke_m146",
    )
    assert isinstance(run_report, Stage2DRunReport)
    assert run_report.run_id == "smoke_m146"
    assert len(run_report.epoch_history) == 2
    assert all(isinstance(e, Stage2DEpochMetrics) and e.all_finite for e in run_report.epoch_history)
    assert np.isfinite(run_report.best_val_contrast_jsd)
    assert run_report.swap_audit is not None
    assert run_report.swap_audit.passed is True
    assert run_report.swap_audit.max_overall_err < 1e-12
    assert run_report.checkpoint_path is not None
    assert run_report.checkpoint_sha256 is not None and len(run_report.checkpoint_sha256) == 64

    reloaded, reloaded_manifest = load_stage2d_checkpoint(out_ckpt, map_location="cpu")
    assert reloaded_manifest.state_sha256 == run_report.checkpoint_sha256
    assert isinstance(reloaded, IsoGemmaCisTransV2)
