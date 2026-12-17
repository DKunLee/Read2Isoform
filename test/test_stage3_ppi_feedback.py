"""Blind contract & invariant tests for `read2iso.stage3.ppi_rewire` and `read2iso.stage3.feedback` (`M15-T4`).

Written strictly against the public `.pyi` stubs and `M15` specification without reading `src/` bodies.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

import read2iso.benchmark as frozen_benchmark
from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.tokenizer_v2 import DesignIdentifiabilityReport
from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2Dataset,
    build_within_platform_contrasts,
)
from read2iso.stage3.domains_idr import (
    GeneStructuralProfile,
    IsoformStructuralDelta,
    ProteinRegionAnnotation,
    compute_isoform_structural_delta,
)
from read2iso.stage3.feedback import (
    STAGE3_FEEDBACK_TOL,
    Iso2StructFeedbackConfig,
    Iso2StructPpiFeedbackModel,
    ReliabilityFeatures,
    ReliabilityHeadConfig,
    SelectiveReliabilityHead,
    Zo1IsoOperator,
    Zo1IsoOperatorConfig,
    compute_systema_pearson_delta_pert,
    evaluate_pava,
    pava_isotonic_regression,
    project_logits_to_simplex,
)
from read2iso.stage3.ppi_rewire import (
    ALLOWED_STRING_CHANNELS,
    DEFAULT_STRING_MIN_CONFIDENCE,
    DEFAULT_STRING_TOP_M,
    FORBIDDEN_STRING_CHANNELS,
    GeneIsoformPpiKernel,
    IsoformPpiRewiringConfig,
    LeakFreePpiEdge,
    RawPpiEdge,
    StringChannelHygieneConfig,
    StringChannelScores,
    build_gene_isoform_ppi_kernel,
    combine_exp_db_score,
    compute_isoform_edge_retention,
    filter_leak_free_ppi_edges,
    verify_ppi_site_swap_invariance,
)

EXPECTED_FROZEN_CORE_HASH = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"


def _make_identifiability(gene_id: str, n_reads: int, n_isoforms: int) -> DesignIdentifiabilityReport:
    return DesignIdentifiabilityReport(
        gene_id=gene_id,
        n_reads=n_reads,
        n_isoforms=n_isoforms,
        numerical_rank=n_isoforms,
        nullspace_dim=0,
        kappa_design=1.5,
        singular_values=np.linspace(2.0, 1.33, n_isoforms, dtype=np.float64),
        collinear_pairs=(),
        zero_support_isoforms=(),
        status="IDENTIFIABLE",
    )


def _make_read_likelihoods(
    gene_id: str,
    sample_id: str,
    pi: np.ndarray,
    *,
    n_reads: int = 80,
) -> ReadLikelihoods:
    """Create diagonal-dominant sparse `ReadLikelihoods` whose empirical mass aligns with `pi`."""
    k = len(pi)
    counts = np.maximum(1, np.round(pi * n_reads).astype(int))
    total = int(counts.sum())
    rows = np.arange(total, dtype=np.int64)
    cols = np.repeat(np.arange(k, dtype=np.int64), counts)
    data = np.ones(total, dtype=np.float64)
    mat = sparse.csr_array((data, (rows, cols)), shape=(total, k), dtype=np.float64)
    return ReadLikelihoods(
        gene_id=gene_id,
        sample_id=sample_id,
        time=0.0,
        replicate=0,
        a=mat,
    )


def _make_layer_b_sample(
    sample_id: str,
    gene_id: str,
    *,
    cell_context: str,
    perturbation_id: str,
    is_control: bool,
    pi: np.ndarray,
    anchor_pi: np.ndarray | None = None,
    n_reads: int = 80,
) -> GeneLayerBSample:
    k = len(pi)
    tx_ids = tuple(f"{gene_id}_T{i + 1}" for i in range(k))
    ap = pi if anchor_pi is None else anchor_pi
    raw_logits = np.log(np.clip(ap, 1e-6, 1.0))
    anchor_logits = (raw_logits - np.mean(raw_logits)).astype(np.float64)
    # 2 binary sites for K=3 isoforms (centered in {-0.5, +0.5})
    b_tilde = np.array(
        [
            [-0.5, -0.5],
            [+0.5, -0.5],
            [-0.5, +0.5],
        ],
        dtype=np.float64,
    )[:k, :]
    active_pairs = ((0, 1),)
    liks = _make_read_likelihoods(gene_id, sample_id, pi, n_reads=n_reads)
    return GeneLayerBSample(
        sample_id=sample_id,
        cohort_id="SYNTH_COHORT",
        cell_context=cell_context,
        perturbation_id=perturbation_id,
        moa_family="control" if is_control else "splicing_rbp",
        platform="PACBIO_KINNEX",
        batch_id="B1",
        is_control=is_control,
        gene_id=gene_id,
        transcript_ids=tx_ids,
        has_unk=False,
        likelihoods=liks,
        identifiability=_make_identifiability(gene_id, liks.a.shape[0], k),
        identifiability_weight=1.0,
        anchor_logits=anchor_logits,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=np.zeros((2, 4), dtype=np.float64),
        site_choice1_features=np.ones((2, 4), dtype=np.float64),
        pair_distances=np.array([150.0], dtype=np.float64),
        isoform_features=np.zeros((k, 3), dtype=np.float64),
        unk_features=np.zeros((2,), dtype=np.float64),
        is_mode_b_expanded=False,
    )


def _make_sample_ppi_kernel(gene_ids: tuple[str, ...]) -> tuple[GeneIsoformPpiKernel, dict[str, dict[str, IsoformStructuralDelta]]]:
    raw_edges = [
        RawPpiEdge(gene_ids[0], gene_ids[1], "string_v12_exp_db", StringChannelScores(experimental=0.80, database=0.50)),
        RawPpiEdge(gene_ids[1], gene_ids[2], "string_v12_exp_db", StringChannelScores(experimental=0.60, database=0.60)),
        RawPpiEdge(gene_ids[2], gene_ids[3], "reactome", StringChannelScores(experimental=0.75, database=0.70), reactome_pathway_id="R-HSA-72163"),
        RawPpiEdge(gene_ids[0], gene_ids[3], "string_v12_exp_db", StringChannelScores(experimental=0.50, database=0.55)),
    ]
    edges, audit = filter_leak_free_ppi_edges(raw_edges, config=StringChannelHygieneConfig(min_confidence=0.7, top_m_neighbors=32))

    survival_by_gene: dict[str, dict[str, float]] = {}
    deltas_by_gene: dict[str, dict[str, IsoformStructuralDelta]] = {}
    tx_order: dict[str, tuple[str, ...]] = {}
    ctrl_usage: dict[str, np.ndarray] = {}
    for idx, gid in enumerate(gene_ids):
        profile = GeneStructuralProfile(
            gene_id=gid,
            gene_symbol=f"SYM{idx}",
            uniprot_accession=f"Q0000{idx}",
            canonical_aa_length=400,
            regions=(
                ProteinRegionAnnotation(f"{gid}_DOM", "RRM", "rigid_domain", "interpro", 51, 150, mean_plddt=91.0, is_interface_core=True),
                ProteinRegionAnnotation(f"{gid}_IDR", "IDR", "idr", "uniprot", 251, 350, mean_plddt=44.0, is_interface_core=False),
            ),
            hpa_compartments=("nuclear",),
            is_membrane_protein=False,
            mean_afdb_plddt=76.0,
        )
        t1, t2, t3 = f"{gid}_T1", f"{gid}_T2", f"{gid}_T3"
        tx_order[gid] = (t1, t2, t3)
        survival_by_gene[gid] = {t1: 0.95, t2: 0.55, t3: 0.12}
        deltas_by_gene[gid] = {
            t1: compute_isoform_structural_delta(profile, t1, [(1, 400)], is_ptc_nmd=False, survival_prob=0.95),
            t2: compute_isoform_structural_delta(profile, t2, [(1, 50), (151, 400)], is_ptc_nmd=False, survival_prob=0.55),
            t3: compute_isoform_structural_delta(profile, t3, [(1, 100)], is_ptc_nmd=True, survival_prob=0.12),
        }
        ctrl_usage[gid] = np.array([0.65, 0.25, 0.10], dtype=np.float64)

    kernel = build_gene_isoform_ppi_kernel(
        gene_ids=gene_ids,
        leak_free_edges=edges,
        isoform_survival_by_gene=survival_by_gene,
        structural_deltas_by_gene=deltas_by_gene,
        transcript_order_by_gene=tx_order,
        hygiene_audit=audit,
        control_isoform_usage_by_gene=ctrl_usage,
    )
    return kernel, deltas_by_gene


def _make_synthetic_stage2_datasets(
    gene_ids: tuple[str, ...],
) -> tuple[Stage2Dataset, Stage2Dataset, Stage2Dataset]:
    """Create synthetic train/val/test `Stage2Dataset`s with matched within-platform contrast pairs."""
    rng = np.random.default_rng(2026)

    def _build_split(contexts: tuple[str, ...], perts: tuple[str, ...], prefix: str) -> Stage2Dataset:
        samples: list[GeneLayerBSample] = []
        for ctx in contexts:
            ctrl_pis: dict[str, np.ndarray] = {}
            for g_idx, gid in enumerate(gene_ids):
                base = np.array([0.60 - 0.05 * g_idx, 0.25 + 0.03 * g_idx, 0.15 + 0.02 * g_idx], dtype=np.float64)
                base = base / base.sum()
                ctrl_pis[gid] = base
                samples.append(
                    _make_layer_b_sample(
                        f"{prefix}_{ctx}_CTRL_{gid}",
                        gid,
                        cell_context=ctx,
                        perturbation_id="CTRL",
                        is_control=True,
                        pi=base,
                        anchor_pi=base,
                    )
                )
            for p_idx, pert in enumerate(perts):
                for g_idx, gid in enumerate(gene_ids):
                    shift = np.array(
                        [
                            -0.12 + 0.04 * (p_idx % 3) + 0.02 * (g_idx % 2),
                            +0.08 - 0.03 * (p_idx % 2),
                            +0.04 - 0.01 * (p_idx % 3),
                        ],
                        dtype=np.float64,
                    )
                    noise = rng.normal(0.0, 0.005, size=3)
                    treated_pi = np.clip(ctrl_pis[gid] + shift + noise, 0.02, 0.96)
                    treated_pi = treated_pi / treated_pi.sum()
                    samples.append(
                        _make_layer_b_sample(
                            f"{prefix}_{ctx}_{pert}_{gid}",
                            gid,
                            cell_context=ctx,
                            perturbation_id=pert,
                            is_control=False,
                            pi=treated_pi,
                            anchor_pi=ctrl_pis[gid],
                        )
                    )
        contrasts = build_within_platform_contrasts(samples)
        return Stage2Dataset(samples=samples, contrast_pairs=contrasts)

    train_ds = _build_split(("HepG2", "K562"), (gene_ids[0], gene_ids[1], gene_ids[2]), "TR")
    val_ds = _build_split(("HepG2",), (gene_ids[1], gene_ids[3]), "VA")
    test_ds = _build_split(("K562", "Neuron"), (gene_ids[0], gene_ids[3]), "TE")
    return train_ds, val_ds, test_ds


def _make_base_predictions(dataset: Stage2Dataset, *, model_name: str = "stage2_base") -> dict[tuple[str, str], BaselinePrediction]:
    preds: dict[tuple[str, str], BaselinePrediction] = {}
    for s in dataset.samples:
        logits = s.anchor_logits.copy()
        pi = project_logits_to_simplex(logits)
        preds[(s.sample_id, s.gene_id)] = BaselinePrediction(
            sample_id=s.sample_id,
            gene_id=s.gene_id,
            model_name=model_name,
            biological_logits=logits,
            pi_biological=pi,
            delta_h_tilde=np.zeros((s.b_tilde.shape[1],), dtype=np.float64),
            delta_j=np.zeros((len(s.active_pairs),), dtype=np.float64),
        )
    return preds


# ---------------------------------------------------------------------------
# 1. Frozen Core Invariant
# ---------------------------------------------------------------------------


def test_frozen_core_source_hash_unchanged() -> None:
    assert frozen_benchmark.source_hash() == EXPECTED_FROZEN_CORE_HASH


# ---------------------------------------------------------------------------
# 2. STRING Channel Hygiene & Leak-Free PPI Filtering
# ---------------------------------------------------------------------------


def test_combine_exp_db_score_exactness_and_domain_validation() -> None:
    assert ALLOWED_STRING_CHANNELS == frozenset({"experimental", "database"})
    assert {"textmining", "coexpression"}.issubset(FORBIDDEN_STRING_CHANNELS)
    assert DEFAULT_STRING_MIN_CONFIDENCE == pytest.approx(0.7)
    assert DEFAULT_STRING_TOP_M == 32

    assert combine_exp_db_score(0.0, 0.0) == pytest.approx(0.0)
    assert combine_exp_db_score(1.0, 0.0) == pytest.approx(1.0)
    assert combine_exp_db_score(0.0, 1.0) == pytest.approx(1.0)
    assert combine_exp_db_score(0.5, 0.5) == pytest.approx(0.75)
    assert combine_exp_db_score(0.6, 0.25) == pytest.approx(1.0 - 0.4 * 0.75)
    assert combine_exp_db_score(0.6, 0.25) == pytest.approx(combine_exp_db_score(0.25, 0.6))

    for bad_e, bad_d in ((-0.01, 0.5), (0.5, 1.01), (float("nan"), 0.5), (0.5, float("inf")), (float("-inf"), 0.2)):
        with pytest.raises(ValueError):
            combine_exp_db_score(bad_e, bad_d)


def test_string_hygiene_config_rejects_forbidden_override() -> None:
    with pytest.raises(ValueError):
        StringChannelHygieneConfig(strict_reject_forbidden_channels=False)
    with pytest.raises(ValueError):
        StringChannelHygieneConfig(min_confidence=0.0)
    with pytest.raises(ValueError):
        StringChannelHygieneConfig(min_confidence=1.2)
    with pytest.raises(ValueError):
        StringChannelHygieneConfig(top_m_neighbors=0)


def test_filter_leak_free_ppi_edges_hygiene_dedup_and_degree_cap() -> None:
    raw = [
        # Forbidden-channel-only edges (high textmining/coexpression, zero exp/db)
        RawPpiEdge("G1", "G2", "string_v12_exp_db", StringChannelScores(0.0, 0.0, textmining=0.99, coexpression=0.95)),
        RawPpiEdge("G2", "G3", "string_v12_exp_db", StringChannelScores(0.1, 0.1, textmining=0.95, coexpression=0.90)),
        # Self-loop
        RawPpiEdge("G1", "G1", "string_v12_exp_db", StringChannelScores(0.95, 0.95)),
        # Forbidden D037 gene edge
        RawPpiEdge("G1", "G_FORBIDDEN", "string_v12_exp_db", StringChannelScores(0.95, 0.95)),
        # Below threshold (no forbidden channel support)
        RawPpiEdge("G3", "G4", "string_v12_exp_db", StringChannelScores(0.3, 0.3, textmining=0.0, coexpression=0.0)),
        # Undirected duplicates -> merge by max combined score
        RawPpiEdge("G1", "G3", "string_v12_exp_db", StringChannelScores(0.75, 0.0)),
        RawPpiEdge("G3", "G1", "string_v12_exp_db", StringChannelScores(0.90, 0.2)),
        # Star edges around G1 to test top-m degree cap (m=2)
        RawPpiEdge("G1", "G4", "string_v12_exp_db", StringChannelScores(0.85, 0.0)),
        RawPpiEdge("G1", "G5", "string_v12_exp_db", StringChannelScores(0.72, 0.0)),
        RawPpiEdge("G1", "G6", "reactome", StringChannelScores(0.71, 0.0), reactome_pathway_id="R-HSA-1"),
    ]
    cfg = StringChannelHygieneConfig(min_confidence=0.7, top_m_neighbors=2, strict_reject_forbidden_channels=True)
    edges, audit = filter_leak_free_ppi_edges(raw, config=cfg, forbidden_genes=frozenset({"G_FORBIDDEN"}))

    assert audit.n_raw_edges == len(raw)
    assert audit.forbidden_channels_excluded is True
    assert set(audit.used_channels).issubset(ALLOWED_STRING_CHANNELS)
    assert "textmining" not in audit.used_channels
    assert "coexpression" not in audit.used_channels
    assert audit.n_forbidden_channel_only_excluded >= 2
    assert audit.max_degree_after_cap <= 2
    assert audit.n_dropped_top_m_cap >= 1

    # Verify no self-loops, no forbidden genes, no duplicate pairs, and merged max score preserved
    seen_pairs: set[frozenset[str]] = set()
    degrees: dict[str, int] = {}
    score_by_pair: dict[frozenset[str], float] = {}
    for e in edges:
        assert e.gene_a != e.gene_b
        assert "G_FORBIDDEN" not in (e.gene_a, e.gene_b)
        assert e.combined_exp_db_score >= 0.7
        pair = frozenset((e.gene_a, e.gene_b))
        assert pair not in seen_pairs
        seen_pairs.add(pair)
        score_by_pair[pair] = e.combined_exp_db_score
        degrees[e.gene_a] = degrees.get(e.gene_a, 0) + 1
        degrees[e.gene_b] = degrees.get(e.gene_b, 0) + 1

    assert max(degrees.values(), default=0) <= 2
    # Highest-scoring G1 edges are (G1, G3) at 0.92 and (G1, G4) at 0.85
    assert frozenset(("G1", "G3")) in score_by_pair
    assert score_by_pair[frozenset(("G1", "G3"))] == pytest.approx(combine_exp_db_score(0.90, 0.2))
    assert frozenset(("G1", "G4")) in score_by_pair


# ---------------------------------------------------------------------------
# 3. Isoform Edge Retention, Kernel Symmetry, Zero-Mean Deltas & Swap Invariance
# ---------------------------------------------------------------------------


def test_compute_isoform_edge_retention_bounds_and_monotonicity() -> None:
    with pytest.raises(ValueError):
        IsoformPpiRewiringConfig(nmd_weight=0.5, domain_weight=0.5, topology_weight=0.5)
    with pytest.raises(ValueError):
        IsoformPpiRewiringConfig(min_retention=0.8, max_retention=0.2)

    cfg = IsoformPpiRewiringConfig(
        nmd_weight=0.4,
        domain_weight=0.4,
        topology_weight=0.2,
        min_retention=0.05,
        max_retention=0.98,
        reactome_boost=0.1,
    )
    edge = LeakFreePpiEdge(
        gene_a="G1",
        gene_b="G2",
        source="string_v12_exp_db",
        combined_exp_db_score=0.88,
        interface_domain_ids=("PF00076",),
    )

    def _delta(rigid_ret: float, disrupt: float) -> IsoformStructuralDelta:
        return IsoformStructuralDelta(
            gene_id="G1",
            transcript_id="T1",
            canonical_aa_length=300,
            isoform_aa_length=250,
            retained_aa_intervals=((1, 250),),
            rigid_domain_retention=rigid_ret,
            idr_retention=0.8,
            transmembrane_retention=1.0,
            binding_site_retention=rigid_ret,
            rigid_domain_disruption=1.0 - rigid_ret,
            idr_disruption=0.2,
            membrane_topology_switched=False,
            mean_retained_plddt=88.0,
            structural_disruption_score=disrupt,
        )

    # Monotone non-decreasing in survival_prob
    d_mid = _delta(0.7, 0.3)
    w_surv = [compute_isoform_edge_retention(s, d_mid, edge, config=cfg) for s in (0.05, 0.25, 0.50, 0.75, 0.95)]
    for w in w_surv:
        assert cfg.min_retention <= w <= cfg.max_retention
    assert all(w_surv[i] <= w_surv[i + 1] + 1e-12 for i in range(len(w_surv) - 1))

    # Monotone non-decreasing in rigid_domain_retention (at fixed disruption)
    w_rigid = [compute_isoform_edge_retention(0.8, _delta(r, 0.3), edge, config=cfg) for r in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(cfg.min_retention <= w <= cfg.max_retention for w in w_rigid)
    assert all(w_rigid[i] <= w_rigid[i + 1] + 1e-12 for i in range(len(w_rigid) - 1))

    # Monotone non-increasing in structural_disruption_score (at fixed rigid_domain_retention)
    w_disrupt = [compute_isoform_edge_retention(0.8, _delta(0.7, dis), edge, config=cfg) for dis in (0.0, 0.25, 0.5, 0.75, 1.0)]
    assert all(cfg.min_retention <= w <= cfg.max_retention for w in w_disrupt)
    assert all(w_disrupt[i] >= w_disrupt[i + 1] - 1e-12 for i in range(len(w_disrupt) - 1))


def test_gene_isoform_ppi_kernel_symmetry_zero_mean_and_swap_invariance() -> None:
    gene_ids = ("G0", "G1", "G2", "G3")
    kernel, _ = _make_sample_ppi_kernel(gene_ids)

    for mat in (kernel.gene_static_kernel, kernel.isoform_rewired_kernel):
        assert mat.shape == (4, 4)
        assert mat.dtype == np.float64
        assert np.all(np.isfinite(mat))
        assert np.max(np.abs(mat - mat.T)) < 1e-12
        assert np.max(np.abs(np.diag(mat))) == 0.0
        assert np.min(mat) >= 0.0 and np.max(mat) <= 1.0
        assert float(np.max(mat)) > 0.0

    # Isoform rewiring must meaningfully modulate edge weights relative to static gene-level STRING
    assert not np.allclose(kernel.isoform_rewired_kernel, kernel.gene_static_kernel)

    # Zero-mean centered isoform deltas per gene (with non-trivial spread across isoforms)
    for gid in gene_ids:
        deltas = kernel.centered_isoform_deltas_by_gene[gid]
        assert np.all(np.isfinite(deltas))
        assert abs(float(np.mean(deltas))) < 1e-12
        assert float(np.ptp(deltas)) > 0.0

    # Exact < 1e-12 CPU float64 site-label 0 <-> 1 swap invariance
    b_tilde = np.array(
        [
            [-0.5, -0.5, +0.5],
            [+0.5, -0.5, -0.5],
            [-0.5, +0.5, +0.5],
        ],
        dtype=np.float64,
    )
    for gid in gene_ids:
        err = verify_ppi_site_swap_invariance(kernel, b_tilde, gid, tol=1e-12)
        assert np.isfinite(err)
        assert err < 1e-12


# ---------------------------------------------------------------------------
# 4. PAVA, Simplex Projection & Systema Pearson Delta_pert
# ---------------------------------------------------------------------------


def test_pava_isotonic_and_simplex_projection_and_systema_pearson() -> None:
    assert STAGE3_FEEDBACK_TOL <= 1e-10

    # PAVA monotonicity, exact pooled knots, and flat endpoint clamping
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    y = np.array([0.2, 0.8, 0.4, 0.5, 0.9, 0.7], dtype=np.float64)
    xk, yk = pava_isotonic_regression(x, y)
    assert np.all(np.diff(xk) >= -1e-15)
    assert np.all(np.diff(yk) >= -1e-12)
    expected_pooled = np.array([0.2, 1.7 / 3.0, 1.7 / 3.0, 1.7 / 3.0, 0.8, 0.8], dtype=np.float64)
    assert np.allclose(evaluate_pava(x, xk, yk), expected_pooled, atol=1e-12)

    grid = np.linspace(-2.0, 8.0, 50, dtype=np.float64)
    vals = evaluate_pava(grid, xk, yk)
    assert np.all(np.isfinite(vals))
    assert np.all(np.diff(vals) >= -1e-12)
    assert vals[0] == pytest.approx(yk[0], abs=1e-12)
    assert vals[-1] == pytest.approx(yk[-1], abs=1e-12)

    # Simplex projection numerical stability & shift invariance
    extreme = np.array([-1000.0, 0.0, 1000.0], dtype=np.float64)
    p_ext = project_logits_to_simplex(extreme)
    assert p_ext.dtype == np.float64 and np.all(np.isfinite(p_ext))
    assert np.all(p_ext >= 0.0) and abs(float(np.sum(p_ext)) - 1.0) < 1e-12

    z = np.array([1.2, -0.7, 0.3], dtype=np.float64)
    assert np.allclose(project_logits_to_simplex(z), project_logits_to_simplex(z + 50.0), atol=1e-12)

    # Systema Pearson Delta_pert: exact 0.0 for Perturbed Mean, +1.0 for oracle, -1.0 for anti-oracle
    ctrl = {
        ("S1", "G1"): np.array([0.5, 0.3, 0.2]),
        ("S2", "G1"): np.array([0.5, 0.3, 0.2]),
        ("S1", "G2"): np.array([0.6, 0.2, 0.2]),
        ("S2", "G2"): np.array([0.6, 0.2, 0.2]),
    }
    obs = {
        ("S1", "G1"): np.array([0.7, 0.2, 0.1]),
        ("S2", "G1"): np.array([0.3, 0.4, 0.3]),
        ("S1", "G2"): np.array([0.4, 0.4, 0.2]),
        ("S2", "G2"): np.array([0.8, 0.1, 0.1]),
    }
    perts = {("S1", "G1"): "P1", ("S2", "G1"): "P2", ("S1", "G2"): "P1", ("S2", "G2"): "P2"}

    # Per-gene Perturbed Mean: ctrl + mean_s(obs - ctrl)
    mu_g1 = 0.5 * ((obs[("S1", "G1")] - ctrl[("S1", "G1")]) + (obs[("S2", "G1")] - ctrl[("S2", "G1")]))
    mu_g2 = 0.5 * ((obs[("S1", "G2")] - ctrl[("S1", "G2")]) + (obs[("S2", "G2")] - ctrl[("S2", "G2")]))
    pert_mean_pred = {
        ("S1", "G1"): ctrl[("S1", "G1")] + mu_g1,
        ("S2", "G1"): ctrl[("S2", "G1")] + mu_g1,
        ("S1", "G2"): ctrl[("S1", "G2")] + mu_g2,
        ("S2", "G2"): ctrl[("S2", "G2")] + mu_g2,
    }

    assert compute_systema_pearson_delta_pert(pert_mean_pred, obs, ctrl) == 0.0
    assert compute_systema_pearson_delta_pert(pert_mean_pred, obs, ctrl, perturbation_by_key=perts) == 0.0
    assert compute_systema_pearson_delta_pert(obs, obs, ctrl, perturbation_by_key=perts) == pytest.approx(1.0, abs=1e-12)

    anti_pred = {
        ("S1", "G1"): ctrl[("S1", "G1")] + mu_g1 - (obs[("S1", "G1")] - ctrl[("S1", "G1")] - mu_g1),
        ("S2", "G1"): ctrl[("S2", "G1")] + mu_g1 - (obs[("S2", "G1")] - ctrl[("S2", "G1")] - mu_g1),
        ("S1", "G2"): ctrl[("S1", "G2")] + mu_g2 - (obs[("S1", "G2")] - ctrl[("S1", "G2")] - mu_g2),
        ("S2", "G2"): ctrl[("S2", "G2")] + mu_g2 - (obs[("S2", "G2")] - ctrl[("S2", "G2")] - mu_g2),
    }
    assert compute_systema_pearson_delta_pert(anti_pred, obs, ctrl, perturbation_by_key=perts) == pytest.approx(-1.0, abs=1e-12)


# ---------------------------------------------------------------------------
# 5. Zo1IsoOperator (Axis C, Axis P, K_iso vs K_static, Zero Treated-Count Leakage)
# ---------------------------------------------------------------------------


def test_zo1_iso_operator_axes_kernels_and_zero_treated_leakage() -> None:
    gene_ids = ("PTBP1", "RBFOX2", "SRSF1", "TARDBP")
    kernel, _ = _make_sample_ppi_kernel(gene_ids)
    train_ds, _, test_ds = _make_synthetic_stage2_datasets(gene_ids)

    # Validation guards
    empty_ds = Stage2Dataset(samples=(), contrast_pairs=())
    with pytest.raises(ValueError):
        Zo1IsoOperator().fit(empty_ds, kernel.isoform_rewired_kernel, gene_ids)
    with pytest.raises(ValueError):
        Zo1IsoOperator().fit(train_ds, np.zeros((3, 4)), gene_ids)
    bad_kernel = kernel.isoform_rewired_kernel.copy()
    bad_kernel[0, 1] = np.nan
    with pytest.raises(ValueError):
        Zo1IsoOperator().fit(train_ds, bad_kernel, gene_ids)

    # Fit with K_iso and K_static, and compare Axis C basal scaling on/off
    cfg_basal = Zo1IsoOperatorConfig(
        ridge_lambda=1.0,
        rank_r=2,
        axis_p_shrinkage_tau=1.0,
        axis_c_weight=1.0,
        axis_p_weight=1.0,
        max_abs_delta=3.0,
        use_basal_scaling=True,
        seed=13,
    )
    cfg_nobasal = replace(cfg_basal, use_basal_scaling=False)

    op_k_iso = Zo1IsoOperator(cfg_basal, kernel_name="K_iso").fit(train_ds, kernel.isoform_rewired_kernel, gene_ids)
    op_k_static = Zo1IsoOperator(cfg_basal, kernel_name="K_static").fit(train_ds, kernel.gene_static_kernel, gene_ids)
    op_nobasal = Zo1IsoOperator(cfg_nobasal, kernel_name="K_iso_nobasal").fit(train_ds, kernel.isoform_rewired_kernel, gene_ids)
    assert op_k_iso.is_fitted and op_k_static.is_fitted and op_nobasal.is_fitted

    preds_iso, masses_iso = op_k_iso.predict_dataset(test_ds)
    preds_static, _ = op_k_static.predict_dataset(test_ds)
    preds_nb, _ = op_nobasal.predict_dataset(test_ds)
    assert len(preds_iso) == len(test_ds)
    assert len(preds_static) == len(test_ds)
    assert len(preds_nb) == len(test_ds)

    sample_by_key = {(s.sample_id, s.gene_id): s for s in test_ds.samples}
    max_move_from_anchor = 0.0
    max_diff_iso_vs_static = 0.0
    max_diff_basal_vs_nobasal = 0.0
    for key, pred in preds_iso.items():
        sample = sample_by_key[key]
        assert np.all(np.isfinite(pred.biological_logits))
        assert np.all(np.isfinite(pred.pi_biological))
        assert np.all(pred.pi_biological >= 0.0)
        assert abs(float(np.sum(pred.pi_biological)) - 1.0) < 1e-9
        ax_p, ax_c = masses_iso[key]
        assert np.isfinite(ax_p) and ax_p >= 0.0
        assert np.isfinite(ax_c) and ax_c >= 0.0
        if not sample.is_control:
            assert ax_p > 0.0
            max_move_from_anchor = max(max_move_from_anchor, float(np.max(np.abs(pred.biological_logits - sample.anchor_logits))))
            max_diff_iso_vs_static = max(
                max_diff_iso_vs_static,
                float(np.max(np.abs(pred.biological_logits - preds_static[key].biological_logits))),
            )
            max_diff_basal_vs_nobasal = max(
                max_diff_basal_vs_nobasal,
                float(np.max(np.abs(pred.biological_logits - preds_nb[key].biological_logits))),
            )
    assert max_move_from_anchor > 1e-6
    assert max_diff_iso_vs_static > 1e-6
    assert max_diff_basal_vs_nobasal > 1e-6

    # Zero treated-count leakage: poisoning `sample.likelihoods` at predict time MUST NOT change prediction
    treated_sample = next(s for s in test_ds.samples if not s.is_control)
    poisoned_liks = _make_read_likelihoods(
        treated_sample.gene_id,
        treated_sample.sample_id,
        np.array([0.01, 0.01, 0.98], dtype=np.float64),
        n_reads=500,
    )
    poisoned_sample = replace(treated_sample, likelihoods=poisoned_liks)
    orig_pred, orig_p, orig_c = op_k_iso.predict_sample(treated_sample)
    pois_pred, pois_p, pois_c = op_k_iso.predict_sample(poisoned_sample)
    assert np.max(np.abs(orig_pred.biological_logits - pois_pred.biological_logits)) < 1e-12
    assert np.max(np.abs(orig_pred.pi_biological - pois_pred.pi_biological)) < 1e-12
    assert abs(orig_p - pois_p) < 1e-12
    assert abs(orig_c - pois_c) < 1e-12


# ---------------------------------------------------------------------------
# 6. Iso2StructPpiFeedbackModel (Train/Val Isolation, Zero Leakage, Determinism)
# ---------------------------------------------------------------------------


def test_iso2struct_ppi_feedback_model_val_selection_leakage_and_determinism() -> None:
    gene_ids = ("PTBP1", "RBFOX2", "SRSF1", "TARDBP")
    kernel, _ = _make_sample_ppi_kernel(gene_ids)
    train_ds, val_ds, test_ds = _make_synthetic_stage2_datasets(gene_ids)
    base_train = _make_base_predictions(train_ds)
    base_val = _make_base_predictions(val_ds)
    base_test = _make_base_predictions(test_ds)

    cfg = Iso2StructFeedbackConfig(
        feedback_strength_grid=(0.25, 0.75),
        shrinkage_tau_grid=(0.5, 2.0),
        ridge_alpha=1.0,
        max_abs_feedback=2.0,
        use_isoform_contrast_modulation=True,
        seed=23,
    )

    # Error guards: empty train dataset or missing base predictions
    with pytest.raises(ValueError):
        Iso2StructPpiFeedbackModel(cfg).fit(Stage2Dataset((), ()), {}, kernel)
    with pytest.raises(ValueError):
        Iso2StructPpiFeedbackModel(cfg).fit(train_ds, {}, kernel)

    model_a = Iso2StructPpiFeedbackModel(cfg, model_name="iso2struct_ppi").fit(
        train_ds,
        base_train,
        kernel,
        use_isoform_kernel=True,
        val_dataset=val_ds,
        base_val_predictions=base_val,
    )
    model_b = Iso2StructPpiFeedbackModel(cfg, model_name="iso2struct_ppi").fit(
        train_ds,
        base_train,
        kernel,
        use_isoform_kernel=True,
        val_dataset=val_ds,
        base_val_predictions=base_val,
    )
    assert model_a.is_fitted and model_b.is_fitted
    assert model_a.selected_feedback_strength in cfg.feedback_strength_grid
    assert model_a.selected_shrinkage_tau in cfg.shrinkage_tau_grid
    assert model_a.selected_feedback_strength == model_b.selected_feedback_strength
    assert model_a.selected_shrinkage_tau == model_b.selected_shrinkage_tau

    preds_a, mass_a = model_a.predict_dataset(test_ds, base_test)
    preds_b, mass_b = model_b.predict_dataset(test_ds, base_test)
    assert len(preds_a) == len(test_ds)

    # Determinism < 1e-12 & simplex contract
    for key in preds_a:
        pa, pb = preds_a[key], preds_b[key]
        assert np.max(np.abs(pa.biological_logits - pb.biological_logits)) < 1e-12
        assert np.max(np.abs(pa.pi_biological - pb.pi_biological)) < 1e-12
        assert abs(mass_a[key] - mass_b[key]) < 1e-12
        assert np.all(pa.pi_biological >= 0.0)
        assert abs(float(np.sum(pa.pi_biological)) - 1.0) < 1e-9

    # Zero treated-count leakage: poisoning `sample.likelihoods` at predict time MUST NOT change output
    treated = next(s for s in test_ds.samples if not s.is_control)
    base_pred = base_test[(treated.sample_id, treated.gene_id)]
    poisoned = replace(
        treated,
        likelihoods=_make_read_likelihoods(
            treated.gene_id,
            treated.sample_id,
            np.array([0.005, 0.99, 0.005], dtype=np.float64),
            n_reads=600,
        ),
    )
    out_clean, m_clean = model_a.predict_sample(treated, base_pred)
    out_pois, m_pois = model_a.predict_sample(poisoned, base_pred)
    assert np.max(np.abs(out_clean.biological_logits - out_pois.biological_logits)) < 1e-12
    assert np.max(np.abs(out_clean.pi_biological - out_pois.pi_biological)) < 1e-12
    assert abs(m_clean - m_pois) < 1e-12

    # Static kernel mode also runs cleanly and differs meaningfully from isoform-rewired kernel
    static_model = Iso2StructPpiFeedbackModel(cfg, model_name="static_string").fit(
        train_ds,
        base_train,
        kernel,
        use_isoform_kernel=False,
        val_dataset=val_ds,
        base_val_predictions=base_val,
    )
    preds_static, _ = static_model.predict_dataset(test_ds, base_test)
    assert len(preds_static) == len(test_ds)

    # Verify non-trivial movement from base_pred, positive Axis-P mass on connected nodes, and K_iso vs K_static difference
    test_sample_by_key = {(s.sample_id, s.gene_id): s for s in test_ds.samples}
    max_move_from_base = 0.0
    max_diff_iso_vs_static_fb = 0.0
    for key, pa in preds_a.items():
        if not test_sample_by_key[key].is_control:
            assert mass_a[key] > 0.0
            max_move_from_base = max(
                max_move_from_base,
                float(np.max(np.abs(pa.biological_logits - base_test[key].biological_logits))),
            )
            max_diff_iso_vs_static_fb = max(
                max_diff_iso_vs_static_fb,
                float(np.max(np.abs(pa.biological_logits - preds_static[key].biological_logits))),
            )
    assert max_move_from_base > 1e-6
    assert max_diff_iso_vs_static_fb > 1e-6


# ---------------------------------------------------------------------------
# 7. SelectiveReliabilityHead (5-Fold Cross-Fit + PAVA vs. ||pred_res||)
# ---------------------------------------------------------------------------


def test_selective_reliability_head_crossfit_pava_and_curve() -> None:
    rng = np.random.default_rng(77)
    n = 40
    feats: list[ReliabilityFeatures] = []
    errors: list[float] = []
    baseline_errors: list[float] = []
    groups: list[str] = []

    for i in range(n):
        norm = float(rng.uniform(0.05, 1.5))
        mass_p = float(rng.uniform(0.1, 4.0))
        donor_free = i % 5 == 0
        # Higher pred_residual_norm + higher Axis-P mass -> lower error (higher reliability)
        err = float(np.clip(0.35 - 0.14 * norm - 0.03 * np.log1p(mass_p) + (0.08 if donor_free else 0.0) + rng.normal(0, 0.015), 0.01, 0.6))
        base_err = float(err + 0.12)
        feats.append(
            ReliabilityFeatures(
                sample_id=f"S{i}",
                gene_id=f"G{i % 10}",
                perturbation_id=f"P{i % 8}",
                pred_residual_norm=norm,
                axis_p_kernel_mass=mass_p,
                axis_c_kernel_mass=float(rng.uniform(0.0, 2.0)),
                is_donor_free=donor_free,
                identifiability_weight=1.0,
                idr_risk_flag=0.0,
            )
        )
        errors.append(err)
        baseline_errors.append(base_err)
        groups.append(f"G{i % 10}")

    head = SelectiveReliabilityHead(ReliabilityHeadConfig(n_folds=5, ridge_alpha=1.0, abstention_floor=0.35, seed=9))
    with pytest.raises(ValueError):
        head.fit(feats[:1], errors[:1])
    with pytest.raises(ValueError):
        head.fit(feats, errors[:-1])
    with pytest.raises(ValueError):
        head.fit(feats, [float("nan"), *errors[1:]])

    head.fit(feats, errors, group_ids=groups)
    assert head.is_fitted is True

    preds = head.predict(feats)
    assert len(preds) == n
    for f, p in zip(feats, preds, strict=True):
        assert 0.0 <= p.calibrated_reliability <= 1.0
        assert np.isfinite(p.calibrated_reliability)
        assert p.norm_only_score == pytest.approx(f.pred_residual_norm)
        assert isinstance(p.abstain, bool)

    curve = head.evaluate_curve(preds, errors, baseline_errors, model_name="iso2struct_ppi")
    assert curve.model_name == "iso2struct_ppi"
    assert curve.n_points == n
    assert np.isfinite(curve.spearman_rho) and curve.spearman_rho > 0.0
    assert np.isfinite(curve.norm_only_spearman_rho) and curve.norm_only_spearman_rho > 0.0
    assert 0.0 <= curve.auroc_top_half <= 1.0
    assert 0.0 <= curve.norm_only_auroc_top_half <= 1.0
    assert curve.auroc_top_half > 0.5
    assert 0.0 < curve.abstention_rate < 1.0
    assert np.isfinite(curve.top50_recovery)
    assert np.isfinite(curve.top25_recovery)
    assert np.isfinite(curve.full_coverage_recovery)
    assert np.isfinite(curve.retained_mean_error)
    assert np.isfinite(curve.abstained_mean_error)
    assert curve.retained_mean_error < curve.abstained_mean_error
