"""Blind contract tests for `read2iso.stage5.cis_adapter` (`M18A-T3`, `Gate G-S5A.1`).

Authored strictly from `docs/milestones/M18A-stage5a-steric-design.md` and the public `.pyi` stubs.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from read2iso.stage4.closed_loop_ode import (
    ClosedLoopOdeProblem,
    Etd2rkConfig,
    PerturbationEvent,
    integrate_closed_loop_etd2rk,
)
from read2iso.stage5.cis_adapter import (
    CIS_ADAPTER_FLUX_TOL,
    CIS_ADAPTER_HORIZON_HOURS,
    CIS_ADAPTER_NULL_TOL,
    CIS_ADAPTER_REL_L2_TOL,
    CIS_ADAPTER_SWAP_TOL,
    CisAdapterAuditReport,
    CisBlockadeAdapter,
    CisRedistributionConfig,
    RedistributionEvent,
    StericOligoFeatures,
    audit_cis_adapter_invariants,
    canonical_redistribution_rhs,
    compute_turner_duplex_dg,
    extract_steric_oligo_features,
    integrate_redistribution_etd2rk,
    integrate_redistribution_radau_ref,
    redistribute_synthesis_rates,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b.ravel(), ord=2))
    diff = float(np.linalg.norm((a - b).ravel(), ord=2))
    return diff / max(denom, 1e-12)


def _build_stiff_problem(
    *,
    horizon_hours: float = 720.0,
    with_feedback: bool = True,
    events: tuple[PerturbationEvent, ...] = (),
) -> ClosedLoopOdeProblem:
    alpha_0 = np.array(
        [
            [0.85, 0.45, 0.20],
            [0.60, 0.35, 0.25],
            [0.50, 0.70, 0.18],
        ],
        dtype=np.float64,
    )
    delta = np.array(
        [
            [0.48, 0.08, 0.03],
            [0.32, 0.06, 0.025],
            [0.52, 0.09, 0.04],
        ],
        dtype=np.float64,
    )
    w_iso = np.array(
        [
            [0.10, 1.00, 0.60],
            [0.20, 0.90, 0.50],
            [0.15, 0.95, 0.70],
        ],
        dtype=np.float64,
    )
    m0 = alpha_0 / delta
    beta_0 = 0.02
    k_tl = np.array([1.20, 0.90, 1.10], dtype=np.float64)
    gamma = np.array([0.05, 0.03, 0.04], dtype=np.float64)
    total_m0 = float(np.sum(m0))
    P0 = k_tl * np.sum(w_iso * m0, axis=1) / (1.0 + beta_0 * total_m0) / gamma

    if with_feedback:
        w_signed = np.array(
            [
                [
                    [-0.25, 0.18, -0.10],
                    [0.30, -0.22, 0.14],
                    [-0.12, 0.09, 0.20],
                ],
                [
                    [0.22, -0.28, 0.11],
                    [-0.19, 0.26, -0.08],
                    [0.15, -0.14, 0.18],
                ],
                [
                    [-0.16, 0.21, -0.24],
                    [0.13, -0.17, 0.25],
                    [-0.11, 0.12, -0.15],
                ],
            ],
            dtype=np.float64,
        )
    else:
        w_signed = np.zeros((3, 3, 3), dtype=np.float64)

    t_eval = np.array(
        [0.0, 6.0, 12.0, 24.0, 48.0, 72.0, 168.0, 360.0, horizon_hours],
        dtype=np.float64,
    )
    return ClosedLoopOdeProblem(
        n_genes=3,
        k_iso=3,
        m0=m0,
        P0=P0,
        alpha_0=alpha_0,
        delta=delta,
        gamma=gamma,
        k_tl=k_tl,
        w_iso=w_iso,
        beta_0=beta_0,
        w_signed=w_signed,
        t_eval_hours=t_eval,
        events=events,
    )


def _permute_problem_isoforms(
    problem: ClosedLoopOdeProblem,
    perm: list[int],
) -> ClosedLoopOdeProblem:
    return ClosedLoopOdeProblem(
        n_genes=problem.n_genes,
        k_iso=problem.k_iso,
        m0=problem.m0[:, perm].copy(),
        P0=problem.P0.copy(),
        alpha_0=problem.alpha_0[:, perm].copy(),
        delta=problem.delta[:, perm].copy(),
        gamma=problem.gamma.copy(),
        k_tl=problem.k_tl.copy(),
        w_iso=problem.w_iso[:, perm].copy(),
        beta_0=problem.beta_0,
        w_signed=problem.w_signed[:, perm, :].copy(),
        t_eval_hours=problem.t_eval_hours.copy(),
        events=problem.events,
    )


def test_cis_adapter_constants_match_contract() -> None:
    assert CIS_ADAPTER_REL_L2_TOL == pytest.approx(1e-3, rel=0.0, abs=1e-15)
    assert CIS_ADAPTER_SWAP_TOL == pytest.approx(1e-12, rel=0.0, abs=1e-18)
    assert CIS_ADAPTER_FLUX_TOL == pytest.approx(1e-12, rel=0.0, abs=1e-18)
    assert CIS_ADAPTER_NULL_TOL == pytest.approx(1e-12, rel=0.0, abs=1e-18)
    assert CIS_ADAPTER_HORIZON_HOURS == pytest.approx(720.0, rel=0.0, abs=1e-12)


def test_compute_turner_duplex_dg_determinism_finiteness_and_validation() -> None:
    dna_oligo = "GCTAGTCATGCTAGTCAT"
    rna_oligo = "GCUAGUCAUGCUAGUCAU"

    dg_dna_1 = compute_turner_duplex_dg(dna_oligo)
    dg_dna_2 = compute_turner_duplex_dg(dna_oligo)
    dg_rna = compute_turner_duplex_dg(rna_oligo)

    assert np.isfinite(dg_dna_1)
    assert np.isfinite(dg_rna)
    assert dg_dna_1 == dg_dna_2
    assert dg_dna_1 < 0.0
    assert dg_rna < 0.0

    gc_rich = compute_turner_duplex_dg("GCGCGCGCGCGCGCGCGCGC")
    at_rich = compute_turner_duplex_dg("ATATATATATATATATATAT")
    assert np.isfinite(gc_rich)
    assert np.isfinite(at_rich)
    assert gc_rich < at_rich

    for bad_seq in ("", "ACGTN", "ACGT123", "ACGTX"):
        with pytest.raises(ValueError):
            compute_turner_duplex_dg(bad_seq)


def test_extract_steric_oligo_features_determinism_gc_hairpin_and_flashzoi() -> None:
    oligo = "GGGGCCCCAAAATTTTACGT"
    flanks = ("AAACCCGGGTTT", "TTTGGGCCCAAA")
    emb = np.array([0.8, -0.3, 0.5, 1.1, -0.6, 0.4, 0.2, -0.1], dtype=np.float64)

    feat_1 = extract_steric_oligo_features(
        "ASO_001",
        "ENSG00000100001",
        oligo,
        flank_seqs=flanks,
        flashzoi_embedding=emb,
    )
    feat_2 = extract_steric_oligo_features(
        "ASO_001",
        "ENSG00000100001",
        oligo,
        flank_seqs=flanks,
        flashzoi_embedding=emb.copy(),
    )

    assert isinstance(feat_1, StericOligoFeatures)
    assert feat_1 == feat_2
    assert feat_1.oligo_id == "ASO_001"
    assert feat_1.gene_id == "ENSG00000100001"
    assert feat_1.flank_seqs == flanks
    assert feat_1.duplex_dg_kcal == pytest.approx(compute_turner_duplex_dg(oligo), abs=1e-12)
    assert feat_1.gc_fraction == pytest.approx(0.5, abs=1e-12)
    assert feat_1.flashzoi_occlusion_norm > 0.0
    for val in (
        feat_1.duplex_dg_kcal,
        feat_1.gc_fraction,
        feat_1.self_hairpin_dg_kcal,
        feat_1.local_accessibility,
        feat_1.flashzoi_occlusion_norm,
        feat_1.flashzoi_coherence,
        feat_1.flashzoi_dispersion,
    ):
        assert np.isfinite(val)

    feat_no_emb = extract_steric_oligo_features("ASO_002", "ENSG00000100001", oligo)
    assert feat_no_emb == extract_steric_oligo_features("ASO_002", "ENSG00000100001", oligo)
    assert np.isfinite(feat_no_emb.flashzoi_occlusion_norm)
    assert np.isfinite(feat_no_emb.flashzoi_coherence)
    assert np.isfinite(feat_no_emb.flashzoi_dispersion)

    all_gc = extract_steric_oligo_features("GC_100", "G1", "GGCCGGCCGGCCGGCCGGCC")
    all_at = extract_steric_oligo_features("GC_000", "G1", "ATATATATATATATATATAT")
    homopolymer = extract_steric_oligo_features("HOMO_A", "G1", "AAAAAAAAAAAAAAAAAAAA")
    hairpin = extract_steric_oligo_features("STEM_HP", "G1", "GCGCGCGCAAAAGCGCGCGC")

    assert all_gc.gc_fraction == pytest.approx(1.0, abs=1e-12)
    assert all_at.gc_fraction == pytest.approx(0.0, abs=1e-12)
    assert homopolymer.gc_fraction == pytest.approx(0.0, abs=1e-12)
    assert np.isfinite(hairpin.self_hairpin_dg_kcal)
    assert np.isfinite(homopolymer.self_hairpin_dg_kcal)
    assert hairpin.self_hairpin_dg_kcal < 0.0
    assert hairpin.self_hairpin_dg_kcal < homopolymer.self_hairpin_dg_kcal

    # Local accessibility must lie in [0, 1] and respond sensitively to flanking sequence context.
    open_flank = extract_steric_oligo_features(
        "FLANK_OPEN",
        "G1",
        oligo,
        flank_seqs=("ATATATATATATATATAT", "ATATATATATATATATAT"),
    )
    structured_flank = extract_steric_oligo_features(
        "FLANK_GC",
        "G1",
        oligo,
        flank_seqs=("GCGCGCGCGCGCGCGCGC", "GCGCGCGCGCGCGCGCGC"),
    )
    assert 0.0 <= feat_1.local_accessibility <= 1.0
    assert 0.0 <= open_flank.local_accessibility <= 1.0
    assert 0.0 <= structured_flank.local_accessibility <= 1.0
    assert open_flank.local_accessibility != structured_flank.local_accessibility


def test_redistribute_synthesis_rates_exact_flux_conservation_and_nonnegativity() -> None:
    alpha_1d = np.array([1.2, 0.8, 2.0], dtype=np.float64)
    delta_1d = np.array([0.7, -0.4, 0.1], dtype=np.float64)
    out_1d = redistribute_synthesis_rates(alpha_1d, delta_1d)

    weights = alpha_1d * np.exp(delta_1d - np.max(delta_1d))
    expected_1d = float(np.sum(alpha_1d)) * (weights / float(np.sum(weights)))
    assert np.max(np.abs(out_1d - expected_1d)) < CIS_ADAPTER_FLUX_TOL
    assert abs(float(np.sum(out_1d)) - float(np.sum(alpha_1d))) < CIS_ADAPTER_FLUX_TOL
    assert np.all(out_1d >= 0.0)

    alpha_2d = np.array(
        [
            [0.9, 0.4, 0.2, 1.5],
            [0.0, 0.0, 0.0, 0.0],
            [1e-6, 3.0, 0.7, 0.0],
            [2.5, 1.1, 0.3, 4.2],
        ],
        dtype=np.float64,
    )
    delta_2d = np.array(
        [
            [20.0, -20.0, 0.5, -1.2],
            [3.0, -2.0, 1.0, 0.0],
            [-15.0, 12.0, 4.0, 8.0],
            [0.25, -0.75, 1.5, -0.5],
        ],
        dtype=np.float64,
    )
    out_2d = redistribute_synthesis_rates(alpha_2d, delta_2d)

    assert out_2d.shape == alpha_2d.shape
    assert np.all(np.isfinite(out_2d))
    assert np.all(out_2d >= 0.0)
    assert np.max(np.abs(np.sum(out_2d, axis=-1) - np.sum(alpha_2d, axis=-1))) < CIS_ADAPTER_FLUX_TOL
    assert np.all(out_2d[1] == 0.0)


def test_redistribute_synthesis_rates_null_identity_and_constant_shift() -> None:
    alpha_0 = np.array(
        [
            [0.7, 1.3, 0.4, 0.6],
            [2.1, 0.2, 0.9, 1.8],
        ],
        dtype=np.float64,
    )
    for shift in (-18.0, 0.0, 3.75, 42.0):
        out_null = redistribute_synthesis_rates(alpha_0, np.full_like(alpha_0, shift))
        assert np.max(np.abs(out_null - alpha_0)) < CIS_ADAPTER_NULL_TOL

    delta_r = np.array([[0.8, -0.5, 1.2, -0.1], [-0.4, 0.9, 0.0, 0.3]], dtype=np.float64)
    base = redistribute_synthesis_rates(alpha_0, delta_r)
    gene_shifts = np.array([[7.5], [-11.25]], dtype=np.float64)
    shifted = redistribute_synthesis_rates(alpha_0, delta_r + gene_shifts)
    assert np.max(np.abs(shifted - base)) < CIS_ADAPTER_NULL_TOL


def test_redistribute_synthesis_rates_swap_and_sk_permutation_equivariance() -> None:
    alpha_0 = np.array(
        [
            [0.91, 0.37, 1.42, 0.63],
            [0.15, 2.04, 0.88, 0.51],
            [1.10, 0.29, 0.77, 1.95],
        ],
        dtype=np.float64,
    )
    delta_r = np.array(
        [
            [0.65, -1.10, 0.42, -0.25],
            [-0.80, 1.35, -0.15, 0.90],
            [0.12, 0.54, -0.92, 0.33],
        ],
        dtype=np.float64,
    )
    ref = redistribute_synthesis_rates(alpha_0, delta_r)

    swap_01 = [1, 0, 2, 3]
    out_swap = redistribute_synthesis_rates(alpha_0[:, swap_01], delta_r[:, swap_01])
    assert np.max(np.abs(out_swap - ref[:, swap_01])) < CIS_ADAPTER_SWAP_TOL

    for perm in itertools.permutations(range(4)):
        perm_list = list(perm)
        out_perm = redistribute_synthesis_rates(alpha_0[:, perm_list], delta_r[:, perm_list])
        assert np.max(np.abs(out_perm - ref[:, perm_list])) < CIS_ADAPTER_SWAP_TOL


def test_redistribute_synthesis_rates_validation_errors() -> None:
    alpha_0 = np.array([[0.5, 0.5], [1.0, 0.2]], dtype=np.float64)
    delta_r = np.array([[0.1, -0.1], [0.2, -0.2]], dtype=np.float64)

    with pytest.raises(ValueError):
        redistribute_synthesis_rates(alpha_0, np.zeros((2, 3), dtype=np.float64))

    bad_alpha = alpha_0.copy()
    bad_alpha[0, 1] = -0.01
    with pytest.raises(ValueError):
        redistribute_synthesis_rates(bad_alpha, delta_r)

    nan_delta = delta_r.copy()
    nan_delta[1, 0] = np.nan
    with pytest.raises(ValueError):
        redistribute_synthesis_rates(alpha_0, nan_delta)

    inf_alpha = alpha_0.copy()
    inf_alpha[0, 0] = np.inf
    with pytest.raises(ValueError):
        redistribute_synthesis_rates(inf_alpha, delta_r)


def test_orthogonal_separation_of_delta_r_and_kd_factor() -> None:
    alpha_0 = np.array([[0.9, 0.6, 0.3], [0.4, 1.1, 0.5]], dtype=np.float64)
    delta_r = np.array([[1.1, -0.7, 0.2], [-0.3, 0.8, -0.5]], dtype=np.float64)
    base_redist = redistribute_synthesis_rates(alpha_0, delta_r)

    for kd_factor in (0.15, 0.5, 1.0, 2.25):
        scaled = redistribute_synthesis_rates(kd_factor * alpha_0, delta_r)
        assert np.max(np.abs(scaled - kd_factor * base_redist)) < CIS_ADAPTER_FLUX_TOL

    # Verify exact orthogonal separation in canonical_redistribution_rhs at m=0, w_signed=0.
    kd_val = 0.35
    delta_r_g0 = np.array([1.25, -0.95, 0.20], dtype=np.float64)
    prob_base = _build_stiff_problem(with_feedback=False, events=())
    prob_kd = _build_stiff_problem(
        with_feedback=False,
        events=(PerturbationEvent(t_hour=12.0, gene_idx=0, kd_factor=kd_val),),
    )
    redist_ev = (RedistributionEvent(t_hour=12.0, gene_idx=0, delta_r=delta_r_g0),)

    m_zero = np.zeros_like(prob_base.m0)
    P_ref = prob_base.P0.copy()

    dm_base, _ = canonical_redistribution_rhs(24.0, m_zero, P_ref, prob_base, ())
    dm_redist, _ = canonical_redistribution_rhs(24.0, m_zero, P_ref, prob_base, redist_ev)
    dm_kd, _ = canonical_redistribution_rhs(24.0, m_zero, P_ref, prob_kd, ())
    dm_both, _ = canonical_redistribution_rhs(24.0, m_zero, P_ref, prob_kd, redist_ev)

    flux_base = float(np.sum(dm_base[0]))
    flux_redist = float(np.sum(dm_redist[0]))
    flux_kd = float(np.sum(dm_kd[0]))
    flux_both = float(np.sum(dm_both[0]))

    assert abs(flux_redist - flux_base) < CIS_ADAPTER_FLUX_TOL
    assert abs(flux_kd - kd_val * flux_base) < CIS_ADAPTER_FLUX_TOL
    assert abs(flux_both - flux_kd) < CIS_ADAPTER_FLUX_TOL

    psi_base = dm_base[0] / flux_base
    psi_redist = dm_redist[0] / flux_redist
    psi_kd = dm_kd[0] / flux_kd
    psi_both = dm_both[0] / flux_both

    assert float(np.max(np.abs(psi_redist - psi_base))) > 0.05
    assert float(np.max(np.abs(psi_kd - psi_base))) < CIS_ADAPTER_FLUX_TOL
    assert float(np.max(np.abs(psi_both - psi_redist))) < CIS_ADAPTER_FLUX_TOL


def test_integrate_redistribution_etd2rk_vs_radau_720h_null_and_swap() -> None:
    problem = _build_stiff_problem(
        horizon_hours=CIS_ADAPTER_HORIZON_HOURS,
        with_feedback=True,
        events=(PerturbationEvent(t_hour=24.0, gene_idx=1, kd_factor=0.65),),
    )
    redist_events = (
        RedistributionEvent(
            t_hour=12.0,
            gene_idx=0,
            delta_r=np.array([1.15, -0.85, 0.25], dtype=np.float64),
        ),
        RedistributionEvent(
            t_hour=120.0,
            gene_idx=2,
            delta_r=np.array([-0.60, 0.90, -0.20], dtype=np.float64),
        ),
    )
    cfg = Etd2rkConfig()

    etd = integrate_redistribution_etd2rk(problem, redist_events, cfg=cfg)
    radau = integrate_redistribution_radau_ref(
        problem,
        redist_events,
        rtol=1e-12,
        atol=1e-14,
    )

    assert etd.all_finite is True
    assert etd.is_qssa is False
    assert etd.min_m >= 0.0
    assert etd.min_P >= 0.0
    assert radau.all_finite is True
    assert radau.is_qssa is False

    assert _rel_l2(etd.m_traj, radau.m_traj) < CIS_ADAPTER_REL_L2_TOL
    assert _rel_l2(etd.P_traj, radau.P_traj) < CIS_ADAPTER_REL_L2_TOL
    assert _rel_l2(etd.psi_traj, radau.psi_traj) < CIS_ADAPTER_REL_L2_TOL

    # Null redistribution (empty and constant-shift) must match untouched Stage 4-B ETD2RK.
    ref_stage4 = integrate_closed_loop_etd2rk(problem, cfg=cfg)
    etd_empty = integrate_redistribution_etd2rk(problem, (), cfg=cfg)
    etd_const = integrate_redistribution_etd2rk(
        problem,
        (RedistributionEvent(t_hour=12.0, gene_idx=0, delta_r=np.full(3, 2.5, dtype=np.float64)),),
        cfg=cfg,
    )
    for null_res in (etd_empty, etd_const):
        assert float(np.max(np.abs(null_res.m_traj - ref_stage4.m_traj))) < CIS_ADAPTER_NULL_TOL
        assert float(np.max(np.abs(null_res.P_traj - ref_stage4.P_traj))) < CIS_ADAPTER_NULL_TOL
        assert float(np.max(np.abs(null_res.psi_traj - ref_stage4.psi_traj))) < CIS_ADAPTER_NULL_TOL

    # 0 <-> 1 isoform permutation equivariance over full 0-720 h trajectory.
    swap = [1, 0, 2]
    swapped_problem = _permute_problem_isoforms(problem, swap)
    swapped_events = tuple(
        RedistributionEvent(t_hour=ev.t_hour, gene_idx=ev.gene_idx, delta_r=ev.delta_r[swap].copy())
        for ev in redist_events
    )
    etd_swap = integrate_redistribution_etd2rk(swapped_problem, swapped_events, cfg=cfg)

    assert float(np.max(np.abs(etd_swap.m_traj - etd.m_traj[:, :, swap]))) < CIS_ADAPTER_SWAP_TOL
    assert float(np.max(np.abs(etd_swap.P_traj - etd.P_traj))) < CIS_ADAPTER_SWAP_TOL
    assert float(np.max(np.abs(etd_swap.psi_traj - etd.psi_traj[:, :, swap]))) < CIS_ADAPTER_SWAP_TOL


def test_cis_blockade_adapter_and_audit_cis_adapter_invariants() -> None:
    problem = _build_stiff_problem(
        horizon_hours=CIS_ADAPTER_HORIZON_HOURS,
        with_feedback=True,
        events=(PerturbationEvent(t_hour=48.0, gene_idx=1, kd_factor=0.70),),
    )
    adapter = CisBlockadeAdapter(CisRedistributionConfig())
    feats = extract_steric_oligo_features(
        "ASO_TEST",
        "ENSG_TEST_0",
        "GCTAGTCATGCTAGTCAT",
        flashzoi_embedding=np.array([0.5, -0.2, 0.9, 0.3], dtype=np.float64),
    )
    event = adapter.build_redistribution_event(
        feats,
        gene_idx=0,
        isoform_weights=np.array([1.0, -0.8, 0.1], dtype=np.float64),
        t_hour=12.0,
    )

    assert isinstance(event, RedistributionEvent)
    assert event.gene_idx == 0
    assert event.t_hour == pytest.approx(12.0)
    assert event.delta_r.shape == (3,)
    assert np.all(np.isfinite(event.delta_r))
    assert float(np.max(np.abs(event.delta_r))) <= adapter.config.max_abs_delta_r + 1e-12

    rollout = adapter.rollout(problem, (event,))
    assert rollout.all_finite is True
    assert rollout.is_qssa is False
    assert rollout.min_m >= 0.0
    assert rollout.min_P >= 0.0

    report = audit_cis_adapter_invariants(problem, (event,))
    assert isinstance(report, CisAdapterAuditReport)
    assert report.passed is True
    assert report.all_finite is True
    assert report.is_qssa is False
    assert report.min_m >= 0.0
    assert report.min_P >= 0.0
    assert report.rel_l2_m < CIS_ADAPTER_REL_L2_TOL
    assert report.rel_l2_P < CIS_ADAPTER_REL_L2_TOL
    assert report.rel_l2_psi < CIS_ADAPTER_REL_L2_TOL
    assert report.max_alpha_conservation_err < CIS_ADAPTER_FLUX_TOL
    assert report.null_max_abs_diff < CIS_ADAPTER_NULL_TOL
    assert report.max_abs_swap_err_m < CIS_ADAPTER_SWAP_TOL
    assert report.max_abs_swap_err_P < CIS_ADAPTER_SWAP_TOL
    assert report.max_abs_swap_err_psi < CIS_ADAPTER_SWAP_TOL
    assert report.etd2rk_runtime_ms >= 0.0
    assert report.radau_runtime_ms >= 0.0
