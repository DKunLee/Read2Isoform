"""Blind adversarial test suite for `read2iso.stage4.closed_loop_ode` (`M17-T3`).

Authored strictly from `docs/milestones/M17-stage4b-closed-loop.md` and
`src/read2iso/stage4/closed_loop_ode.pyi` without inspecting any `src/**/*.py` file.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from read2iso.stage4.closed_loop_ode import (
    ETD_TAYLOR_THRESHOLD,
    STIFF_HORIZON_HOURS,
    STIFF_REL_L2_TOL,
    STIFF_SWAP_TOL,
    ClosedLoopOdeProblem,
    ClosedLoopTrajectoryCalibrator,
    Etd2rkConfig,
    LongitudinalGeneRecord,
    PerturbationEvent,
    TrajectoryCalibrationConfig,
    audit_stiff_solver_against_radau,
    canonical_closed_loop_rhs,
    evaluate_longitudinal_cohort,
    integrate_closed_loop_etd2rk,
    integrate_closed_loop_radau_ref,
    phi1_phi2_neg,
)


def _exact_phi1_phi2_scalar(x: float) -> tuple[float, float]:
    """High-accuracy scalar reference for `phi_1(-x)` and `phi_2(-x)` for `x >= 0`."""
    if x < 1e-4:
        p1 = (
            1.0
            - x / 2.0
            + (x**2) / 6.0
            - (x**3) / 24.0
            + (x**4) / 120.0
            - (x**5) / 720.0
            + (x**6) / 5040.0
        )
        p2 = (
            0.5
            - x / 6.0
            + (x**2) / 24.0
            - (x**3) / 120.0
            + (x**4) / 720.0
            - (x**5) / 5040.0
            + (x**6) / 40320.0
        )
        return p1, p2
    expm1_neg = math.expm1(-x)
    p1 = -expm1_neg / x
    p2 = (expm1_neg + x) / (x * x)
    return p1, p2


def _make_stiff_problem(
    *,
    n_genes: int = 4,
    k_iso: int = 2,
    t_end: float = 720.0,
    n_eval: int = 73,
    include_events: bool = True,
) -> ClosedLoopOdeProblem:
    """Build a stiff 0-720 h coupled isoform-mRNA + proteoform ODE problem."""
    rng = np.random.default_rng(42)
    m0 = np.linspace(1.2, 4.5, n_genes * k_iso, dtype=np.float64).reshape(n_genes, k_iso)
    P0 = np.linspace(2.0, 6.0, n_genes, dtype=np.float64)
    # Stiff decay span: fast NMD isoform (~2.5 / h) vs slow stable isoform (~0.02 / h)
    delta = np.zeros((n_genes, k_iso), dtype=np.float64)
    for g in range(n_genes):
        for k in range(k_iso):
            delta[g, k] = 2.5 if k == 0 else (0.02 + 0.03 * (g + 1) / n_genes + 0.05 * k)
    gamma = np.linspace(0.008, 0.04, n_genes, dtype=np.float64)
    alpha_0 = delta * m0 * rng.uniform(0.85, 1.15, size=(n_genes, k_iso))
    k_tl = np.linspace(0.08, 0.20, n_genes, dtype=np.float64)
    w_iso = np.ones((n_genes, k_iso), dtype=np.float64)
    w_iso[:, 0] = 0.15  # lower translational weight for NMD-like isoform
    beta_0 = 0.05
    # Signed regulatory coupling tensor (n_genes, k_iso, n_genes)
    w_signed = rng.uniform(-0.8, 0.8, size=(n_genes, k_iso, n_genes)).astype(np.float64)
    # Ensure opposing isoform regulation so psi shifts dynamically
    w_signed[:, 1, :] = -0.75 * w_signed[:, 0, :] + 0.15
    t_eval_hours = np.linspace(0.0, t_end, n_eval, dtype=np.float64)
    events: tuple[PerturbationEvent, ...] = ()
    if include_events:
        events = (
            PerturbationEvent(t_hour=24.0, gene_idx=0, kd_factor=0.15),
            PerturbationEvent(t_hour=168.0, gene_idx=1, kd_factor=0.25),
            PerturbationEvent(t_hour=360.0, gene_idx=0, kd_factor=1.0),
            PerturbationEvent(t_hour=512.5, gene_idx=min(2, n_genes - 1), kd_factor=0.20),
        )
    return ClosedLoopOdeProblem(
        n_genes=n_genes,
        k_iso=k_iso,
        m0=m0,
        P0=P0,
        alpha_0=alpha_0,
        delta=delta,
        gamma=gamma,
        k_tl=k_tl,
        w_iso=w_iso,
        beta_0=beta_0,
        w_signed=w_signed,
        t_eval_hours=t_eval_hours,
        events=events,
    )


def _swap_isoforms_01(problem: ClosedLoopOdeProblem) -> ClosedLoopOdeProblem:
    """Return a copy of `problem` with isoform indices 0 and 1 swapped."""
    perm = list(range(problem.k_iso))
    perm[0], perm[1] = perm[1], perm[0]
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


def _make_synthetic_longitudinal_genes(
    *,
    prefix: str,
    n_genes: int,
    seed: int,
    include_targets: bool = True,
) -> list[LongitudinalGeneRecord]:
    """Generate synthetic coupled longitudinal isoform trajectories with Day-0 features."""
    rng = np.random.default_rng(seed)
    time_hours = (0.0, 24.0, 72.0, 168.0, 336.0)
    t_future = np.array(time_hours[1:], dtype=np.float64)
    records: list[LongitudinalGeneRecord] = []
    for i in range(n_genes):
        k_iso = 3
        psi0 = rng.dirichlet(np.array([2.0, 2.5, 1.5], dtype=np.float64))
        expr0 = float(rng.uniform(20.0, 200.0)) * psi0
        is_ptc = np.array([True, False, False], dtype=bool)
        uorf = np.array([True, False, True], dtype=bool)
        ms_det = np.array([False, True, False], dtype=bool)
        uniprot = np.array([False, True, False], dtype=bool)
        utr3 = np.array([2400.0, 600.0, 1400.0], dtype=np.float64) + rng.uniform(-50.0, 50.0, k_iso)
        orf = np.array([900.0, 1800.0, 1200.0], dtype=np.float64)
        tx_len = utr3 + orf + 300.0

        # Coupled relaxation: canonical coding isoform gains fraction over NMD isoform
        # modulated by total expression (ribosome capacity effect).
        psi_targets: np.ndarray | None = None
        if include_targets:
            total_expr = float(np.sum(expr0))
            cap_factor = 1.0 / (1.0 + 0.004 * total_expr)
            # Log-ratio drift favoring canonical uniprot/ms-detected over PTC/NMD
            drift_rate = np.array([-0.0055, 0.0045, -0.0010], dtype=np.float64) * (0.6 + cap_factor)
            log_psi0 = np.log(np.clip(psi0, 1e-8, 1.0))
            psi_targets = np.zeros((k_iso, len(t_future)), dtype=np.float64)
            for j, t_h in enumerate(t_future):
                relax = 1.0 - math.exp(-0.012 * float(t_h))
                logits = log_psi0 + drift_rate * 120.0 * relax
                logits -= np.max(logits)
                probs = np.exp(logits)
                psi_targets[:, j] = probs / np.sum(probs)

        records.append(
            LongitudinalGeneRecord(
                gene_id=f"{prefix}_GENE_{i:03d}",
                isoform_ids=(f"{prefix}_G{i}_ISO0", f"{prefix}_G{i}_ISO1", f"{prefix}_G{i}_ISO2"),
                psi_day0=psi0,
                expr_day0=expr0,
                is_ptc_nmd=is_ptc,
                has_upstream_uorf=uorf,
                ms_detected=ms_det,
                uniprot_canonical_match=uniprot,
                utr3_length_nt=utr3,
                orf_length_nt=orf,
                transcript_length_nt=tx_len,
                time_hours=time_hours,
                psi_targets=psi_targets,
            )
        )
    return records


class TestPhi1Phi2Neg:
    """Tests for exactness, continuity, positivity, and validation of `phi1_phi2_neg`."""

    def test_exactness_positivity_and_ordering_across_scales(self) -> None:
        xs = np.array(
            [0.0, 1e-12, 1e-8, 1e-6 - 1e-9, 1e-6 + 1e-9, 1e-3, 1.0, 50.0, 500.0],
            dtype=np.float64,
        )
        phi1, phi2 = phi1_phi2_neg(xs)
        assert phi1.shape == xs.shape
        assert phi2.shape == xs.shape
        assert np.all(np.isfinite(phi1))
        assert np.all(np.isfinite(phi2))
        assert np.all(phi1 > 0.0)
        assert np.all(phi2 > 0.0)
        assert np.all(phi1 >= phi2)

        for idx, x_val in enumerate(xs):
            ref1, ref2 = _exact_phi1_phi2_scalar(float(x_val))
            assert abs(float(phi1[idx]) - ref1) < 1e-12, f"phi1 mismatch at x={x_val}"
            # Allow 1e-8 right above the 1e-6 Taylor switch where expm1 loses ~6 digits
            tol2 = 1e-8 if (0.5e-6 <= x_val <= 1e-4) else 1e-12
            assert abs(float(phi2[idx]) - ref2) < tol2, f"phi2 mismatch at x={x_val}"

    def test_continuity_across_taylor_threshold(self) -> None:
        thresh = float(ETD_TAYLOR_THRESHOLD)
        assert 0.0 < thresh <= 1e-4
        eps = 1e-9
        pair = np.array([thresh - eps, thresh + eps], dtype=np.float64)
        phi1, phi2 = phi1_phi2_neg(pair, taylor_threshold=thresh)
        assert abs(float(phi1[1] - phi1[0])) < 1e-8
        assert abs(float(phi2[1] - phi2[0])) < 1e-7
        # Monotone decreasing on [0, inf)
        assert float(phi1[1]) <= float(phi1[0]) + 1e-12
        assert float(phi2[1]) <= float(phi2[0]) + 1e-7

    def test_rejects_negative_and_non_finite_inputs(self) -> None:
        with pytest.raises(ValueError):
            phi1_phi2_neg(np.array([-1e-6], dtype=np.float64))
        with pytest.raises(ValueError):
            phi1_phi2_neg(np.array([0.0, np.nan], dtype=np.float64))
        with pytest.raises(ValueError):
            phi1_phi2_neg(np.array([1.0, np.inf], dtype=np.float64))


class TestClosedLoopRhsAndEtd2rk:
    """Tests for `canonical_closed_loop_rhs`, `integrate_closed_loop_etd2rk`, and `Radau` audit."""

    def test_canonical_rhs_matches_spec_and_event_switches(self) -> None:
        problem = _make_stiff_problem(n_genes=4, k_iso=3, include_events=True)
        m = problem.m0 * 1.15
        P = problem.P0 * 0.85

        for t_check, expected_kd in [
            (0.0, np.array([1.0, 1.0, 1.0, 1.0])),
            (50.0, np.array([0.15, 1.0, 1.0, 1.0])),
            (200.0, np.array([0.15, 0.25, 1.0, 1.0])),
            (400.0, np.array([1.0, 0.25, 1.0, 1.0])),
            (600.0, np.array([1.0, 0.25, 0.20, 1.0])),
        ]:
            dm, dP = canonical_closed_loop_rhs(t_check, m, P, problem)
            dq = np.tanh((P - problem.P0) / (problem.P0 + 1e-6))
            reg = np.einsum("gkr,r->gk", problem.w_signed, dq)
            exp_dm = (
                problem.alpha_0 * expected_kd[:, None] * np.exp(2.0 * np.tanh(0.5 * reg))
                - problem.delta * m
            )
            denom = 1.0 + problem.beta_0 * float(np.sum(m))
            exp_dP = problem.k_tl * np.sum(problem.w_iso * m, axis=1) / denom - problem.gamma * P
            assert np.allclose(dm, exp_dm, rtol=1e-12, atol=1e-12)
            assert np.allclose(dP, exp_dP, rtol=1e-12, atol=1e-12)

    def test_etd2rk_0_720h_matches_piecewise_radau_and_preserves_invariants(self) -> None:
        assert STIFF_HORIZON_HOURS >= 720.0
        problem = _make_stiff_problem(n_genes=4, k_iso=2, t_end=720.0, n_eval=73, include_events=True)
        cfg = Etd2rkConfig(
            dt_base_hours=0.25,
            dt_event_hours=0.05,
            event_window_hours=12.0,
            taylor_threshold=1e-6,
        )
        etd_res = integrate_closed_loop_etd2rk(problem, cfg=cfg)
        radau_res = integrate_closed_loop_radau_ref(problem, rtol=1e-12, atol=1e-14)
        audit = audit_stiff_solver_against_radau(
            problem,
            cfg=cfg,
            rel_l2_tol=STIFF_REL_L2_TOL,
            swap_tol=STIFF_SWAP_TOL,
        )

        # Solver contract invariants
        assert etd_res.is_qssa is False
        assert radau_res.is_qssa is False
        assert etd_res.all_finite is True
        assert etd_res.min_m >= 0.0
        assert etd_res.min_P >= 0.0
        assert etd_res.m_traj.shape == (73, 4, 2)
        assert etd_res.P_traj.shape == (73, 4)
        assert etd_res.psi_traj.shape == (73, 4, 2)
        assert np.all(etd_res.m_traj >= 0.0)
        assert np.all(etd_res.P_traj >= 0.0)
        assert np.all(np.isfinite(etd_res.psi_traj))
        assert np.allclose(etd_res.psi_traj.sum(axis=-1), 1.0, atol=1e-12)

        # Independent rel-L2 cross-check against piecewise Radau
        rel_l2_m = float(np.linalg.norm(etd_res.m_traj - radau_res.m_traj) / np.linalg.norm(radau_res.m_traj))
        rel_l2_P = float(np.linalg.norm(etd_res.P_traj - radau_res.P_traj) / np.linalg.norm(radau_res.P_traj))
        rel_l2_psi = float(
            np.linalg.norm(etd_res.psi_traj - radau_res.psi_traj) / np.linalg.norm(radau_res.psi_traj)
        )
        assert rel_l2_m < 1e-3
        assert rel_l2_P < 1e-3
        assert rel_l2_psi < 1e-3

        # Audit report contract
        assert audit.rel_l2_m < 1e-3
        assert audit.rel_l2_P < 1e-3
        assert audit.rel_l2_psi < 1e-3
        assert audit.max_abs_swap_err_m < 1e-12
        assert audit.max_abs_swap_err_P < 1e-12
        assert audit.max_abs_swap_err_psi < 1e-12
        assert audit.min_m >= 0.0
        assert audit.min_P >= 0.0
        assert audit.all_finite is True
        assert audit.passed is True

    def test_isoform_0_1_swap_equivariance_rhs_and_etd2rk(self) -> None:
        problem = _make_stiff_problem(n_genes=4, k_iso=3, t_end=240.0, n_eval=25, include_events=True)
        swapped = _swap_isoforms_01(problem)
        perm = [1, 0, 2]

        # 1. RHS swap equivariance
        m = problem.m0 * 1.2
        P = problem.P0 * 0.9
        dm, dP = canonical_closed_loop_rhs(180.0, m, P, problem)
        dm_sw, dP_sw = canonical_closed_loop_rhs(180.0, m[:, perm], P, swapped)
        assert float(np.max(np.abs(dm_sw[:, perm] - dm))) < 1e-12
        assert float(np.max(np.abs(dP_sw - dP))) < 1e-12

        # 2. Full ETD2RK trajectory swap equivariance
        res = integrate_closed_loop_etd2rk(problem)
        res_sw = integrate_closed_loop_etd2rk(swapped)
        assert float(np.max(np.abs(res_sw.m_traj[:, :, perm] - res.m_traj))) < 1e-12
        assert float(np.max(np.abs(res_sw.P_traj - res.P_traj))) < 1e-12
        assert float(np.max(np.abs(res_sw.psi_traj[:, :, perm] - res.psi_traj))) < 1e-12


class TestClosedLoopTrajectoryCalibrator:
    """Tests for `D037`-clean longitudinal calibration, zero-shot rollout, and evaluation."""

    def test_fit_rejects_excluded_d037_genes_empty_and_missing_targets(self) -> None:
        xu_train = _make_synthetic_longitudinal_genes(prefix="XU_TR", n_genes=6, seed=10)
        cal = ClosedLoopTrajectoryCalibrator()
        assert cal.is_fitted is False

        with pytest.raises(ValueError):
            cal.fit([])

        # Reject D037 excluded gene ID (e.g. chr8/chr9/chr18 or M02 shortlist gene)
        with pytest.raises(ValueError):
            cal.fit(xu_train, excluded_gene_ids={xu_train[2].gene_id})

        # Reject training record with missing psi_targets
        no_target = _make_synthetic_longitudinal_genes(
            prefix="XU_NOTGT", n_genes=2, seed=11, include_targets=False
        )
        with pytest.raises(ValueError):
            cal.fit(no_target)

    def test_calibrator_simplex_conservation_improvement_and_zero_shot(self) -> None:
        xu_train = _make_synthetic_longitudinal_genes(prefix="XU_TR", n_genes=20, seed=101)
        xu_val = _make_synthetic_longitudinal_genes(prefix="XU_VAL", n_genes=12, seed=202)
        schubert_zeroshot = _make_synthetic_longitudinal_genes(
            prefix="SCHUBERT_ZS", n_genes=5, seed=303, include_targets=False
        )
        d037_excluded = {"ENSG_M02_SHORTLIST_01", "ENSG_CHR8_LOCKED_01"}

        cal = ClosedLoopTrajectoryCalibrator(TrajectoryCalibrationConfig(l2_reg=1e-2, seed=0))
        cal.fit(xu_train, excluded_gene_ids=d037_excluded)

        assert cal.is_fitted is True
        assert cal.n_train_genes == len(xu_train)
        assert math.isfinite(cal.beta_0) and cal.beta_0 >= 0.0
        assert math.isfinite(cal.gamma_rel) and cal.gamma_rel > 0.0

        val_preds = cal.rollout_cohort(xu_val)
        assert set(val_preds.keys()) == {g.gene_id for g in xu_val}
        for gene in xu_val:
            pred = val_preds[gene.gene_id]
            assert pred.shape == (len(gene.isoform_ids), len(gene.time_hours) - 1)
            assert np.all(np.isfinite(pred))
            assert np.all(pred >= 0.0)
            assert np.allclose(pred.sum(axis=0), 1.0, atol=1e-12)

        # Decoupled static baseline (no coupled drift from Day-0)
        eq3_baseline = {
            g.gene_id: np.repeat(g.psi_day0[:, None], len(g.time_hours) - 1, axis=1)
            for g in xu_val
        }
        metrics = evaluate_longitudinal_cohort(
            "xu_val",
            xu_val,
            val_preds,
            eq3_predictions_by_gene=eq3_baseline,
            d037_clean=True,
        )
        assert metrics.cohort_name == "xu_val"
        assert metrics.n_genes == len(xu_val)
        assert metrics.d037_clean is True
        assert math.isfinite(metrics.model_mae) and math.isfinite(metrics.model_jsd)
        assert metrics.model_mae < metrics.eq3_decoupled_mae
        assert metrics.model_jsd < metrics.eq3_decoupled_jsd
        assert metrics.mae_gain_vs_eq3 > 0.0
        assert metrics.jsd_gain_vs_eq3 > 0.0

        # Zero-shot Day-0 rollout on Schubert-like records with psi_targets=None (no refitting)
        beta_before = cal.beta_0
        gamma_before = cal.gamma_rel
        n_train_before = cal.n_train_genes
        zs_preds = cal.rollout_cohort(schubert_zeroshot)
        assert cal.beta_0 == beta_before
        assert cal.gamma_rel == gamma_before
        assert cal.n_train_genes == n_train_before
        for gene in schubert_zeroshot:
            pred = zs_preds[gene.gene_id]
            assert pred.shape == (len(gene.isoform_ids), len(gene.time_hours) - 1)
            assert np.all(np.isfinite(pred))
            assert np.all(pred >= 0.0)
            assert np.allclose(pred.sum(axis=0), 1.0, atol=1e-12)
