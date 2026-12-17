"""Blind adversarial test suite for `read2iso.stage4.signed_feedback` (`M17-T3`).

Authored strictly from `docs/milestones/M17-stage4b-closed-loop.md` and
`src/read2iso/stage4/signed_feedback.pyi` without inspecting any `src/**/*.py` file.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from read2iso.stage4.signed_feedback import (
    FEEDBACK_SWAP_TOL,
    N_ADAPTER_FEATURES,
    N_SIGNED_BASIS,
    REPRESSOR_BENCHMARK_RBPS,
    CrossFitSignedFeedbackModel,
    SignedFeedbackConfig,
    SignedFeedbackRecord,
    Stage3KisoGraph,
    audit_feedback_swap_equivariance,
    evaluate_feedback_ablations,
)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def _centered_log(probs: np.ndarray) -> np.ndarray:
    lp = np.log(np.clip(probs, 1e-15, 1.0))
    return lp - np.mean(lp)


def _make_kiso_graph(n_genes: int = 24) -> Stage3KisoGraph:
    """Create a symmetric non-negative block-structured Stage 3 `K_iso` PPI graph."""
    gene_ids = tuple(f"GENE_{g:03d}" for g in range(n_genes))
    mat = np.zeros((n_genes, n_genes), dtype=np.float64)
    # 4 co-regulated modules of size n_genes // 4 with strong intra-module K_iso
    block = n_genes // 4
    for b in range(4):
        lo, hi = b * block, (b + 1) * block
        mat[lo:hi, lo:hi] = 0.65
    np.fill_diagonal(mat, 1.0)
    return Stage3KisoGraph(gene_ids=gene_ids, k_iso_matrix=mat)


def _build_synthetic_feedback_dataset(
    kiso_graph: Stage3KisoGraph,
    *,
    cell_context: str,
    sample_prefix: str,
    pert_suffix: str,
    seed: int,
    zero_residual: bool = False,
    regime: str = "seen",
) -> list[SignedFeedbackRecord]:
    """Generate isoform-swap-equivariant signed-feedback perturbation records."""
    rng = np.random.default_rng(seed)
    n_genes = len(kiso_graph.gene_ids)
    # 3 repressor RBPs (negative sign) + 3 activator RBPs (positive sign) + 1 NMD factor
    rbp_specs: list[tuple[str, float, bool]] = [
        ("PTBP1", -1.0, False),
        ("SFPQ", -0.9, False),
        ("HNRNPK", -0.85, False),
        ("SRSF1", 1.0, False),
        ("RBFOX2", 0.9, False),
        ("U2AF2", 0.85, False),
        ("UPF1", 0.75, True),
    ]
    # Module-level gene sign aligned with K_iso blocks so K_iso propagation reinforces signal
    block = n_genes // 4
    gene_signs = np.array([1.0 if (g // block) % 2 == 0 else -1.0 for g in range(n_genes)], dtype=np.float64)

    records: list[SignedFeedbackRecord] = []
    for r_idx, (rbp, rbp_sign, is_nmd_exo) in enumerate(rbp_specs):
        pert_id = f"{rbp}_{pert_suffix}"
        sample_id = f"{sample_prefix}_{rbp}_{r_idx}"
        # Vary knockdown strength across perturbations so dynamic q(P) gating separates from static_comp
        kd_log2fc = -2.6 if (r_idx % 2 == 0) else -1.1
        if is_nmd_exo:
            kd_log2fc = -2.0
        for g_idx, gene_id in enumerate(kiso_graph.gene_ids):
            k_iso = 3
            anchor_logits = rng.normal(0.0, 0.5, size=k_iso).astype(np.float64)
            delta_eta = rng.normal(0.0, 0.25, size=k_iso).astype(np.float64)
            gamma_m16 = 0.7
            base_logits = anchor_logits + gamma_m16 * delta_eta
            p_ctrl = _softmax(anchor_logits)
            p_m16_amp = _softmax(base_logits)
            p_ms = _softmax(anchor_logits + 0.1 * delta_eta)

            log_delta = np.array([-0.6, 0.3, 0.9], dtype=np.float64) + rng.normal(0.0, 0.05, k_iso)
            log_synth = np.array([0.8, 0.1, -0.5], dtype=np.float64) + rng.normal(0.0, 0.05, k_iso)
            is_ptc_nmd = np.array([False, False, True], dtype=bool)
            # Vary structural domain_retention contrast across genes to exercise q(P) gating
            if g_idx % 3 == 0:
                domain_retention = np.array([0.98, 0.50, 0.05], dtype=np.float64)
            elif g_idx % 3 == 1:
                domain_retention = np.array([0.85, 0.55, 0.15], dtype=np.float64)
            else:
                domain_retention = np.array([0.65, 0.50, 0.35], dtype=np.float64)
            d2_ctrl = float(rng.uniform(0.05, 0.35))

            if zero_residual:
                p_trt = p_m16_amp.copy()
            else:
                # Permutation-equivariant isoform feature direction (domain_retention + NMD)
                iso_axis = domain_retention - np.mean(domain_retention)
                nmd_axis = is_ptc_nmd.astype(np.float64) - np.mean(is_ptc_nmd.astype(np.float64))
                # Strong protein-dependent structural availability q(P) scaled by knockdown & domain contrast
                q_scale = np.tanh(abs(kd_log2fc) * float(np.std(domain_retention))) * 2.2
                # Signed RBP + signed gene/K_iso residual + NMD residual
                fb_logits = (
                    1.05 * rbp_sign * q_scale * iso_axis
                    + 0.75 * rbp_sign * gene_signs[g_idx] * q_scale * iso_axis
                    + (1.10 * nmd_axis if is_nmd_exo else 0.0)
                )
                p_trt = _softmax(base_logits + fb_logits)

            records.append(
                SignedFeedbackRecord(
                    sample_id=sample_id,
                    gene_id=gene_id,
                    perturbation_id=pert_id,
                    rbp_symbol=rbp,
                    cell_context=cell_context,
                    regime=regime,
                    ident_weight=float(rng.uniform(0.6, 1.4)),
                    anchor_logits=anchor_logits,
                    delta_eta=delta_eta,
                    gamma_m16=gamma_m16,
                    p_ctrl=p_ctrl,
                    p_m16_amp=p_m16_amp,
                    p_ms=p_ms,
                    log_delta=log_delta,
                    log_synth=log_synth,
                    is_ptc_nmd=is_ptc_nmd,
                    domain_retention=domain_retention,
                    kd_log2fc=kd_log2fc,
                    d2_ctrl=d2_ctrl,
                    is_nmd_exosome=is_nmd_exo,
                    p_trt=p_trt,
                    p_zo1=None,
                )
            )
    return records


def _swap_record_01(rec: SignedFeedbackRecord) -> SignedFeedbackRecord:
    """Swap isoform indices 0 and 1 across every per-isoform vector in `rec`."""
    perm = list(range(len(rec.anchor_logits)))
    perm[0], perm[1] = perm[1], perm[0]
    return replace(
        rec,
        anchor_logits=rec.anchor_logits[perm].copy(),
        delta_eta=rec.delta_eta[perm].copy(),
        p_ctrl=rec.p_ctrl[perm].copy(),
        p_m16_amp=rec.p_m16_amp[perm].copy(),
        p_ms=rec.p_ms[perm].copy(),
        log_delta=rec.log_delta[perm].copy(),
        log_synth=rec.log_synth[perm].copy(),
        is_ptc_nmd=rec.is_ptc_nmd[perm].copy(),
        domain_retention=rec.domain_retention[perm].copy(),
        p_trt=None if rec.p_trt is None else rec.p_trt[perm].copy(),
        p_zo1=None if rec.p_zo1 is None else rec.p_zo1[perm].copy(),
    )


class TestSignedFeedbackGovernanceAndValidation:
    """Tests strict `0% K562` treated fitting and input validation on `CrossFitSignedFeedbackModel`."""

    def test_fit_rejects_k562_and_non_hepg2_rows_strictly(self) -> None:
        kiso = _make_kiso_graph(n_genes=12)
        hepg2_a = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="HG_TR1", pert_suffix="sh1", seed=1
        )
        hepg2_b = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="HG_TR2", pert_suffix="sh2", seed=2
        )
        train_clean = hepg2_a + hepg2_b

        # Inject a single K562 treated row -> MUST raise ValueError
        k562_row = replace(train_clean[0], sample_id="K562_LEAK", cell_context="K562")
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit([*train_clean, k562_row], kiso)

        # Inject an arbitrary non-HepG2 context row -> MUST raise ValueError
        jurkat_row = replace(train_clean[0], sample_id="JURKAT_LEAK", cell_context="Jurkat")
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit([*train_clean, jurkat_row], kiso)

        # Empty training set -> MUST raise ValueError
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit([], kiso)

        # Missing p_trt -> MUST raise ValueError
        missing_trt = replace(train_clean[0], p_trt=None)
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit([missing_trt, *train_clean[1:]], kiso)

        # Invalid K_iso graphs (negative, NaN, mismatched shape) -> MUST raise ValueError
        neg_mat = kiso.k_iso_matrix.copy()
        neg_mat[0, 1] = -0.1
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit(
                train_clean, Stage3KisoGraph(gene_ids=kiso.gene_ids, k_iso_matrix=neg_mat)
            )
        nan_mat = kiso.k_iso_matrix.copy()
        nan_mat[0, 0] = np.nan
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit(
                train_clean, Stage3KisoGraph(gene_ids=kiso.gene_ids, k_iso_matrix=nan_mat)
            )
        with pytest.raises(ValueError):
            CrossFitSignedFeedbackModel().fit(
                train_clean,
                Stage3KisoGraph(gene_ids=kiso.gene_ids, k_iso_matrix=np.ones((4, 5))),
            )

        # Clean HepG2 fit succeeds with k562_treated_rows_in_fit == 0 and contract weight dims
        model = CrossFitSignedFeedbackModel(SignedFeedbackConfig(n_cv_folds=3, seed=0))
        model.fit(train_clean, kiso)
        assert model.is_fitted is True
        assert model.fit_contexts_seen == frozenset({"HepG2"})
        assert model.k562_treated_rows_in_fit == 0
        assert N_SIGNED_BASIS >= 1
        assert model.adapter_weights.shape == (N_ADAPTER_FEATURES,)
        assert np.all(np.isfinite(model.adapter_weights))


class TestSignedFeedbackRegimesAndNegativeControl:
    """Tests 4 simplex regimes, isolated `feedback_sign_shuffled`, JSD/Systema CIs, swap, and Wiener damping."""

    def test_four_aligned_regimes_on_simplex_and_zero_feedback_exactness(self) -> None:
        kiso = _make_kiso_graph(n_genes=16)
        train_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="TR1", pert_suffix="sh1", seed=10
        ) + _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="TR2", pert_suffix="sh2", seed=11
        )
        val_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="VAL", pert_suffix="sh3", seed=12
        )

        model = CrossFitSignedFeedbackModel(SignedFeedbackConfig(n_cv_folds=3, seed=0))
        model.fit(train_recs, kiso)
        bundle = model.predict(val_recs, kiso, shuffle_seed=17)

        expected_keys = {(r.sample_id, r.gene_id) for r in val_recs}
        for regime_dict in (
            bundle.dynamic_probs,
            bundle.static_comp_probs,
            bundle.zero_feedback_probs,
            bundle.feedback_sign_shuffled_probs,
        ):
            assert set(regime_dict.keys()) == expected_keys
            for probs in regime_dict.values():
                assert np.all(np.isfinite(probs))
                assert np.all(probs >= 0.0)
                assert abs(float(np.sum(probs)) - 1.0) < 1e-12

        # zero_feedback MUST equal exact softmax(anchor_logits + gamma_m16 * delta_eta)
        for rec in val_recs:
            expected_zero = _softmax(rec.anchor_logits + rec.gamma_m16 * rec.delta_eta)
            got_zero = bundle.zero_feedback_probs[(rec.sample_id, rec.gene_id)]
            assert np.allclose(got_zero, expected_zero, atol=1e-12, rtol=1e-12)

    def test_sign_shuffled_holds_base_logits_fixed_in_zero_feedback_limit(self) -> None:
        """When residual feedback is zero, `feedback_sign_shuffled` MUST equal `zero_feedback`."""
        kiso = _make_kiso_graph(n_genes=12)
        zero_train = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="ZT1", pert_suffix="sh1", seed=20, zero_residual=True
        ) + _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="ZT2", pert_suffix="sh2", seed=21, zero_residual=True
        )
        zero_eval = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="ZE", pert_suffix="sh3", seed=22, zero_residual=True
        )

        model = CrossFitSignedFeedbackModel(SignedFeedbackConfig(n_cv_folds=3, seed=0))
        model.fit(zero_train, kiso)
        bundle = model.predict(zero_eval, kiso, shuffle_seed=99)

        for key in bundle.zero_feedback_probs:
            p_zero = bundle.zero_feedback_probs[key]
            p_shuf = bundle.feedback_sign_shuffled_probs[key]
            p_dyn = bundle.dynamic_probs[key]
            assert np.allclose(p_shuf, p_zero, atol=1e-10), (
                "feedback_sign_shuffled must hold direct base logits fixed when feedback is zero"
            )
            assert np.allclose(p_dyn, p_zero, atol=1e-10)

    def test_dynamic_strictly_beats_sign_shuffled_on_jsd_systema_and_bootstrap_ci(self) -> None:
        kiso = _make_kiso_graph(n_genes=28)
        train_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="HG_A", pert_suffix="sh1", seed=30
        ) + _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="HG_B", pert_suffix="sh2", seed=31
        )
        val_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="HG_VAL", pert_suffix="sh3", seed=32
        )
        # Zero-shot K562 transport (0% K562 in fit)
        k562_recs = _build_synthetic_feedback_dataset(
            kiso,
            cell_context="K562",
            sample_prefix="K562_TR",
            pert_suffix="sh4",
            seed=33,
            regime="Zero_shot_c",
        )

        model = CrossFitSignedFeedbackModel(SignedFeedbackConfig(n_cv_folds=3, seed=0))
        model.fit(train_recs, kiso)
        assert model.k562_treated_rows_in_fit == 0

        for split_name, recs in [("val", val_recs), ("transport", k562_recs)]:
            bundle = model.predict(recs, kiso, shuffle_seed=7)
            metrics = evaluate_feedback_ablations(
                recs,
                bundle,
                split_name=split_name,
                n_bootstrap=200,
                seed=0,
            )
            assert metrics.split_name == split_name
            assert metrics.n_contrasts == len(recs)
            assert metrics.n_genes == len(kiso.gene_ids)
            # Dynamic strictly beats isolated sign-shuffled negative control on JSD & Systema
            assert metrics.dynamic_jsd < metrics.feedback_sign_shuffled_jsd
            assert metrics.jsd_gain_vs_sign_shuffled > 0.0
            assert metrics.ci_low_vs_sign_shuffled > 0.0
            assert metrics.ci_high_vs_sign_shuffled >= metrics.ci_low_vs_sign_shuffled
            assert metrics.dynamic_systema_pearson > metrics.feedback_sign_shuffled_systema_pearson
            assert metrics.systema_gain_vs_sign_shuffled > 0.0
            # Dynamic strictly beats zero-feedback, static_comp, and MeanShift; repressors improve
            assert {"PTBP1", "SFPQ", "HNRNPK"}.issubset(REPRESSOR_BENCHMARK_RBPS)
            assert metrics.jsd_gain_vs_zero_fb > 0.0
            assert metrics.jsd_gain_vs_static_comp > 0.0
            assert metrics.dynamic_rec_vs_meanshift > 0.0
            assert metrics.repressor_dynamic_jsd is not None
            assert metrics.repressor_zero_fb_jsd is not None
            assert metrics.repressor_dynamic_jsd < metrics.repressor_zero_fb_jsd
            assert metrics.repressor_direction_acc is not None
            assert metrics.repressor_direction_acc > 0.5

    def test_isoform_0_1_swap_equivariance_below_1e12(self) -> None:
        kiso = _make_kiso_graph(n_genes=16)
        train_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="SW_TR1", pert_suffix="sh1", seed=40
        ) + _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="SW_TR2", pert_suffix="sh2", seed=41
        )
        eval_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="SW_EV", pert_suffix="sh3", seed=42
        )

        model = CrossFitSignedFeedbackModel(SignedFeedbackConfig(n_cv_folds=3, seed=0))
        model.fit(train_recs, kiso)

        # Built-in swap audit report at contract tolerance (<= 1e-12)
        assert FEEDBACK_SWAP_TOL <= 1e-12
        audit = audit_feedback_swap_equivariance(model, eval_recs, kiso, tol=FEEDBACK_SWAP_TOL, seed=0)
        assert audit.n_records_audited == len(eval_recs)
        assert audit.max_dynamic_swap_err < 1e-12
        assert audit.max_static_swap_err < 1e-12
        assert audit.passed is True

        # Independent explicit 0 <-> 1 swap verification
        swapped_recs = [_swap_record_01(r) for r in eval_recs]
        bundle_orig = model.predict(eval_recs, kiso, shuffle_seed=5)
        bundle_swap = model.predict(swapped_recs, kiso, shuffle_seed=5)
        perm = [1, 0, 2]
        for key in bundle_orig.dynamic_probs:
            dyn_err = float(np.max(np.abs(bundle_swap.dynamic_probs[key][perm] - bundle_orig.dynamic_probs[key])))
            stat_err = float(
                np.max(np.abs(bundle_swap.static_comp_probs[key][perm] - bundle_orig.static_comp_probs[key]))
            )
            assert dyn_err < 1e-12
            assert stat_err < 1e-12

    def test_d2_ctrl_wiener_damping_monotonicity(self) -> None:
        kiso = _make_kiso_graph(n_genes=16)
        train_recs = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="WD_TR1", pert_suffix="sh1", seed=50
        ) + _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="WD_TR2", pert_suffix="sh2", seed=51
        )
        base_eval = _build_synthetic_feedback_dataset(
            kiso, cell_context="HepG2", sample_prefix="WD_EV", pert_suffix="sh3", seed=52
        )[:24]

        # Force strictly positive alpha_d2 via single-point grid
        model_damped = CrossFitSignedFeedbackModel(
            SignedFeedbackConfig(n_cv_folds=3, d2_wiener_alpha_grid=(2.5,), seed=0)
        )
        model_damped.fit(train_recs, kiso)
        assert model_damped.selected_d2_wiener_alpha == pytest.approx(2.5)

        d2_levels = [0.0, 0.5, 2.0, 10.0, 1e4]
        mean_logit_shifts: list[float] = []
        for d2_val in d2_levels:
            recs_at_d2 = [replace(r, d2_ctrl=d2_val) for r in base_eval]
            bundle = model_damped.predict(recs_at_d2, kiso, shuffle_seed=3)
            shifts = [
                float(
                    np.linalg.norm(
                        _centered_log(bundle.dynamic_probs[k]) - _centered_log(bundle.zero_feedback_probs[k])
                    )
                )
                for k in bundle.dynamic_probs
            ]
            mean_logit_shifts.append(float(np.mean(shifts)))

        assert mean_logit_shifts[0] > 1e-4, "Active feedback shift must be non-zero at d2_ctrl=0"
        for lo, hi in zip(mean_logit_shifts[:-1], mean_logit_shifts[1:], strict=True):
            assert hi < lo, f"Expected strictly decreasing feedback magnitude with larger d2_ctrl: {mean_logit_shifts}"
        # Extreme d2_ctrl damps feedback nearly to zero_feedback
        assert mean_logit_shifts[-1] < 0.01 * mean_logit_shifts[0]

        # With alpha_d2 == 0.0, d2_ctrl must NOT alter predictions
        model_undamped = CrossFitSignedFeedbackModel(
            SignedFeedbackConfig(n_cv_folds=3, d2_wiener_alpha_grid=(0.0,), seed=0)
        )
        model_undamped.fit(train_recs, kiso)
        assert model_undamped.selected_d2_wiener_alpha == pytest.approx(0.0)
        b_low = model_undamped.predict([replace(r, d2_ctrl=0.0) for r in base_eval], kiso, shuffle_seed=3)
        b_high = model_undamped.predict([replace(r, d2_ctrl=100.0) for r in base_eval], kiso, shuffle_seed=3)
        for key in b_low.dynamic_probs:
            assert np.allclose(b_low.dynamic_probs[key], b_high.dynamic_probs[key], atol=1e-12)
