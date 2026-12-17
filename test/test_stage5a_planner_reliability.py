"""Blind contract tests for `read2iso.stage5.steric_planner` and `read2iso.stage5.reliability` (`M18A-T3`).

Authored strictly from `docs/milestones/M18A-stage5a-steric-design.md` and the public `.pyi` stubs.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from read2iso.stage5.reliability import (
    D045_MIN_COVERAGE_FLOOR,
    D045_PRECISION_TARGET,
    RELIABILITY_INVARIANCE_TOL,
    CandidateReliabilityDecision,
    CandidateReliabilityGate,
    CandidateReliabilityInput,
    ReliabilityEvalMetrics,
    ReliabilityGateConfig,
    ReliabilityGateSummary,
    audit_reliability_permutation_invariance,
    evaluate_reliability_gate,
)
from read2iso.stage5.steric_planner import (
    D037_EXCLUDED_TRAIN_CHROMS,
    PLANNER_ABLATION_REGIMES,
    PlannerPredictionBundle,
    StericASOPlanner,
    StericCandidateRecord,
    StericPlannerConfig,
    compute_candidate_headroom,
)


def _softmax(x: np.ndarray) -> np.ndarray:
    shifted = x - float(np.max(x))
    ex = np.exp(shifted)
    return ex / float(np.sum(ex))


def _make_candidate_record(
    idx: int,
    *,
    chrom: str = "chr1",
    gene_id: str | None = None,
    cell_context: str = "HepG2",
    perturbation_id: str | None = None,
    candidate_id: str | None = None,
    p_ctrl: np.ndarray | None = None,
    utility_weights: np.ndarray | None = None,
    observed_rescue: float | None = 0.0,
    with_observed: bool = True,
) -> StericCandidateRecord:
    rng = np.random.default_rng(1000 + idx)
    u = (
        np.array([1.0, 0.25, 0.0], dtype=np.float64)
        if utility_weights is None
        else np.asarray(utility_weights, dtype=np.float64)
    )
    anchor_logits = rng.normal(loc=0.0, scale=0.6, size=3).astype(np.float64)
    ctrl = _softmax(anchor_logits) if p_ctrl is None else np.asarray(p_ctrl, dtype=np.float64)

    delta_eta = rng.normal(loc=0.15 if idx % 2 == 0 else -0.10, scale=0.35, size=3).astype(np.float64)
    gamma_m16 = 0.85
    p_zero_fb = _softmax(anchor_logits + gamma_m16 * delta_eta)
    p_static_comp = _softmax(anchor_logits + gamma_m16 * delta_eta + np.array([0.12, -0.05, -0.07]))
    dyn_shift = np.array([0.35, -0.15, -0.20]) if idx % 2 == 0 else np.array([-0.25, 0.10, 0.15])
    p_dynamic = _softmax(anchor_logits + gamma_m16 * delta_eta + dyn_shift)

    h_up, h_dn = compute_candidate_headroom(u, ctrl)
    raw_rescue = float(np.dot(u, p_dynamic - ctrl)) + float(rng.normal(0.0, 0.02))
    clamped_rescue = float(np.clip(raw_rescue, -h_dn, h_up))

    obs = None if not with_observed else (clamped_rescue if observed_rescue == 0.0 else observed_rescue)
    return StericCandidateRecord(
        candidate_id=candidate_id if candidate_id is not None else f"CAND_{idx:03d}",
        gene_id=gene_id if gene_id is not None else f"ENSG90000000{idx % 8:03d}",
        chrom=chrom,
        perturbation_id=perturbation_id if perturbation_id is not None else f"PERT_{idx % 6}",
        rbp_symbol=f"RBP{idx % 6}",
        cell_context=cell_context,
        utility_weights=u,
        p_ctrl=ctrl,
        p_zero_fb=p_zero_fb,
        p_static_comp=p_static_comp,
        p_dynamic=p_dynamic,
        anchor_logits=anchor_logits,
        delta_eta=delta_eta,
        log_delta=np.array([-1.2, -2.5, -3.1], dtype=np.float64),
        log_synth=np.array([-0.4, -0.8, -1.1], dtype=np.float64),
        domain_retention=np.array([0.95, 0.40, 0.10], dtype=np.float64),
        is_ptc_nmd=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        gamma_m16=gamma_m16,
        kd_log2fc=-1.8,
        ident_weight=0.9,
        is_nmd_exosome=bool(idx % 5 == 0),
        k_iso_degree=4.0 + float(idx % 4),
        k_iso_max=0.65,
        d2_ctrl=1.2 + 0.15 * float(idx % 5),
        safety_penalty=0.05 * float(idx % 3),
        safety_eligible=True,
        observed_rescue=obs,
    )


def _build_clean_train_records(n: int = 30) -> list[StericCandidateRecord]:
    allowed_chroms = ("chr1", "chr2", "chr3", "chr17", "chr19")
    return [
        _make_candidate_record(i, chrom=allowed_chroms[i % len(allowed_chroms)], cell_context="HepG2")
        for i in range(n)
    ]


def _make_reliability_input(
    idx: int,
    *,
    raw_score: float,
    expected_rescue: float = 0.25,
    epistemic_dispersion: float = 0.02,
    headroom_up: float = 0.60,
    d2_ctrl: float = 1.5,
    safety_eligible: bool = True,
) -> CandidateReliabilityInput:
    return CandidateReliabilityInput(
        candidate_id=f"REL_{idx:03d}",
        gene_id=f"ENSG91000000{idx % 12:03d}",
        raw_reliability_score=float(raw_score),
        expected_rescue=float(expected_rescue),
        epistemic_dispersion=float(epistemic_dispersion),
        headroom_up=float(headroom_up),
        d2_ctrl=float(d2_ctrl),
        safety_eligible=safety_eligible,
        pred_residual_norm=float(max(0.05, 0.5 + 0.4 * raw_score)),
        axis_p_kernel_mass=float(max(0.1, 1.0 + 0.3 * raw_score)),
        axis_c_kernel_mass=0.8,
        is_donor_free=False,
        identifiability_weight=0.9,
    )


def _fit_reference_reliability_gate(
    cfg: ReliabilityGateConfig | None = None,
    n_oof: int = 120,
) -> CandidateReliabilityGate:
    scores = np.linspace(-0.8, 1.8, n_oof, dtype=np.float64)
    oof_inputs: list[CandidateReliabilityInput] = []
    oof_hits: list[float] = []
    group_ids: list[str] = []
    for i, sc in enumerate(scores):
        rescue = float(0.05 + 0.20 * max(sc + 0.8, 0.05))
        oof_inputs.append(
            _make_reliability_input(
                i,
                raw_score=float(sc),
                expected_rescue=rescue,
                epistemic_dispersion=0.02,
                headroom_up=0.75,
                d2_ctrl=1.2 + 0.05 * float(i % 6),
                safety_eligible=True,
            )
        )
        oof_hits.append(1.0 if sc >= 0.45 else 0.0)
        group_ids.append(f"G_{i % 10}")

    gate = CandidateReliabilityGate(cfg)
    fitted = gate.fit_reference(oof_inputs, oof_hits, group_ids=group_ids)
    assert fitted is gate
    assert gate.is_fitted is True
    return gate


# ---------------------------------------------------------------------------
# StericASOPlanner contract tests
# ---------------------------------------------------------------------------


def test_planner_constants_and_headroom_bounds() -> None:
    assert PLANNER_ABLATION_REGIMES == (
        "dynamic",
        "static_comp",
        "zero_feedback",
        "feedback_sign_shuffled",
        "random_tiling",
    )
    assert {"chr8", "chr9", "chr18"}.issubset(D037_EXCLUDED_TRAIN_CHROMS)

    u = np.array([1.0, 0.2, 0.0], dtype=np.float64)
    p = np.array([0.3, 0.5, 0.2], dtype=np.float64)
    h_up, h_dn = compute_candidate_headroom(u, p)
    j0 = float(np.dot(u, p))
    assert h_up == pytest.approx(float(np.max(u)) - j0, abs=1e-12)
    assert h_dn == pytest.approx(j0 - float(np.min(u)), abs=1e-12)
    assert h_up >= 0.0
    assert h_dn >= 0.0

    h_up_top, h_dn_top = compute_candidate_headroom(u, np.array([1.0, 0.0, 0.0]))
    assert h_up_top == pytest.approx(0.0, abs=1e-12)
    assert h_dn_top == pytest.approx(1.0, abs=1e-12)

    h_up_flat, h_dn_flat = compute_candidate_headroom(
        np.array([0.4, 0.4, 0.4]),
        np.array([0.2, 0.5, 0.3]),
    )
    assert h_up_flat == pytest.approx(0.0, abs=1e-12)
    assert h_dn_flat == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("blocked_chrom", ["chr8", "chr9", "chr18"])
def test_planner_fit_rejects_d037_confirmation_chroms(blocked_chrom: str) -> None:
    records = _build_clean_train_records(24)
    records[0] = replace(records[0], chrom=blocked_chrom)
    planner = StericASOPlanner(StericPlannerConfig(n_cv_folds=3, seed=7))
    with pytest.raises(ValueError):
        planner.fit(records)


@pytest.mark.parametrize("shortlist_gene", ["ENSG00000009307.16", "ENSG00000009307"])
def test_planner_fit_rejects_m02_shortlist_gene(shortlist_gene: str) -> None:
    records = _build_clean_train_records(24)
    records[3] = replace(records[3], gene_id=shortlist_gene)
    planner = StericASOPlanner(StericPlannerConfig(n_cv_folds=3, seed=7))
    with pytest.raises(ValueError):
        planner.fit(records)


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    [
        ("cell_context", "gse245324_local"),
        ("perturbation_id", "gse245324_local_pert"),
        ("candidate_id", "cand_gse245324_local_01"),
    ],
)
def test_planner_fit_rejects_gse245324_local(field_name: str, field_value: str) -> None:
    records = _build_clean_train_records(24)
    records[2] = replace(records[2], **{field_name: field_value})
    planner = StericASOPlanner(StericPlannerConfig(n_cv_folds=3, seed=7))
    with pytest.raises(ValueError):
        planner.fit(records)


@pytest.mark.parametrize("k562_ctx", ["K562", "k562"])
def test_planner_fit_enforces_zero_percent_k562_treated_guard(k562_ctx: str) -> None:
    records = _build_clean_train_records(24)
    records[1] = replace(records[1], cell_context=k562_ctx)
    planner = StericASOPlanner(StericPlannerConfig(n_cv_folds=3, seed=7))
    with pytest.raises(ValueError):
        planner.fit(records)


def test_planner_fit_rejects_empty_missing_label_or_nonfinite() -> None:
    planner = StericASOPlanner(StericPlannerConfig(n_cv_folds=3, seed=7))
    with pytest.raises(ValueError):
        planner.fit([])

    missing_obs = _build_clean_train_records(18)
    missing_obs[0] = replace(missing_obs[0], observed_rescue=None)
    with pytest.raises(ValueError):
        planner.fit(missing_obs)

    nan_recs = _build_clean_train_records(18)
    bad_dyn = nan_recs[0].p_dynamic.copy()
    bad_dyn[0] = np.nan
    nan_recs[0] = replace(nan_recs[0], p_dynamic=bad_dyn)
    with pytest.raises(ValueError):
        planner.fit(nan_recs)


def test_planner_five_aligned_ablations_and_physical_headroom_clamping() -> None:
    train_records = _build_clean_train_records(30)
    planner = StericASOPlanner(StericPlannerConfig(n_cv_folds=3, seed=42))
    assert planner.is_fitted is False
    planner.fit(train_records)

    assert planner.is_fitted is True
    assert planner.n_train_records == len(train_records)
    assert planner.k562_treated_rows_in_fit == 0
    assert planner.d037_chrom_rows_in_fit == 0

    oof_stats = planner.oof_reference_statistics()
    assert len(oof_stats) == 5
    for arr in oof_stats:
        assert arr.shape == (len(train_records),)
        assert np.all(np.isfinite(arr))

    # Eval set includes unseen K562, chr9 blind eval, and tight simplex-boundary headroom stress cases.
    eval_records = [
        _make_candidate_record(101, chrom="chr9", cell_context="K562", with_observed=False),
        _make_candidate_record(102, chrom="chr2", cell_context="HepG2", with_observed=False),
        _make_candidate_record(
            103,
            chrom="chr19",
            cell_context="K562",
            p_ctrl=np.array([0.99, 0.005, 0.005], dtype=np.float64),
            utility_weights=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            with_observed=False,
        ),
        _make_candidate_record(
            104,
            chrom="chr17",
            cell_context="HepG2",
            p_ctrl=np.array([0.005, 0.99, 0.005], dtype=np.float64),
            utility_weights=np.array([1.0, 0.0, 0.0], dtype=np.float64),
            with_observed=False,
        ),
        _make_candidate_record(105, chrom="chr1", cell_context="K562", with_observed=False),
    ]

    bundle = planner.predict_with_ablations(eval_records, seed=11)
    bundle_repeat = planner.predict_with_ablations(eval_records, seed=11)
    assert isinstance(bundle, PlannerPredictionBundle)

    expected_ids = [r.candidate_id for r in eval_records]
    expected_genes = [r.gene_id for r in eval_records]
    regime_outputs = {
        "dynamic": bundle.dynamic,
        "static_comp": bundle.static_comp,
        "zero_feedback": bundle.zero_feedback,
        "feedback_sign_shuffled": bundle.feedback_sign_shuffled,
        "random_tiling": bundle.random_tiling,
    }

    for regime_name, outputs in regime_outputs.items():
        assert len(outputs) == len(eval_records), regime_name
        assert [o.candidate_id for o in outputs] == expected_ids
        assert [o.gene_id for o in outputs] == expected_genes
        assert outputs == getattr(bundle_repeat, regime_name)

        for rec, out in zip(eval_records, outputs, strict=True):
            h_up, h_dn = compute_candidate_headroom(rec.utility_weights, rec.p_ctrl)
            assert out.headroom_up == pytest.approx(h_up, abs=1e-12)
            assert out.headroom_down == pytest.approx(h_dn, abs=1e-12)
            assert -out.headroom_down - 1e-12 <= out.expected_rescue <= out.headroom_up + 1e-12
            for val in (
                out.score,
                out.expected_rescue,
                out.raw_reliability_score,
                out.epistemic_dispersion,
                out.d2_ctrl,
                out.safety_penalty,
                out.rollout_delta_6h,
                out.rollout_delta_24h,
                out.rollout_delta_72h,
                out.log_proteoform_ratio,
            ):
                assert np.isfinite(val)

    dyn_direct = planner.predict_regime(eval_records, regime="dynamic", seed=11)
    assert dyn_direct == bundle.dynamic

    for arr_bundle, arr_oof in zip(
        (
            bundle.oof_raw_reliability,
            bundle.oof_epistemic_dispersion,
            bundle.oof_headroom_up,
            bundle.oof_d2_ctrl,
            bundle.oof_expected_rescue,
        ),
        oof_stats,
        strict=True,
    ):
        assert np.allclose(arr_bundle, arr_oof, rtol=0.0, atol=1e-12)


# ---------------------------------------------------------------------------
# CandidateReliabilityGate contract tests
# ---------------------------------------------------------------------------


def test_reliability_constants_and_fit_validation() -> None:
    assert D045_PRECISION_TARGET == pytest.approx(0.80, abs=1e-12)
    assert D045_MIN_COVERAGE_FLOOR == pytest.approx(0.25, abs=1e-12)
    assert RELIABILITY_INVARIANCE_TOL == pytest.approx(1e-12, abs=1e-18)

    gate = CandidateReliabilityGate()
    assert gate.is_fitted is False

    one_item = [_make_reliability_input(0, raw_score=0.5)]
    with pytest.raises(ValueError):
        gate.fit_reference(one_item, [1.0])

    two_items = [_make_reliability_input(0, raw_score=0.2), _make_reliability_input(1, raw_score=0.8)]
    with pytest.raises(ValueError):
        gate.fit_reference(two_items, [1.0])

    bad_items = [
        _make_reliability_input(0, raw_score=float("nan")),
        _make_reliability_input(1, raw_score=0.8),
    ]
    with pytest.raises(ValueError):
        gate.fit_reference(bad_items, [0.0, 1.0])


def test_reliability_stage1_hard_abstain_reasons_and_zero_retention_on_ineligible_pools() -> None:
    cfg = ReliabilityGateConfig(
        min_headroom=0.05,
        ood_d2_ceiling=10.0,
        target_coverage=0.25,
        high_conf_precision_target=0.80,
        eb_prior_pool_size=40.0,
        use_stage3_pava_calibration=True,
        seed=17,
    )
    gate = _fit_reference_reliability_gate(cfg)
    assert gate.stage3_head is not None

    probe_pool = [
        _make_reliability_input(0, raw_score=2.5, expected_rescue=0.40, headroom_up=0.01),
        _make_reliability_input(1, raw_score=2.5, expected_rescue=0.40, safety_eligible=False),
        _make_reliability_input(2, raw_score=2.5, expected_rescue=-0.05, epistemic_dispersion=0.01),
        _make_reliability_input(3, raw_score=2.5, expected_rescue=0.01, epistemic_dispersion=5.0),
        _make_reliability_input(4, raw_score=2.5, expected_rescue=0.40, d2_ctrl=25.0),
        _make_reliability_input(5, raw_score=1.7, expected_rescue=0.40, headroom_up=0.70, d2_ctrl=1.0),
    ]
    decisions, summary = gate.decide(probe_pool)

    assert isinstance(summary, ReliabilityGateSummary)
    assert len(decisions) == len(probe_pool)

    d_low_hr, d_unsafe, d_neg_rescue, d_high_disp, d_ood, d_ok = decisions

    assert d_low_hr.stage1_passed is False
    assert d_low_hr.stage1_abstain_reason == "low_headroom"
    assert d_low_hr.delta_j_low <= 0.0
    assert d_low_hr.abstain is True
    assert d_low_hr.high_confidence_d045 is False

    assert d_unsafe.stage1_passed is False
    assert d_unsafe.stage1_abstain_reason == "safety_ineligible"
    assert d_unsafe.delta_j_low <= 0.0
    assert d_unsafe.abstain is True

    assert d_neg_rescue.stage1_passed is False
    assert d_neg_rescue.stage1_abstain_reason == "nonpositive_phys_lcb"
    assert d_neg_rescue.phys_delta_j_low <= 0.0
    assert d_neg_rescue.delta_j_low <= 0.0
    assert d_neg_rescue.abstain is True

    assert d_high_disp.stage1_passed is False
    assert d_high_disp.stage1_abstain_reason == "nonpositive_phys_lcb"
    assert d_high_disp.phys_delta_j_low <= 0.0
    assert d_high_disp.delta_j_low <= 0.0
    assert d_high_disp.abstain is True

    assert d_ood.stage1_passed is False
    assert d_ood.stage1_abstain_reason == "ood_ceiling"
    assert d_ood.delta_j_low <= 0.0
    assert d_ood.abstain is True

    assert d_ok.stage1_passed is True
    assert d_ok.stage1_abstain_reason == "ok"
    assert d_ok.phys_delta_j_low > 0.0

    for d in decisions:
        assert isinstance(d, CandidateReliabilityDecision)
        assert (d.delta_j_low <= 0.0) == d.abstain
        if not d.stage1_passed:
            assert d.abstain is True
            assert d.delta_j_low <= 0.0
    assert summary.hard_abstain_ok is True

    # All-unsafe pool must retain 0 candidates identically.
    all_unsafe = [
        _make_reliability_input(i, raw_score=5.0, expected_rescue=0.5, headroom_up=0.9, safety_eligible=False)
        for i in range(60)
    ]
    unsafe_decs, unsafe_sum = gate.decide(all_unsafe)
    assert unsafe_sum.n_stage1_passed == 0
    assert unsafe_sum.n_retained == 0
    assert unsafe_sum.n_high_confidence_d045 == 0
    assert unsafe_sum.coverage == 0.0
    assert unsafe_sum.hard_abstain_ok is True
    assert unsafe_sum.zero_retention_on_all_ineligible is True
    assert all(d.abstain and d.delta_j_low <= 0.0 for d in unsafe_decs)

    # All-OOD pool must retain 0 candidates identically.
    all_ood = [
        _make_reliability_input(i, raw_score=5.0, expected_rescue=0.5, headroom_up=0.9, d2_ctrl=40.0)
        for i in range(60)
    ]
    ood_decs, ood_sum = gate.decide(all_ood)
    assert ood_sum.n_stage1_passed == 0
    assert ood_sum.n_retained == 0
    assert ood_sum.coverage == 0.0
    assert ood_sum.hard_abstain_ok is True
    assert ood_sum.zero_retention_on_all_ineligible is True
    assert all(d.abstain and d.delta_j_low <= 0.0 for d in ood_decs)


def test_reliability_stage2_permutation_invariance_and_decision_equivalence() -> None:
    cfg = ReliabilityGateConfig(
        min_headroom=0.05,
        ood_d2_ceiling=10.0,
        target_coverage=0.25,
        high_conf_precision_target=0.80,
        eb_prior_pool_size=40.0,
        seed=23,
    )
    gate = _fit_reference_reliability_gate(cfg)

    rng = np.random.default_rng(77)
    pool: list[CandidateReliabilityInput] = []
    for i in range(80):
        sc = float(rng.normal(loc=-1.0, scale=0.7))
        pool.append(
            _make_reliability_input(
                i,
                raw_score=sc,
                expected_rescue=0.20 if i % 7 != 0 else -0.05,
                epistemic_dispersion=0.03,
                headroom_up=0.65 if i % 11 != 0 else 0.01,
                d2_ctrl=1.5 if i % 13 != 0 else 20.0,
                safety_eligible=(i % 9 != 0),
            )
        )

    perm_diff = audit_reliability_permutation_invariance(gate, pool, seed=99)
    assert np.isfinite(perm_diff)
    assert perm_diff < RELIABILITY_INVARIANCE_TOL

    dec_orig, sum_orig = gate.decide(pool)
    perm_idx = rng.permutation(len(pool)).tolist()
    dec_perm, sum_perm = gate.decide([pool[j] for j in perm_idx])

    by_id_orig = {d.candidate_id: d for d in dec_orig}
    by_id_perm = {d.candidate_id: d for d in dec_perm}
    assert set(by_id_orig) == set(by_id_perm)

    for cid, d1 in by_id_orig.items():
        d2 = by_id_perm[cid]
        assert d1.stage1_passed == d2.stage1_passed
        assert d1.stage1_abstain_reason == d2.stage1_abstain_reason
        assert d1.abstain == d2.abstain
        assert d1.high_confidence_d045 == d2.high_confidence_d045
        assert (d1.delta_j_low <= 0.0) == d1.abstain
        assert abs(d1.delta_j_low - d2.delta_j_low) < RELIABILITY_INVARIANCE_TOL
        assert abs(d1.aligned_reliability - d2.aligned_reliability) < RELIABILITY_INVARIANCE_TOL
        assert abs(d1.calibrated_probability - d2.calibrated_probability) < RELIABILITY_INVARIANCE_TOL
        assert abs(d1.phys_delta_j_low - d2.phys_delta_j_low) < RELIABILITY_INVARIANCE_TOL

    assert sum_orig.n_retained == sum_perm.n_retained
    assert sum_orig.n_stage1_passed == sum_perm.n_stage1_passed
    assert sum_orig.hard_abstain_ok is True


def test_reliability_stage2_large_pool_shift_recovery_vs_small_negative_restraint() -> None:
    cfg = ReliabilityGateConfig(
        min_headroom=0.05,
        ood_d2_ceiling=10.0,
        target_coverage=0.25,
        high_conf_precision_target=0.80,
        eb_prior_pool_size=40.0,
        seed=31,
    )
    gate = _fit_reference_reliability_gate(cfg)

    # Large label-free covariate-shifted target pool (mimicking K562 shift: -3.0 shift, 0.5x scale).
    shifted_scores = np.linspace(-3.4, -2.1, 200, dtype=np.float64)
    shifted_pool = [
        _make_reliability_input(
            i,
            raw_score=float(sc),
            expected_rescue=0.22 + 0.15 * float((sc - shifted_scores[0]) / (shifted_scores[-1] - shifted_scores[0])),
            epistemic_dispersion=0.02,
            headroom_up=0.70,
            d2_ctrl=1.4 + 0.04 * float(i % 5),
            safety_eligible=True,
        )
        for i, sc in enumerate(shifted_scores)
    ]
    shifted_decs, shifted_sum = gate.decide(shifted_pool)

    assert shifted_sum.n_stage1_passed == 200
    assert shifted_sum.eb_shrinkage_weight == pytest.approx(200.0 / (200.0 + 40.0), abs=1e-9)
    assert shifted_sum.coverage >= D045_MIN_COVERAGE_FLOOR
    assert shifted_sum.hard_abstain_ok is True
    assert all((d.delta_j_low <= 0.0) == d.abstain for d in shifted_decs)

    # Small weak pool must shrink toward reference OOF and NOT force spurious retentions.
    tiny_weak_pool = [
        _make_reliability_input(
            i,
            raw_score=-4.2 + 0.05 * i,
            expected_rescue=0.05,
            epistemic_dispersion=0.001,
            headroom_up=0.50,
            d2_ctrl=1.5,
            safety_eligible=True,
        )
        for i in range(4)
    ]
    tiny_decs, tiny_sum = gate.decide(tiny_weak_pool)
    assert tiny_sum.eb_shrinkage_weight == pytest.approx(4.0 / (4.0 + 40.0), abs=1e-9)
    assert tiny_sum.n_retained == 0
    assert tiny_sum.coverage == 0.0
    assert tiny_sum.hard_abstain_ok is True
    assert all(d.abstain and d.delta_j_low <= 0.0 for d in tiny_decs)

    # Negative-rescue pool must retain 0 candidates identically.
    negative_pool = [
        _make_reliability_input(i, raw_score=1.5, expected_rescue=-0.12, headroom_up=0.6, safety_eligible=True)
        for i in range(25)
    ]
    neg_decs, neg_sum = gate.decide(negative_pool)
    assert neg_sum.n_stage1_passed == 0
    assert neg_sum.n_retained == 0
    assert neg_sum.coverage == 0.0
    assert all(d.abstain for d in neg_decs)


def test_evaluate_reliability_gate_reports_operating_point_and_d045_tier() -> None:
    cfg = ReliabilityGateConfig(
        min_headroom=0.05,
        ood_d2_ceiling=10.0,
        target_coverage=0.25,
        high_conf_precision_target=0.80,
        eb_prior_pool_size=40.0,
        seed=41,
    )
    gate = _fit_reference_reliability_gate(cfg)

    n_eval = 100
    eval_scores = np.linspace(-0.9, 1.9, n_eval, dtype=np.float64)
    eval_pool = [
        _make_reliability_input(
            i,
            raw_score=float(sc),
            expected_rescue=0.10 + 0.25 * max(float(sc + 0.9), 0.05),
            epistemic_dispersion=0.02,
            headroom_up=0.75,
            d2_ctrl=1.2,
            safety_eligible=True,
        )
        for i, sc in enumerate(eval_scores)
    ]
    observed_rescues = [float(0.05 + 0.30 * (i / (n_eval - 1))) for i in range(n_eval)]
    hit_labels = [bool(sc >= 0.60) for sc in eval_scores]

    decisions, summary = gate.decide(eval_pool)
    perm_diff = audit_reliability_permutation_invariance(gate, eval_pool, seed=41)
    metrics = evaluate_reliability_gate(
        "synthetic_eval",
        decisions,
        observed_rescues,
        hit_labels,
        summary=summary,
        permutation_max_abs_diff=perm_diff,
    )

    assert isinstance(metrics, ReliabilityEvalMetrics)
    assert metrics.split_name == "synthetic_eval"
    assert metrics.n_total == n_eval
    assert metrics.n_retained == summary.n_retained
    assert metrics.n_retained > 0
    assert metrics.coverage == pytest.approx(summary.coverage, abs=1e-12)
    assert metrics.coverage >= D045_MIN_COVERAGE_FLOOR
    assert metrics.base_hit_rate == pytest.approx(sum(hit_labels) / n_eval, abs=1e-12)
    assert metrics.precision_lift_vs_base == pytest.approx(
        metrics.retained_hit_precision - metrics.base_hit_rate,
        abs=1e-12,
    )
    assert metrics.precision_lift_vs_base > 0.0
    assert metrics.retained_mean_rescue > metrics.abstained_mean_rescue
    assert metrics.high_conf_n_retained == summary.n_high_confidence_d045
    assert metrics.high_conf_coverage == pytest.approx(summary.high_confidence_coverage, abs=1e-12)
    assert metrics.high_conf_coverage <= metrics.coverage + 1e-12
    assert 0.0 <= metrics.high_conf_precision <= 1.0
    if metrics.high_conf_n_retained > 0:
        assert metrics.high_conf_precision >= metrics.base_hit_rate
    assert metrics.hard_abstain_ok is True
    assert metrics.permutation_max_abs_diff < RELIABILITY_INVARIANCE_TOL


def test_reliability_empty_pool_and_zero_denominator_boundaries() -> None:
    cfg = ReliabilityGateConfig(
        min_headroom=0.05,
        ood_d2_ceiling=10.0,
        target_coverage=0.25,
        high_conf_precision_target=0.80,
        eb_prior_pool_size=40.0,
        seed=53,
    )
    gate = _fit_reference_reliability_gate(cfg)

    # Empty pool must return zero decisions and finite zero-denominator summary without raising.
    empty_decs, empty_sum = gate.decide([])
    assert empty_decs == ()
    assert empty_sum.n_total == 0
    assert empty_sum.n_stage1_passed == 0
    assert empty_sum.n_retained == 0
    assert empty_sum.n_high_confidence_d045 == 0
    assert empty_sum.coverage == 0.0
    assert empty_sum.high_confidence_coverage == 0.0
    assert empty_sum.eb_shrinkage_weight == 0.0
    assert empty_sum.hard_abstain_ok is True
    assert empty_sum.zero_retention_on_all_ineligible is True
    assert np.isfinite(empty_sum.ref_median)
    assert np.isfinite(empty_sum.ref_mad)
    assert np.isfinite(empty_sum.target_aligned_median)
    assert np.isfinite(empty_sum.target_aligned_mad)

    # Boundary 1: 0 retained candidates (all abstained) -> finite metrics, no ZeroDivisionError.
    zero_ret_decs = tuple(
        CandidateReliabilityDecision(
            candidate_id=f"Z_{i}",
            gene_id=f"G_{i}",
            stage1_passed=False,
            stage1_abstain_reason="safety_ineligible",
            phys_delta_j_low=-0.1,
            aligned_reliability=-1.0,
            calibrated_probability=0.0,
            delta_j_low=-0.1,
            abstain=True,
            high_confidence_d045=False,
        )
        for i in range(6)
    )
    m_zero = evaluate_reliability_gate(
        "zero_retained",
        zero_ret_decs,
        [0.05] * 6,
        [False, True, False, False, True, False],
    )
    assert m_zero.n_total == 6
    assert m_zero.n_retained == 0
    assert m_zero.coverage == 0.0
    assert m_zero.high_conf_n_retained == 0
    assert m_zero.high_conf_coverage == 0.0
    assert m_zero.hard_abstain_ok is True
    for val in (
        m_zero.base_hit_rate,
        m_zero.retained_hit_precision,
        m_zero.precision_lift_vs_base,
        m_zero.high_conf_precision,
        m_zero.retained_mean_rescue,
        m_zero.abstained_mean_rescue,
    ):
        assert np.isfinite(val)

    # Boundary 2: all retained candidates (0 abstained) -> finite abstained_mean_rescue.
    all_ret_decs = tuple(
        CandidateReliabilityDecision(
            candidate_id=f"A_{i}",
            gene_id=f"G_{i}",
            stage1_passed=True,
            stage1_abstain_reason="ok",
            phys_delta_j_low=0.25,
            aligned_reliability=1.5,
            calibrated_probability=0.90,
            delta_j_low=0.25,
            abstain=False,
            high_confidence_d045=True,
        )
        for i in range(6)
    )
    m_all = evaluate_reliability_gate(
        "all_retained",
        all_ret_decs,
        [0.30] * 6,
        [True, True, True, True, False, True],
    )
    assert m_all.n_retained == 6
    assert m_all.coverage == pytest.approx(1.0, abs=1e-12)
    assert m_all.high_conf_n_retained == 6
    assert m_all.high_conf_coverage == pytest.approx(1.0, abs=1e-12)
    assert m_all.hard_abstain_ok is True
    assert np.isfinite(m_all.abstained_mean_rescue)
    assert np.isfinite(m_all.retained_mean_rescue)

    # Boundary 3: positive operating-point retentions but 0 high-confidence D045 retentions.
    no_hc_decs = tuple(
        CandidateReliabilityDecision(
            candidate_id=f"N_{i}",
            gene_id=f"G_{i}",
            stage1_passed=True,
            stage1_abstain_reason="ok",
            phys_delta_j_low=0.15 if i < 3 else 0.05,
            aligned_reliability=0.6 if i < 3 else -0.5,
            calibrated_probability=0.65 if i < 3 else 0.25,
            delta_j_low=0.10 if i < 3 else -0.05,
            abstain=(i >= 3),
            high_confidence_d045=False,
        )
        for i in range(6)
    )
    m_no_hc = evaluate_reliability_gate(
        "zero_high_conf",
        no_hc_decs,
        [0.25, 0.22, 0.20, 0.02, 0.01, -0.01],
        [True, True, False, False, False, False],
    )
    assert m_no_hc.n_retained == 3
    assert m_no_hc.coverage == pytest.approx(0.5, abs=1e-12)
    assert m_no_hc.high_conf_n_retained == 0
    assert m_no_hc.high_conf_coverage == 0.0
    assert m_no_hc.hard_abstain_ok is True
    assert np.isfinite(m_no_hc.high_conf_precision)
