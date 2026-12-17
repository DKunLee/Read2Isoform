"""Blind unit tests for `read2iso.stage5.membrane_topology` (`M18B-T2`).

Authored strictly from the frozen `src/read2iso/stage5/{__init__,membrane_topology}.pyi`
public contracts and `docs/milestones/M18B-stage5b-secondary.md`.
"""

from __future__ import annotations

import itertools
import math
import random

import pytest

import read2iso.stage5 as stage5_pkg
from read2iso.stage5.membrane_topology import (
    DEFAULT_DECOY_SINK_BETA,
    STAGE5B_COMPARATOR_NAMES,
    TOPOLOGY_INVARIANCE_TOL,
    AbstentionAccounting,
    BaselineScoreBundle,
    EpitopeInterval,
    GeneSurfaceSwitchPrediction,
    IsoformSurfaceScore,
    IsoformTopologySpec,
    TopologyPermutationAudit,
    TransmembraneSpan,
    audit_topology_permutation_invariance,
    compute_decoy_discounted_availability,
    compute_epitope_ec_fraction,
    compute_phi_orient,
    predict_gene_surface_switch,
    resolve_n_terminal_polarity,
    score_isoform_topology,
    summarize_abstention_accounting,
)

# ---------------------------------------------------------------------------
# Reusable structural fixtures (synthetic, non-oracle topology specifications)
# ---------------------------------------------------------------------------


def _make_type_i_spec(
    *,
    isoform_id: str = "ISO_TYPE_I",
    gene_symbol: str = "SYN_CART1",
    protein_length: int = 400,
    tm_spans: tuple[TransmembraneSpan, ...] = (TransmembraneSpan(250, 272),),
    er_retention_risk: float = 0.0,
    canonical_ec_length: int | None = 229,
    retained_epitope_fraction: float | None = None,
    stage3_unoriented_tm_score: float | None = 1.0,
) -> IsoformTopologySpec:
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=gene_symbol,
        protein_length=protein_length,
        has_signal_peptide=True,
        signal_peptide_end_1based=20,
        is_type_ii_signal_anchor=False,
        n_terminal_side="extracellular",
        tm_spans=tm_spans,
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=er_retention_risk,
        canonical_ec_length=canonical_ec_length,
        retained_epitope_fraction=retained_epitope_fraction,
        decoy_binding_fraction=None,
        stage3_unoriented_tm_score=stage3_unoriented_tm_score,
    )


def _make_type_ii_tfrc_like_spec(
    *,
    isoform_id: str = "ISO_TYPE_II_SA",
    gene_symbol: str = "SYN_TFRC_LIKE",
    protein_length: int = 760,
    tm_spans: tuple[TransmembraneSpan, ...] = (TransmembraneSpan(68, 88),),
    er_retention_risk: float = 0.0,
) -> IsoformTopologySpec:
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=gene_symbol,
        protein_length=protein_length,
        has_signal_peptide=False,
        signal_peptide_end_1based=0,
        is_type_ii_signal_anchor=True,
        n_terminal_side="intracellular",
        tm_spans=tm_spans,
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=er_retention_risk,
        canonical_ec_length=672,
        retained_epitope_fraction=None,
        decoy_binding_fraction=None,
        stage3_unoriented_tm_score=1.0,
    )


def _make_soluble_decoy_spec(
    *,
    isoform_id: str = "ISO_SOLUBLE_DECOY",
    gene_symbol: str = "SYN_CART1",
    protein_length: int = 240,
    decoy_binding_fraction: float | None = 1.0,
    er_retention_risk: float = 0.0,
) -> IsoformTopologySpec:
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=gene_symbol,
        protein_length=protein_length,
        has_signal_peptide=True,
        signal_peptide_end_1based=20,
        is_type_ii_signal_anchor=False,
        n_terminal_side="extracellular",
        tm_spans=(),
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=er_retention_risk,
        canonical_ec_length=220,
        retained_epitope_fraction=None,
        decoy_binding_fraction=decoy_binding_fraction,
        stage3_unoriented_tm_score=0.0,
    )


def _make_intracellular_unanchored_spec(
    *,
    isoform_id: str = "ISO_IC_UNANCHORED",
    gene_symbol: str = "SYN_CART1",
    protein_length: int = 200,
) -> IsoformTopologySpec:
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=gene_symbol,
        protein_length=protein_length,
        has_signal_peptide=False,
        signal_peptide_end_1based=0,
        is_type_ii_signal_anchor=False,
        n_terminal_side="intracellular",
        tm_spans=(),
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=0.0,
        canonical_ec_length=220,
        retained_epitope_fraction=None,
        decoy_binding_fraction=0.0,
        stage3_unoriented_tm_score=0.0,
    )


def _make_gpi_anchored_spec(
    *,
    isoform_id: str = "ISO_GPC3_GPI",
    gene_symbol: str = "GPC3",
) -> IsoformTopologySpec:
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=gene_symbol,
        protein_length=580,
        has_signal_peptide=True,
        signal_peptide_end_1based=24,
        is_type_ii_signal_anchor=False,
        n_terminal_side="extracellular",
        tm_spans=(),
        has_gpi_anchor=True,
        topology_known=True,
        er_retention_risk=0.0,
        canonical_ec_length=530,
        retained_epitope_fraction=None,
        decoy_binding_fraction=None,
        stage3_unoriented_tm_score=0.5,
    )


def _make_unknown_topology_spec(
    *,
    isoform_id: str = "ISO_UNKNOWN",
    gene_symbol: str = "SYN_UNK",
) -> IsoformTopologySpec:
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=gene_symbol,
        protein_length=320,
        has_signal_peptide=False,
        signal_peptide_end_1based=0,
        is_type_ii_signal_anchor=False,
        n_terminal_side="unknown",
        tm_spans=(),
        has_gpi_anchor=False,
        topology_known=False,
        er_retention_risk=0.0,
        canonical_ec_length=None,
        retained_epitope_fraction=None,
        decoy_binding_fraction=None,
        stage3_unoriented_tm_score=None,
    )


# ---------------------------------------------------------------------------
# 1. Public Constants & Stage 5 Package Re-Exports
# ---------------------------------------------------------------------------


def test_constants_and_package_reexports() -> None:
    assert 0.0 < TOPOLOGY_INVARIANCE_TOL <= 1e-12
    assert DEFAULT_DECOY_SINK_BETA > 0.0
    assert set(STAGE5B_COMPARATOR_NAMES) == {
        "oriented",
        "gene_expr_only",
        "unoriented_stage3",
        "shuffled_topology",
    }

    expected_exports = (
        "TOPOLOGY_INVARIANCE_TOL",
        "DEFAULT_DECOY_SINK_BETA",
        "STAGE5B_COMPARATOR_NAMES",
        "TransmembraneSpan",
        "EpitopeInterval",
        "IsoformTopologySpec",
        "IsoformSurfaceScore",
        "BaselineScoreBundle",
        "GeneSurfaceSwitchPrediction",
        "AbstentionAccounting",
        "TopologyPermutationAudit",
        "resolve_n_terminal_polarity",
        "compute_phi_orient",
        "compute_epitope_ec_fraction",
        "compute_decoy_discounted_availability",
        "score_isoform_topology",
        "predict_gene_surface_switch",
        "summarize_abstention_accounting",
        "audit_topology_permutation_invariance",
    )
    for name in expected_exports:
        assert hasattr(stage5_pkg, name), f"Missing stage5 re-export: {name}"


# ---------------------------------------------------------------------------
# 2. TM-Parity Orientation (`compute_phi_orient` & `resolve_n_terminal_polarity`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sigma_0", "n_tm_before", "expected"),
    [
        (1, 0, 1),
        (1, 1, -1),
        (1, 2, 1),
        (1, 3, -1),
        (1, 4, 1),
        (-1, 0, -1),
        (-1, 1, 1),
        (-1, 2, -1),
        (-1, 3, 1),
        (-1, 4, -1),
    ],
)
def test_compute_phi_orient_exact_parity(sigma_0: int, n_tm_before: int, expected: int) -> None:
    val = compute_phi_orient(sigma_0, n_tm_before)
    assert val == expected
    assert val in (-1, 1)


def test_compute_phi_orient_odd_flips_and_even_preserves_polarity() -> None:
    for sigma_0 in (-1, 1):
        for n in range(12):
            base = compute_phi_orient(sigma_0, n)
            assert base in (-1, 1)
            # Odd TM insertion/deletion inverts EC <-> IC polarity.
            assert compute_phi_orient(sigma_0, n + 1) == -base
            assert compute_phi_orient(sigma_0, n + 3) == -base
            # Even TM insertion/deletion preserves polarity.
            assert compute_phi_orient(sigma_0, n + 2) == base
            assert compute_phi_orient(sigma_0, n + 4) == base


@pytest.mark.parametrize("bad_sigma", [0, 2, -2, 10])
def test_compute_phi_orient_invalid_sigma_raises(bad_sigma: int) -> None:
    with pytest.raises(ValueError):
        compute_phi_orient(bad_sigma, 0)


@pytest.mark.parametrize("bad_n_tm", [-1, -2, -10])
def test_compute_phi_orient_negative_n_tm_raises(bad_n_tm: int) -> None:
    with pytest.raises(ValueError):
        compute_phi_orient(1, bad_n_tm)
    with pytest.raises(ValueError):
        compute_phi_orient(-1, bad_n_tm)


def test_resolve_n_terminal_polarity_types_and_abstentions() -> None:
    type_i = _make_type_i_spec()
    type_ii = _make_type_ii_tfrc_like_spec()
    multipass_n_out = _make_type_i_spec(
        isoform_id="MP_OUT",
        tm_spans=(TransmembraneSpan(80, 100), TransmembraneSpan(180, 200)),
    )
    multipass_n_in = IsoformTopologySpec(
        isoform_id="MP_IN",
        gene_symbol="SYN_MP",
        protein_length=400,
        has_signal_peptide=False,
        signal_peptide_end_1based=0,
        is_type_ii_signal_anchor=False,
        n_terminal_side="intracellular",
        tm_spans=(TransmembraneSpan(80, 100), TransmembraneSpan(180, 200)),
        has_gpi_anchor=False,
        topology_known=True,
    )

    assert resolve_n_terminal_polarity(type_i) == 1
    assert resolve_n_terminal_polarity(type_ii) == -1
    assert resolve_n_terminal_polarity(multipass_n_out) == 1
    assert resolve_n_terminal_polarity(multipass_n_in) == -1
    assert resolve_n_terminal_polarity(_make_gpi_anchored_spec()) is None
    assert resolve_n_terminal_polarity(_make_unknown_topology_spec()) is None


def test_epitope_ec_fraction_tm_parity_flip_and_type_ii() -> None:
    # Type I: N-terminal epitope is EC (1.0), C-terminal tail is IC (0.0).
    type_i = _make_type_i_spec()
    assert compute_epitope_ec_fraction(type_i, EpitopeInterval(50, 150, "N_EC")) == pytest.approx(1.0)
    assert compute_epitope_ec_fraction(type_i, EpitopeInterval(300, 380, "C_IC")) == pytest.approx(0.0)
    partial = compute_epitope_ec_fraction(type_i, EpitopeInterval(200, 300, "SPAN_TM"))
    assert 0.0 < partial < 1.0

    # Type II signal-anchor (TFRC-like): N-terminal tail is IC (0.0), C-terminal ectodomain is EC (1.0).
    type_ii = _make_type_ii_tfrc_like_spec()
    assert compute_epitope_ec_fraction(type_ii, EpitopeInterval(10, 50, "N_IC")) == pytest.approx(0.0)
    assert compute_epitope_ec_fraction(type_ii, EpitopeInterval(200, 500, "C_EC")) == pytest.approx(1.0)

    # Multi-pass odd vs even TM deletion around a C-terminal epitope [340, 390].
    c_epitope = EpitopeInterval(340, 390, "C_LOOP")
    mp_4tm = _make_type_i_spec(
        isoform_id="MP_4TM",
        protein_length=420,
        tm_spans=(
            TransmembraneSpan(50, 70),
            TransmembraneSpan(120, 140),
            TransmembraneSpan(190, 210),
            TransmembraneSpan(260, 280),
        ),
    )
    mp_3tm_odd_del = _make_type_i_spec(
        isoform_id="MP_3TM",
        protein_length=420,
        tm_spans=(
            TransmembraneSpan(50, 70),
            TransmembraneSpan(120, 140),
            TransmembraneSpan(260, 280),
        ),
    )
    mp_2tm_even_del = _make_type_i_spec(
        isoform_id="MP_2TM",
        protein_length=420,
        tm_spans=(
            TransmembraneSpan(50, 70),
            TransmembraneSpan(260, 280),
        ),
    )
    assert compute_epitope_ec_fraction(mp_4tm, c_epitope) == pytest.approx(1.0)
    assert compute_epitope_ec_fraction(mp_3tm_odd_del, c_epitope) == pytest.approx(0.0)
    assert compute_epitope_ec_fraction(mp_2tm_even_del, c_epitope) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Decoy-Discounted Availability (`compute_decoy_discounted_availability`)
# ---------------------------------------------------------------------------


def test_decoy_discounted_availability_formula_bounds_and_monotonicity() -> None:
    # Exact formula check.
    assert compute_decoy_discounted_availability(0.6, 0.4, beta=2.5) == pytest.approx(0.3, abs=1e-12)
    assert compute_decoy_discounted_availability(0.8, 0.0, beta=5.0) == pytest.approx(0.8, abs=1e-12)
    assert compute_decoy_discounted_availability(0.8, 0.2, beta=0.0) == pytest.approx(0.8, abs=1e-12)
    assert compute_decoy_discounted_availability(0.0, 0.9, beta=3.0) == pytest.approx(0.0, abs=1e-12)

    # Monotonic non-increase in d_sol at fixed e_surf > 0, beta > 0.
    d_values = [0.0, 0.1, 0.25, 0.5, 0.8]
    a_by_d = [compute_decoy_discounted_availability(0.5, d, beta=2.0) for d in d_values]
    for a_val in a_by_d:
        assert 0.0 <= a_val <= 0.5 <= 1.0
    for earlier, later in zip(a_by_d[:-1], a_by_d[1:], strict=True):
        assert earlier > later

    # Monotonic non-increase in beta at fixed e_surf > 0, d_sol > 0.
    betas = [0.0, 0.5, 1.0, 2.0, 5.0, 10.0]
    a_by_beta = [compute_decoy_discounted_availability(0.6, 0.3, beta=b) for b in betas]
    for earlier, later in zip(a_by_beta[:-1], a_by_beta[1:], strict=True):
        assert earlier > later


@pytest.mark.parametrize(
    ("e_surf", "d_sol", "beta"),
    [
        (-0.01, 0.2, 1.0),
        (1.01, 0.0, 1.0),
        (0.5, -0.05, 1.0),
        (0.5, 1.05, 1.0),
        (0.5, 0.2, -0.1),
    ],
)
def test_decoy_discounted_availability_domain_validation(e_surf: float, d_sol: float, beta: float) -> None:
    with pytest.raises(ValueError):
        compute_decoy_discounted_availability(e_surf, d_sol, beta=beta)


# ---------------------------------------------------------------------------
# 4. Isoform Scoring (`score_isoform_topology`)
# ---------------------------------------------------------------------------


def test_score_isoform_type_i_surface_and_er_retention() -> None:
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")
    canonical = _make_type_i_spec(er_retention_risk=0.0)
    misfolded = _make_type_i_spec(isoform_id="ISO_ER_RETAINED", er_retention_risk=0.65)
    fully_retained = _make_type_i_spec(isoform_id="ISO_ER_FULL", er_retention_risk=1.0)

    s_canon = score_isoform_topology(canonical, target_epitope=epitope)
    assert isinstance(s_canon, IsoformSurfaceScore)
    assert s_canon.abstained is False
    assert s_canon.abstain_reason is None
    assert s_canon.topology_class == "type_i_single_pass"
    assert s_canon.sigma_0 == 1
    assert s_canon.n_tm_helices == 1
    assert s_canon.is_membrane_anchored is True
    assert s_canon.q_fold == pytest.approx(1.0, abs=1e-12)
    assert s_canon.f_ec == pytest.approx(1.0, abs=1e-12)
    assert s_canon.e_surf == pytest.approx(1.0, abs=1e-12)
    assert s_canon.d_sol == pytest.approx(0.0, abs=1e-12)
    assert s_canon.r_hidden == pytest.approx(0.0, abs=1e-12)
    assert s_canon.e_surf * s_canon.d_sol == 0.0
    assert math.isclose(s_canon.e_surf + s_canon.d_sol + s_canon.r_hidden, 1.0, abs_tol=1e-12)

    s_mis = score_isoform_topology(misfolded, target_epitope=epitope)
    assert s_mis.abstained is False
    assert s_mis.q_fold == pytest.approx(0.35, abs=1e-12)
    assert s_mis.e_surf == pytest.approx(0.35, abs=1e-12)
    assert s_mis.e_surf < s_canon.e_surf
    assert s_mis.d_sol == pytest.approx(0.0, abs=1e-12)
    assert s_mis.r_hidden == pytest.approx(0.65, abs=1e-12)
    assert s_mis.e_surf * s_mis.d_sol == 0.0
    assert math.isclose(s_mis.e_surf + s_mis.d_sol + s_mis.r_hidden, 1.0, abs_tol=1e-12)

    s_full = score_isoform_topology(fully_retained, target_epitope=epitope)
    assert s_full.e_surf == pytest.approx(0.0, abs=1e-12)
    assert s_full.d_sol == pytest.approx(0.0, abs=1e-12)
    assert s_full.r_hidden == pytest.approx(1.0, abs=1e-12)


def test_score_isoform_type_ii_signal_anchor_tfrc_like() -> None:
    tfrc = _make_type_ii_tfrc_like_spec()
    ec_score = score_isoform_topology(tfrc, target_epitope=EpitopeInterval(200, 500, "TFRC_EC"))
    ic_score = score_isoform_topology(tfrc, target_epitope=EpitopeInterval(10, 50, "TFRC_IC"))

    assert ec_score.abstained is False
    assert ec_score.topology_class == "type_ii_signal_anchor"
    assert ec_score.sigma_0 == -1
    assert ec_score.is_membrane_anchored is True
    assert ec_score.e_surf == pytest.approx(1.0, abs=1e-12)
    assert ec_score.d_sol == pytest.approx(0.0, abs=1e-12)
    assert ec_score.r_hidden == pytest.approx(0.0, abs=1e-12)

    assert ic_score.abstained is False
    assert ic_score.topology_class == "type_ii_signal_anchor"
    assert ic_score.sigma_0 == -1
    assert ic_score.e_surf == pytest.approx(0.0, abs=1e-12)
    assert ic_score.d_sol == pytest.approx(0.0, abs=1e-12)
    assert ic_score.r_hidden == pytest.approx(1.0, abs=1e-12)


def test_score_isoform_soluble_decoy_and_intracellular_disjointness() -> None:
    decoy = _make_soluble_decoy_spec(decoy_binding_fraction=0.8)
    s_decoy = score_isoform_topology(decoy)

    assert s_decoy.abstained is False
    assert s_decoy.abstain_reason is None
    assert s_decoy.topology_class == "soluble_secreted"
    assert s_decoy.n_tm_helices == 0
    assert s_decoy.is_membrane_anchored is False
    assert s_decoy.e_surf == 0.0
    assert s_decoy.d_sol is not None and s_decoy.d_sol > 0.0
    assert s_decoy.d_sol == pytest.approx(0.8, abs=1e-12)
    assert s_decoy.e_surf * s_decoy.d_sol == 0.0
    assert s_decoy.r_hidden == pytest.approx(0.2, abs=1e-12)
    assert math.isclose(s_decoy.e_surf + s_decoy.d_sol + s_decoy.r_hidden, 1.0, abs_tol=1e-12)

    ic = _make_intracellular_unanchored_spec()
    s_ic = score_isoform_topology(ic)
    assert s_ic.abstained is False
    assert s_ic.topology_class == "intracellular_unanchored"
    assert s_ic.is_membrane_anchored is False
    assert s_ic.e_surf == 0.0
    assert s_ic.d_sol == 0.0
    assert s_ic.r_hidden == pytest.approx(1.0, abs=1e-12)
    assert s_ic.e_surf * s_ic.d_sol == 0.0


def test_score_isoform_explicit_abstention_never_zero_fills() -> None:
    gpi_score = score_isoform_topology(_make_gpi_anchored_spec())
    assert gpi_score.abstained is True
    assert gpi_score.abstain_reason == "GPI_ANCHOR_UNMODELED"
    assert gpi_score.topology_class == "gpi_anchored"
    assert gpi_score.e_surf is None
    assert gpi_score.d_sol is None
    assert gpi_score.r_hidden is None
    assert gpi_score.f_ec is None
    assert gpi_score.q_fold is None

    unk_score = score_isoform_topology(_make_unknown_topology_spec())
    assert unk_score.abstained is True
    assert unk_score.abstain_reason == "UNKNOWN_TOPOLOGY"
    assert unk_score.topology_class == "unknown"
    assert unk_score.e_surf is None
    assert unk_score.d_sol is None
    assert unk_score.r_hidden is None
    assert unk_score.f_ec is None
    assert unk_score.q_fold is None


@pytest.mark.parametrize("bad_er_risk", [-0.1, 1.2])
def test_score_isoform_invalid_er_retention_risk_raises(bad_er_risk: float) -> None:
    with pytest.raises(ValueError):
        bad_spec = _make_type_i_spec(er_retention_risk=bad_er_risk)
        score_isoform_topology(bad_spec)


# ---------------------------------------------------------------------------
# 5. Gene-Level Switch Aggregation, Mass Conservation & S_K Permutation Invariance
# ---------------------------------------------------------------------------


def test_predict_gene_surface_switch_conservation_bounds_and_monotonicity() -> None:
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")
    isoforms = [
        _make_type_i_spec(isoform_id="ISO_SURF", er_retention_risk=0.0),
        _make_soluble_decoy_spec(isoform_id="ISO_DECOY", decoy_binding_fraction=1.0),
        _make_intracellular_unanchored_spec(isoform_id="ISO_HIDDEN"),
    ]

    pred = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        [0.5, 0.3, 0.2],
        total_expression=20.0,
        target_epitope=epitope,
        decoy_sink_beta=2.0,
        shuffle_seed=20261214,
    )
    assert isinstance(pred, GeneSurfaceSwitchPrediction)
    assert pred.abstained is False
    assert pred.abstain_reason is None
    assert pred.e_surf == pytest.approx(0.5, abs=1e-12)
    assert pred.d_sol == pytest.approx(0.3, abs=1e-12)
    assert pred.r_hidden == pytest.approx(0.2, abs=1e-12)
    assert math.isclose(pred.e_surf + pred.d_sol + pred.r_hidden, 1.0, abs_tol=1e-12)

    expected_a_eff = 0.5 / (1.0 + 2.0 * 0.3)
    assert pred.a_eff == pytest.approx(expected_a_eff, abs=1e-12)
    assert 0.0 <= pred.a_eff <= pred.e_surf <= 1.0
    assert pred.effective_surface_signal == pytest.approx(20.0 * expected_a_eff, abs=1e-12)
    assert pred.baselines.oriented is not None
    for iso_score in pred.isoform_scores:
        assert iso_score.e_surf is not None and iso_score.d_sol is not None
        assert iso_score.e_surf * iso_score.d_sol == 0.0

    # Increasing soluble decoy fraction (at fixed e_surf=0.5) strictly lowers A_eff.
    pred_more_decoy = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        [0.5, 0.45, 0.05],
        total_expression=20.0,
        target_epitope=epitope,
        decoy_sink_beta=2.0,
    )
    assert pred_more_decoy.e_surf == pytest.approx(pred.e_surf, abs=1e-12)
    assert pred_more_decoy.d_sol > pred.d_sol
    assert pred_more_decoy.a_eff < pred.a_eff

    # Increasing decoy_sink_beta strictly lowers A_eff.
    pred_higher_beta = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        [0.5, 0.3, 0.2],
        total_expression=20.0,
        target_epitope=epitope,
        decoy_sink_beta=5.0,
    )
    assert pred_higher_beta.a_eff < pred.a_eff


def test_predict_gene_surface_switch_sk_permutation_invariance() -> None:
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")
    isoforms = [
        _make_type_i_spec(isoform_id="ISO_A", er_retention_risk=0.0),
        _make_type_i_spec(isoform_id="ISO_B", er_retention_risk=0.37),
        _make_soluble_decoy_spec(isoform_id="ISO_C", decoy_binding_fraction=0.83),
        _make_soluble_decoy_spec(isoform_id="ISO_D", decoy_binding_fraction=0.41),
        _make_intracellular_unanchored_spec(isoform_id="ISO_E"),
    ]
    proportions = [0.17, 0.23, 0.13, 0.29, 0.18]

    audit = audit_topology_permutation_invariance(
        "SYN_CART1",
        isoforms,
        proportions,
        target_epitope=epitope,
        decoy_sink_beta=1.75,
        n_permutations=32,
        seed=20261214,
    )
    assert isinstance(audit, TopologyPermutationAudit)
    assert audit.passed is True
    assert audit.n_permutations_tested >= 32
    assert audit.max_abs_err_e_surf < 1e-12
    assert audit.max_abs_err_d_sol < 1e-12
    assert audit.max_abs_err_r_hidden < 1e-12
    assert audit.max_abs_err_a_eff < 1e-12
    assert audit.max_conservation_err < 1e-12

    # Direct exhaustive check across a random sample + reverse permutation.
    ref = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        proportions,
        total_expression=15.0,
        target_epitope=epitope,
        decoy_sink_beta=1.75,
    )
    rng = random.Random(20261214)
    all_perms = list(itertools.permutations(range(len(isoforms))))
    sampled_perms = [tuple(reversed(range(len(isoforms))))] + rng.sample(all_perms, 15)
    for perm in sampled_perms:
        perm_iso = [isoforms[i] for i in perm]
        perm_pi = [proportions[i] for i in perm]
        cand = predict_gene_surface_switch(
            "SYN_CART1",
            perm_iso,
            perm_pi,
            total_expression=15.0,
            target_epitope=epitope,
            decoy_sink_beta=1.75,
        )
        assert abs(cand.e_surf - ref.e_surf) < 1e-12
        assert abs(cand.d_sol - ref.d_sol) < 1e-12
        assert abs(cand.r_hidden - ref.r_hidden) < 1e-12
        assert abs(cand.a_eff - ref.a_eff) < 1e-12
        assert abs(cand.effective_surface_signal - ref.effective_surface_signal) < 1e-12


def test_predict_gene_surface_switch_invalid_inputs_and_unnormalized_proportions() -> None:
    iso_surf = _make_type_i_spec(isoform_id="ISO_SURF")
    iso_decoy = _make_soluble_decoy_spec(isoform_id="ISO_DECOY", decoy_binding_fraction=1.0)
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")

    with pytest.raises(ValueError):
        predict_gene_surface_switch("SYN_CART1", [], [])
    with pytest.raises(ValueError):
        predict_gene_surface_switch("SYN_CART1", [iso_surf], [0.5, 0.5])
    with pytest.raises(ValueError):
        predict_gene_surface_switch("SYN_CART1", [iso_surf], [-0.1])
    with pytest.raises(ValueError):
        predict_gene_surface_switch("SYN_CART1", [iso_surf, iso_decoy], [0.0, 0.0])
    with pytest.raises(ValueError):
        predict_gene_surface_switch("SYN_CART1", [iso_surf], [1.0], decoy_sink_beta=-1.0)

    # Positive unnormalized proportions must either be rejected as off-simplex (`ValueError`)
    # or normalized onto the exact simplex preserving conservation `E_surf + D_sol + R_hidden == 1`.
    try:
        unnorm_pred = predict_gene_surface_switch(
            "SYN_CART1",
            [iso_surf, iso_decoy],
            [2.0, 6.0],
            target_epitope=epitope,
            decoy_sink_beta=1.0,
        )
    except ValueError:
        pass
    else:
        assert unnorm_pred.abstained is False
        assert unnorm_pred.e_surf == pytest.approx(0.25, abs=1e-12)
        assert unnorm_pred.d_sol == pytest.approx(0.75, abs=1e-12)
        assert unnorm_pred.r_hidden == pytest.approx(0.0, abs=1e-12)
        assert math.isclose(
            unnorm_pred.e_surf + unnorm_pred.d_sol + unnorm_pred.r_hidden,
            1.0,
            abs_tol=1e-12,
        )


def test_predict_gene_surface_switch_baselines_and_shuffle_seed_determinism() -> None:
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")
    iso_surf = _make_type_i_spec(isoform_id="ISO_SURF", stage3_unoriented_tm_score=1.0)
    iso_decoy = _make_soluble_decoy_spec(isoform_id="ISO_DECOY", decoy_binding_fraction=1.0)
    iso_hidden = _make_intracellular_unanchored_spec(isoform_id="ISO_HIDDEN")
    isoforms = [iso_surf, iso_decoy, iso_hidden]
    proportions = [0.5, 0.3, 0.2]

    p1 = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        proportions,
        total_expression=20.0,
        target_epitope=epitope,
        decoy_sink_beta=2.0,
        shuffle_seed=20261214,
    )
    p2 = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        proportions,
        total_expression=20.0,
        target_epitope=epitope,
        decoy_sink_beta=2.0,
        shuffle_seed=20261214,
    )
    # Fixed shuffle_seed produces bit-identical BaselineScoreBundle and scores.
    assert p1.baselines == p2.baselines
    assert p1.baselines.oriented == pytest.approx(p1.effective_surface_signal, abs=1e-12)
    assert p1.baselines.gene_expr_only == pytest.approx(20.0, abs=1e-12)
    assert math.isfinite(p1.baselines.unoriented_stage3)
    assert 0.0 <= p1.baselines.unoriented_stage3 <= 20.0
    assert math.isfinite(p1.baselines.shuffled_topology)
    assert 0.0 <= p1.baselines.shuffled_topology <= 20.0
    assert math.isfinite(p1.baselines.unoriented_stage3_tm_loss)
    assert 0.0 <= p1.baselines.unoriented_stage3_tm_loss <= 1.0

    # Different shuffle_seed leaves oriented physics invariant while staying bounded.
    p_other_seed = predict_gene_surface_switch(
        "SYN_CART1",
        isoforms,
        proportions,
        total_expression=20.0,
        target_epitope=epitope,
        decoy_sink_beta=2.0,
        shuffle_seed=99999,
    )
    assert p_other_seed.e_surf == pytest.approx(p1.e_surf, abs=1e-12)
    assert p_other_seed.d_sol == pytest.approx(p1.d_sol, abs=1e-12)
    assert p_other_seed.a_eff == pytest.approx(p1.a_eff, abs=1e-12)
    assert 0.0 <= p_other_seed.baselines.shuffled_topology <= 20.0

    # Shifting mass from TM-anchored to TM-less isoform increases unoriented TM-loss baseline.
    p_all_tm = predict_gene_surface_switch(
        "SYN_CART1",
        [iso_surf, iso_decoy],
        [1.0, 0.0],
        total_expression=1.0,
        target_epitope=epitope,
    )
    p_all_tmless = predict_gene_surface_switch(
        "SYN_CART1",
        [iso_surf, iso_decoy],
        [0.0, 1.0],
        total_expression=1.0,
        target_epitope=epitope,
    )
    assert p_all_tm.baselines.gene_expr_only == pytest.approx(1.0, abs=1e-12)
    assert p_all_tm.baselines.oriented == pytest.approx(p_all_tm.a_eff, abs=1e-12)
    assert p_all_tmless.baselines.unoriented_stage3_tm_loss > p_all_tm.baselines.unoriented_stage3_tm_loss


def test_predict_gene_surface_switch_mixed_modeled_and_abstained_isoforms() -> None:
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")
    modeled_iso = _make_type_i_spec(isoform_id="ISO_MODELED", gene_symbol="SYN_MIX")
    gpi_iso = _make_gpi_anchored_spec(isoform_id="ISO_GPI", gene_symbol="SYN_MIX")
    unk_iso = _make_unknown_topology_spec(isoform_id="ISO_UNK", gene_symbol="SYN_MIX")

    mixed_gpi = predict_gene_surface_switch(
        "SYN_MIX",
        [modeled_iso, gpi_iso],
        [0.6, 0.4],
        target_epitope=epitope,
    )
    assert mixed_gpi.abstained is True
    assert mixed_gpi.abstain_reason == "GPI_ANCHOR_UNMODELED"
    assert mixed_gpi.e_surf is None
    assert mixed_gpi.d_sol is None
    assert mixed_gpi.r_hidden is None
    assert mixed_gpi.a_eff is None
    assert mixed_gpi.effective_surface_signal is None
    assert mixed_gpi.baselines.oriented is None

    mixed_unk = predict_gene_surface_switch(
        "SYN_MIX",
        [modeled_iso, unk_iso],
        [0.7, 0.3],
        target_epitope=epitope,
    )
    assert mixed_unk.abstained is True
    assert mixed_unk.abstain_reason == "UNKNOWN_TOPOLOGY"
    assert mixed_unk.e_surf is None
    assert mixed_unk.d_sol is None
    assert mixed_unk.r_hidden is None
    assert mixed_unk.a_eff is None
    assert mixed_unk.effective_surface_signal is None
    assert mixed_unk.baselines.oriented is None


# ---------------------------------------------------------------------------
# 6. Full-Denominator Abstention Accounting & Silent-Zero-Fill Guard
# ---------------------------------------------------------------------------


def test_abstention_returns_none_and_accounting_is_exact() -> None:
    epitope = EpitopeInterval(60, 180, "CART_EPITOPE")
    modeled_1 = predict_gene_surface_switch(
        "MS4A1",
        [_make_type_i_spec(isoform_id="MS4A1_1", gene_symbol="MS4A1")],
        [1.0],
        target_epitope=epitope,
    )
    modeled_2 = predict_gene_surface_switch(
        "TNFRSF17",
        [
            _make_type_i_spec(isoform_id="BCMA_1", gene_symbol="TNFRSF17"),
            _make_soluble_decoy_spec(isoform_id="BCMA_SOL", gene_symbol="TNFRSF17"),
        ],
        [0.6, 0.4],
        target_epitope=epitope,
    )
    modeled_3 = predict_gene_surface_switch(
        "SYN_TFRC_LIKE",
        [_make_type_ii_tfrc_like_spec()],
        [1.0],
        target_epitope=EpitopeInterval(200, 500, "C_EC"),
    )
    abstained_gpi = predict_gene_surface_switch(
        "GPC3",
        [_make_gpi_anchored_spec()],
        [1.0],
    )
    abstained_unk = predict_gene_surface_switch(
        "SYN_UNK",
        [_make_unknown_topology_spec()],
        [1.0],
    )

    # Abstained predictions MUST return None (never 0.0).
    for abst in (abstained_gpi, abstained_unk):
        assert abst.abstained is True
        assert abst.e_surf is None
        assert abst.d_sol is None
        assert abst.r_hidden is None
        assert abst.a_eff is None
        assert abst.effective_surface_signal is None
        assert abst.baselines.oriented is None

    assert abstained_gpi.abstain_reason == "GPI_ANCHOR_UNMODELED"
    assert abstained_unk.abstain_reason == "UNKNOWN_TOPOLOGY"

    summary = summarize_abstention_accounting([modeled_1, modeled_2, modeled_3, abstained_gpi, abstained_unk])
    assert isinstance(summary, AbstentionAccounting)
    assert summary.n_total == 5
    assert summary.n_modeled == 3
    assert summary.n_abstained == 2
    assert summary.n_abstained_gpi == 1
    assert summary.n_abstained_unknown == 1
    assert summary.coverage == pytest.approx(0.6, abs=1e-12)
    assert summary.abstention_rate == pytest.approx(0.4, abs=1e-12)
    assert math.isclose(summary.coverage + summary.abstention_rate, 1.0, abs_tol=1e-12)
    assert summary.n_silent_zero_fills == 0
    assert summary.accounting_exact is True


def test_abstention_accounting_flags_silent_zero_fill() -> None:
    forged_silent_zero = GeneSurfaceSwitchPrediction(
        gene_symbol="GPC3",
        abstained=True,
        abstain_reason="GPI_ANCHOR_UNMODELED",
        total_expression=10.0,
        e_surf=0.0,
        d_sol=0.0,
        r_hidden=1.0,
        a_eff=0.0,
        effective_surface_signal=0.0,
        decoy_sink_beta=1.0,
        isoform_scores=(),
        baselines=BaselineScoreBundle(
            oriented=0.0,
            gene_expr_only=10.0,
            unoriented_stage3=5.0,
            shuffled_topology=3.0,
            unoriented_stage3_tm_loss=0.0,
        ),
    )
    summary = summarize_abstention_accounting([forged_silent_zero])
    assert summary.n_total == 1
    assert summary.n_abstained == 1
    assert summary.n_abstained_gpi == 1
    assert summary.n_silent_zero_fills >= 1
    assert summary.accounting_exact is False
