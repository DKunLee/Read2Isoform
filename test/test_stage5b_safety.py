"""Blind unit tests for `read2iso.stage5.cart_safety` (`M18B-T2`).

Authored strictly from the frozen `src/read2iso/stage5/{__init__,cart_safety}.pyi`
public contracts and `docs/milestones/M18B-stage5b-secondary.md`.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
from typing import Any

import pytest

import read2iso.stage5 as stage5_pkg
from read2iso.stage5.cart_safety import (
    CART_MANTRI_2026_STATUS,
    DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF,
    DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF,
    SCALAR_COLLAPSE_FORBIDDEN,
    VITAL_ORGAN_GTEX_TISSUES,
    CartSafetyAuditSummary,
    CartTargetSafetyCard,
    GtexVitalOrganPanel,
    HpaLocalizationPanel,
    OpenTargetsSafetyPanel,
    audit_cart_safety_cards,
    build_cart_safety_card,
    build_gtex_vital_organ_panel,
    cart_safety_card_to_dict,
)

FORBIDDEN_SCALAR_TOXICITY_KEYS = frozenset(
    {
        "toxicity_score",
        "scalar_toxicity",
        "scalar_toxicity_score",
        "safety_score",
        "composite_safety_score",
        "composite_risk_score",
        "overall_toxicity",
        "overall_risk_score",
        "risk_score",
        "toxicity_index",
        "combined_risk_score",
        "combined_safety_score",
    }
)


def _collect_keys_recursive(obj: Any) -> set[str]:
    keys: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.add(str(k).lower())
            keys.update(_collect_keys_recursive(v))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            keys.update(_collect_keys_recursive(item))
    return keys


def _make_54_tissue_gtex_map(
    *,
    vital_overrides: dict[str, float] | None = None,
    vital_default_tpm: float = 0.05,
    non_vital_default_tpm: float = 0.20,
    non_vital_peak_tpm: float | None = None,
) -> dict[str, float]:
    overrides = vital_overrides or {}
    tissue_tpms: dict[str, float] = {}
    for tissue in VITAL_ORGAN_GTEX_TISSUES:
        tissue_tpms[tissue] = overrides.get(tissue, vital_default_tpm)

    n_extra = max(0, 54 - len(tissue_tpms))
    for idx in range(n_extra):
        name = f"NonVital_Tissue_{idx + 1:02d}"
        if idx == 0 and non_vital_peak_tpm is not None:
            tissue_tpms[name] = non_vital_peak_tpm
        else:
            tissue_tpms[name] = non_vital_default_tpm
    return tissue_tpms


def _make_clean_card(
    gene_symbol: str = "MS4A1",
    ensembl_id: str = "ENSG00000156738",
) -> CartTargetSafetyCard:
    gtex_map = _make_54_tissue_gtex_map(
        vital_default_tpm=0.05,
        non_vital_default_tpm=0.10,
        non_vital_peak_tpm=150.0,
    )
    gtex_panel = build_gtex_vital_organ_panel(gtex_map, gtex_version="v10")
    hpa_panel = HpaLocalizationPanel(
        subcellular_locations=("Plasma membrane",),
        plasma_membrane_confirmed=True,
        secreted_annotated=False,
        rna_tissue_specificity="Tissue enriched (lymphoid)",
        ihc_vital_organ_high_tissues=(),
    )
    ot_panel = OpenTargetsSafetyPanel(
        ensembl_id=ensembl_id,
        antibody_tractable=True,
        clinical_max_phase=4.0,
        known_safety_liabilities=(),
        vital_organ_toxicity_flags=(),
        genetic_constraint_loeuf=1.05,
    )
    return build_cart_safety_card(
        gene_symbol=gene_symbol,
        ensembl_id=ensembl_id,
        gtex_panel=gtex_panel,
        hpa_panel=hpa_panel,
        opentargets_panel=ot_panel,
        data_provenance={
            "gtex": "GTEx v10 public median TPM",
            "hpa": "Human Protein Atlas v24",
            "opentargets": "OpenTargets GraphQL public API",
        },
    )


def _make_high_risk_card(
    gene_symbol: str = "ERBB2",
    ensembl_id: str = "ENSG00000141736",
) -> CartTargetSafetyCard:
    top_vital = VITAL_ORGAN_GTEX_TISSUES[0]
    second_vital = VITAL_ORGAN_GTEX_TISSUES[1] if len(VITAL_ORGAN_GTEX_TISSUES) > 1 else top_vital
    high_tpm = max(DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF * 4.0, 50.0)
    gtex_map = _make_54_tissue_gtex_map(
        vital_overrides={top_vital: high_tpm, second_vital: high_tpm * 0.5},
        vital_default_tpm=0.10,
        non_vital_default_tpm=2.5,
    )
    gtex_panel = build_gtex_vital_organ_panel(gtex_map, gtex_version="v10")
    hpa_panel = HpaLocalizationPanel(
        subcellular_locations=("Plasma membrane", "Cytosol"),
        plasma_membrane_confirmed=True,
        secreted_annotated=False,
        rna_tissue_specificity="Low tissue specificity",
        ihc_vital_organ_high_tissues=(top_vital,),
    )
    ot_panel = OpenTargetsSafetyPanel(
        ensembl_id=ensembl_id,
        antibody_tractable=True,
        clinical_max_phase=4.0,
        known_safety_liabilities=("cardiotoxicity", "pulmonary_toxicity"),
        vital_organ_toxicity_flags=("heart_vital_organ_liability",),
        genetic_constraint_loeuf=0.18,
    )
    return build_cart_safety_card(
        gene_symbol=gene_symbol,
        ensembl_id=ensembl_id,
        gtex_panel=gtex_panel,
        hpa_panel=hpa_panel,
        opentargets_panel=ot_panel,
    )


# ---------------------------------------------------------------------------
# 1. Constants & Stage 5 Package Re-Exports
# ---------------------------------------------------------------------------


def test_safety_constants_and_reexports() -> None:
    assert SCALAR_COLLAPSE_FORBIDDEN is True
    assert CART_MANTRI_2026_STATUS == "UNRESOLVED / Controlled-Access"
    assert isinstance(VITAL_ORGAN_GTEX_TISSUES, tuple)
    assert len(VITAL_ORGAN_GTEX_TISSUES) >= 5
    joined_vital = " ".join(VITAL_ORGAN_GTEX_TISSUES).lower()
    for organ in ("heart", "brain", "lung", "liver", "kidney"):
        assert organ in joined_vital, f"Expected vital organ '{organ}' in VITAL_ORGAN_GTEX_TISSUES"
    assert DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF > 0.0
    assert DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF > 0.0

    for symbol in (
        "SCALAR_COLLAPSE_FORBIDDEN",
        "CART_MANTRI_2026_STATUS",
        "VITAL_ORGAN_GTEX_TISSUES",
        "DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF",
        "DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF",
        "GtexVitalOrganPanel",
        "HpaLocalizationPanel",
        "OpenTargetsSafetyPanel",
        "CartTargetSafetyCard",
        "CartSafetyAuditSummary",
        "build_gtex_vital_organ_panel",
        "build_cart_safety_card",
        "audit_cart_safety_cards",
        "cart_safety_card_to_dict",
    ):
        assert hasattr(stage5_pkg, symbol), f"Missing stage5 re-export: {symbol}"


# ---------------------------------------------------------------------------
# 2. Disaggregated GTEx v10 Vital-Organ Panel (`build_gtex_vital_organ_panel`)
# ---------------------------------------------------------------------------


def test_build_gtex_vital_organ_panel_preserves_disaggregated_metrics() -> None:
    top_vital = VITAL_ORGAN_GTEX_TISSUES[0]
    second_vital = VITAL_ORGAN_GTEX_TISSUES[1]
    tissue_tpms = _make_54_tissue_gtex_map(
        vital_overrides={top_vital: 42.5, second_vital: 8.0},
        vital_default_tpm=0.05,
        non_vital_default_tpm=0.20,
        non_vital_peak_tpm=120.0,
    )
    panel = build_gtex_vital_organ_panel(
        tissue_tpms,
        gtex_version="v10",
        expressed_tpm_cutoff=1.0,
    )
    assert isinstance(panel, GtexVitalOrganPanel)
    assert panel.gtex_version == "v10"
    assert panel.n_tissues_queried == len(tissue_tpms)
    assert panel.vital_organ_max_tpm == pytest.approx(42.5, abs=1e-12)
    assert panel.vital_organ_top_tissue == top_vital
    assert panel.all_tissue_max_tpm == pytest.approx(120.0, abs=1e-12)
    assert panel.all_tissue_median_tpm == pytest.approx(statistics.median(tissue_tpms.values()), abs=1e-12)
    # Exactly 2 vital tissues (42.5, 8.0) + 1 non-vital peak (120.0) are > 1.0 TPM.
    assert panel.n_vital_tissues_above_1tpm == 2
    assert panel.n_tissues_above_1tpm == 3
    # Disaggregated vital-organ TPM map retains per-tissue measurements.
    assert panel.vital_organ_tpms[top_vital] == pytest.approx(42.5, abs=1e-12)
    assert panel.vital_organ_tpms[second_vital] == pytest.approx(8.0, abs=1e-12)
    assert len(panel.vital_organ_tpms) == len(VITAL_ORGAN_GTEX_TISSUES)


def test_build_gtex_vital_organ_panel_rejects_negative_tpm() -> None:
    bad_map = _make_54_tissue_gtex_map(vital_overrides={VITAL_ORGAN_GTEX_TISSUES[0]: -1.5})
    with pytest.raises(ValueError):
        build_gtex_vital_organ_panel(bad_map)


# ---------------------------------------------------------------------------
# 3. Disaggregated CAR-T Safety Cards & Zero Scalar Collapse
# ---------------------------------------------------------------------------


def test_build_cart_safety_card_preserves_panels_and_interpretable_flags() -> None:
    clean = _make_clean_card()
    risky = _make_high_risk_card()

    for card in (clean, risky):
        assert isinstance(card, CartTargetSafetyCard)
        assert card.scalar_collapse_forbidden is True
        assert card.mantri_2026_status == "UNRESOLVED / Controlled-Access"
        assert isinstance(card.gtex_panel, GtexVitalOrganPanel)
        assert isinstance(card.hpa_panel, HpaLocalizationPanel)
        assert isinstance(card.opentargets_panel, OpenTargetsSafetyPanel)
        assert isinstance(card.disaggregated_risk_flags, tuple)
        assert all(isinstance(flag, str) and len(flag.strip()) > 0 for flag in card.disaggregated_risk_flags)

    # High-risk target triggers explicit interpretable risk flags while clean target has fewer/none.
    assert len(risky.disaggregated_risk_flags) >= 2
    assert len(clean.disaggregated_risk_flags) < len(risky.disaggregated_risk_flags)

    # Card is frozen (immutable) so `scalar_collapse_forbidden` cannot be casually mutated.
    with pytest.raises((dataclasses.FrozenInstanceError, AttributeError)):
        clean.scalar_collapse_forbidden = False  # type: ignore[misc]


def test_cart_safety_card_to_dict_json_roundtrip_and_zero_scalar_toxicity_key() -> None:
    card = _make_high_risk_card()
    payload = cart_safety_card_to_dict(card)
    assert isinstance(payload, dict)

    # Must round-trip through JSON cleanly.
    roundtripped = json.loads(json.dumps(payload))
    assert roundtripped["gene_symbol"] == "ERBB2"
    assert roundtripped["ensembl_id"] == "ENSG00000141736"
    assert roundtripped["scalar_collapse_forbidden"] is True
    assert roundtripped["mantri_2026_status"] == "UNRESOLVED / Controlled-Access"

    # Separate disaggregated panels must be preserved in serialized dict.
    assert "gtex_panel" in roundtripped and isinstance(roundtripped["gtex_panel"], dict)
    assert "hpa_panel" in roundtripped and isinstance(roundtripped["hpa_panel"], dict)
    assert "opentargets_panel" in roundtripped and isinstance(roundtripped["opentargets_panel"], dict)

    # Zero collapsed scalar toxicity key anywhere in the serialized hierarchy.
    all_keys = _collect_keys_recursive(roundtripped)
    offending = all_keys.intersection(FORBIDDEN_SCALAR_TOXICITY_KEYS)
    assert offending == set(), f"Forbidden collapsed scalar toxicity key(s) found: {sorted(offending)}"


# ---------------------------------------------------------------------------
# 4. Aggregate Audit (`audit_cart_safety_cards`)
# ---------------------------------------------------------------------------


def test_audit_cart_safety_cards_passes_complete_cohort() -> None:
    c1 = _make_clean_card("MS4A1", "ENSG00000156738")
    c2 = _make_high_risk_card("ERBB2", "ENSG00000141736")
    # Third target: unconfirmed membrane in HPA, low GTEx vital TPM, no OpenTargets liabilities.
    gtex_low = build_gtex_vital_organ_panel(_make_54_tissue_gtex_map(vital_default_tpm=0.02))
    hpa_sec = HpaLocalizationPanel(
        subcellular_locations=("Secreted",),
        plasma_membrane_confirmed=False,
        secreted_annotated=True,
        rna_tissue_specificity="Group enriched",
        ihc_vital_organ_high_tissues=(),
    )
    ot_clean = OpenTargetsSafetyPanel(
        ensembl_id="ENSG00000147257",
        antibody_tractable=True,
        clinical_max_phase=2.0,
        known_safety_liabilities=(),
        vital_organ_toxicity_flags=(),
        genetic_constraint_loeuf=0.85,
    )
    c3 = build_cart_safety_card(
        gene_symbol="GPC3",
        ensembl_id="ENSG00000147257",
        gtex_panel=gtex_low,
        hpa_panel=hpa_sec,
        opentargets_panel=ot_clean,
    )

    summary = audit_cart_safety_cards(
        [c1, c2, c3],
        expected_gene_symbols={"MS4A1", "ERBB2", "GPC3"},
    )
    assert isinstance(summary, CartSafetyAuditSummary)
    assert summary.n_targets_audited == 3
    assert summary.n_complete_cards == 3
    assert summary.all_scalar_collapse_forbidden is True
    assert summary.n_gtex_vital_organ_flagged == 1
    assert summary.n_hpa_membrane_confirmed == 2
    assert summary.n_opentargets_liability_flagged == 1
    assert summary.mantri_2026_status == "UNRESOLVED / Controlled-Access"
    assert summary.passed is True


def test_audit_cart_safety_cards_fails_missing_target_empty_or_scalar_collapse() -> None:
    c1 = _make_clean_card("MS4A1", "ENSG00000156738")

    # Missing expected gene fails audit.
    missing_summary = audit_cart_safety_cards(
        [c1],
        expected_gene_symbols={"MS4A1", "TNFRSF17"},
    )
    assert missing_summary.passed is False

    # Empty cohort fails audit.
    empty_summary = audit_cart_safety_cards([])
    assert empty_summary.n_targets_audited == 0
    assert empty_summary.passed is False

    # Tampered card violating `scalar_collapse_forbidden` must fail audit.
    tampered = _make_clean_card("CD38", "ENSG00000004468")
    object.__setattr__(tampered, "scalar_collapse_forbidden", False)
    tampered_summary = audit_cart_safety_cards([tampered], expected_gene_symbols={"CD38"})
    assert tampered_summary.all_scalar_collapse_forbidden is False
    assert tampered_summary.passed is False
