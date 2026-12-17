"""Disaggregated multi-database CAR-T target safety cards (`M18B-T1`, `D038`/`D051`).

Implements `CartTargetSafetyCard` and audit utilities:
  - Strictly preserves separate `GTEx v10` (54 tissues, vital-organ breakdown), Human Protein Atlas
    (`HPA` subcellular localization + vital-organ IHC), and `OpenTargets` (antibody tractability,
    clinical max phase, known safety liabilities, genetic constraint) panels.
  - Enforces `SCALAR_COLLAPSE_FORBIDDEN = True`: never collapses multi-database safety signals
    into an unvalidated scalar toxicity score.
  - Emits interpretable categorical `disaggregated_risk_flags` without scalar collapse.
  - Explicitly discloses `mantri_2026_atlas` as `UNRESOLVED / Controlled-Access`.
  - Zero eval-only oracle imports (`EVAL_ONLY_NEVER_TRAIN`).
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from read2iso.stage3.ppi_rewire import (
    _require_bool,
    _require_finite_float,
    _require_int,
    _require_non_empty_str,
    _set_attrs,
)

SCALAR_COLLAPSE_FORBIDDEN: Literal[True] = True
CART_MANTRI_2026_STATUS: Literal["UNRESOLVED / Controlled-Access"] = "UNRESOLVED / Controlled-Access"
VITAL_ORGAN_GTEX_TISSUES: tuple[str, ...] = (
    "Brain - Amygdala",
    "Brain - Anterior cingulate cortex (BA24)",
    "Brain - Caudate (basal ganglia)",
    "Brain - Cerebellar Hemisphere",
    "Brain - Cerebellum",
    "Brain - Cortex",
    "Brain - Frontal Cortex (BA9)",
    "Brain - Hippocampus",
    "Brain - Hypothalamus",
    "Brain - Nucleus accumbens (basal ganglia)",
    "Brain - Putamen (basal ganglia)",
    "Brain - Spinal cord (cervical c-1)",
    "Brain - Substantia nigra",
    "Heart - Atrial Appendage",
    "Heart - Left Ventricle",
    "Lung",
    "Liver",
    "Kidney - Cortex",
    "Kidney - Medulla",
)
DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF: float = 1.0
DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF: float = 10.0

_LOEUF_HIGH_CONSTRAINT_CUTOFF: float = 0.35
_WHITESPACE_SEP_RE = re.compile(r"[\s_\-]+")
_VITAL_ORGAN_PREFIXES: tuple[str, ...] = (
    "brain",
    "heart",
    "lung",
    "liver",
    "kidney",
    "spinal cord",
)

__all__ = [
    "CART_MANTRI_2026_STATUS",
    "DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF",
    "DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF",
    "SCALAR_COLLAPSE_FORBIDDEN",
    "VITAL_ORGAN_GTEX_TISSUES",
    "CartSafetyAuditSummary",
    "CartTargetSafetyCard",
    "GtexVitalOrganPanel",
    "HpaLocalizationPanel",
    "OpenTargetsSafetyPanel",
    "audit_cart_safety_cards",
    "build_cart_safety_card",
    "build_gtex_vital_organ_panel",
    "cart_safety_card_to_dict",
]


# ---------------------------------------------------------------------------
# Private validation & normalization helpers
# ---------------------------------------------------------------------------


def _normalize_tissue_key(name: str) -> str:
    return _WHITESPACE_SEP_RE.sub(" ", name.strip().lower()).strip()


_VITAL_ORGAN_NORM_SET: frozenset[str] = frozenset(
    _normalize_tissue_key(tissue) for tissue in VITAL_ORGAN_GTEX_TISSUES
)


def _is_vital_organ_tissue(tissue_name: str) -> bool:
    norm = _normalize_tissue_key(tissue_name)
    if norm in _VITAL_ORGAN_NORM_SET:
        return True
    for prefix in _VITAL_ORGAN_PREFIXES:
        if norm == prefix or norm.startswith(f"{prefix} "):
            return True
    return False


def _deterministic_median_floats(values: Sequence[float]) -> float:
    ordered = sorted(float(v) for v in values)
    n = len(ordered)
    if n == 0:
        raise ValueError("Cannot compute median of an empty sequence.")
    mid = n // 2
    if n % 2 == 1:
        return float(ordered[mid])
    return 0.5 * (float(ordered[mid - 1]) + float(ordered[mid]))


def _require_optional_bool(value: object, name: str) -> bool | None:
    if value is None:
        return None
    return _require_bool(value, name)


def _require_optional_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    max_value: float | None = None,
) -> float | None:
    if value is None:
        return None
    return _require_finite_float(value, name, min_value=min_value, max_value=max_value)


def _require_non_empty_str_tuple(values: object, name: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of strings, got {type(values).__name__}.")
    return tuple(_require_non_empty_str(item, f"{name}[{idx}]") for idx, item in enumerate(values))


def _freeze_str_float_mapping(mapping: object, name: str) -> Mapping[str, float]:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a Mapping, got {type(mapping).__name__}.")
    cleaned: dict[str, float] = {}
    for key, val in mapping.items():
        k_clean = _require_non_empty_str(key, f"{name} key")
        v_clean = _require_finite_float(val, f"{name}[{k_clean!r}]", min_value=0.0)
        cleaned[k_clean] = v_clean
    return MappingProxyType(dict(sorted(cleaned.items())))


def _freeze_str_str_mapping(mapping: object, name: str) -> Mapping[str, str]:
    if not isinstance(mapping, Mapping):
        raise ValueError(f"{name} must be a Mapping, got {type(mapping).__name__}.")
    cleaned: dict[str, str] = {}
    for key, val in mapping.items():
        k_clean = _require_non_empty_str(key, f"{name} key")
        v_clean = _require_non_empty_str(val, f"{name}[{k_clean!r}]")
        cleaned[k_clean] = v_clean
    return MappingProxyType(dict(sorted(cleaned.items())))


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GtexVitalOrganPanel:
    """Disaggregated `GTEx v10` 54-tissue and vital-organ expression profile for one CAR-T target."""

    gtex_version: str
    n_tissues_queried: int
    vital_organ_tpms: Mapping[str, float]
    vital_organ_max_tpm: float
    vital_organ_top_tissue: str
    all_tissue_max_tpm: float
    all_tissue_median_tpm: float
    n_tissues_above_1tpm: int
    n_vital_tissues_above_1tpm: int

    def __post_init__(self) -> None:
        if not isinstance(self.vital_organ_top_tissue, str):
            raise ValueError(
                f"vital_organ_top_tissue must be a string, got {type(self.vital_organ_top_tissue).__name__}."
            )
        n_queried = _require_int(self.n_tissues_queried, "n_tissues_queried", min_value=0)
        n_above = _require_int(self.n_tissues_above_1tpm, "n_tissues_above_1tpm", min_value=0)
        n_vital_above = _require_int(
            self.n_vital_tissues_above_1tpm, "n_vital_tissues_above_1tpm", min_value=0
        )
        frozen_vital = _freeze_str_float_mapping(self.vital_organ_tpms, "vital_organ_tpms")
        _set_attrs(
            self,
            gtex_version=_require_non_empty_str(self.gtex_version, "gtex_version"),
            n_tissues_queried=n_queried,
            vital_organ_tpms=frozen_vital,
            vital_organ_max_tpm=_require_finite_float(
                self.vital_organ_max_tpm, "vital_organ_max_tpm", min_value=0.0
            ),
            vital_organ_top_tissue=self.vital_organ_top_tissue.strip(),
            all_tissue_max_tpm=_require_finite_float(
                self.all_tissue_max_tpm, "all_tissue_max_tpm", min_value=0.0
            ),
            all_tissue_median_tpm=_require_finite_float(
                self.all_tissue_median_tpm, "all_tissue_median_tpm", min_value=0.0
            ),
            n_tissues_above_1tpm=n_above,
            n_vital_tissues_above_1tpm=n_vital_above,
        )


@dataclass(frozen=True)
class HpaLocalizationPanel:
    """Disaggregated Human Protein Atlas (`HPA`) subcellular and vital-organ IHC localization panel."""

    subcellular_locations: tuple[str, ...]
    plasma_membrane_confirmed: bool
    secreted_annotated: bool
    rna_tissue_specificity: str
    ihc_vital_organ_high_tissues: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.rna_tissue_specificity, str):
            raise ValueError(
                f"rna_tissue_specificity must be a string, got {type(self.rna_tissue_specificity).__name__}."
            )
        _set_attrs(
            self,
            subcellular_locations=_require_non_empty_str_tuple(
                self.subcellular_locations, "subcellular_locations"
            ),
            plasma_membrane_confirmed=_require_bool(
                self.plasma_membrane_confirmed, "plasma_membrane_confirmed"
            ),
            secreted_annotated=_require_bool(self.secreted_annotated, "secreted_annotated"),
            rna_tissue_specificity=self.rna_tissue_specificity.strip(),
            ihc_vital_organ_high_tissues=_require_non_empty_str_tuple(
                self.ihc_vital_organ_high_tissues, "ihc_vital_organ_high_tissues"
            ),
        )


@dataclass(frozen=True)
class OpenTargetsSafetyPanel:
    """Disaggregated `OpenTargets` tractability, clinical-phase, safety-liability, and constraint panel."""

    ensembl_id: str
    antibody_tractable: bool | None
    clinical_max_phase: float | None
    known_safety_liabilities: tuple[str, ...]
    vital_organ_toxicity_flags: tuple[str, ...]
    genetic_constraint_loeuf: float | None

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            ensembl_id=_require_non_empty_str(self.ensembl_id, "ensembl_id"),
            antibody_tractable=_require_optional_bool(self.antibody_tractable, "antibody_tractable"),
            clinical_max_phase=_require_optional_finite_float(
                self.clinical_max_phase, "clinical_max_phase", min_value=0.0, max_value=4.0
            ),
            known_safety_liabilities=_require_non_empty_str_tuple(
                self.known_safety_liabilities, "known_safety_liabilities"
            ),
            vital_organ_toxicity_flags=_require_non_empty_str_tuple(
                self.vital_organ_toxicity_flags, "vital_organ_toxicity_flags"
            ),
            genetic_constraint_loeuf=_require_optional_finite_float(
                self.genetic_constraint_loeuf, "genetic_constraint_loeuf", min_value=0.0
            ),
        )


@dataclass(frozen=True)
class CartTargetSafetyCard:
    """Strictly disaggregated CAR-T safety card (`scalar_collapse_forbidden = True`, zero scalar collapse)."""

    gene_symbol: str
    ensembl_id: str
    gtex_panel: GtexVitalOrganPanel
    hpa_panel: HpaLocalizationPanel
    opentargets_panel: OpenTargetsSafetyPanel
    disaggregated_risk_flags: tuple[str, ...]
    scalar_collapse_forbidden: Literal[True]
    mantri_2026_status: Literal["UNRESOLVED / Controlled-Access"]
    data_provenance: Mapping[str, str]

    def __post_init__(self) -> None:
        if not isinstance(self.gtex_panel, GtexVitalOrganPanel):
            raise ValueError(
                f"gtex_panel must be GtexVitalOrganPanel, got {type(self.gtex_panel).__name__}."
            )
        if not isinstance(self.hpa_panel, HpaLocalizationPanel):
            raise ValueError(
                f"hpa_panel must be HpaLocalizationPanel, got {type(self.hpa_panel).__name__}."
            )
        if not isinstance(self.opentargets_panel, OpenTargetsSafetyPanel):
            raise ValueError(
                f"opentargets_panel must be OpenTargetsSafetyPanel, "
                f"got {type(self.opentargets_panel).__name__}."
            )
        if self.scalar_collapse_forbidden is not True:
            raise ValueError(
                "scalar_collapse_forbidden must be True; collapsing CAR-T safety signals "
                "into a scalar toxicity score is strictly forbidden."
            )
        if self.mantri_2026_status != CART_MANTRI_2026_STATUS:
            raise ValueError(
                f"mantri_2026_status must be {CART_MANTRI_2026_STATUS!r}, "
                f"got {self.mantri_2026_status!r}."
            )
        _set_attrs(
            self,
            gene_symbol=_require_non_empty_str(self.gene_symbol, "gene_symbol"),
            ensembl_id=_require_non_empty_str(self.ensembl_id, "ensembl_id"),
            disaggregated_risk_flags=_require_non_empty_str_tuple(
                self.disaggregated_risk_flags, "disaggregated_risk_flags"
            ),
            data_provenance=_freeze_str_str_mapping(self.data_provenance, "data_provenance"),
        )


@dataclass(frozen=True)
class CartSafetyAuditSummary:
    """Aggregate `G-S5B.3` safety-card audit verifying `100%` target coverage and zero scalar collapse."""

    n_targets_audited: int
    n_complete_cards: int
    all_scalar_collapse_forbidden: bool
    n_gtex_vital_organ_flagged: int
    n_hpa_membrane_confirmed: int
    n_opentargets_liability_flagged: int
    mantri_2026_status: Literal["UNRESOLVED / Controlled-Access"]
    passed: bool

    def __post_init__(self) -> None:
        nt = _require_int(self.n_targets_audited, "n_targets_audited", min_value=0)
        nc = _require_int(self.n_complete_cards, "n_complete_cards", min_value=0)
        ng = _require_int(self.n_gtex_vital_organ_flagged, "n_gtex_vital_organ_flagged", min_value=0)
        nh = _require_int(self.n_hpa_membrane_confirmed, "n_hpa_membrane_confirmed", min_value=0)
        no = _require_int(
            self.n_opentargets_liability_flagged, "n_opentargets_liability_flagged", min_value=0
        )
        if nc > nt or ng > nt or nh > nt or no > nt:
            raise ValueError(
                f"Inconsistent safety audit counts: audited={nt}, complete={nc}, "
                f"gtex_flagged={ng}, hpa_membrane={nh}, ot_flagged={no}."
            )
        if self.mantri_2026_status != CART_MANTRI_2026_STATUS:
            raise ValueError(
                f"mantri_2026_status must be {CART_MANTRI_2026_STATUS!r}, "
                f"got {self.mantri_2026_status!r}."
            )
        _set_attrs(
            self,
            n_targets_audited=nt,
            n_complete_cards=nc,
            all_scalar_collapse_forbidden=_require_bool(
                self.all_scalar_collapse_forbidden, "all_scalar_collapse_forbidden"
            ),
            n_gtex_vital_organ_flagged=ng,
            n_hpa_membrane_confirmed=nh,
            n_opentargets_liability_flagged=no,
            passed=_require_bool(self.passed, "passed"),
        )


# ---------------------------------------------------------------------------
# Public Builder, Audit, and Serialization Functions
# ---------------------------------------------------------------------------


def build_gtex_vital_organ_panel(
    tissue_tpms: Mapping[str, float],
    *,
    gtex_version: str = "GTEx_v10",
    expressed_tpm_cutoff: float = DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF,
) -> GtexVitalOrganPanel:
    """Summarize raw `GTEx` tissue-median TPM map into a disaggregated vital-organ & 54-tissue panel."""
    if not isinstance(tissue_tpms, Mapping):
        raise ValueError(f"tissue_tpms must be a Mapping, got {type(tissue_tpms).__name__}.")
    if len(tissue_tpms) == 0:
        raise ValueError("tissue_tpms must not be empty.")

    ver = _require_non_empty_str(gtex_version, "gtex_version")
    cutoff = _require_finite_float(expressed_tpm_cutoff, "expressed_tpm_cutoff", min_value=0.0)

    cleaned_items: list[tuple[str, float]] = []
    for raw_tissue, raw_tpm in tissue_tpms.items():
        tissue = _require_non_empty_str(raw_tissue, "tissue name")
        tpm = _require_finite_float(raw_tpm, f"tissue_tpms[{tissue!r}]", min_value=0.0)
        cleaned_items.append((tissue, tpm))
    cleaned_items.sort(key=lambda pair: pair[0])

    all_tpms = [tpm for _, tpm in cleaned_items]
    all_max = max(all_tpms)
    all_median = _deterministic_median_floats(all_tpms)
    n_above = sum(1 for tpm in all_tpms if tpm >= cutoff)

    vital_items = [(tissue, tpm) for tissue, tpm in cleaned_items if _is_vital_organ_tissue(tissue)]
    vital_map = dict(vital_items)
    if vital_items:
        # Highest TPM first, alphabetical tie-break on tissue name for determinism.
        top_tissue, vital_max = min(vital_items, key=lambda pair: (-pair[1], pair[0]))
        n_vital_above = sum(1 for _, tpm in vital_items if tpm >= cutoff)
    else:
        top_tissue = ""
        vital_max = 0.0
        n_vital_above = 0

    return GtexVitalOrganPanel(
        gtex_version=ver,
        n_tissues_queried=len(cleaned_items),
        vital_organ_tpms=vital_map,
        vital_organ_max_tpm=vital_max,
        vital_organ_top_tissue=top_tissue,
        all_tissue_max_tpm=all_max,
        all_tissue_median_tpm=all_median,
        n_tissues_above_1tpm=n_above,
        n_vital_tissues_above_1tpm=n_vital_above,
    )


def build_cart_safety_card(
    *,
    gene_symbol: str,
    ensembl_id: str,
    gtex_panel: GtexVitalOrganPanel,
    hpa_panel: HpaLocalizationPanel,
    opentargets_panel: OpenTargetsSafetyPanel,
    vital_organ_high_tpm_cutoff: float = DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF,
    data_provenance: Mapping[str, str] | None = None,
) -> CartTargetSafetyCard:
    """Assemble a strictly disaggregated `CartTargetSafetyCard` with interpretable categorical flags."""
    gene_sym = _require_non_empty_str(gene_symbol, "gene_symbol")
    ens_id = _require_non_empty_str(ensembl_id, "ensembl_id")
    if not isinstance(gtex_panel, GtexVitalOrganPanel):
        raise ValueError(f"gtex_panel must be GtexVitalOrganPanel, got {type(gtex_panel).__name__}.")
    if not isinstance(hpa_panel, HpaLocalizationPanel):
        raise ValueError(f"hpa_panel must be HpaLocalizationPanel, got {type(hpa_panel).__name__}.")
    if not isinstance(opentargets_panel, OpenTargetsSafetyPanel):
        raise ValueError(
            f"opentargets_panel must be OpenTargetsSafetyPanel, "
            f"got {type(opentargets_panel).__name__}."
        )
    high_cutoff = _require_finite_float(
        vital_organ_high_tpm_cutoff, "vital_organ_high_tpm_cutoff", min_value=0.0
    )

    flags: list[str] = []
    for tissue, tpm in sorted(gtex_panel.vital_organ_tpms.items()):
        if tpm >= high_cutoff:
            flags.append(f"GTEX_VITAL_ORGAN_HIGH:{tissue}")

    for tissue in sorted(set(hpa_panel.ihc_vital_organ_high_tissues)):
        flags.append(f"HPA_VITAL_IHC_HIGH:{tissue}")

    if hpa_panel.secreted_annotated:
        flags.append("HPA_SECRETED_DECOY_RISK")

    if opentargets_panel.known_safety_liabilities:
        flags.append("OPENTARGETS_SAFETY_LIABILITY")

    if opentargets_panel.vital_organ_toxicity_flags:
        flags.append("OPENTARGETS_VITAL_TOX_FLAG")

    if (
        opentargets_panel.genetic_constraint_loeuf is not None
        and opentargets_panel.genetic_constraint_loeuf <= _LOEUF_HIGH_CONSTRAINT_CUTOFF
    ):
        flags.append("HIGH_GENETIC_CONSTRAINT_LOEUF")

    dedup_flags = tuple(dict.fromkeys(flags))

    if data_provenance is None:
        provenance: Mapping[str, str] = {
            "gtex": gtex_panel.gtex_version,
            "hpa": "Human_Protein_Atlas",
            "opentargets": "OpenTargets_Platform",
            "mantri_2026_atlas": CART_MANTRI_2026_STATUS,
        }
    else:
        if not isinstance(data_provenance, Mapping):
            raise ValueError(
                f"data_provenance must be a Mapping or None, got {type(data_provenance).__name__}."
            )
        provenance = dict(data_provenance)

    return CartTargetSafetyCard(
        gene_symbol=gene_sym,
        ensembl_id=ens_id,
        gtex_panel=gtex_panel,
        hpa_panel=hpa_panel,
        opentargets_panel=opentargets_panel,
        disaggregated_risk_flags=dedup_flags,
        scalar_collapse_forbidden=SCALAR_COLLAPSE_FORBIDDEN,
        mantri_2026_status=CART_MANTRI_2026_STATUS,
        data_provenance=provenance,
    )


def _is_card_complete(card: CartTargetSafetyCard) -> bool:
    return (
        card.scalar_collapse_forbidden is True
        and card.mantri_2026_status == CART_MANTRI_2026_STATUS
        and card.gtex_panel.n_tissues_queried > 0
        and len(card.data_provenance) > 0
    )


def _has_gtex_vital_high_flag(card: CartTargetSafetyCard) -> bool:
    return any(flag.startswith("GTEX_VITAL_ORGAN_HIGH:") for flag in card.disaggregated_risk_flags)


def _has_opentargets_liability(card: CartTargetSafetyCard) -> bool:
    return bool(card.opentargets_panel.known_safety_liabilities) or bool(
        card.opentargets_panel.vital_organ_toxicity_flags
    )


def _validate_audit_inputs(
    cards: Sequence[CartTargetSafetyCard],
    expected_gene_symbols: AbstractSet[str] | None,
) -> set[str] | None:
    for idx, card in enumerate(cards):
        if not isinstance(card, CartTargetSafetyCard):
            raise ValueError(
                f"cards[{idx}] must be CartTargetSafetyCard, got {type(card).__name__}."
            )
    if expected_gene_symbols is None:
        return None
    if not isinstance(expected_gene_symbols, AbstractSet):
        raise ValueError(
            f"expected_gene_symbols must be a set/frozenset or None, "
            f"got {type(expected_gene_symbols).__name__}."
        )
    return {
        _require_non_empty_str(sym, "expected_gene_symbols item").upper()
        for sym in expected_gene_symbols
    }


def audit_cart_safety_cards(
    cards: Sequence[CartTargetSafetyCard],
    *,
    expected_gene_symbols: AbstractSet[str] | None = None,
) -> CartSafetyAuditSummary:
    """Audit all safety cards for completeness, `scalar_collapse_forbidden == True`, and provenance."""
    expected_upper = _validate_audit_inputs(cards, expected_gene_symbols)

    n_audited = len(cards)
    n_complete = sum(1 for card in cards if _is_card_complete(card))
    all_forbidden = all(card.scalar_collapse_forbidden is True for card in cards)
    n_gtex_flagged = sum(1 for card in cards if _has_gtex_vital_high_flag(card))
    n_hpa_membrane = sum(1 for card in cards if card.hpa_panel.plasma_membrane_confirmed)
    n_ot_flagged = sum(1 for card in cards if _has_opentargets_liability(card))

    if expected_upper is not None:
        observed_upper = {card.gene_symbol.strip().upper() for card in cards}
        coverage_ok = len(expected_upper) > 0 and expected_upper.issubset(observed_upper)
    else:
        coverage_ok = n_audited > 0

    all_mantri_ok = all(card.mantri_2026_status == CART_MANTRI_2026_STATUS for card in cards)
    passed = (
        n_audited > 0
        and n_complete == n_audited
        and all_forbidden
        and all_mantri_ok
        and coverage_ok
    )

    return CartSafetyAuditSummary(
        n_targets_audited=n_audited,
        n_complete_cards=n_complete,
        all_scalar_collapse_forbidden=all_forbidden,
        n_gtex_vital_organ_flagged=n_gtex_flagged,
        n_hpa_membrane_confirmed=n_hpa_membrane,
        n_opentargets_liability_flagged=n_ot_flagged,
        mantri_2026_status=CART_MANTRI_2026_STATUS,
        passed=passed,
    )


def cart_safety_card_to_dict(card: CartTargetSafetyCard) -> dict[str, object]:
    """Serialize a `CartTargetSafetyCard` to a JSON-compatible dictionary."""
    if not isinstance(card, CartTargetSafetyCard):
        raise ValueError(f"card must be CartTargetSafetyCard, got {type(card).__name__}.")
    return {
        "gene_symbol": card.gene_symbol,
        "ensembl_id": card.ensembl_id,
        "gtex_panel": {
            "gtex_version": card.gtex_panel.gtex_version,
            "n_tissues_queried": card.gtex_panel.n_tissues_queried,
            "vital_organ_tpms": dict(card.gtex_panel.vital_organ_tpms),
            "vital_organ_max_tpm": card.gtex_panel.vital_organ_max_tpm,
            "vital_organ_top_tissue": card.gtex_panel.vital_organ_top_tissue,
            "all_tissue_max_tpm": card.gtex_panel.all_tissue_max_tpm,
            "all_tissue_median_tpm": card.gtex_panel.all_tissue_median_tpm,
            "n_tissues_above_1tpm": card.gtex_panel.n_tissues_above_1tpm,
            "n_vital_tissues_above_1tpm": card.gtex_panel.n_vital_tissues_above_1tpm,
        },
        "hpa_panel": {
            "subcellular_locations": list(card.hpa_panel.subcellular_locations),
            "plasma_membrane_confirmed": card.hpa_panel.plasma_membrane_confirmed,
            "secreted_annotated": card.hpa_panel.secreted_annotated,
            "rna_tissue_specificity": card.hpa_panel.rna_tissue_specificity,
            "ihc_vital_organ_high_tissues": list(card.hpa_panel.ihc_vital_organ_high_tissues),
        },
        "opentargets_panel": {
            "ensembl_id": card.opentargets_panel.ensembl_id,
            "antibody_tractable": card.opentargets_panel.antibody_tractable,
            "clinical_max_phase": card.opentargets_panel.clinical_max_phase,
            "known_safety_liabilities": list(card.opentargets_panel.known_safety_liabilities),
            "vital_organ_toxicity_flags": list(card.opentargets_panel.vital_organ_toxicity_flags),
            "genetic_constraint_loeuf": card.opentargets_panel.genetic_constraint_loeuf,
        },
        "disaggregated_risk_flags": list(card.disaggregated_risk_flags),
        "scalar_collapse_forbidden": card.scalar_collapse_forbidden,
        "mantri_2026_status": card.mantri_2026_status,
        "data_provenance": dict(card.data_provenance),
    }
