"""Public interface stub for `read2iso.stage5.cart_safety` (`M18B-T1`, `D038`/`D051`).

Implements disaggregated multi-database CAR-T target safety cards (`CartTargetSafetyCard`):
  - Strictly preserves separate `GTEx v10` (54 tissues, vital-organ breakdown), Human Protein Atlas
    (`HPA` subcellular localization + vital-organ IHC), and `OpenTargets` (antibody tractability,
    clinical max phase, known safety liabilities, genetic constraint) panels.
  - Enforces `scalar_collapse_forbidden = True`: never collapses multi-database safety signals
    into an unvalidated scalar toxicity score.
  - Explicitly discloses `mantri_2026_atlas` as `UNRESOLVED / Controlled-Access`.
  - Zero `AlphaGenome`, `AlphaGenome Atlas`, `AlphaGenome 2`, or `AlphaFold 3` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import Literal

SCALAR_COLLAPSE_FORBIDDEN: Literal[True]
CART_MANTRI_2026_STATUS: Literal["UNRESOLVED / Controlled-Access"]
VITAL_ORGAN_GTEX_TISSUES: tuple[str, ...]
DEFAULT_GTEX_EXPRESSED_TPM_CUTOFF: float
DEFAULT_VITAL_ORGAN_HIGH_TPM_CUTOFF: float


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


@dataclass(frozen=True)
class HpaLocalizationPanel:
    """Disaggregated Human Protein Atlas (`HPA`) subcellular and vital-organ IHC localization panel."""

    subcellular_locations: tuple[str, ...]
    plasma_membrane_confirmed: bool
    secreted_annotated: bool
    rna_tissue_specificity: str
    ihc_vital_organ_high_tissues: tuple[str, ...]


@dataclass(frozen=True)
class OpenTargetsSafetyPanel:
    """Disaggregated `OpenTargets` tractability, clinical-phase, safety-liability, and constraint panel."""

    ensembl_id: str
    antibody_tractable: bool | None
    clinical_max_phase: float | None
    known_safety_liabilities: tuple[str, ...]
    vital_organ_toxicity_flags: tuple[str, ...]
    genetic_constraint_loeuf: float | None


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


def build_gtex_vital_organ_panel(
    tissue_tpms: Mapping[str, float],
    *,
    gtex_version: str = ...,
    expressed_tpm_cutoff: float = ...,
) -> GtexVitalOrganPanel:
    """Summarize raw `GTEx` tissue-median TPM map into a disaggregated vital-organ & 54-tissue panel."""
    ...


def build_cart_safety_card(
    *,
    gene_symbol: str,
    ensembl_id: str,
    gtex_panel: GtexVitalOrganPanel,
    hpa_panel: HpaLocalizationPanel,
    opentargets_panel: OpenTargetsSafetyPanel,
    vital_organ_high_tpm_cutoff: float = ...,
    data_provenance: Mapping[str, str] | None = None,
) -> CartTargetSafetyCard:
    """Assemble a strictly disaggregated `CartTargetSafetyCard` with interpretable categorical flags."""
    ...


def audit_cart_safety_cards(
    cards: Sequence[CartTargetSafetyCard],
    *,
    expected_gene_symbols: AbstractSet[str] | None = None,
) -> CartSafetyAuditSummary:
    """Audit all safety cards for completeness, `scalar_collapse_forbidden == True`, and provenance."""
    ...


def cart_safety_card_to_dict(card: CartTargetSafetyCard) -> dict[str, object]:
    """Serialize a `CartTargetSafetyCard` to a JSON-compatible dictionary."""
    ...
