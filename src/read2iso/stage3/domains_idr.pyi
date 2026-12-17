"""Public interface stub for `read2iso.stage3.domains_idr` (`M15-T1`, `D037`/`D038`/`D044`).

Annotates coding exons with reviewed human `UniProtKB` / `InterPro` rigid domains, `AFDB` pLDDT
structural confidence, `HPA` membrane/subcellular localization, and `Disordered` IDRs, and
enforces:
  1. Strict IDR safety audit (`>= 95%` rigid-domain > IDR disruption ordering on real UniProt entries).
  2. Fail-closed MIT-licensed `Boltz-2` co-folding `ipTM` safety gate rejecting `AlphaFold 3` /
     eval-only models, low-pLDDT/disordered interfaces (`pLDDT < 70` or `IDR overlap > 50%`),
     and ungrounded protein–RNA decoys.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from read2iso.stage2.guards import OpenWeightLicenseRegistry

DEFAULT_RIGID_PLDDT_MIN: float
DEFAULT_MAX_IDR_OVERLAP_FRACTION: float
DEFAULT_MIN_BOLTZ2_IPTM: float
APPROVED_COFOLDING_MODEL_ID: str
APPROVED_COFOLDING_LICENSE: str

AnnotationSource = Literal["uniprot", "interpro", "afdb", "hpa"]
RegionKind = Literal[
    "rigid_domain",
    "idr",
    "transmembrane",
    "signal_peptide",
    "binding_site",
    "other",
]
SubcellularCompartment = Literal[
    "nuclear",
    "cytoplasmic",
    "membrane",
    "secreted",
    "mitochondrial",
    "other",
    "unknown",
]
CofoldGateVerdict = Literal[
    "ALLOW_BOLTZ2",
    "BLOCK_IDR_OVERLAP",
    "BLOCK_LOW_PLDDT",
    "BLOCK_PROTEIN_RNA_DECOY",
    "BLOCK_EVAL_ONLY_MODEL",
    "BLOCK_LOW_IPTM",
    "BLOCK_INVALID_INPUT",
]


@dataclass(frozen=True)
class ProteinRegionAnnotation:
    """One 1-based closed amino-acid structural or functional region annotation on a canonical protein.

    Invariants:
        - `1 <= aa_start <= aa_end`.
        - When `mean_plddt` is not `None`, `0.0 <= mean_plddt <= 100.0`.
    """

    region_id: str
    name: str
    kind: RegionKind
    source: AnnotationSource
    aa_start: int
    aa_end: int
    mean_plddt: float | None = ...
    is_interface_core: bool = ...

    def length(self) -> int:
        """Return region length in amino acids (`aa_end - aa_start + 1 >= 1`)."""
        ...


@dataclass(frozen=True)
class GeneStructuralProfile:
    """Canonical `UniProtKB` / `InterPro` / `AFDB` / `HPA` structural profile for one human gene."""

    gene_id: str
    gene_symbol: str
    uniprot_accession: str
    canonical_aa_length: int
    regions: tuple[ProteinRegionAnnotation, ...]
    hpa_compartments: tuple[SubcellularCompartment, ...] = ...
    is_membrane_protein: bool = ...
    mean_afdb_plddt: float | None = ...


@dataclass(frozen=True)
class IsoformStructuralDelta:
    """Bounded `[0, 1]` structural retention & disruption summary for one expressed isoform.

    Invariants:
        - All retention & disruption fractions lie strictly in `[0.0, 1.0]`.
        - `rigid_domain_disruption == 1.0 - rigid_domain_retention` (within float tol).
        - `idr_disruption == 1.0 - idr_retention` (within float tol).
        - `structural_disruption_score` lies in `[0.0, 1.0]` and weights rigid domains and
          binding sites strictly more strongly than IDRs so equal-fraction rigid-domain loss
          strictly dominates IDR loss.
    """

    gene_id: str
    transcript_id: str
    canonical_aa_length: int
    isoform_aa_length: int
    retained_aa_intervals: tuple[tuple[int, int], ...]
    rigid_domain_retention: float
    idr_retention: float
    transmembrane_retention: float
    binding_site_retention: float
    rigid_domain_disruption: float
    idr_disruption: float
    membrane_topology_switched: bool
    mean_retained_plddt: float
    structural_disruption_score: float


@dataclass(frozen=True)
class IdrSafetyAuditReport:
    """Audit verifying rigid-domain excision scores strictly above equal-fraction IDR excision."""

    n_proteins_tested: int
    n_ordered_pairs_passed: int
    pass_rate: float
    min_margin: float
    mean_margin: float
    passed: bool
    threshold: float


@dataclass(frozen=True)
class Boltz2CofoldSafetyConfig:
    """Fail-closed structural & licensing safety thresholds for selective MIT-licensed `Boltz-2` co-folding."""

    model_id: str = ...
    min_plddt: float = ...
    max_idr_overlap_fraction: float = ...
    min_structured_aa: int = ...
    min_expected_iptm: float = ...
    require_grounded_rna_motif: bool = ...
    allow_eval_only_models: bool = ...


@dataclass(frozen=True)
class Boltz2CandidateInterface:
    """Candidate novel/cryptic interface submitted to the fail-closed `Boltz-2` co-folding gate."""

    candidate_id: str
    gene_a: str
    gene_b: str
    transcript_a: str
    transcript_b: str | None
    sequence_a: str
    sequence_b_or_rna: str
    interaction_type: Literal["protein_protein", "protein_rna"]
    interface_mean_plddt: float
    interface_idr_overlap_fraction: float
    has_experimental_rna_binding_support: bool = ...
    model_id: str = ...
    observed_iptm: float | None = ...


@dataclass(frozen=True)
class Boltz2GateDecision:
    """Fail-closed safety gate decision and MIT-licensed `Boltz-2` YAML payload (when allowed)."""

    candidate_id: str
    allowed: bool
    verdict: CofoldGateVerdict
    reason: str
    yaml_payload: str | None


def compute_isoform_structural_delta(
    profile: GeneStructuralProfile,
    transcript_id: str,
    retained_aa_intervals: Sequence[tuple[int, int]],
    *,
    is_ptc_nmd: bool = ...,
    survival_prob: float = ...,
) -> IsoformStructuralDelta:
    """Project retained coding intervals onto a `GeneStructuralProfile` to compute bounded structural deltas."""
    ...


def run_idr_safety_audit(
    profiles: Sequence[GeneStructuralProfile],
    *,
    pass_threshold: float = ...,
) -> IdrSafetyAuditReport:
    """Audit rigid-domain > IDR disruption ordering across proteins containing both region kinds."""
    ...


def build_boltz2_yaml_spec(candidate: Boltz2CandidateInterface) -> str:
    """Render a deterministic MIT-licensed `Boltz-2` YAML input specification for an approved interface."""
    ...


def gate_boltz2_cofolding_candidate(
    candidate: Boltz2CandidateInterface,
    *,
    config: Boltz2CofoldSafetyConfig | None = None,
    license_registry: OpenWeightLicenseRegistry | None = None,
) -> Boltz2GateDecision:
    """Apply fail-closed licensing, IDR, pLDDT, protein–RNA decoy, and `ipTM` safety gates for `Boltz-2`."""
    ...
