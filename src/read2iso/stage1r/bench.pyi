"""Public interface stub for `read2iso.stage1r.bench` (`M11-T1`, `D038`).

Governs verified `IsoPerturbBench` dataset accession provenance, multi-axis zero-leakage
splitting (`D037` chromosomes/M02 reporting genes + `CellGemma §M.2.3` cell lines,
perturbations, and MoA families), and cryptographic SHA-256 manifest receipts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

AccessStatus = Literal["PUBLIC_VERIFIED", "CONTROLLED_ACCESS", "EMBARGOED_OR_PENDING"]
SplitRole = Literal["train", "val", "test", "confirmation_locked"]

FORBIDDEN_LEAK_COLUMNS: frozenset[str]
CONFIRMATION_CHROMOSOMES: frozenset[str]

@dataclass(frozen=True)
class DatasetRecord:
    """Primary-source verified metadata for one cohort in `IsoPerturbBench`.

    Invariants:
        - `cohort_id`, `title`, `citation_id`, and `license_note` must be non-empty.
        - `accessions` must be non-empty when `access_status == "PUBLIC_VERIFIED"`.
        - `platforms` must be non-empty and sorted deduplicated canonical platform tags.
        - `n_samples >= 0`, `n_perturbations >= 0`.
    """

    cohort_id: str
    title: str
    citation_id: str
    access_status: AccessStatus
    accessions: tuple[str, ...]
    repository: str
    platforms: tuple[str, ...]
    modalities: tuple[str, ...]
    organism: str
    n_samples: int
    n_perturbations: int
    license_note: str
    provenance_url: str
    notes: str = ...

@dataclass(frozen=True)
class PerturbationSample:
    """One experimental unit (sample or cell-perturbation group) indexed for splitting.

    Invariants:
        - `sample_id`, `cohort_id`, `cell_context`, `perturbation_id`, `moa_family`, and `platform` must be non-empty.
        - `chromosomes` contains normalized contig names (e.g., `"chr8"`).
        - `gene_ids` contains Ensembl or canonical gene symbols associated with targeted/evaluated loci.
        - `metadata_columns` lists tabular feature column names attached to this sample (audited against `FORBIDDEN_LEAK_COLUMNS`).
    """

    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    platform: str
    chromosomes: tuple[str, ...] = ...
    gene_ids: tuple[str, ...] = ...
    is_control: bool = ...
    metadata_columns: tuple[str, ...] = ...

@dataclass(frozen=True)
class SplitPolicy:
    """Multi-axis isolation rules enforcing `D037` + `CellGemma §M.2.3`.

    Attributes:
        confirmation_chromosomes: Chromosomes unconditionally locked to `confirmation_locked` (default `chr8, chr9, chr18`).
        reporting_gene_ids: Locked `M02` reporting genes forced to `confirmation_locked`.
        heldout_cell_contexts: Cell lines/tissues reserved exclusively for `test` (zero overlap with `train`/`val`).
        heldout_perturbations: Perturbation IDs reserved exclusively for `test`.
        heldout_moa_families: Mechanism-of-action / RBP families reserved exclusively for `test`.
        val_fraction: Fraction of eligible non-heldout groups routed deterministically to `val` (`0.0 <= val_fraction < 0.5`).
        seed: Deterministic integer seed for hash-based group routing.
        allow_training_on_eval_only_outputs: Must remain `False` (`D037`/`D038` licensing guard).
    """

    confirmation_chromosomes: frozenset[str] = ...
    reporting_gene_ids: frozenset[str] = ...
    heldout_cell_contexts: frozenset[str] = ...
    heldout_perturbations: frozenset[str] = ...
    heldout_moa_families: frozenset[str] = ...
    val_fraction: float = ...
    seed: int = ...
    allow_training_on_eval_only_outputs: bool = ...

@dataclass(frozen=True)
class SplitAssignment:
    """Deterministic split label assigned to one `PerturbationSample`."""

    sample_id: str
    role: SplitRole
    reason: str

@dataclass(frozen=True)
class LeakageReport:
    """Audit verdict verifying zero cross-split contamination and zero leak columns."""

    passed: bool
    violations: tuple[str, ...]
    counts_by_role: Mapping[str, int]

@dataclass(frozen=True)
class IsoPerturbManifest:
    """Immutable versioned registry of verified `IsoPerturbBench` cohorts, samples, and splits."""

    schema_version: str
    created_utc: str
    datasets: tuple[DatasetRecord, ...]
    samples: tuple[PerturbationSample, ...]
    policy: SplitPolicy
    assignments: tuple[SplitAssignment, ...]
    manifest_sha256: str
    sdk_audit: Mapping[str, str] = ...

def build_split_assignments(
    samples: Sequence[PerturbationSample],
    policy: SplitPolicy,
) -> tuple[SplitAssignment, ...]:
    """Deterministically assign every sample to `train`, `val`, `test`, or `confirmation_locked`.

    Precedence:
        1. Any sample touching `policy.confirmation_chromosomes` or `policy.reporting_gene_ids` -> `confirmation_locked`.
        2. Any sample matching `heldout_cell_contexts`, `heldout_perturbations`, or `heldout_moa_families` -> `test`.
        3. Remaining non-control perturbation groups are deterministically hashed by `(moa_family, perturbation_id, seed)`
           so no non-control `(moa_family, perturbation_id)` splits across `train` and `val`.

    Raises:
        ValueError: Duplicate `sample_id`, forbidden metadata leak column present, or `policy.allow_training_on_eval_only_outputs` is `True`.
    """
    ...

def audit_no_leakage(
    samples: Sequence[PerturbationSample],
    assignments: Sequence[SplitAssignment],
    policy: SplitPolicy,
) -> LeakageReport:
    """Verify strict multi-axis zero leakage across all assignments and metadata columns.

    Checks:
        - Exact 1-to-1 coverage of `samples` by `assignments` (no duplicates, no missing IDs).
        - Zero `FORBIDDEN_LEAK_COLUMNS` in any sample's `metadata_columns`.
        - Zero `confirmation_chromosomes` or `reporting_gene_ids` assigned outside `confirmation_locked`.
        - Zero overlap of `heldout_cell_contexts`, `heldout_perturbations`, or `heldout_moa_families` with `train` or `val`.
        - Zero overlap of non-control `(moa_family, perturbation_id)` groups between `train` and `val`/`test`.
    """
    ...

def compute_manifest_sha256(
    schema_version: str,
    datasets: Sequence[DatasetRecord],
    samples: Sequence[PerturbationSample],
    policy: SplitPolicy,
    assignments: Sequence[SplitAssignment],
    sdk_audit: Mapping[str, str] | None = None,
) -> str:
    """Compute canonical deterministic SHA-256 hex digest over sorted JSON serialization (excluding timestamp & digest field)."""
    ...

def save_manifest(path: str | Path, manifest: IsoPerturbManifest) -> str:
    """Persist `IsoPerturbManifest` as canonical UTF-8 JSON after verifying `audit_no_leakage` and digest integrity.

    Returns:
        Verified `manifest.manifest_sha256`.

    Raises:
        ValueError: Leakage audit fails or `manifest.manifest_sha256` does not match recomputed digest.
    """
    ...

def load_manifest(path: str | Path) -> IsoPerturbManifest:
    """Load and cryptographically validate an `IsoPerturbManifest` from JSON.

    Raises:
        ValueError: Schema mismatch, invalid field values, leakage violation, or SHA-256 tamper mismatch.
    """
    ...

def verify_manifest_receipt(path: str | Path, expected_sha256: str) -> bool:
    """Return `True` iff the manifest at `path` loads cleanly, passes `audit_no_leakage`, and matches `expected_sha256`."""
    ...
