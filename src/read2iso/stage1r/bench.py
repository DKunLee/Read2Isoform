"""Verified `IsoPerturbBench` dataset registry, leak-free splitting, and SHA-256 receipts (`M11-T1`, `D038`).

Governs primary-source dataset accession provenance, simultaneous multi-axis zero-leakage
splitting (`D037` chromosomes/M02 reporting genes + `CellGemma §M.2.3` cell lines,
perturbations, and MoA families), and canonical cryptographic SHA-256 manifest receipts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

AccessStatus = Literal["PUBLIC_VERIFIED", "CONTROLLED_ACCESS", "EMBARGOED_OR_PENDING"]
SplitRole = Literal["train", "val", "test", "confirmation_locked"]

_VALID_ACCESS_STATUSES: frozenset[str] = frozenset({"PUBLIC_VERIFIED", "CONTROLLED_ACCESS", "EMBARGOED_OR_PENDING"})
_VALID_SPLIT_ROLES: frozenset[str] = frozenset({"train", "val", "test", "confirmation_locked"})

FORBIDDEN_LEAK_COLUMNS: frozenset[str] = frozenset(
    {
        "FL",
        "iso_exp",
        "gene_exp",
        "ratio_exp",
        "min_cov",
        "min_sample_cov",
        "min_cov_pos",
        "sd_cov",
        "ratio_TSS",
    }
)
CONFIRMATION_CHROMOSOMES: frozenset[str] = frozenset({"chr8", "chr9", "chr18"})


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _normalize_chromosome(chrom: str) -> str:
    cleaned = _require_non_empty_str(chrom, "chromosome").strip()
    if cleaned.lower().startswith("chr"):
        return f"chr{cleaned[3:]}"
    return f"chr{cleaned}"


def _is_forbidden_leak_column(col: str) -> bool:
    return col in FORBIDDEN_LEAK_COLUMNS or col.startswith("FL.day")


def _gene_matches_reporting(gene_id: str, reporting_exact: frozenset[str], reporting_ensembl_base: frozenset[str]) -> bool:
    if gene_id in reporting_exact:
        return True
    if gene_id.startswith("ENSG"):
        base = gene_id.split(".", 1)[0]
        return base in reporting_ensembl_base
    return False


def _deterministic_unit_hash(*parts: str | int) -> float:
    payload = "\0".join(str(p) for p in parts).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    value = int.from_bytes(digest[:8], byteorder="big", signed=False)
    return value / float(1 << 64)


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
    notes: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.cohort_id, "cohort_id")
        _require_non_empty_str(self.title, "title")
        _require_non_empty_str(self.citation_id, "citation_id")
        _require_non_empty_str(self.license_note, "license_note")
        if self.access_status not in _VALID_ACCESS_STATUSES:
            raise ValueError(f"Invalid access_status: {self.access_status!r}")
        if not isinstance(self.accessions, tuple):
            raise ValueError("accessions must be a tuple of strings")
        for acc in self.accessions:
            _require_non_empty_str(acc, "accession")
        if self.access_status == "PUBLIC_VERIFIED" and len(self.accessions) == 0:
            raise ValueError(f"accessions must be non-empty when access_status == 'PUBLIC_VERIFIED' (cohort_id={self.cohort_id!r})")
        if not isinstance(self.platforms, tuple) or len(self.platforms) == 0:
            raise ValueError("platforms must be a non-empty tuple of strings")
        for plat in self.platforms:
            _require_non_empty_str(plat, "platform")
        canonical_platforms = tuple(sorted(set(self.platforms)))
        if self.platforms != canonical_platforms:
            raise ValueError(f"platforms must be sorted and deduplicated: got {self.platforms!r}, expected {canonical_platforms!r}")
        if not isinstance(self.modalities, tuple):
            raise ValueError("modalities must be a tuple of strings")
        for mod in self.modalities:
            _require_non_empty_str(mod, "modality")
        if not isinstance(self.repository, str):
            raise ValueError("repository must be a string")
        if not isinstance(self.organism, str):
            raise ValueError("organism must be a string")
        if not isinstance(self.provenance_url, str):
            raise ValueError("provenance_url must be a string")
        if not isinstance(self.notes, str):
            raise ValueError("notes must be a string")
        _require_non_negative_int(self.n_samples, "n_samples")
        _require_non_negative_int(self.n_perturbations, "n_perturbations")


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
    chromosomes: tuple[str, ...] = ()
    gene_ids: tuple[str, ...] = ()
    is_control: bool = False
    metadata_columns: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_non_empty_str(self.sample_id, "sample_id")
        _require_non_empty_str(self.cohort_id, "cohort_id")
        _require_non_empty_str(self.cell_context, "cell_context")
        _require_non_empty_str(self.perturbation_id, "perturbation_id")
        _require_non_empty_str(self.moa_family, "moa_family")
        _require_non_empty_str(self.platform, "platform")
        if not isinstance(self.chromosomes, tuple):
            raise ValueError("chromosomes must be a tuple of strings")
        for chrom in self.chromosomes:
            _require_non_empty_str(chrom, "chromosome")
        if not isinstance(self.gene_ids, tuple):
            raise ValueError("gene_ids must be a tuple of strings")
        for gene_id in self.gene_ids:
            _require_non_empty_str(gene_id, "gene_id")
        if not isinstance(self.is_control, bool):
            raise ValueError("is_control must be a bool")
        if not isinstance(self.metadata_columns, tuple):
            raise ValueError("metadata_columns must be a tuple of strings")
        for col in self.metadata_columns:
            _require_non_empty_str(col, "metadata_column")


@dataclass(frozen=True)
class SplitPolicy:
    """Multi-axis isolation rules enforcing `D037` + `CellGemma §M.2.3`."""

    confirmation_chromosomes: frozenset[str] = CONFIRMATION_CHROMOSOMES
    reporting_gene_ids: frozenset[str] = frozenset()
    heldout_cell_contexts: frozenset[str] = frozenset()
    heldout_perturbations: frozenset[str] = frozenset()
    heldout_moa_families: frozenset[str] = frozenset()
    val_fraction: float = 0.15
    seed: int = 0
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        if isinstance(self.val_fraction, bool) or not isinstance(self.val_fraction, (int, float)):
            raise ValueError("val_fraction must be a float")
        if not math.isfinite(self.val_fraction) or not (0.0 <= float(self.val_fraction) < 0.5):
            raise ValueError(f"val_fraction must satisfy 0.0 <= val_fraction < 0.5, got {self.val_fraction!r}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")
        if not isinstance(self.allow_training_on_eval_only_outputs, bool):
            raise ValueError("allow_training_on_eval_only_outputs must be a bool")
        for chrom in self.confirmation_chromosomes:
            _require_non_empty_str(chrom, "confirmation_chromosome")


@dataclass(frozen=True)
class SplitAssignment:
    """Deterministic split label assigned to one `PerturbationSample`."""

    sample_id: str
    role: SplitRole
    reason: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.sample_id, "sample_id")
        if self.role not in _VALID_SPLIT_ROLES:
            raise ValueError(f"Invalid split role: {self.role!r}")
        _require_non_empty_str(self.reason, "reason")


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
    sdk_audit: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _require_non_empty_str(self.schema_version, "schema_version")
        _require_non_empty_str(self.created_utc, "created_utc")
        _require_non_empty_str(self.manifest_sha256, "manifest_sha256")
        if not isinstance(self.datasets, tuple):
            raise ValueError("datasets must be a tuple of DatasetRecord")
        if not isinstance(self.samples, tuple):
            raise ValueError("samples must be a tuple of PerturbationSample")
        if not isinstance(self.assignments, tuple):
            raise ValueError("assignments must be a tuple of SplitAssignment")


def _prepare_policy_matchers(
    policy: SplitPolicy,
) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
    norm_conf_chroms = frozenset(_normalize_chromosome(c) for c in policy.confirmation_chromosomes)
    reporting_exact = frozenset(policy.reporting_gene_ids)
    reporting_ensembl_base = frozenset(g.split(".", 1)[0] for g in reporting_exact if g.startswith("ENSG"))
    return norm_conf_chroms, reporting_exact, reporting_ensembl_base


def _validate_samples_for_split(samples: Sequence[PerturbationSample]) -> None:
    seen_ids: set[str] = set()
    for sample in samples:
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id: {sample.sample_id!r}")
        seen_ids.add(sample.sample_id)
        for col in sample.metadata_columns:
            if _is_forbidden_leak_column(col):
                raise ValueError(f"Forbidden leak column {col!r} present in sample {sample.sample_id!r}")


def _classify_locked_or_heldout(
    sample: PerturbationSample,
    policy: SplitPolicy,
    norm_conf_chroms: frozenset[str],
    reporting_exact: frozenset[str],
    reporting_ensembl_base: frozenset[str],
) -> SplitAssignment | None:
    hit_chroms = sorted({_normalize_chromosome(c) for c in sample.chromosomes} & norm_conf_chroms)
    if hit_chroms:
        return SplitAssignment(
            sample_id=sample.sample_id,
            role="confirmation_locked",
            reason=f"confirmation_chromosome:{','.join(hit_chroms)}",
        )

    hit_genes = sorted(g for g in sample.gene_ids if _gene_matches_reporting(g, reporting_exact, reporting_ensembl_base))
    if hit_genes:
        return SplitAssignment(
            sample_id=sample.sample_id,
            role="confirmation_locked",
            reason=f"reporting_gene:{','.join(hit_genes)}",
        )

    test_reasons: list[str] = []
    if sample.cell_context in policy.heldout_cell_contexts:
        test_reasons.append(f"heldout_cell_context:{sample.cell_context}")
    if sample.perturbation_id in policy.heldout_perturbations:
        test_reasons.append(f"heldout_perturbation:{sample.perturbation_id}")
    if sample.moa_family in policy.heldout_moa_families:
        test_reasons.append(f"heldout_moa_family:{sample.moa_family}")

    if test_reasons:
        return SplitAssignment(
            sample_id=sample.sample_id,
            role="test",
            reason=";".join(test_reasons),
        )
    return None


def _route_remaining_sample(
    sample: PerturbationSample,
    policy: SplitPolicy,
    test_noncontrol_groups: set[tuple[str, str]],
) -> SplitAssignment:
    if not sample.is_control and (sample.moa_family, sample.perturbation_id) in test_noncontrol_groups:
        return SplitAssignment(
            sample_id=sample.sample_id,
            role="test",
            reason=f"isolated_test_group:{sample.moa_family}/{sample.perturbation_id}",
        )

    if sample.is_control:
        u = _deterministic_unit_hash("control", sample.sample_id, policy.seed)
        role: SplitRole = "val" if u < policy.val_fraction else "train"
        return SplitAssignment(sample_id=sample.sample_id, role=role, reason=f"control_hash_route:seed={policy.seed}")

    u = _deterministic_unit_hash(sample.moa_family, sample.perturbation_id, policy.seed)
    role = "val" if u < policy.val_fraction else "train"
    return SplitAssignment(
        sample_id=sample.sample_id,
        role=role,
        reason=f"group_hash_route:{sample.moa_family}/{sample.perturbation_id}:seed={policy.seed}",
    )


def build_split_assignments(
    samples: Sequence[PerturbationSample],
    policy: SplitPolicy,
) -> tuple[SplitAssignment, ...]:
    """Deterministically assign every sample to `train`, `val`, `test`, or `confirmation_locked`."""
    if policy.allow_training_on_eval_only_outputs:
        raise ValueError("policy.allow_training_on_eval_only_outputs must be False (D037/D038 licensing guard)")

    _validate_samples_for_split(samples)
    norm_conf_chroms, reporting_exact, reporting_ensembl_base = _prepare_policy_matchers(policy)

    # Pass 1 & 2: Identify confirmation_locked and direct test assignments first so that
    # any non-control (moa_family, perturbation_id) group touching test is isolated cleanly.
    preliminary: dict[str, SplitAssignment] = {}
    test_noncontrol_groups: set[tuple[str, str]] = set()

    for sample in samples:
        classified = _classify_locked_or_heldout(sample, policy, norm_conf_chroms, reporting_exact, reporting_ensembl_base)
        if classified is None:
            continue
        preliminary[sample.sample_id] = classified
        if classified.role == "test" and not sample.is_control:
            test_noncontrol_groups.add((sample.moa_family, sample.perturbation_id))

    return tuple(
        preliminary[s.sample_id] if s.sample_id in preliminary else _route_remaining_sample(s, policy, test_noncontrol_groups)
        for s in samples
    )


def _index_samples_and_assignments(
    samples: Sequence[PerturbationSample],
    assignments: Sequence[SplitAssignment],
    violations: list[str],
    counts_by_role: dict[str, int],
) -> tuple[dict[str, PerturbationSample], dict[str, SplitAssignment]]:
    samples_by_id: dict[str, PerturbationSample] = {}
    for sample in samples:
        if sample.sample_id in samples_by_id:
            violations.append(f"Duplicate sample_id in samples: {sample.sample_id!r}")
        else:
            samples_by_id[sample.sample_id] = sample

    assignments_by_id: dict[str, SplitAssignment] = {}
    for assignment in assignments:
        if assignment.role in counts_by_role:
            counts_by_role[assignment.role] += 1
        else:
            violations.append(f"Invalid role {assignment.role!r} for sample {assignment.sample_id!r}")
        if assignment.sample_id in assignments_by_id:
            violations.append(f"Duplicate sample_id in assignments: {assignment.sample_id!r}")
        else:
            assignments_by_id[assignment.sample_id] = assignment

    for sid in sorted(set(samples_by_id) - set(assignments_by_id)):
        violations.append(f"Missing assignment for sample_id {sid!r}")
    for sid in sorted(set(assignments_by_id) - set(samples_by_id)):
        violations.append(f"Assignment references unknown sample_id {sid!r}")

    return samples_by_id, assignments_by_id


def _audit_single_sample(
    sample: PerturbationSample,
    assignment: SplitAssignment | None,
    policy: SplitPolicy,
    norm_conf_chroms: frozenset[str],
    reporting_exact: frozenset[str],
    reporting_ensembl_base: frozenset[str],
    violations: list[str],
) -> None:
    for col in sample.metadata_columns:
        if _is_forbidden_leak_column(col):
            violations.append(f"Forbidden leak column {col!r} present in sample {sample.sample_id!r}")

    if assignment is None:
        return

    role = assignment.role
    hit_chroms = sorted({_normalize_chromosome(c) for c in sample.chromosomes} & norm_conf_chroms)
    if hit_chroms and role != "confirmation_locked":
        violations.append(f"Sample {sample.sample_id!r} touches confirmation chromosome(s) {hit_chroms} but is assigned to {role!r}")

    hit_genes = sorted(g for g in sample.gene_ids if _gene_matches_reporting(g, reporting_exact, reporting_ensembl_base))
    if hit_genes and role != "confirmation_locked":
        violations.append(f"Sample {sample.sample_id!r} touches M02 reporting gene(s) {hit_genes} but is assigned to {role!r}")

    if role in {"train", "val"}:
        if sample.cell_context in policy.heldout_cell_contexts:
            violations.append(f"Sample {sample.sample_id!r} uses heldout cell_context {sample.cell_context!r} in {role!r}")
        if sample.perturbation_id in policy.heldout_perturbations:
            violations.append(f"Sample {sample.sample_id!r} uses heldout perturbation_id {sample.perturbation_id!r} in {role!r}")
        if sample.moa_family in policy.heldout_moa_families:
            violations.append(f"Sample {sample.sample_id!r} uses heldout moa_family {sample.moa_family!r} in {role!r}")


def audit_no_leakage(
    samples: Sequence[PerturbationSample],
    assignments: Sequence[SplitAssignment],
    policy: SplitPolicy,
) -> LeakageReport:
    """Verify strict multi-axis zero leakage across all assignments and metadata columns."""
    violations: list[str] = []
    counts_by_role: dict[str, int] = {
        "train": 0,
        "val": 0,
        "test": 0,
        "confirmation_locked": 0,
    }

    if policy.allow_training_on_eval_only_outputs:
        violations.append("policy.allow_training_on_eval_only_outputs must be False (D037/D038 licensing guard)")

    _, assignments_by_id = _index_samples_and_assignments(samples, assignments, violations, counts_by_role)
    norm_conf_chroms, reporting_exact, reporting_ensembl_base = _prepare_policy_matchers(policy)

    noncontrol_groups_by_role: dict[str, set[tuple[str, str]]] = {
        "train": set(),
        "val": set(),
        "test": set(),
        "confirmation_locked": set(),
    }

    for sample in samples:
        assignment = assignments_by_id.get(sample.sample_id)
        _audit_single_sample(sample, assignment, policy, norm_conf_chroms, reporting_exact, reporting_ensembl_base, violations)
        if assignment is not None and not sample.is_control and assignment.role in noncontrol_groups_by_role:
            noncontrol_groups_by_role[assignment.role].add((sample.moa_family, sample.perturbation_id))

    for role_a, role_b in (("train", "val"), ("train", "test"), ("val", "test")):
        for moa_family, perturbation_id in sorted(noncontrol_groups_by_role[role_a] & noncontrol_groups_by_role[role_b]):
            violations.append(f"Non-control group ({moa_family!r}, {perturbation_id!r}) overlaps between {role_a!r} and {role_b!r}")

    return LeakageReport(
        passed=len(violations) == 0,
        violations=tuple(violations),
        counts_by_role=counts_by_role,
    )


def _dataset_to_dict(record: DatasetRecord) -> dict[str, Any]:
    return {
        "cohort_id": record.cohort_id,
        "title": record.title,
        "citation_id": record.citation_id,
        "access_status": record.access_status,
        "accessions": list(record.accessions),
        "repository": record.repository,
        "platforms": list(record.platforms),
        "modalities": list(record.modalities),
        "organism": record.organism,
        "n_samples": record.n_samples,
        "n_perturbations": record.n_perturbations,
        "license_note": record.license_note,
        "provenance_url": record.provenance_url,
        "notes": record.notes,
    }


def _sample_to_dict(sample: PerturbationSample) -> dict[str, Any]:
    return {
        "sample_id": sample.sample_id,
        "cohort_id": sample.cohort_id,
        "cell_context": sample.cell_context,
        "perturbation_id": sample.perturbation_id,
        "moa_family": sample.moa_family,
        "platform": sample.platform,
        "chromosomes": list(sample.chromosomes),
        "gene_ids": list(sample.gene_ids),
        "is_control": sample.is_control,
        "metadata_columns": list(sample.metadata_columns),
    }


def _policy_to_dict(policy: SplitPolicy) -> dict[str, Any]:
    return {
        "confirmation_chromosomes": sorted(policy.confirmation_chromosomes),
        "reporting_gene_ids": sorted(policy.reporting_gene_ids),
        "heldout_cell_contexts": sorted(policy.heldout_cell_contexts),
        "heldout_perturbations": sorted(policy.heldout_perturbations),
        "heldout_moa_families": sorted(policy.heldout_moa_families),
        "val_fraction": float(policy.val_fraction),
        "seed": int(policy.seed),
        "allow_training_on_eval_only_outputs": bool(policy.allow_training_on_eval_only_outputs),
    }


def _assignment_to_dict(assignment: SplitAssignment) -> dict[str, Any]:
    return {
        "sample_id": assignment.sample_id,
        "role": assignment.role,
        "reason": assignment.reason,
    }


def _canonical_payload(
    schema_version: str,
    datasets: Sequence[DatasetRecord],
    samples: Sequence[PerturbationSample],
    policy: SplitPolicy,
    assignments: Sequence[SplitAssignment],
    sdk_audit: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": schema_version,
        "datasets": [_dataset_to_dict(d) for d in datasets],
        "samples": [_sample_to_dict(s) for s in samples],
        "policy": _policy_to_dict(policy),
        "assignments": [_assignment_to_dict(a) for a in assignments],
        "sdk_audit": dict(sorted(sdk_audit.items())) if sdk_audit is not None else {},
    }


def compute_manifest_sha256(
    schema_version: str,
    datasets: Sequence[DatasetRecord],
    samples: Sequence[PerturbationSample],
    policy: SplitPolicy,
    assignments: Sequence[SplitAssignment],
    sdk_audit: Mapping[str, str] | None = None,
) -> str:
    """Compute canonical deterministic SHA-256 hex digest over sorted JSON serialization (excluding timestamp & digest field)."""
    payload = _canonical_payload(
        schema_version=schema_version,
        datasets=datasets,
        samples=samples,
        policy=policy,
        assignments=assignments,
        sdk_audit=sdk_audit,
    )
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def save_manifest(path: str | Path, manifest: IsoPerturbManifest) -> str:
    """Persist `IsoPerturbManifest` as canonical UTF-8 JSON after verifying `audit_no_leakage` and digest integrity."""
    report = audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)
    if not report.passed:
        raise ValueError(f"Cannot save manifest; leakage audit failed: {'; '.join(report.violations)}")

    expected_sha = compute_manifest_sha256(
        schema_version=manifest.schema_version,
        datasets=manifest.datasets,
        samples=manifest.samples,
        policy=manifest.policy,
        assignments=manifest.assignments,
        sdk_audit=manifest.sdk_audit,
    )
    if not hmac.compare_digest(manifest.manifest_sha256, expected_sha):
        raise ValueError(
            f"Manifest SHA-256 mismatch: manifest has {manifest.manifest_sha256!r}, recomputed {expected_sha!r}"
        )

    full_payload = _canonical_payload(
        schema_version=manifest.schema_version,
        datasets=manifest.datasets,
        samples=manifest.samples,
        policy=manifest.policy,
        assignments=manifest.assignments,
        sdk_audit=manifest.sdk_audit,
    )
    full_payload["created_utc"] = manifest.created_utc
    full_payload["manifest_sha256"] = manifest.manifest_sha256

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(full_payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(serialized)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    return manifest.manifest_sha256


def _require_mapping(obj: object, name: str) -> Mapping[str, Any]:
    if not isinstance(obj, Mapping):
        raise ValueError(f"{name} must be a JSON object")
    return obj


def _require_str_tuple(obj: object, name: str) -> tuple[str, ...]:
    if not isinstance(obj, list):
        raise ValueError(f"{name} must be a JSON list")
    for item in obj:
        if not isinstance(item, str):
            raise ValueError(f"All items in {name} must be strings")
    return tuple(obj)


def _require_str_frozenset(obj: object, name: str) -> frozenset[str]:
    return frozenset(_require_str_tuple(obj, name))


def load_manifest(path: str | Path) -> IsoPerturbManifest:
    """Load and cryptographically validate an `IsoPerturbManifest` from JSON."""
    in_path = Path(path)
    try:
        raw_text = in_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read or parse manifest JSON at {in_path}: {exc}") from exc

    root = _require_mapping(data, "manifest")
    required_keys = {"schema_version", "created_utc", "datasets", "samples", "policy", "assignments", "manifest_sha256"}
    missing = sorted(required_keys - set(root.keys()))
    if missing:
        raise ValueError(f"Manifest JSON missing required key(s): {missing}")

    try:
        raw_datasets = root["datasets"]
        if not isinstance(raw_datasets, list):
            raise ValueError("datasets must be a JSON list")
        datasets: list[DatasetRecord] = []
        for idx, item in enumerate(raw_datasets):
            d = _require_mapping(item, f"datasets[{idx}]")
            datasets.append(
                DatasetRecord(
                    cohort_id=d["cohort_id"],
                    title=d["title"],
                    citation_id=d["citation_id"],
                    access_status=d["access_status"],
                    accessions=_require_str_tuple(d["accessions"], f"datasets[{idx}].accessions"),
                    repository=d["repository"],
                    platforms=_require_str_tuple(d["platforms"], f"datasets[{idx}].platforms"),
                    modalities=_require_str_tuple(d["modalities"], f"datasets[{idx}].modalities"),
                    organism=d["organism"],
                    n_samples=d["n_samples"],
                    n_perturbations=d["n_perturbations"],
                    license_note=d["license_note"],
                    provenance_url=d["provenance_url"],
                    notes=d.get("notes", ""),
                )
            )

        raw_samples = root["samples"]
        if not isinstance(raw_samples, list):
            raise ValueError("samples must be a JSON list")
        samples: list[PerturbationSample] = []
        for idx, item in enumerate(raw_samples):
            s = _require_mapping(item, f"samples[{idx}]")
            samples.append(
                PerturbationSample(
                    sample_id=s["sample_id"],
                    cohort_id=s["cohort_id"],
                    cell_context=s["cell_context"],
                    perturbation_id=s["perturbation_id"],
                    moa_family=s["moa_family"],
                    platform=s["platform"],
                    chromosomes=_require_str_tuple(s.get("chromosomes", []), f"samples[{idx}].chromosomes"),
                    gene_ids=_require_str_tuple(s.get("gene_ids", []), f"samples[{idx}].gene_ids"),
                    is_control=s.get("is_control", False),
                    metadata_columns=_require_str_tuple(s.get("metadata_columns", []), f"samples[{idx}].metadata_columns"),
                )
            )

        p = _require_mapping(root["policy"], "policy")
        policy = SplitPolicy(
            confirmation_chromosomes=_require_str_frozenset(p["confirmation_chromosomes"], "policy.confirmation_chromosomes"),
            reporting_gene_ids=_require_str_frozenset(p["reporting_gene_ids"], "policy.reporting_gene_ids"),
            heldout_cell_contexts=_require_str_frozenset(p["heldout_cell_contexts"], "policy.heldout_cell_contexts"),
            heldout_perturbations=_require_str_frozenset(p["heldout_perturbations"], "policy.heldout_perturbations"),
            heldout_moa_families=_require_str_frozenset(p["heldout_moa_families"], "policy.heldout_moa_families"),
            val_fraction=p["val_fraction"],
            seed=p["seed"],
            allow_training_on_eval_only_outputs=p["allow_training_on_eval_only_outputs"],
        )

        raw_assignments = root["assignments"]
        if not isinstance(raw_assignments, list):
            raise ValueError("assignments must be a JSON list")
        assignments: list[SplitAssignment] = []
        for idx, item in enumerate(raw_assignments):
            a = _require_mapping(item, f"assignments[{idx}]")
            assignments.append(
                SplitAssignment(
                    sample_id=a["sample_id"],
                    role=a["role"],
                    reason=a["reason"],
                )
            )

        raw_sdk_audit = root.get("sdk_audit", {})
        sdk_audit_map = _require_mapping(raw_sdk_audit, "sdk_audit")
        sdk_audit: dict[str, str] = {}
        for k, v in sdk_audit_map.items():
            if not isinstance(k, str) or not isinstance(v, str):
                raise ValueError("sdk_audit must map strings to strings")
            sdk_audit[k] = v

        manifest = IsoPerturbManifest(
            schema_version=root["schema_version"],
            created_utc=root["created_utc"],
            datasets=tuple(datasets),
            samples=tuple(samples),
            policy=policy,
            assignments=tuple(assignments),
            manifest_sha256=root["manifest_sha256"],
            sdk_audit=sdk_audit,
        )
    except KeyError as exc:
        raise ValueError(f"Manifest JSON missing required nested key: {exc}") from exc
    except TypeError as exc:
        raise ValueError(f"Manifest JSON has invalid field type: {exc}") from exc

    expected_sha = compute_manifest_sha256(
        schema_version=manifest.schema_version,
        datasets=manifest.datasets,
        samples=manifest.samples,
        policy=manifest.policy,
        assignments=manifest.assignments,
        sdk_audit=manifest.sdk_audit,
    )
    if not hmac.compare_digest(manifest.manifest_sha256, expected_sha):
        raise ValueError(
            f"Manifest SHA-256 tamper mismatch: expected {expected_sha!r}, got {manifest.manifest_sha256!r}"
        )

    report = audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)
    if not report.passed:
        raise ValueError(f"Loaded manifest failed leakage audit: {'; '.join(report.violations)}")

    return manifest


def verify_manifest_receipt(path: str | Path, expected_sha256: str) -> bool:
    """Return `True` iff the manifest at `path` loads cleanly, passes `audit_no_leakage`, and matches `expected_sha256`."""
    if not isinstance(expected_sha256, str) or not expected_sha256:
        return False
    try:
        manifest = load_manifest(path)
    except (OSError, ValueError):
        return False
    return hmac.compare_digest(manifest.manifest_sha256, expected_sha256)
