"""Public interface stub for `read2iso.stage1r.store` (`M12-T3`, `D038`).

Builds, receipts, and audits the frozen leak-free `IsoPerturbBench v1` store
(`data/isoperturbbench_v1/` + tracked `reports/m12-isoperturbbench-v1-manifest.json`),
enforcing split-isolated directory partitioning (`train/`, `val/`, `test/`,
`confirmation_locked/`), SHA-256 shard integrity, `D037` `chr8/9/18` + `20` `M02`
reporting isolation, `CRISPore-seq` `MDA-MB-231` provenance, and `NanoNASC-seq`
`PUBLIC_VERIFIED` status.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage1r.bench import IsoPerturbManifest, LeakageReport, SplitRole

STORE_SCHEMA_VERSION: str
StoreShardKind = Literal["likelihoods_npz", "count_matrix", "catalog_gtf", "metadata_json"]

@dataclass(frozen=True)
class StoreShardRecord:
    """Immutable index entry for one split-isolated artifact inside `IsoPerturbBench v1`."""

    shard_id: str
    sample_id: str
    cohort_id: str
    role: SplitRole
    platform: str
    relative_path: str
    sha256: str
    size_bytes: int
    n_genes: int
    n_reads: int
    kind: StoreShardKind

@dataclass(frozen=True)
class StoreBuildResult:
    """Receipt returned by `build_isoperturbbench_v1_store`."""

    store_root: Path
    manifest_path: Path
    manifest_sha256: str
    store_index_sha256: str
    shards: tuple[StoreShardRecord, ...]
    leakage_report: LeakageReport
    counts_by_role: Mapping[str, int]

@dataclass(frozen=True)
class StoreIntegrityReport:
    """Audit verdict returned by `verify_isoperturbbench_v1_store`."""

    passed: bool
    manifest_valid: bool
    leakage_passed: bool
    shards_checked: int
    missing_shards: tuple[str, ...]
    corrupted_shards: tuple[str, ...]
    role_directory_violations: tuple[str, ...]
    violations: tuple[str, ...]

def compute_file_sha256(path: str | Path) -> str:
    """Stream-compute lowercase hexadecimal SHA-256 digest of an existing file."""
    ...

def validate_store_manifest_updates(manifest: IsoPerturbManifest) -> tuple[str, ...]:
    """Validate `M12` provenance and zero-leakage requirements on an `IsoPerturbManifest`.

    Checks:
        - `audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)` passes with `0` violations.
        - `manifest.policy.allow_training_on_eval_only_outputs` is `False`.
        - Every `crispore_seq` sample uses real cell context `"MDA-MB-231"` (no `"HEK293T"` placeholder).
        - `nanonasc_seq` dataset record has `access_status == "PUBLIC_VERIFIED"` and includes
          `PRJNA1103155`, `GSE269100`, `GSE268768`, and `10.5281/zenodo.12797949`.

    Returns:
        Tuple of human-readable violation messages (empty tuple iff all checks pass).
    """
    ...

def build_isoperturbbench_v1_store(
    manifest: IsoPerturbManifest,
    sample_artifacts: Mapping[str, Sequence[tuple[Path, StoreShardKind, int, int]]],
    store_root: str | Path,
    manifest_output_path: str | Path,
    *,
    copy_files: bool = ...,
) -> StoreBuildResult:
    """Build and freeze the split-isolated `IsoPerturbBench v1` store with SHA-256 receipts.

    Layout:
        - `<store_root>/<role>/<cohort_id>/<sample_id>/<filename>`
        - `<store_root>/store_index.json`
        - `<manifest_output_path>` (saved via `read2iso.stage1r.bench.save_manifest`)

    Raises:
        ValueError: Any `validate_store_manifest_updates` violation, unknown `sample_id` in
            `sample_artifacts`, missing source artifact file, or invalid gene/read counts.
    """
    ...

def verify_isoperturbbench_v1_store(
    store_root: str | Path,
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> StoreIntegrityReport:
    """Verify manifest integrity, zero split leakage, role-directory isolation, and every shard SHA-256."""
    ...

def iter_split_shards(
    store_root: str | Path,
    *,
    allowed_roles: frozenset[SplitRole],
) -> tuple[StoreShardRecord, ...]:
    """Return store shards belonging strictly to `allowed_roles` after verifying `store_index.json`.

    Raises:
        ValueError: Empty `allowed_roles`, invalid role name, or mixing `"train"` with `"confirmation_locked"`.
    """
    ...
