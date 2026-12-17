"""Split-isolated `IsoPerturbBench v1` store builder, verifier, and reader (`M12-T3`, `D038`).

Builds, receipts, and audits the frozen leak-free `IsoPerturbBench v1` store
(`data/isoperturbbench_v1/` + tracked `reports/m12-isoperturbbench-v1-manifest.json`),
enforcing split-isolated directory partitioning (`train/`, `val/`, `test/`,
`confirmation_locked/`), SHA-256 shard integrity, `D037` `chr8/9/18` + `20` `M02`
reporting isolation, `CRISPore-seq` `MDA-MB-231` provenance, and `NanoNASC-seq`
`PUBLIC_VERIFIED` status.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from read2iso.stage1r.bench import (
    IsoPerturbManifest,
    LeakageReport,
    SplitRole,
    audit_no_leakage,
    compute_manifest_sha256,
    load_manifest,
    save_manifest,
)

STORE_SCHEMA_VERSION: str = "1.0.0"
StoreShardKind = Literal["likelihoods_npz", "count_matrix", "catalog_gtf", "metadata_json"]

_VALID_SPLIT_ROLES: frozenset[str] = frozenset({"train", "val", "test", "confirmation_locked"})
_VALID_SHARD_KINDS: frozenset[str] = frozenset({"likelihoods_npz", "count_matrix", "catalog_gtf", "metadata_json"})
_CRISPORE_COHORT_ID: str = "crispore_seq"
_CRISPORE_REQUIRED_CELL_CONTEXT: str = "MDA-MB-231"
_NANONASC_COHORT_ID: str = "nanonasc_seq"
_NANONASC_REQUIRED_ACCESSIONS: frozenset[str] = frozenset(
    {
        "PRJNA1103155",
        "GSE269100",
        "GSE268768",
        "10.5281/zenodo.12797949",
    }
)
_SHA256_CHUNK_BYTES: int = 1 << 20

__all__ = [
    "STORE_SCHEMA_VERSION",
    "StoreShardKind",
    "StoreShardRecord",
    "StoreBuildResult",
    "StoreIntegrityReport",
    "compute_file_sha256",
    "validate_store_manifest_updates",
    "build_isoperturbbench_v1_store",
    "verify_isoperturbbench_v1_store",
    "iter_split_shards",
]


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value


def _require_non_negative_int(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")
    return value


def _require_safe_path_component(value: str, field_name: str) -> str:
    _require_non_empty_str(value, field_name)
    if value in {".", ".."} or "/" in value or "\\" in value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise ValueError(f"{field_name} contains unsafe path characters: {value!r}")
    return value


def _has_symlink_component(root_path: Path, segments: tuple[str, ...]) -> bool:
    """Return True if any directory component in `segments[:-1]` (including `<role>`) is a symlink."""
    current = root_path
    for seg in segments[:-1]:
        current = current / seg
        if current.is_symlink():
            return True
    return False


def _prune_stale_role_entries(root_path: Path, expected_rel_paths: set[str]) -> None:
    """Remove stale files, symlinks, and empty directories left in role dirs from prior builds."""
    for role_dir_name in sorted(_VALID_SPLIT_ROLES):
        role_dir = root_path / role_dir_name
        if role_dir.is_symlink():
            raise ValueError(f"Role directory must not be a symlink: {role_dir}")
        if not role_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(role_dir, topdown=False, followlinks=False):
            current_dir = Path(dirpath)
            for fname in filenames:
                fpath = current_dir / fname
                rel = fpath.relative_to(root_path).as_posix()
                if rel not in expected_rel_paths:
                    fpath.unlink()
            for dname in dirnames:
                dpath = current_dir / dname
                if dpath.is_symlink():
                    dpath.unlink()
                elif dpath.is_dir() and not any(dpath.iterdir()):
                    dpath.rmdir()


def _validate_relative_shard_path(relative_path: object, expected_role: str) -> tuple[str, ...] | None:
    """Return validated POSIX path segments iff `relative_path` is strictly inside `<expected_role>/` with no traversal."""
    if not isinstance(relative_path, str) or not relative_path:
        return None
    if "\\" in relative_path or "\x00" in relative_path:
        return None
    if relative_path.startswith("/") or relative_path.startswith("~"):
        return None
    parts = tuple(relative_path.split("/"))
    if len(parts) < 2:
        return None
    if any(seg in {"", ".", ".."} for seg in parts):
        return None
    if parts[0] != expected_role:
        return None
    return parts


def _atomic_write_text(out_path: Path, text: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
            tmp_file.write(text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_copy_file(src_path: Path, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and os.path.samefile(src_path, dest_path):
        return
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=dest_path.parent,
            prefix=f".{dest_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            with src_path.open("rb") as src_handle:
                shutil.copyfileobj(src_handle, tmp_file, length=_SHA256_CHUNK_BYTES)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_path, dest_path)
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise


def _link_file(src_path: Path, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() or dest_path.is_symlink():
        if dest_path.exists() and os.path.samefile(src_path, dest_path):
            return
        dest_path.unlink()
    try:
        os.link(src_path, dest_path)
    except OSError as exc:
        if exc.errno == errno.EXDEV:
            dest_path.symlink_to(src_path.resolve())
        else:
            raise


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

    def __post_init__(self) -> None:
        _require_non_empty_str(self.shard_id, "shard_id")
        _require_non_empty_str(self.sample_id, "sample_id")
        _require_non_empty_str(self.cohort_id, "cohort_id")
        if self.role not in _VALID_SPLIT_ROLES:
            raise ValueError(f"Invalid split role: {self.role!r}")
        _require_non_empty_str(self.platform, "platform")
        _require_non_empty_str(self.relative_path, "relative_path")
        _require_non_empty_str(self.sha256, "sha256")
        _require_non_negative_int(self.size_bytes, "size_bytes")
        _require_non_negative_int(self.n_genes, "n_genes")
        _require_non_negative_int(self.n_reads, "n_reads")
        if self.kind not in _VALID_SHARD_KINDS:
            raise ValueError(f"Invalid shard kind: {self.kind!r}")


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


def _shard_to_dict(record: StoreShardRecord) -> dict[str, Any]:
    return {
        "shard_id": record.shard_id,
        "sample_id": record.sample_id,
        "cohort_id": record.cohort_id,
        "role": record.role,
        "platform": record.platform,
        "relative_path": record.relative_path,
        "sha256": record.sha256,
        "size_bytes": record.size_bytes,
        "n_genes": record.n_genes,
        "n_reads": record.n_reads,
        "kind": record.kind,
    }


def _parse_shard_dict(raw: object, idx: int) -> StoreShardRecord:
    if not isinstance(raw, Mapping):
        raise ValueError(f"shards[{idx}] must be a JSON object")
    required = {
        "shard_id",
        "sample_id",
        "cohort_id",
        "role",
        "platform",
        "relative_path",
        "sha256",
        "size_bytes",
        "n_genes",
        "n_reads",
        "kind",
    }
    missing = sorted(required - set(raw.keys()))
    if missing:
        raise ValueError(f"shards[{idx}] missing required key(s): {missing}")
    return StoreShardRecord(
        shard_id=raw["shard_id"],
        sample_id=raw["sample_id"],
        cohort_id=raw["cohort_id"],
        role=raw["role"],
        platform=raw["platform"],
        relative_path=raw["relative_path"],
        sha256=raw["sha256"],
        size_bytes=raw["size_bytes"],
        n_genes=raw["n_genes"],
        n_reads=raw["n_reads"],
        kind=raw["kind"],
    )


def compute_file_sha256(path: str | Path) -> str:
    """Stream-compute lowercase hexadecimal SHA-256 digest of an existing file."""
    file_path = Path(path)
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(_SHA256_CHUNK_BYTES)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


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
    violations: list[str] = []

    leakage_report = audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)
    if not leakage_report.passed:
        violations.extend(leakage_report.violations)

    if manifest.policy.allow_training_on_eval_only_outputs is not False:
        if not any("allow_training_on_eval_only_outputs" in msg for msg in violations):
            violations.append("policy.allow_training_on_eval_only_outputs must be False (D037/D038 licensing guard)")

    for sample in manifest.samples:
        if sample.cohort_id == _CRISPORE_COHORT_ID and sample.cell_context != _CRISPORE_REQUIRED_CELL_CONTEXT:
            violations.append(
                f"crispore_seq sample {sample.sample_id!r} has cell_context={sample.cell_context!r}; "
                f"expected {_CRISPORE_REQUIRED_CELL_CONTEXT!r}"
            )

    nanonasc_records = [d for d in manifest.datasets if d.cohort_id == _NANONASC_COHORT_ID]
    if not nanonasc_records:
        violations.append(f"Missing required {_NANONASC_COHORT_ID!r} dataset record in manifest")
    else:
        for record in nanonasc_records:
            if record.access_status != "PUBLIC_VERIFIED":
                violations.append(
                    f"{_NANONASC_COHORT_ID!r} dataset record has access_status={record.access_status!r}; "
                    "expected 'PUBLIC_VERIFIED'"
                )
            missing_accessions = sorted(_NANONASC_REQUIRED_ACCESSIONS - set(record.accessions))
            if missing_accessions:
                violations.append(
                    f"{_NANONASC_COHORT_ID!r} dataset record missing verified accession(s): "
                    f"{', '.join(missing_accessions)}"
                )

    return tuple(violations)


def build_isoperturbbench_v1_store(
    manifest: IsoPerturbManifest,
    sample_artifacts: Mapping[str, Sequence[tuple[Path, StoreShardKind, int, int]]],
    store_root: str | Path,
    manifest_output_path: str | Path,
    *,
    copy_files: bool = True,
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
    manifest_violations = validate_store_manifest_updates(manifest)
    if manifest_violations:
        raise ValueError(f"Cannot build IsoPerturbBench v1 store; manifest validation failed: {'; '.join(manifest_violations)}")

    expected_manifest_sha = compute_manifest_sha256(
        schema_version=manifest.schema_version,
        datasets=manifest.datasets,
        samples=manifest.samples,
        policy=manifest.policy,
        assignments=manifest.assignments,
        sdk_audit=manifest.sdk_audit,
    )
    if not hmac.compare_digest(manifest.manifest_sha256, expected_manifest_sha):
        raise ValueError(
            f"Manifest SHA-256 mismatch: manifest has {manifest.manifest_sha256!r}, recomputed {expected_manifest_sha!r}"
        )

    samples_by_id = {s.sample_id: s for s in manifest.samples}
    assignments_by_id = {a.sample_id: a for a in manifest.assignments}

    staged_items: list[tuple[SplitRole, str, str, str, str, Path, StoreShardKind, int, int]] = []
    seen_rel_paths: set[str] = set()

    for sample_id, artifacts in sample_artifacts.items():
        if sample_id not in samples_by_id or sample_id not in assignments_by_id:
            raise ValueError(f"Unknown sample_id in sample_artifacts: {sample_id!r}")
        sample = samples_by_id[sample_id]
        role = assignments_by_id[sample_id].role
        _require_safe_path_component(sample.cohort_id, "cohort_id")
        _require_safe_path_component(sample.sample_id, "sample_id")

        for item in artifacts:
            if len(item) != 4:
                raise ValueError(f"Artifact entry for sample {sample_id!r} must be a 4-tuple (path, kind, n_genes, n_reads)")
            raw_src, kind, n_genes, n_reads = item
            src_path = Path(raw_src)
            if not src_path.is_file():
                raise ValueError(f"Missing source artifact file for sample {sample_id!r}: {src_path}")
            if kind not in _VALID_SHARD_KINDS:
                raise ValueError(f"Invalid shard kind {kind!r} for sample {sample_id!r}")
            _require_non_negative_int(n_genes, f"n_genes[{sample_id}]")
            _require_non_negative_int(n_reads, f"n_reads[{sample_id}]")
            filename = _require_safe_path_component(src_path.name, "artifact filename")
            rel_path = f"{role}/{sample.cohort_id}/{sample.sample_id}/{filename}"
            if rel_path in seen_rel_paths:
                raise ValueError(f"Duplicate artifact destination path in store: {rel_path!r}")
            seen_rel_paths.add(rel_path)
            staged_items.append(
                (role, sample.cohort_id, sample.sample_id, filename, sample.platform, src_path, kind, n_genes, n_reads)
            )

    staged_items.sort(key=lambda entry: (entry[0], entry[1], entry[2], entry[3]))

    root_path = Path(store_root)
    manifest_out = Path(manifest_output_path)
    root_path.mkdir(parents=True, exist_ok=True)
    for role_dir in sorted(_VALID_SPLIT_ROLES):
        role_path = root_path / role_dir
        if role_path.is_symlink():
            raise ValueError(f"Role directory must not be a symlink: {role_path}")
        role_path.mkdir(parents=True, exist_ok=True)

    counts_by_role: dict[str, int] = {
        "train": 0,
        "val": 0,
        "test": 0,
        "confirmation_locked": 0,
    }
    shards: list[StoreShardRecord] = []

    for role, cohort_id, sample_id, filename, platform, src_path, kind, n_genes, n_reads in staged_items:
        rel_path = f"{role}/{cohort_id}/{sample_id}/{filename}"
        dest_path = root_path / role / cohort_id / sample_id / filename
        if copy_files:
            _atomic_copy_file(src_path, dest_path)
        else:
            _link_file(src_path, dest_path)
        digest = compute_file_sha256(dest_path)
        size_bytes = dest_path.stat().st_size
        shards.append(
            StoreShardRecord(
                shard_id=rel_path,
                sample_id=sample_id,
                cohort_id=cohort_id,
                role=role,
                platform=platform,
                relative_path=rel_path,
                sha256=digest,
                size_bytes=size_bytes,
                n_genes=n_genes,
                n_reads=n_reads,
                kind=kind,
            )
        )
        counts_by_role[role] += 1

    _prune_stale_role_entries(root_path, seen_rel_paths)

    index_payload = {
        "schema_version": STORE_SCHEMA_VERSION,
        "manifest_sha256": manifest.manifest_sha256,
        "shards": [_shard_to_dict(s) for s in shards],
    }
    index_path = root_path / "store_index.json"
    _atomic_write_text(index_path, json.dumps(index_payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n")
    store_index_sha256 = compute_file_sha256(index_path)

    save_manifest(manifest_out, manifest)
    leakage_report = audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)

    return StoreBuildResult(
        store_root=root_path,
        manifest_path=manifest_out,
        manifest_sha256=manifest.manifest_sha256,
        store_index_sha256=store_index_sha256,
        shards=tuple(shards),
        leakage_report=leakage_report,
        counts_by_role=counts_by_role,
    )


def _check_shard_manifest_alignment(
    shard: StoreShardRecord,
    samples_by_id: Mapping[str, Any],
    assignments_by_id: Mapping[str, Any],
    role_directory_violations: list[str],
    violations: list[str],
) -> None:
    if shard.sample_id not in samples_by_id or shard.sample_id not in assignments_by_id:
        violations.append(f"Shard {shard.shard_id!r} references unknown sample_id {shard.sample_id!r}")
        return
    expected_role = assignments_by_id[shard.sample_id].role
    if shard.role != expected_role:
        role_directory_violations.append(shard.shard_id)
        violations.append(
            f"Shard {shard.shard_id!r} role {shard.role!r} disagrees with manifest assignment {expected_role!r}"
        )
    expected_cohort = samples_by_id[shard.sample_id].cohort_id
    if shard.cohort_id != expected_cohort:
        violations.append(
            f"Shard {shard.shard_id!r} cohort_id {shard.cohort_id!r} disagrees with manifest cohort_id {expected_cohort!r}"
        )


def _check_shard_file_on_disk(
    root_path: Path,
    shard: StoreShardRecord,
    segments: tuple[str, ...],
    missing_shards: list[str],
    corrupted_shards: list[str],
    role_directory_violations: list[str],
    violations: list[str],
) -> None:
    if _has_symlink_component(root_path, segments):
        role_directory_violations.append(shard.shard_id)
        violations.append(f"Shard {shard.shard_id!r} traverses a symlinked directory inside role {shard.role!r}")
        return

    full_path = root_path.joinpath(*segments)
    root_resolved = root_path.resolve()
    role_root_resolved = root_resolved / shard.role

    if full_path.is_symlink():
        target_resolved = full_path.resolve()
        if target_resolved.is_relative_to(root_resolved) and not target_resolved.is_relative_to(role_root_resolved):
            role_directory_violations.append(shard.shard_id)
            violations.append(f"Shard {shard.shard_id!r} symlink escapes role directory {shard.role!r}")
            return
    elif not full_path.resolve().is_relative_to(role_root_resolved):
        role_directory_violations.append(shard.shard_id)
        violations.append(f"Shard {shard.shard_id!r} path escapes role directory {shard.role!r}")
        return

    if not full_path.is_file():
        missing_shards.append(shard.shard_id)
        violations.append(f"Missing shard file for {shard.shard_id!r} at {shard.relative_path!r}")
        return

    actual_size = full_path.stat().st_size
    actual_sha = compute_file_sha256(full_path)
    if actual_size != shard.size_bytes or not hmac.compare_digest(actual_sha, shard.sha256):
        corrupted_shards.append(shard.shard_id)
        violations.append(
            f"Corrupted shard {shard.shard_id!r} ({shard.relative_path!r}): "
            f"expected size={shard.size_bytes}/sha256={shard.sha256}, "
            f"got size={actual_size}/sha256={actual_sha}"
        )


def _scan_unlisted_role_entries(
    root_path: Path,
    indexed_rel_paths: set[str],
    role_directory_violations: list[str],
    violations: list[str],
) -> None:
    """Flag any unlisted files or symlinked directories inside split role directories."""
    for role in sorted(_VALID_SPLIT_ROLES):
        role_dir = root_path / role
        if role_dir.is_symlink():
            role_directory_violations.append(role)
            violations.append(f"Role directory {role!r} must not be a symlink")
            continue
        if not role_dir.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(role_dir, followlinks=False):
            current_dir = Path(dirpath)
            for dname in sorted(dirnames):
                dpath = current_dir / dname
                if dpath.is_symlink():
                    rel_dir = dpath.relative_to(root_path).as_posix()
                    role_directory_violations.append(rel_dir)
                    violations.append(f"Symlinked directory not permitted inside role directory {role!r}: {rel_dir!r}")
            for fname in sorted(filenames):
                fpath = current_dir / fname
                rel_posix = fpath.relative_to(root_path).as_posix()
                if rel_posix not in indexed_rel_paths:
                    role_directory_violations.append(rel_posix)
                    violations.append(f"Unlisted file or symlink inside role directory {role!r}: {rel_posix!r}")


def _load_manifest_for_verify(
    manifest_file: Path,
    expected_manifest_sha256: str | None,
    violations: list[str],
) -> tuple[IsoPerturbManifest | None, bool, bool]:
    try:
        manifest = load_manifest(manifest_file)
    except (OSError, ValueError) as exc:
        violations.append(f"Manifest validation failed: {exc}")
        return None, False, False

    manifest_valid = True
    if expected_manifest_sha256 is not None:
        if not isinstance(expected_manifest_sha256, str) or not hmac.compare_digest(
            manifest.manifest_sha256, expected_manifest_sha256
        ):
            manifest_valid = False
            violations.append(
                f"Manifest SHA-256 mismatch against expected digest: "
                f"expected {expected_manifest_sha256!r}, got {manifest.manifest_sha256!r}"
            )

    update_violations = validate_store_manifest_updates(manifest)
    violations.extend(update_violations)
    return manifest, manifest_valid, len(update_violations) == 0


def _load_index_shards_for_verify(
    root_path: Path,
    manifest: IsoPerturbManifest | None,
    violations: list[str],
) -> list[object] | None:
    index_path = root_path / "store_index.json"
    try:
        raw_index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        violations.append(f"Failed to read or parse store_index.json at {index_path}: {exc}")
        return None

    if not isinstance(raw_index, Mapping):
        violations.append("store_index.json root must be a JSON object")
        return None

    schema_version = raw_index.get("schema_version")
    if schema_version != STORE_SCHEMA_VERSION:
        violations.append(
            f"store_index.json schema_version mismatch: expected {STORE_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    index_manifest_sha = raw_index.get("manifest_sha256")
    if not isinstance(index_manifest_sha, str) or not index_manifest_sha:
        violations.append("store_index.json missing valid manifest_sha256")
    elif manifest is not None and not hmac.compare_digest(index_manifest_sha, manifest.manifest_sha256):
        violations.append(
            f"store_index.json manifest_sha256 ({index_manifest_sha!r}) does not match "
            f"manifest.manifest_sha256 ({manifest.manifest_sha256!r})"
        )

    if manifest is not None:
        expected_index_sha = manifest.sdk_audit.get("store_index_sha256")
        if expected_index_sha is not None:
            actual_index_sha = compute_file_sha256(index_path)
            if not hmac.compare_digest(actual_index_sha, expected_index_sha):
                violations.append(
                    f"store_index.json SHA-256 mismatch against manifest.sdk_audit: "
                    f"expected {expected_index_sha!r}, got {actual_index_sha!r}"
                )

    raw_shards = raw_index.get("shards")
    if not isinstance(raw_shards, list):
        violations.append("store_index.json 'shards' must be a JSON list")
        return None
    if manifest is not None and len(manifest.samples) > 0 and len(raw_shards) == 0:
        violations.append("store_index.json contains 0 shards for non-empty manifest")
    return raw_shards


def _verify_single_shard_entry(
    idx: int,
    entry: object,
    root_path: Path,
    manifest: IsoPerturbManifest | None,
    samples_by_id: Mapping[str, Any],
    assignments_by_id: Mapping[str, Any],
    seen_shard_ids: set[str],
    seen_rel_paths: set[str],
    missing_shards: list[str],
    corrupted_shards: list[str],
    role_directory_violations: list[str],
    violations: list[str],
) -> None:
    try:
        shard = _parse_shard_dict(entry, idx)
    except ValueError as exc:
        entry_id = entry.get("shard_id", f"shards[{idx}]") if isinstance(entry, Mapping) else f"shards[{idx}]"
        if isinstance(entry, Mapping):
            raw_role = entry.get("role")
            if isinstance(raw_role, str) and raw_role in _VALID_SPLIT_ROLES:
                if _validate_relative_shard_path(entry.get("relative_path"), raw_role) is None:
                    role_directory_violations.append(str(entry_id))
        violations.append(f"Malformed shard entry {entry_id!r}: {exc}")
        return

    if shard.shard_id in seen_shard_ids:
        violations.append(f"Duplicate shard_id in store_index.json: {shard.shard_id!r}")
    seen_shard_ids.add(shard.shard_id)

    if shard.relative_path in seen_rel_paths:
        violations.append(f"Duplicate relative_path in store_index.json: {shard.relative_path!r}")
    seen_rel_paths.add(shard.relative_path)

    if manifest is not None:
        _check_shard_manifest_alignment(shard, samples_by_id, assignments_by_id, role_directory_violations, violations)

    segments = _validate_relative_shard_path(shard.relative_path, shard.role)
    if segments is None:
        role_directory_violations.append(shard.shard_id)
        violations.append(
            f"Shard {shard.shard_id!r} relative_path {shard.relative_path!r} violates role directory isolation "
            f"for role {shard.role!r}"
        )
        return

    _check_shard_file_on_disk(
        root_path,
        shard,
        segments,
        missing_shards,
        corrupted_shards,
        role_directory_violations,
        violations,
    )


def verify_isoperturbbench_v1_store(
    store_root: str | Path,
    manifest_path: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> StoreIntegrityReport:
    """Verify manifest integrity, zero split leakage, role-directory isolation, and every shard SHA-256."""
    root_path = Path(store_root)
    violations: list[str] = []
    missing_shards: list[str] = []
    corrupted_shards: list[str] = []
    role_directory_violations: list[str] = []

    manifest, manifest_valid, leakage_passed = _load_manifest_for_verify(
        Path(manifest_path), expected_manifest_sha256, violations
    )
    raw_shards = _load_index_shards_for_verify(root_path, manifest, violations)
    if raw_shards is None:
        return StoreIntegrityReport(
            passed=False,
            manifest_valid=manifest_valid,
            leakage_passed=leakage_passed,
            shards_checked=0,
            missing_shards=(),
            corrupted_shards=(),
            role_directory_violations=(),
            violations=tuple(dict.fromkeys(violations)),
        )

    samples_by_id = {s.sample_id: s for s in manifest.samples} if manifest is not None else {}
    assignments_by_id = {a.sample_id: a for a in manifest.assignments} if manifest is not None else {}
    seen_shard_ids: set[str] = set()
    seen_rel_paths: set[str] = set()

    for idx, entry in enumerate(raw_shards):
        _verify_single_shard_entry(
            idx,
            entry,
            root_path,
            manifest,
            samples_by_id,
            assignments_by_id,
            seen_shard_ids,
            seen_rel_paths,
            missing_shards,
            corrupted_shards,
            role_directory_violations,
            violations,
        )

    _scan_unlisted_role_entries(root_path, seen_rel_paths, role_directory_violations, violations)

    dedup_missing = tuple(dict.fromkeys(missing_shards))
    dedup_corrupted = tuple(dict.fromkeys(corrupted_shards))
    dedup_role_violations = tuple(dict.fromkeys(role_directory_violations))
    dedup_violations = tuple(dict.fromkeys(violations))

    passed = (
        manifest_valid
        and leakage_passed
        and len(dedup_missing) == 0
        and len(dedup_corrupted) == 0
        and len(dedup_role_violations) == 0
        and len(dedup_violations) == 0
    )

    return StoreIntegrityReport(
        passed=passed,
        manifest_valid=manifest_valid,
        leakage_passed=leakage_passed,
        shards_checked=len(raw_shards),
        missing_shards=dedup_missing,
        corrupted_shards=dedup_corrupted,
        role_directory_violations=dedup_role_violations,
        violations=dedup_violations,
    )


def _validate_shard_path_in_store(root_path: Path, root_resolved: Path, shard: StoreShardRecord) -> None:
    segments = _validate_relative_shard_path(shard.relative_path, shard.role)
    if segments is None:
        raise ValueError(
            f"Shard {shard.shard_id!r} relative_path {shard.relative_path!r} violates role directory isolation "
            f"for role {shard.role!r}"
        )
    if _has_symlink_component(root_path, segments):
        raise ValueError(f"Shard {shard.shard_id!r} traverses a symlinked directory inside role {shard.role!r}")
    full_path = root_path.joinpath(*segments)
    role_root_resolved = root_resolved / shard.role
    if full_path.is_symlink():
        target_resolved = full_path.resolve()
        if target_resolved.is_relative_to(root_resolved) and not target_resolved.is_relative_to(role_root_resolved):
            raise ValueError(f"Shard {shard.shard_id!r} symlink escapes role directory {shard.role!r}")
    elif not full_path.resolve().is_relative_to(role_root_resolved):
        raise ValueError(f"Shard {shard.shard_id!r} path escapes role directory {shard.role!r}")


def iter_split_shards(
    store_root: str | Path,
    *,
    allowed_roles: frozenset[SplitRole],
) -> tuple[StoreShardRecord, ...]:
    """Return store shards belonging strictly to `allowed_roles` after verifying `store_index.json`.

    Raises:
        ValueError: Empty `allowed_roles`, invalid role name, or mixing `"train"` with `"confirmation_locked"`.
    """
    if not allowed_roles:
        raise ValueError("allowed_roles must be non-empty")

    role_set = set(allowed_roles)
    invalid_roles = sorted(r for r in role_set if not isinstance(r, str) or r not in _VALID_SPLIT_ROLES)
    if invalid_roles:
        raise ValueError(f"Invalid role(s) in allowed_roles: {invalid_roles}")

    if "train" in role_set and "confirmation_locked" in role_set:
        raise ValueError("allowed_roles must not mix 'train' with 'confirmation_locked' (D037 isolation guard)")

    root_path = Path(store_root)
    index_path = root_path / "store_index.json"
    try:
        raw_index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read or parse store_index.json at {index_path}: {exc}") from exc

    if not isinstance(raw_index, Mapping):
        raise ValueError("store_index.json root must be a JSON object")

    schema_version = raw_index.get("schema_version")
    if schema_version != STORE_SCHEMA_VERSION:
        raise ValueError(
            f"store_index.json schema_version mismatch: expected {STORE_SCHEMA_VERSION!r}, got {schema_version!r}"
        )

    index_manifest_sha = raw_index.get("manifest_sha256")
    if not isinstance(index_manifest_sha, str) or not index_manifest_sha.strip():
        raise ValueError("store_index.json missing valid manifest_sha256")

    raw_shards = raw_index.get("shards")
    if not isinstance(raw_shards, list):
        raise ValueError("store_index.json 'shards' must be a JSON list")

    root_resolved = root_path.resolve()
    selected: list[StoreShardRecord] = []
    for idx, entry in enumerate(raw_shards):
        shard = _parse_shard_dict(entry, idx)
        _validate_shard_path_in_store(root_path, root_resolved, shard)
        if shard.role in cast(set[str], role_set):
            selected.append(shard)

    return tuple(selected)
