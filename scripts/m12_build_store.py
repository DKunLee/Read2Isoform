#!/usr/bin/env python3
"""Build and verify the frozen split-isolated `IsoPerturbBench v1` store (`M12-T3`, `D038`)."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import sys
import tempfile
import tomllib
import zipfile
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.stage1r.bench import (  # noqa: E402
    DatasetRecord,
    IsoPerturbManifest,
    PerturbationSample,
    SplitPolicy,
    audit_no_leakage,
    build_split_assignments,
    compute_manifest_sha256,
)
from read2iso.stage1r.store import (  # noqa: E402
    STORE_SCHEMA_VERSION,
    StoreShardKind,
    build_isoperturbbench_v1_store,
    validate_store_manifest_updates,
    verify_isoperturbbench_v1_store,
)


def _validate_safe_identifier(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    if (
        value in {".", ".."}
        or value.startswith(("~", "/"))
        or "/" in value
        or "\\" in value
        or ":" in value
        or any(ord(c) < 32 or ord(c) == 127 for c in value)
    ):
        raise ValueError(f"Unsafe {field_name}: {value!r}")
    return value


def _resolve_config_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute() or candidate.exists():
        return candidate
    repo_candidate = _REPO_ROOT / candidate
    if repo_candidate.exists():
        return repo_candidate
    return candidate


def _load_m02_reporting_genes(shortlist_path: Path) -> frozenset[str]:
    if not shortlist_path.is_file():
        raise FileNotFoundError(f"M02 shortlist TSV not found at {shortlist_path}")
    reporting: list[str] = []
    with shortlist_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        for row in reader:
            if row.get("split", "").strip() == "reporting":
                gene_id = row["gene_id"].strip()
                if gene_id:
                    reporting.append(gene_id)
    if len(reporting) != 20:
        raise ValueError(f"Expected exactly 20 locked M02 reporting genes in {shortlist_path}, found {len(reporting)}")
    return frozenset(reporting)


def _probe_sdk_audit(allow_training_on_eval_only_outputs: bool) -> dict[str, str]:
    audit: dict[str, str] = {
        "allow_training_on_eval_only_outputs": "true" if allow_training_on_eval_only_outputs else "false",
        "d037_d038_eval_only_policy": "enforced (AlphaGenome/Atlas/AlphaGenome2/AF3 eval-only)",
        "store_schema_version": STORE_SCHEMA_VERSION,
    }
    for pkg in ("alphagenome", "torch", "read2iso"):
        try:
            ver = importlib.metadata.version(pkg)
            audit[f"sdk_{pkg}"] = f"installed:{ver}"
        except importlib.metadata.PackageNotFoundError:
            audit[f"sdk_{pkg}"] = "not_installed"
    return audit


def build_manifest_from_config(config_path: Path) -> tuple[dict[str, Any], IsoPerturbManifest]:
    """Load an `M12` store TOML config and build a validated `IsoPerturbManifest`."""
    with config_path.open("rb") as handle:
        cfg = tomllib.load(handle)

    schema_version = str(cfg["schema_version"])
    shortlist_path = _resolve_config_path(str(cfg["shortlist_tsv"]))
    reporting_genes = _load_m02_reporting_genes(shortlist_path)

    policy_cfg = cfg["policy"]
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset(policy_cfg["confirmation_chromosomes"]),
        reporting_gene_ids=reporting_genes,
        heldout_cell_contexts=frozenset(policy_cfg.get("heldout_cell_contexts", [])),
        heldout_perturbations=frozenset(policy_cfg.get("heldout_perturbations", [])),
        heldout_moa_families=frozenset(policy_cfg.get("heldout_moa_families", [])),
        val_fraction=policy_cfg["val_fraction"],
        seed=policy_cfg["seed"],
        allow_training_on_eval_only_outputs=policy_cfg["allow_training_on_eval_only_outputs"],
    )

    datasets: list[DatasetRecord] = []
    seen_cohorts: set[str] = set()
    for entry in cfg["datasets"]:
        cohort_id = _validate_safe_identifier(entry["cohort_id"], "cohort_id")
        if cohort_id in seen_cohorts:
            raise ValueError(f"Duplicate cohort_id in config: {cohort_id!r}")
        seen_cohorts.add(cohort_id)
        datasets.append(
            DatasetRecord(
                cohort_id=cohort_id,
                title=entry["title"],
                citation_id=entry["citation_id"],
                access_status=entry["access_status"],
                accessions=tuple(entry["accessions"]),
                repository=entry["repository"],
                platforms=tuple(sorted(set(entry["platforms"]))),
                modalities=tuple(entry["modalities"]),
                organism=entry["organism"],
                n_samples=entry["n_samples"],
                n_perturbations=entry["n_perturbations"],
                license_note=entry["license_note"],
                provenance_url=entry["provenance_url"],
                notes=entry.get("notes", ""),
            )
        )

    samples: list[PerturbationSample] = []
    for entry in cfg["samples"]:
        cohort_id = _validate_safe_identifier(entry["cohort_id"], "cohort_id")
        sample_id = _validate_safe_identifier(entry["sample_id"], "sample_id")
        if cohort_id not in seen_cohorts:
            raise ValueError(f"Sample {sample_id!r} references unknown cohort_id {cohort_id!r}")
        samples.append(
            PerturbationSample(
                sample_id=sample_id,
                cohort_id=cohort_id,
                cell_context=entry["cell_context"],
                perturbation_id=entry["perturbation_id"],
                moa_family=entry["moa_family"],
                platform=entry["platform"],
                chromosomes=tuple(entry.get("chromosomes", [])),
                gene_ids=tuple(entry.get("gene_ids", [])),
                is_control=entry.get("is_control", False),
                metadata_columns=tuple(entry.get("metadata_columns", [])),
            )
        )

    datasets_tuple = tuple(datasets)
    samples_tuple = tuple(samples)

    assignments = build_split_assignments(samples_tuple, policy)
    report = audit_no_leakage(samples_tuple, assignments, policy)
    if not report.passed:
        raise ValueError(f"IsoPerturbBench v1 leakage audit failed: {'; '.join(report.violations)}")

    sdk_audit = _probe_sdk_audit(policy.allow_training_on_eval_only_outputs)
    digest = compute_manifest_sha256(
        schema_version=schema_version,
        datasets=datasets_tuple,
        samples=samples_tuple,
        policy=policy,
        assignments=assignments,
        sdk_audit=sdk_audit,
    )
    created_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest = IsoPerturbManifest(
        schema_version=schema_version,
        created_utc=created_utc,
        datasets=datasets_tuple,
        samples=samples_tuple,
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
        sdk_audit=sdk_audit,
    )

    update_violations = validate_store_manifest_updates(manifest)
    if update_violations:
        raise ValueError(f"M12 manifest validation failed: {'; '.join(update_violations)}")

    return cfg, manifest


def _infer_shard_kind(path: Path) -> StoreShardKind | None:
    name_lower = path.name.lower()
    if name_lower.endswith(".npz"):
        return "likelihoods_npz"
    if name_lower.endswith((".tsv", ".tsv.gz", ".csv", ".csv.gz", ".mtx", ".mtx.gz", ".quant")):
        return "count_matrix"
    if name_lower.endswith((".gtf", ".gtf.gz", ".gff", ".gff.gz", ".gff3", ".gff3.gz")):
        return "catalog_gtf"
    if name_lower.endswith(".json"):
        return "metadata_json"
    return None


def _extract_npz_read_count(archive: Any, keys: set[str]) -> int:
    if "n_reads" in keys:
        return int(np.asarray(archive["n_reads"]).item())
    if "read_counts" in keys:
        return int(np.sum(archive["read_counts"]))
    if "n_reads_per_gene" in keys:
        return int(np.sum(archive["n_reads_per_gene"]))
    if "n_rows" in keys:
        return int(np.sum(archive["n_rows"]))
    if "offsets" in keys:
        offsets = np.asarray(archive["offsets"])
        return int(offsets[-1]) if offsets.size > 0 else 0
    return 0


def _inspect_npz_counts(path: Path, default_genes: int) -> tuple[int, int]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            if not hasattr(archive, "files"):
                raise ValueError(f"Expected NPZ archive with named arrays at {path}")
            keys = set(archive.files)
            n_genes = default_genes
            if "gene_ids" in keys:
                n_genes = int(archive["gene_ids"].shape[0])
            elif "n_genes" in keys:
                n_genes = int(np.asarray(archive["n_genes"]).item())
            elif "n_rows" in keys:
                n_genes = int(archive["n_rows"].shape[0])
            n_reads = _extract_npz_read_count(archive, keys)
            if n_genes < 0 or n_reads < 0:
                raise ValueError(f"Negative counts in NPZ archive {path}: n_genes={n_genes}, n_reads={n_reads}")
            return n_genes, n_reads
    except (OSError, ValueError, KeyError, TypeError, EOFError, zipfile.BadZipFile) as exc:
        raise ValueError(f"Invalid NPZ artifact {path}: {exc}") from exc


def _require_contained_path(path: Path, base_resolved: Path, label: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(base_resolved):
        raise ValueError(f"{label} escapes base directory {base_resolved}: {path}")
    return resolved


def _discover_sample_files(sample: PerturbationSample, artifacts_dir: Path) -> list[tuple[Path, StoreShardKind, int, int]]:
    _validate_safe_identifier(sample.cohort_id, "cohort_id")
    _validate_safe_identifier(sample.sample_id, "sample_id")
    artifacts_root = artifacts_dir.resolve()

    discovered: list[Path] = []
    for cdir in (artifacts_dir / sample.sample_id, artifacts_dir / sample.cohort_id / sample.sample_id):
        if cdir.is_dir():
            _require_contained_path(cdir, artifacts_root, f"Artifact directory for {sample.sample_id!r}")
            discovered.extend(sorted(p for p in cdir.iterdir() if p.is_file()))

    for parent in (artifacts_dir, artifacts_dir / sample.cohort_id):
        if not parent.is_dir():
            continue
        _require_contained_path(parent, artifacts_root, f"Cohort artifact directory for {sample.cohort_id!r}")
        for file_path in sorted(p for p in parent.iterdir() if p.is_file()):
            if file_path.name == sample.sample_id or file_path.name.startswith(f"{sample.sample_id}."):
                discovered.append(file_path)

    seen_paths: set[Path] = set()
    entries: list[tuple[Path, StoreShardKind, int, int]] = []
    for file_path in discovered:
        resolved = _require_contained_path(file_path, artifacts_root, f"Artifact file for {sample.sample_id!r}")
        if resolved in seen_paths:
            continue
        seen_paths.add(resolved)
        kind = _infer_shard_kind(file_path)
        if kind is None:
            continue
        n_genes, n_reads = _inspect_npz_counts(file_path, len(sample.gene_ids)) if kind == "likelihoods_npz" else (len(sample.gene_ids), 0)
        entries.append((file_path, kind, n_genes, n_reads))
    return entries


def _write_provenance_shard(
    sample: PerturbationSample,
    cohort: DatasetRecord,
    assignment_role: str,
    assignment_reason: str,
    staging_dir: Path,
) -> tuple[Path, StoreShardKind, int, int]:
    _validate_safe_identifier(sample.cohort_id, "cohort_id")
    _validate_safe_identifier(sample.sample_id, "sample_id")
    provenance_payload = {
        "schema_version": STORE_SCHEMA_VERSION,
        "sample_id": sample.sample_id,
        "cohort_id": sample.cohort_id,
        "access_status": cohort.access_status,
        "accessions": list(cohort.accessions),
        "cell_context": sample.cell_context,
        "perturbation_id": sample.perturbation_id,
        "moa_family": sample.moa_family,
        "platform": sample.platform,
        "chromosomes": list(sample.chromosomes),
        "gene_ids": list(sample.gene_ids),
        "is_control": sample.is_control,
        "split_role": assignment_role,
        "split_reason": assignment_reason,
    }
    prov_path = staging_dir / f"{sample.sample_id}.provenance.json"
    _require_contained_path(prov_path, staging_dir.resolve(), f"Provenance shard for {sample.sample_id!r}")
    prov_path.write_text(
        json.dumps(provenance_payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return (prov_path, "metadata_json", len(sample.gene_ids), 0)


def _collect_sample_artifacts(
    manifest: IsoPerturbManifest,
    artifacts_dir: Path | None,
    staging_dir: Path,
) -> dict[str, list[tuple[Path, StoreShardKind, int, int]]]:
    datasets_by_id = {d.cohort_id: d for d in manifest.datasets}
    assignments_by_id = {a.sample_id: a for a in manifest.assignments}
    sample_artifacts: dict[str, list[tuple[Path, StoreShardKind, int, int]]] = {}

    if artifacts_dir is not None:
        if not artifacts_dir.is_dir():
            raise FileNotFoundError(f"Artifacts directory not found: {artifacts_dir}")
        for sample in manifest.samples:
            entries = _discover_sample_files(sample, artifacts_dir)
            if entries:
                sample_artifacts[sample.sample_id] = entries

    for sample in manifest.samples:
        if sample.sample_id in sample_artifacts:
            continue
        assignment = assignments_by_id[sample.sample_id]
        sample_artifacts[sample.sample_id] = [
            _write_provenance_shard(sample, datasets_by_id[sample.cohort_id], assignment.role, assignment.reason, staging_dir)
        ]

    return sample_artifacts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and verify the frozen IsoPerturbBench v1 store (M12-T3).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m12_store.toml"),
        help="Path to M12 store TOML configuration.",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=None,
        help="Optional directory containing ingested per-sample artifact files.",
    )
    parser.add_argument(
        "--store-root",
        type=Path,
        default=None,
        help="Optional override path for the split-isolated store directory.",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Optional override path for the manifest JSON receipt.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip building and verify an existing store and manifest.",
    )
    args = parser.parse_args(argv)

    with args.config.open("rb") as handle:
        raw_cfg = tomllib.load(handle)

    store_root = args.store_root if args.store_root is not None else Path(raw_cfg.get("store_root", "data/isoperturbbench_v1"))
    manifest_out = (
        args.manifest_out
        if args.manifest_out is not None
        else Path(raw_cfg.get("output_manifest", "reports/m12-isoperturbbench-v1-manifest.json"))
    )

    if args.verify_only:
        report = verify_isoperturbbench_v1_store(store_root, manifest_out)
        summary = {
            "mode": "verify_only",
            "store_root": str(store_root),
            "manifest_path": str(manifest_out),
            "passed": report.passed,
            "manifest_valid": report.manifest_valid,
            "leakage_passed": report.leakage_passed,
            "shards_checked": report.shards_checked,
            "missing_shards": list(report.missing_shards),
            "corrupted_shards": list(report.corrupted_shards),
            "role_directory_violations": list(report.role_directory_violations),
            "violations": list(report.violations),
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0 if report.passed else 1

    _, manifest = build_manifest_from_config(args.config)

    with tempfile.TemporaryDirectory(prefix="m12_store_stage_") as tmp_dir:
        sample_artifacts = _collect_sample_artifacts(manifest, args.artifacts_dir, Path(tmp_dir))
        build_result = build_isoperturbbench_v1_store(
            manifest=manifest,
            sample_artifacts=sample_artifacts,
            store_root=store_root,
            manifest_output_path=manifest_out,
            copy_files=True,
        )

    integrity_report = verify_isoperturbbench_v1_store(
        store_root=build_result.store_root,
        manifest_path=build_result.manifest_path,
        expected_manifest_sha256=build_result.manifest_sha256,
    )
    if not integrity_report.passed:
        error_summary = {
            "mode": "build",
            "passed": False,
            "violations": list(integrity_report.violations),
        }
        print(json.dumps(error_summary, indent=2, sort_keys=True))
        return 1

    status_counts = Counter(d.access_status for d in manifest.datasets)
    summary = {
        "mode": "build",
        "store_root": str(build_result.store_root),
        "manifest_path": str(build_result.manifest_path),
        "schema_version": manifest.schema_version,
        "store_schema_version": STORE_SCHEMA_VERSION,
        "manifest_sha256": build_result.manifest_sha256,
        "store_index_sha256": build_result.store_index_sha256,
        "n_datasets": len(manifest.datasets),
        "datasets_by_access_status": dict(sorted(status_counts.items())),
        "n_samples": len(manifest.samples),
        "n_shards": len(build_result.shards),
        "shards_by_role": dict(sorted(build_result.counts_by_role.items())),
        "samples_by_role": dict(sorted(build_result.leakage_report.counts_by_role.items())),
        "n_reporting_genes": len(manifest.policy.reporting_gene_ids),
        "leakage_violations": len(build_result.leakage_report.violations),
        "integrity_passed": integrity_report.passed,
        "shards_checked": integrity_report.shards_checked,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
