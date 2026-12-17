#!/usr/bin/env python3
"""Curate and cryptographically verify the `IsoPerturbBench` manifest (`M11-T1`, `D038`)."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import sys
import tomllib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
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
    load_manifest,
    save_manifest,
    verify_manifest_receipt,
)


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
    }
    for pkg in ("alphagenome", "torch", "read2iso"):
        try:
            ver = importlib.metadata.version(pkg)
            audit[f"sdk_{pkg}"] = f"installed:{ver}"
        except importlib.metadata.PackageNotFoundError:
            audit[f"sdk_{pkg}"] = "not_installed"
    return audit


def curate_manifest(config_path: Path, output_override: Path | None = None) -> tuple[Path, IsoPerturbManifest]:
    with config_path.open("rb") as handle:
        cfg = tomllib.load(handle)

    schema_version = str(cfg["schema_version"])
    shortlist_path = Path(cfg["shortlist_tsv"])
    out_path = output_override if output_override is not None else Path(cfg["output_manifest"])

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
        cohort_id = entry["cohort_id"]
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
        cohort_id = entry["cohort_id"]
        if cohort_id not in seen_cohorts:
            raise ValueError(f"Sample {entry['sample_id']!r} references unknown cohort_id {cohort_id!r}")
        samples.append(
            PerturbationSample(
                sample_id=entry["sample_id"],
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
        raise ValueError(f"IsoPerturbBench leakage audit failed: {'; '.join(report.violations)}")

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

    saved_digest = save_manifest(out_path, manifest)
    if not verify_manifest_receipt(out_path, saved_digest):
        raise RuntimeError(f"Round-trip receipt verification failed for {out_path}")
    reloaded = load_manifest(out_path)
    if reloaded.manifest_sha256 != saved_digest:
        raise RuntimeError("Reloaded manifest SHA-256 mismatch")

    return out_path, reloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Curate and verify IsoPerturbBench manifest (M11-T1).")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m11_isoperturbbench.toml"),
        help="Path to IsoPerturbBench TOML config.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override path for output manifest JSON.",
    )
    args = parser.parse_args(argv)

    out_path, manifest = curate_manifest(args.config, args.output)
    status_counts = Counter(d.access_status for d in manifest.datasets)
    role_counts = Counter(a.role for a in manifest.assignments)

    summary = {
        "manifest_path": str(out_path),
        "schema_version": manifest.schema_version,
        "manifest_sha256": manifest.manifest_sha256,
        "n_datasets": len(manifest.datasets),
        "datasets_by_access_status": dict(sorted(status_counts.items())),
        "n_samples": len(manifest.samples),
        "samples_by_role": dict(sorted(role_counts.items())),
        "n_reporting_genes": len(manifest.policy.reporting_gene_ids),
        "leakage_violations": 0,
        "receipt_verified": True,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
