#!/usr/bin/env python3
"""Sequential multi-cohort Stage 1R-B ingestion CLI (`M12-T1`, `D038`).

Loads `configs/m12_ingest.toml`, enforces the hard `>= 60 GiB` disk guard,
and runs `read2iso.stage1r.ingest.run_sequential_fetch_map_delete` strictly
sequentially across selected CEO-approved cohorts.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections import Counter
from dataclasses import asdict
from pathlib import Path

_REPO_SRC = str(Path(__file__).resolve().parents[1] / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.stage1r.ingest import (  # noqa: E402
    DEFAULT_MIN_FREE_GIB,
    DiskGuardError,
    RunIngestReceipt,
    RunIngestSpec,
    TranscriptMeta,
    check_disk_guard,
    parse_transcript_fasta_meta,
    run_sequential_fetch_map_delete,
)


def _parse_cohort_filter(raw_cohorts: list[str] | None) -> list[str]:
    if not raw_cohorts:
        return []
    selected: list[str] = []
    for item in raw_cohorts:
        for part in item.split(","):
            tok = part.strip()
            if tok and tok not in selected:
                selected.append(tok)
    return selected


def _load_specs_from_config(
    cfg: dict[str, object],
    selected_cohorts: list[str],
) -> tuple[dict[str, dict[str, object]], list[RunIngestSpec], list[dict[str, object]]]:
    cohorts_raw = cfg.get("cohorts", [])
    runs_raw = cfg.get("runs", [])
    archives_raw = cfg.get("processed_archives", [])
    if not isinstance(cohorts_raw, list) or not isinstance(runs_raw, list) or not isinstance(archives_raw, list):
        raise ValueError("Config must define [[cohorts]], [[runs]], and optional [[processed_archives]] arrays")

    cohorts_by_id: dict[str, dict[str, object]] = {}
    for entry in cohorts_raw:
        cid = str(entry["cohort_id"])
        if cid in cohorts_by_id:
            raise ValueError(f"Duplicate cohort_id in config: {cid!r}")
        cohorts_by_id[cid] = dict(entry)

    if selected_cohorts:
        unknown = [c for c in selected_cohorts if c not in cohorts_by_id]
        if unknown:
            raise ValueError(
                f"Unknown cohort(s): {', '.join(unknown)}. Valid cohorts: {', '.join(sorted(cohorts_by_id))}"
            )
        active_set = set(selected_cohorts)
    else:
        active_set = set(cohorts_by_id.keys())

    runtime = cfg.get("runtime", {})
    default_delete = bool(runtime.get("delete_raw_after_map", True)) if isinstance(runtime, dict) else True

    specs: list[RunIngestSpec] = []
    seen_runs: set[str] = set()
    for entry in runs_raw:
        cid = str(entry["cohort_id"])
        if cid not in cohorts_by_id:
            raise ValueError(f"Run {entry.get('run_id')!r} references unknown cohort_id {cid!r}")
        if cid not in active_set:
            continue
        run_id = str(entry["run_id"])
        if run_id in seen_runs:
            raise ValueError(f"Duplicate run_id in config: {run_id!r}")
        seen_runs.add(run_id)
        specs.append(
            RunIngestSpec(
                run_id=run_id,
                cohort_id=cid,
                sample_id=str(entry["sample_id"]),
                platform=entry["platform"],
                source_url=str(entry["source_url"]),
                expected_size_bytes=entry.get("expected_size_bytes"),
                expected_md5=entry.get("expected_md5"),
                spearfish_preset=entry.get("spearfish_preset", "ont"),
                delete_raw_after_map=bool(entry.get("delete_raw_after_map", default_delete)),
            )
        )

    archives: list[dict[str, object]] = []
    seen_archives: set[str] = set()
    for entry in archives_raw:
        cid = str(entry["cohort_id"])
        if cid not in cohorts_by_id:
            raise ValueError(f"Processed archive {entry.get('archive_id')!r} references unknown cohort_id {cid!r}")
        if cid not in active_set:
            continue
        archive_id = str(entry["archive_id"])
        if archive_id in seen_archives:
            raise ValueError(f"Duplicate archive_id in config: {archive_id!r}")
        seen_archives.add(archive_id)
        archives.append(dict(entry))

    return cohorts_by_id, specs, archives


def run_ingest_cli(
    config_path: Path,
    *,
    dry_run: bool = False,
    cohorts: list[str] | None = None,
    threads_override: int | None = None,
    min_free_gib_override: float | None = None,
    work_dir_override: Path | None = None,
    out_dir_override: Path | None = None,
    receipts_out_override: Path | None = None,
) -> tuple[int, dict[str, object]]:
    with config_path.open("rb") as fh:
        cfg = tomllib.load(fh)

    runtime = cfg.get("runtime", {})
    work_dir = work_dir_override if work_dir_override is not None else Path(runtime.get("work_dir", "data/m12_ingest/work"))
    out_dir = out_dir_override if out_dir_override is not None else Path(runtime.get("out_dir", "data/m12_ingest/compact_npz"))
    index_path = Path(runtime.get("index_path", "data/m12_ingest/refs/gencode_v44_spikeins.sfi"))
    tx_fasta_path = Path(runtime.get("transcript_fasta", "data/m12_ingest/refs/gencode_v44_spikeins.fa.gz"))
    receipts_out = (
        receipts_out_override
        if receipts_out_override is not None
        else (Path(runtime["receipts_out"]) if "receipts_out" in runtime else None)
    )
    min_free_gib = float(
        min_free_gib_override
        if min_free_gib_override is not None
        else runtime.get("min_free_gib", DEFAULT_MIN_FREE_GIB)
    )
    threads = int(threads_override if threads_override is not None else runtime.get("threads", 4))
    run_oarfish = bool(runtime.get("run_oarfish", True))

    selected_cohorts = _parse_cohort_filter(cohorts)
    cohorts_by_id, specs, archives = _load_specs_from_config(cfg, selected_cohorts)

    disk_status = check_disk_guard(work_dir, min_free_gib=min_free_gib, raise_on_fail=False)

    tx_meta: dict[str, TranscriptMeta] = {}
    if not dry_run and tx_fasta_path.is_file():
        tx_meta = parse_transcript_fasta_meta(tx_fasta_path, catalog="GENCODE_V44_SPIKEINS")

    receipts: list[RunIngestReceipt] = []
    exit_code = 0
    for spec in specs:
        try:
            receipt = run_sequential_fetch_map_delete(
                spec,
                work_dir=work_dir,
                index_path=index_path,
                tx_meta=tx_meta,
                out_dir=out_dir,
                min_free_gib=min_free_gib,
                threads=threads,
                run_oarfish=run_oarfish,
                dry_run=dry_run,
            )
            receipts.append(receipt)
            if not dry_run and receipt.status in ("failed", "blocked_disk_guard"):
                exit_code = 2 if receipt.status == "blocked_disk_guard" else max(exit_code, 1)
        except DiskGuardError as exc:
            exit_code = 2
            after = check_disk_guard(work_dir, min_free_gib=min_free_gib, raise_on_fail=False)
            receipts.append(
                RunIngestReceipt(
                    run_id=spec.run_id,
                    cohort_id=spec.cohort_id,
                    sample_id=spec.sample_id,
                    platform=spec.platform,
                    status="blocked_disk_guard",
                    n_genes=0,
                    n_reads_mapped=0,
                    raw_deleted=False,
                    compact_npz_path="",
                    compact_npz_sha256="",
                    oarfish_quant_path="",
                    free_gib_after=after.free_gib,
                    notes=str(exc),
                )
            )
            break

    status_counts = Counter(r.status for r in receipts)
    selected_cohort_ids = sorted({s.cohort_id for s in specs} | {str(a["cohort_id"]) for a in archives})
    summary: dict[str, object] = {
        "config": str(config_path),
        "dry_run": dry_run,
        "threads": threads,
        "min_free_gib": min_free_gib,
        "disk_guard": {
            "path": str(disk_status.path),
            "free_gib": round(disk_status.free_gib, 3),
            "min_free_gib": disk_status.min_free_gib,
            "ok": disk_status.ok,
        },
        "cohorts_configured": sorted(cohorts_by_id.keys()),
        "cohorts_selected": selected_cohort_ids,
        "n_runs_selected": len(specs),
        "n_processed_archives_selected": len(archives),
        "processed_archives": archives,
        "status_counts": dict(sorted(status_counts.items())),
        "receipts": [asdict(r) for r in receipts],
    }

    if not dry_run and receipts_out is not None:
        receipts_out.parent.mkdir(parents=True, exist_ok=True)
        receipts_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return exit_code, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run strictly sequential Stage 1R-B cohort ingestion with >= 60 GiB disk guard (M12-T1)."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m12_ingest.toml"),
        help="Path to M12 ingest TOML configuration.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate config, run specs, and disk guard without network transfer or mapping subprocesses.",
    )
    parser.add_argument(
        "--cohort",
        action="append",
        default=None,
        help="Filter to one or more cohort_id values (repeatable or comma-separated).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Override worker thread count for spearfish/oarfish.",
    )
    parser.add_argument(
        "--min-free-gib",
        type=float,
        default=None,
        help=f"Override minimum free disk space guard in GiB (default from config or {DEFAULT_MIN_FREE_GIB}).",
    )
    parser.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="Override temporary work directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Override compact .npz output directory.",
    )
    parser.add_argument(
        "--receipts-out",
        type=Path,
        default=None,
        help="Optional path to write JSON ingest receipts (skipped on --dry-run).",
    )
    args = parser.parse_args(argv)

    exit_code, summary = run_ingest_cli(
        args.config,
        dry_run=args.dry_run,
        cohorts=args.cohort,
        threads_override=args.threads,
        min_free_gib_override=args.min_free_gib,
        work_dir_override=args.work_dir,
        out_dir_override=args.out_dir,
        receipts_out_override=args.receipts_out,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
