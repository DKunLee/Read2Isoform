"""CLI entry point for M08 Testbed A Layer B splicing coordination and Step 3/3A truncation.

Reads `configs/m8_testbed_a.toml` (`[testbed]` and `[paths]`), supports optional
`--max-cal-seeds` override for the mandatory 10-seed calibration timing probe (`Safeguard M8-S5`)
prior to full `S_cal = 100` execution, and writes `results/m8/testbed_a/{coordination_grid.json,
null_calibration.json, step3_truncation.json}` (with explicit `fallback_reads` and `zero_coverage`
counts per stage per `Safeguard M8-S1`), `reports/m8-testbed-a-coordination.tsv`, and
`reports/m8-testbed-a-truncation.tsv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import resource
import sys
import time
import tomllib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from read2iso.benchmark import source_hash
from read2iso.forecast.evaluate import (
    run_step3_truncation_sensitivity,
    run_testbed_a_coordination_benchmark,
)

DEFAULT_CONFIG_TOML = Path("configs/m8_testbed_a.toml")

__all__ = [
    "DEFAULT_CONFIG_TOML",
    "build_parser",
    "main",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `m8_testbed_a.py` (`Safeguard M8-S5`)."""
    parser = argparse.ArgumentParser(
        prog="m8_testbed_a.py",
        description=(
            "Run M08 Testbed A Layer B splicing coordination, Gauss-Newton nullspace, "
            "and Step 3/3A SpanTruncationModel benchmarks."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_TOML,
        help="Path to M08 Testbed A TOML configuration file (default: configs/m8_testbed_a.toml).",
    )
    parser.add_argument(
        "--max-cal-seeds",
        type=int,
        default=None,
        help=(
            "Optional override capping `[testbed].s_cal` seeds for timing probes "
            "(e.g. `--max-cal-seeds 10` per Safeguard M8-S5)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional override for `[paths].output_dir`.",
    )
    parser.add_argument(
        "--coordination-tsv",
        type=Path,
        default=None,
        help="Optional override for `[paths].coordination_tsv`.",
    )
    parser.add_argument(
        "--truncation-tsv",
        type=Path,
        default=None,
        help="Optional override for `[paths].truncation_tsv`.",
    )
    return parser


def _resolve_path(override: Path | None, raw_paths: Mapping[str, object], key: str) -> Path:
    if override is not None:
        return override
    if key not in raw_paths:
        raise KeyError(f"Missing required path key {key!r} in config [paths].")
    return Path(str(raw_paths[key]))


def _sanitize_json(obj: object) -> object:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_dict_rows_tsv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def _peak_rss_mib() -> tuple[int, float]:
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_max, float(ru_max) / (1024.0 * 1024.0)
    return ru_max, float(ru_max) / 1024.0


def main(argv: Sequence[str] | None = None) -> int:
    """Execute M08 Testbed A Layer B coordination and Step 3/3A truncation CLI."""
    t0 = time.perf_counter()
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    with open(args.config, "rb") as fh:
        raw_cfg = tomllib.load(fh)

    testbed_cfg = dict(raw_cfg["testbed"])
    raw_paths = dict(raw_cfg["paths"])

    if args.max_cal_seeds is not None:
        if args.max_cal_seeds < 1:
            raise ValueError(f"--max-cal-seeds must be >= 1, got {args.max_cal_seeds}.")
        testbed_cfg["s_cal"] = min(int(testbed_cfg.get("s_cal", args.max_cal_seeds)), int(args.max_cal_seeds))

    output_dir = _resolve_path(args.output_dir, raw_paths, "output_dir")
    coordination_tsv = _resolve_path(args.coordination_tsv, raw_paths, "coordination_tsv")
    truncation_tsv = _resolve_path(args.truncation_tsv, raw_paths, "truncation_tsv")

    run_cfg: dict[str, object] = {
        "testbed": testbed_cfg,
        "paths": {
            "output_dir": str(output_dir),
            "coordination_tsv": str(coordination_tsv),
            "truncation_tsv": str(truncation_tsv),
        },
        "work_dir": str(output_dir),
    }

    coord_res = run_testbed_a_coordination_benchmark(run_cfg)
    step3_res = run_step3_truncation_sensitivity(run_cfg)

    wall_seconds = float(time.perf_counter() - t0)
    ru_max, peak_mib = _peak_rss_mib()
    provenance = {
        "source_sha256": source_hash(),
        "wall_clock_seconds": wall_seconds,
        "peak_rss_raw": ru_max,
        "peak_rss_mib": peak_mib,
    }

    _write_json(
        output_dir / "coordination_grid.json",
        {
            "config": testbed_cfg,
            "coordination_grid": coord_res["coordination_grid"],
            "scenarios_2d_2e": coord_res["scenarios_2d_2e"],
            "timing_seconds": coord_res["timing_seconds"],
            "provenance": provenance,
        },
    )
    _write_json(
        output_dir / "null_calibration.json",
        {
            "config": testbed_cfg,
            "null_calibration": coord_res["null_calibration"],
            "provenance": provenance,
        },
    )
    _write_json(
        output_dir / "step3_truncation.json",
        {
            **step3_res,
            "provenance": provenance,
        },
    )

    _write_dict_rows_tsv(coordination_tsv, coord_res["coordination_grid"])  # type: ignore[arg-type]
    _write_dict_rows_tsv(truncation_tsv, step3_res["stages"])  # type: ignore[arg-type]
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
