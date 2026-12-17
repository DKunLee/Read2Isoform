#!/usr/bin/env python3
"""M16 Stage 4-A Kinetics Bundle Builder CLI (`M16-T4`, `D037`/`D038`/`D045`/`D048`).

Ingests primary `NanoNASC-seq`, `Pairwise_RNA_Parameters.zip`, orthogonal `GSE268768`
K562 ActD (`k562_actd_orthogonal`), `Chronos` `Tria`/`Penta`, and GENCODE v44 structural
annotations under strict `D037` confirmation isolation, persists an atomic SHA-256-verified
`Stage4KineticsBundle` (JSON + compressed NPZ), reloads to verify integrity, and emits a
concise JSON summary.
"""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.stage4.kinetics_data import (  # noqa: E402
    GSE268768_PROVENANCE_LABEL,
    Stage4RawPaths,
    build_stage4_kinetics_bundle,
    load_stage4_kinetics_bundle,
    save_stage4_kinetics_bundle,
)

DEFAULT_CONFIG_PATH = Path("configs/m16_stage4a.toml")


def _resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (_REPO_ROOT / path)


def _load_toml(config_path: Path) -> dict[str, Any]:
    resolved = _resolve_repo_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"M16 config file not found: {resolved}")
    with resolved.open("rb") as fh:
        return tomllib.load(fh)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build and SHA-256-verify the D037-clean M16 Stage 4-A kinetics bundle."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to configs/m16_stage4a.toml (default: configs/m16_stage4a.toml).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override for outputs.kinetics_bundle_json.",
    )
    return parser.parse_args(argv)


def _build_raw_paths(cfg: dict[str, Any]) -> Stage4RawPaths:
    raw_cfg = cfg["raw_paths"]
    paths = Stage4RawPaths(
        nanonasc_rna_params_zip=_resolve_repo_path(raw_cfg["nanonasc_rna_params_zip"]),
        nanonasc_pairwise_zip=_resolve_repo_path(raw_cfg["nanonasc_pairwise_zip"]),
        gse268768_k562_actd_tsv_gz=_resolve_repo_path(raw_cfg["gse268768_k562_actd_tsv_gz"]),
        chronos_tria_decay_csv=_resolve_repo_path(raw_cfg["chronos_tria_decay_csv"]),
        chronos_tria_dpcr_csv=_resolve_repo_path(raw_cfg["chronos_tria_dpcr_csv"]),
        chronos_penta_counts_csv=_resolve_repo_path(raw_cfg["chronos_penta_counts_csv"]),
        gencode_gtf_gz=_resolve_repo_path(raw_cfg["gencode_gtf_gz"]),
        gencode_transcripts_fa_gz=_resolve_repo_path(raw_cfg["gencode_transcripts_fa_gz"]),
        m2_shortlist_tsv=_resolve_repo_path(raw_cfg["m2_shortlist_tsv"]),
    )
    for field_name in paths.__dataclass_fields__:
        candidate = Path(getattr(paths, field_name))
        if not candidate.is_file():
            raise FileNotFoundError(f"Required Stage 4-A raw input {field_name} not found: {candidate}")
    return paths


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = _load_toml(args.config)
    gov_cfg = cfg["governance"]
    if bool(gov_cfg.get("allow_training_on_eval_only_outputs", False)):
        raise ValueError("D037/D038 violation: governance.allow_training_on_eval_only_outputs must be false.")
    if str(gov_cfg.get("gse268768_provenance", "")) != GSE268768_PROVENANCE_LABEL:
        raise ValueError(
            f"D048 provenance violation: governance.gse268768_provenance must be {GSE268768_PROVENANCE_LABEL!r}."
        )

    raw_paths = _build_raw_paths(cfg)
    bundle_cfg = cfg["bundle"]
    output_json_path = (
        _resolve_repo_path(args.output)
        if args.output is not None
        else _resolve_repo_path(cfg["outputs"]["kinetics_bundle_json"])
    )

    bundle = build_stage4_kinetics_bundle(
        raw_paths,
        max_tria_sequences=int(bundle_cfg["max_tria_sequences"]),
        max_penta_sequences=int(bundle_cfg["max_penta_sequences"]),
        min_total_reads=float(bundle_cfg["min_total_reads"]),
        seed=int(bundle_cfg["seed"]),
    )
    if bundle.confirmation_locked_touched:
        raise AssertionError("D037 violation: Stage4KineticsBundle reported confirmation_locked_touched=True.")

    saved_json, saved_npz = save_stage4_kinetics_bundle(bundle, output_json_path)
    reloaded = load_stage4_kinetics_bundle(saved_json)
    if reloaded.bundle_sha256 != bundle.bundle_sha256:
        raise AssertionError(
            f"Bundle SHA-256 mismatch after reload: {reloaded.bundle_sha256} != {bundle.bundle_sha256}"
        )
    if reloaded.confirmation_locked_touched:
        raise AssertionError("D037 violation: reloaded Stage4KineticsBundle has confirmation_locked_touched=True.")

    summary = {
        "schema_version": reloaded.schema_version,
        "output_json": str(saved_json),
        "output_npz": str(saved_npz),
        "bundle_sha256": reloaded.bundle_sha256,
        "confirmation_locked_touched": reloaded.confirmation_locked_touched,
        "d037_reporting_genes_count": reloaded.d037_reporting_genes_count,
        "d037_excluded_count": reloaded.nanonasc.d037_excluded_count,
        "gse268768_provenance": reloaded.nanonasc.gse268768_provenance,
        "n_nanonasc_transcripts": len(reloaded.nanonasc.records),
        "n_nanonasc_val_chrom": int(reloaded.nanonasc.is_val_chrom.sum()),
        "n_nanonasc_pairwise": len(reloaded.nanonasc.pairwise_contrasts),
        "n_chronos_tria": len(reloaded.chronos.tria_sequences),
        "n_chronos_penta": len(reloaded.chronos.penta_sequences),
    }
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
