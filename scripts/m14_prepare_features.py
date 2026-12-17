#!/usr/bin/env python3
"""M14 Stage 2-B Feature Preparation CLI (`M14-T4`, `D037`/`D038`/`D040`/`D041`).

Builds strictly `D037`-clean `GRCh38` gene junction sequence windows and parses persisted
`IsoPerturbBench v1` (`train`/`val`), `Longcell` Jurkat, `LongBench` multi-line count matrices,
and optional Option A processed TSVs, emitting an auditable canonical JSON summary.

Invariants enforced:
  - `allow_training_on_eval_only_outputs == False` everywhere.
  - Zero `confirmation_locked` genes (`chr8/9/18` + `20` `M02` reporting genes) or shards.
  - Zero `test` split samples merged into `train`/`val` (optional `--include-test-cis-windows`
    extracts frozen `GRCh38` DNA sequence windows for `D037`-clean `test` genes only).
  - Zero `AlphaGenome` / `AlphaGenome Atlas` data loaded or referenced.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.stage1r.bench import SplitRole  # noqa: E402
from read2iso.stage1r.capture_v2 import (  # noqa: E402
    HierarchicalCaptureCalibrator,
    load_hierarchical_calibrator,
    strip_ensembl_version,
)
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage1r.store import compute_file_sha256  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    STAGE2_SCHEMA_VERSION,
    IdentifiabilityWeightConfig,
    OpenWeightLicenseRegistry,
    SplitGuardMode,
    Stage2DataConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    build_within_platform_contrasts,
    load_stage2_split_dataset,
)
from read2iso.stage2.features import (  # noqa: E402
    FEATURE_CACHE_SCHEMA_VERSION,
    CachedEmbeddingStore,
    GeneSequenceWindow,
    assert_trainable_backbone_allowed,
    build_perturbation_descriptors,
    extract_gene_junction_windows,
    load_perturbation_matrix_samples,
    merge_stage2_datasets,
)

DEFAULT_CONFIG_PATH = Path("configs/m14_stage2b.toml")

_LONGBENCH_PLATFORM_PREFIX: dict[PlatformType, str] = {
    "ONT_CDNA": "ont",
    "PACBIO_KINNEX": "pb",
    "ONT_DRNA": "dRNA",
}


def resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def resolve_cli_path(
    override: Path | None,
    cfg_paths: Mapping[str, Any],
    key: str,
    *,
    require_exists_if_override: bool = False,
    expect_dir: bool = False,
) -> Path:
    resolved = resolve_repo_path(override) if override is not None else resolve_repo_path(cfg_paths[key])
    if override is not None and require_exists_if_override:
        ok = resolved.is_dir() if expect_dir else resolved.is_file()
        if not ok:
            kind = "directory" if expect_dir else "file"
            raise FileNotFoundError(f"Explicit CLI override for {key!r} does not exist ({kind}): {resolved}")
    return resolved


def load_toml_config(config_path: Path) -> dict[str, Any]:
    resolved = resolve_repo_path(config_path)
    with resolved.open("rb") as fh:
        return tomllib.load(fh)


def canonical_json_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(output_path: Path, payload: Mapping[str, Any]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(serialized)
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def compute_cis_cache_coverage(
    dataset: Stage2Dataset,
    cis_store: CachedEmbeddingStore,
) -> dict[str, Any]:
    """Audit exact per-gene `(M_sites, D_cis)` coverage of `cis_store` over `m_sites > 0` genes in `dataset`."""
    expected_dim = int(cis_store.manifest.embedding_dim)
    sites_by_gene: dict[str, int] = {}
    for sample in dataset.samples:
        m_sites = int(sample.b_tilde.shape[1])
        if m_sites <= 0:
            continue
        prev = sites_by_gene.get(sample.gene_id)
        if prev is None or m_sites > prev:
            sites_by_gene[sample.gene_id] = m_sites

    covered: list[str] = []
    missing: list[str] = []
    shape_mismatches: list[str] = []
    for gid, m_sites in sorted(sites_by_gene.items()):
        matched_keys: tuple[str, str] | None = None
        for prefix in (gid, strip_ensembl_version(gid)):
            k0, k1 = f"{prefix}::choice0", f"{prefix}::choice1"
            if cis_store.contains(k0) and cis_store.contains(k1):
                matched_keys = (k0, k1)
                break
        if matched_keys is None:
            missing.append(gid)
            continue
        c0 = cis_store.get(matched_keys[0])
        c1 = cis_store.get(matched_keys[1])
        if (
            c0.ndim != 2
            or c1.ndim != 2
            or c0.shape != c1.shape
            or c0.shape[1] != expected_dim
            or c0.shape[0] < m_sites
        ):
            shape_mismatches.append(f"{gid}:expected>={(m_sites, expected_dim)},got={c0.shape}/{c1.shape}")
        else:
            covered.append(gid)

    n_req = len(sites_by_gene)
    return {
        "embedding_dim": expected_dim,
        "n_required_genes": n_req,
        "n_covered_genes": len(covered),
        "n_missing_genes": len(missing),
        "n_shape_mismatches": len(shape_mismatches),
        "coverage_fraction": (float(len(covered)) / float(n_req)) if n_req > 0 else 1.0,
        "complete": len(missing) == 0 and len(shape_mismatches) == 0,
        "missing_gene_ids_sample": missing[:10],
        "shape_mismatch_sample": shape_mismatches[:10],
    }


def apply_multi_cohort_cis_embeddings(
    dataset: Stage2Dataset,
    cis_store: CachedEmbeddingStore,
    *,
    split_guard: Stage2SplitGuard,
    strict: bool = True,
) -> Stage2Dataset:
    """Attach `Flashzoi` cis embeddings across multi-cohort datasets where a gene's `m_sites` may be `<= max_m_sites`."""
    assert_trainable_backbone_allowed(cis_store.manifest.backbone_model_id, registry=OpenWeightLicenseRegistry())
    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in dataset.samples])
    if leaked:
        raise ValueError(f"D037 forbidden genes detected in dataset: {leaked[:10]}")

    d_cis = int(cis_store.manifest.embedding_dim)
    updated_samples = []
    for sample in dataset.samples:
        m_sites = int(sample.b_tilde.shape[1])
        if m_sites == 0:
            updated_samples.append(sample)
            continue
        matched_keys: tuple[str, str] | None = None
        for prefix in (sample.gene_id, strip_ensembl_version(sample.gene_id)):
            k0, k1 = f"{prefix}::choice0", f"{prefix}::choice1"
            if cis_store.contains(k0) and cis_store.contains(k1):
                matched_keys = (k0, k1)
                break
        if matched_keys is None:
            if strict:
                raise ValueError(f"Missing cached cis embeddings for gene {sample.gene_id!r}")
            updated_samples.append(sample)
            continue
        c0 = cis_store.get(matched_keys[0])
        c1 = cis_store.get(matched_keys[1])
        if c0.ndim != 2 or c1.ndim != 2 or c0.shape != c1.shape or c0.shape[1] != d_cis or c0.shape[0] < m_sites:
            raise ValueError(
                f"Cis embedding shape mismatch for {sample.gene_id!r}: need >= {(m_sites, d_cis)}, got {c0.shape} and {c1.shape}"
            )
        updated_samples.append(
            replace(
                sample,
                site_choice0_features=np.ascontiguousarray(c0[:m_sites, :], dtype=np.float64),
                site_choice1_features=np.ascontiguousarray(c1[:m_sites, :], dtype=np.float64),
            )
        )
    return Stage2Dataset(samples=updated_samples, contrast_pairs=build_within_platform_contrasts(updated_samples))


def _verify_governance(
    cfg: Mapping[str, Any],
    manifest_path: Path,
    *,
    include_test_cis_windows: bool,
) -> tuple[OpenWeightLicenseRegistry, Stage2SplitGuard, dict[str, Any]]:
    gov = cfg["governance"]
    if bool(gov["allow_training_on_eval_only_outputs"]):
        raise ValueError("D037/D038 violation: governance.allow_training_on_eval_only_outputs must be false.")

    registry = OpenWeightLicenseRegistry()
    trans_spec = registry.assert_trainable(str(gov["trans_model_id"]), allow_training_on_eval_only_outputs=False)
    cis_spec = registry.assert_trainable(str(gov["cis_model_id"]), allow_training_on_eval_only_outputs=False)

    blocked_verified: dict[str, bool] = {}
    for blocked in gov.get("eval_only_blocked_models", ()):
        blocked_name = str(blocked)
        if not registry.is_eval_only(blocked_name):
            raise ValueError(f"Expected eval-only block for model {blocked_name!r}.")
        try:
            registry.assert_trainable(blocked_name, allow_training_on_eval_only_outputs=False)
        except ValueError:
            blocked_verified[blocked_name] = True
        else:
            raise ValueError(f"OpenWeightLicenseRegistry unexpectedly allowed eval-only model {blocked_name!r}.")

    split_guard = Stage2SplitGuard.from_manifest(manifest_path)
    split_guard.assert_roles_allowed(frozenset({"train"}), mode="train")
    split_guard.assert_roles_allowed(frozenset({"val"}), mode="val")
    if include_test_cis_windows:
        split_guard.assert_roles_allowed(frozenset({"test"}), mode="eval_test")

    summary: dict[str, Any] = {
        "allow_training_on_eval_only_outputs": False,
        "alphagenome_touched": False,
        "confirmation_locked_touched": False,
        "test_split_touched": include_test_cis_windows,
        "test_samples_merged_into_train_val": False,
        "test_cis_windows_included": include_test_cis_windows,
        "trans_model_id": trans_spec.model_id,
        "trans_license_id": trans_spec.license_id,
        "cis_model_id": cis_spec.model_id,
        "cis_license_id": cis_spec.license_id,
        "eval_only_blocked_models": blocked_verified,
        "manifest_path": str(manifest_path),
        "manifest_sha256": split_guard.manifest.manifest_sha256,
        "n_forbidden_d037_gene_ids": len(split_guard.forbidden_gene_ids),
    }
    return registry, split_guard, summary


def build_data_config(
    cfg: Mapping[str, Any],
    *,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
    max_genes_per_shard: int | None,
    cis_in_dim: int | None = None,
) -> Stage2DataConfig:
    data_raw = cfg["data"]
    ident_raw = data_raw["identifiability"]
    ident_cfg = IdentifiabilityWeightConfig(
        kappa_good=float(ident_raw["kappa_good"]),
        kappa_bad=float(ident_raw["kappa_bad"]),
        unidentifiable_weight=float(ident_raw["unidentifiable_weight"]),
        decay_power=float(ident_raw["decay_power"]),
    )
    resolved_max_genes = (
        int(max_genes_per_shard)
        if max_genes_per_shard is not None
        else int(data_raw["max_genes_per_shard"])
    )
    return Stage2DataConfig(
        allowed_roles=allowed_roles,
        mode=mode,
        max_genes_per_shard=resolved_max_genes,
        max_reads_per_gene=int(data_raw["max_reads_per_gene"]),
        min_reads_per_gene=int(data_raw["min_reads_per_gene"]),
        apply_capture_calibration=bool(data_raw["apply_capture_calibration"]),
        allow_level2_calibration=bool(data_raw["allow_level2_calibration"]),
        cis_in_dim=int(cis_in_dim) if cis_in_dim is not None else int(data_raw["cis_in_dim"]),
        iso_in_dim=int(data_raw["iso_in_dim"]),
        unk_in_dim=int(data_raw["unk_in_dim"]),
        identifiability_config=ident_cfg,
        seed=int(data_raw["seed"]),
    )


def _load_optional_calibrators(
    calibrator_path: Path,
    *,
    required: bool,
) -> tuple[dict[PlatformType, HierarchicalCaptureCalibrator] | None, dict[str, Any]]:
    if calibrator_path.is_file():
        calibrators = load_hierarchical_calibrator(calibrator_path)
        return calibrators, {
            "path": str(calibrator_path),
            "loaded": True,
            "platforms": sorted(calibrators.keys()),
            "sha256": compute_file_sha256(calibrator_path),
        }
    if required:
        raise FileNotFoundError(f"Capture calibration requested but calibrator file not found: {calibrator_path}")
    return None, {"path": str(calibrator_path), "loaded": False, "platforms": [], "sha256": None}


def _convert_longbench_matrix_to_canonical_tsv(
    src_gz: Path,
    dst_tsv: Path,
    *,
    sample_id: str,
    cell_line: str,
    split_guard: Stage2SplitGuard,
    min_transcript_reads: float,
) -> int:
    """Convert GENCODE-pipe LongBench `tname\\tlen\\tnum_reads` `.tsv.gz` into canonical long-format TSV."""
    dst_tsv.parent.mkdir(parents=True, exist_ok=True)
    n_rows_written = 0
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_tsv.name}.", suffix=".tmp", dir=str(dst_tsv.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out_fh, gzip.open(src_gz, mode="rt", encoding="utf-8") as in_fh:
            header = in_fh.readline()
            if not header:
                raise ValueError(f"Empty LongBench count matrix: {src_gz}")
            out_fh.write("sample_id\tperturbation_id\tgene_id\ttranscript_id\tcount\tcell_context\tis_control\n")
            for raw_line in in_fh:
                stripped = raw_line.strip()
                if not stripped:
                    continue
                parts = stripped.split("\t")
                if len(parts) < 3:
                    continue
                tname, _, raw_count = parts[0], parts[1], parts[2]
                try:
                    count_val = float(raw_count)
                except ValueError:
                    continue
                if count_val < min_transcript_reads:
                    continue
                tokens = tname.split("|")
                if len(tokens) < 2:
                    continue
                tx_id = tokens[0].strip()
                gene_id = tokens[1].strip()
                if not tx_id or not gene_id or split_guard.is_gene_forbidden(gene_id):
                    continue
                out_fh.write(f"{sample_id}\tBASELINE\t{gene_id}\t{tx_id}\t{count_val:.6f}\t{cell_line}\ttrue\n")
                n_rows_written += 1
        os.replace(tmp_name, dst_tsv)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return n_rows_written


def ingest_longcell_matrices(
    cfg: Mapping[str, Any],
    *,
    longcell_dir: Path,
    split_guard: Stage2SplitGuard,
    train_data_cfg: Stage2DataConfig,
    max_matrix_genes: int | None,
) -> tuple[list[Stage2Dataset], dict[str, Any]]:
    lc_cfg = cfg["data"]["longcell"]
    if not bool(lc_cfg.get("enabled", True)):
        return [], {"status": "DISABLED", "files": [], "n_samples": 0, "n_genes": 0, "n_contrasts": 0}
    if not longcell_dir.is_dir():
        return [], {
            "status": "NOT_AVAILABLE",
            "reason": f"Longcell directory not found: {longcell_dir}",
            "files": [],
            "n_samples": 0,
            "n_genes": 0,
            "n_contrasts": 0,
        }

    datasets: list[Stage2Dataset] = []
    file_records: list[dict[str, Any]] = []
    ctrl_ids = frozenset(str(x) for x in lc_cfg.get("control_perturbation_ids", ("Nontarget",)))
    moa_map = {str(k): str(v) for k, v in lc_cfg.get("moa_by_perturbation", {}).items()}
    platform: PlatformType = str(lc_cfg["platform"])  # type: ignore[assignment]

    for rel_file in lc_cfg.get("files", ()):
        fpath = longcell_dir / str(rel_file)
        if not fpath.is_file():
            file_records.append({"path": str(fpath), "status": "NOT_AVAILABLE"})
            continue
        ds = load_perturbation_matrix_samples(
            fpath,
            cohort_id=str(lc_cfg["cohort_id"]),
            cell_context=str(lc_cfg["cell_context"]),
            platform=platform,
            batch_id=f"{lc_cfg['batch_id']}:{fpath.stem}",
            split_guard=split_guard,
            allowed_roles=frozenset({"train"}),
            mode="train",
            control_perturbation_ids=ctrl_ids,
            moa_by_perturbation=moa_map,
            data_config=train_data_cfg,
            max_genes=max_matrix_genes,
        )
        datasets.append(ds)
        file_records.append(
            {
                "path": str(fpath),
                "status": "OK",
                "n_samples": len(ds),
                "n_genes": len(ds.gene_ids()),
                "n_contrasts": len(ds.contrast_pairs),
            }
        )

    if not datasets:
        return [], {
            "status": "NOT_AVAILABLE",
            "reason": "No configured Longcell TSV files were present.",
            "files": file_records,
            "n_samples": 0,
            "n_genes": 0,
            "n_contrasts": 0,
        }

    merged = merge_stage2_datasets(datasets, split_guard=split_guard)
    return [merged], {
        "status": "OK",
        "files": file_records,
        "n_samples": len(merged),
        "n_genes": len(merged.gene_ids()),
        "n_contrasts": len(merged.contrast_pairs),
    }


def ingest_longbench_matrices(
    cfg: Mapping[str, Any],
    *,
    longbench_dir: Path,
    prepared_dir: Path,
    split_guard: Stage2SplitGuard,
    train_data_cfg: Stage2DataConfig,
    max_matrix_genes: int | None,
) -> tuple[list[Stage2Dataset], dict[str, Any]]:
    lb_cfg = cfg["data"]["longbench"]
    if not bool(lb_cfg.get("enabled", True)):
        return [], {"status": "DISABLED", "files": [], "n_samples": 0, "n_genes": 0, "n_contrasts": 0}
    if not longbench_dir.is_dir():
        return [], {
            "status": "NOT_AVAILABLE",
            "reason": f"LongBench counts directory not found: {longbench_dir}",
            "files": [],
            "n_samples": 0,
            "n_genes": 0,
            "n_contrasts": 0,
        }

    cell_lines = [str(c) for c in lb_cfg.get("cell_lines", ())]
    platforms: list[PlatformType] = [str(p) for p in lb_cfg.get("platforms", ())]  # type: ignore[misc]
    min_tx_reads = float(lb_cfg.get("min_transcript_reads", 1.0))

    datasets: list[Stage2Dataset] = []
    file_records: list[dict[str, Any]] = []
    for cell_line in cell_lines:
        for plat in platforms:
            prefix = _LONGBENCH_PLATFORM_PREFIX.get(plat)
            if prefix is None:
                continue
            src_gz = longbench_dir / f"{prefix}_bulk_{cell_line}_matrix.tsv.gz"
            if not src_gz.is_file():
                file_records.append({"path": str(src_gz), "cell_line": cell_line, "platform": plat, "status": "NOT_AVAILABLE"})
                continue
            sample_id = f"longbench_matrix_{cell_line.lower()}_{plat.lower()}"
            canonical_tsv = prepared_dir / "longbench" / f"{sample_id}.tsv"
            n_rows = _convert_longbench_matrix_to_canonical_tsv(
                src_gz,
                canonical_tsv,
                sample_id=sample_id,
                cell_line=cell_line,
                split_guard=split_guard,
                min_transcript_reads=min_tx_reads,
            )
            if n_rows == 0:
                file_records.append({"path": str(src_gz), "cell_line": cell_line, "platform": plat, "status": "EMPTY"})
                continue
            ds = load_perturbation_matrix_samples(
                canonical_tsv,
                cohort_id=str(lb_cfg["cohort_id"]),
                cell_context=cell_line,
                platform=plat,
                batch_id=f"longbench_counts_{plat.lower()}",
                split_guard=split_guard,
                allowed_roles=frozenset({"train"}),
                mode="train",
                control_perturbation_ids=frozenset({"BASELINE", "baseline"}),
                data_config=train_data_cfg,
                max_genes=max_matrix_genes,
            )
            datasets.append(ds)
            file_records.append(
                {
                    "path": str(src_gz),
                    "canonical_tsv": str(canonical_tsv),
                    "cell_line": cell_line,
                    "platform": plat,
                    "status": "OK",
                    "n_samples": len(ds),
                    "n_genes": len(ds.gene_ids()),
                }
            )

    if not datasets:
        return [], {
            "status": "NOT_AVAILABLE",
            "reason": "No matching LongBench matrix files were present.",
            "files": file_records,
            "n_samples": 0,
            "n_genes": 0,
            "n_contrasts": 0,
        }

    merged = merge_stage2_datasets(datasets, split_guard=split_guard)
    return [merged], {
        "status": "OK",
        "files": file_records,
        "n_samples": len(merged),
        "n_genes": len(merged.gene_ids()),
        "n_contrasts": len(merged.contrast_pairs),
    }


def discover_option_a_tsvs(configured: Sequence[str], split_dir: Path) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in configured:
        resolved = resolve_repo_path(raw)
        if not resolved.is_file():
            raise FileNotFoundError(f"Configured Option A TSV does not exist: {resolved}")
        if resolved not in seen:
            found.append(resolved)
            seen.add(resolved)
    if split_dir.is_dir():
        for pattern in ("*.tsv", "*.tsv.gz"):
            for candidate in sorted(split_dir.glob(pattern)):
                if candidate.is_file() and candidate not in seen:
                    found.append(candidate)
                    seen.add(candidate)
    return found


def ingest_option_a_split(
    tsv_paths: Sequence[Path],
    *,
    role: SplitRole,
    mode: SplitGuardMode,
    split_guard: Stage2SplitGuard,
    data_cfg: Stage2DataConfig,
    max_matrix_genes: int | None,
) -> tuple[list[Stage2Dataset], dict[str, Any]]:
    if role == "confirmation_locked":
        raise ValueError("Option A ingestion strictly forbids confirmation_locked role (D037).")
    if role == "test" and mode != "eval_test":
        raise ValueError(f"Option A test ingestion requires mode='eval_test', got mode={mode!r}.")
    split_guard.assert_roles_allowed(frozenset({role}), mode=mode)
    if not tsv_paths:
        return [], {"status": "NOT_AVAILABLE", "files": [], "n_samples": 0, "n_genes": 0, "n_contrasts": 0}

    datasets: list[Stage2Dataset] = []
    records: list[dict[str, Any]] = []
    for path in tsv_paths:
        ds = load_perturbation_matrix_samples(
            path,
            cohort_id=f"option_a_{role}_{path.stem}",
            cell_context="ENCODE_RBP_KD",
            platform="ILLUMINA_SR",
            batch_id=f"option_a_{path.stem}",
            split_guard=split_guard,
            allowed_roles=frozenset({role}),
            mode=mode,
            data_config=data_cfg,
            max_genes=max_matrix_genes,
        )
        datasets.append(ds)
        records.append(
            {
                "path": str(path),
                "status": "OK",
                "n_samples": len(ds),
                "n_genes": len(ds.gene_ids()),
                "n_contrasts": len(ds.contrast_pairs),
            }
        )

    merged = merge_stage2_datasets(datasets, split_guard=split_guard)
    return [merged], {
        "status": "OK",
        "files": records,
        "n_samples": len(merged),
        "n_genes": len(merged.gene_ids()),
        "n_contrasts": len(merged.contrast_pairs),
    }


def ingest_supplementary_train_val(
    cfg: Mapping[str, Any],
    *,
    longcell_dir: Path,
    longbench_dir: Path,
    option_a_dir: Path,
    prepared_dir: Path,
    split_guard: Stage2SplitGuard,
    train_data_cfg: Stage2DataConfig,
    val_data_cfg: Stage2DataConfig | None,
    max_matrix_genes: int | None,
) -> tuple[list[Stage2Dataset], list[Stage2Dataset], dict[str, Any]]:
    """Ingest enabled `Longcell`, `LongBench`, and `Option A` (`train`/`val`) supplementary cohorts."""
    longcell_ds, longcell_info = ingest_longcell_matrices(
        cfg,
        longcell_dir=longcell_dir,
        split_guard=split_guard,
        train_data_cfg=train_data_cfg,
        max_matrix_genes=max_matrix_genes,
    )
    longbench_ds, longbench_info = ingest_longbench_matrices(
        cfg,
        longbench_dir=longbench_dir,
        prepared_dir=prepared_dir,
        split_guard=split_guard,
        train_data_cfg=train_data_cfg,
        max_matrix_genes=max_matrix_genes,
    )

    option_a_cfg = cfg["data"].get("option_a", {})
    disabled = {"status": "DISABLED", "files": [], "n_samples": 0, "n_genes": 0, "n_contrasts": 0}
    if bool(option_a_cfg.get("enabled", True)):
        train_paths = discover_option_a_tsvs(option_a_cfg.get("train_tsvs", ()), option_a_dir / "train")
        opt_a_train_ds, opt_a_train_info = ingest_option_a_split(
            train_paths,
            role="train",
            mode="train",
            split_guard=split_guard,
            data_cfg=train_data_cfg,
            max_matrix_genes=max_matrix_genes,
        )
        if val_data_cfg is not None:
            val_paths = discover_option_a_tsvs(option_a_cfg.get("val_tsvs", ()), option_a_dir / "val")
            opt_a_val_ds, opt_a_val_info = ingest_option_a_split(
                val_paths,
                role="val",
                mode="val",
                split_guard=split_guard,
                data_cfg=val_data_cfg,
                max_matrix_genes=max_matrix_genes,
            )
        else:
            opt_a_val_ds, opt_a_val_info = [], {"status": "SKIPPED", "files": [], "n_samples": 0, "n_genes": 0, "n_contrasts": 0}
    else:
        opt_a_train_ds, opt_a_train_info = [], dict(disabled)
        opt_a_val_ds, opt_a_val_info = [], dict(disabled)

    info = {
        "longcell": longcell_info,
        "longbench": longbench_info,
        "option_a_train": opt_a_train_info,
        "option_a_val": opt_a_val_info,
    }
    return [*longcell_ds, *longbench_ds, *opt_a_train_ds], opt_a_val_ds, info


def ingest_supplementary_test(
    cfg: Mapping[str, Any],
    *,
    option_a_dir: Path,
    split_guard: Stage2SplitGuard,
    test_data_cfg: Stage2DataConfig,
    max_matrix_genes: int | None,
) -> tuple[list[Stage2Dataset], dict[str, Any]]:
    """Ingest enabled `Option A` `test` tables strictly in `mode='eval_test'` with `Stage2SplitGuard` filtering."""
    option_a_cfg = cfg["data"].get("option_a", {})
    if not bool(option_a_cfg.get("enabled", True)):
        return [], {"status": "DISABLED", "files": [], "n_samples": 0, "n_genes": 0, "n_contrasts": 0}
    test_paths = discover_option_a_tsvs(option_a_cfg.get("test_tsvs", ()), option_a_dir / "test")
    return ingest_option_a_split(
        test_paths,
        role="test",
        mode="eval_test",
        split_guard=split_guard,
        data_cfg=test_data_cfg,
        max_matrix_genes=max_matrix_genes,
    )


def _save_gene_windows_jsonl_gz(
    windows: Mapping[str, GeneSequenceWindow],
    output_path: Path,
) -> str:
    """Persist `D037`-clean extracted `GRCh38` gene windows atomically as `.jsonl.gz` and return SHA-256."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "wb") as raw_fh, gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            for gene_id in sorted(windows.keys()):
                win = windows[gene_id]
                record = {
                    "gene_id": win.locus.gene_id,
                    "gene_symbol": win.locus.gene_symbol,
                    "chrom": win.locus.chrom,
                    "strand": win.locus.strand,
                    "tx_start": win.locus.tx_start,
                    "tx_end": win.locus.tx_end,
                    "window_start": win.locus.window_start,
                    "window_end": win.locus.window_end,
                    "center_bp": win.center_bp,
                    "window_bp": win.window_bp,
                    "gc_fraction": win.gc_fraction,
                    "sequence_sha256": win.sequence_sha256,
                    "site_offsets_bp": [list(pair) for pair in win.site_offsets_bp],
                    "exon_junction_coords": [list(pair) for pair in win.locus.exon_junction_coords],
                    "transcript_ids": list(win.locus.transcript_ids),
                    "sequence": win.sequence,
                }
                line = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
                gz_fh.write(line.encode("utf-8"))
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return compute_file_sha256(output_path)


_GTF_LOCKED_BASE_GENE_CACHE: dict[tuple[str, frozenset[str]], frozenset[str]] = {}


def _normalize_chrom_name(raw_chrom: str) -> str:
    clean = raw_chrom.strip().lower()
    if clean.startswith("chr"):
        clean = clean[3:]
    return f"chr{clean}"


def load_d037_locked_chrom_base_genes(gtf_path: Path, split_guard: Stage2SplitGuard) -> frozenset[str]:
    """Return base Ensembl gene IDs mapped to `D037` confirmation-locked chromosomes (`chr8/9/18`)."""
    if not gtf_path.is_file():
        return frozenset()
    locked_chroms = frozenset(_normalize_chrom_name(str(c)) for c in split_guard.manifest.policy.confirmation_chromosomes)
    cache_key = (str(gtf_path.resolve()), locked_chroms)
    cached = _GTF_LOCKED_BASE_GENE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    opener = gzip.open if gtf_path.suffix == ".gz" else Path.open
    locked_base: set[str] = set()
    with opener(gtf_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            if _normalize_chrom_name(parts[0]) not in locked_chroms:
                continue
            attr = parts[8]
            idx = attr.find('gene_id "')
            if idx < 0:
                continue
            end_idx = attr.find('"', idx + 9)
            if end_idx < 0:
                continue
            locked_base.add(strip_ensembl_version(attr[idx + 9 : end_idx]))
    result = frozenset(locked_base)
    _GTF_LOCKED_BASE_GENE_CACHE[cache_key] = result
    return result


def filter_dataset_d037_chromosomes(
    dataset: Stage2Dataset,
    gtf_path: Path,
    split_guard: Stage2SplitGuard,
) -> tuple[Stage2Dataset, list[str]]:
    """Exclude samples whose genes map to `D037` confirmation-locked chromosomes (`chr8/9/18`)."""
    locked_base = load_d037_locked_chrom_base_genes(gtf_path, split_guard)
    if not locked_base:
        return dataset, []
    kept = []
    dropped: set[str] = set()
    for sample in dataset.samples:
        if strip_ensembl_version(sample.gene_id) in locked_base:
            dropped.add(sample.gene_id)
        else:
            kept.append(sample)
    if not dropped:
        return dataset, []
    return Stage2Dataset(samples=kept, contrast_pairs=build_within_platform_contrasts(kept)), sorted(dropped)


def _summarize_dataset(dataset: Stage2Dataset, *, state_dim: int, pert_dim: int) -> dict[str, Any]:
    descriptors = build_perturbation_descriptors(dataset.samples, state_dim=state_dim, pert_dim=pert_dim)
    for desc in descriptors.values():
        if desc.is_control and not np.array_equal(desc.pert_vector, desc.control_pert_vector):
            raise AssertionError(f"Control descriptor violated exact control anchor invariant: {desc.sample_id}")
    return {
        "n_samples": len(dataset),
        "n_unique_genes": len(dataset.gene_ids()),
        "n_identifiable_samples": sum(1 for s in dataset.samples if float(s.identifiability_weight) > 0.0),
        "n_contrast_pairs": len(dataset.contrast_pairs),
        "n_descriptors": len(descriptors),
        "n_control_descriptors": sum(1 for d in descriptors.values() if d.is_control),
        "platforms": list(dataset.platform_vocab()),
        "batches": list(dataset.batch_vocab()),
    }


def _extract_and_persist_windows(
    *,
    gtf_path: Path,
    fasta_path: Path,
    gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    window_bp: int,
    windows_path: Path,
) -> dict[str, Any]:
    if not (gtf_path.is_file() and fasta_path.is_file()):
        missing = [str(p) for p in (gtf_path, fasta_path) if not p.is_file()]
        return {
            "status": "NOT_AVAILABLE",
            "reason": f"Missing reference files: {missing}",
            "gtf_path": str(gtf_path),
            "fasta_path": str(fasta_path),
            "window_bp": window_bp,
            "n_requested_genes": len(gene_ids),
            "n_extracted_genes": 0,
            "d037_violations": [],
            "artifact_path": None,
            "artifact_sha256": None,
        }

    windows = extract_gene_junction_windows(
        gtf_path,
        fasta_path,
        gene_ids,
        split_guard,
        window_bp=window_bp,
        allow_d037_eval_only=False,
    )
    window_violations = list(split_guard.audit_gene_ids_clean(sorted(windows.keys())))
    if window_violations:
        raise AssertionError(f"D037 leakage detected in extracted GRCh38 windows: {window_violations[:10]}")
    windows_sha256 = _save_gene_windows_jsonl_gz(windows, windows_path)
    gc_values = [w.gc_fraction for w in windows.values()]
    return {
        "status": "OK",
        "gtf_path": str(gtf_path),
        "fasta_path": str(fasta_path),
        "window_bp": window_bp,
        "n_requested_genes": len(gene_ids),
        "n_extracted_genes": len(windows),
        "mean_gc_fraction": float(np.mean(gc_values)) if gc_values else 0.0,
        "d037_violations": window_violations,
        "artifact_path": str(windows_path),
        "artifact_sha256": windows_sha256,
    }


def _collect_optional_test_gene_ids(
    cfg: Mapping[str, Any],
    *,
    include_test: bool,
    store_root: Path,
    option_a_dir: Path,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator] | None,
    split_guard: Stage2SplitGuard,
    max_genes_per_shard: int | None,
    max_matrix_genes: int,
) -> list[str]:
    """Collect `D037`-clean `test` gene IDs ONLY for frozen GRCh38 DNA sequence window extraction."""
    if not include_test:
        return []
    test_data_cfg = build_data_config(
        cfg,
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        max_genes_per_shard=max_genes_per_shard,
    )
    test_store_ds = load_stage2_split_dataset(store_root, split_guard, calibrators=calibrators, config=test_data_cfg)
    opt_a_test_ds, _ = ingest_supplementary_test(
        cfg,
        option_a_dir=option_a_dir,
        split_guard=split_guard,
        test_data_cfg=test_data_cfg,
        max_matrix_genes=max_matrix_genes,
    )
    test_genes = set(test_store_ds.gene_ids())
    for ds in opt_a_test_ds:
        test_genes.update(ds.gene_ids())
    return sorted(test_genes)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare D037-clean GRCh38 gene junction windows and perturbation matrices for M14 Stage 2-B.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to M14 Stage 2-B TOML config (default: configs/m14_stage2b.toml).",
    )
    parser.add_argument(
        "--max-genes-per-shard",
        type=int,
        default=None,
        help="Override maximum genes loaded per IsoPerturbBench v1 shard.",
    )
    parser.add_argument(
        "--window-bp",
        type=int,
        default=None,
        help="Override GRCh38 centered DNA sequence window size (positive even integer).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override output directory for prepared features and auditable summary JSON.",
    )
    parser.add_argument(
        "--include-test-cis-windows",
        action="store_true",
        help="Also extract frozen GRCh38 DNA sequence windows for D037-clean test genes (never merges test into train/val).",
    )
    parser.add_argument("--store-root", type=Path, default=None, help="Override IsoPerturbBench v1 store root.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--calibrator-path", type=Path, default=None, help="Override M12.5 calibrator JSON path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--fasta-path", type=Path, default=None, help="Override GRCh38 genome FASTA path.")
    parser.add_argument("--longcell-dir", type=Path, default=None, help="Override persisted Longcell processed directory.")
    parser.add_argument("--longbench-counts-dir", type=Path, default=None, help="Override persisted LongBench counts directory.")
    parser.add_argument("--option-a-dir", type=Path, default=None, help="Override optional Option A processed TSV directory.")
    parser.add_argument("--max-matrix-genes", type=int, default=None, help="Override max genes per supplementary perturbation TSV.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    paths_cfg = cfg["paths"]
    data_raw = cfg["data"]
    trans_cfg = cfg["model"]["trans"]

    store_root = resolve_cli_path(args.store_root, paths_cfg, "store_root", require_exists_if_override=True, expect_dir=True)
    manifest_path = resolve_cli_path(args.manifest_path, paths_cfg, "manifest_path", require_exists_if_override=True)
    calibrator_path = resolve_cli_path(args.calibrator_path, paths_cfg, "calibrator_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, paths_cfg, "gtf_path", require_exists_if_override=True)
    fasta_path = resolve_cli_path(args.fasta_path, paths_cfg, "fasta_path", require_exists_if_override=True)
    longcell_dir = resolve_cli_path(args.longcell_dir, paths_cfg, "longcell_dir", require_exists_if_override=True, expect_dir=True)
    longbench_dir = resolve_cli_path(
        args.longbench_counts_dir, paths_cfg, "longbench_counts_dir", require_exists_if_override=True, expect_dir=True
    )
    option_a_dir = resolve_cli_path(args.option_a_dir, paths_cfg, "option_a_dir", require_exists_if_override=True, expect_dir=True)
    output_dir = resolve_cli_path(args.output_dir, paths_cfg, "output_dir")
    output_dir.mkdir(parents=True, exist_ok=True)

    window_bp = int(args.window_bp) if args.window_bp is not None else int(data_raw["window_bp"])
    max_matrix_genes = int(args.max_matrix_genes) if args.max_matrix_genes is not None else int(data_raw.get("max_matrix_genes", 256))

    _, split_guard, governance_summary = _verify_governance(
        cfg, manifest_path, include_test_cis_windows=bool(args.include_test_cis_windows)
    )
    calibrators, calibrator_info = _load_optional_calibrators(
        calibrator_path,
        required=bool(data_raw["apply_capture_calibration"]) and args.calibrator_path is not None,
    )

    train_data_cfg = build_data_config(
        cfg, allowed_roles=frozenset({"train"}), mode="train", max_genes_per_shard=args.max_genes_per_shard
    )
    val_data_cfg = build_data_config(
        cfg, allowed_roles=frozenset({"val"}), mode="val", max_genes_per_shard=args.max_genes_per_shard
    )

    train_store_ds = load_stage2_split_dataset(store_root, split_guard, calibrators=calibrators, config=train_data_cfg)
    val_store_ds = load_stage2_split_dataset(store_root, split_guard, calibrators=calibrators, config=val_data_cfg)
    if len(train_store_ds) == 0 or len(val_store_ds) == 0:
        raise RuntimeError(f"Empty train ({len(train_store_ds)}) or val ({len(val_store_ds)}) store dataset: {store_root}")

    supp_train_ds, supp_val_ds, supp_info = ingest_supplementary_train_val(
        cfg,
        longcell_dir=longcell_dir,
        longbench_dir=longbench_dir,
        option_a_dir=option_a_dir,
        prepared_dir=output_dir / "prepared_tables",
        split_guard=split_guard,
        train_data_cfg=train_data_cfg,
        val_data_cfg=val_data_cfg,
        max_matrix_genes=max_matrix_genes,
    )

    all_train_parts = [train_store_ds, *supp_train_ds]
    merged_train = merge_stage2_datasets(all_train_parts, split_guard=split_guard) if len(all_train_parts) > 1 else train_store_ds
    all_val_parts = [val_store_ds, *supp_val_ds]
    merged_val = merge_stage2_datasets(all_val_parts, split_guard=split_guard) if len(all_val_parts) > 1 else val_store_ds

    merged_train, dropped_train_chrom = filter_dataset_d037_chromosomes(merged_train, gtf_path, split_guard)
    merged_val, dropped_val_chrom = filter_dataset_d037_chromosomes(merged_val, gtf_path, split_guard)

    test_cis_gene_ids = _collect_optional_test_gene_ids(
        cfg,
        include_test=bool(args.include_test_cis_windows),
        store_root=store_root,
        option_a_dir=option_a_dir,
        calibrators=calibrators,
        split_guard=split_guard,
        max_genes_per_shard=args.max_genes_per_shard,
        max_matrix_genes=max_matrix_genes,
    )
    locked_base_genes = load_d037_locked_chrom_base_genes(gtf_path, split_guard)
    if locked_base_genes:
        test_cis_gene_ids = [g for g in test_cis_gene_ids if strip_ensembl_version(g) not in locked_base_genes]

    all_gene_ids = sorted(set(merged_train.gene_ids()) | set(merged_val.gene_ids()) | set(test_cis_gene_ids))
    d037_violations = list(split_guard.audit_gene_ids_clean(all_gene_ids))
    if d037_violations:
        raise AssertionError(f"D037 leakage detected in prepared gene universe: {d037_violations[:10]}")

    windows_info = _extract_and_persist_windows(
        gtf_path=gtf_path,
        fasta_path=fasta_path,
        gene_ids=all_gene_ids,
        split_guard=split_guard,
        window_bp=window_bp,
        windows_path=output_dir / "gene_sequence_windows.jsonl.gz",
    )

    state_dim = int(trans_cfg["state_dim"])
    pert_dim = int(trans_cfg["pert_dim"])
    summary_body: dict[str, Any] = {
        "schema_version": STAGE2_SCHEMA_VERSION,
        "feature_cache_schema_version": FEATURE_CACHE_SCHEMA_VERSION,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(args.config),
        "output_dir": str(output_dir),
        "max_genes_per_shard": train_data_cfg.max_genes_per_shard,
        "window_bp": window_bp,
        "governance": {
            **governance_summary,
            "d037_gene_violations": d037_violations,
            "d037_locked_chrom_genes_filtered_train": len(dropped_train_chrom),
            "d037_locked_chrom_genes_filtered_val": len(dropped_val_chrom),
        },
        "calibrator": calibrator_info,
        "splits": {
            "train_store_only": _summarize_dataset(train_store_ds, state_dim=state_dim, pert_dim=pert_dim),
            "train_merged": _summarize_dataset(merged_train, state_dim=state_dim, pert_dim=pert_dim),
            "val_merged": _summarize_dataset(merged_val, state_dim=state_dim, pert_dim=pert_dim),
            "test_cis_window_only_genes": len(test_cis_gene_ids),
        },
        "supplementary_matrices": supp_info,
        "sequence_windows": windows_info,
    }
    summary_payload: dict[str, Any] = {
        **summary_body,
        "summary_sha256": canonical_json_sha256(summary_body),
    }

    summary_path = output_dir / "features_summary.json"
    atomic_write_json(summary_path, summary_payload)

    print(
        json.dumps(
            {
                "passed": True,
                "summary_path": str(summary_path),
                "summary_sha256": summary_payload["summary_sha256"],
                "train_samples": summary_body["splits"]["train_merged"]["n_samples"],
                "val_samples": summary_body["splits"]["val_merged"]["n_samples"],
                "n_unique_genes": len(all_gene_ids),
                "test_cis_window_only_genes": len(test_cis_gene_ids),
                "windows_status": windows_info["status"],
                "n_extracted_windows": windows_info["n_extracted_genes"],
                "d037_gene_violations": len(d037_violations),
                "confirmation_locked_touched": False,
                "alphagenome_touched": False,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
