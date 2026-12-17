#!/usr/bin/env python3
"""M14.5 Stage 2-C ENCODE RBP KD + Longcell Perturbation Corpus Builder (`M14.5-T3`, `D037`/`D038`/`D042`).

Builds the scaled `Stage 2-C` perturbation corpus across:
  1. ENCODE Portal `GRCh38` RBP shRNA/CRISPR RNA-seq transcript quantification `.tsv` files
     with matched isogenic controls (`0` BAM/FASTQ downloads, resumable cache under
     `data/m145_stage2c/encode_raw/`).
  2. Persisted local `Longcell` Jurkat (`main.zip`) per-RBP pseudobulk isoform tables (`0` downloads).

Invariants enforced:
  - Zero import-time network calls; supports `--dry-run` and `--offline-smoke` cleanly.
  - `allow_training_on_eval_only_outputs == False` unconditionally (`D037`/`D038`).
  - Strict multi-axis disjointness (`HepG2` `train`/`val` with disjoint RBPs, `K562` held-out cell
    line + held-out MoA targets `TARDBP`/`SF3B4`/`SRRM4`/`FMR1`/`SRSF1` in `test`), audited fail-fast
    via `audit_multi_axis_disjointness`.
  - Train-only splicing gene panel selection (`select_train_splicing_gene_panel`) + `D037` gene &
    `chr8`/`chr9`/`chr18` chromosome exclusion + control-bound `anchor_logits` (`< 1e-12`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from m14_prepare_features import (  # noqa: E402
    atomic_write_json,
    canonical_json_sha256,
    filter_dataset_d037_chromosomes,
    load_d037_locked_chrom_base_genes,
    load_toml_config,
    resolve_cli_path,
)

from read2iso.stage1r.bench import SplitRole  # noqa: E402
from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage1r.store import compute_file_sha256  # noqa: E402
from read2iso.stage2 import (  # noqa: E402
    OpenWeightLicenseRegistry,
    SplitGuardMode,
    Stage2Dataset,
    Stage2SplitGuard,
)
from read2iso.stage2.encode_perturb import (  # noqa: E402
    ENCODE_CORPUS_SCHEMA_VERSION,
    EncodeCorpusBuildConfig,
    EncodeCorpusManifest,
    EncodeExperimentRecord,
    EncodeQuantFileSpec,
    LongcellDemuxSummary,
    MultiAxisSplitAuditReport,
    MultiAxisSplitPolicy,
    assign_experiment_split,
    audit_multi_axis_disjointness,
    build_encode_stage2_dataset,
    demux_longcell_zip,
    fetch_encode_rbp_experiments,
    infer_rbp_moa_family,
    normalize_rbp_symbol,
    parse_rsem_transcript_quant_tsv,
    select_train_splicing_gene_panel,
)
from read2iso.stage2.features import (  # noqa: E402
    GeneSequenceWindow,
    extract_gene_junction_windows,
    merge_stage2_datasets,
)

DEFAULT_CONFIG_PATH = Path("configs/m145_stage2c.toml")
ENCODE_PORTAL_BASE_URL = "https://www.encodeproject.org"
_VALID_ACCESSION_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_ALLOWED_ENCODE_HOSTS = frozenset({"www.encodeproject.org", "encodeproject.org", "encode-public.s3.amazonaws.com"})
_FORBIDDEN_DOWNLOAD_SUFFIXES = (".bam", ".fastq", ".fastq.gz", ".fq", ".fq.gz", ".bigwig", ".bw", ".bed", ".bed.gz")
_ALLOWED_QUANT_SUFFIXES = (".tsv", ".tsv.gz")
_PROTECTED_LONGCELL_RBPS = frozenset({"HNRNPLL", "PCBP2", "HNRNPD", "CELF2"})
_CORPUS_TSV_COLUMNS = (
    "sample_id",
    "role",
    "cohort_id",
    "cell_context",
    "perturbation_id",
    "moa_family",
    "platform",
    "batch_id",
    "is_control",
    "gene_id",
    "transcript_id",
    "count",
)
_CORPUS_TSV_HEADER = "\t".join(_CORPUS_TSV_COLUMNS) + "\n"


# ---------------------------------------------------------------------------
# Shared M14.5 Governance, Config, and Corpus I/O Helpers
# ---------------------------------------------------------------------------


def verify_m145_governance(
    cfg: Mapping[str, Any],
    manifest_path: Path,
    *,
    allow_test_role: bool = False,
) -> tuple[OpenWeightLicenseRegistry, Stage2SplitGuard, dict[str, Any]]:
    """Verify `D037`/`D038` open-weight licensing and `Stage2SplitGuard` invariants."""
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
    if allow_test_role:
        split_guard.assert_roles_allowed(frozenset({"test"}), mode="eval_test")

    summary: dict[str, Any] = {
        "allow_training_on_eval_only_outputs": False,
        "alphagenome_touched": False,
        "confirmation_locked_touched": False,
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


def build_multi_axis_policy(
    cfg: Mapping[str, Any],
    *,
    min_train_rbps: int | None = None,
    min_val_rbps: int | None = None,
    extra_test_rbps: Sequence[str] = (),
) -> MultiAxisSplitPolicy:
    """Build `MultiAxisSplitPolicy` strictly from `configs/m145_stage2c.toml`."""
    ec = cfg["encode_corpus"]
    test_cells = frozenset(str(c) for c in ec["test_cell_lines"])
    test_rbps = frozenset(normalize_rbp_symbol(str(r)) for r in (*ec["test_rbps"], *extra_test_rbps))
    val_rbps = frozenset(normalize_rbp_symbol(str(r)) for r in ec["val_rbps"])
    return MultiAxisSplitPolicy(
        test_cell_lines=test_cells,
        test_rbps=test_rbps,
        val_rbps=val_rbps,
        min_train_rbps=int(min_train_rbps) if min_train_rbps is not None else 1,
        min_val_rbps=int(min_val_rbps) if min_val_rbps is not None else 1,
        allow_training_on_eval_only_outputs=False,
    )


def build_encode_corpus_config(
    cfg: Mapping[str, Any],
    *,
    cis_in_dim: int | None = None,
    iso_in_dim: int | None = None,
    unk_in_dim: int | None = None,
    max_genes: int | None = None,
    seed: int | None = None,
) -> EncodeCorpusBuildConfig:
    """Build `EncodeCorpusBuildConfig` from `[encode_corpus]` config block."""
    ec = cfg["encode_corpus"]
    return EncodeCorpusBuildConfig(
        max_genes=int(max_genes) if max_genes is not None else int(ec["max_genes"]),
        min_transcripts_per_gene=int(ec["min_transcripts_per_gene"]),
        max_transcripts_per_gene=int(ec["max_transcripts_per_gene"]),
        min_total_count_per_gene=float(ec["min_total_count_per_gene"]),
        min_abs_delta_psi_for_panel=float(ec["min_abs_delta_psi_for_panel"]),
        max_reads_per_gene=int(ec["max_reads_per_gene"]),
        min_reads_per_gene=int(ec["min_reads_per_gene"]),
        cis_in_dim=int(cis_in_dim) if cis_in_dim is not None else int(ec["cis_in_dim"]),
        iso_in_dim=int(iso_in_dim) if iso_in_dim is not None else int(ec["iso_in_dim"]),
        unk_in_dim=int(unk_in_dim) if unk_in_dim is not None else int(ec["unk_in_dim"]),
        bind_control_anchors=bool(ec["bind_control_anchors"]),
        seed=int(seed) if seed is not None else int(ec["seed"]),
    )


def assert_control_bound_anchors(dataset: Stage2Dataset, *, split_label: str) -> None:
    """Verify every `(treated, control)` pair shares identical control-bound `anchor_logits`."""
    for pair in dataset.contrast_pairs:
        if not np.allclose(pair.treated.anchor_logits, pair.control.anchor_logits, atol=1e-12, rtol=0.0):
            max_diff = float(np.max(np.abs(pair.treated.anchor_logits - pair.control.anchor_logits)))
            raise AssertionError(
                f"Control-bound anchor_logits invariant violated on {split_label} "
                f"({pair.treated.sample_id} vs {pair.control.sample_id}, gene={pair.gene_id}): max_diff={max_diff}"
            )


def save_corpus_split_tsv_gz(dataset: Stage2Dataset, output_path: Path, *, role: SplitRole) -> str:
    """Atomically persist a `Stage2Dataset` split to compact canonical `.tsv.gz` and return SHA-256."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "wb") as raw_fh, gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            gz_fh.write(_CORPUS_TSV_HEADER.encode("utf-8"))
            for sample in sorted(dataset.samples, key=lambda s: (s.cohort_id, s.sample_id, s.gene_id)):
                col_sums = np.asarray(sample.likelihoods.a.sum(axis=0), dtype=np.float64).ravel()
                n_tx = min(len(sample.transcript_ids), int(col_sums.shape[0]))
                is_ctrl_str = "true" if sample.is_control else "false"
                for idx in range(n_tx):
                    cnt = max(0.0, float(col_sums[idx]))
                    line = (
                        f"{sample.sample_id}\t{role}\t{sample.cohort_id}\t{sample.cell_context}\t"
                        f"{sample.perturbation_id}\t{sample.moa_family}\t{sample.platform}\t"
                        f"{sample.batch_id}\t{is_ctrl_str}\t{sample.gene_id}\t{sample.transcript_ids[idx]}\t{cnt:.6f}\n"
                    )
                    gz_fh.write(line.encode("utf-8"))
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return compute_file_sha256(output_path)


def _parse_corpus_tsv_by_cohort(
    tsv_gz_path: Path,
    *,
    role: SplitRole,
) -> tuple[
    dict[str, dict[str, dict[str, dict[str, float]]]],
    dict[str, dict[str, dict[str, object]]],
    dict[str, set[str]],
    dict[str, PlatformType],
]:
    counts_by_cohort: dict[str, dict[str, dict[str, dict[str, float]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    meta_by_cohort: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    genes_by_cohort: dict[str, set[str]] = defaultdict(set)
    platform_by_cohort: dict[str, PlatformType] = {}

    opener = gzip.open if tsv_gz_path.suffix == ".gz" else Path.open
    with opener(tsv_gz_path, mode="rt", encoding="utf-8") as fh:
        header = fh.readline()
        if not header:
            raise ValueError(f"Empty M14.5 corpus split table: {tsv_gz_path}")
        col_idx = {c.strip(): i for i, c in enumerate(header.rstrip("\r\n").split("\t"))}
        missing = [c for c in _CORPUS_TSV_COLUMNS if c not in col_idx]
        if missing:
            raise ValueError(f"Corpus table {tsv_gz_path} missing required columns: {missing}")

        for raw_line in fh:
            stripped = raw_line.rstrip("\r\n")
            if not stripped:
                continue
            p = stripped.split("\t")
            row_role = p[col_idx["role"]].strip()
            if row_role != role:
                raise ValueError(f"Role mismatch in {tsv_gz_path}: expected {role!r}, found {row_role!r}")
            sid, cohort_id = p[col_idx["sample_id"]].strip(), p[col_idx["cohort_id"]].strip()
            gid, tx_id = p[col_idx["gene_id"]].strip(), p[col_idx["transcript_id"]].strip()
            platform: PlatformType = p[col_idx["platform"]].strip()  # type: ignore[assignment]
            counts_by_cohort[cohort_id][sid][gid][tx_id] = float(p[col_idx["count"]])
            genes_by_cohort[cohort_id].add(gid)
            platform_by_cohort.setdefault(cohort_id, platform)
            if sid not in meta_by_cohort[cohort_id]:
                meta_by_cohort[cohort_id][sid] = {
                    "role": role,
                    "cohort_id": cohort_id,
                    "cell_context": p[col_idx["cell_context"]].strip(),
                    "perturbation_id": p[col_idx["perturbation_id"]].strip(),
                    "moa_family": p[col_idx["moa_family"]].strip(),
                    "platform": platform,
                    "batch_id": p[col_idx["batch_id"]].strip(),
                    "is_control": p[col_idx["is_control"]].strip().lower() == "true",
                }
    return counts_by_cohort, meta_by_cohort, genes_by_cohort, platform_by_cohort


def load_corpus_split_tsv_gz(
    tsv_gz_path: Path,
    *,
    role: SplitRole,
    mode: SplitGuardMode,
    split_guard: Stage2SplitGuard,
    build_cfg: EncodeCorpusBuildConfig,
    gtf_path: Path | None = None,
) -> Stage2Dataset:
    """Reload a persisted M14.5 compact `.tsv.gz` split into a `D037`-audited `Stage2Dataset`."""
    if not tsv_gz_path.is_file():
        raise FileNotFoundError(f"M14.5 corpus split table not found: {tsv_gz_path}")
    split_guard.assert_roles_allowed(frozenset({role}), mode=mode)

    counts_by_cohort, meta_by_cohort, genes_by_cohort, plat_by_cohort = _parse_corpus_tsv_by_cohort(tsv_gz_path, role=role)
    datasets: list[Stage2Dataset] = []
    for cohort_id in sorted(counts_by_cohort.keys()):
        ds = build_encode_stage2_dataset(
            counts_by_cohort[cohort_id],
            meta_by_cohort[cohort_id],
            selected_gene_ids=sorted(genes_by_cohort[cohort_id]),
            split_guard=split_guard,
            allowed_roles=frozenset({role}),
            mode=mode,
            cohort_id=cohort_id,
            platform=plat_by_cohort[cohort_id],
            config=build_cfg,
        )
        if len(ds) > 0:
            datasets.append(ds)

    if not datasets:
        raise RuntimeError(f"Reloading {tsv_gz_path} produced zero valid Stage2 samples.")
    merged = merge_stage2_datasets(datasets, split_guard=split_guard) if len(datasets) > 1 else datasets[0]
    if gtf_path is not None and gtf_path.is_file():
        merged, _ = filter_dataset_d037_chromosomes(merged, gtf_path, split_guard)
    if build_cfg.bind_control_anchors:
        assert_control_bound_anchors(merged, split_label=role)
    return merged


def load_corpus_manifest(corpus_dir: Path) -> dict[str, Any]:
    """Load `corpus_manifest.json` from a built M14.5 corpus directory."""
    manifest_path = corpus_dir / "corpus_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"M14.5 corpus manifest not found: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_gene_windows_jsonl_gz(windows: Mapping[str, GeneSequenceWindow], output_path: Path) -> str:
    """Atomically persist `D037`-clean extracted `GRCh38` gene windows as `.jsonl.gz` and return SHA-256."""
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
                    "site_offsets_bp": [list(p) for p in win.site_offsets_bp],
                    "exon_junction_coords": [list(p) for p in win.locus.exon_junction_coords],
                    "transcript_ids": list(win.locus.transcript_ids),
                    "sequence": win.sequence,
                }
                gz_fh.write((json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8"))
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return compute_file_sha256(output_path)


# ---------------------------------------------------------------------------
# Resumable ENCODE Metadata Fetch & Lightweight Quant TSV Downloader
# ---------------------------------------------------------------------------


def _compute_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_cached_json_fetcher(
    cache_dir: Path,
    *,
    timeout_seconds: float,
    max_retries: int,
    refresh: bool = False,
) -> Callable[[str], Mapping[str, object]]:
    """Build a resumable disk-caching JSON fetcher for ENCODE Portal REST queries."""
    search_cache_dir = cache_dir / "search_cache"
    search_cache_dir.mkdir(parents=True, exist_ok=True)

    def _fetch(url: str) -> Mapping[str, object]:
        cached_path = search_cache_dir / f"{hashlib.sha256(url.encode('utf-8')).hexdigest()}.json"
        if cached_path.is_file() and not refresh:
            with cached_path.open("r", encoding="utf-8") as fh:
                return json.load(fh)

        last_err: Exception | None = None
        for attempt in range(max(1, max_retries)):
            req = urllib.request.Request(
                url,
                headers={"Accept": "application/json", "User-Agent": "read2iso-m145-stage2c/1.0"},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                atomic_write_json(cached_path, payload)
                return payload
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
                last_err = exc
                if attempt + 1 < max(1, max_retries):
                    time.sleep(min(8.0, 1.5 * (2**attempt)))
        raise RuntimeError(f"Failed ENCODE metadata fetch after {max_retries} attempts ({url}): {last_err}") from last_err

    return _fetch


def _validate_quant_file_spec(spec: EncodeQuantFileSpec) -> str:
    """Enforce safe accession, zero BAM/FASTQ downloads, and strictly GRCh38 `.tsv`/`.tsv.gz` files."""
    acc = spec.accession.strip()
    if not acc or ".." in acc or not _VALID_ACCESSION_RE.match(acc):
        raise ValueError(f"Refusing unsafe ENCODE file accession: {spec.accession!r}")
    if spec.assembly.strip() != "GRCh38":
        raise ValueError(f"Refusing non-GRCh38 file {acc}: assembly={spec.assembly!r}")
    href_lower = spec.href.strip().lower()
    if any(href_lower.endswith(bad) for bad in _FORBIDDEN_DOWNLOAD_SUFFIXES):
        raise ValueError(f"Refusing forbidden heavy/raw file {acc}: href={spec.href!r}")
    if not any(href_lower.endswith(ok) for ok in _ALLOWED_QUANT_SUFFIXES):
        raise ValueError(f"Refusing non-TSV quant file {acc}: href={spec.href!r}")
    return ".tsv.gz" if href_lower.endswith(".tsv.gz") else ".tsv"


def _resolve_and_validate_quant_url(href: str, accession: str) -> str:
    """Resolve relative ENCODE href and enforce HTTPS + ENCODE host allowlist."""
    clean_href = href.strip()
    url = f"{ENCODE_PORTAL_BASE_URL}{clean_href}" if clean_href.startswith("/") else clean_href
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"Refusing non-HTTPS quant URL for {accession}: {url!r}")
    host = (parsed.hostname or "").lower()
    if not (host in _ALLOWED_ENCODE_HOSTS or host.endswith(".encodeproject.org")):
        raise ValueError(f"Refusing disallowed host {host!r} for ENCODE file {accession}: {url!r}")
    return url


def _local_quant_path(spec: EncodeQuantFileSpec, quant_cache_dir: Path) -> Path:
    suffix = _validate_quant_file_spec(spec)
    dest = quant_cache_dir / f"{spec.accession.strip()}{suffix}"
    if not dest.resolve().is_relative_to(quant_cache_dir.resolve()):
        raise ValueError(f"Path traversal blocked for ENCODE file {spec.accession!r}: {dest}")
    return dest


def _download_one_quant_file(
    spec: EncodeQuantFileSpec,
    quant_cache_dir: Path,
    *,
    timeout_seconds: float,
    max_retries: int,
) -> tuple[str, Path | None, str]:
    dest = _local_quant_path(spec, quant_cache_dir)
    if dest.is_file() and dest.stat().st_size > 0:
        if spec.md5sum is None or _compute_md5(dest) == spec.md5sum.lower():
            return spec.accession, dest, "cached"

    url = _resolve_and_validate_quant_url(spec.href, spec.accession)
    last_err: Exception | None = None
    for attempt in range(max(1, max_retries)):
        fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(quant_cache_dir))
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "read2iso-m145-stage2c/1.0"})
            with os.fdopen(fd, "wb") as out_fh:
                fd = -1
                with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
                    while chunk := resp.read(1 << 18):
                        out_fh.write(chunk)
            if spec.md5sum is not None:
                got_md5 = _compute_md5(Path(tmp_name))
                if got_md5 != spec.md5sum.lower():
                    raise ValueError(f"MD5 mismatch for {spec.accession}: expected {spec.md5sum}, got {got_md5}")
            os.replace(tmp_name, dest)
            return spec.accession, dest, "downloaded"
        except Exception as exc:
            last_err = exc
            if fd >= 0:
                os.close(fd)
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            if attempt + 1 < max(1, max_retries):
                time.sleep(min(10.0, 1.5 * (2**attempt)))
    return spec.accession, None, f"error:{last_err}"


def _download_quant_files_concurrent(
    specs: Sequence[EncodeQuantFileSpec],
    quant_cache_dir: Path,
    *,
    max_workers: int,
    timeout_seconds: float,
    max_retries: int,
) -> tuple[dict[str, Path], dict[str, Any]]:
    quant_cache_dir.mkdir(parents=True, exist_ok=True)
    unique_specs: dict[str, EncodeQuantFileSpec] = {}
    for spec in specs:
        _validate_quant_file_spec(spec)
        unique_specs.setdefault(spec.accession, spec)

    local_paths: dict[str, Path] = {}
    n_cached = n_downloaded = 0
    failed: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        futures = {
            pool.submit(
                _download_one_quant_file,
                spec,
                quant_cache_dir,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            ): acc
            for acc, spec in sorted(unique_specs.items())
        }
        for fut in concurrent.futures.as_completed(futures):
            acc, path, status = fut.result()
            if path is not None:
                local_paths[acc] = path
                n_cached += int(status == "cached")
                n_downloaded += int(status != "cached")
            else:
                failed[acc] = status

    return local_paths, {
        "n_unique_files_requested": len(unique_specs),
        "n_cached": n_cached,
        "n_downloaded": n_downloaded,
        "n_failed": len(failed),
        "failed_accessions": sorted(failed.keys()),
        "failed_sample": dict(sorted(failed.items())[:10]),
    }


# ---------------------------------------------------------------------------
# Multi-Axis Experiment Partitioning & Control Matching
# ---------------------------------------------------------------------------


def _resolve_disjoint_k562_rbps(
    *,
    train_rbps: set[str],
    val_rbps: set[str],
    k562_rbps: set[str],
    policy: MultiAxisSplitPolicy,
    target_min_test_k562_rbps: int,
    protected_train_rbps: frozenset[str],
) -> tuple[set[str], set[str]]:
    """Select strictly 3-way RBP-disjoint K562 test RBPs and any promoted HepG2-train RBPs."""
    naturally_disjoint = {
        rbp for rbp in k562_rbps if rbp in policy.test_rbps or (rbp not in train_rbps and rbp not in val_rbps and rbp not in protected_train_rbps)
    }
    promoted: set[str] = set()
    deficit = max(0, int(target_min_test_k562_rbps) - len(naturally_disjoint))
    if deficit > 0:
        promotable = sorted((k562_rbps & train_rbps) - val_rbps - policy.test_rbps - protected_train_rbps)
        max_can_promote = max(0, len(train_rbps) - max(1, policy.min_train_rbps))
        promoted = set(promotable[: min(deficit, max_can_promote)])
    return naturally_disjoint | promoted, promoted


def _partition_encode_experiments(
    records: Sequence[EncodeExperimentRecord],
    *,
    policy: MultiAxisSplitPolicy,
    target_min_test_k562_rbps: int,
    protected_train_rbps: frozenset[str] = _PROTECTED_LONGCELL_RBPS,
) -> tuple[
    dict[SplitRole, list[EncodeExperimentRecord]],
    dict[str, EncodeExperimentRecord],
    dict[str, list[EncodeExperimentRecord]],
    frozenset[str],
    dict[str, Any],
]:
    """Partition ENCODE treated experiments into strictly 3-way RBP-disjoint `train`/`val`/`test` splits."""
    controls_by_acc: dict[str, EncodeExperimentRecord] = {}
    controls_by_biosample: dict[str, list[EncodeExperimentRecord]] = defaultdict(list)
    treated_by_role: dict[SplitRole, list[EncodeExperimentRecord]] = {"train": [], "val": [], "test": []}

    for rec in records:
        if not rec.quant_files:
            continue
        if rec.is_control:
            controls_by_acc[rec.experiment_accession] = rec
            controls_by_biosample[rec.biosample.strip().lower()].append(rec)
        else:
            treated_by_role[assign_experiment_split(rec, policy)].append(rec)

    for bio_list in controls_by_biosample.values():
        bio_list.sort(key=lambda r: r.experiment_accession)

    test_cells_lower = {c.strip().lower() for c in policy.test_cell_lines}
    k562_exps = [r for r in treated_by_role["test"] if r.biosample.strip().lower() in test_cells_lower]
    moa_exps = [r for r in treated_by_role["test"] if r.biosample.strip().lower() not in test_cells_lower]

    allowed_k562_rbps, promoted = _resolve_disjoint_k562_rbps(
        train_rbps={normalize_rbp_symbol(r.target_rbp) for r in treated_by_role["train"]},
        val_rbps={normalize_rbp_symbol(r.target_rbp) for r in treated_by_role["val"]},
        k562_rbps={normalize_rbp_symbol(r.target_rbp) for r in k562_exps},
        policy=policy,
        target_min_test_k562_rbps=target_min_test_k562_rbps,
        protected_train_rbps=protected_train_rbps,
    )

    final_train = sorted(
        [r for r in treated_by_role["train"] if normalize_rbp_symbol(r.target_rbp) not in promoted],
        key=lambda r: r.experiment_accession,
    )
    final_val = sorted(treated_by_role["val"], key=lambda r: r.experiment_accession)
    final_k562 = [r for r in k562_exps if normalize_rbp_symbol(r.target_rbp) in allowed_k562_rbps]
    final_test = sorted([*moa_exps, *final_k562], key=lambda r: r.experiment_accession)
    partitioned: dict[SplitRole, list[EncodeExperimentRecord]] = {"train": final_train, "val": final_val, "test": final_test}

    audit_info = {
        "n_total_control_experiments": len(controls_by_acc),
        "n_train_treated_experiments": len(final_train),
        "n_val_treated_experiments": len(final_val),
        "n_test_treated_experiments": len(final_test),
        "n_test_k562_experiments": len(final_k562),
        "n_test_moa_non_k562_experiments": len(moa_exps),
        "n_promoted_k562_rbps": len(promoted),
        "promoted_k562_rbps": sorted(promoted),
        "n_excluded_overlap_k562_experiments": len(k562_exps) - len(final_k562),
        "train_rbps_count": len({normalize_rbp_symbol(r.target_rbp) for r in final_train}),
        "val_rbps_count": len({normalize_rbp_symbol(r.target_rbp) for r in final_val}),
        "test_rbps_count": len({normalize_rbp_symbol(r.target_rbp) for r in final_test}),
        "test_k562_rbps_count": len({normalize_rbp_symbol(r.target_rbp) for r in final_k562}),
    }
    return partitioned, controls_by_acc, controls_by_biosample, frozenset(promoted), audit_info


def _resolve_matched_control(
    exp: EncodeExperimentRecord,
    controls_by_acc: Mapping[str, EncodeExperimentRecord],
    controls_by_biosample: Mapping[str, Sequence[EncodeExperimentRecord]],
) -> EncodeExperimentRecord | None:
    exp_bio = exp.biosample.strip().lower()
    for ctrl_acc in exp.control_experiment_accessions:
        ctrl = controls_by_acc.get(ctrl_acc)
        if ctrl is not None and ctrl.quant_files and ctrl.biosample.strip().lower() == exp_bio:
            return ctrl
    fallback = controls_by_biosample.get(exp_bio, ())
    return fallback[0] if fallback else None


def _select_quant_specs_for_experiment(exp: EncodeExperimentRecord, *, max_replicates: int) -> list[EncodeQuantFileSpec]:
    by_rep: dict[int, list[EncodeQuantFileSpec]] = defaultdict(list)
    for spec in exp.quant_files:
        try:
            _validate_quant_file_spec(spec)
        except ValueError:
            continue
        by_rep[int(spec.biological_replicate)].append(spec)
    return [sorted(by_rep[rep], key=lambda s: s.accession)[0] for rep in sorted(by_rep.keys())[: max(1, max_replicates)]]


def _collect_split_experiments_and_specs(
    partitioned: Mapping[SplitRole, Sequence[EncodeExperimentRecord]],
    controls_by_acc: Mapping[str, EncodeExperimentRecord],
    controls_by_biosample: Mapping[str, Sequence[EncodeExperimentRecord]],
    *,
    max_replicates: int,
) -> tuple[
    dict[SplitRole, list[tuple[EncodeExperimentRecord, EncodeExperimentRecord]]],
    dict[SplitRole, list[EncodeExperimentRecord]],
    list[EncodeQuantFileSpec],
]:
    treated_with_ctrl: dict[SplitRole, list[tuple[EncodeExperimentRecord, EncodeExperimentRecord]]] = {}
    controls_per_split: dict[SplitRole, list[EncodeExperimentRecord]] = {}
    all_specs: list[EncodeQuantFileSpec] = []

    for role in ("train", "val", "test"):
        role_pairs: list[tuple[EncodeExperimentRecord, EncodeExperimentRecord]] = []
        role_ctrls: dict[str, EncodeExperimentRecord] = {}
        for exp in partitioned[role]:
            matched_ctrl = _resolve_matched_control(exp, controls_by_acc, controls_by_biosample)
            if matched_ctrl is None:
                continue
            role_pairs.append((exp, matched_ctrl))
            role_ctrls[matched_ctrl.experiment_accession] = matched_ctrl
            all_specs.extend(_select_quant_specs_for_experiment(exp, max_replicates=max_replicates))
        sorted_ctrls = sorted(role_ctrls.values(), key=lambda c: c.experiment_accession)
        for ctrl in sorted_ctrls:
            all_specs.extend(_select_quant_specs_for_experiment(ctrl, max_replicates=max_replicates))
        treated_with_ctrl[role] = role_pairs
        controls_per_split[role] = sorted_ctrls

    return treated_with_ctrl, controls_per_split, all_specs


def _assemble_split_counts_and_metadata(
    *,
    role: SplitRole,
    treated_with_ctrl: Sequence[tuple[EncodeExperimentRecord, EncodeExperimentRecord]],
    controls: Sequence[EncodeExperimentRecord],
    local_quant_paths: Mapping[str, Path],
    parsed_cache: dict[str, dict[str, dict[str, float]]],
    cohort_id: str,
    platform: PlatformType,
    max_replicates: int,
    locked_chrom_base_genes: frozenset[str],
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, object]], frozenset[str]]:
    sample_counts: dict[str, dict[str, dict[str, float]]] = {}
    sample_meta: dict[str, dict[str, object]] = {}
    control_sids: set[str] = set()

    def _get_parsed(accession: str) -> dict[str, dict[str, float]] | None:
        if accession in parsed_cache:
            return parsed_cache[accession]
        path = local_quant_paths.get(accession)
        if path is None or not path.is_file():
            return None
        parsed = parse_rsem_transcript_quant_tsv(path, min_expected_count=1e-9, strip_version_suffix=True)
        if locked_chrom_base_genes:
            parsed = {g: t for g, t in parsed.items() if strip_ensembl_version(g) not in locked_chrom_base_genes}
        parsed_cache[accession] = parsed
        return parsed

    for ctrl in controls:
        for spec in _select_quant_specs_for_experiment(ctrl, max_replicates=max_replicates):
            gene_map = _get_parsed(spec.accession)
            if not gene_map:
                continue
            sid = f"encode_{role}_{ctrl.experiment_accession}_rep{spec.biological_replicate}"
            sample_counts[sid] = gene_map
            sample_meta[sid] = {
                "role": role,
                "cohort_id": cohort_id,
                "cell_context": ctrl.biosample,
                "perturbation_id": "CONTROL",
                "moa_family": "control",
                "platform": platform,
                "batch_id": f"encode_ctrl:{ctrl.experiment_accession}",
                "is_control": True,
            }
            control_sids.add(sid)

    for exp, matched_ctrl in treated_with_ctrl:
        norm_rbp = normalize_rbp_symbol(exp.target_rbp)
        for spec in _select_quant_specs_for_experiment(exp, max_replicates=max_replicates):
            gene_map = _get_parsed(spec.accession)
            if not gene_map:
                continue
            sid = f"encode_{role}_{exp.experiment_accession}_rep{spec.biological_replicate}"
            sample_counts[sid] = gene_map
            sample_meta[sid] = {
                "role": role,
                "cohort_id": cohort_id,
                "cell_context": exp.biosample,
                "perturbation_id": f"{norm_rbp}_KD",
                "moa_family": infer_rbp_moa_family(norm_rbp, is_control=False),
                "platform": platform,
                "batch_id": f"encode_ctrl:{matched_ctrl.experiment_accession}",
                "is_control": False,
            }

    return sample_counts, sample_meta, frozenset(control_sids)


# ---------------------------------------------------------------------------
# Deterministic Offline Smoke Fixture (Zero Network Calls)
# ---------------------------------------------------------------------------


def _write_smoke_longcell_zip(zip_path: Path, clean_genes: Sequence[str]) -> None:
    rows = ["sample_id\tperturbation_id\tgene_id\ttranscript_id\tcount\tcell_context\tis_control\n"]
    for pert_id, is_ctrl_str, shift in (
        ("Nontarget", "true", 0.0),
        ("HNRNPLL", "false", 0.18),
        ("CELF2", "false", -0.18),
        ("TARDBP", "false", 0.25),
    ):
        probs = np.clip(np.array([0.45 + shift, 0.25 - 0.5 * shift, 0.20 - 0.5 * shift, 0.10]), 0.05, 0.85)
        probs = probs / float(probs.sum())
        for g_idx, gid in enumerate(clean_genes[:4]):
            for t_idx in range(4):
                rows.append(
                    f"lc_jurkat_{pert_id.lower()}\t{pert_id}\t{gid}\tENST{g_idx:07d}{t_idx:04d}\t{120.0 * float(probs[t_idx]):.2f}\tJurkat\t{is_ctrl_str}\n"
                )
    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Jurkat_sig.tsv", "".join(rows))


def _write_smoke_quant_tsv(
    tsv_path: Path,
    clean_genes: Sequence[str],
    *,
    exp_idx: int,
    is_ctrl: bool,
    rng: np.random.Generator,
) -> None:
    lines = ["transcript_id\tgene_id\texpected_count\n"]
    base_probs = np.array([0.45, 0.25, 0.20, 0.10], dtype=np.float64)
    for g_idx, gid in enumerate(clean_genes):
        if is_ctrl:
            probs = base_probs
        else:
            shift = 0.22 * (1.0 if ((exp_idx + g_idx) % 2 == 0) else -1.0)
            probs = np.clip(base_probs + np.array([shift, -0.5 * shift, -0.5 * shift, 0.0]), 0.05, 0.85)
            probs = probs / float(probs.sum())
        total = float(rng.integers(140, 260))
        for t_idx in range(4):
            cnt = max(4.0, total * float(probs[t_idx]) + float(rng.normal(0.0, 2.0)))
            lines.append(f"ENST{g_idx:07d}{t_idx:04d}.1\t{gid}.1\t{cnt:.2f}\n")
    tsv_path.write_text("".join(lines), encoding="utf-8")


def _build_offline_smoke_fixtures(
    smoke_root: Path,
    *,
    split_guard: Stage2SplitGuard,
    locked_chrom_base_genes: frozenset[str],
    seed: int,
) -> tuple[Callable[[str], Mapping[str, object]], dict[str, Path], Path]:
    """Create tiny deterministic ENCODE + Longcell fixtures on disk with zero network calls."""
    quant_dir = smoke_root / "quant_tsvs"
    quant_dir.mkdir(parents=True, exist_ok=True)
    clean_genes = [
        g for g in split_guard.filter_gene_ids([f"ENSG0000090{i:04d}" for i in range(1, 25)]) if strip_ensembl_version(g) not in locked_chrom_base_genes
    ][:12]
    if len(clean_genes) < 6:
        raise RuntimeError("Insufficient D037-clean synthetic gene IDs for offline smoke test.")

    rng = np.random.default_rng(seed)
    exp_defs = (
        ("ENCSR_CTRL_HEPG2", "HepG2", "CONTROL", True, None),
        ("ENCSR_CTRL_K562", "K562", "CONTROL", True, None),
        ("ENCSR_TR_1", "HepG2", "HNRNPL", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_TR_2", "HepG2", "SRSF5", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_TR_3", "HepG2", "RBM15", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_TR_4", "HepG2", "ELAVL1", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_VAL_1", "HepG2", "PTBP1", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_VAL_2", "HepG2", "RBFOX2", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_TE_MOA1", "HepG2", "TARDBP", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_TE_MOA2", "HepG2", "SF3B4", False, "ENCSR_CTRL_HEPG2"),
        ("ENCSR_TE_K562_1", "K562", "DDX3X", False, "ENCSR_CTRL_K562"),
        ("ENCSR_TE_K562_2", "K562", "FUS", False, "ENCSR_CTRL_K562"),
    )
    local_quant_paths: dict[str, Path] = {}
    graph_entries: list[dict[str, Any]] = []
    for exp_idx, (exp_acc, biosample, rbp, is_ctrl, ctrl_acc) in enumerate(exp_defs):
        file_entries: list[dict[str, Any]] = []
        for rep in (1, 2):
            f_acc = f"ENCFF_{exp_acc}_R{rep}"
            tsv_path = quant_dir / f"{f_acc}.tsv"
            _write_smoke_quant_tsv(tsv_path, clean_genes, exp_idx=exp_idx, is_ctrl=is_ctrl, rng=rng)
            local_quant_paths[f_acc] = tsv_path
            file_entries.append(
                {
                    "accession": f_acc,
                    "status": "released",
                    "assembly": "GRCh38",
                    "file_format": "tsv",
                    "output_type": "transcript quantifications",
                    "href": f"/files/{f_acc}/@@download/{f_acc}.tsv",
                    "md5sum": _compute_md5(tsv_path),
                    "biological_replicates": [rep],
                }
            )
        entry: dict[str, Any] = {
            "accession": exp_acc,
            "status": "released",
            "assay_title": "shRNA RNA-seq",
            "biosample_ontology": {"term_name": biosample},
            "lab": {"title": "Brenton Graveley, UConn"},
            "files": file_entries,
        }
        if is_ctrl:
            entry["control_type"] = "control"
        else:
            entry["target"] = {"label": rbp}
            entry["possible_controls"] = [{"accession": ctrl_acc}]
        graph_entries.append(entry)

    def _smoke_fetch_json(url: str) -> Mapping[str, object]:
        has_k562, has_hepg2 = "K562" in url, "HepG2" in url
        if has_k562 and not has_hepg2:
            return {"@graph": [e for e in graph_entries if e["biosample_ontology"]["term_name"] == "K562"]}
        if has_hepg2 and not has_k562:
            return {"@graph": [e for e in graph_entries if e["biosample_ontology"]["term_name"] == "HepG2"]}
        return {"@graph": list(graph_entries)}

    longcell_zip_path = smoke_root / "longcell_smoke_main.zip"
    _write_smoke_longcell_zip(longcell_zip_path, clean_genes)
    return _smoke_fetch_json, local_quant_paths, longcell_zip_path


# ---------------------------------------------------------------------------
# Pipeline Phases & CLI
# ---------------------------------------------------------------------------


def _extract_windows_if_available(
    *,
    gtf_path: Path,
    fasta_path: Path,
    gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    window_bp: int,
    windows_path: Path,
    skip_windows: bool,
) -> dict[str, Any]:
    if skip_windows:
        return {"status": "SKIPPED", "n_requested_genes": len(gene_ids), "n_extracted_genes": 0, "artifact_path": None, "artifact_sha256": None}
    if not (gtf_path.is_file() and fasta_path.is_file()):
        missing = [str(p) for p in (gtf_path, fasta_path) if not p.is_file()]
        return {
            "status": "NOT_AVAILABLE",
            "reason": f"Missing reference files: {missing}",
            "n_requested_genes": len(gene_ids),
            "n_extracted_genes": 0,
            "artifact_path": None,
            "artifact_sha256": None,
        }
    windows = extract_gene_junction_windows(gtf_path, fasta_path, gene_ids, split_guard, window_bp=window_bp, allow_d037_eval_only=False)
    violations = list(split_guard.audit_gene_ids_clean(sorted(windows.keys())))
    if violations:
        raise AssertionError(f"D037 leakage detected in extracted GRCh38 windows: {violations[:10]}")
    sha256 = save_gene_windows_jsonl_gz(windows, windows_path)
    return {
        "status": "OK",
        "window_bp": window_bp,
        "n_requested_genes": len(gene_ids),
        "n_extracted_genes": len(windows),
        "d037_violations": violations,
        "artifact_path": str(windows_path),
        "artifact_sha256": sha256,
    }


def _run_live_dry_run(
    *,
    raw_cache_dir: Path,
    output_dir: Path,
    longcell_zip_path: Path,
    biosamples: Sequence[str],
    assay_titles: Sequence[str],
    encode_limit: int,
    max_replicates: int,
    timeout_seconds: float,
    refresh_metadata: bool,
    policy: MultiAxisSplitPolicy,
    target_min_test_k562_rbps: int,
) -> int:
    try:
        fetch_fn = _make_cached_json_fetcher(raw_cache_dir, timeout_seconds=timeout_seconds, max_retries=1, refresh=refresh_metadata)
        records = fetch_encode_rbp_experiments(
            biosamples=biosamples, assay_titles=assay_titles, limit=encode_limit, timeout_seconds=timeout_seconds, fetch_json_fn=fetch_fn
        )
        partitioned, ctrls_by_acc, ctrls_by_bio, _, part_info = _partition_encode_experiments(
            records, policy=policy, target_min_test_k562_rbps=target_min_test_k562_rbps
        )
        _, _, specs = _collect_split_experiments_and_specs(partitioned, ctrls_by_acc, ctrls_by_bio, max_replicates=max_replicates)
        unique_specs = {s.accession: s for s in specs}
        n_cached = sum(1 for s in unique_specs.values() if _local_quant_path(s, raw_cache_dir / "quant_tsvs").is_file())
        payload: dict[str, Any] = {
            "dry_run": True,
            "metadata_fetched": True,
            "n_records": len(records),
            "partition_info": part_info,
            "n_unique_quant_files": len(unique_specs),
            "n_cached_quant_files": n_cached,
            "n_to_download": len(unique_specs) - n_cached,
            "longcell_zip_exists": longcell_zip_path.is_file(),
            "output_dir": str(output_dir),
        }
    except Exception as exc:
        payload = {
            "dry_run": True,
            "metadata_fetched": False,
            "metadata_fetch_note": str(exc),
            "biosamples": list(biosamples),
            "assay_titles": list(assay_titles),
            "policy_test_cell_lines": sorted(policy.test_cell_lines),
            "policy_test_rbps": sorted(policy.test_rbps),
            "policy_val_rbps_count": len(policy.val_rbps),
            "longcell_zip_exists": longcell_zip_path.is_file(),
            "output_dir": str(output_dir),
        }
    print(json.dumps(payload, sort_keys=True))
    return 0


def _build_and_audit_datasets(
    *,
    cfg: Mapping[str, Any],
    partitioned: Mapping[SplitRole, Sequence[EncodeExperimentRecord]],
    treated_with_ctrl: Mapping[SplitRole, Sequence[tuple[EncodeExperimentRecord, EncodeExperimentRecord]]],
    controls_per_split: Mapping[SplitRole, Sequence[EncodeExperimentRecord]],
    local_quant_paths: Mapping[str, Path],
    promoted_test_rbps: frozenset[str],
    effective_longcell_zip: Path,
    include_longcell: bool,
    split_guard: Stage2SplitGuard,
    policy: MultiAxisSplitPolicy,
    build_cfg: EncodeCorpusBuildConfig,
    gtf_path: Path,
    locked_chrom_base_genes: frozenset[str],
    min_train_rbps: int,
    min_val_rbps: int,
) -> tuple[Stage2Dataset, Stage2Dataset, Stage2Dataset, tuple[str, ...], LongcellDemuxSummary | None, MultiAxisSplitAuditReport]:
    ec_cfg = cfg["encode_corpus"]
    cohort_id = str(ec_cfg.get("encode_cohort_id", "encode_rbp_kd"))
    encode_platform: PlatformType = str(ec_cfg.get("encode_platform", "ILLUMINA_SR"))  # type: ignore[assignment]
    max_replicates = int(ec_cfg.get("max_replicates_per_experiment", 2))
    parsed_cache: dict[str, dict[str, dict[str, float]]] = {}

    split_data: dict[SplitRole, tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, object]], frozenset[str]]] = {}
    for role in ("train", "val", "test"):
        split_data[role] = _assemble_split_counts_and_metadata(
            role=role,
            treated_with_ctrl=treated_with_ctrl[role],
            controls=controls_per_split[role],
            local_quant_paths=local_quant_paths,
            parsed_cache=parsed_cache,
            cohort_id=cohort_id,
            platform=encode_platform,
            max_replicates=max_replicates,
            locked_chrom_base_genes=locked_chrom_base_genes,
        )

    selected_gene_ids = select_train_splicing_gene_panel(
        split_data["train"][0],
        control_sample_ids=split_data["train"][2],
        split_guard=split_guard,
        config=build_cfg,
    )
    if not selected_gene_ids:
        raise RuntimeError("select_train_splicing_gene_panel returned zero D037-clean genes.")

    role_modes: dict[SplitRole, SplitGuardMode] = {"train": "train", "val": "val", "test": "eval_test"}
    built: dict[SplitRole, Stage2Dataset] = {
        role: build_encode_stage2_dataset(
            split_data[role][0],
            split_data[role][1],
            selected_gene_ids=selected_gene_ids,
            split_guard=split_guard,
            allowed_roles=frozenset({role}),
            mode=role_modes[role],
            cohort_id=cohort_id,
            platform=encode_platform,
            config=build_cfg,
        )
        for role in ("train", "val", "test")
    }

    longcell_summary: LongcellDemuxSummary | None = None
    train_ds = built["train"]
    if include_longcell and effective_longcell_zip.is_file():
        all_encode_test_rbps = {normalize_rbp_symbol(r.target_rbp) for r in partitioned["test"]}
        lc_policy = build_multi_axis_policy(
            cfg,
            min_train_rbps=min_train_rbps,
            min_val_rbps=min_val_rbps,
            extra_test_rbps=sorted((all_encode_test_rbps | promoted_test_rbps) - policy.test_rbps - policy.val_rbps),
        )
        lc_platform: PlatformType = str(ec_cfg.get("longcell_platform", "ONT_CDNA"))  # type: ignore[assignment]
        longcell_ds, longcell_summary = demux_longcell_zip(
            effective_longcell_zip,
            split_guard=split_guard,
            policy=lc_policy,
            allowed_roles=frozenset({"train"}),
            mode="train",
            cohort_id=str(ec_cfg.get("longcell_cohort_id", "longcell_jurkat")),
            platform=lc_platform,
            config=build_cfg,
        )
        longcell_ds, _ = filter_dataset_d037_chromosomes(longcell_ds, gtf_path, split_guard)
        if len(longcell_ds) > 0:
            train_ds = merge_stage2_datasets([train_ds, longcell_ds], split_guard=split_guard)

    train_ds, _ = filter_dataset_d037_chromosomes(train_ds, gtf_path, split_guard)
    val_ds, _ = filter_dataset_d037_chromosomes(built["val"], gtf_path, split_guard)
    test_ds, _ = filter_dataset_d037_chromosomes(built["test"], gtf_path, split_guard)

    if build_cfg.bind_control_anchors:
        for label, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds)):
            assert_control_bound_anchors(ds, split_label=label)

    split_audit = audit_multi_axis_disjointness(train_ds, val_ds, test_ds, split_guard=split_guard, policy=policy)
    if not split_audit.passed:
        raise RuntimeError(f"Multi-axis disjointness audit FAILED: {list(split_audit.reasons)}")
    return train_ds, val_ds, test_ds, selected_gene_ids, longcell_summary, split_audit


def _build_corpus_manifest_payload(
    *,
    config_path: Path,
    governance_summary: Mapping[str, Any],
    partition_info: Mapping[str, Any],
    download_stats: Mapping[str, Any],
    split_audit: MultiAxisSplitAuditReport,
    selected_gene_ids: Sequence[str],
    train_ds: Stage2Dataset,
    val_ds: Stage2Dataset,
    test_ds: Stage2Dataset,
    longcell_summary: LongcellDemuxSummary | None,
    split_files: Mapping[str, Mapping[str, str]],
    windows_info: Mapping[str, Any],
    offline_smoke: bool,
    target_counts: Mapping[str, int],
) -> dict[str, Any]:
    corpus_sha256 = canonical_json_sha256(
        {
            "schema_version": ENCODE_CORPUS_SCHEMA_VERSION,
            "selected_gene_ids": list(selected_gene_ids),
            "split_files": split_files,
            "train_rbps": list(split_audit.train_rbps),
            "val_rbps": list(split_audit.val_rbps),
            "test_rbps": list(split_audit.test_rbps),
        }
    )
    manifest_obj = EncodeCorpusManifest(
        schema_version=ENCODE_CORPUS_SCHEMA_VERSION,
        built_utc=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        split_audit=split_audit,
        selected_gene_ids=tuple(selected_gene_ids),
        train_experiment_count=int(partition_info["n_train_treated_experiments"]),
        val_experiment_count=int(partition_info["n_val_treated_experiments"]),
        test_experiment_count=int(partition_info["n_test_treated_experiments"]),
        train_sample_count=len(train_ds),
        train_contrast_count=len(train_ds.contrast_pairs),
        val_sample_count=len(val_ds),
        val_contrast_count=len(val_ds.contrast_pairs),
        test_sample_count=len(test_ds),
        test_contrast_count=len(test_ds.contrast_pairs),
        longcell_summary=longcell_summary,
        corpus_sha256=corpus_sha256,
    )
    return {
        **asdict(manifest_obj),
        "config_path": str(config_path),
        "offline_smoke": offline_smoke,
        "governance": dict(governance_summary),
        "partition_info": dict(partition_info),
        "download_stats": dict(download_stats),
        "split_files": {k: dict(v) for k, v in split_files.items()},
        "sequence_windows": dict(windows_info),
        "targets": {
            **dict(target_counts),
            "observed_train_rbps": len(split_audit.train_rbps),
            "observed_val_rbps": len(split_audit.val_rbps),
            "observed_test_rbps": len(split_audit.test_rbps),
            "observed_test_k562_rbps": int(partition_info["test_k562_rbps_count"]),
        },
    }


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build Stage 2-C ENCODE RBP KD + Longcell perturbation corpus with multi-axis & D037 audits.",
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M14.5 Stage 2-C TOML config.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override corpus output directory.")
    parser.add_argument("--raw-cache-dir", type=Path, default=None, help="Override resumable ENCODE raw cache directory.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest JSON.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--fasta-path", type=Path, default=None, help="Override GRCh38 genome FASTA path.")
    parser.add_argument("--longcell-zip", type=Path, default=None, help="Override local Longcell main.zip path.")
    parser.add_argument("--skip-longcell", action="store_true", help="Skip Longcell zip demultiplexing.")
    parser.add_argument("--skip-windows", action="store_true", help="Skip GRCh38 DNA sequence window extraction.")
    parser.add_argument("--max-genes", type=int, default=None, help="Override train-selected splicing gene panel cap.")
    parser.add_argument("--encode-limit", type=int, default=None, help="Override ENCODE search limit per query.")
    parser.add_argument("--download-workers", type=int, default=None, help="Override concurrent quant TSV download workers.")
    parser.add_argument("--refresh-metadata", action="store_true", help="Ignore cached ENCODE search JSON and re-fetch.")
    parser.add_argument(
        "--allow-partial-downloads",
        action="store_true",
        help="Opt-in override permitting corpus build when one or more ENCODE quant TSV downloads fail (default: fail-fast).",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print planned split counts without downloading TSVs or writing outputs.")
    parser.add_argument("--offline-smoke", action="store_true", help="Run full pipeline on synthetic offline fixtures (zero network).")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    gov_cfg, ec_cfg = cfg["governance"], cfg["encode_corpus"]

    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    fasta_path = resolve_cli_path(args.fasta_path, gov_cfg, "fasta_path", require_exists_if_override=True)
    raw_cache_dir = resolve_cli_path(args.raw_cache_dir, ec_cfg, "raw_cache_dir")
    output_dir = resolve_cli_path(args.output_dir, ec_cfg, "output_dir")
    longcell_zip_path = resolve_cli_path(args.longcell_zip, ec_cfg, "longcell_zip_path", require_exists_if_override=True)

    _, split_guard, gov_summary = verify_m145_governance(cfg, manifest_path, allow_test_role=True)
    locked_chrom_base_genes = load_d037_locked_chrom_base_genes(gtf_path, split_guard)
    min_train_rbps, min_val_rbps = (2, 1) if args.offline_smoke else (1, 1)
    policy = build_multi_axis_policy(cfg, min_train_rbps=min_train_rbps, min_val_rbps=min_val_rbps)
    build_cfg = build_encode_corpus_config(cfg, max_genes=args.max_genes)

    biosamples = [str(b) for b in ec_cfg["biosamples"]]
    assay_titles = [str(a) for a in ec_cfg["assay_titles"]]
    encode_limit = int(args.encode_limit) if args.encode_limit is not None else int(ec_cfg["encode_limit"])
    max_replicates = int(ec_cfg.get("max_replicates_per_experiment", 2))
    download_workers = int(args.download_workers) if args.download_workers is not None else int(ec_cfg["download_workers"])
    download_retries = int(ec_cfg.get("download_retries", 3))
    timeout_seconds = float(ec_cfg.get("request_timeout_seconds", 60.0))
    target_k562 = 2 if args.offline_smoke else int(ec_cfg["target_min_test_k562_rbps"])

    if args.dry_run and not args.offline_smoke:
        return _run_live_dry_run(
            raw_cache_dir=raw_cache_dir,
            output_dir=output_dir,
            longcell_zip_path=longcell_zip_path,
            biosamples=biosamples,
            assay_titles=assay_titles,
            encode_limit=encode_limit,
            max_replicates=max_replicates,
            timeout_seconds=timeout_seconds,
            refresh_metadata=bool(args.refresh_metadata),
            policy=policy,
            target_min_test_k562_rbps=target_k562,
        )

    if args.offline_smoke:
        fetch_fn, local_quant_paths, effective_longcell_zip = _build_offline_smoke_fixtures(
            output_dir / "_offline_smoke_fixtures",
            split_guard=split_guard,
            locked_chrom_base_genes=locked_chrom_base_genes,
            seed=build_cfg.seed,
        )
        records = fetch_encode_rbp_experiments(
            biosamples=biosamples, assay_titles=("shRNA RNA-seq",), limit=encode_limit, timeout_seconds=timeout_seconds, fetch_json_fn=fetch_fn
        )
    else:
        fetch_fn = _make_cached_json_fetcher(raw_cache_dir, timeout_seconds=timeout_seconds, max_retries=download_retries, refresh=bool(args.refresh_metadata))
        records = fetch_encode_rbp_experiments(
            biosamples=biosamples, assay_titles=assay_titles, limit=encode_limit, timeout_seconds=timeout_seconds, fetch_json_fn=fetch_fn
        )
        raw_cache_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(
            raw_cache_dir / "experiments_index.json",
            {"fetched_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), "n_records": len(records), "records": [asdict(r) for r in records]},
        )
        local_quant_paths, effective_longcell_zip = {}, longcell_zip_path

    partitioned, ctrls_by_acc, ctrls_by_bio, promoted_rbps, partition_info = _partition_encode_experiments(
        records, policy=policy, target_min_test_k562_rbps=target_k562
    )
    treated_with_ctrl, controls_per_split, required_specs = _collect_split_experiments_and_specs(
        partitioned, ctrls_by_acc, ctrls_by_bio, max_replicates=max_replicates
    )

    if args.dry_run:
        print(
            json.dumps(
                {"dry_run": True, "offline_smoke": True, "partition_info": partition_info, "n_quant_files": len({s.accession for s in required_specs})},
                sort_keys=True,
            )
        )
        return 0

    if args.offline_smoke:
        download_stats = {
            "n_unique_files_requested": len({s.accession for s in required_specs}),
            "n_cached": len(local_quant_paths),
            "n_downloaded": 0,
            "n_failed": 0,
            "failed_accessions": [],
            "failed_sample": {},
        }
    else:
        local_quant_paths, download_stats = _download_quant_files_concurrent(
            required_specs, raw_cache_dir / "quant_tsvs", max_workers=download_workers, timeout_seconds=timeout_seconds, max_retries=download_retries
        )
        if int(download_stats["n_failed"]) > 0 and not bool(args.allow_partial_downloads):
            failed_accs = list(download_stats.get("failed_accessions", ()))
            raise RuntimeError(
                f"ENCODE quant TSV download failed for {download_stats['n_failed']} files "
                f"(accessions: {failed_accs[:20]}). Re-run to resume cached downloads or pass --allow-partial-downloads."
            )

    train_ds, val_ds, test_ds, selected_gene_ids, longcell_summary, split_audit = _build_and_audit_datasets(
        cfg=cfg,
        partitioned=partitioned,
        treated_with_ctrl=treated_with_ctrl,
        controls_per_split=controls_per_split,
        local_quant_paths=local_quant_paths,
        promoted_test_rbps=promoted_rbps,
        effective_longcell_zip=effective_longcell_zip,
        include_longcell=bool(ec_cfg.get("include_longcell", True)) and not bool(args.skip_longcell),
        split_guard=split_guard,
        policy=policy,
        build_cfg=build_cfg,
        gtf_path=gtf_path,
        locked_chrom_base_genes=locked_chrom_base_genes,
        min_train_rbps=min_train_rbps,
        min_val_rbps=min_val_rbps,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    split_files = {
        role: {"path": str(output_dir / f"{role}.tsv.gz"), "sha256": save_corpus_split_tsv_gz(ds, output_dir / f"{role}.tsv.gz", role=role)}
        for role, ds in (("train", train_ds), ("val", val_ds), ("test", test_ds))
    }
    all_genes = sorted(set(train_ds.gene_ids()) | set(val_ds.gene_ids()) | set(test_ds.gene_ids()))
    windows_info = _extract_windows_if_available(
        gtf_path=gtf_path,
        fasta_path=fasta_path,
        gene_ids=all_genes,
        split_guard=split_guard,
        window_bp=int(ec_cfg.get("window_bp", 8192)),
        windows_path=output_dir / "gene_sequence_windows.jsonl.gz",
        skip_windows=bool(args.skip_windows) or bool(args.offline_smoke),
    )

    manifest_payload = _build_corpus_manifest_payload(
        config_path=args.config,
        governance_summary=gov_summary,
        partition_info=partition_info,
        download_stats=download_stats,
        split_audit=split_audit,
        selected_gene_ids=selected_gene_ids,
        train_ds=train_ds,
        val_ds=val_ds,
        test_ds=test_ds,
        longcell_summary=longcell_summary,
        split_files=split_files,
        windows_info=windows_info,
        offline_smoke=bool(args.offline_smoke),
        target_counts={
            "target_min_train_rbps": int(ec_cfg["target_min_train_rbps"]),
            "target_min_val_rbps": int(ec_cfg["target_min_val_rbps"]),
            "target_min_test_k562_rbps": int(ec_cfg["target_min_test_k562_rbps"]),
        },
    )
    manifest_out = output_dir / "corpus_manifest.json"
    atomic_write_json(manifest_out, manifest_payload)
    print(
        json.dumps(
            {
                "passed": True,
                "offline_smoke": bool(args.offline_smoke),
                "corpus_manifest_path": str(manifest_out),
                "corpus_sha256": manifest_payload["corpus_sha256"],
                "n_selected_genes": len(selected_gene_ids),
                "train_rbps": len(split_audit.train_rbps),
                "val_rbps": len(split_audit.val_rbps),
                "test_rbps": len(split_audit.test_rbps),
                "train_contrasts": len(train_ds.contrast_pairs),
                "val_contrasts": len(val_ds.contrast_pairs),
                "test_contrasts": len(test_ds.contrast_pairs),
                "longcell_samples": longcell_summary.n_samples if longcell_summary is not None else 0,
                "failed_downloads": int(download_stats["n_failed"]),
                "failed_accessions": list(download_stats.get("failed_accessions", ())),
                "windows_status": windows_info["status"],
                "split_audit_passed": split_audit.passed,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
