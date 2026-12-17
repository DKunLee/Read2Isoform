"""CLI entry point for M09 real GSE245324 Layer B sample preparation and analysis (D036, Q1).

Reads `configs/m9_layer_b.toml` locking the full 9-sample GSE245324 ONT cohort
(`3` replicates x `Days 0, 3, 5`; `58,992,252` reads). Supports `--prepare-samples`
(with `M9-D5` 200-gene panel BAM retention and optional `--sample-ids` filter for
resumable per-sample preparation) and `--analyze` (`M9-S4` 164-dev-gene evaluation).
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.request
from collections.abc import Mapping, Sequence
from itertools import groupby
from pathlib import Path

import numpy as np

from read2iso.benchmark import source_hash
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    assert_confirmation_masked,
)
from read2iso.forecast.layerb import (
    LAYER_B_OBS_STAGES,
    Real2x2CaseStudyResult,
    RealLayerBPanelReport,
    RealSampleSpec,
    build_real_layer_b_panel,
    evaluate_real_layer_b_panel,
)
from read2iso.observation import is_withheld
from read2iso.tokenizer import GeneCohortRecord, LayerACohort, load_layer_a_cohort

DEFAULT_CONFIG_TOML = Path("configs/m9_layer_b.toml")

_MINIMAP2_ALIGN_ARGS: tuple[str, ...] = ("--eqx", "-N", "100", "-ax", "map-ont")
_OARFISH_RUNS: dict[str, tuple[str, ...]] = {
    "stage1": (),
    "stage2": ("--model-coverage",),
    "truncation": ("--model-truncation",),
}
_DOWNLOAD_CHUNK_BYTES: int = 1 << 20
_DOWNLOAD_MAX_TRIES: int = 5

__all__ = [
    "DEFAULT_CONFIG_TOML",
    "build_parser",
    "main",
    "slice_bam_to_panel",
]


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for `m9_layer_b_real.py`."""
    parser = argparse.ArgumentParser(
        prog="m9_layer_b_real.py",
        description=(
            "Prepare the full 9-sample GSE245324 real ONT Layer B cohort (retaining "
            "200-gene panel BAMs per M9-D5) and run confirmation-blind 164-dev-gene "
            "Layer B coordination, SpanTruncationModel, and confounder analysis."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_TOML,
        help="Path to M09 real Layer B TOML configuration file (default: configs/m9_layer_b.toml).",
    )
    parser.add_argument(
        "--prepare-samples",
        action="store_true",
        help="Sequentially download, align, run Oarfish, and slice 200-gene panel BAMs for non-local runs.",
    )
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="Build confirmation-blind 164-dev-gene Layer B panel and run HNRNPD/ACTN4/panel evaluation.",
    )
    parser.add_argument(
        "--sample-ids",
        nargs="*",
        default=None,
        help="Optional list of sample IDs (e.g., SRR26381931) restricting resumable per-sample preparation.",
    )
    return parser


def _sanitize_json(obj: object) -> object:
    """Recursively convert dataclasses, numpy types, and Paths to strict RFC JSON."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_json(dataclasses.asdict(obj))
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return str(obj)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_sanitize_json(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _peak_rss_mib() -> float:
    ru_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return float(ru_max) / (1024.0 * 1024.0)
    return float(ru_max) / 1024.0


def _tool_version(cmd: Sequence[str]) -> str:
    out = subprocess.run(list(cmd), capture_output=True, text=True, check=True)
    text = (out.stdout or out.stderr).strip()
    for line in text.splitlines():
        cleaned = line.strip()
        if cleaned:
            return cleaned
    return ""


def _file_md5(path: Path) -> str:
    """Compute lowercase hexadecimal MD5 digest of `path` by streaming 4 MiB chunks."""
    digest = hashlib.md5()  # noqa: S324
    with open(path, "rb") as fh:
        while chunk := fh.read(4 << 20):
            digest.update(chunk)
    return digest.hexdigest().lower()


def _load_panel_200_transcripts(gene_set_path: Path, tx2gene_path: Path) -> set[str]:
    """Return all transcript IDs belonging to the 200-gene panel (known + same-gene OOV, `M9-D5`)."""
    panel_genes: set[str] = set()
    panel_txs: set[str] = set()
    with open(gene_set_path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            gid = row["gene_id"].strip()
            panel_genes.add(gid)
            for tx in row["isoform_ids"].split(","):
                tx_s = tx.strip()
                if tx_s:
                    panel_txs.add(tx_s)
    with open(tx2gene_path, encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            if row["gene_id"].strip() in panel_genes:
                panel_txs.add(row["transcript_id"].strip())
    return panel_txs


def slice_bam_to_panel(
    input_bam: Path,
    output_bam: Path,
    panel_transcript_names: set[str] | frozenset[str],
) -> dict[str, int]:
    """Stream `input_bam` once and retain all read groups touching `panel_transcript_names` (`M9-D5`).

    Preserves the full SAM header (`@SQ` and `@PG` lines) and all primary/secondary records of
    every read with at least one alignment to `panel_transcript_names`, writing atomically to
    `output_bam` via `samtools view`.
    """
    in_path = Path(input_bam)
    out_path = Path(output_bam)
    if not in_path.exists():
        raise FileNotFoundError(f"Input BAM not found: {in_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tx_set = frozenset(panel_transcript_names)
    total_reads = 0
    kept_reads = 0
    total_records = 0
    kept_records = 0

    tmp_fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp.bam", dir=out_path.parent)
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    try:
        with (
            tempfile.TemporaryFile() as err_in,
            tempfile.TemporaryFile() as err_out,
        ):
            reader = subprocess.Popen(
                ["samtools", "view", "-h", str(in_path)],
                stdout=subprocess.PIPE,
                stderr=err_in,
                text=True,
            )
            writer = subprocess.Popen(
                ["samtools", "view", "-b", "-o", str(tmp_path), "-"],
                stdin=subprocess.PIPE,
                stderr=err_out,
                text=True,
            )
            assert reader.stdout is not None and writer.stdin is not None
            try:
                body_lines: list[str] = []
                for line in reader.stdout:
                    if line.startswith("@"):
                        writer.stdin.write(line)
                    else:
                        body_lines.append(line)
                        break

                def _body_iter():
                    if body_lines:
                        yield body_lines[0]
                    assert reader.stdout is not None
                    yield from reader.stdout

                for _, group in groupby(_body_iter(), key=lambda ln: ln.split("\t", 1)[0]):
                    recs = list(group)
                    total_reads += 1
                    total_records += len(recs)
                    keep = False
                    for rec_line in recs:
                        fields = rec_line.split("\t", 4)
                        if len(fields) >= 3 and fields[2] in tx_set:
                            keep = True
                            break
                    if keep:
                        kept_reads += 1
                        kept_records += len(recs)
                        writer.stdin.writelines(recs)
            finally:
                writer.stdin.close()
                reader.stdout.close()
                w_rc = writer.wait()
                r_rc = reader.wait()

            if r_rc != 0 or w_rc != 0:
                err_in.seek(0)
                err_out.seek(0)
                d_in = err_in.read().decode(errors="replace").strip()
                d_out = err_out.read().decode(errors="replace").strip()
                raise RuntimeError(
                    f"slice_bam_to_panel failed (reader_rc={r_rc}, writer_rc={w_rc}): in={d_in!r} out={d_out!r}"
                )

        os.replace(tmp_path, out_path)
        tmp_path = None  # type: ignore[assignment]
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return {
        "total_reads": int(total_reads),
        "kept_reads": int(kept_reads),
        "total_records": int(total_records),
        "kept_records": int(kept_records),
        "output_bytes": int(out_path.stat().st_size),
    }


def _fetch_range(url: str, path: Path, start: int, end: int, result: dict[str, object]) -> None:
    """Download inclusive byte range `[start, end]` into preallocated `path` with bounded retries."""
    pos = start
    tries = 0
    t0 = time.perf_counter()
    errors: list[str] = []
    while pos <= end:
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(path, "r+b") as out:
                if resp.status != 206:
                    raise RuntimeError(f"Expected HTTP 206 for byte range request, got {resp.status}.")
                out.seek(pos)
                while chunk := resp.read(_DOWNLOAD_CHUNK_BYTES):
                    out.write(chunk)
                    pos += len(chunk)
        except Exception as err:  # bounded network retry
            tries += 1
            errors.append(f"{type(err).__name__}: {err}")
            if tries >= _DOWNLOAD_MAX_TRIES:
                break
            time.sleep(5 * tries)
    result.update(
        {
            "start": start,
            "end": end,
            "bytes": pos - start,
            "complete": pos > end,
            "tries": tries,
            "errors": errors,
            "seconds": time.perf_counter() - t0,
        }
    )


def _download_sra_ranges(
    url: str,
    dest: Path,
    expected_bytes: int,
    expected_md5: str,
    n_ranges: int,
) -> dict[str, object]:
    """Download full Normalized `.sra` via multi-range HTTP and verify exact size + MD5 (`M9-D6`)."""
    if ".sralite" in url.lower():
        raise ValueError(f"Refusing .sralite archive URL under M9-D6 (full Normalized .sra required): {url!r}")
    if expected_bytes <= 0 or n_ranges <= 0:
        raise ValueError(f"expected_bytes and n_ranges must be positive, got ({expected_bytes}, {n_ranges}).")
    exp_md5 = expected_md5.strip().lower()
    if len(exp_md5) != 32 or any(ch not in "0123456789abcdef" for ch in exp_md5):
        raise ValueError(f"expected_md5 must be a 32-char hex digest, got {expected_md5!r}.")

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        t_chk = time.perf_counter()
        existing_md5 = _file_md5(dest)
        if existing_md5 == exp_md5:
            return {
                "transport": "aws_s3_sra",
                "url": url,
                "expected_bytes": expected_bytes,
                "file_bytes": expected_bytes,
                "expected_md5": exp_md5,
                "actual_md5": existing_md5,
                "md5_verified": True,
                "reused_verified": True,
                "http_ranges": n_ranges,
                "wall_seconds": time.perf_counter() - t_chk,
            }

    tmp_path = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with open(tmp_path, "wb") as out:
            out.truncate(expected_bytes)
        bounds = [
            (i * expected_bytes // n_ranges, (i + 1) * expected_bytes // n_ranges - 1) for i in range(n_ranges)
        ]
        results: list[dict[str, object]] = [{} for _ in bounds]
        t0 = time.perf_counter()
        threads = [
            threading.Thread(target=_fetch_range, args=(url, tmp_path, a, b, res))
            for (a, b), res in zip(bounds, results, strict=True)
        ]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        wall = time.perf_counter() - t0
        complete = all(bool(r.get("complete")) for r in results)
        size = tmp_path.stat().st_size
        if not (complete and size == expected_bytes):
            raise RuntimeError(
                f"SRA download failed for {dest}: complete={complete}, size={size}/{expected_bytes}, results={results!r}"
            )
        actual_md5 = _file_md5(tmp_path)
        if actual_md5 != exp_md5:
            raise RuntimeError(
                f"SRA MD5 mismatch for {dest}: got {actual_md5}, expected {exp_md5} (M9-D6 gate)."
            )
        os.replace(tmp_path, dest)
        tmp_path = None  # type: ignore[assignment]
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return {
        "transport": "aws_s3_sra",
        "url": url,
        "expected_bytes": expected_bytes,
        "file_bytes": expected_bytes,
        "expected_md5": exp_md5,
        "actual_md5": actual_md5,
        "md5_verified": True,
        "reused_verified": False,
        "http_ranges": n_ranges,
        "wall_seconds": wall,
        "avg_mb_per_s": float(expected_bytes) / 1e6 / max(wall, 1e-9),
    }


def _download_fastq_ranges(url: str, dest: Path, expected_bytes: int, n_ranges: int) -> dict[str, object]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with open(dest, "wb") as out:
        out.truncate(expected_bytes)
    bounds = [
        (i * expected_bytes // n_ranges, (i + 1) * expected_bytes // n_ranges - 1) for i in range(n_ranges)
    ]
    results: list[dict[str, object]] = [{} for _ in bounds]
    t0 = time.perf_counter()
    threads = [
        threading.Thread(target=_fetch_range, args=(url, dest, a, b, res))
        for (a, b), res in zip(bounds, results, strict=True)
    ]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    complete = all(bool(r.get("complete")) for r in results)
    size = dest.stat().st_size
    gzip_ok = complete and subprocess.run(["gzip", "-t", str(dest)], check=False).returncode == 0
    if not (complete and size == expected_bytes and gzip_ok):
        raise RuntimeError(
            f"Download verification failed for {dest}: complete={complete}, size={size}/{expected_bytes}, gzip_ok={gzip_ok}."
        )
    return {
        "url": url,
        "expected_bytes": expected_bytes,
        "file_bytes": size,
        "http_ranges": n_ranges,
        "wall_seconds": wall,
        "gzip_ok": gzip_ok,
    }


def _bam_primary_read_names(bam_path: Path) -> list[str]:
    with subprocess.Popen(
        ["samtools", "view", "-F", "0x900", str(bam_path)],
        stdout=subprocess.PIPE,
        text=True,
    ) as proc:
        assert proc.stdout is not None
        names = [line.split("\t", 1)[0] for line in proc.stdout]
    if proc.returncode != 0:
        raise RuntimeError(f"samtools view -F 0x900 failed on {bam_path} (exit {proc.returncode}).")
    return names


def _prepare_samples(cfg: Mapping[str, object], sample_ids_filter: Sequence[str] | None) -> dict[str, object]:
    prep_cfg = cfg["prepare"]
    ana_cfg = cfg["analysis"]
    paths_cfg = cfg["paths"]
    samples_cfg = cfg["samples"]
    assert isinstance(prep_cfg, Mapping) and isinstance(ana_cfg, Mapping)
    assert isinstance(paths_cfg, Mapping) and isinstance(samples_cfg, Sequence)

    threads = int(prep_cfg.get("threads", 8))
    http_ranges = int(prep_cfg.get("http_ranges", 8))
    default_source_format = str(prep_cfg.get("source_format", "sra")).strip().lower()
    if default_source_format not in {"sra", "fastq"}:
        raise ValueError(f"Unsupported prepare.source_format={default_source_format!r}; expected 'sra' or 'fastq'.")
    retain_panel_200 = bool(prep_cfg.get("retain_panel_bam_200_genes", True))
    delete_sra = bool(prep_cfg.get("delete_sra_after_align", True))
    delete_fastq = bool(prep_cfg.get("delete_fastq_after_align", True))
    delete_full_bam = bool(prep_cfg.get("delete_full_bam_after_slice", True))
    tx_fasta = Path(str(prep_cfg["tx_fasta"]))
    mmi_path = tx_fasta.parent / "index.mmi"
    align_ref = mmi_path if mmi_path.exists() else tx_fasta

    split_seed = int(ana_cfg.get("split_seed", 0))
    work_dir = Path(str(paths_cfg["work_dir"]))
    aln_dir = work_dir / "aln"
    split_dir = work_dir / "split"
    oarfish_dir = work_dir / "oarfish"
    fq_dir = work_dir / "fastq"
    sra_dir = work_dir / "sra"
    sra_tmp_dir = sra_dir / "tmp"
    for d in (aln_dir, split_dir, oarfish_dir, fq_dir, sra_dir, sra_tmp_dir):
        d.mkdir(parents=True, exist_ok=True)

    panel_tx_names = _load_panel_200_transcripts(
        Path(str(paths_cfg["gene_set_path"])),
        Path(str(paths_cfg["tx2gene_path"])),
    )

    configured_ids = {str(s["sample_id"]) for s in samples_cfg}
    if sample_ids_filter:
        unknown = sorted(set(sample_ids_filter) - configured_ids)
        if unknown:
            raise ValueError(f"Unknown --sample-ids not in config: {unknown}.")
        selected_ids = set(sample_ids_filter)
    else:
        selected_ids = configured_ids

    manifest_path = work_dir / "prepare_manifest.json"
    manifest: dict[str, object] = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"samples": {}}
    )
    samples_log: dict[str, object] = dict(manifest.get("samples", {}))  # type: ignore[arg-type]

    for sample in samples_cfg:
        sid = str(sample["sample_id"])
        if sid not in selected_ids:
            continue

        if bool(sample.get("local_retained", False)):
            existing_dir = Path(str(sample["existing_dir"]))
            existing_bam = existing_dir / "aln" / f"{sid}.bam"
            if not existing_bam.exists():
                raise FileNotFoundError(f"Retained local sample BAM missing: {existing_bam}")
            samples_log[sid] = {
                "status": "local_retained_untouched",
                "existing_dir": str(existing_dir),
                "bam_path": str(existing_bam),
            }
            manifest["samples"] = samples_log
            _write_json(manifest_path, manifest)
            continue

        panel_bam = aln_dir / f"{sid}.panel200.bam"
        full_bam = aln_dir / f"{sid}.bam"
        quants_ok = all((oarfish_dir / f"{sid}.{st}.quant").exists() for st in _OARFISH_RUNS)
        target_bam = panel_bam if retain_panel_200 else full_bam
        if target_bam.exists() and quants_ok:
            samples_log[sid] = {
                "status": "already_prepared",
                "bam_path": str(target_bam),
                "bam_bytes": int(target_bam.stat().st_size),
            }
            manifest["samples"] = samples_log
            _write_json(manifest_path, manifest)
            continue

        t_sample_start = time.perf_counter()
        expected_reads = int(sample["expected_reads"])
        sample_fmt = str(sample.get("source_format", default_source_format)).strip().lower()
        if sample_fmt == "sra" and "sra_url" not in sample and "fastq_url" in sample:
            sample_fmt = "fastq"

        fq_path = fq_dir / f"{sid}.fastq.gz"
        sra_path = sra_dir / f"{sid}.sra"
        sra_deleted = False
        fastq_deleted = False

        if sample_fmt == "sra":
            sra_bytes = int(sample["sra_bytes"])
            sra_md5 = str(sample["sra_md5"])
            sra_url = str(sample["sra_url"])

            # 1. Download full Normalized .sra from AWS S3 + verify exact size and MD5 (M9-D6)
            dl_info = _download_sra_ranges(sra_url, sra_path, sra_bytes, sra_md5, http_ranges)

            # 2. Stream spot-ordered fasterq-dump (-e 1, no --origfmt) | minimap2 | samtools view
            t_aln = time.perf_counter()
            sample_tmp = sra_tmp_dir / sid
            sample_tmp.mkdir(parents=True, exist_ok=True)
            try:
                with (
                    open(aln_dir / f"{sid}.fasterq.log", "w", encoding="utf-8") as fqd_err,
                    open(aln_dir / f"{sid}.minimap2.log", "w", encoding="utf-8") as mm2_err,
                ):
                    fqd = subprocess.Popen(
                        [
                            "fasterq-dump",
                            "--split-spot",
                            "--stdout",
                            "-e",
                            "1",
                            "--seq-defline",
                            "@$ac.$si",
                            "--qual-defline",
                            "+",
                            "-t",
                            str(sample_tmp),
                            str(sra_path),
                        ],
                        stdout=subprocess.PIPE,
                        stderr=fqd_err,
                    )
                    mm2 = subprocess.Popen(
                        ["minimap2", "-t", str(threads), *_MINIMAP2_ALIGN_ARGS, str(align_ref), "-"],
                        stdin=fqd.stdout,
                        stdout=subprocess.PIPE,
                        stderr=mm2_err,
                    )
                    sam2bam = subprocess.Popen(
                        ["samtools", "view", "-b", "-o", str(full_bam), "-"],
                        stdin=mm2.stdout,
                    )
                    assert fqd.stdout is not None and mm2.stdout is not None
                    fqd.stdout.close()
                    mm2.stdout.close()
                    rc_sam = sam2bam.wait()
                    rc_mm2 = mm2.wait()
                    rc_fqd = fqd.wait()
            finally:
                shutil.rmtree(sample_tmp, ignore_errors=True)
            aln_sec = time.perf_counter() - t_aln
            if (rc_fqd, rc_mm2, rc_sam) != (0, 0, 0):
                raise RuntimeError(
                    f"SRA streaming alignment failed for {sid}: "
                    f"(fasterq-dump, minimap2, samtools)={(rc_fqd, rc_mm2, rc_sam)}."
                )
        else:
            fastq_bytes = int(sample["fastq_bytes"])
            fastq_url = str(sample["fastq_url"])

            # 1. Download FASTQ
            dl_info = _download_fastq_ranges(fastq_url, fq_path, fastq_bytes, http_ranges)

            # 2. Align with minimap2 | samtools view
            t_aln = time.perf_counter()
            with open(aln_dir / f"{sid}.minimap2.log", "w", encoding="utf-8") as err_fh:
                mm2 = subprocess.Popen(
                    ["minimap2", "-t", str(threads), *_MINIMAP2_ALIGN_ARGS, str(align_ref), str(fq_path)],
                    stdout=subprocess.PIPE,
                    stderr=err_fh,
                )
                sam2bam = subprocess.Popen(
                    ["samtools", "view", "-b", "-o", str(full_bam), "-"],
                    stdin=mm2.stdout,
                )
                assert mm2.stdout is not None
                mm2.stdout.close()
                rc_sam = sam2bam.wait()
                rc_mm2 = mm2.wait()
            aln_sec = time.perf_counter() - t_aln
            if (rc_sam, rc_mm2) != (0, 0):
                raise RuntimeError(f"Alignment failed for {sid}: (samtools, minimap2)={(rc_sam, rc_mm2)}.")

        # 3. Verify exact ENA/SRA read count BEFORE deleting source archive/FASTQ
        cnt_proc = subprocess.run(
            ["samtools", "view", "-c", "-F", "0x900", str(full_bam)],
            capture_output=True,
            text=True,
            check=True,
        )
        n_reads_bam = int(cnt_proc.stdout.strip())
        if n_reads_bam != expected_reads:
            raise RuntimeError(
                f"Read-count mismatch for {sid}: BAM has {n_reads_bam}, expected {expected_reads}; source retained."
            )
        if sample_fmt == "sra" and delete_sra and sra_path.exists():
            sra_path.unlink()
            sra_deleted = True
        if sample_fmt == "fastq" and delete_fastq and fq_path.exists():
            fq_path.unlink()
            fastq_deleted = True

        # 4. Split training reads & run Oarfish (stage1, stage2, truncation)
        names = _bam_primary_read_names(full_bam)
        train_names = [n for n in names if not is_withheld(n, split_seed=split_seed)]
        train_txt = split_dir / f"{sid}.train.txt"
        train_bam = aln_dir / f"{sid}.train.bam"
        train_txt.write_text("".join(f"{n}\n" for n in train_names), encoding="utf-8")
        subprocess.run(
            ["samtools", "view", "-b", "-N", str(train_txt), "-o", str(train_bam), str(full_bam)],
            check=True,
        )

        oarfish_times: dict[str, float] = {}
        for run_name, extra_args in _OARFISH_RUNS.items():
            t_oar = time.perf_counter()
            with open(oarfish_dir / f"{sid}.{run_name}.log", "w", encoding="utf-8") as err_fh:
                subprocess.run(
                    [
                        "oarfish",
                        "-j",
                        str(threads),
                        "-a",
                        str(train_bam),
                        "-o",
                        str(oarfish_dir / f"{sid}.{run_name}"),
                        *extra_args,
                    ],
                    check=True,
                    stderr=err_fh,
                )
            oarfish_times[run_name] = time.perf_counter() - t_oar

        if train_bam.exists():
            train_bam.unlink()
        if train_txt.exists():
            train_txt.unlink()

        # 5. M9-D5: slice compact 200-gene panel BAM and delete full ~13 GiB BAM
        slice_info: dict[str, int] | None = None
        full_bam_deleted = False
        if retain_panel_200:
            slice_info = slice_bam_to_panel(full_bam, panel_bam, panel_tx_names)
            if delete_full_bam and full_bam.exists():
                full_bam.unlink()
                full_bam_deleted = True

        disk_free = int(shutil.disk_usage(work_dir).free)
        samples_log[sid] = {
            "status": "prepared",
            "source_format": sample_fmt,
            "download": dl_info,
            "align_seconds": aln_sec,
            "align_ref": str(align_ref),
            "reads_in_bam": n_reads_bam,
            "expected_reads": expected_reads,
            "training_reads": len(train_names),
            "withheld_reads": len(names) - len(train_names),
            "sra_deleted": sra_deleted,
            "fastq_deleted": fastq_deleted,
            "oarfish_seconds": oarfish_times,
            "panel_slice": slice_info,
            "full_bam_deleted": full_bam_deleted,
            "retained_bam_path": str(panel_bam if retain_panel_200 else full_bam),
            "wall_seconds": time.perf_counter() - t_sample_start,
            "disk_free_bytes": disk_free,
        }
        tool_versions = {
            "minimap2": _tool_version(["minimap2", "--version"]),
            "samtools": _tool_version(["samtools", "--version"]),
            "oarfish": _tool_version(["oarfish", "--version"]),
        }
        if shutil.which("fasterq-dump") is not None:
            tool_versions["fasterq_dump"] = _tool_version(["fasterq-dump", "--version"])
        manifest["tool_versions"] = tool_versions
        manifest["samples"] = samples_log
        _write_json(manifest_path, manifest)

    return manifest


def _align_vector_to_panel(
    vec: np.ndarray,
    cohort_rec: GeneCohortRecord,
    panel_isos: tuple[str, ...],
) -> np.ndarray:
    """Align a cohort token-share vector (`K_c` or `K_c + 1`) onto `panel_isos` (+ optional `UNK`)."""
    arr = np.asarray(vec, dtype=np.float64)
    if cohort_rec.isoform_ids == panel_isos:
        return arr.copy()

    cohort_idx = {tx: i for i, tx in enumerate(cohort_rec.isoform_ids)}
    k_p = len(panel_isos)
    k_c = len(cohort_rec.isoform_ids)
    has_c_unk = cohort_rec.has_unk and arr.shape[0] == k_c + 1
    unk_mass = float(arr[-1]) if has_c_unk else 0.0

    # Pool cohort isoforms absent from panel_isos into UNK mass.
    panel_set = set(panel_isos)
    for tx, idx in cohort_idx.items():
        if tx not in panel_set:
            unk_mass += float(arr[idx])

    known_out = np.zeros((k_p,), dtype=np.float64)
    missing_slots: list[int] = []
    for p_i, tx in enumerate(panel_isos):
        if tx in cohort_idx:
            known_out[p_i] = float(arr[cohort_idx[tx]])
        else:
            missing_slots.append(p_i)

    if missing_slots:
        if unk_mass > 0.0:
            share_each = unk_mass / float(len(missing_slots) + (1 if has_c_unk else 0))
            for slot in missing_slots:
                known_out[slot] = share_each
            unk_mass = share_each if has_c_unk else 0.0
        else:
            for slot in missing_slots:
                known_out[slot] = 1e-6

    if has_c_unk or unk_mass > 0.0:
        out = np.concatenate([known_out, np.array([max(0.0, unk_mass)], dtype=np.float64)])
    else:
        out = known_out
    tot = float(out.sum())
    if tot <= 0.0:
        return np.full(out.shape, 1.0 / float(out.shape[0]), dtype=np.float64)
    return out / tot


def _load_aligned_oof_predictions(
    oof_npz_path: Path,
    cohort: LayerACohort,
    panel_isoforms_by_gene: Mapping[str, tuple[str, ...]],
) -> dict[str, dict[str, GeneForecastPrediction]]:
    """Load `oof_predictions.npz` (`allow_pickle=False`) and align predictions onto panel isoform order."""
    if not oof_npz_path.exists():
        return {}
    cohort_by_gene = {
        rec.gene_id: rec
        for rec in cohort.genes
        if rec.split == "development" and not rec.targets_masked
    }
    preds_by_model: dict[str, dict[str, GeneForecastPrediction]] = {}
    with np.load(oof_npz_path, allow_pickle=False) as data:
        gene_ids = [str(g) for g in data["gene_ids"].tolist()]
        folds = [int(f) for f in data["folds"].tolist()]
        indptr = np.asarray(data["cg_indptr"], dtype=np.int64)
        model_names = [str(m) for m in data["model_names"].tolist()]
        for m_name in model_names:
            d3_flat = np.asarray(data[f"{m_name}__pi_day3_flat"], dtype=np.float64)
            d5_flat = np.asarray(data[f"{m_name}__pi_day5_flat"], dtype=np.float64)
            m_dict: dict[str, GeneForecastPrediction] = {}
            for idx, gid in enumerate(gene_ids):
                if gid not in panel_isoforms_by_gene or gid not in cohort_by_gene:
                    continue
                s0, s1 = int(indptr[idx]), int(indptr[idx + 1])
                rec = cohort_by_gene[gid]
                panel_isos = panel_isoforms_by_gene[gid]
                pi3 = _align_vector_to_panel(d3_flat[s0:s1], rec, panel_isos)
                pi5 = _align_vector_to_panel(d5_flat[s0:s1], rec, panel_isos)
                m_dict[gid] = GeneForecastPrediction(
                    gene_id=gid,
                    fold=folds[idx],
                    pi_day3=pi3,
                    pi_day5=pi5,
                )
            preds_by_model[m_name] = m_dict
    return preds_by_model


def _build_layer_a_day_shares(
    cohort: LayerACohort,
    panel_isoforms_by_gene: Mapping[str, tuple[str, ...]],
) -> dict[str, dict[float, np.ndarray]]:
    """Extract Day-0/3/5 Layer A shares strictly for unmasked development genes."""
    out: dict[str, dict[float, np.ndarray]] = {}
    times_arr = np.asarray(cohort.sample_times, dtype=np.float64)
    unique_days = sorted({float(t) for t in times_arr.tolist()})
    for rec in cohort.genes:
        if rec.split != "development" or rec.targets_masked:
            continue
        gid = rec.gene_id
        if gid not in panel_isoforms_by_gene:
            continue
        panel_isos = panel_isoforms_by_gene[gid]
        day_map: dict[float, np.ndarray] = {}
        for day_val in unique_days:
            mask = np.isclose(times_arr, day_val, atol=1e-9)
            pooled = np.asarray(rec.token_counts[mask, :], dtype=np.float64).sum(axis=0)
            tot = float(pooled.sum())
            if tot > 0.0:
                raw_share = pooled / tot
                day_map[day_val] = _align_vector_to_panel(raw_share, rec, panel_isos)
        out[gid] = day_map
    return out


def _write_case_study_tsv(path: Path, case_studies: Mapping[str, Real2x2CaseStudyResult]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "gene_name",
        "gene_id",
        "stage",
        "n_bridging_reads_total",
        "coord_3d_j_mean",
        "coord_3d_total_ll",
        "coord_3d_converged",
        "independent_choice_total_ll",
        "constant_association_total_ll",
        "heterogeneous_r4_j_mean",
        "gn_n_reads",
        "gn_bridging_fraction",
        "gn_ker_g_dim",
        "gn_ker_g_has_j_component",
        "gn_j_profile_maximizer",
        "gn_delta_ell_prof",
        "gn_support_lo",
        "gn_support_hi",
        "zero_bridge_ker_g_has_j_component",
        "delta_j_capture_prop_len",
        "bulk_max_abs_j_endpoints",
    ]
    rows: list[dict[str, object]] = []
    for g_name, res in case_studies.items():
        for st in LAYER_B_OBS_STAGES:
            fit = res.per_stage_fits[st]
            cj = fit["centered_joint"]
            gn = fit["gauss_newton"]
            zb = fit["zero_bridge"]
            assert isinstance(cj, Mapping)
            rows.append(
                {
                    "gene_name": g_name,
                    "gene_id": res.gene_id,
                    "stage": st,
                    "n_bridging_reads_total": fit["n_bridging_reads_total"],
                    "coord_3d_j_mean": cj["coord_3d"]["j_mean"],  # type: ignore[index]
                    "coord_3d_total_ll": cj["coord_3d"]["total_ll"],  # type: ignore[index]
                    "coord_3d_converged": cj["coord_3d"]["converged"],  # type: ignore[index]
                    "independent_choice_total_ll": cj["independent_choice"]["total_ll"],  # type: ignore[index]
                    "constant_association_total_ll": cj["constant_association"]["total_ll"],  # type: ignore[index]
                    "heterogeneous_r4_j_mean": cj["heterogeneous_r4"]["j_mean"],  # type: ignore[index]
                    "gn_n_reads": gn.n_reads,  # type: ignore[attr-defined]
                    "gn_bridging_fraction": gn.bridging_fraction,  # type: ignore[attr-defined]
                    "gn_ker_g_dim": gn.ker_g_dim,  # type: ignore[attr-defined]
                    "gn_ker_g_has_j_component": gn.ker_g_has_j_component,  # type: ignore[attr-defined]
                    "gn_j_profile_maximizer": gn.j_profile_maximizer,  # type: ignore[attr-defined]
                    "gn_delta_ell_prof": gn.delta_ell_prof,  # type: ignore[attr-defined]
                    "gn_support_lo": gn.profile_support_interval_1p92[0],  # type: ignore[attr-defined]
                    "gn_support_hi": gn.profile_support_interval_1p92[1],  # type: ignore[attr-defined]
                    "zero_bridge_ker_g_has_j_component": zb.ker_g_has_j_component,  # type: ignore[attr-defined]
                    "delta_j_capture_prop_len": res.capture_length_offset["delta_j_prop_len"],
                    "bulk_max_abs_j_endpoints": res.bulk_mixture_bound["max_abs_j_bulk_endpoints"],
                }
            )
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _write_panel_tsv(path: Path, report: RealLayerBPanelReport) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["subset", "stage", "model", "withheld_ll_per_read"]
    rows: list[dict[str, object]] = []
    for subset, by_stage in report.panel_withheld_ll_by_model.items():
        for st, by_model in by_stage.items():
            for m_name, val in by_model.items():
                rows.append(
                    {
                        "subset": subset,
                        "stage": st,
                        "model": m_name,
                        "withheld_ll_per_read": val,
                    }
                )
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _resolve_sample_specs(
    samples_cfg: Sequence[Mapping[str, object]],
    work_dir: Path,
    sample_ids_filter: Sequence[str] | None,
) -> list[RealSampleSpec]:
    selected = set(sample_ids_filter) if sample_ids_filter else None
    specs: list[RealSampleSpec] = []
    for sample in samples_cfg:
        sid = str(sample["sample_id"])
        if selected is not None and sid not in selected:
            continue
        if bool(sample.get("local_retained", False)):
            base_dir = Path(str(sample["existing_dir"]))
            bam_path = base_dir / "aln" / f"{sid}.bam"
            oar_s2 = base_dir / "oarfish" / f"{sid}.stage2.quant"
            oar_tr = base_dir / "oarfish" / f"{sid}.truncation.quant"
        else:
            if "bam_path" in sample:
                bam_path = Path(str(sample["bam_path"]))
            else:
                panel_bam = work_dir / "aln" / f"{sid}.panel200.bam"
                full_bam = work_dir / "aln" / f"{sid}.bam"
                bam_path = panel_bam if panel_bam.exists() else full_bam
            oar_s2 = (
                Path(str(sample["oarfish_stage2_quant"]))
                if "oarfish_stage2_quant" in sample and sample["oarfish_stage2_quant"] is not None
                else work_dir / "oarfish" / f"{sid}.stage2.quant"
            )
            oar_tr = (
                Path(str(sample["oarfish_trunc_quant"]))
                if "oarfish_trunc_quant" in sample and sample["oarfish_trunc_quant"] is not None
                else work_dir / "oarfish" / f"{sid}.truncation.quant"
            )
        specs.append(
            RealSampleSpec(
                sample_id=sid,
                day=float(sample["day"]),
                replicate=int(sample["replicate"]),
                bam_path=bam_path,
                oarfish_stage2_quant=oar_s2 if oar_s2.exists() else None,
                oarfish_trunc_quant=oar_tr if oar_tr.exists() else None,
            )
        )
    return specs


def _analyze(cfg: Mapping[str, object], sample_ids_filter: Sequence[str] | None) -> RealLayerBPanelReport:
    t0 = time.perf_counter()
    ana_cfg = cfg["analysis"]
    paths_cfg = cfg["paths"]
    samples_cfg = cfg["samples"]
    assert isinstance(ana_cfg, Mapping) and isinstance(paths_cfg, Mapping) and isinstance(samples_cfg, Sequence)

    work_dir = Path(str(paths_cfg["work_dir"]))
    output_dir = Path(str(paths_cfg["output_dir"]))
    case_study_tsv = Path(str(paths_cfg["case_study_tsv"]))
    panel_tsv = Path(str(paths_cfg["panel_tsv"]))

    specs = _resolve_sample_specs(samples_cfg, work_dir, sample_ids_filter)
    raw_targets = ana_cfg.get("target_gene_ids")
    target_gene_ids = frozenset(str(g) for g in raw_targets) if raw_targets is not None else None  # type: ignore[union-attr]

    panel = build_real_layer_b_panel(
        specs,
        gene_set_path=Path(str(paths_cfg["gene_set_path"])),
        tx2gene_path=Path(str(paths_cfg["tx2gene_path"])),
        gff_path=Path(str(paths_cfg["gff_path"])),
        shortlist_path=Path(str(paths_cfg["shortlist_path"])),
        split_seed=int(ana_cfg.get("split_seed", 0)),
        alpha_unk=float(ana_cfg.get("alpha_unk", 1e-3)),
        target_gene_ids=target_gene_ids,
    )

    cohort_npz = Path(str(paths_cfg["cohort_npz"]))
    oof_npz = Path(str(paths_cfg["oof_predictions_npz"]))
    if cohort_npz.exists():
        cohort = load_layer_a_cohort(cohort_npz)
        assert_confirmation_masked(cohort)
        frozen_preds = _load_aligned_oof_predictions(oof_npz, cohort, panel.isoform_ids_by_gene)
        layer_a_shares = _build_layer_a_day_shares(cohort, panel.isoform_ids_by_gene)
    else:
        frozen_preds = {}
        layer_a_shares = None

    baseline_cfg = BaselineFitConfig(n_bootstrap=int(ana_cfg.get("n_bootstrap", 2000)))
    report = evaluate_real_layer_b_panel(
        panel,
        frozen_predictions_by_model=frozen_preds,
        layer_a_day_shares_by_gene=layer_a_shares,
        baseline_cfg=baseline_cfg,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    panel_report_payload = {
        "benchmark_source_hash": source_hash(),
        "wall_seconds": time.perf_counter() - t0,
        "peak_rss_mib": _peak_rss_mib(),
        "unk_weights_source": panel.unk_weights_source,
        "report": report,
    }
    _write_json(output_dir / "layer_b_panel_report.json", panel_report_payload)
    _write_json(output_dir / "hnrnpd_actn4_trajectories.json", {"case_studies": report.case_studies})
    _write_case_study_tsv(case_study_tsv, report.case_studies)
    _write_panel_tsv(panel_tsv, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    """Execute M09 real GSE245324 Layer B sample preparation and/or analysis CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.prepare_samples and not args.analyze:
        parser.error("Specify at least one of --prepare-samples or --analyze.")

    config_path = Path(args.config)
    if not config_path.exists():
        raise FileNotFoundError(f"Config TOML not found: {config_path}")
    with open(config_path, "rb") as fh:
        cfg = tomllib.load(fh)

    if args.prepare_samples:
        _prepare_samples(cfg, args.sample_ids)
    if args.analyze:
        _analyze(cfg, args.sample_ids)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
