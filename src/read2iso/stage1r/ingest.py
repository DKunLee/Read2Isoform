"""Real long-read ingestion adapters, disk guard, compact `a_srk` `.npz` IO, and sequential pipeline (`M12-T1`, `D038`).

Provides real `spearfish v0.3.2` 14/15-column TSV (`qscore` + `flags`) and PAF adapters,
`oarfish v0.13.0` `.quant` parsing, hard `>= 60 GiB` disk-space guarding, compact
per-sample `a_srk` `.npz` serialization (without pickle), `CRISPore-seq` gRNA/HTO barcode
demultiplexing, and strictly sequential fetch-map-delete execution.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.observation_v2 import (
    PlatformType,
    SpearfishHit,
    build_calibrated_gene_likelihoods,
    spearfish_hits_to_kept_reads,
)

DEFAULT_MIN_FREE_GIB: float = 60.0
DEFAULT_EXCLUDE_FLAGS: frozenset[str] = frozenset({"low_score", "low_coverage"})

SpearfishPreset = Literal["ont", "drna", "hifi", "ont-cdna", "ont-drna"]
ScoreColumnChoice = Literal["auto", "qscore", "score"]
IngestStatus = Literal["completed", "skipped_existing", "failed", "blocked_disk_guard"]

_VALID_PLATFORMS: frozenset[str] = frozenset({"ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX", "ILLUMINA_SR"})
_VALID_PRESETS: frozenset[str] = frozenset({"ont", "drna", "hifi", "ont-cdna", "ont-drna"})
_PRESET_TO_SPEARFISH_CLI: dict[str, str] = {"ont": "ont", "drna": "drna", "hifi": "hifi", "ont-cdna": "ont", "ont-drna": "drna"}
_VALID_SCORE_COLUMNS: frozenset[str] = frozenset({"auto", "qscore", "score"})
_VALID_INGEST_STATUSES: frozenset[str] = frozenset({"completed", "skipped_existing", "failed", "blocked_disk_guard"})
_VALID_STRANDS: frozenset[str] = frozenset({"+", "-"})
_EMPTY_FLAG_SENTINELS: frozenset[str] = frozenset({"", ".", "-", "none"})

_SPEARFISH_V03_REQUIRED_COLUMNS: tuple[str, ...] = (
    "read", "read_len", "strand", "rank", "transcript", "score", "qstart",
    "qend", "tstart", "tend", "anchors", "anchored", "max_disc", "flags",
)
_SPEARFISH_V03_OPTIONAL_COLUMNS: tuple[str, ...] = ("qscore",)
_SPEARFISH_V03_ALL_COLUMNS: frozenset[str] = frozenset((*_SPEARFISH_V03_REQUIRED_COLUMNS, *_SPEARFISH_V03_OPTIONAL_COLUMNS))

_OARFISH_REQUIRED_COLUMNS: tuple[str, ...] = ("tname", "len", "num_reads")
_COMPACT_NPZ_FORMAT = "read2iso.stage1r.compact_likelihoods.v1"
_COMPACT_NPZ_KEYS: tuple[str, ...] = ("manifest_utf8", "indptr", "indices", "data", "n_rows", "nnz", "time", "replicate")

_SIRV_ISOFORM_RE = re.compile(r"^(SIRV[1-7])\d{2}$", re.IGNORECASE)
_SEQUIN_ISOFORM_RE = re.compile(r"^(R[12]_\d+)_\d+$", re.IGNORECASE)
_SEQUIN_GENE_RE = re.compile(r"^R[12]_\d+$", re.IGNORECASE)
_KV_TOKEN_RE = re.compile(r"^([A-Za-z0-9_]+)[:=](.+)$")
_SUBPROCESS_TIMEOUT_SECONDS: int = 7200
_DOWNLOAD_CHUNK_BYTES: int = 1024 * 1024
_DISK_RECHECK_INTERVAL_BYTES: int = 64 * 1024 * 1024
_STRAND_MAP: dict[str, Literal["+", "-"]] = {"+": "+", "1": "+", "-": "-", "-1": "-"}
_SPIKE_CAT_TAGS: tuple[str, ...] = ("SIRV", "ERCC", "SEQUIN", "SPIKE")
_NON_SPIKE_CAT_TAGS: tuple[str, ...] = ("GENCODE", "ENSEMBL", "REFSEQ", "XU", "COMBINED", "HUMAN", "MOUSE", "MIXED")

__all__ = [
    "DEFAULT_EXCLUDE_FLAGS", "DEFAULT_MIN_FREE_GIB", "DiskGuardError", "DiskGuardStatus",
    "IngestStatus", "OarfishQuantEntry", "RunIngestReceipt", "RunIngestSpec",
    "ScoreColumnChoice", "SpearfishPreset", "SpearfishV03Record", "TranscriptMeta",
    "build_sample_gene_likelihoods_from_hits", "check_disk_guard", "demux_crispore_barcodes",
    "load_compact_likelihoods_npz", "parse_oarfish_quant", "parse_spearfish_v03_paf",
    "parse_spearfish_v03_tsv", "parse_spearfish_v03_tsv_records", "parse_transcript_fasta_meta",
    "run_sequential_fetch_map_delete", "save_compact_likelihoods_npz",
]


class DiskGuardError(RuntimeError):
    """Raised when available filesystem free space falls below the configured `min_free_gib` threshold."""


def _require_nonempty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out}")
    if min_value is not None:
        if min_exclusive and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not min_exclusive and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _open_text_maybe_gz(path: Path) -> TextIO:
    with path.open("rb") as raw:
        magic = raw.read(2)
    if magic == b"\x1f\x8b":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _parse_flag_tokens(raw: str) -> tuple[str, ...]:
    stripped = raw.strip()
    if stripped.lower() in _EMPTY_FLAG_SENTINELS:
        return ()
    tokens: list[str] = []
    seen: set[str] = set()
    for part in stripped.split(","):
        tok = part.strip()
        if tok.lower() in _EMPTY_FLAG_SENTINELS:
            continue
        if tok not in seen:
            seen.add(tok)
            tokens.append(tok)
    return tuple(tokens)


def _compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _set_frozen_attrs(obj: object, **values: object) -> None:
    for key, val in values.items():
        object.__setattr__(obj, key, val)


def _compute_file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class DiskGuardStatus:
    """Snapshot of available filesystem capacity evaluated against `min_free_gib`."""

    path: Path
    free_bytes: int
    total_bytes: int
    free_gib: float
    min_free_gib: float
    ok: bool

    def __post_init__(self) -> None:
        _set_frozen_attrs(
            self,
            path=Path(self.path),
            free_bytes=_require_int(self.free_bytes, "free_bytes", min_value=0),
            total_bytes=_require_int(self.total_bytes, "total_bytes", min_value=0),
            free_gib=_require_float(self.free_gib, "free_gib", min_value=0.0),
            min_free_gib=_require_float(self.min_free_gib, "min_free_gib", min_value=0.0, min_exclusive=True),
            ok=_require_bool(self.ok, "ok"),
        )


@dataclass(frozen=True)
class SpearfishV03Record:
    """One raw alignment row from real `spearfish v0.3.x` 14- or 15-column TSV output."""

    read_name: str
    read_length: int
    strand: Literal["+", "-"]
    rank: int
    transcript_id: str
    score: float
    qstart: int
    qend: int
    tstart: int
    tend: int
    anchors: int
    anchored: int
    max_disc: int
    flags: tuple[str, ...] = ()
    qscore: float | None = None

    def __post_init__(self) -> None:
        _require_nonempty_str(self.read_name, "read_name")
        read_length = _require_int(self.read_length, "read_length", min_value=1)
        if self.strand not in _VALID_STRANDS:
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        rank = _require_int(self.rank, "rank", min_value=0)
        _require_nonempty_str(self.transcript_id, "transcript_id")
        score = _require_float(self.score, "score")
        qstart = _require_int(self.qstart, "qstart", min_value=0)
        qend = _require_int(self.qend, "qend", min_value=qstart + 1)
        tstart = _require_int(self.tstart, "tstart", min_value=0)
        tend = _require_int(self.tend, "tend", min_value=tstart + 1)
        anchors = _require_int(self.anchors, "anchors", min_value=0)
        anchored = _require_int(self.anchored, "anchored", min_value=0)
        max_disc = _require_int(self.max_disc, "max_disc", min_value=0)

        if isinstance(self.flags, str):
            flags = _parse_flag_tokens(self.flags)
        else:
            raw_flags = tuple(self.flags)
            cleaned_flags: list[str] = []
            for item in raw_flags:
                if not isinstance(item, str):
                    raise ValueError(f"flag token must be str, got {type(item).__name__}")
                tok = item.strip()
                if tok.lower() not in _EMPTY_FLAG_SENTINELS:
                    cleaned_flags.append(tok)
            flags = tuple(cleaned_flags)

        qscore = None if self.qscore is None else _require_float(self.qscore, "qscore")
        _set_frozen_attrs(
            self,
            read_length=read_length, rank=rank, score=score, qstart=qstart, qend=qend,
            tstart=tstart, tend=tend, anchors=anchors, anchored=anchored,
            max_disc=max_disc, flags=flags, qscore=qscore,
        )


@dataclass(frozen=True)
class OarfishQuantEntry:
    """One transcript abundance row parsed from `oarfish v0.13.0` `.quant` TSV."""

    transcript_id: str
    length: int
    num_reads: float

    def __post_init__(self) -> None:
        _require_nonempty_str(self.transcript_id, "transcript_id")
        _set_frozen_attrs(
            self,
            length=_require_int(self.length, "length", min_value=1),
            num_reads=_require_float(self.num_reads, "num_reads", min_value=0.0),
        )


@dataclass(frozen=True)
class TranscriptMeta:
    """Reference transcript metadata extracted from FASTA/GTF catalogs (GENCODE, SIRV, Sequins, ERCC, Xu 2026)."""

    transcript_id: str
    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    length: int
    gc_content: float
    is_spike_in: bool = False
    catalog: str = "reference"

    def __post_init__(self) -> None:
        _require_nonempty_str(self.transcript_id, "transcript_id")
        _require_nonempty_str(self.gene_id, "gene_id")
        if not isinstance(self.chrom, str):
            raise ValueError(f"chrom must be str, got {type(self.chrom).__name__}")
        if self.strand not in _VALID_STRANDS:
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        length = _require_int(self.length, "length", min_value=1)
        gc_content = _require_float(self.gc_content, "gc_content", min_value=0.0, max_value=1.0)
        is_spike_in = _require_bool(self.is_spike_in, "is_spike_in")
        if not isinstance(self.catalog, str):
            raise ValueError(f"catalog must be str, got {type(self.catalog).__name__}")
        _set_frozen_attrs(self, length=length, gc_content=gc_content, is_spike_in=is_spike_in)


@dataclass(frozen=True)
class RunIngestSpec:
    """Declarative specification for one sequential fetch-map-delete sequencing run."""

    run_id: str
    cohort_id: str
    sample_id: str
    platform: PlatformType
    source_url: str
    expected_size_bytes: int | None = None
    expected_md5: str | None = None
    spearfish_preset: SpearfishPreset = "ont"
    delete_raw_after_map: bool = True

    def __post_init__(self) -> None:
        _require_nonempty_str(self.run_id, "run_id")
        _require_nonempty_str(self.cohort_id, "cohort_id")
        _require_nonempty_str(self.sample_id, "sample_id")
        if self.platform not in _VALID_PLATFORMS:
            raise ValueError(f"invalid platform: {self.platform!r}")
        _require_nonempty_str(self.source_url, "source_url")
        size = None if self.expected_size_bytes is None else _require_int(
            self.expected_size_bytes, "expected_size_bytes", min_value=0
        )
        md5 = None if self.expected_md5 is None else _require_nonempty_str(self.expected_md5, "expected_md5").strip().lower()
        if self.spearfish_preset not in _VALID_PRESETS:
            raise ValueError(f"invalid spearfish_preset: {self.spearfish_preset!r}")
        delete_raw = _require_bool(self.delete_raw_after_map, "delete_raw_after_map")
        _set_frozen_attrs(self, expected_size_bytes=size, expected_md5=md5, delete_raw_after_map=delete_raw)


@dataclass(frozen=True)
class RunIngestReceipt:
    """Auditable receipt emitted by `run_sequential_fetch_map_delete`."""

    run_id: str
    cohort_id: str
    sample_id: str
    platform: PlatformType
    status: IngestStatus
    n_genes: int
    n_reads_mapped: int
    raw_deleted: bool
    compact_npz_path: str
    compact_npz_sha256: str
    oarfish_quant_path: str = ""
    free_gib_after: float = 0.0
    notes: str = ""

    def __post_init__(self) -> None:
        _require_nonempty_str(self.run_id, "run_id")
        _require_nonempty_str(self.cohort_id, "cohort_id")
        _require_nonempty_str(self.sample_id, "sample_id")
        if self.platform not in _VALID_PLATFORMS:
            raise ValueError(f"invalid platform: {self.platform!r}")
        if self.status not in _VALID_INGEST_STATUSES:
            raise ValueError(f"invalid status: {self.status!r}")
        n_genes = _require_int(self.n_genes, "n_genes", min_value=0)
        n_reads = _require_int(self.n_reads_mapped, "n_reads_mapped", min_value=0)
        raw_deleted = _require_bool(self.raw_deleted, "raw_deleted")
        if not isinstance(self.compact_npz_path, str):
            raise ValueError("compact_npz_path must be str")
        if not isinstance(self.compact_npz_sha256, str):
            raise ValueError("compact_npz_sha256 must be str")
        if not isinstance(self.oarfish_quant_path, str):
            raise ValueError("oarfish_quant_path must be str")
        free_gib = _require_float(self.free_gib_after, "free_gib_after", min_value=0.0)
        if not isinstance(self.notes, str):
            raise ValueError("notes must be str")
        _set_frozen_attrs(self, n_genes=n_genes, n_reads_mapped=n_reads, raw_deleted=raw_deleted, free_gib_after=free_gib)


def _nearest_existing_path(path: Path) -> Path:
    resolved = path.expanduser().resolve(strict=False)
    for candidate in (resolved, *resolved.parents):
        if candidate.exists():
            return candidate
    return Path("/")


def check_disk_guard(
    path: str | Path,
    *,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    raise_on_fail: bool = True,
) -> DiskGuardStatus:
    """Check free space on the filesystem containing `path` against `min_free_gib`.

    Raises:
        ValueError: `min_free_gib <= 0` or non-finite.
        DiskGuardError: `raise_on_fail` is `True` and `free_gib < min_free_gib`.
    """
    threshold = _require_float(min_free_gib, "min_free_gib", min_value=0.0, min_exclusive=True)
    should_raise = _require_bool(raise_on_fail, "raise_on_fail")
    target = Path(path)
    probe = _nearest_existing_path(target)
    usage = shutil.disk_usage(probe)
    free_gib = float(usage.free) / float(1024**3)
    ok = free_gib >= threshold
    status = DiskGuardStatus(
        path=target,
        free_bytes=int(usage.free),
        total_bytes=int(usage.total),
        free_gib=free_gib,
        min_free_gib=threshold,
        ok=ok,
    )
    if should_raise and not ok:
        raise DiskGuardError(
            f"Disk guard blocked at {target} (probed {probe}): {free_gib:.2f} GiB free < required {threshold:.2f} GiB"
        )
    return status


def _detect_spearfish_tsv_header(fields: Sequence[str]) -> tuple[bool, dict[str, int] | None]:
    lowered = [f.strip().lower() for f in fields]
    matched_known = sum(1 for col in lowered if col in _SPEARFISH_V03_ALL_COLUMNS)
    if matched_known >= 2 or (lowered and lowered[0] in {"read", "qname", "read_name"}):
        col_map: dict[str, int] = {}
        for idx, name in enumerate(lowered):
            if name in _SPEARFISH_V03_ALL_COLUMNS and name not in col_map:
                col_map[name] = idx
        missing = [c for c in _SPEARFISH_V03_REQUIRED_COLUMNS if c not in col_map]
        if missing:
            raise ValueError(f"spearfish v0.3 TSV header missing required columns: {', '.join(missing)}")
        return True, col_map
    return False, None


def _parse_optional_qscore(raw: str) -> float | None:
    stripped = raw.strip()
    if stripped.lower() in _EMPTY_FLAG_SENTINELS:
        return None
    val = float(stripped)
    if not math.isfinite(val):
        raise ValueError(f"non-finite qscore: {raw!r}")
    return val


_DEFAULT_TSV_COL_MAP: dict[str, int] = {
    name: idx for idx, name in enumerate((*_SPEARFISH_V03_REQUIRED_COLUMNS, *_SPEARFISH_V03_OPTIONAL_COLUMNS))
}


def _parse_spearfish_tsv_row(fields: Sequence[str], col_map: Mapping[str, int] | None) -> SpearfishV03Record:
    if col_map is None:
        if len(fields) not in (14, 15):
            raise ValueError(f"expected 14 or 15 tab-separated columns, got {len(fields)}")
        idx_map: Mapping[str, int] = _DEFAULT_TSV_COL_MAP
    else:
        required_max = max(col_map[c] for c in _SPEARFISH_V03_REQUIRED_COLUMNS)
        if len(fields) <= required_max:
            raise ValueError(f"row has {len(fields)} columns, need > {required_max}")
        idx_map = col_map

    strand = fields[idx_map["strand"]].strip()
    if strand not in _VALID_STRANDS:
        raise ValueError(f"invalid strand: {strand!r}")
    qscore_idx = idx_map.get("qscore")
    qscore = _parse_optional_qscore(fields[qscore_idx]) if qscore_idx is not None and qscore_idx < len(fields) else None
    return SpearfishV03Record(
        read_name=fields[idx_map["read"]].strip(),
        read_length=int(fields[idx_map["read_len"]]),
        strand="+" if strand == "+" else "-",
        rank=int(fields[idx_map["rank"]]),
        transcript_id=fields[idx_map["transcript"]].strip(),
        score=float(fields[idx_map["score"]]),
        qstart=int(fields[idx_map["qstart"]]),
        qend=int(fields[idx_map["qend"]]),
        tstart=int(fields[idx_map["tstart"]]),
        tend=int(fields[idx_map["tend"]]),
        anchors=int(fields[idx_map["anchors"]]),
        anchored=int(fields[idx_map["anchored"]]),
        max_disc=int(fields[idx_map["max_disc"]]),
        flags=_parse_flag_tokens(fields[idx_map["flags"]]),
        qscore=qscore,
    )


def parse_spearfish_v03_tsv_records(path: str | Path) -> tuple[SpearfishV03Record, ...]:
    """Stream-parse `spearfish v0.3.x` 14- or 15-column TSV (headered or headerless, plain or `.gz`)."""
    tsv_path = Path(path)
    records: list[SpearfishV03Record] = []
    col_map: dict[str, int] | None = None
    saw_first = False

    with _open_text_maybe_gz(tsv_path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if not saw_first:
                saw_first = True
                try:
                    is_header, detected_map = _detect_spearfish_tsv_header(fields)
                except ValueError as exc:
                    raise ValueError(f"malformed spearfish v0.3 TSV at {tsv_path}:{lineno}: {exc}") from exc
                if is_header:
                    col_map = detected_map
                    continue
            try:
                records.append(_parse_spearfish_tsv_row(fields, col_map))
            except (IndexError, ValueError) as exc:
                raise ValueError(f"malformed spearfish v0.3 TSV at {tsv_path}:{lineno}: {exc}") from exc

    return tuple(records)


def _normalize_exclude_flags(exclude_flags: frozenset[str]) -> frozenset[str]:
    result: set[str] = set()
    for item in exclude_flags:
        if not isinstance(item, str):
            raise ValueError(f"exclude_flags elements must be str, got {type(item).__name__}")
        tok = item.strip()
        if tok:
            result.add(tok)
    return frozenset(result)


def _compute_delta(score: float, max_score: float) -> float:
    delta = score - max_score
    if delta > 0.0:
        delta = 0.0
    return 0.0 if delta == 0.0 else delta


def parse_spearfish_v03_tsv(
    path: str | Path,
    *,
    score_column: ScoreColumnChoice = "auto",
    exclude_flags: frozenset[str] = DEFAULT_EXCLUDE_FLAGS,
) -> tuple[SpearfishHit, ...]:
    """Parse `spearfish v0.3.x` TSV into canonical `M11` `SpearfishHit` records with per-read `delta_score <= 0.0`."""
    if score_column not in _VALID_SCORE_COLUMNS:
        raise ValueError(f"invalid score_column: {score_column!r}")
    excl = _normalize_exclude_flags(exclude_flags)
    records = parse_spearfish_v03_tsv_records(path)

    if score_column == "qscore" and records and all(rec.qscore is None for rec in records):
        raise ValueError("score_column='qscore' requested, but qscore column is absent from TSV")

    filtered = [rec for rec in records if not (excl and any(flag in excl for flag in rec.flags))]
    read_has_all_qscore: dict[str, bool] = {}
    if score_column == "auto":
        for rec in filtered:
            read_has_all_qscore[rec.read_name] = read_has_all_qscore.get(rec.read_name, True) and (rec.qscore is not None)

    kept: list[tuple[SpearfishV03Record, float]] = []
    max_score_by_read: dict[str, float] = {}
    for rec in filtered:
        if score_column == "qscore":
            if rec.qscore is None:
                raise ValueError(f"score_column='qscore' requested, but qscore is missing for read {rec.read_name!r}")
            selected = rec.qscore
        elif score_column == "score":
            selected = rec.score
        else:
            selected = rec.qscore if (read_has_all_qscore[rec.read_name] and rec.qscore is not None) else rec.score

        prev = max_score_by_read.get(rec.read_name)
        if prev is None or selected > prev:
            max_score_by_read[rec.read_name] = selected
        kept.append((rec, selected))

    return tuple(
        SpearfishHit(
            read_name=rec.read_name,
            transcript_id=rec.transcript_id,
            start=rec.tstart,
            end=rec.tend,
            delta_score=_compute_delta(selected, max_score_by_read[rec.read_name]),
            read_length=rec.read_length,
            mapq=60,
        )
        for rec, selected in kept
    )


def _parse_v03_paf_tags(tag_fields: Sequence[str]) -> tuple[dict[str, float], tuple[str, ...]]:
    scores: dict[str, float] = {}
    flags: tuple[str, ...] = ()
    for field in tag_fields:
        parts = field.split(":", 2)
        if len(parts) != 3:
            continue
        key, tag_type, val_str = parts
        if key in ("qs", "sc", "AS") and tag_type in ("i", "f"):
            val = float(val_str)
            if not math.isfinite(val):
                raise ValueError(f"non-finite PAF tag {key}:{tag_type}:{val_str}")
            scores[key] = val
        elif key == "fl" and tag_type == "Z":
            flags = _parse_flag_tokens(val_str)
    return scores, flags


def _select_paf_score(
    read_name: str,
    tags: Mapping[str, float],
    score_column: ScoreColumnChoice,
) -> float:
    if score_column == "qscore":
        if "qs" not in tags:
            raise ValueError(f"score_column='qscore' requested, but qs:f: tag is absent for read {read_name!r}")
        return tags["qs"]
    if score_column == "score":
        if "sc" in tags:
            return tags["sc"]
        if "AS" in tags:
            return tags["AS"]
        raise ValueError(f"score_column='score' requested, but neither sc:f: nor AS:i: tag is present for {read_name!r}")
    if "qs" in tags:
        return tags["qs"]
    if "sc" in tags:
        return tags["sc"]
    if "AS" in tags:
        return tags["AS"]
    return 0.0


def parse_spearfish_v03_paf(
    path: str | Path,
    *,
    score_column: ScoreColumnChoice = "auto",
    exclude_flags: frozenset[str] = DEFAULT_EXCLUDE_FLAGS,
) -> tuple[SpearfishHit, ...]:
    """Parse `spearfish v0.3.x` PAF (plain or `.gz`), resolving `qs:f:`/`sc:f:`/`AS:i:` and `fl:Z:` tags into `SpearfishHit`."""
    if score_column not in _VALID_SCORE_COLUMNS:
        raise ValueError(f"invalid score_column: {score_column!r}")
    excl = _normalize_exclude_flags(exclude_flags)
    paf_path = Path(path)

    parsed_rows: list[tuple[str, str, int, int, int, int, dict[str, float], tuple[str, ...]]] = []
    with _open_text_maybe_gz(paf_path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) < 12:
                raise ValueError(
                    f"malformed spearfish v0.3 PAF at {paf_path}:{lineno}: expected >= 12 columns, got {len(fields)}"
                )
            try:
                read_name = _require_nonempty_str(fields[0].strip(), "read_name")
                read_length = _require_int(int(fields[1]), "read_length", min_value=1)
                qstart = _require_int(int(fields[2]), "qstart", min_value=0)
                _require_int(int(fields[3]), "qend", min_value=qstart + 1)
                strand = fields[4].strip()
                if strand not in _VALID_STRANDS:
                    raise ValueError(f"invalid PAF strand: {strand!r}")
                transcript_id = _require_nonempty_str(fields[5].strip(), "transcript_id")
                _require_int(int(fields[6]), "tlen", min_value=1)
                tstart = _require_int(int(fields[7]), "tstart", min_value=0)
                tend = _require_int(int(fields[8]), "tend", min_value=tstart + 1)
                _require_int(int(fields[9]), "nmatch", min_value=0)
                _require_int(int(fields[10]), "alen", min_value=0)
                mapq = _require_int(int(fields[11]), "mapq", min_value=0)
                tags, flags = _parse_v03_paf_tags(fields[12:])
            except ValueError as exc:
                raise ValueError(f"malformed spearfish v0.3 PAF at {paf_path}:{lineno}: {exc}") from exc

            parsed_rows.append((read_name, transcript_id, tstart, tend, read_length, mapq, tags, flags))

    if score_column == "qscore" and parsed_rows and all("qs" not in row[6] for row in parsed_rows):
        raise ValueError("score_column='qscore' requested, but qs:f: tag is absent from PAF")

    filtered_rows = [row for row in parsed_rows if not (excl and any(flag in excl for flag in row[7]))]
    auto_tag_by_read: dict[str, str | None] = {}
    if score_column == "auto":
        tags_by_read: dict[str, list[dict[str, float]]] = {}
        for row in filtered_rows:
            tags_by_read.setdefault(row[0], []).append(row[6])
        for rname, tag_list in tags_by_read.items():
            chosen: str | None = None
            for cand in ("qs", "sc", "AS"):
                if all(cand in t for t in tag_list):
                    chosen = cand
                    break
            auto_tag_by_read[rname] = chosen

    kept: list[tuple[str, str, int, int, int, int, float]] = []
    max_score_by_read: dict[str, float] = {}
    for read_name, transcript_id, tstart, tend, read_length, mapq, tags, _flags in filtered_rows:
        if score_column == "auto":
            auto_tag = auto_tag_by_read.get(read_name)
            selected = tags[auto_tag] if auto_tag is not None else 0.0
        else:
            selected = _select_paf_score(read_name, tags, score_column)
        prev = max_score_by_read.get(read_name)
        if prev is None or selected > prev:
            max_score_by_read[read_name] = selected
        kept.append((read_name, transcript_id, tstart, tend, read_length, mapq, selected))

    return tuple(
        SpearfishHit(
            read_name=read_name,
            transcript_id=transcript_id,
            start=tstart,
            end=tend,
            delta_score=_compute_delta(selected, max_score_by_read[read_name]),
            read_length=read_length,
            mapq=mapq,
        )
        for read_name, transcript_id, tstart, tend, read_length, mapq, selected in kept
    )


def parse_oarfish_quant(path: str | Path) -> tuple[OarfishQuantEntry, ...]:
    """Parse `oarfish v0.13.0` `.quant` TSV (`tname`, `len`, `num_reads`) into validated `OarfishQuantEntry` records."""
    quant_path = Path(path)
    entries: list[OarfishQuantEntry] = []
    seen_tx: set[str] = set()
    col_map: dict[str, int] | None = None

    with _open_text_maybe_gz(quant_path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.split("\t")
            if col_map is None:
                lowered = [f.strip().lower() for f in fields]
                col_map = {}
                for req in _OARFISH_REQUIRED_COLUMNS:
                    if req in lowered:
                        col_map[req] = lowered.index(req)
                missing = [req for req in _OARFISH_REQUIRED_COLUMNS if req not in col_map]
                if missing:
                    raise ValueError(
                        f"oarfish .quant header at {quant_path}:{lineno} missing required columns: {', '.join(missing)}"
                    )
                continue

            req_max = max(col_map.values())
            if len(fields) <= req_max:
                raise ValueError(
                    f"malformed oarfish .quant row at {quant_path}:{lineno}: expected > {req_max} columns, got {len(fields)}"
                )
            try:
                tx_id = _require_nonempty_str(fields[col_map["tname"]].strip(), "tname")
                if tx_id in seen_tx:
                    raise ValueError(f"duplicate transcript ID {tx_id!r}")
                seen_tx.add(tx_id)
                length = int(fields[col_map["len"]])
                num_reads = float(fields[col_map["num_reads"]])
                entries.append(OarfishQuantEntry(transcript_id=tx_id, length=length, num_reads=num_reads))
            except ValueError as exc:
                raise ValueError(f"malformed oarfish .quant row at {quant_path}:{lineno}: {exc}") from exc

    if col_map is None:
        raise ValueError(f"empty oarfish .quant file at {quant_path}: missing required header columns tname, len, num_reads")

    return tuple(entries)


def _infer_spike_in_and_gene(
    tx_id: str,
    header_gene: str | None,
    catalog: str,
) -> tuple[str, bool]:
    upper_tx = tx_id.upper()
    upper_gene = header_gene.upper() if header_gene else ""
    upper_cat = catalog.upper()
    sirv_match = _SIRV_ISOFORM_RE.match(tx_id)
    sequin_iso_match = _SEQUIN_ISOFORM_RE.match(tx_id)
    dedicated_spike_catalog = any(tag in upper_cat for tag in _SPIKE_CAT_TAGS) and not any(
        ref in upper_cat for ref in _NON_SPIKE_CAT_TAGS
    )
    is_spike = (
        upper_tx.startswith(_SPIKE_CAT_TAGS)
        or upper_gene.startswith(_SPIKE_CAT_TAGS)
        or sequin_iso_match is not None
        or _SEQUIN_GENE_RE.match(tx_id) is not None
        or dedicated_spike_catalog
    )
    if header_gene:
        return header_gene, is_spike
    if sirv_match is not None:
        return sirv_match.group(1).upper(), True
    if sequin_iso_match is not None:
        return sequin_iso_match.group(1), True
    return tx_id, is_spike


def _parse_chrom_token(val: str, current_chrom: str, current_strand: Literal["+", "-"]) -> tuple[str, Literal["+", "-"]]:
    if ":" not in val:
        return val, current_strand
    c_parts = val.split(":")
    chrom = c_parts[1] if len(c_parts) >= 2 and c_parts[1] else current_chrom
    strand = _STRAND_MAP.get(c_parts[-1], current_strand)
    return chrom, strand


def _parse_fasta_header(
    header_line: str,
    tx_to_gene: Mapping[str, str] | None,
    catalog: str,
) -> tuple[str, str, str, Literal["+", "-"], bool]:
    body = header_line[1:].strip()
    if not body:
        raise ValueError("empty FASTA header")
    tokens = body.split()
    pipe_parts = tokens[0].split("|")
    tx_id = pipe_parts[0].strip()
    if not tx_id:
        raise ValueError(f"empty transcript_id in FASTA header: {header_line!r}")

    header_gene: str | None = pipe_parts[1].strip() if len(pipe_parts) >= 2 and pipe_parts[1].strip() else None
    chrom = "unknown"
    strand: Literal["+", "-"] = "+"
    for tok in tokens[1:]:
        match = _KV_TOKEN_RE.match(tok)
        if not match:
            continue
        key = match.group(1).lower()
        val = match.group(2).strip()
        if not val:
            continue
        if key in ("gene", "gene_id") and header_gene is None:
            header_gene = val
        elif key in ("chr", "chrom", "chromosome"):
            chrom, strand = _parse_chrom_token(val, chrom, strand)
        elif key == "strand" and val in _STRAND_MAP:
            strand = _STRAND_MAP[val]

    inferred_gene, is_spike = _infer_spike_in_and_gene(tx_id, header_gene, catalog)
    gene_id = tx_to_gene[tx_id] if (tx_to_gene is not None and tx_id in tx_to_gene) else inferred_gene
    return tx_id, gene_id, chrom, strand, is_spike


def parse_transcript_fasta_meta(
    fasta_path: str | Path,
    *,
    tx_to_gene: Mapping[str, str] | None = None,
    catalog: str = "reference",
) -> dict[str, TranscriptMeta]:
    """Extract per-transcript length, GC content, gene ID, and spike-in flag from a transcript FASTA (plain or `.gz`)."""
    fa_path = Path(fasta_path)
    meta_by_tx: dict[str, TranscriptMeta] = {}
    current_header: tuple[str, str, str, Literal["+", "-"], bool] | None = None
    seq_chunks: list[str] = []

    def _flush() -> None:
        if current_header is None:
            return
        tx_id, gene_id, chrom, strand, is_spike = current_header
        seq = "".join(seq_chunks).upper()
        if not seq:
            raise ValueError(f"FASTA record {tx_id!r} in {fa_path} has empty sequence")
        if tx_id in meta_by_tx:
            raise ValueError(f"duplicate transcript_id {tx_id!r} in FASTA {fa_path}")
        gc_count = seq.count("G") + seq.count("C")
        meta_by_tx[tx_id] = TranscriptMeta(
            transcript_id=tx_id,
            gene_id=gene_id,
            chrom=chrom,
            strand=strand,
            length=len(seq),
            gc_content=float(gc_count) / float(len(seq)),
            is_spike_in=is_spike,
            catalog=catalog,
        )

    with _open_text_maybe_gz(fa_path) as fh:
        for lineno, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                try:
                    current_header = _parse_fasta_header(line, tx_to_gene, catalog)
                except ValueError as exc:
                    raise ValueError(f"malformed FASTA header at {fa_path}:{lineno}: {exc}") from exc
                seq_chunks = []
            else:
                if current_header is None:
                    raise ValueError(f"malformed FASTA at {fa_path}:{lineno}: sequence before first header")
                seq_chunks.append("".join(line.split()))
        _flush()

    if not meta_by_tx:
        raise ValueError(f"empty transcript FASTA: {fa_path}")
    return meta_by_tx


def build_sample_gene_likelihoods_from_hits(
    hits: Sequence[SpearfishHit],
    tx_meta: Mapping[str, TranscriptMeta],
    sample_id: str,
    *,
    time: float = 0.0,
    replicate: int = 0,
    score_prob_denom: float = 3.0,
    min_reads_per_gene: int = 1,
) -> tuple[tuple[ReadLikelihoods, ...], dict[str, tuple[str, ...]]]:
    """Group `SpearfishHit` records by `gene_id` and emit canonical per-gene `ReadLikelihoods` + transcript order."""
    _require_nonempty_str(sample_id, "sample_id")
    time_val = _require_float(time, "time")
    rep_val = _require_int(replicate, "replicate")
    denom = _require_float(score_prob_denom, "score_prob_denom", min_value=0.0, min_exclusive=True)
    min_reads = _require_int(min_reads_per_gene, "min_reads_per_gene", min_value=1)

    txs_by_gene: dict[str, list[str]] = {}
    for tx_id, meta in tx_meta.items():
        txs_by_gene.setdefault(meta.gene_id, []).append(tx_id)
    sorted_txs_by_gene: dict[str, tuple[str, ...]] = {
        gene_id: tuple(sorted(tx_list)) for gene_id, tx_list in txs_by_gene.items()
    }

    hits_by_gene: dict[str, list[SpearfishHit]] = {}
    for hit in hits:
        meta = tx_meta.get(hit.transcript_id)
        if meta is None:
            continue
        hits_by_gene.setdefault(meta.gene_id, []).append(hit)

    records: list[ReadLikelihoods] = []
    gene_to_transcripts: dict[str, tuple[str, ...]] = {}
    for gene_id in sorted(hits_by_gene):
        tx_ids = sorted_txs_by_gene.get(gene_id, ())
        if not tx_ids:
            continue
        tx_to_idx = {tx_id: idx for idx, tx_id in enumerate(tx_ids)}
        kept_reads = spearfish_hits_to_kept_reads(
            hits_by_gene[gene_id],
            tx_to_idx,
            score_prob_denom=denom,
        )
        if len(kept_reads) < min_reads:
            continue
        rec, _ = build_calibrated_gene_likelihoods(
            kept_reads,
            tx_ids,
            gene_id=gene_id,
            sample_id=sample_id,
            time=time_val,
            replicate=rep_val,
        )
        if rec.n_reads < min_reads:
            continue
        records.append(rec)
        gene_to_transcripts[gene_id] = tx_ids

    return tuple(records), gene_to_transcripts


def _concat_arrays(parts: Sequence[np.ndarray], dtype: type[np.number]) -> np.ndarray:
    if not parts:
        return np.zeros(0, dtype=dtype)
    return np.concatenate([np.asarray(p, dtype=dtype) for p in parts])


def save_compact_likelihoods_npz(
    path: str | Path,
    records: Sequence[ReadLikelihoods],
    gene_to_transcripts: Mapping[str, Sequence[str]],
    *,
    metadata: Mapping[str, object] | None = None,
) -> str:
    """Persist per-sample `ReadLikelihoods` and transcript ordering into one compact compressed `.npz` archive."""
    if not records:
        raise ValueError("records must be non-empty")

    normalized_g2t: dict[str, list[str]] = {}
    for gene_id, tx_seq in gene_to_transcripts.items():
        _require_nonempty_str(gene_id, "gene_id")
        tx_list = [_require_nonempty_str(tx, f"transcript_id[{gene_id}]") for tx in tx_seq]
        if not tx_list:
            raise ValueError(f"gene {gene_id!r} must have at least one transcript")
        if len(set(tx_list)) != len(tx_list):
            raise ValueError(f"duplicate transcript IDs in gene_to_transcripts[{gene_id!r}]")
        normalized_g2t[gene_id] = tx_list

    seen_keys: set[tuple[str, str]] = set()
    record_entries: list[dict[str, object]] = []
    for rec in records:
        if rec.gene_id not in normalized_g2t:
            raise ValueError(f"gene {rec.gene_id!r} missing from gene_to_transcripts")
        expected_k = len(normalized_g2t[rec.gene_id])
        if rec.n_isoforms != expected_k:
            raise ValueError(
                f"gene {rec.gene_id!r} sample {rec.sample_id!r}: a has K={rec.n_isoforms}, "
                f"but gene_to_transcripts has K={expected_k}"
            )
        pair = (rec.gene_id, rec.sample_id)
        if pair in seen_keys:
            raise ValueError(f"duplicate (gene_id, sample_id) pair: {pair!r}")
        seen_keys.add(pair)
        record_entries.append(
            {
                "gene_id": rec.gene_id,
                "sample_id": rec.sample_id,
                "n_isoforms": int(rec.n_isoforms),
                "n_rows": int(rec.n_reads),
                "nnz": int(rec.a.nnz),
                "time": float(rec.time),
                "replicate": int(rec.replicate),
            }
        )

    meta_dict = dict(metadata) if metadata is not None else {}
    manifest = {
        "format": _COMPACT_NPZ_FORMAT,
        "records": record_entries,
        "gene_to_transcripts": normalized_g2t,
        "metadata": meta_dict,
    }
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    manifest_arr = np.frombuffer(manifest_bytes, dtype=np.uint8)

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=out_path.parent, prefix=f".{out_path.name}.", suffix=".tmp", delete=False
        ) as fh:
            tmp_path = Path(fh.name)
            np.savez_compressed(
                fh,
                manifest_utf8=manifest_arr,
                indptr=_concat_arrays([rec.a.indptr for rec in records], np.int64),
                indices=_concat_arrays([rec.a.indices for rec in records], np.int64),
                data=_concat_arrays([rec.a.data for rec in records], np.float64),
                n_rows=np.array([rec.n_reads for rec in records], dtype=np.int64),
                nnz=np.array([rec.a.nnz for rec in records], dtype=np.int64),
                time=np.array([rec.time for rec in records], dtype=np.float64),
                replicate=np.array([rec.replicate for rec in records], dtype=np.int64),
            )
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()
        raise
    return _compute_file_sha256(out_path)


def _parse_compact_npz_manifest(
    archive: np.lib.npyio.NpzFile,
    npz_path: Path,
) -> tuple[list[dict[str, object]], dict[str, tuple[str, ...]], dict[str, object]]:
    missing = [k for k in _COMPACT_NPZ_KEYS if k not in archive.files]
    if missing:
        raise ValueError(f"compact npz {npz_path} missing required arrays: {', '.join(missing)}")
    manifest = json.loads(archive["manifest_utf8"].tobytes().decode("utf-8"))
    if not isinstance(manifest, dict) or manifest.get("format") != _COMPACT_NPZ_FORMAT:
        raise ValueError(f"unsupported compact npz manifest format in {npz_path}")

    raw_g2t = manifest.get("gene_to_transcripts")
    raw_records = manifest.get("records")
    raw_meta = manifest.get("metadata", {})
    if not isinstance(raw_g2t, dict) or not isinstance(raw_records, list) or not isinstance(raw_meta, dict):
        raise ValueError(f"malformed manifest structure in {npz_path}")
    if not raw_records:
        raise ValueError(f"compact npz {npz_path} contains zero records")

    gene_to_transcripts: dict[str, tuple[str, ...]] = {
        _require_nonempty_str(g, "gene_id"): tuple(_require_nonempty_str(t, "transcript_id") for t in txs)
        for g, txs in raw_g2t.items()
    }
    return raw_records, gene_to_transcripts, dict(raw_meta)


def _decode_compact_npz_records(
    archive: np.lib.npyio.NpzFile,
    raw_records: Sequence[dict[str, object]],
    gene_to_transcripts: Mapping[str, tuple[str, ...]],
    npz_path: Path,
) -> tuple[ReadLikelihoods, ...]:
    indptr_all = np.asarray(archive["indptr"], dtype=np.int64)
    indices_all = np.asarray(archive["indices"], dtype=np.int64)
    data_all = np.asarray(archive["data"], dtype=np.float64)
    n_rows_arr = np.asarray(archive["n_rows"], dtype=np.int64)
    nnz_arr = np.asarray(archive["nnz"], dtype=np.int64)
    time_arr = np.asarray(archive["time"], dtype=np.float64)
    rep_arr = np.asarray(archive["replicate"], dtype=np.int64)

    n_rec = len(raw_records)
    if any(arr.shape != (n_rec,) for arr in (n_rows_arr, nnz_arr, time_arr, rep_arr)):
        raise ValueError(f"array length mismatch in compact npz {npz_path}")

    records: list[ReadLikelihoods] = []
    seen_keys: set[tuple[str, str]] = set()
    ptr_offset = 0
    nnz_offset = 0
    for idx, rec_meta in enumerate(raw_records):
        gene_id = _require_nonempty_str(rec_meta["gene_id"], "gene_id")
        sample_id = _require_nonempty_str(rec_meta["sample_id"], "sample_id")
        if gene_id not in gene_to_transcripts:
            raise ValueError(f"gene {gene_id!r} missing from gene_to_transcripts in {npz_path}")
        pair = (gene_id, sample_id)
        if pair in seen_keys:
            raise ValueError(f"duplicate (gene_id, sample_id) pair {pair!r} in {npz_path}")
        seen_keys.add(pair)

        n_rows = int(n_rows_arr[idx])
        nnz = int(nnz_arr[idx])
        n_isoforms = len(gene_to_transcripts[gene_id])
        if int(rec_meta["n_isoforms"]) != n_isoforms:
            raise ValueError(f"mismatched n_isoforms for gene {gene_id!r} in {npz_path}")
        if ptr_offset + n_rows + 1 > indptr_all.shape[0] or nnz_offset + nnz > data_all.shape[0]:
            raise ValueError(f"truncated CSR arrays in {npz_path}")

        mat = sparse.csr_array(
            (
                data_all[nnz_offset : nnz_offset + nnz],
                indices_all[nnz_offset : nnz_offset + nnz],
                indptr_all[ptr_offset : ptr_offset + n_rows + 1],
            ),
            shape=(n_rows, n_isoforms),
        )
        records.append(
            ReadLikelihoods(
                gene_id=gene_id,
                sample_id=sample_id,
                time=float(time_arr[idx]),
                replicate=int(rep_arr[idx]),
                a=mat,
            )
        )
        ptr_offset += n_rows + 1
        nnz_offset += nnz

    if ptr_offset != indptr_all.shape[0] or nnz_offset != data_all.shape[0] or nnz_offset != indices_all.shape[0]:
        raise ValueError(f"trailing CSR payload mismatch in {npz_path}")
    return tuple(records)


def load_compact_likelihoods_npz(
    path: str | Path,
) -> tuple[tuple[ReadLikelihoods, ...], dict[str, tuple[str, ...]], dict[str, object]]:
    """Load and validate a compact `.npz` archive written by `save_compact_likelihoods_npz`."""
    npz_path = Path(path)
    with np.load(npz_path, allow_pickle=False) as archive:
        raw_records, gene_to_transcripts, metadata = _parse_compact_npz_manifest(archive, npz_path)
        records = _decode_compact_npz_records(archive, raw_records, gene_to_transcripts, npz_path)
    return records, gene_to_transcripts, metadata


def _select_confident_singlet(
    counts: Mapping[str, int],
    *,
    min_umi: int,
    min_purity_ratio: float,
    kind: str,
) -> str | None:
    positive: list[tuple[str, int]] = []
    for feature_id, raw_count in counts.items():
        _require_nonempty_str(feature_id, f"{kind}_id")
        count = _require_int(raw_count, f"{kind}_umi[{feature_id}]", min_value=0)
        if count > 0:
            positive.append((feature_id, count))
    if not positive:
        return None
    positive.sort(key=lambda item: (-item[1], item[0]))
    top_id, top_count = positive[0]
    if top_count < min_umi:
        return None
    if len(positive) >= 2:
        second_count = positive[1][1]
        if float(top_count) / float(second_count) < min_purity_ratio:
            return None
    return top_id


def demux_crispore_barcodes(
    grna_umi_counts: Mapping[str, Mapping[str, int]],
    hto_umi_counts: Mapping[str, Mapping[str, int]],
    *,
    min_grna_umi: int = 3,
    min_hto_umi: int = 3,
    min_purity_ratio: float = 3.0,
) -> dict[str, tuple[str, str]]:
    """Assign confident singlet cell barcodes to `(perturbation_id, hto_tag)` pairs for `CRISPore-seq`."""
    min_grna = _require_int(min_grna_umi, "min_grna_umi", min_value=1)
    min_hto = _require_int(min_hto_umi, "min_hto_umi", min_value=1)
    purity = _require_float(min_purity_ratio, "min_purity_ratio", min_value=1.0, min_exclusive=True)

    assignments: dict[str, tuple[str, str]] = {}
    shared_barcodes = sorted(set(grna_umi_counts.keys()) & set(hto_umi_counts.keys()))
    for barcode in shared_barcodes:
        _require_nonempty_str(barcode, "cell_barcode")
        grna_call = _select_confident_singlet(
            grna_umi_counts[barcode], min_umi=min_grna, min_purity_ratio=purity, kind="grna"
        )
        if grna_call is None:
            continue
        hto_call = _select_confident_singlet(
            hto_umi_counts[barcode], min_umi=min_hto, min_purity_ratio=purity, kind="hto"
        )
        if hto_call is None:
            continue
        assignments[barcode] = (grna_call, hto_call)
    return assignments


def _sanitize_token(token: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", token).strip("_") or "run"


def _check_transfer_headroom(work_path: Path, needed_bytes: int, min_free_gib: float, label: str) -> None:
    status = check_disk_guard(work_path, min_free_gib=min_free_gib, raise_on_fail=True)
    headroom = status.free_bytes - int(math.ceil(min_free_gib * float(1024**3)))
    if needed_bytes > headroom:
        raise DiskGuardError(
            f"Disk guard blocked {label}: transfer size {needed_bytes} B exceeds headroom {max(headroom, 0)} B "
            f"(free={status.free_gib:.2f} GiB, min_free_gib={min_free_gib:.2f})"
        )


def _resolve_local_source_path(spec: RunIngestSpec, parsed: urllib.parse.ParseResult) -> Path:
    if parsed.scheme.lower() != "file":
        return Path(spec.source_url)
    if parsed.netloc and parsed.netloc.lower() != "localhost":
        return Path(urllib.parse.unquote(f"{parsed.netloc}{parsed.path}"))
    return Path(urllib.parse.unquote(parsed.path))


def _fetch_raw_reads(spec: RunIngestSpec, work_path: Path, *, min_free_gib: float) -> Path:
    parsed = urllib.parse.urlparse(spec.source_url)
    scheme = parsed.scheme.lower()
    safe_run = _sanitize_token(spec.run_id)
    if spec.expected_size_bytes is not None:
        _check_transfer_headroom(work_path, spec.expected_size_bytes, min_free_gib, spec.run_id)

    if scheme in ("", "file"):
        local_src = _resolve_local_source_path(spec, parsed)
        if not local_src.is_file():
            raise FileNotFoundError(f"local raw reads file not found for {spec.run_id!r}: {local_src}")
        resolved_src = local_src.resolve()
        if resolved_src.is_relative_to(work_path.resolve()):
            return resolved_src
        _check_transfer_headroom(work_path, resolved_src.stat().st_size, min_free_gib, spec.run_id)
        raw_path = work_path / f"{safe_run}_{local_src.name}"
        try:
            shutil.copy2(local_src, raw_path)
        except BaseException:
            if raw_path.exists():
                raw_path.unlink()
            raise
        return raw_path
    if scheme in ("http", "https", "ftp"):
        url_name = Path(urllib.parse.unquote(parsed.path)).name or "reads.fastq.gz"
        raw_path = work_path / f"{safe_run}_{url_name}"
        try:
            with urllib.request.urlopen(spec.source_url, timeout=120) as resp:
                content_len = resp.headers.get("Content-Length") if resp.headers is not None else None
                if content_len is not None and content_len.strip().isdigit():
                    _check_transfer_headroom(work_path, int(content_len.strip()), min_free_gib, spec.run_id)
                written = 0
                next_check = _DISK_RECHECK_INTERVAL_BYTES
                with raw_path.open("wb") as dst:
                    while True:
                        chunk = resp.read(_DOWNLOAD_CHUNK_BYTES)
                        if not chunk:
                            break
                        dst.write(chunk)
                        written += len(chunk)
                        if written >= next_check:
                            check_disk_guard(work_path, min_free_gib=min_free_gib, raise_on_fail=True)
                            next_check += _DISK_RECHECK_INTERVAL_BYTES
        except BaseException:
            if raw_path.exists():
                raw_path.unlink()
            raise
        return raw_path
    raise ValueError(f"unsupported source_url scheme {scheme!r} for run {spec.run_id!r}")


def _verify_fetched_raw(spec: RunIngestSpec, raw_path: Path) -> None:
    if spec.expected_size_bytes is not None:
        actual_size = raw_path.stat().st_size
        if actual_size != spec.expected_size_bytes:
            raise ValueError(
                f"downloaded size mismatch for {spec.run_id!r}: got {actual_size} bytes, "
                f"expected {spec.expected_size_bytes}"
            )
    if spec.expected_md5 is not None:
        actual_md5 = _compute_file_md5(raw_path)
        if actual_md5 != spec.expected_md5:
            raise ValueError(
                f"downloaded MD5 mismatch for {spec.run_id!r}: got {actual_md5}, expected {spec.expected_md5}"
            )


def _build_dry_run_receipt(
    spec: RunIngestSpec,
    compact_npz: Path,
    oarfish_quant: Path,
    *,
    do_oarfish: bool,
    free_gib: float,
) -> RunIngestReceipt:
    exists = compact_npz.is_file()
    status: IngestStatus = "skipped_existing" if exists else "completed"
    return RunIngestReceipt(
        run_id=spec.run_id,
        cohort_id=spec.cohort_id,
        sample_id=spec.sample_id,
        platform=spec.platform,
        status=status,
        n_genes=0,
        n_reads_mapped=0,
        raw_deleted=False,
        compact_npz_path=str(compact_npz),
        compact_npz_sha256=_compute_file_sha256(compact_npz) if exists else "",
        oarfish_quant_path=str(oarfish_quant) if (do_oarfish and oarfish_quant.is_file()) else "",
        free_gib_after=free_gib,
        notes="dry_run",
    )


def _build_skipped_existing_receipt(
    spec: RunIngestSpec,
    compact_npz: Path,
    oarfish_quant: Path,
    work_path: Path,
    min_free_gib: float,
) -> RunIngestReceipt:
    existing_records, _, _ = load_compact_likelihoods_npz(compact_npz)
    disk_after = check_disk_guard(work_path, min_free_gib=min_free_gib, raise_on_fail=False)
    return RunIngestReceipt(
        run_id=spec.run_id,
        cohort_id=spec.cohort_id,
        sample_id=spec.sample_id,
        platform=spec.platform,
        status="skipped_existing",
        n_genes=len(existing_records),
        n_reads_mapped=sum(r.n_reads for r in existing_records),
        raw_deleted=False,
        compact_npz_path=str(compact_npz),
        compact_npz_sha256=_compute_file_sha256(compact_npz),
        oarfish_quant_path=str(oarfish_quant) if oarfish_quant.is_file() else "",
        free_gib_after=disk_after.free_gib,
        notes="skipped_existing",
    )


def _run_mapper_subprocesses(
    spec: RunIngestSpec,
    *,
    idx_path: Path,
    raw_path: Path,
    tsv_path: Path,
    rad_path: Path,
    oarfish_prefix: Path,
    oarfish_quant: Path,
    n_threads: int,
    do_oarfish: bool,
) -> str:
    cli_preset = _PRESET_TO_SPEARFISH_CLI[spec.spearfish_preset]
    spearfish_bin = shutil.which("spearfish") or "spearfish"
    sf_cmd = [spearfish_bin, "map", "--preset", cli_preset, "-t", str(n_threads), str(idx_path), str(raw_path), "-o", str(tsv_path)]
    if do_oarfish:
        sf_cmd.extend(["--rad", str(rad_path)])
    subprocess.run(sf_cmd, check=True, capture_output=True, text=True, timeout=_SUBPROCESS_TIMEOUT_SECONDS)

    if not do_oarfish:
        return ""
    oarfish_bin = shutil.which("oarfish") or "oarfish"
    oar_cmd = [oarfish_bin, "-a", str(rad_path), "-o", str(oarfish_prefix), "-j", str(max(n_threads, 2))]
    subprocess.run(oar_cmd, check=True, capture_output=True, text=True, timeout=_SUBPROCESS_TIMEOUT_SECONDS)
    return str(oarfish_quant)


def run_sequential_fetch_map_delete(
    spec: RunIngestSpec,
    *,
    work_dir: str | Path,
    index_path: str | Path,
    tx_meta: Mapping[str, TranscriptMeta],
    out_dir: str | Path,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    threads: int = 4,
    run_oarfish: bool = False,
    dry_run: bool = False,
) -> RunIngestReceipt:
    """Execute one strictly sequential `check_disk_guard -> fetch -> spearfish/oarfish -> compact .npz -> delete raw` run."""
    if not isinstance(spec, RunIngestSpec):
        raise ValueError(f"spec must be a RunIngestSpec, got {type(spec).__name__}")
    n_threads = _require_int(threads, "threads", min_value=1)
    do_oarfish = _require_bool(run_oarfish, "run_oarfish")
    is_dry_run = _require_bool(dry_run, "dry_run")

    work_path = Path(work_dir)
    out_path = Path(out_dir)
    idx_path = Path(index_path)

    disk_before = check_disk_guard(work_path, min_free_gib=min_free_gib, raise_on_fail=True)

    safe_run = _sanitize_token(spec.run_id)
    compact_npz = out_path / f"{safe_run}.a_srk.npz"
    oarfish_prefix = out_path / f"{safe_run}.oarfish"
    oarfish_quant = Path(f"{oarfish_prefix}.quant")

    if is_dry_run:
        return _build_dry_run_receipt(
            spec, compact_npz, oarfish_quant, do_oarfish=do_oarfish, free_gib=disk_before.free_gib
        )
    if compact_npz.is_file():
        return _build_skipped_existing_receipt(spec, compact_npz, oarfish_quant, work_path, min_free_gib)
    if not tx_meta:
        raise ValueError("tx_meta must be non-empty when dry_run=False")
    if not idx_path.is_file():
        raise FileNotFoundError(f"spearfish index not found: {idx_path}")

    work_path.mkdir(parents=True, exist_ok=True)
    out_path.mkdir(parents=True, exist_ok=True)

    raw_path: Path | None = None
    tsv_path = work_path / f"{safe_run}.spearfish.tsv"
    rad_path = work_path / f"{safe_run}.spearfish.rad"
    raw_deleted = False
    oarfish_quant_str = ""
    records: tuple[ReadLikelihoods, ...] = ()
    compact_sha = ""
    notes = "no_mapped_reads_in_tx_meta"

    try:
        raw_path = _fetch_raw_reads(spec, work_path, min_free_gib=min_free_gib)
        _verify_fetched_raw(spec, raw_path)
        oarfish_quant_str = _run_mapper_subprocesses(
            spec,
            idx_path=idx_path,
            raw_path=raw_path,
            tsv_path=tsv_path,
            rad_path=rad_path,
            oarfish_prefix=oarfish_prefix,
            oarfish_quant=oarfish_quant,
            n_threads=n_threads,
            do_oarfish=do_oarfish,
        )
        hits = parse_spearfish_v03_tsv(tsv_path)
        records, gene_to_tx = build_sample_gene_likelihoods_from_hits(hits, tx_meta, spec.sample_id)
        if records:
            compact_sha = save_compact_likelihoods_npz(
                compact_npz,
                records,
                gene_to_tx,
                metadata={
                    "run_id": spec.run_id,
                    "cohort_id": spec.cohort_id,
                    "sample_id": spec.sample_id,
                    "platform": spec.platform,
                    "spearfish_preset": spec.spearfish_preset,
                    "source_url": spec.source_url,
                },
            )
            notes = "mapped_and_saved"
    finally:
        if spec.delete_raw_after_map and raw_path is not None and raw_path.exists():
            raw_path.unlink()
            raw_deleted = True
        for temp_file in (tsv_path, rad_path, Path(f"{tsv_path}.meta.json")):
            if temp_file.exists():
                temp_file.unlink()

    disk_after = check_disk_guard(work_path, min_free_gib=min_free_gib, raise_on_fail=False)
    final_status: IngestStatus = "completed" if compact_sha else "failed"
    return RunIngestReceipt(
        run_id=spec.run_id,
        cohort_id=spec.cohort_id,
        sample_id=spec.sample_id,
        platform=spec.platform,
        status=final_status,
        n_genes=len(records),
        n_reads_mapped=sum(r.n_reads for r in records),
        raw_deleted=raw_deleted,
        compact_npz_path=str(compact_npz) if compact_sha else "",
        compact_npz_sha256=compact_sha,
        oarfish_quant_path=oarfish_quant_str,
        free_gib_after=disk_after.free_gib,
        notes=notes,
    )
