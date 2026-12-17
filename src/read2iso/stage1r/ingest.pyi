"""Public interface stub for `read2iso.stage1r.ingest` (`M12-T1`, `D038`).

Provides real `spearfish v0.3.2` 15-column TSV (`qscore` + `flags`) and PAF adapters,
`oarfish v0.13.0` `.quant` parsing, hard `>= 60 GiB` disk-space guarding, compact
per-sample `a_srk` `.npz` serialization, `CRISPore-seq` gRNA/HTO barcode demultiplexing,
and strictly sequential fetch-map-delete execution.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.observation_v2 import PlatformType, SpearfishHit

DEFAULT_MIN_FREE_GIB: float
DEFAULT_EXCLUDE_FLAGS: frozenset[str]

SpearfishPreset = Literal["ont", "drna", "hifi", "ont-cdna", "ont-drna"]
ScoreColumnChoice = Literal["auto", "qscore", "score"]
IngestStatus = Literal["completed", "skipped_existing", "failed", "blocked_disk_guard"]

class DiskGuardError(RuntimeError):
    """Raised when available filesystem free space falls below the configured `min_free_gib` threshold."""

@dataclass(frozen=True)
class DiskGuardStatus:
    """Snapshot of available filesystem capacity evaluated against `min_free_gib`."""

    path: Path
    free_bytes: int
    total_bytes: int
    free_gib: float
    min_free_gib: float
    ok: bool

@dataclass(frozen=True)
class SpearfishV03Record:
    """One raw alignment row from real `spearfish v0.3.x` 14- or 15-column TSV output.

    Exact `spearfish v0.3.2` TSV column order:
        `read`, `read_len`, `strand`, `rank`, `transcript`, `score`, `qstart`, `qend`,
        `tstart`, `tend`, `anchors`, `anchored`, `max_disc`, `flags`, [`qscore`].

    Attributes:
        read_name: Query read identifier (`read`).
        read_length: Full query read length (`read_len > 0`).
        strand: Alignment orientation (`"+"` or `"-"`).
        rank: 0-based hit rank per read (`rank >= 0`).
        transcript_id: Target transcript identifier (`transcript`).
        score: Primary alignment/mapping score (`score`).
        qstart: 0-based inclusive query alignment start (`>= 0`).
        qend: 0-based exclusive query alignment end (`> qstart`).
        tstart: 0-based inclusive target alignment start (`>= 0`).
        tend: 0-based exclusive target alignment end (`> tstart`).
        anchors: Number of seed anchors (`>= 0`).
        anchored: Number of anchored bases (`>= 0`).
        max_disc: Maximum anchor discrepancy (`>= 0`).
        flags: Parsed comma-separated flag tokens (e.g., `("rescued",)` or `()` when `"."`/`""`/`"none"`).
        qscore: Optional quantification score (`qscore`, column 15 in `spearfish >= 0.3.0`).
    """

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
    flags: tuple[str, ...] = ...
    qscore: float | None = ...

@dataclass(frozen=True)
class OarfishQuantEntry:
    """One transcript abundance row parsed from `oarfish v0.13.0` `.quant` TSV."""

    transcript_id: str
    length: int
    num_reads: float

@dataclass(frozen=True)
class TranscriptMeta:
    """Reference transcript metadata extracted from FASTA/GTF catalogs (GENCODE, SIRV, Sequins, ERCC, Xu 2026)."""

    transcript_id: str
    gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    length: int
    gc_content: float
    is_spike_in: bool = ...
    catalog: str = ...

@dataclass(frozen=True)
class RunIngestSpec:
    """Declarative specification for one sequential fetch-map-delete sequencing run."""

    run_id: str
    cohort_id: str
    sample_id: str
    platform: PlatformType
    source_url: str
    expected_size_bytes: int | None = ...
    expected_md5: str | None = ...
    spearfish_preset: SpearfishPreset = ...
    delete_raw_after_map: bool = ...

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
    oarfish_quant_path: str = ...
    free_gib_after: float = ...
    notes: str = ...

def check_disk_guard(
    path: str | Path,
    *,
    min_free_gib: float = ...,
    raise_on_fail: bool = ...,
) -> DiskGuardStatus:
    """Check free space on the filesystem containing `path` against `min_free_gib`.

    Raises:
        ValueError: `min_free_gib <= 0` or non-finite.
        DiskGuardError: `raise_on_fail` is `True` and `free_gib < min_free_gib`.
    """
    ...

def parse_spearfish_v03_tsv_records(path: str | Path) -> tuple[SpearfishV03Record, ...]:
    """Stream-parse `spearfish v0.3.x` 14- or 15-column TSV (headered or headerless, plain or `.gz`).

    Supports header-driven resolution of `read`, `read_len`, `strand`, `rank`, `transcript`,
    `score`, `qstart`, `qend`, `tstart`, `tend`, `anchors`, `anchored`, `max_disc`, `flags`,
    and optional `qscore`, as well as positional 14/15-column fallback.

    Raises:
        ValueError: Malformed row, missing required columns, invalid coordinates, or non-finite score.
    """
    ...

def parse_spearfish_v03_tsv(
    path: str | Path,
    *,
    score_column: ScoreColumnChoice = ...,
    exclude_flags: frozenset[str] = ...,
) -> tuple[SpearfishHit, ...]:
    """Parse `spearfish v0.3.x` TSV into canonical `M11` `SpearfishHit` records with per-read `delta_score <= 0.0`.

    Behavior:
        - Filters out records whose `flags` intersect `exclude_flags` (default `{"low_score", "low_coverage"}`).
        - Selects `qscore` when `score_column == "auto"` and `qscore` is present, else `score`;
          raises `ValueError` if `score_column == "qscore"` and `qscore` is absent.
        - Computes `delta_score = selected_score - max_selected_score_for_read <= 0.0` per read.
    """
    ...

def parse_spearfish_v03_paf(
    path: str | Path,
    *,
    score_column: ScoreColumnChoice = ...,
    exclude_flags: frozenset[str] = ...,
) -> tuple[SpearfishHit, ...]:
    """Parse `spearfish v0.3.x` PAF (plain or `.gz`), resolving `qs:f:`/`sc:f:`/`AS:i:` and `fl:Z:` tags into `SpearfishHit`."""
    ...

def parse_oarfish_quant(path: str | Path) -> tuple[OarfishQuantEntry, ...]:
    """Parse `oarfish v0.13.0` `.quant` TSV (`tname`, `len`, `num_reads`) into validated `OarfishQuantEntry` records.

    Raises:
        ValueError: Missing required columns, duplicate transcript IDs, non-positive length, or negative/non-finite counts.
    """
    ...

def parse_transcript_fasta_meta(
    fasta_path: str | Path,
    *,
    tx_to_gene: Mapping[str, str] | None = None,
    catalog: str = ...,
) -> dict[str, TranscriptMeta]:
    """Extract per-transcript length, GC content, gene ID, and spike-in flag from a transcript FASTA (plain or `.gz`).

    Supports GENCODE pipe-delimited headers (`ENST...|ENSG...|...`), SIRV/ERCC/Sequin spike-in IDs,
    and explicit `tx_to_gene` overrides.
    """
    ...

def build_sample_gene_likelihoods_from_hits(
    hits: Sequence[SpearfishHit],
    tx_meta: Mapping[str, TranscriptMeta],
    sample_id: str,
    *,
    time: float = ...,
    replicate: int = ...,
    score_prob_denom: float = ...,
    min_reads_per_gene: int = ...,
) -> tuple[tuple[ReadLikelihoods, ...], dict[str, tuple[str, ...]]]:
    """Group `SpearfishHit` records by `gene_id` and emit canonical per-gene `ReadLikelihoods` + transcript order.

    Returns:
        `(records, gene_to_transcripts)` sorted deterministically by `gene_id`, keeping only genes
        with `>= min_reads_per_gene` mapped reads and `>= 1` transcripts.
    """
    ...

def save_compact_likelihoods_npz(
    path: str | Path,
    records: Sequence[ReadLikelihoods],
    gene_to_transcripts: Mapping[str, Sequence[str]],
    *,
    metadata: Mapping[str, object] | None = None,
) -> str:
    """Persist per-sample `ReadLikelihoods` and transcript ordering into one compact compressed `.npz` archive.

    Returns:
        SHA-256 hex digest of the written `.npz` file.

    Raises:
        ValueError: Empty `records`, duplicate `(gene_id, sample_id)`, or mismatched `gene_to_transcripts` column count.
    """
    ...

def load_compact_likelihoods_npz(
    path: str | Path,
) -> tuple[tuple[ReadLikelihoods, ...], dict[str, tuple[str, ...]], dict[str, object]]:
    """Load and validate a compact `.npz` archive written by `save_compact_likelihoods_npz`."""
    ...

def demux_crispore_barcodes(
    grna_umi_counts: Mapping[str, Mapping[str, int]],
    hto_umi_counts: Mapping[str, Mapping[str, int]],
    *,
    min_grna_umi: int = ...,
    min_hto_umi: int = ...,
    min_purity_ratio: float = ...,
) -> dict[str, tuple[str, str]]:
    """Assign confident singlet cell barcodes to `(perturbation_id, hto_tag)` pairs for `CRISPore-seq`.

    Drops barcodes failing minimum UMI count or dominant-to-second-best purity ratio (`>= min_purity_ratio`)
    so ambiguous/doublet cells never contaminate perturbation groups.
    """
    ...

def run_sequential_fetch_map_delete(
    spec: RunIngestSpec,
    *,
    work_dir: str | Path,
    index_path: str | Path,
    tx_meta: Mapping[str, TranscriptMeta],
    out_dir: str | Path,
    min_free_gib: float = ...,
    threads: int = ...,
    run_oarfish: bool = ...,
    dry_run: bool = ...,
) -> RunIngestReceipt:
    """Execute one strictly sequential `check_disk_guard -> fetch -> spearfish/oarfish -> compact .npz -> delete raw` run.

    Guarantees:
        - Enforces `check_disk_guard(work_dir, min_free_gib=min_free_gib)` before any download.
        - When `dry_run=True`, validates disk guard and spec without network transfer or subprocess execution.
        - When `spec.delete_raw_after_map=True`, deletes the fetched raw FASTQ in a `finally` block
          even if mapping fails so disk headroom is preserved.
    """
    ...
