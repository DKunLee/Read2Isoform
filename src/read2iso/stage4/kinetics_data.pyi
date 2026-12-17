"""Public interface stub for `read2iso.stage4.kinetics_data` (`M16-T1`, `D037`/`D038`/`D045`/`D048`).

Provides `D037`-enforced ingestion, GENCODE v44 biophysical/EJC-PTC feature extraction,
`Chronos` 5'/3'-UTR sequence loading, `NanoNASC-seq` multi-pulse + FUCCI + pairwise isoform
contrast ingestion, orthogonal `GSE268768` K562 ActD loading (`D048` provenance fix), and
atomic SHA-256 JSON+NPZ bundle serialization.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

STAGE4_BUNDLE_SCHEMA_VERSION: int
D037_CONFIRMATION_CHROMS: frozenset[str]
VAL_CHROM_SPLIT: frozenset[str]
NANONASC_CONDITION_NAMES: tuple[str, ...]
NANONASC_PULSE_HOURS: Mapping[str, float]
CHRONOS_TRIA_SEQ_LEN: int
CHRONOS_PENTA_SEQ_LEN: int
GSE268768_PROVENANCE_LABEL: Literal["k562_actd_orthogonal"]
NMD_EXOSOME_RBPS: frozenset[str]
CORE_NMD_RBPS: frozenset[str]
CORE_EXOSOME_DECAY_RBPS: frozenset[str]

PairKind = Literal["mRNA_RI", "mRNA_mRNA"]


@dataclass(frozen=True)
class Stage4RawPaths:
    """Filesystem locations of verified primary `Stage 4-A` raw datasets and references."""

    nanonasc_rna_params_zip: Path
    nanonasc_pairwise_zip: Path
    gse268768_k562_actd_tsv_gz: Path
    chronos_tria_decay_csv: Path
    chronos_tria_dpcr_csv: Path
    chronos_penta_counts_csv: Path
    gencode_gtf_gz: Path
    gencode_transcripts_fa_gz: Path
    m2_shortlist_tsv: Path


@dataclass(frozen=True)
class GencodeTranscriptStructure:
    """Exon/CDS/UTR/EJC-PTC structural annotations for one GENCODE v44 transcript."""

    transcript_id: str
    chrom: str
    strand: str
    transcript_type: str
    n_exons: int
    tx_len: int
    intron_len: int
    is_coding: bool
    cds_len: int
    utr5_len: int
    utr3_len: int
    dist_stop_to_last_ejc: int
    n_down_ejc: int
    is_ptc_nmd: bool


@dataclass(frozen=True)
class NanoNascTranscriptRecord:
    """One `D037`-clean `NanoNASC-seq` transcript with multi-pulse/FUCCI kinetics and ActD check."""

    transcript_id: str
    gene_id: str
    chrom: str
    length: float
    is_canonical: bool
    is_val_chrom: bool
    is_ptc_nmd: bool
    actd_delta: float | None
    actd_r2: float | None
    utr3_seq: str


@dataclass(frozen=True)
class NanoNascIsoformPairRecord:
    """One `D037`-clean within-gene isoform-pair kinetic contrast from `Pairwise_RNA_Parameters.zip`."""

    gene_id: str
    gene_name: str
    chrom: str
    pair_kind: PairKind
    condition: str
    transcript_id_1: str
    transcript_id_2: str
    transcript_type_1: str
    transcript_type_2: str
    total_1: float
    total_2: float
    ntr_1: float
    ntr_2: float
    halflife_1: float | None
    halflife_2: float | None
    ntr_diff: float
    pvalue: float
    fdr: float | None


@dataclass(frozen=True)
class ChronosUtrRecord:
    """One `Chronos` 3'-UTR (`Tria`, 240 nt) or 5'-UTR (`Penta`, 50 nt) record."""

    sequence: str
    hepg2_target: float
    mean_47ctx_target: float
    is_val: bool
    dpcr_timecourse_hepg2: tuple[float, ...] | None = ...


@dataclass(frozen=True)
class NanoNascDataset:
    """Structured arrays + metadata for `D037`-clean `NanoNASC-seq` multi-pulse, FUCCI, ActD, and pairs."""

    records: tuple[NanoNascTranscriptRecord, ...]
    condition_names: tuple[str, ...]
    x_seq: np.ndarray
    delta: np.ndarray
    synth: np.ndarray
    ntr: np.ndarray
    total: np.ndarray
    new: np.ndarray
    tpm: np.ndarray
    actd_delta: np.ndarray
    actd_r2: np.ndarray
    is_val_chrom: np.ndarray
    is_ptc_nmd: np.ndarray
    pairwise_contrasts: tuple[NanoNascIsoformPairRecord, ...]
    d037_excluded_count: int
    gse268768_provenance: Literal["k562_actd_orthogonal"]


@dataclass(frozen=True)
class ChronosDataset:
    """Structured `Chronos` `Tria` (3'-UTR) + `Penta` (5'-UTR) sequence & k-mer dataset."""

    tria_sequences: tuple[str, ...]
    tria_x_kmer: np.ndarray
    tria_y_hepg2: np.ndarray
    tria_y_mean: np.ndarray
    tria_is_val: np.ndarray
    tria_context_names: tuple[str, ...]
    tria_dpcr_times_hours: tuple[float, ...]
    tria_dpcr_hepg2_counts: np.ndarray
    penta_sequences: tuple[str, ...]
    penta_x_kmer: np.ndarray
    penta_y_hepg2: np.ndarray
    penta_y_mean: np.ndarray
    penta_is_val: np.ndarray


@dataclass(frozen=True)
class Stage4KineticsBundle:
    """Atomic, `D037`-verified `Stage 4-A` kinetics bundle persisted for reproducible training & audit."""

    schema_version: int
    nanonasc: NanoNascDataset
    chronos: ChronosDataset
    tid_to_log_delta: Mapping[str, float]
    tid_to_log_synth: Mapping[str, float]
    d037_reporting_genes_count: int
    confirmation_locked_touched: bool
    bundle_sha256: str


def load_d037_reporting_genes(m2_shortlist_tsv: str | Path) -> frozenset[str]:
    """Load the 20 locked `D037` reporting genes (versioned & unversioned IDs) from `m2-shortlist.tsv`."""
    ...


def extract_kmer_motif_features(seq: str) -> np.ndarray:
    """Extract deterministic 92-dim k-mer (1/2/3-mer) and RNA stability motif features for a DNA/RNA sequence."""
    ...


def parse_gencode_transcript_structures(
    gtf_gz_path: str | Path,
    target_transcript_ids: frozenset[str],
) -> dict[str, GencodeTranscriptStructure]:
    """Parse exon/CDS/UTR lengths and `50 nt` EJC-PTC distance for target unversioned ENST IDs."""
    ...


def load_gse268768_k562_actd(
    tsv_gz_path: str | Path,
    *,
    d037_reporting_genes: frozenset[str],
) -> tuple[dict[str, float], dict[str, float], int]:
    """Load `D037`-clean `GSE268768` K562 ActD decay rates (`ln(2)/T`) and `R^2` scores.

    Returns `(tid_to_delta, tid_to_r2, d037_excluded_count)`.
    """
    ...


def load_nanonasc_pairwise_contrasts(
    pairwise_zip_path: str | Path,
    *,
    d037_reporting_genes: frozenset[str],
    condition: str = ...,
    min_total: float = ...,
) -> tuple[tuple[NanoNascIsoformPairRecord, ...], int]:
    """Load `D037`-clean within-gene `mRNA_RI` & `mRNA_mRNA` kinetic contrasts from `Pairwise_RNA_Parameters.zip`."""
    ...


def load_nanonasc_transcripts(
    raw_paths: Stage4RawPaths,
    *,
    d037_reporting_genes: frozenset[str],
    min_total_reads: float = ...,
) -> NanoNascDataset:
    """Load `D037`-clean `NanoNASC-seq` multi-pulse + FUCCI + ActD + GENCODE v44 features + pairwise contrasts."""
    ...


def load_chronos_tria_3utr(
    decay_csv_path: str | Path,
    dpcr_csv_path: str | Path | None = None,
    *,
    max_sequences: int = ...,
    min_valid_contexts: int = ...,
    val_fraction: float = ...,
    seed: int = ...,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], tuple[float, ...], np.ndarray]:
    """Load `Chronos` `Tria-47x28K` 240-nt 3'-UTR decay rates (`HepG2_C3A` + 47-context mean) & `0-24h` dPCR counts."""
    ...


def load_chronos_penta_5utr(
    counts_csv_path: str | Path,
    *,
    max_sequences: int = ...,
    min_t0_count: float = ...,
    min_valid_contexts: int = ...,
    val_fraction: float = ...,
    seed: int = ...,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load `Chronos` `Penta-47x27K` 50-nt 5'-UTR retention/expression targets (`HepG2_C3A` + 47-context mean)."""
    ...


def build_stage4_kinetics_bundle(
    raw_paths: Stage4RawPaths,
    *,
    max_tria_sequences: int = ...,
    max_penta_sequences: int = ...,
    min_total_reads: float = ...,
    seed: int = ...,
) -> Stage4KineticsBundle:
    """Build a complete, `D037`-verified `Stage4KineticsBundle` from primary raw files."""
    ...


def save_stage4_kinetics_bundle(
    bundle: Stage4KineticsBundle,
    output_json_path: str | Path,
) -> tuple[Path, Path]:
    """Atomically save `Stage4KineticsBundle` metadata JSON + companion compressed NPZ arrays."""
    ...


def load_stage4_kinetics_bundle(bundle_json_path: str | Path) -> Stage4KineticsBundle:
    """Load and SHA-256-verify a persisted `Stage4KineticsBundle`."""
    ...
