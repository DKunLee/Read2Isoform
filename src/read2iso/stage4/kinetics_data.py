"""Data ingestion, `D037` isolation, GENCODE v44 EJC-PTC features, and atomic bundle I/O (`M16-T1`).

Implements `read2iso.stage4.kinetics_data` matching `kinetics_data.pyi` (`D037`/`D038`/`D045`/`D048`):
  - Hard `D037` confirmation lock excluding `chr8`, `chr9`, `chr18` and the 20 `M02` reporting genes
    across `NanoNASC-seq`, `Pairwise_RNA_Parameters.zip`, and orthogonal `GSE268768` K562 ActD.
  - GENCODE v44 exon/CDS/UTR and `50 nt` EJC-PTC structural annotation parsing + 120-dim sequence
    features (92-dim 3'-UTR k-mer/motif + 28-dim structural/GC/GC3/uORF/PTC features).
  - `Chronos` `Tria-47x28K` (240-nt 3'-UTR decay rates + `0-24h` `HepG2_C3A` dPCR timecourse) and
    `Penta-47x27K` (50-nt 5'-UTR retention/expression) deterministic loaders.
  - Orthogonal `GSE268768` K562 Actinomycin D decay-rate loader labeled `k562_actd_orthogonal` (`D048`).
  - Atomic SHA-256-verified JSON + compressed NPZ bundle persistence (`save`/`load`).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import tempfile
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TextIO

import numpy as np

STAGE4_BUNDLE_SCHEMA_VERSION: int = 1
D037_CONFIRMATION_CHROMS: frozenset[str] = frozenset({"chr8", "chr9", "chr18"})
VAL_CHROM_SPLIT: frozenset[str] = frozenset({"chr1", "chr2", "chr3"})
NANONASC_CONDITION_NAMES: tuple[str, ...] = (
    "pulse_30m", "pulse_1h", "pulse_2h", "pulse_3h",
    "fucci_g1", "fucci_s1", "fucci_s2", "fucci_g2m",
)
NANONASC_PULSE_HOURS: Mapping[str, float] = MappingProxyType(
    {
        "pulse_30m": 0.5, "pulse_1h": 1.0, "pulse_2h": 2.0, "pulse_3h": 3.0,
        "fucci_g1": 3.0, "fucci_s1": 3.0, "fucci_s2": 3.0, "fucci_g2m": 3.0,
    }
)
CHRONOS_TRIA_SEQ_LEN: int = 240
CHRONOS_PENTA_SEQ_LEN: int = 50
GSE268768_PROVENANCE_LABEL: Literal["k562_actd_orthogonal"] = "k562_actd_orthogonal"
CORE_NMD_RBPS: frozenset[str] = frozenset(
    {"UPF1", "UPF2", "EIF4A3", "MAGOH", "NCBP1", "NCBP2", "SMG5", "SMG7", "SMG8", "SMG9", "RBM8A"}
)
CORE_EXOSOME_DECAY_RBPS: frozenset[str] = frozenset(
    {
        "EXOSC2", "EXOSC5", "EXOSC9", "EXOSC10", "SKIV2L2", "XRN1", "XRN2",
        "CNOT2", "CNOT7", "CNOT8", "CNOT10", "DCP1A", "DCP2", "PAN2",
        "PARN", "PABPN1", "PAPOLA", "DDX6", "DCPS",
    }
)
NMD_EXOSOME_RBPS: frozenset[str] = CORE_NMD_RBPS | CORE_EXOSOME_DECAY_RBPS | frozenset({"STAU1", "STAU2"})

PairKind = Literal["mRNA_RI", "mRNA_mRNA"]

_NANONASC_ZIP_ENTRIES: Mapping[str, str] = MappingProxyType(
    {
        "pulse_30m": "RNA Parameters/K562.s4U_50uM_30min.transcript_based.annotated.csv",
        "pulse_1h": "RNA Parameters/K562.s4U_50uM_1h.transcript_based.annotated.csv",
        "pulse_2h": "RNA Parameters/K562.s4U_50uM_2h.transcript_based.annotated.csv",
        "pulse_3h": "RNA Parameters/K562.s4U_50uM_3h.transcript_based.annotated.csv",
        "fucci_g1": "RNA Parameters/K562_FUCCI_G1.s4U_50uM_3h.transcript_based.annotated.csv",
        "fucci_s1": "RNA Parameters/K562_FUCCI_S1.s4U_50uM_3h.transcript_based.annotated.csv",
        "fucci_s2": "RNA Parameters/K562_FUCCI_S2.s4U_50uM_3h.transcript_based.annotated.csv",
        "fucci_g2m": "RNA Parameters/K562_FUCCI_G2M.s4U_50uM_3h.transcript_based.annotated.csv",
    }
)
_TRIA_DPCR_TIMES_HOURS: tuple[float, ...] = (0.0, 2.0, 4.0, 6.0, 12.0, 24.0)
_TRIA_DPCR_HEPG2_COLS: tuple[str, ...] = (
    "HepG2_C3A__0h", "HepG2_C3A__2h", "HepG2_C3A__4h",
    "HepG2_C3A__6h", "HepG2_C3A__12h", "HepG2_C3A__24h",
)
_EJC_PTC_THRESHOLD_NT: int = 50
_KMER_FEATURE_DIM: int = 92
_STRUCTURAL_FEATURE_DIM: int = 28
_TOTAL_SEQ_FEATURE_DIM: int = _KMER_FEATURE_DIM + _STRUCTURAL_FEATURE_DIM

_BASE_LUT = np.full(256, -1, dtype=np.int16)
for _ch, _idx in (("A", 0), ("a", 0), ("C", 1), ("c", 1), ("G", 2), ("g", 2), ("T", 3), ("t", 3), ("U", 3), ("u", 3)):
    _BASE_LUT[ord(_ch)] = _idx

_RE_ARE = re.compile(r"(?=ATTTA)")
_RE_DRACH = re.compile(r"(?=[AGT][AG]AC[ACT])")
_RE_PUM = re.compile(r"(?=TGTA[ACGT]ATA)")
_RE_PAS = re.compile(r"(?=AATAAA|ATTAAA)")
_RE_UORF_ATG = re.compile(r"(?=ATG)")
_RE_KOZAK_ATG = re.compile(r"(?=[AG][ACGT]{2}ATGG)")
_RE_GTF_TX_ID = re.compile(r'transcript_id(?:\s+"([^"]+)"|=([^;\s]+))')
_RE_GTF_TX_TYPE = re.compile(r'(?:transcript_type|transcript_biotype)(?:\s+"([^"]+)"|=([^;\s]+))')

__all__ = [
    "CHRONOS_PENTA_SEQ_LEN", "CHRONOS_TRIA_SEQ_LEN", "CORE_EXOSOME_DECAY_RBPS", "CORE_NMD_RBPS",
    "D037_CONFIRMATION_CHROMS", "GSE268768_PROVENANCE_LABEL", "NANONASC_CONDITION_NAMES",
    "NANONASC_PULSE_HOURS", "NMD_EXOSOME_RBPS", "STAGE4_BUNDLE_SCHEMA_VERSION", "VAL_CHROM_SPLIT",
    "ChronosDataset", "ChronosUtrRecord", "GencodeTranscriptStructure", "NanoNascDataset",
    "NanoNascIsoformPairRecord", "NanoNascTranscriptRecord", "PairKind", "Stage4KineticsBundle",
    "Stage4RawPaths", "build_stage4_kinetics_bundle", "extract_kmer_motif_features",
    "load_chronos_penta_5utr", "load_chronos_tria_3utr", "load_d037_reporting_genes",
    "load_gse268768_k562_actd", "load_nanonasc_pairwise_contrasts", "load_nanonasc_transcripts",
    "load_stage4_kinetics_bundle", "parse_gencode_transcript_structures", "save_stage4_kinetics_bundle",
]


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

    def __post_init__(self) -> None:
        for field_name in self.__dataclass_fields__:
            val = getattr(self, field_name)
            if not isinstance(val, Path):
                object.__setattr__(self, field_name, Path(val))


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
    dpcr_timecourse_hepg2: tuple[float, ...] | None = None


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


def _strip_ensembl_version(identifier: str) -> str:
    cleaned = identifier.strip()
    return cleaned.split(".", 1)[0] if "." in cleaned else cleaned


def _is_d037_locked(chrom: str, gene_id: str, d037_reporting_genes: frozenset[str]) -> bool:
    c = chrom.strip()
    norm_chrom = f"chr{c}" if (c and not c.startswith("chr") and f"chr{c}" in D037_CONFIRMATION_CHROMS) else c
    if norm_chrom in D037_CONFIRMATION_CHROMS:
        return True
    gid = gene_id.strip()
    if not gid:
        return False
    return gid in d037_reporting_genes or _strip_ensembl_version(gid) in d037_reporting_genes


def _parse_optional_finite_float(raw: str | None) -> float | None:
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    try:
        val = float(s)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def _parse_bool_flag(raw: str | None) -> bool:
    return raw is not None and raw.strip().lower() in {"true", "1", "yes", "t"}


def _open_text(path: Path) -> TextIO:
    is_gz = path.suffix.lower() == ".gz"
    if not is_gz:
        try:
            with path.open("rb") as fh:
                is_gz = fh.read(2) == b"\x1f\x8b"
        except OSError:
            is_gz = False
    if is_gz:
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open("r", encoding="utf-8", newline="")


def _resolve_zip_entry(zf: zipfile.ZipFile, expected_path: str) -> str:
    names = zf.namelist()
    if expected_path in names:
        return expected_path
    basename = expected_path.rsplit("/", 1)[-1]
    for name in names:
        if name == basename or name.endswith(f"/{basename}"):
            return name
    raise FileNotFoundError(f"Expected entry {expected_path!r} not found in zip archive {zf.filename!r}")


def _gc_fraction(seq: str) -> float:
    if not seq:
        return 0.0
    c_cnt = seq.count("C")
    g_cnt = seq.count("G")
    total = seq.count("A") + c_cnt + g_cnt + seq.count("T")
    return (c_cnt + g_cnt) / float(total) if total > 0 else 0.0


def load_d037_reporting_genes(m2_shortlist_tsv: str | Path) -> frozenset[str]:
    """Load the 20 locked `D037` reporting genes (versioned & unversioned IDs) from `m2-shortlist.tsv`."""
    path = Path(m2_shortlist_tsv)
    genes: set[str] = set()
    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None or "gene_id" not in reader.fieldnames or "split" not in reader.fieldnames:
            raise ValueError(f"Expected TSV with 'gene_id' and 'split' columns in {path}")
        for row in reader:
            if (row.get("split") or "").strip().lower() == "reporting":
                gid = (row.get("gene_id") or "").strip()
                if gid:
                    genes.add(gid)
                    genes.add(_strip_ensembl_version(gid))
    return frozenset(genes)


def extract_kmer_motif_features(seq: str) -> np.ndarray:
    """Extract deterministic 92-dim k-mer (1/2/3-mer) and RNA stability motif features for a DNA/RNA sequence."""
    out = np.zeros(_KMER_FEATURE_DIM, dtype=np.float64)
    cleaned = seq.strip().upper().replace("U", "T") if seq else ""
    seq_len = len(cleaned)
    if seq_len == 0:
        return out

    codes = _BASE_LUT[np.frombuffer(cleaned.encode("ascii", errors="ignore"), dtype=np.uint8)]
    valid1 = codes >= 0
    n_valid1 = int(np.count_nonzero(valid1))
    f1 = np.bincount(codes[valid1], minlength=4).astype(np.float64) / float(n_valid1) if n_valid1 > 0 else np.zeros(4, dtype=np.float64)
    out[0:4] = f1

    f2 = np.zeros(16, dtype=np.float64)
    if codes.size >= 2:
        c0, c1 = codes[:-1], codes[1:]
        valid2 = (c0 >= 0) & (c1 >= 0)
        n_valid2 = int(np.count_nonzero(valid2))
        if n_valid2 > 0:
            f2 = np.bincount((c0[valid2] * 4) + c1[valid2], minlength=16).astype(np.float64) / float(n_valid2)
            out[4:20] = f2

    if codes.size >= 3:
        c0, c1, c2 = codes[:-2], codes[1:-1], codes[2:]
        valid3 = (c0 >= 0) & (c1 >= 0) & (c2 >= 0)
        n_valid3 = int(np.count_nonzero(valid3))
        if n_valid3 > 0:
            out[20:84] = np.bincount((c0[valid3] * 16) + (c1[valid3] * 4) + c2[valid3], minlength=64).astype(np.float64) / float(n_valid3)

    denom_100 = 100.0 / float(seq_len)
    c_freq, g_freq, cg_freq = float(f1[1]), float(f1[2]), float(f2[6])
    out[84] = c_freq + g_freq
    out[85] = float(f1[0] + f1[3])
    out[86] = float(len(_RE_ARE.findall(cleaned))) * denom_100
    out[87] = float(len(_RE_DRACH.findall(cleaned))) * denom_100
    out[88] = float(len(_RE_PUM.findall(cleaned))) * denom_100
    out[89] = float(len(_RE_PAS.findall(cleaned))) * denom_100
    out[90] = math.log1p(float(seq_len))
    out[91] = (cg_freq / (c_freq * g_freq)) if (c_freq > 1e-12 and g_freq > 1e-12) else 0.0
    return out


def _extract_gtf_tx_type(attrs: str) -> str:
    m_type = _RE_GTF_TX_TYPE.search(attrs)
    if m_type is None:
        return "unknown"
    return (m_type.group(1) or m_type.group(2) or "unknown").strip()


def _scan_gtf_for_targets(
    path: Path,
    target_set: set[str],
) -> tuple[dict[str, list[str]], dict[str, list[tuple[int, int]]], dict[str, list[tuple[int, int]]]]:
    meta: dict[str, list[str]] = {}
    exons_by_tid: dict[str, list[tuple[int, int]]] = {}
    cds_by_tid: dict[str, list[tuple[int, int]]] = {}

    with _open_text(path) as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9 or parts[2] not in ("transcript", "exon", "CDS"):
                continue
            m_tid = _RE_GTF_TX_ID.search(parts[8])
            if m_tid is None:
                continue
            base_tid = _strip_ensembl_version(m_tid.group(1) or m_tid.group(2) or "")
            if base_tid not in target_set:
                continue

            if base_tid not in meta:
                meta[base_tid] = [parts[0].strip(), parts[6].strip(), _extract_gtf_tx_type(parts[8])]
            elif meta[base_tid][2] == "unknown":
                meta[base_tid][2] = _extract_gtf_tx_type(parts[8])

            feature = parts[2]
            if feature in ("exon", "CDS"):
                start, end = int(parts[3]), int(parts[4])
                if start <= end:
                    dest = exons_by_tid if feature == "exon" else cds_by_tid
                    dest.setdefault(base_tid, []).append((start, end))

    return meta, exons_by_tid, cds_by_tid


def _map_cds_to_spliced_coords(
    raw_cds: list[tuple[int, int]],
    exon_offsets: list[tuple[int, int, int]],
    strand: str,
) -> tuple[int, int, int]:
    cds_starts: list[int] = []
    cds_ends: list[int] = []
    cds_len = 0
    for cs, ce in set(raw_cds):
        for es, ee, offset in exon_offsets:
            ov_s, ov_e = max(cs, es), min(ce, ee)
            if ov_s > ov_e:
                continue
            cds_len += ov_e - ov_s + 1
            if strand == "-":
                cds_starts.append(offset + (ee - ov_e))
                cds_ends.append(offset + (ee - ov_s) + 1)
            else:
                cds_starts.append(offset + (ov_s - es))
                cds_ends.append(offset + (ov_e - es) + 1)
    if not cds_starts:
        return 0, 0, 0
    return min(cds_starts), max(cds_ends), cds_len


def _build_transcript_structure(
    base_tid: str,
    chrom: str,
    strand: str,
    tx_type: str,
    raw_exons: list[tuple[int, int]],
    raw_cds: list[tuple[int, int]],
) -> GencodeTranscriptStructure:
    if not raw_exons:
        return GencodeTranscriptStructure(base_tid, chrom, strand, tx_type, 0, 0, 0, False, 0, 0, 0, 0, 0, False)

    exons_genomic = sorted(set(raw_exons), key=lambda iv: (iv[0], iv[1]))
    intron_len = sum(max(0, exons_genomic[i + 1][0] - exons_genomic[i][1] - 1) for i in range(len(exons_genomic) - 1))
    exons_tx = exons_genomic if strand != "-" else list(reversed(exons_genomic))

    exon_offsets: list[tuple[int, int, int]] = []
    junctions: list[int] = []
    cum = 0
    for idx, (es, ee) in enumerate(exons_tx):
        exon_offsets.append((es, ee, cum))
        cum += ee - es + 1
        if idx < len(exons_tx) - 1:
            junctions.append(cum)
    tx_len = cum

    if not raw_cds:
        return GencodeTranscriptStructure(base_tid, chrom, strand, tx_type, len(exons_tx), tx_len, intron_len, False, 0, 0, 0, 0, 0, False)

    cds_tx_start, cds_tx_end, cds_len = _map_cds_to_spliced_coords(raw_cds, exon_offsets, strand)
    if cds_len == 0:
        return GencodeTranscriptStructure(base_tid, chrom, strand, tx_type, len(exons_tx), tx_len, intron_len, False, 0, 0, 0, 0, 0, False)

    utr5_len = max(0, cds_tx_start)
    utr3_len = max(0, tx_len - cds_tx_end)
    dist_stop = max(0, junctions[-1] - cds_tx_end) if junctions else 0
    n_down_ejc = sum(1 for j_pos in junctions if j_pos > cds_tx_end)
    is_ptc_nmd = bool(junctions) and dist_stop > _EJC_PTC_THRESHOLD_NT
    return GencodeTranscriptStructure(
        transcript_id=base_tid, chrom=chrom, strand=strand, transcript_type=tx_type,
        n_exons=len(exons_tx), tx_len=tx_len, intron_len=intron_len, is_coding=True,
        cds_len=cds_len, utr5_len=utr5_len, utr3_len=utr3_len,
        dist_stop_to_last_ejc=dist_stop, n_down_ejc=n_down_ejc, is_ptc_nmd=is_ptc_nmd,
    )


def parse_gencode_transcript_structures(
    gtf_gz_path: str | Path,
    target_transcript_ids: frozenset[str],
) -> dict[str, GencodeTranscriptStructure]:
    """Parse exon/CDS/UTR lengths and `50 nt` EJC-PTC distance for target unversioned ENST IDs."""
    target_set = {_strip_ensembl_version(tid) for tid in target_transcript_ids if tid and tid.strip()}
    if not target_set:
        return {}
    meta, exons_by_tid, cds_by_tid = _scan_gtf_for_targets(Path(gtf_gz_path), target_set)
    return {
        base_tid: _build_transcript_structure(
            base_tid, chrom, strand, tx_type, exons_by_tid.get(base_tid, []), cds_by_tid.get(base_tid, [])
        )
        for base_tid, (chrom, strand, tx_type) in meta.items()
    }


def load_gse268768_k562_actd(
    tsv_gz_path: str | Path,
    *,
    d037_reporting_genes: frozenset[str],
) -> tuple[dict[str, float], dict[str, float], int]:
    """Load `D037`-clean `GSE268768` K562 ActD decay rates (`ln(2)/T`) and `R^2` scores.

    Returns `(tid_to_delta, tid_to_r2, d037_excluded_count)`.
    """
    path = Path(tsv_gz_path)
    tid_to_delta: dict[str, float] = {}
    tid_to_r2: dict[str, float] = {}
    d037_excluded = 0
    ln2 = math.log(2.0)

    with _open_text(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        required = {"Chrom", "GeneID", "TranscriptID", "T"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Empty or malformed GSE268768 TSV (missing {sorted(required - set(reader.fieldnames or []))}): {path}")
        for row in reader:
            if _is_d037_locked(row.get("Chrom") or "", row.get("GeneID") or "", d037_reporting_genes):
                d037_excluded += 1
                continue
            raw_tid = (row.get("TranscriptID") or "").strip()
            half_life = _parse_optional_finite_float(row.get("T"))
            if not raw_tid or half_life is None or half_life <= 0.0:
                continue
            base_tid = _strip_ensembl_version(raw_tid)
            tid_to_delta[base_tid] = ln2 / half_life
            r2_val = _parse_optional_finite_float(row.get("R2.Score"))
            if r2_val is not None:
                tid_to_r2[base_tid] = r2_val

    return tid_to_delta, tid_to_r2, d037_excluded


def _parse_pairwise_row(
    row: Mapping[str, str],
    *,
    pair_kind: PairKind,
    condition: str,
    min_total: float,
) -> NanoNascIsoformPairRecord | None:
    total_1 = _parse_optional_finite_float(row.get("Total.1"))
    total_2 = _parse_optional_finite_float(row.get("Total.2"))
    if total_1 is None or total_2 is None or min(total_1, total_2) < min_total:
        return None
    ntr_1 = _parse_optional_finite_float(row.get("NTR.1"))
    ntr_2 = _parse_optional_finite_float(row.get("NTR.2"))
    ntr_diff = _parse_optional_finite_float(row.get("NTR.Diff"))
    pvalue = _parse_optional_finite_float(row.get("Pvalue"))
    raw_tid1 = (row.get("TranscriptID.1") or "").strip()
    raw_tid2 = (row.get("TranscriptID.2") or "").strip()
    if None in (ntr_1, ntr_2, ntr_diff, pvalue) or not raw_tid1 or not raw_tid2:
        return None
    assert ntr_1 is not None and ntr_2 is not None and ntr_diff is not None and pvalue is not None
    return NanoNascIsoformPairRecord(
        gene_id=_strip_ensembl_version(row.get("GeneID") or ""), gene_name=(row.get("GeneName") or "").strip(),
        chrom=(row.get("Chrom") or "").strip(), pair_kind=pair_kind, condition=condition,
        transcript_id_1=_strip_ensembl_version(raw_tid1), transcript_id_2=_strip_ensembl_version(raw_tid2),
        transcript_type_1=(row.get("TranscriptType.1") or "").strip(),
        transcript_type_2=(row.get("TranscriptType.2") or "").strip(),
        total_1=total_1, total_2=total_2, ntr_1=ntr_1, ntr_2=ntr_2,
        halflife_1=_parse_optional_finite_float(row.get("Halflife.1")),
        halflife_2=_parse_optional_finite_float(row.get("Halflife.2")),
        ntr_diff=ntr_diff, pvalue=pvalue, fdr=_parse_optional_finite_float(row.get("FDR")),
    )


def load_nanonasc_pairwise_contrasts(
    pairwise_zip_path: str | Path,
    *,
    d037_reporting_genes: frozenset[str],
    condition: str = "K562.s4U_50uM_3h",
    min_total: float = 5.0,
) -> tuple[tuple[NanoNascIsoformPairRecord, ...], int]:
    """Load `D037`-clean within-gene `mRNA_RI` & `mRNA_mRNA` kinetic contrasts from `Pairwise_RNA_Parameters.zip`."""
    if not math.isfinite(min_total) or min_total < 0.0:
        raise ValueError(f"min_total must be a non-negative finite float, got {min_total!r}")

    records: list[NanoNascIsoformPairRecord] = []
    d037_excluded = 0
    pair_kinds: tuple[PairKind, ...] = ("mRNA_RI", "mRNA_mRNA")

    with zipfile.ZipFile(Path(pairwise_zip_path), "r") as zf:
        for pair_kind in pair_kinds:
            entry_name = _resolve_zip_entry(zf, f"Pairwise RNA Parameters/{condition}.{pair_kind}.csv")
            with zf.open(entry_name, "r") as raw_fh:
                reader = csv.DictReader(io.TextIOWrapper(raw_fh, encoding="utf-8", newline=""))
                req_pair = {"Chrom", "GeneID", "TranscriptID.1", "TranscriptID.2"}
                if reader.fieldnames is None or not req_pair.issubset(set(reader.fieldnames)):
                    raise ValueError(f"Malformed NanoNASC pairwise CSV {entry_name}: missing {sorted(req_pair - set(reader.fieldnames or []))}")
                for row in reader:
                    if _is_d037_locked(row.get("Chrom") or "", row.get("GeneID") or "", d037_reporting_genes):
                        d037_excluded += 1
                        continue
                    parsed = _parse_pairwise_row(row, pair_kind=pair_kind, condition=condition, min_total=min_total)
                    if parsed is not None:
                        records.append(parsed)

    records.sort(key=lambda r: (r.pair_kind, r.gene_id, r.transcript_id_1, r.transcript_id_2))
    return tuple(records), d037_excluded


def _load_target_transcript_sequences(fasta_gz_path: Path, target_tids: frozenset[str]) -> dict[str, str]:
    if not target_tids:
        return {}
    seqs: dict[str, str] = {}
    current_tid: str | None = None
    chunks: list[str] = []

    with _open_text(fasta_gz_path) as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(">"):
                if current_tid is not None:
                    seqs[current_tid] = "".join(chunks).upper().replace("U", "T")
                base_tid = _strip_ensembl_version(line[1:].strip().split("|", 1)[0].split()[0])
                current_tid = base_tid if base_tid in target_tids else None
                chunks = []
            elif current_tid is not None:
                chunks.append(line.strip())
        if current_tid is not None:
            seqs[current_tid] = "".join(chunks).upper().replace("U", "T")
    return seqs


def _extract_region_slices(seq: str, struct: GencodeTranscriptStructure | None) -> tuple[str, str, str]:
    if struct is not None and struct.is_coding and seq:
        u5_end = min(struct.utr5_len, len(seq))
        cds_end = min(u5_end + struct.cds_len, len(seq))
        return seq[:u5_end], seq[u5_end:cds_end], seq[cds_end:]
    return "", "", ""


def _build_28dim_structural_features(
    seq: str,
    utr5_seq: str,
    cds_seq: str,
    struct: GencodeTranscriptStructure | None,
    *,
    fallback_length: float,
    is_canonical: bool,
) -> np.ndarray:
    tx_len = float(struct.tx_len) if (struct is not None and struct.tx_len > 0) else max(fallback_length, float(len(seq)))
    intron_len = float(struct.intron_len) if struct is not None else 0.0
    n_exons = float(struct.n_exons) if struct is not None else 1.0
    is_coding = bool(struct.is_coding) if struct is not None else False
    cds_len = float(struct.cds_len) if struct is not None else 0.0
    utr5_len = float(struct.utr5_len) if struct is not None else 0.0
    utr3_len = float(struct.utr3_len) if struct is not None else 0.0
    dist_stop = float(struct.dist_stop_to_last_ejc) if struct is not None else 0.0
    n_down_ejc = float(struct.n_down_ejc) if struct is not None else 0.0
    is_ptc_nmd = bool(struct.is_ptc_nmd) if struct is not None else False
    tx_type = struct.transcript_type if struct is not None else "unknown"

    tx_len_safe = max(tx_len, 1.0)
    seq_len_safe = max(float(len(seq)), 1.0)
    cds_gc3 = _gc_fraction(cds_seq[2::3]) if len(cds_seq) >= 3 else 0.0
    uorf_count = float(len(_RE_UORF_ATG.findall(utr5_seq))) if utr5_seq else 0.0
    kozak_uorf_count = float(len(_RE_KOZAK_ATG.findall(utr5_seq))) if utr5_seq else 0.0
    return np.array(
        [
            math.log1p(max(tx_len, 0.0)), math.log1p(max(intron_len, 0.0)), math.log1p(max(n_exons, 0.0)),
            n_exons / max(tx_len_safe / 1000.0, 0.1), float(is_coding), float(is_canonical),
            math.log1p(max(cds_len, 0.0)), math.log1p(max(utr5_len, 0.0)), math.log1p(max(utr3_len, 0.0)),
            cds_len / tx_len_safe, utr5_len / tx_len_safe, utr3_len / tx_len_safe,
            math.log1p(max(dist_stop, 0.0)), math.log1p(max(n_down_ejc, 0.0)), float(is_ptc_nmd),
            _gc_fraction(seq), _gc_fraction(utr5_seq), _gc_fraction(cds_seq), cds_gc3,
            math.log1p(uorf_count), math.log1p(kozak_uorf_count),
            (100.0 * float(len(_RE_ARE.findall(seq))) / seq_len_safe) if seq else 0.0,
            (100.0 * float(len(_RE_DRACH.findall(seq))) / seq_len_safe) if seq else 0.0,
            float(tx_type == "protein_coding"), float(tx_type in {"lncRNA", "lincRNA", "antisense"}),
            float(tx_type == "retained_intron"), float(tx_type == "nonsense_mediated_decay"),
            math.log1p(intron_len / tx_len_safe),
        ],
        dtype=np.float64,
    )


def _build_transcript_120dim_features(
    seq: str,
    struct: GencodeTranscriptStructure | None,
    *,
    fallback_length: float,
    is_canonical: bool,
) -> tuple[str, np.ndarray]:
    utr5_seq, cds_seq, utr3_full = _extract_region_slices(seq, struct)
    utr3_source = utr3_full if utr3_full else seq
    utr3_seq = utr3_source[-CHRONOS_TRIA_SEQ_LEN:] if utr3_source else ""

    feat = np.zeros(_TOTAL_SEQ_FEATURE_DIM, dtype=np.float64)
    feat[:_KMER_FEATURE_DIM] = extract_kmer_motif_features(utr3_source)
    feat[_KMER_FEATURE_DIM:] = _build_28dim_structural_features(
        seq, utr5_seq, cds_seq, struct, fallback_length=fallback_length, is_canonical=is_canonical
    )
    return utr3_seq, feat


def _assert_zero_d037_leaks(
    records: tuple[NanoNascTranscriptRecord, ...],
    pairwise_contrasts: tuple[NanoNascIsoformPairRecord, ...],
    d037_reporting_genes: frozenset[str],
) -> None:
    for rec in records:
        if _is_d037_locked(rec.chrom, rec.gene_id, d037_reporting_genes):
            raise RuntimeError(f"D037 transcript leak: tid={rec.transcript_id!r}, gene_id={rec.gene_id!r}, chrom={rec.chrom!r}")
    for pair in pairwise_contrasts:
        if _is_d037_locked(pair.chrom, pair.gene_id, d037_reporting_genes):
            raise RuntimeError(f"D037 pairwise leak: gene_id={pair.gene_id!r}, chrom={pair.chrom!r}")


def _update_tx_meta(
    tx_meta: dict[str, list[object]],
    base_tid: str,
    base_gid: str,
    chrom: str,
    length_val: float | None,
    is_canon: bool,
) -> None:
    pos_len = length_val if (length_val is not None and length_val > 0.0) else 0.0
    existing = tx_meta.get(base_tid)
    if existing is None:
        tx_meta[base_tid] = [base_gid, chrom, pos_len, is_canon]
        return
    if not existing[0] and base_gid:
        existing[0] = base_gid
    if not existing[1] and chrom:
        existing[1] = chrom
    if float(existing[2]) <= 0.0 and pos_len > 0.0:
        existing[2] = pos_len
    if is_canon:
        existing[3] = True


def _nan_or_float(val: float | None) -> float:
    return val if val is not None else math.nan


def _scan_nanonasc_condition_row(row: Mapping[str, str]) -> tuple[float | None, tuple[float, float, float, float, float, float]]:
    total_val = _parse_optional_finite_float(row.get("Total"))
    delta_raw = _parse_optional_finite_float(row.get("DecayRate"))
    synth_raw = _parse_optional_finite_float(row.get("SynthesisRate"))
    metrics = (
        delta_raw if (delta_raw is not None and delta_raw > 0.0) else math.nan,
        synth_raw if (synth_raw is not None and synth_raw > 0.0) else math.nan,
        _nan_or_float(_parse_optional_finite_float(row.get("NTR"))),
        _nan_or_float(total_val),
        _nan_or_float(_parse_optional_finite_float(row.get("New"))),
        _nan_or_float(_parse_optional_finite_float(row.get("TPM"))),
    )
    return total_val, metrics


def _scan_nanonasc_zip(
    rna_params_zip: Path,
    d037_reporting_genes: frozenset[str],
) -> tuple[
    dict[str, list[object]],
    dict[str, dict[int, tuple[float, float, float, float, float, float]]],
    dict[str, float],
    int,
]:
    tx_meta: dict[str, list[object]] = {}
    tx_metrics: dict[str, dict[int, tuple[float, float, float, float, float, float]]] = {}
    tx_max_total: dict[str, float] = {}
    d037_excluded = 0

    with zipfile.ZipFile(rna_params_zip, "r") as zf:
        for cond_idx, cond_name in enumerate(NANONASC_CONDITION_NAMES):
            entry_name = _resolve_zip_entry(zf, _NANONASC_ZIP_ENTRIES[cond_name])
            with zf.open(entry_name, "r") as raw_fh:
                reader = csv.DictReader(io.TextIOWrapper(raw_fh, encoding="utf-8", newline=""))
                req_nano = {"Chrom", "GeneID", "TranscriptID", "DecayRate", "SynthesisRate", "NTR", "Total"}
                if reader.fieldnames is None or not req_nano.issubset(set(reader.fieldnames)):
                    raise ValueError(f"Malformed NanoNASC CSV {entry_name}: missing {sorted(req_nano - set(reader.fieldnames or []))}")
                for row in reader:
                    chrom, raw_gid = (row.get("Chrom") or "").strip(), (row.get("GeneID") or "").strip()
                    if _is_d037_locked(chrom, raw_gid, d037_reporting_genes):
                        d037_excluded += 1
                        continue
                    raw_tid = (row.get("TranscriptID") or "").strip()
                    if not raw_tid:
                        continue
                    base_tid = _strip_ensembl_version(raw_tid)
                    total_val, metrics = _scan_nanonasc_condition_row(row)
                    if total_val is not None and total_val > tx_max_total.get(base_tid, -1.0):
                        tx_max_total[base_tid] = total_val
                    _update_tx_meta(
                        tx_meta, base_tid, _strip_ensembl_version(raw_gid), chrom,
                        _parse_optional_finite_float(row.get("Length")), _parse_bool_flag(row.get("Canonical")),
                    )
                    tx_metrics.setdefault(base_tid, {})[cond_idx] = metrics

    return tx_meta, tx_metrics, tx_max_total, d037_excluded


def _assemble_nanonasc_dataset(
    kept_tids: list[str],
    tx_meta: dict[str, list[object]],
    tx_metrics: dict[str, dict[int, tuple[float, float, float, float, float, float]]],
    structures: Mapping[str, GencodeTranscriptStructure],
    tx_seqs: Mapping[str, str],
    actd_delta_map: Mapping[str, float],
    actd_r2_map: Mapping[str, float],
    pairwise_contrasts: tuple[NanoNascIsoformPairRecord, ...],
    total_d037_excluded: int,
) -> NanoNascDataset:
    n_tx, n_conds = len(kept_tids), len(NANONASC_CONDITION_NAMES)
    x_seq = np.zeros((n_tx, _TOTAL_SEQ_FEATURE_DIM), dtype=np.float64)
    delta_arr = np.full((n_tx, n_conds), np.nan, dtype=np.float64)
    synth_arr = np.full((n_tx, n_conds), np.nan, dtype=np.float64)
    ntr_arr = np.full((n_tx, n_conds), np.nan, dtype=np.float64)
    total_arr = np.full((n_tx, n_conds), np.nan, dtype=np.float64)
    new_arr = np.full((n_tx, n_conds), np.nan, dtype=np.float64)
    tpm_arr = np.full((n_tx, n_conds), np.nan, dtype=np.float64)
    actd_delta_arr = np.full((n_tx,), np.nan, dtype=np.float64)
    actd_r2_arr = np.full((n_tx,), np.nan, dtype=np.float64)
    is_val_chrom_arr = np.zeros((n_tx,), dtype=bool)
    is_ptc_nmd_arr = np.zeros((n_tx,), dtype=bool)

    record_list: list[NanoNascTranscriptRecord] = []
    for i, tid in enumerate(kept_tids):
        gid_obj, chrom_obj, len_obj, canon_obj = tx_meta[tid]
        gene_id, chrom, length, is_canonical = str(gid_obj), str(chrom_obj), float(len_obj), bool(canon_obj)
        struct = structures.get(tid)
        seq = tx_seqs.get(tid, "")
        if length <= 0.0:
            length = float(struct.tx_len) if (struct is not None and struct.tx_len > 0) else float(len(seq))

        is_val = chrom in VAL_CHROM_SPLIT
        is_ptc = bool(struct.is_ptc_nmd) if struct is not None else False
        a_delta, a_r2 = actd_delta_map.get(tid), actd_r2_map.get(tid)
        utr3_seq, x_seq[i] = _build_transcript_120dim_features(seq, struct, fallback_length=length, is_canonical=is_canonical)

        for c_idx, (d_v, s_v, ntr_v, tot_v, new_v, tpm_v) in tx_metrics[tid].items():
            delta_arr[i, c_idx], synth_arr[i, c_idx], ntr_arr[i, c_idx] = d_v, s_v, ntr_v
            total_arr[i, c_idx], new_arr[i, c_idx], tpm_arr[i, c_idx] = tot_v, new_v, tpm_v

        actd_delta_arr[i] = _nan_or_float(a_delta)
        actd_r2_arr[i] = _nan_or_float(a_r2)
        is_val_chrom_arr[i] = is_val
        is_ptc_nmd_arr[i] = is_ptc
        record_list.append(
            NanoNascTranscriptRecord(tid, gene_id, chrom, length, is_canonical, is_val, is_ptc, a_delta, a_r2, utr3_seq)
        )

    return NanoNascDataset(
        records=tuple(record_list),
        condition_names=NANONASC_CONDITION_NAMES,
        x_seq=x_seq,
        delta=delta_arr,
        synth=synth_arr,
        ntr=ntr_arr,
        total=total_arr,
        new=new_arr,
        tpm=tpm_arr,
        actd_delta=actd_delta_arr,
        actd_r2=actd_r2_arr,
        is_val_chrom=is_val_chrom_arr,
        is_ptc_nmd=is_ptc_nmd_arr,
        pairwise_contrasts=pairwise_contrasts,
        d037_excluded_count=total_d037_excluded,
        gse268768_provenance=GSE268768_PROVENANCE_LABEL,
    )


def load_nanonasc_transcripts(
    raw_paths: Stage4RawPaths,
    *,
    d037_reporting_genes: frozenset[str],
    min_total_reads: float = 5.0,
) -> NanoNascDataset:
    """Load `D037`-clean `NanoNASC-seq` multi-pulse + FUCCI + ActD + GENCODE v44 features + pairwise contrasts."""
    if not math.isfinite(min_total_reads) or min_total_reads < 0.0:
        raise ValueError(f"min_total_reads must be a non-negative finite float, got {min_total_reads!r}")

    tx_meta, tx_metrics, tx_max_total, d037_excluded = _scan_nanonasc_zip(
        raw_paths.nanonasc_rna_params_zip, d037_reporting_genes
    )
    kept_tids = sorted(tid for tid in tx_meta if tx_max_total.get(tid, -1.0) >= min_total_reads)
    kept_tid_set = frozenset(kept_tids)
    actd_delta_map, actd_r2_map, actd_excluded = load_gse268768_k562_actd(
        raw_paths.gse268768_k562_actd_tsv_gz, d037_reporting_genes=d037_reporting_genes
    )
    pairwise_contrasts, pairwise_excluded = load_nanonasc_pairwise_contrasts(
        raw_paths.nanonasc_pairwise_zip, d037_reporting_genes=d037_reporting_genes, min_total=min_total_reads
    )
    structures = parse_gencode_transcript_structures(raw_paths.gencode_gtf_gz, kept_tid_set)
    tx_seqs = _load_target_transcript_sequences(raw_paths.gencode_transcripts_fa_gz, kept_tid_set)

    dataset = _assemble_nanonasc_dataset(
        kept_tids, tx_meta, tx_metrics, structures, tx_seqs,
        actd_delta_map, actd_r2_map, pairwise_contrasts,
        d037_excluded + actd_excluded + pairwise_excluded,
    )
    _assert_zero_d037_leaks(dataset.records, dataset.pairwise_contrasts, d037_reporting_genes)
    return dataset


def _deterministic_val_mask(n: int, val_fraction: float, rng: np.random.Generator) -> np.ndarray:
    mask = np.zeros((n,), dtype=bool)
    if n == 0 or val_fraction <= 0.0:
        return mask
    if val_fraction >= 1.0:
        mask[:] = True
        return mask
    n_val = int(round(n * val_fraction))
    n_val = max(1, min(n - 1, n_val)) if n >= 2 else min(n, n_val)
    mask[rng.permutation(n)[:n_val]] = True
    return mask


def _subsample_and_featurize_utrs(
    kept_seqs: list[str],
    kept_hepg2: list[float],
    kept_mean: list[float],
    *,
    max_sequences: int,
    val_fraction: float,
    seed: int,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_kept = len(kept_seqs)
    rng = np.random.default_rng(seed)
    if n_kept > max_sequences:
        chosen = np.sort(rng.choice(n_kept, size=max_sequences, replace=False))
        selected_seqs = tuple(kept_seqs[int(i)] for i in chosen)
        y_hepg2 = np.asarray([kept_hepg2[int(i)] for i in chosen], dtype=np.float64)
        y_mean = np.asarray([kept_mean[int(i)] for i in chosen], dtype=np.float64)
    else:
        selected_seqs = tuple(kept_seqs)
        y_hepg2 = np.asarray(kept_hepg2, dtype=np.float64)
        y_mean = np.asarray(kept_mean, dtype=np.float64)

    n_sel = len(selected_seqs)
    x_kmer = np.empty((n_sel, _KMER_FEATURE_DIM), dtype=np.float64)
    for idx, seq in enumerate(selected_seqs):
        x_kmer[idx] = extract_kmer_motif_features(seq)
    return selected_seqs, x_kmer, y_hepg2, y_mean, _deterministic_val_mask(n_sel, val_fraction, rng)


def _scan_tria_decay_csv(
    decay_path: Path,
    min_valid_contexts: int,
) -> tuple[tuple[str, ...], list[str], list[float], list[float]]:
    kept_seqs: list[str] = []
    kept_hepg2: list[float] = []
    kept_mean: list[float] = []

    with _open_text(decay_path) as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 2:
            raise ValueError(f"Malformed Chronos Tria decay CSV header in {decay_path}")
        context_names = tuple(col.strip() for col in header[1:])
        try:
            hepg2_col_idx = 1 + context_names.index("HepG2_C3A")
        except ValueError as exc:
            raise ValueError(f"Required column 'HepG2_C3A' missing in {decay_path}") from exc

        for row in reader:
            if len(row) <= hepg2_col_idx:
                continue
            seq = row[0].strip().upper().replace("U", "T")
            hepg2_val = _parse_optional_finite_float(row[hepg2_col_idx])
            if not seq or hepg2_val is None or hepg2_val <= 0.0:
                continue
            valid_vals = [v for raw_v in row[1:] if (v := _parse_optional_finite_float(raw_v)) is not None and v > 0.0]
            if len(valid_vals) < min_valid_contexts:
                continue
            kept_seqs.append(seq)
            kept_hepg2.append(hepg2_val)
            kept_mean.append(sum(valid_vals) / float(len(valid_vals)))

    return context_names, kept_seqs, kept_hepg2, kept_mean


def _align_tria_dpcr_counts(dpcr_path: Path, selected_seqs: tuple[str, ...]) -> np.ndarray:
    dpcr_counts = np.full((len(selected_seqs), len(_TRIA_DPCR_TIMES_HOURS)), np.nan, dtype=np.float64)
    seq_to_indices: dict[str, list[int]] = {}
    for idx, seq in enumerate(selected_seqs):
        seq_to_indices.setdefault(seq, []).append(idx)

    with _open_text(dpcr_path) as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header:
            raise ValueError(f"Empty Chronos Tria dPCR CSV: {dpcr_path}")
        col_lookup = {name.strip(): col_i for col_i, name in enumerate(header)}
        time_cols = [col_lookup.get(col_name) for col_name in _TRIA_DPCR_HEPG2_COLS]
        if not any(ci is not None for ci in time_cols):
            raise ValueError(f"Chronos Tria dPCR CSV missing HepG2_C3A time-course columns: {dpcr_path}")
        for row in reader:
            if not row:
                continue
            target_rows = seq_to_indices.get(row[0].strip().upper().replace("U", "T"))
            if target_rows is None:
                continue
            vals = np.array(
                [_nan_or_float(_parse_optional_finite_float(row[ci])) if (ci is not None and ci < len(row)) else math.nan for ci in time_cols],
                dtype=np.float64,
            )
            for row_idx in target_rows:
                dpcr_counts[row_idx] = vals
    return dpcr_counts


def load_chronos_tria_3utr(
    decay_csv_path: str | Path,
    dpcr_csv_path: str | Path | None = None,
    *,
    max_sequences: int = 15000,
    min_valid_contexts: int = 35,
    val_fraction: float = 0.2,
    seed: int = 1337,
) -> tuple[
    tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[str, ...], tuple[float, ...], np.ndarray,
]:
    """Load `Chronos` `Tria-47x28K` 240-nt 3'-UTR decay rates (`HepG2_C3A` + 47-context mean) & `0-24h` dPCR counts."""
    if max_sequences < 1 or min_valid_contexts < 1 or not (0.0 <= val_fraction <= 1.0):
        raise ValueError(f"Invalid Tria loader args: max_sequences={max_sequences}, min_valid_contexts={min_valid_contexts}, val_fraction={val_fraction}")

    context_names, kept_seqs, kept_hepg2, kept_mean = _scan_tria_decay_csv(Path(decay_csv_path), min_valid_contexts)
    if not kept_seqs:
        return (
            (), np.zeros((0, _KMER_FEATURE_DIM), dtype=np.float64), np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=bool), context_names,
            _TRIA_DPCR_TIMES_HOURS, np.zeros((0, len(_TRIA_DPCR_TIMES_HOURS)), dtype=np.float64),
        )

    selected_seqs, x_kmer, y_hepg2, y_mean, is_val = _subsample_and_featurize_utrs(
        kept_seqs, kept_hepg2, kept_mean, max_sequences=max_sequences, val_fraction=val_fraction, seed=seed
    )
    dpcr_counts = (
        _align_tria_dpcr_counts(Path(dpcr_csv_path), selected_seqs)
        if dpcr_csv_path is not None
        else np.full((len(selected_seqs), len(_TRIA_DPCR_TIMES_HOURS)), np.nan, dtype=np.float64)
    )
    return selected_seqs, x_kmer, y_hepg2, y_mean, is_val, context_names, _TRIA_DPCR_TIMES_HOURS, dpcr_counts


def _scan_penta_counts_csv(
    path: Path,
    min_t0_count: float,
    min_valid_contexts: int,
) -> tuple[list[str], list[float], list[float]]:
    kept_seqs: list[str] = []
    kept_hepg2: list[float] = []
    kept_mean: list[float] = []

    with _open_text(path) as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 3:
            raise ValueError(f"Malformed Chronos Penta counts CSV header in {path}")
        col_lookup = {col.strip(): i for i, col in enumerate(header)}
        if "DNA_T0_pooled_count" not in col_lookup or "HepG2_C3A__24h" not in col_lookup:
            raise ValueError(f"Required columns 'DNA_T0_pooled_count' and 'HepG2_C3A__24h' missing in {path}")

        t0_idx, hepg2_idx = col_lookup["DNA_T0_pooled_count"], col_lookup["HepG2_C3A__24h"]
        cols_24h = [i for i, col in enumerate(header) if col.strip().endswith("__24h")]
        if not cols_24h:
            raise ValueError(f"No '*__24h' context columns found in {path}")
        min_row_len = max(t0_idx, hepg2_idx) + 1

        for row in reader:
            if len(row) < min_row_len:
                continue
            seq = row[0].strip().upper().replace("U", "T")
            t0_val = _parse_optional_finite_float(row[t0_idx])
            hepg2_raw = _parse_optional_finite_float(row[hepg2_idx])
            if not seq or t0_val is None or t0_val < min_t0_count or hepg2_raw is None:
                continue
            scale = 1e4 / t0_val
            ctx_vals = [
                math.log1p(scale * max(v, 0.0))
                for ci in cols_24h
                if ci < len(row) and (v := _parse_optional_finite_float(row[ci])) is not None
            ]
            if len(ctx_vals) < min_valid_contexts:
                continue
            kept_seqs.append(seq)
            kept_hepg2.append(math.log1p(scale * max(hepg2_raw, 0.0)))
            kept_mean.append(sum(ctx_vals) / float(len(ctx_vals)))

    return kept_seqs, kept_hepg2, kept_mean


def load_chronos_penta_5utr(
    counts_csv_path: str | Path,
    *,
    max_sequences: int = 12000,
    min_t0_count: float = 50.0,
    min_valid_contexts: int = 35,
    val_fraction: float = 0.2,
    seed: int = 1337,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load `Chronos` `Penta-47x27K` 50-nt 5'-UTR retention/expression targets (`HepG2_C3A` + 47-context mean)."""
    if max_sequences < 1 or not math.isfinite(min_t0_count) or min_t0_count <= 0.0 or min_valid_contexts < 1 or not (0.0 <= val_fraction <= 1.0):
        raise ValueError(
            f"Invalid Penta loader args: max_sequences={max_sequences}, min_t0_count={min_t0_count}, "
            f"min_valid_contexts={min_valid_contexts}, val_fraction={val_fraction}"
        )

    kept_seqs, kept_hepg2, kept_mean = _scan_penta_counts_csv(Path(counts_csv_path), min_t0_count, min_valid_contexts)
    if not kept_seqs:
        return (
            (), np.zeros((0, _KMER_FEATURE_DIM), dtype=np.float64), np.zeros((0,), dtype=np.float64),
            np.zeros((0,), dtype=np.float64), np.zeros((0,), dtype=bool),
        )
    return _subsample_and_featurize_utrs(
        kept_seqs, kept_hepg2, kept_mean, max_sequences=max_sequences, val_fraction=val_fraction, seed=seed
    )


def _serialize_nanonasc_record(rec: NanoNascTranscriptRecord) -> dict[str, object]:
    return {
        "transcript_id": rec.transcript_id, "gene_id": rec.gene_id, "chrom": rec.chrom,
        "length": float(rec.length), "is_canonical": bool(rec.is_canonical),
        "is_val_chrom": bool(rec.is_val_chrom), "is_ptc_nmd": bool(rec.is_ptc_nmd),
        "actd_delta": None if rec.actd_delta is None else float(rec.actd_delta),
        "actd_r2": None if rec.actd_r2 is None else float(rec.actd_r2),
        "utr3_seq": rec.utr3_seq,
    }


def _deserialize_nanonasc_record(raw: Mapping[str, object]) -> NanoNascTranscriptRecord:
    actd_delta, actd_r2 = raw["actd_delta"], raw["actd_r2"]
    return NanoNascTranscriptRecord(
        transcript_id=str(raw["transcript_id"]), gene_id=str(raw["gene_id"]), chrom=str(raw["chrom"]),
        length=float(raw["length"]), is_canonical=bool(raw["is_canonical"]),  # type: ignore[arg-type]
        is_val_chrom=bool(raw["is_val_chrom"]), is_ptc_nmd=bool(raw["is_ptc_nmd"]),
        actd_delta=None if actd_delta is None else float(actd_delta),  # type: ignore[arg-type]
        actd_r2=None if actd_r2 is None else float(actd_r2),  # type: ignore[arg-type]
        utr3_seq=str(raw["utr3_seq"]),
    )


def _serialize_pair_record(rec: NanoNascIsoformPairRecord) -> dict[str, object]:
    return {
        "gene_id": rec.gene_id, "gene_name": rec.gene_name, "chrom": rec.chrom,
        "pair_kind": rec.pair_kind, "condition": rec.condition,
        "transcript_id_1": rec.transcript_id_1, "transcript_id_2": rec.transcript_id_2,
        "transcript_type_1": rec.transcript_type_1, "transcript_type_2": rec.transcript_type_2,
        "total_1": float(rec.total_1), "total_2": float(rec.total_2),
        "ntr_1": float(rec.ntr_1), "ntr_2": float(rec.ntr_2),
        "halflife_1": None if rec.halflife_1 is None else float(rec.halflife_1),
        "halflife_2": None if rec.halflife_2 is None else float(rec.halflife_2),
        "ntr_diff": float(rec.ntr_diff), "pvalue": float(rec.pvalue),
        "fdr": None if rec.fdr is None else float(rec.fdr),
    }


def _deserialize_pair_record(raw: Mapping[str, object]) -> NanoNascIsoformPairRecord:
    pair_kind_raw = str(raw["pair_kind"])
    if pair_kind_raw not in ("mRNA_RI", "mRNA_mRNA"):
        raise ValueError(f"Invalid pair_kind in bundle: {pair_kind_raw!r}")
    pair_kind: PairKind = "mRNA_RI" if pair_kind_raw == "mRNA_RI" else "mRNA_mRNA"
    hl1, hl2, fdr = raw["halflife_1"], raw["halflife_2"], raw["fdr"]
    return NanoNascIsoformPairRecord(
        gene_id=str(raw["gene_id"]), gene_name=str(raw["gene_name"]), chrom=str(raw["chrom"]),
        pair_kind=pair_kind, condition=str(raw["condition"]),
        transcript_id_1=str(raw["transcript_id_1"]), transcript_id_2=str(raw["transcript_id_2"]),
        transcript_type_1=str(raw["transcript_type_1"]), transcript_type_2=str(raw["transcript_type_2"]),
        total_1=float(raw["total_1"]), total_2=float(raw["total_2"]),  # type: ignore[arg-type]
        ntr_1=float(raw["ntr_1"]), ntr_2=float(raw["ntr_2"]),  # type: ignore[arg-type]
        halflife_1=None if hl1 is None else float(hl1),  # type: ignore[arg-type]
        halflife_2=None if hl2 is None else float(hl2),  # type: ignore[arg-type]
        ntr_diff=float(raw["ntr_diff"]), pvalue=float(raw["pvalue"]),  # type: ignore[arg-type]
        fdr=None if fdr is None else float(fdr),  # type: ignore[arg-type]
    )


def _bundle_arrays(nanonasc: NanoNascDataset, chronos: ChronosDataset) -> dict[str, np.ndarray]:
    f64 = np.float64
    return {
        "nanonasc_x_seq": np.asarray(nanonasc.x_seq, dtype=f64), "nanonasc_delta": np.asarray(nanonasc.delta, dtype=f64),
        "nanonasc_synth": np.asarray(nanonasc.synth, dtype=f64), "nanonasc_ntr": np.asarray(nanonasc.ntr, dtype=f64),
        "nanonasc_total": np.asarray(nanonasc.total, dtype=f64), "nanonasc_new": np.asarray(nanonasc.new, dtype=f64),
        "nanonasc_tpm": np.asarray(nanonasc.tpm, dtype=f64), "nanonasc_actd_delta": np.asarray(nanonasc.actd_delta, dtype=f64),
        "nanonasc_actd_r2": np.asarray(nanonasc.actd_r2, dtype=f64),
        "nanonasc_is_val_chrom": np.asarray(nanonasc.is_val_chrom, dtype=bool),
        "nanonasc_is_ptc_nmd": np.asarray(nanonasc.is_ptc_nmd, dtype=bool),
        "tria_x_kmer": np.asarray(chronos.tria_x_kmer, dtype=f64), "tria_y_hepg2": np.asarray(chronos.tria_y_hepg2, dtype=f64),
        "tria_y_mean": np.asarray(chronos.tria_y_mean, dtype=f64), "tria_is_val": np.asarray(chronos.tria_is_val, dtype=bool),
        "tria_dpcr_hepg2_counts": np.asarray(chronos.tria_dpcr_hepg2_counts, dtype=f64),
        "penta_x_kmer": np.asarray(chronos.penta_x_kmer, dtype=f64), "penta_y_hepg2": np.asarray(chronos.penta_y_hepg2, dtype=f64),
        "penta_y_mean": np.asarray(chronos.penta_y_mean, dtype=f64), "penta_is_val": np.asarray(chronos.penta_is_val, dtype=bool),
    }


def _bundle_metadata_dict(
    *,
    schema_version: int,
    nanonasc: NanoNascDataset,
    chronos: ChronosDataset,
    tid_to_log_delta: Mapping[str, float],
    tid_to_log_synth: Mapping[str, float],
    d037_reporting_genes_count: int,
    confirmation_locked_touched: bool,
) -> dict[str, object]:
    return {
        "schema_version": int(schema_version),
        "d037_reporting_genes_count": int(d037_reporting_genes_count),
        "confirmation_locked_touched": bool(confirmation_locked_touched),
        "nanonasc": {
            "condition_names": list(nanonasc.condition_names),
            "d037_excluded_count": int(nanonasc.d037_excluded_count),
            "gse268768_provenance": nanonasc.gse268768_provenance,
            "records": [_serialize_nanonasc_record(r) for r in nanonasc.records],
            "pairwise_contrasts": [_serialize_pair_record(p) for p in nanonasc.pairwise_contrasts],
        },
        "chronos": {
            "tria_sequences": list(chronos.tria_sequences),
            "tria_context_names": list(chronos.tria_context_names),
            "tria_dpcr_times_hours": [float(t) for t in chronos.tria_dpcr_times_hours],
            "penta_sequences": list(chronos.penta_sequences),
        },
        "tid_to_log_delta": {str(k): float(v) for k, v in sorted(tid_to_log_delta.items())},
        "tid_to_log_synth": {str(k): float(v) for k, v in sorted(tid_to_log_synth.items())},
    }


def _compute_bundle_content_sha256(
    *,
    schema_version: int,
    nanonasc: NanoNascDataset,
    chronos: ChronosDataset,
    tid_to_log_delta: Mapping[str, float],
    tid_to_log_synth: Mapping[str, float],
    d037_reporting_genes_count: int,
    confirmation_locked_touched: bool,
) -> str:
    hasher = hashlib.sha256()
    meta = _bundle_metadata_dict(
        schema_version=schema_version,
        nanonasc=nanonasc,
        chronos=chronos,
        tid_to_log_delta=tid_to_log_delta,
        tid_to_log_synth=tid_to_log_synth,
        d037_reporting_genes_count=d037_reporting_genes_count,
        confirmation_locked_touched=confirmation_locked_touched,
    )
    hasher.update(json.dumps(meta, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))
    arrays = _bundle_arrays(nanonasc, chronos)
    for key in sorted(arrays):
        arr = np.ascontiguousarray(arrays[key])
        if arr.dtype == np.float64:
            arr = arr.astype("<f8", copy=False)
        hasher.update(key.encode("utf-8"))
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(arr.dtype.str.encode("utf-8"))
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def build_stage4_kinetics_bundle(
    raw_paths: Stage4RawPaths,
    *,
    max_tria_sequences: int = 15000,
    max_penta_sequences: int = 12000,
    min_total_reads: float = 5.0,
    seed: int = 1337,
) -> Stage4KineticsBundle:
    """Build a complete, `D037`-verified `Stage4KineticsBundle` from primary raw files."""
    d037_reporting_genes = load_d037_reporting_genes(raw_paths.m2_shortlist_tsv)
    reporting_gene_count = len({_strip_ensembl_version(g) for g in d037_reporting_genes})

    nanonasc = load_nanonasc_transcripts(raw_paths, d037_reporting_genes=d037_reporting_genes, min_total_reads=min_total_reads)
    _assert_zero_d037_leaks(nanonasc.records, nanonasc.pairwise_contrasts, d037_reporting_genes)

    tria_out = load_chronos_tria_3utr(
        raw_paths.chronos_tria_decay_csv, raw_paths.chronos_tria_dpcr_csv, max_sequences=max_tria_sequences, seed=seed
    )
    penta_out = load_chronos_penta_5utr(raw_paths.chronos_penta_counts_csv, max_sequences=max_penta_sequences, seed=seed)
    chronos = ChronosDataset(*tria_out, *penta_out)

    tid_to_log_delta: dict[str, float] = {}
    tid_to_log_synth: dict[str, float] = {}
    for i, rec in enumerate(nanonasc.records):
        d_valid = nanonasc.delta[i][np.isfinite(nanonasc.delta[i]) & (nanonasc.delta[i] > 0.0)]
        if d_valid.size > 0:
            tid_to_log_delta[rec.transcript_id] = float(np.mean(np.log(d_valid)))
        s_valid = nanonasc.synth[i][np.isfinite(nanonasc.synth[i]) & (nanonasc.synth[i] > 0.0)]
        if s_valid.size > 0:
            tid_to_log_synth[rec.transcript_id] = float(np.mean(np.log(s_valid)))

    bundle_sha256 = _compute_bundle_content_sha256(
        schema_version=STAGE4_BUNDLE_SCHEMA_VERSION,
        nanonasc=nanonasc,
        chronos=chronos,
        tid_to_log_delta=tid_to_log_delta,
        tid_to_log_synth=tid_to_log_synth,
        d037_reporting_genes_count=reporting_gene_count,
        confirmation_locked_touched=False,
    )
    return Stage4KineticsBundle(
        schema_version=STAGE4_BUNDLE_SCHEMA_VERSION,
        nanonasc=nanonasc,
        chronos=chronos,
        tid_to_log_delta=tid_to_log_delta,
        tid_to_log_synth=tid_to_log_synth,
        d037_reporting_genes_count=reporting_gene_count,
        confirmation_locked_touched=False,
        bundle_sha256=bundle_sha256,
    )


def save_stage4_kinetics_bundle(bundle: Stage4KineticsBundle, output_json_path: str | Path) -> tuple[Path, Path]:
    """Atomically save `Stage4KineticsBundle` metadata JSON + companion compressed NPZ arrays."""
    if bundle.confirmation_locked_touched:
        raise ValueError("Refusing to persist Stage4KineticsBundle with confirmation_locked_touched=True")

    json_path = Path(output_json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = json_path.with_suffix(".npz") if json_path.suffix == ".json" else Path(f"{json_path}.npz")

    content_sha256 = _compute_bundle_content_sha256(
        schema_version=bundle.schema_version,
        nanonasc=bundle.nanonasc,
        chronos=bundle.chronos,
        tid_to_log_delta=bundle.tid_to_log_delta,
        tid_to_log_synth=bundle.tid_to_log_synth,
        d037_reporting_genes_count=bundle.d037_reporting_genes_count,
        confirmation_locked_touched=bundle.confirmation_locked_touched,
    )
    arrays = _bundle_arrays(bundle.nanonasc, bundle.chronos)
    tmp_npz_path: Path | None = None
    tmp_json_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=json_path.parent, prefix=f".{npz_path.name}.", suffix=".tmp", delete=False) as npz_fh:
            tmp_npz_path = Path(npz_fh.name)
            np.savez_compressed(npz_fh, **arrays)
            npz_fh.flush()
            os.fsync(npz_fh.fileno())

        payload = _bundle_metadata_dict(
            schema_version=bundle.schema_version,
            nanonasc=bundle.nanonasc,
            chronos=bundle.chronos,
            tid_to_log_delta=bundle.tid_to_log_delta,
            tid_to_log_synth=bundle.tid_to_log_synth,
            d037_reporting_genes_count=bundle.d037_reporting_genes_count,
            confirmation_locked_touched=bundle.confirmation_locked_touched,
        )
        payload["npz_filename"] = npz_path.name
        payload["npz_sha256"] = hashlib.sha256(tmp_npz_path.read_bytes()).hexdigest()
        payload["content_sha256"] = content_sha256
        payload["bundle_sha256"] = bundle.bundle_sha256 or content_sha256
        payload["payload_sha256"] = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ).hexdigest()

        json_bytes = (json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
        with tempfile.NamedTemporaryFile(mode="wb", dir=json_path.parent, prefix=f".{json_path.name}.", suffix=".tmp", delete=False) as json_fh:
            tmp_json_path = Path(json_fh.name)
            json_fh.write(json_bytes)
            json_fh.flush()
            os.fsync(json_fh.fileno())

        os.replace(tmp_npz_path, npz_path)
        tmp_npz_path = None
        os.replace(tmp_json_path, json_path)
        tmp_json_path = None
    finally:
        if tmp_npz_path is not None and tmp_npz_path.exists():
            tmp_npz_path.unlink(missing_ok=True)
        if tmp_json_path is not None and tmp_json_path.exists():
            tmp_json_path.unlink(missing_ok=True)

    return json_path, npz_path


def _verify_and_read_bundle_files(json_path: Path) -> tuple[dict[str, object], bytes]:
    try:
        raw_payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Failed to read Stage4KineticsBundle JSON at {json_path}: {exc}") from exc

    if not isinstance(raw_payload, dict) or raw_payload.get("schema_version") != STAGE4_BUNDLE_SCHEMA_VERSION:
        raise ValueError(f"Invalid or unsupported Stage4KineticsBundle JSON at {json_path}")

    expected_payload_sha = raw_payload.get("payload_sha256")
    payload_without_sig = {k: v for k, v in raw_payload.items() if k != "payload_sha256"}
    actual_payload_sha = hashlib.sha256(
        json.dumps(payload_without_sig, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    if not isinstance(expected_payload_sha, str) or actual_payload_sha != expected_payload_sha:
        raise ValueError(f"Stage4KineticsBundle JSON SHA-256 mismatch: expected {expected_payload_sha!r}, got {actual_payload_sha!r}")

    npz_filename, expected_npz_sha = raw_payload.get("npz_filename"), raw_payload.get("npz_sha256")
    if not isinstance(npz_filename, str) or not isinstance(expected_npz_sha, str):
        raise ValueError("Missing NPZ integrity metadata in Stage4KineticsBundle JSON")

    npz_path = json_path.parent / npz_filename
    if not npz_path.exists():
        raise ValueError(f"Companion NPZ file missing: {npz_path}")

    npz_bytes = npz_path.read_bytes()
    actual_npz_sha = hashlib.sha256(npz_bytes).hexdigest()
    if actual_npz_sha != expected_npz_sha:
        raise ValueError(f"Stage4KineticsBundle NPZ SHA-256 mismatch: expected {expected_npz_sha}, got {actual_npz_sha}")
    return raw_payload, npz_bytes


def _reconstruct_datasets_from_npz(
    nanonasc_meta: Mapping[str, object],
    chronos_meta: Mapping[str, object],
    npz_bytes: bytes,
) -> tuple[NanoNascDataset, ChronosDataset]:
    if nanonasc_meta.get("gse268768_provenance") != GSE268768_PROVENANCE_LABEL:
        raise ValueError(f"Invalid GSE268768 provenance label: {nanonasc_meta.get('gse268768_provenance')!r}")

    f64 = np.float64
    with np.load(io.BytesIO(npz_bytes), allow_pickle=False) as npz:
        nanonasc = NanoNascDataset(
            records=tuple(_deserialize_nanonasc_record(r) for r in nanonasc_meta["records"]),  # type: ignore[attr-defined]
            condition_names=tuple(str(c) for c in nanonasc_meta["condition_names"]),  # type: ignore[attr-defined]
            x_seq=np.asarray(npz["nanonasc_x_seq"], dtype=f64), delta=np.asarray(npz["nanonasc_delta"], dtype=f64),
            synth=np.asarray(npz["nanonasc_synth"], dtype=f64), ntr=np.asarray(npz["nanonasc_ntr"], dtype=f64),
            total=np.asarray(npz["nanonasc_total"], dtype=f64), new=np.asarray(npz["nanonasc_new"], dtype=f64),
            tpm=np.asarray(npz["nanonasc_tpm"], dtype=f64), actd_delta=np.asarray(npz["nanonasc_actd_delta"], dtype=f64),
            actd_r2=np.asarray(npz["nanonasc_actd_r2"], dtype=f64),
            is_val_chrom=np.asarray(npz["nanonasc_is_val_chrom"], dtype=bool),
            is_ptc_nmd=np.asarray(npz["nanonasc_is_ptc_nmd"], dtype=bool),
            pairwise_contrasts=tuple(_deserialize_pair_record(p) for p in nanonasc_meta["pairwise_contrasts"]),  # type: ignore[attr-defined]
            d037_excluded_count=int(nanonasc_meta["d037_excluded_count"]),  # type: ignore[arg-type]
            gse268768_provenance=GSE268768_PROVENANCE_LABEL,
        )
        chronos = ChronosDataset(
            tria_sequences=tuple(str(s) for s in chronos_meta["tria_sequences"]),  # type: ignore[attr-defined]
            tria_x_kmer=np.asarray(npz["tria_x_kmer"], dtype=f64), tria_y_hepg2=np.asarray(npz["tria_y_hepg2"], dtype=f64),
            tria_y_mean=np.asarray(npz["tria_y_mean"], dtype=f64), tria_is_val=np.asarray(npz["tria_is_val"], dtype=bool),
            tria_context_names=tuple(str(c) for c in chronos_meta["tria_context_names"]),  # type: ignore[attr-defined]
            tria_dpcr_times_hours=tuple(float(t) for t in chronos_meta["tria_dpcr_times_hours"]),  # type: ignore[attr-defined]
            tria_dpcr_hepg2_counts=np.asarray(npz["tria_dpcr_hepg2_counts"], dtype=f64),
            penta_sequences=tuple(str(s) for s in chronos_meta["penta_sequences"]),  # type: ignore[attr-defined]
            penta_x_kmer=np.asarray(npz["penta_x_kmer"], dtype=f64), penta_y_hepg2=np.asarray(npz["penta_y_hepg2"], dtype=f64),
            penta_y_mean=np.asarray(npz["penta_y_mean"], dtype=f64), penta_is_val=np.asarray(npz["penta_is_val"], dtype=bool),
        )
    return nanonasc, chronos


def load_stage4_kinetics_bundle(bundle_json_path: str | Path) -> Stage4KineticsBundle:
    """Load and SHA-256-verify a persisted `Stage4KineticsBundle`."""
    raw_payload, npz_bytes = _verify_and_read_bundle_files(Path(bundle_json_path))
    expected_content_sha, bundle_sha256 = raw_payload.get("content_sha256"), raw_payload.get("bundle_sha256")
    if not isinstance(expected_content_sha, str) or not isinstance(bundle_sha256, str):
        raise ValueError("Missing content_sha256 or bundle_sha256 in Stage4KineticsBundle JSON")

    if bool(raw_payload.get("confirmation_locked_touched", True)):
        raise ValueError("Stage4KineticsBundle has confirmation_locked_touched=True")

    nanonasc_meta, chronos_meta = raw_payload.get("nanonasc"), raw_payload.get("chronos")
    if not isinstance(nanonasc_meta, dict) or not isinstance(chronos_meta, dict):
        raise ValueError("Malformed nanonasc/chronos metadata in Stage4KineticsBundle JSON")

    nanonasc, chronos = _reconstruct_datasets_from_npz(nanonasc_meta, chronos_meta, npz_bytes)
    tid_to_log_delta = {str(k): float(v) for k, v in raw_payload["tid_to_log_delta"].items()}  # type: ignore[attr-defined]
    tid_to_log_synth = {str(k): float(v) for k, v in raw_payload["tid_to_log_synth"].items()}  # type: ignore[attr-defined]
    d037_reporting_genes_count = int(raw_payload["d037_reporting_genes_count"])  # type: ignore[arg-type]

    actual_content_sha = _compute_bundle_content_sha256(
        schema_version=STAGE4_BUNDLE_SCHEMA_VERSION,
        nanonasc=nanonasc,
        chronos=chronos,
        tid_to_log_delta=tid_to_log_delta,
        tid_to_log_synth=tid_to_log_synth,
        d037_reporting_genes_count=d037_reporting_genes_count,
        confirmation_locked_touched=False,
    )
    if actual_content_sha != expected_content_sha:
        raise ValueError(f"Stage4KineticsBundle content SHA-256 mismatch: expected {expected_content_sha}, got {actual_content_sha}")

    _assert_zero_d037_leaks(nanonasc.records, nanonasc.pairwise_contrasts, frozenset())
    return Stage4KineticsBundle(
        schema_version=STAGE4_BUNDLE_SCHEMA_VERSION,
        nanonasc=nanonasc,
        chronos=chronos,
        tid_to_log_delta=tid_to_log_delta,
        tid_to_log_synth=tid_to_log_synth,
        d037_reporting_genes_count=d037_reporting_genes_count,
        confirmation_locked_touched=False,
        bundle_sha256=bundle_sha256,
    )
