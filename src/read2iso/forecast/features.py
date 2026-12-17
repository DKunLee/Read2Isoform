"""Tier 0a/0b biological isoform/splicing-site features and SQANTI leak-list guard (M07).

Implements the public surface specified in
`docs/m07-tokenizer-and-baselines/interface-contract-features.md` (v1.1, Safeguards S1 & S4):
- Automated multi-sample SQANTI3 expression/coverage leak-list rejection (`M07-C2`, `D037`).
- Within-gene centered 14D Tier 0a isoform structural annotations and 4D Day-0 gene context.
- Safeguard S1: Pinned 16-entry `TIER0B_ISO_FEATURE_NAMES` (`D_ISO0B = 16`) and 24-entry
  `SITE_MOTIF_FEATURE_NAMES` (`D_MOTIF = 24`).
- Safeguard S4: Strand-oriented `.fai`-indexed `GRCh38` multi-anchor sequence extraction with
  explicit `"+"` and `"-"` strand 0-based half-open `fetch_oriented` intervals, plus
  differentiable `MotifScannerEncoder` guaranteeing `< 1e-15` `0 <-> 1` label-swap symmetry.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import IO, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from read2iso.tokenizer import (
    GeneCohortRecord,
    GeneTokenization,
    SplicingChoicePath,
    SplicingSiteToken,
    TranscriptStructure,
)

FORBIDDEN_SQANTI_COLUMNS: frozenset[str] = frozenset(
    {
        "FL",
        "iso_exp",
        "gene_exp",
        "ratio_exp",
        "min_cov",
        "min_sample_cov",
        "min_cov_pos",
        "sd_cov",
        "ratio_TSS",
    }
)
FORBIDDEN_SQANTI_PREFIXES: tuple[str, ...] = ("FL.",)

SAFE_SQANTI_FEATURE_SOURCE_COLUMNS: tuple[str, ...] = (
    "isoform",
    "length",
    "exons",
    "structural_category",
    "coding",
    "CDS_length",
    "CDS_start",
    "CDS_end",
    "predicted_NMD",
    "within_CAGE_peak",
    "within_polyA_site",
    "polyA_motif_found",
    "filter_result",
)

TIER0A_FEATURE_NAMES: tuple[str, ...] = (
    "log_length",
    "log_exons",
    "is_coding",
    "log1p_cds_length",
    "log1p_utr5_length",
    "log1p_utr3_length",
    "predicted_nmd",
    "cat_fsm",
    "cat_ism",
    "cat_nic",
    "cat_nnc",
    "within_cage_peak",
    "within_polya_site",
    "polya_motif_found",
)

DAY0_GENE_CONTEXT_NAMES: tuple[str, ...] = (
    "log_day0_depth",
    "log_vocab_size",
    "log1p_day0_oov_tx_count",
    "day0_unk_share",
)

CANONICAL_RBP_MOTIFS: dict[str, tuple[str, ...]] = {
    "RBFOX": ("TGCATG", "GCATG"),
    "PTBP": ("TCTCT", "TTCTT", "CTCTCT"),
    "NOVA": ("TCAT", "CCAT", "TCAC", "CCAC"),
    "HNRNPD": ("ATTTA",),
    "SRSF": ("GAAGA", "GGAGA", "AGAAG"),
}

# Safeguard S1: Pinned 16-entry Tier 0b isoform-level feature schema
# (matches SeqDirectSpline tier0b_iso_dim=16 in read2iso.forecast.baselines)
TIER0B_ISO_FEATURE_NAMES: tuple[str, ...] = (
    "mean_donor_pwm",
    "min_donor_pwm",
    "frac_canonical_gt_donor",
    "mean_acceptor_pwm",
    "min_acceptor_pwm",
    "mean_ppt_fraction",
    "exon_gc",
    "proximal_intron_gc",
    "log1p_median_intron_nt",
    "log1p_max_intron_nt",
    "has_introns",
    "rbp_rbfox_density",
    "rbp_ptbp_density",
    "rbp_nova_density",
    "rbp_hnrnpd_density",
    "rbp_srsf_density",
)
D_ISO0B: int = 16

# Pinned 24-entry Tier 0b site-choice motif schema
# (`compute_choice_motif_vector` & `MotifScannerEncoder.raw_feature_dim`)
SITE_MOTIF_FEATURE_NAMES: tuple[str, ...] = (
    "up_5ss_pwm",
    "up_5ss_gt_gc",
    "int_3ss_pwm",
    "int_3ss_ppt",
    "int_5ss_pwm",
    "int_5ss_gt_gc",
    "down_3ss_pwm",
    "down_3ss_ppt",
    "exonic_gc",
    "intronic_gc",
    "intron_rbfox_density",
    "intron_ptbp_density",
    "intron_nova_density",
    "intron_hnrnpd_density",
    "intron_srsf_density",
    "exon_rbfox_density",
    "exon_ptbp_density",
    "exon_nova_density",
    "exon_hnrnpd_density",
    "exon_srsf_density",
    "has_internal",
    "log1p_alt_exonic_nt",
    "log1p_upstream_intron_nt",
    "log1p_downstream_intron_nt",
)
D_MOTIF: int = 24

ANCHOR_EXONIC_BP: int = 30
ANCHOR_INTRONIC_BP: int = 150
ANCHOR_WINDOW_BP: int = ANCHOR_EXONIC_BP + ANCHOR_INTRONIC_BP

__all__ = [
    "ANCHOR_EXONIC_BP",
    "ANCHOR_INTRONIC_BP",
    "ANCHOR_WINDOW_BP",
    "CANONICAL_RBP_MOTIFS",
    "DAY0_GENE_CONTEXT_NAMES",
    "D_ISO0B",
    "D_MOTIF",
    "FORBIDDEN_SQANTI_COLUMNS",
    "FORBIDDEN_SQANTI_PREFIXES",
    "GeneFeatureBundle",
    "IndexedFasta",
    "MotifScannerEncoder",
    "SAFE_SQANTI_FEATURE_SOURCE_COLUMNS",
    "SITE_MOTIF_FEATURE_NAMES",
    "SiteChoiceWindows",
    "SitePairWindows",
    "TIER0A_FEATURE_NAMES",
    "TIER0B_ISO_FEATURE_NAMES",
    "assert_no_leaked_columns",
    "build_gene_feature_bundle",
    "collate_site_windows",
    "compute_choice_motif_vector",
    "compute_day0_gene_context",
    "encode_dna_onehot",
    "extract_choice_windows",
    "extract_site_windows",
    "extract_tier0a_isoform_features",
    "extract_tier0b_isoform_features",
    "is_forbidden_feature_column",
    "load_safe_sqanti_annotations",
    "reverse_complement_dna",
]

# ---------------------------------------------------------------------------
# Private constants & shared motif/PWM lookup tables
# ---------------------------------------------------------------------------

_BASE_INDEX: dict[str, int] = {"A": 0, "C": 1, "G": 2, "T": 3}

_COMPLEMENT_TABLE = str.maketrans(
    "ACGTRYMKWSBDHVNPacgtrymkwsbdhvnp",
    "TGCAYRKMWSVHDBNPtgcayrkmwsvhdbnp",
)


def _build_dna_lut() -> np.ndarray:
    """Build (256, 4) float64 lookup table mapping ASCII bases to one-hot/ambiguous/pad vectors."""
    lut = np.full((256, 4), 0.25, dtype=np.float64)
    for ch, idx in (("A", 0), ("C", 1), ("G", 2), ("T", 3), ("U", 3)):
        vec = np.zeros((4,), dtype=np.float64)
        vec[idx] = 1.0
        lut[ord(ch)] = vec
        lut[ord(ch.lower())] = vec
    for pad_ch in ("P", "p"):
        lut[ord(pad_ch)] = 0.0
    return lut


_DNA_LUT: np.ndarray = _build_dna_lut()

# Biologically grounded human U2 5' donor consensus PWM (`positions 27..36`: [-3..+6])
_DONOR_PROBS: np.ndarray = np.array(
    [
        # -3    -2    -1    +1    +2    +3    +4    +5    +6
        [0.33, 0.60, 0.10, 0.01, 0.01, 0.58, 0.70, 0.08, 0.18],  # A
        [0.37, 0.12, 0.04, 0.01, 0.03, 0.04, 0.09, 0.05, 0.16],  # C
        [0.18, 0.13, 0.78, 0.97, 0.01, 0.34, 0.11, 0.79, 0.19],  # G
        [0.12, 0.15, 0.08, 0.01, 0.95, 0.04, 0.10, 0.08, 0.47],  # T
    ],
    dtype=np.float64,
)
_DONOR_LOG_ODDS: np.ndarray = np.log(_DONOR_PROBS / 0.25) / 9.0

# Biologically grounded human U2 3' acceptor consensus PWM (`positions 130..153`: [-20..+3])
_ACCEPTOR_PROBS: np.ndarray = np.hstack(
    [
        np.tile(np.array([[0.10], [0.35], [0.10], [0.45]], dtype=np.float64), (1, 16)),
        np.array(
            [
                # -4    -3    -2    -1    +1    +2    +3
                [0.25, 0.05, 0.97, 0.01, 0.25, 0.28, 0.25],  # A
                [0.25, 0.65, 0.01, 0.01, 0.14, 0.24, 0.25],  # C
                [0.25, 0.02, 0.01, 0.97, 0.49, 0.22, 0.25],  # G
                [0.25, 0.28, 0.01, 0.01, 0.12, 0.26, 0.25],  # T
            ],
            dtype=np.float64,
        ),
    ]
)
_ACCEPTOR_LOG_ODDS: np.ndarray = np.log(_ACCEPTOR_PROBS / 0.25) / 23.0

_RBP_FAMILIES: tuple[str, ...] = ("RBFOX", "PTBP", "NOVA", "HNRNPD", "SRSF")


def _build_rbp_kernels() -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Group canonical RBP k-mer one-hot kernels and family projection matrices by k-mer length."""
    grouped: dict[int, list[tuple[int, np.ndarray]]] = {}
    for fam_idx, fam_name in enumerate(_RBP_FAMILIES):
        for kmer in CANONICAL_RBP_MOTIFS[fam_name]:
            k_len = len(kmer)
            kern = np.zeros((4, k_len), dtype=np.float64)
            for pos, base in enumerate(kmer):
                kern[_BASE_INDEX[base], pos] = 1.0
            grouped.setdefault(k_len, []).append((fam_idx, kern))

    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for k_len in sorted(grouped):
        items = grouped[k_len]
        kernels = np.stack([k for _, k in items], axis=0)  # (N_k, 4, k_len)
        fam_map = np.zeros((len(items), len(_RBP_FAMILIES)), dtype=np.float64)
        for row_idx, (fam_idx, _) in enumerate(items):
            fam_map[row_idx, fam_idx] = 1.0
        out[k_len] = (kernels, fam_map)
    return out


_RBP_KERNELS_BY_LEN: dict[int, tuple[np.ndarray, np.ndarray]] = _build_rbp_kernels()


def _count_rbp_matches_numpy(onehot: np.ndarray) -> np.ndarray:
    """Count exact canonical RBP k-mer matches across a `(4, L)` one-hot DNA array."""
    counts = np.zeros((len(_RBP_FAMILIES),), dtype=np.float64)
    seq_len = onehot.shape[1]
    for k_len, (kernels, fam_map) in _RBP_KERNELS_BY_LEN.items():
        if seq_len < k_len:
            continue
        # Shape: (seq_len - k_len + 1, 4, k_len)
        windows = np.lib.stride_tricks.sliding_window_view(onehot, k_len, axis=1).transpose(1, 0, 2)
        scores = np.einsum("wck,nck->nw", windows, kernels)
        matches = np.clip((scores - (float(k_len) - 0.5)) * 2.0, 0.0, 1.0).sum(axis=1)
        counts += matches @ fam_map
    return counts


def _donor_interval(pos: int, strand: str) -> tuple[int, int]:
    """Return 0-based half-open `[start0, end0)` 180-nt donor window around last exonic `pos` (`Safeguard S4`)."""
    if strand == "+":
        return (pos - 29, pos + 151)
    if strand == "-":
        return (pos - 150, pos + 30)
    raise ValueError(f"Unsupported strand {strand!r}; expected '+' or '-'.")


def _acceptor_interval(pos: int, strand: str) -> tuple[int, int]:
    """Return 0-based half-open `[start0, end0)` 180-nt acceptor window around first exonic `pos` (`Safeguard S4`)."""
    if strand == "+":
        return (pos - 150, pos + 30)
    if strand == "-":
        return (pos - 29, pos + 151)
    raise ValueError(f"Unsupported strand {strand!r}; expected '+' or '-'.")


def _parse_sqanti_bool(value: str, field_name: str, isoform_id: str) -> float:
    """Parse SQANTI3 `TRUE`/`FALSE`/`NA` boolean flag to `1.0` or `0.0`."""
    norm = value.strip().upper()
    if norm == "TRUE":
        return 1.0
    if norm in {"FALSE", "NA"}:
        return 0.0
    raise ValueError(f"Invalid boolean flag {value!r} for {field_name!r} on isoform {isoform_id!r}.")


# ---------------------------------------------------------------------------
# Leak-list guard & safe SQANTI3 loading
# ---------------------------------------------------------------------------


def is_forbidden_feature_column(column_name: str) -> bool:
    """Return `True` iff `column_name` is in `FORBIDDEN_SQANTI_COLUMNS` or starts with `'FL.'`."""
    stripped = str(column_name).strip()
    if stripped in FORBIDDEN_SQANTI_COLUMNS:
        return True
    return any(stripped.startswith(prefix) for prefix in FORBIDDEN_SQANTI_PREFIXES)


def assert_no_leaked_columns(column_names: Iterable[str]) -> None:
    """Raise `ValueError` listing all offending names if any column violates D037 leak rules."""
    offending: list[str] = []
    seen: set[str] = set()
    for raw_col in column_names:
        col = str(raw_col)
        if is_forbidden_feature_column(col) and col not in seen:
            seen.add(col)
            offending.append(col)
    if offending:
        raise ValueError(
            "Forbidden multi-sample SQANTI3 expression/coverage columns detected (M07-C2, D037): "
            f"{', '.join(offending)}"
        )


def load_safe_sqanti_annotations(
    classification_path: str | Path,
    *,
    requested_columns: Sequence[str] = SAFE_SQANTI_FEATURE_SOURCE_COLUMNS,
) -> dict[str, dict[str, str]]:
    """Load structural SQANTI3 annotations keyed by `isoform`, rejecting any leaked columns."""
    req_cols = tuple(requested_columns)
    assert_no_leaked_columns(req_cols)

    path = Path(classification_path)
    opener = gzip.open if path.suffix == ".gz" else open
    annotations: dict[str, dict[str, str]] = {}
    with opener(path, "rt", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"SQANTI classification file {path} is empty or lacks a header.")
        header_set = set(reader.fieldnames)
        if "isoform" not in header_set:
            raise ValueError(f"SQANTI classification file {path} lacks required 'isoform' column.")
        missing = [col for col in req_cols if col not in header_set]
        if missing:
            raise ValueError(f"Requested SQANTI columns {missing!r} not found in {path}.")
        for row in reader:
            iso_id = row["isoform"]
            annotations[iso_id] = {col: row[col] for col in req_cols}
    return annotations


# ---------------------------------------------------------------------------
# Indexed FASTA & strand-oriented sequence encoding
# ---------------------------------------------------------------------------


class IndexedFasta:
    """Random-access strand-oriented sequence reader backed by `.fa` + `.fa.fai` or dict."""

    def __init__(self, fasta_path: str | Path, fai_path: str | Path | None = None) -> None:
        self._fasta_path: Path | None = Path(fasta_path)
        self._fai_path: Path | None = Path(fai_path) if fai_path is not None else Path(f"{self._fasta_path}.fai")
        if not self._fasta_path.exists():
            raise FileNotFoundError(f"FASTA file not found: {self._fasta_path}")
        if not self._fai_path.exists():
            raise FileNotFoundError(f"FASTA index (.fai) file not found: {self._fai_path}")

        self._fai_index: dict[str, tuple[int, int, int, int]] = {}
        with open(self._fai_path, encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                parts = stripped.split("\t")
                if len(parts) < 5:
                    raise ValueError(f"Malformed .fai line in {self._fai_path}: {line!r}")
                name = parts[0]
                length = int(parts[1])
                offset = int(parts[2])
                line_bases = int(parts[3])
                line_width = int(parts[4])
                if length < 0 or offset < 0 or line_bases <= 0 or line_width < line_bases:
                    raise ValueError(f"Invalid .fai entry for {name!r} in {self._fai_path}: {line!r}")
                self._fai_index[name] = (length, offset, line_bases, line_width)

        self._fh: IO[bytes] | None = open(self._fasta_path, "rb")
        self._memory_seqs: dict[str, str] | None = None

    @classmethod
    def from_dict(cls, sequences: Mapping[str, str]) -> IndexedFasta:
        """Construct an in-memory `IndexedFasta` from `{chrom: sequence}` for unit testing."""
        instance = cls.__new__(cls)
        instance._fasta_path = None
        instance._fai_path = None
        instance._fh = None
        instance._fai_index = {}
        instance._memory_seqs = {}
        for chrom, seq in sequences.items():
            chrom_key = str(chrom)
            seq_upper = str(seq).upper()
            instance._fai_index[chrom_key] = (len(seq_upper), 0, 0, 0)
            instance._memory_seqs[chrom_key] = seq_upper
        return instance

    def _resolve_chrom(self, chrom: str) -> str:
        """Resolve exact contig name or `'chr'`-prefixed/stripped alias if exact name is absent."""
        if chrom in self._fai_index:
            return chrom
        alias = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
        if alias in self._fai_index:
            return alias
        raise KeyError(f"Contig {chrom!r} not found in FASTA index.")

    def close(self) -> None:
        """Close any underlying file handle deterministically."""
        if self._fh is not None:
            if not self._fh.closed:
                self._fh.close()
            self._fh = None

    def __enter__(self) -> IndexedFasta:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def chrom_length(self, chrom: str) -> int:
        """Return total length in bases of `chrom`, raising `KeyError` if absent."""
        resolved = self._resolve_chrom(chrom)
        return self._fai_index[resolved][0]

    def _read_genomic_slice(self, resolved_chrom: str, ov_start: int, ov_end: int) -> str:
        """Read in-bounds `[ov_start, ov_end)` uppercase sequence via memory dict or `.fai` seek."""
        if self._memory_seqs is not None:
            return self._memory_seqs[resolved_chrom][ov_start:ov_end]
        if self._fh is None or self._fh.closed:
            raise ValueError("IndexedFasta file handle is closed.")

        _, offset, line_bases, line_width = self._fai_index[resolved_chrom]
        start_byte = offset + (ov_start // line_bases) * line_width + (ov_start % line_bases)
        last_pos = ov_end - 1
        end_byte = offset + (last_pos // line_bases) * line_width + (last_pos % line_bases)
        self._fh.seek(start_byte)
        raw = self._fh.read(end_byte - start_byte + 1)
        seq = raw.replace(b"\n", b"").replace(b"\r", b"").decode("ascii").upper()
        expected = ov_end - ov_start
        if len(seq) != expected:
            raise ValueError(
                f"FASTA read length mismatch on {resolved_chrom}[{ov_start}:{ov_end}): expected {expected}, got {len(seq)}."
            )
        return seq

    def fetch_oriented(
        self,
        chrom: str,
        start0: int,
        end0: int,
        strand: str,
    ) -> tuple[str, np.ndarray]:
        """Fetch `[start0, end0)` in 5' -> 3' transcription order with out-of-bounds padding.

        Out-of-contig coordinates (`< 0` or `>= chrom_length(chrom)`) are padded with `'P'`
        and `valid_mask == 0.0` (`1.0` for in-bounds positions). When `strand == "-"`, the
        genomic slice `[start0, end0)` (including any out-of-bounds `'P'` pads, where `'P'`
        complements to `'P'`) is reverse-complemented into 5' -> 3' transcription order along
        with `valid_mask[::-1]` (`Safeguard S4`).
        """
        if strand not in {"+", "-"}:
            raise ValueError(f"Unsupported strand {strand!r}; expected '+' or '-'.")
        if end0 < start0:
            raise ValueError(f"Invalid genomic interval [{start0}, {end0}): end0 < start0.")

        resolved = self._resolve_chrom(chrom)
        length = self._fai_index[resolved][0]
        win_len = end0 - start0
        if win_len == 0:
            return "", np.zeros((0,), dtype=np.float64)

        ov_start = max(0, start0)
        ov_end = min(length, end0)
        if ov_start >= ov_end:
            return "P" * win_len, np.zeros((win_len,), dtype=np.float64)

        subseq = self._read_genomic_slice(resolved, ov_start, ov_end)
        left_pad = ov_start - start0
        right_pad = end0 - ov_end
        genomic_seq = ("P" * left_pad) + subseq + ("P" * right_pad)

        valid_mask = np.ones((win_len,), dtype=np.float64)
        if left_pad > 0:
            valid_mask[:left_pad] = 0.0
        if right_pad > 0:
            valid_mask[win_len - right_pad :] = 0.0

        if strand == "-":
            return reverse_complement_dna(genomic_seq), valid_mask[::-1].copy()
        return genomic_seq, valid_mask


def reverse_complement_dna(seq: str) -> str:
    """Return reverse-complement DNA string (`A<->T`, `C<->G`, preserving `'P'` pad sentinels)."""
    return seq.translate(_COMPLEMENT_TABLE)[::-1]


def encode_dna_onehot(seq: str, valid_mask: np.ndarray | None = None) -> np.ndarray:
    """Encode length-`L` DNA into `(4, L)` float64 (`A,C,G,T`; `N` -> 0.25; pad `P` -> 0.0)."""
    seq_len = len(seq)
    if seq_len == 0:
        if valid_mask is not None and np.asarray(valid_mask).shape != (0,):
            raise ValueError(f"valid_mask shape {np.asarray(valid_mask).shape} does not match sequence length 0.")
        return np.zeros((4, 0), dtype=np.float64)

    ascii_bytes = np.frombuffer(seq.encode("ascii"), dtype=np.uint8)
    encoded = _DNA_LUT[ascii_bytes].T.copy()
    if valid_mask is not None:
        mask_arr = np.asarray(valid_mask, dtype=np.float64)
        if mask_arr.shape != (seq_len,):
            raise ValueError(f"valid_mask shape {mask_arr.shape} does not match sequence length {seq_len}.")
        encoded *= (mask_arr > 0.0).astype(np.float64)[None, :]
    return encoded


# ---------------------------------------------------------------------------
# Multi-anchor site windows & deterministic / differentiable motif encoders
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SiteChoiceWindows:
    """Structured multi-anchor one-hot sequence windows and scalar geometry for choice `c`.

    Anchor windows have shape `(4, 180)` (`float64`) in 5' -> 3' transcription order:
    - `upstream_5ss`: `[-30 exonic, +150 intronic]` around `choice.upstream_donor_pos`
    - `internal_3ss`: `[-150 intronic, +30 exonic]` around `internal_segment` 5' acceptor
      (all `0.0` when `has_internal=False`)
    - `internal_5ss`: `[-30 exonic, +150 intronic]` around `internal_segment` 3' donor
      (all `0.0` when `has_internal=False`)
    - `downstream_3ss`: `[-150 intronic, +30 exonic]` around `choice.downstream_acceptor_pos`
    - `scalar_struct`: shape `(4,)` float64
      `[has_internal, log1p(alt_exonic_nt), log1p(upstream_intron_nt), log1p(downstream_intron_nt)]`
    """

    upstream_5ss: np.ndarray
    internal_3ss: np.ndarray
    internal_5ss: np.ndarray
    downstream_3ss: np.ndarray
    scalar_struct: np.ndarray


@dataclass(frozen=True)
class SitePairWindows:
    """Paired Choice-0 and Choice-1 multi-anchor windows for one binary splicing site token."""

    site_id: str
    choice_0: SiteChoiceWindows
    choice_1: SiteChoiceWindows

    def swapped(self) -> SitePairWindows:
        """Return copy with `choice_0` and `choice_1` exchanged (`0 <-> 1` label swap)."""
        return SitePairWindows(
            site_id=self.site_id,
            choice_0=self.choice_1,
            choice_1=self.choice_0,
        )


def extract_choice_windows(
    fasta: IndexedFasta,
    chrom: str,
    strand: str,
    choice: SplicingChoicePath,
) -> SiteChoiceWindows:
    """Extract 180-nt multi-anchor one-hot windows for one `SplicingChoicePath` (Safeguard S4).

    Exact 0-based half-open `[start0, end0)` `fetch_oriented(chrom, start0, end0, strand)`
    intervals (`Safeguard S4`):
    - 5' Donor at 0-based last-exonic coordinate `pos` (`[-30 exonic, +150 intronic]`):
      - `"+"` strand: `fetch_oriented(chrom, pos - 29, pos + 151, "+")`
      - `"-"` strand: `fetch_oriented(chrom, pos - 150, pos + 30, "-")`
    - 3' Acceptor at 0-based first-exonic coordinate `pos` (`[-150 intronic, +30 exonic]`):
      - `"+"` strand: `fetch_oriented(chrom, pos - 150, pos + 30, "+")`
      - `"-"` strand: `fetch_oriented(chrom, pos - 29, pos + 151, "-")`
    - `choice.upstream_donor_pos = pos` uses the 5' Donor rule for `upstream_5ss`.
    - `choice.downstream_acceptor_pos = pos` uses the 3' Acceptor rule for `downstream_3ss`.
    - When `choice.internal_segment = (s0, e0)` (`has_internal=True`, `0 <= s0 < e0`):
      - `"+"` strand: `internal_3ss` acceptor at `acc_pos = s0` (`[s0 - 150, s0 + 30)`);
        `internal_5ss` donor at `don_pos = e0 - 1` (`[e0 - 30, e0 + 150)`).
      - `"-"` strand: `internal_3ss` acceptor at `acc_pos = e0 - 1` (`[e0 - 30, e0 + 150)`);
        `internal_5ss` donor at `don_pos = s0` (`[s0 - 150, s0 + 30)`).
    """
    if choice.upstream_intron_nt < 0 or choice.downstream_intron_nt < 0:
        raise ValueError(
            "Intron lengths in SplicingChoicePath must be non-negative, got "
            f"({choice.upstream_intron_nt}, {choice.downstream_intron_nt})."
        )

    up_start, up_end = _donor_interval(choice.upstream_donor_pos, strand)
    up_seq, up_mask = fasta.fetch_oriented(chrom, up_start, up_end, strand)
    upstream_5ss = encode_dna_onehot(up_seq, up_mask)

    down_start, down_end = _acceptor_interval(choice.downstream_acceptor_pos, strand)
    down_seq, down_mask = fasta.fetch_oriented(chrom, down_start, down_end, strand)
    downstream_3ss = encode_dna_onehot(down_seq, down_mask)

    if choice.internal_segment is not None:
        s0, e0 = choice.internal_segment
        if s0 < 0 or s0 >= e0:
            raise ValueError(f"Invalid internal_segment {(s0, e0)}; expected 0 <= s0 < e0.")
        acc_pos = s0 if strand == "+" else (e0 - 1)
        don_pos = (e0 - 1) if strand == "+" else s0
        i3_start, i3_end = _acceptor_interval(acc_pos, strand)
        i3_seq, i3_mask = fasta.fetch_oriented(chrom, i3_start, i3_end, strand)
        internal_3ss = encode_dna_onehot(i3_seq, i3_mask)

        i5_start, i5_end = _donor_interval(don_pos, strand)
        i5_seq, i5_mask = fasta.fetch_oriented(chrom, i5_start, i5_end, strand)
        internal_5ss = encode_dna_onehot(i5_seq, i5_mask)
        has_internal_flag = 1.0
    else:
        internal_3ss = np.zeros((4, ANCHOR_WINDOW_BP), dtype=np.float64)
        internal_5ss = np.zeros((4, ANCHOR_WINDOW_BP), dtype=np.float64)
        has_internal_flag = 0.0

    scalar_struct = np.array(
        [
            has_internal_flag,
            float(np.log1p(choice.alt_exonic_nt)),
            float(np.log1p(choice.upstream_intron_nt)),
            float(np.log1p(choice.downstream_intron_nt)),
        ],
        dtype=np.float64,
    )

    return SiteChoiceWindows(
        upstream_5ss=upstream_5ss,
        internal_3ss=internal_3ss,
        internal_5ss=internal_5ss,
        downstream_3ss=downstream_3ss,
        scalar_struct=scalar_struct,
    )


def extract_site_windows(
    fasta: IndexedFasta,
    site: SplicingSiteToken,
) -> SitePairWindows:
    """Extract paired Choice-0 and Choice-1 `SitePairWindows` for `site`."""
    return SitePairWindows(
        site_id=site.site_id,
        choice_0=extract_choice_windows(fasta, site.chrom, site.strand, site.choice_0),
        choice_1=extract_choice_windows(fasta, site.chrom, site.strand, site.choice_1),
    )


def compute_choice_motif_vector(choice_windows: SiteChoiceWindows) -> np.ndarray:
    """Compute deterministic Tier 0b motif vector in float64 of shape `(D_MOTIF,)` (`24,`)."""
    up5 = np.asarray(choice_windows.upstream_5ss, dtype=np.float64)
    int3 = np.asarray(choice_windows.internal_3ss, dtype=np.float64)
    int5 = np.asarray(choice_windows.internal_5ss, dtype=np.float64)
    down3 = np.asarray(choice_windows.downstream_3ss, dtype=np.float64)
    scalar = np.asarray(choice_windows.scalar_struct, dtype=np.float64)
    has_int = float(scalar[0])

    up_5ss_pwm = float((up5[:, 27:36] * _DONOR_LOG_ODDS).sum())
    up_is_gt = float(np.clip((up5[2, 30] + up5[3, 31] - 1.5) * 2.0, 0.0, 1.0))
    up_is_gc = float(np.clip((up5[2, 30] + up5[1, 31] - 1.5) * 2.0, 0.0, 1.0))
    up_5ss_gt_gc = up_is_gt + up_is_gc

    int_3ss_pwm = has_int * float((int3[:, 130:153] * _ACCEPTOR_LOG_ODDS).sum())
    int_3ss_ppt = has_int * float((int3[1, 130:146] + int3[3, 130:146]).mean())

    int_5ss_pwm = has_int * float((int5[:, 27:36] * _DONOR_LOG_ODDS).sum())
    int_is_gt = float(np.clip((int5[2, 30] + int5[3, 31] - 1.5) * 2.0, 0.0, 1.0))
    int_is_gc = float(np.clip((int5[2, 30] + int5[1, 31] - 1.5) * 2.0, 0.0, 1.0))
    int_5ss_gt_gc = has_int * (int_is_gt + int_is_gc)

    down_3ss_pwm = float((down3[:, 130:153] * _ACCEPTOR_LOG_ODDS).sum())
    down_3ss_ppt = float((down3[1, 130:146] + down3[3, 130:146]).mean())

    exonic_slices = (
        up5[:, :ANCHOR_EXONIC_BP],
        int3[:, ANCHOR_INTRONIC_BP:] * has_int,
        int5[:, :ANCHOR_EXONIC_BP] * has_int,
        down3[:, ANCHOR_INTRONIC_BP:],
    )
    intronic_slices = (
        up5[:, ANCHOR_EXONIC_BP:],
        int3[:, :ANCHOR_INTRONIC_BP] * has_int,
        int5[:, ANCHOR_EXONIC_BP:] * has_int,
        down3[:, :ANCHOR_INTRONIC_BP],
    )

    exonic_valid = max(1.0, sum(float(s.sum()) for s in exonic_slices))
    exonic_gc = sum(float((s[1] + s[2]).sum()) for s in exonic_slices) / exonic_valid

    intronic_valid = max(1.0, sum(float(s.sum()) for s in intronic_slices))
    intronic_gc = sum(float((s[1] + s[2]).sum()) for s in intronic_slices) / intronic_valid

    intron_rbp_counts = sum((_count_rbp_matches_numpy(s) for s in intronic_slices), np.zeros((5,), dtype=np.float64))
    intron_rbp_density = 100.0 * intron_rbp_counts / intronic_valid

    exon_rbp_counts = sum((_count_rbp_matches_numpy(s) for s in exonic_slices), np.zeros((5,), dtype=np.float64))
    exon_rbp_density = 100.0 * exon_rbp_counts / exonic_valid

    vec = np.empty((D_MOTIF,), dtype=np.float64)
    vec[0] = up_5ss_pwm
    vec[1] = up_5ss_gt_gc
    vec[2] = int_3ss_pwm
    vec[3] = int_3ss_ppt
    vec[4] = int_5ss_pwm
    vec[5] = int_5ss_gt_gc
    vec[6] = down_3ss_pwm
    vec[7] = down_3ss_ppt
    vec[8] = exonic_gc
    vec[9] = intronic_gc
    vec[10:15] = intron_rbp_density
    vec[15:20] = exon_rbp_density
    vec[20:24] = scalar
    return vec


class MotifScannerEncoder(nn.Module):
    """Differentiable Tier 0b motif & splice-consensus site encoder `f_theta` in float64."""

    def __init__(self, embed_dim: int = 16, hidden_dim: int = 24) -> None:
        super().__init__()
        if embed_dim <= 0 or hidden_dim <= 0:
            raise ValueError(f"embed_dim and hidden_dim must be positive, got ({embed_dim}, {hidden_dim}).")
        self._embed_dim = int(embed_dim)
        self._hidden_dim = int(hidden_dim)

        self.register_buffer("_donor_log_odds", torch.from_numpy(_DONOR_LOG_ODDS.copy()), persistent=False)
        self.register_buffer("_acceptor_log_odds", torch.from_numpy(_ACCEPTOR_LOG_ODDS.copy()), persistent=False)
        self._rbp_lengths: tuple[int, ...] = tuple(sorted(_RBP_KERNELS_BY_LEN))
        for k_len in self._rbp_lengths:
            kernels, fam_map = _RBP_KERNELS_BY_LEN[k_len]
            self.register_buffer(f"_rbp_kern_{k_len}", torch.from_numpy(kernels.copy()), persistent=False)
            self.register_buffer(f"_rbp_fam_{k_len}", torch.from_numpy(fam_map.copy()), persistent=False)

        self.net = nn.Sequential(
            nn.Linear(D_MOTIF, self._hidden_dim, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(self._hidden_dim, self._embed_dim, dtype=torch.float64),
        )

    @property
    def raw_feature_dim(self) -> int:
        """Dimension of deterministic motif vector (`D_MOTIF == 24`)."""
        return D_MOTIF

    @property
    def embed_dim(self) -> int:
        """Output site embedding dimension."""
        return self._embed_dim

    def _count_rbp_matches_batch(self, seq_batch: torch.Tensor) -> torch.Tensor:
        """Count canonical RBP k-mer matches for a `(N, 4, L)` float64 tensor -> `(N, 5)`."""
        batch_n, _, seq_len = seq_batch.shape
        counts = seq_batch.new_zeros((batch_n, len(_RBP_FAMILIES)))
        for k_len in self._rbp_lengths:
            if seq_len < k_len:
                continue
            kernels = getattr(self, f"_rbp_kern_{k_len}")
            fam_map = getattr(self, f"_rbp_fam_{k_len}")
            conv = F.conv1d(seq_batch, kernels)  # (N, N_k, L - k_len + 1)
            matches = torch.clamp((conv - (float(k_len) - 0.5)) * 2.0, min=0.0, max=1.0).sum(dim=2)
            counts = counts + matches @ fam_map
        return counts

    def extract_raw_features(self, windows_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Compute differentiable `(B, D_MOTIF)` raw motif features matching `compute_choice_motif_vector`."""
        up5 = windows_batch["upstream_5ss"].to(dtype=torch.float64)
        int3 = windows_batch["internal_3ss"].to(dtype=torch.float64)
        int5 = windows_batch["internal_5ss"].to(dtype=torch.float64)
        down3 = windows_batch["downstream_3ss"].to(dtype=torch.float64)
        scalar = windows_batch["scalar_struct"].to(dtype=torch.float64)

        batch_size = up5.shape[0]
        if batch_size == 0:
            return up5.new_zeros((0, D_MOTIF))

        has_int = scalar[:, 0]  # (B,)
        donor_w = self._donor_log_odds
        acc_w = self._acceptor_log_odds

        up_5ss_pwm = (up5[:, :, 27:36] * donor_w.unsqueeze(0)).sum(dim=(1, 2))
        up_is_gt = torch.clamp((up5[:, 2, 30] + up5[:, 3, 31] - 1.5) * 2.0, min=0.0, max=1.0)
        up_is_gc = torch.clamp((up5[:, 2, 30] + up5[:, 1, 31] - 1.5) * 2.0, min=0.0, max=1.0)
        up_5ss_gt_gc = up_is_gt + up_is_gc

        int_3ss_pwm = has_int * (int3[:, :, 130:153] * acc_w.unsqueeze(0)).sum(dim=(1, 2))
        int_3ss_ppt = has_int * (int3[:, 1, 130:146] + int3[:, 3, 130:146]).mean(dim=1)

        int_5ss_pwm = has_int * (int5[:, :, 27:36] * donor_w.unsqueeze(0)).sum(dim=(1, 2))
        int_is_gt = torch.clamp((int5[:, 2, 30] + int5[:, 3, 31] - 1.5) * 2.0, min=0.0, max=1.0)
        int_is_gc = torch.clamp((int5[:, 2, 30] + int5[:, 1, 31] - 1.5) * 2.0, min=0.0, max=1.0)
        int_5ss_gt_gc = has_int * (int_is_gt + int_is_gc)

        down_3ss_pwm = (down3[:, :, 130:153] * acc_w.unsqueeze(0)).sum(dim=(1, 2))
        down_3ss_ppt = (down3[:, 1, 130:146] + down3[:, 3, 130:146]).mean(dim=1)

        mask_int = has_int.view(batch_size, 1, 1)
        exonic_stack = torch.cat(
            [
                up5[:, :, :ANCHOR_EXONIC_BP],
                int3[:, :, ANCHOR_INTRONIC_BP:] * mask_int,
                int5[:, :, :ANCHOR_EXONIC_BP] * mask_int,
                down3[:, :, ANCHOR_INTRONIC_BP:],
            ],
            dim=0,
        )  # (4*B, 4, 30)
        intronic_stack = torch.cat(
            [
                up5[:, :, ANCHOR_EXONIC_BP:],
                int3[:, :, :ANCHOR_INTRONIC_BP] * mask_int,
                int5[:, :, ANCHOR_EXONIC_BP:] * mask_int,
                down3[:, :, :ANCHOR_INTRONIC_BP],
            ],
            dim=0,
        )  # (4*B, 4, 150)

        exonic_4b = exonic_stack.view(4, batch_size, 4, ANCHOR_EXONIC_BP)
        exonic_valid = torch.clamp(exonic_4b.sum(dim=(0, 2, 3)), min=1.0)
        exonic_gc = (exonic_4b[:, :, 1, :] + exonic_4b[:, :, 2, :]).sum(dim=(0, 2)) / exonic_valid

        intronic_4b = intronic_stack.view(4, batch_size, 4, ANCHOR_INTRONIC_BP)
        intronic_valid = torch.clamp(intronic_4b.sum(dim=(0, 2, 3)), min=1.0)
        intronic_gc = (intronic_4b[:, :, 1, :] + intronic_4b[:, :, 2, :]).sum(dim=(0, 2)) / intronic_valid

        intron_rbp = self._count_rbp_matches_batch(intronic_stack).view(4, batch_size, 5).sum(dim=0)
        intron_rbp_density = 100.0 * intron_rbp / intronic_valid.unsqueeze(1)

        exon_rbp = self._count_rbp_matches_batch(exonic_stack).view(4, batch_size, 5).sum(dim=0)
        exon_rbp_density = 100.0 * exon_rbp / exonic_valid.unsqueeze(1)

        return torch.cat(
            [
                torch.stack(
                    [
                        up_5ss_pwm,
                        up_5ss_gt_gc,
                        int_3ss_pwm,
                        int_3ss_ppt,
                        int_5ss_pwm,
                        int_5ss_gt_gc,
                        down_3ss_pwm,
                        down_3ss_ppt,
                        exonic_gc,
                        intronic_gc,
                    ],
                    dim=1,
                ),
                intron_rbp_density,
                exon_rbp_density,
                scalar,
            ],
            dim=1,
        )

    def encode_choice(self, windows_batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Map batched choice windows `(B, ...)` to `f_theta(seq_{g,m,c})` `(B, embed_dim)`."""
        raw = self.extract_raw_features(windows_batch)
        if raw.shape[0] == 0:
            return raw.new_zeros((0, self._embed_dim))
        return self.net(raw)

    def forward(
        self,
        choice_0_batch: dict[str, torch.Tensor],
        choice_1_batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(delta_e, mean_e)` each of shape `(B, embed_dim)` in float64.

        `delta_e = e_1 - e_0` (exact odd symmetry under `0 <-> 1` choice swap) and
        `mean_e = 0.5 * (e_1 + e_0)` (exact even symmetry).
        """
        e0 = self.encode_choice(choice_0_batch)
        e1 = self.encode_choice(choice_1_batch)
        return e1 - e0, 0.5 * (e1 + e0)


# ---------------------------------------------------------------------------
# GeneFeatureBundle, Tier 0a/0b isoform extractors, Day-0 context, collation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GeneFeatureBundle:
    """Complete Tier 0a + Tier 0b features and Day-0 context for one gene in float64."""

    gene_id: str
    tier0a_raw: np.ndarray
    tier0a_centered: np.ndarray
    tier0b_iso_raw: np.ndarray
    tier0b_iso_centered: np.ndarray
    gene_context: np.ndarray
    site_windows: tuple[SitePairWindows, ...]
    site_motif_delta: np.ndarray
    site_motif_mean: np.ndarray


def extract_tier0a_isoform_features(
    isoform_ids: Sequence[str],
    sqanti_rows: Mapping[str, Mapping[str, str]],
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw and within-gene centered `(K_g, 14)` Tier 0a isoform features."""
    if not isoform_ids:
        raise ValueError("isoform_ids must not be empty.")

    if len(sqanti_rows) <= 2048:
        all_row_keys: set[str] = set()
        for row_map in sqanti_rows.values():
            all_row_keys.update(row_map.keys())
        assert_no_leaked_columns(all_row_keys)
    else:
        accessed_keys: set[str] = set()
        for iso_id in isoform_ids:
            if iso_id in sqanti_rows:
                accessed_keys.update(sqanti_rows[iso_id].keys())
        assert_no_leaked_columns(accessed_keys)

    k_g = len(isoform_ids)
    raw = np.zeros((k_g, len(TIER0A_FEATURE_NAMES)), dtype=np.float64)

    for idx, iso_id in enumerate(isoform_ids):
        if iso_id not in sqanti_rows:
            raise KeyError(f"Isoform {iso_id!r} not found in sqanti_rows.")
        row = sqanti_rows[iso_id]

        length = float(row["length"])
        exons = float(row["exons"])
        if not np.isfinite(length) or length <= 0.0:
            raise ValueError(f"Invalid transcript length {row['length']!r} for {iso_id!r}.")
        if not np.isfinite(exons) or exons <= 0.0:
            raise ValueError(f"Invalid exon count {row['exons']!r} for {iso_id!r}.")

        coding_str = row["coding"].strip()
        if coding_str == "coding":
            is_coding = 1.0
            try:
                cds_length = float(row["CDS_length"])
                cds_start = float(row["CDS_start"])
                cds_end = float(row["CDS_end"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Malformed CDS coordinates for coding isoform {iso_id!r}.") from exc
            if (
                not (np.isfinite(cds_length) and np.isfinite(cds_start) and np.isfinite(cds_end))
                or cds_start <= 0.0
                or cds_end < cds_start
                or cds_length <= 0.0
            ):
                raise ValueError(
                    f"Invalid CDS coordinates (CDS_start={cds_start}, CDS_end={cds_end}, "
                    f"CDS_length={cds_length}) for coding isoform {iso_id!r}."
                )
            utr5 = cds_start - 1.0
            utr3 = max(0.0, length - cds_end)
        elif coding_str == "non_coding":
            is_coding = 0.0
            cds_length = 0.0
            utr5 = 0.0
            utr3 = 0.0
        else:
            raise ValueError(f"Unsupported coding value {coding_str!r} for isoform {iso_id!r}.")

        struct_cat = row["structural_category"].strip()
        raw[idx, 0] = np.log(length)
        raw[idx, 1] = np.log(exons)
        raw[idx, 2] = is_coding
        raw[idx, 3] = np.log1p(cds_length)
        raw[idx, 4] = np.log1p(utr5)
        raw[idx, 5] = np.log1p(utr3)
        raw[idx, 6] = _parse_sqanti_bool(row["predicted_NMD"], "predicted_NMD", iso_id)
        raw[idx, 7] = 1.0 if struct_cat == "full-splice_match" else 0.0
        raw[idx, 8] = 1.0 if struct_cat == "incomplete-splice_match" else 0.0
        raw[idx, 9] = 1.0 if struct_cat == "novel_in_catalog" else 0.0
        raw[idx, 10] = 1.0 if struct_cat == "novel_not_in_catalog" else 0.0
        raw[idx, 11] = _parse_sqanti_bool(row["within_CAGE_peak"], "within_CAGE_peak", iso_id)
        raw[idx, 12] = _parse_sqanti_bool(row["within_polyA_site"], "within_polyA_site", iso_id)
        raw[idx, 13] = _parse_sqanti_bool(row["polyA_motif_found"], "polyA_motif_found", iso_id)

    centered = raw - raw.mean(axis=0, keepdims=True)
    centered = centered - centered.mean(axis=0, keepdims=True)
    return raw, centered


def _validate_isoform_structures(structures: Sequence[TranscriptStructure]) -> tuple[str, str, Literal["+", "-"]]:
    """Validate non-empty consistent `TranscriptStructure` sequence and return `(gene_id, chrom, strand)`."""
    if not structures:
        raise ValueError("structures must not be empty.")
    first = structures[0]
    if first.strand not in {"+", "-"}:
        raise ValueError(f"Unsupported strand {first.strand!r} for {first.transcript_id!r}.")
    seen_tx: set[str] = set()
    for tx in structures:
        if tx.transcript_id in seen_tx:
            raise ValueError(f"Duplicate transcript_id {tx.transcript_id!r} in structures.")
        seen_tx.add(tx.transcript_id)
        if tx.gene_id != first.gene_id or tx.chrom != first.chrom or tx.strand != first.strand:
            raise ValueError(
                f"Inconsistent gene metadata in structures: expected {(first.gene_id, first.chrom, first.strand)}, "
                f"got {(tx.gene_id, tx.chrom, tx.strand)} for {tx.transcript_id!r}."
            )
        if not tx.exons:
            raise ValueError(f"Transcript {tx.transcript_id!r} has no exons.")
        prev_end = -1
        for start0, end0 in tx.exons:
            if start0 < 0 or start0 >= end0:
                raise ValueError(f"Invalid exon interval {(start0, end0)} in {tx.transcript_id!r}.")
            if prev_end >= 0 and start0 <= prev_end:
                raise ValueError(f"Overlapping or unsorted exons in {tx.transcript_id!r}: {tx.exons!r}.")
            prev_end = end0
    return first.gene_id, first.chrom, first.strand


def _sequence_stats(seq: str, mask: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Return `(gc_count, valid_count, rbp_counts)` from an oriented sequence and validity mask."""
    oh = encode_dna_onehot(seq, mask)
    gc_sum = float((oh[1] + oh[2]).sum())
    valid_sum = float(oh.sum())
    rbp_counts = _count_rbp_matches_numpy(oh)
    return gc_sum, valid_sum, rbp_counts


def extract_tier0b_isoform_features(
    structures: Sequence[TranscriptStructure],
    fasta: IndexedFasta,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract raw and within-gene centered `(K_g, D_ISO0B)` (`16`) Tier 0b isoform features."""
    _, chrom, strand = _validate_isoform_structures(structures)
    k_g = len(structures)
    raw = np.zeros((k_g, D_ISO0B), dtype=np.float64)

    # Per-gene caches eliminate redundant .fai disk seeks and motif scans across shared exons/junctions.
    exon_cache: dict[tuple[int, int], tuple[str, np.ndarray, float, float]] = {}
    donor_cache: dict[int, tuple[float, float, float, float, np.ndarray]] = {}
    acceptor_cache: dict[int, tuple[float, float, float, float, np.ndarray]] = {}
    short_intron_cache: dict[tuple[int, int], tuple[float, float, np.ndarray]] = {}

    def get_exon(exon: tuple[int, int]) -> tuple[str, np.ndarray, float, float]:
        cached = exon_cache.get(exon)
        if cached is not None:
            return cached
        seq, mask = fasta.fetch_oriented(chrom, exon[0], exon[1], strand)
        oh = encode_dna_onehot(seq, mask)
        gc_sum = float((oh[1] + oh[2]).sum())
        valid_sum = float(oh.sum())
        res = (seq, mask, gc_sum, valid_sum)
        exon_cache[exon] = res
        return res

    def get_donor(pos: int) -> tuple[float, float, float, float, np.ndarray]:
        cached = donor_cache.get(pos)
        if cached is not None:
            return cached
        s0, e0 = _donor_interval(pos, strand)
        seq, mask = fasta.fetch_oriented(chrom, s0, e0, strand)
        oh = encode_dna_onehot(seq, mask)
        pwm = float((oh[:, 27:36] * _DONOR_LOG_ODDS).sum())
        is_gt = float(np.clip((oh[2, 30] + oh[3, 31] - 1.5) * 2.0, 0.0, 1.0))
        flank_oh = oh[:, ANCHOR_EXONIC_BP:]
        flank_gc = float((flank_oh[1] + flank_oh[2]).sum())
        flank_valid = float(flank_oh.sum())
        flank_rbp = _count_rbp_matches_numpy(flank_oh)
        res = (pwm, is_gt, flank_gc, flank_valid, flank_rbp)
        donor_cache[pos] = res
        return res

    def get_acceptor(pos: int) -> tuple[float, float, float, float, np.ndarray]:
        cached = acceptor_cache.get(pos)
        if cached is not None:
            return cached
        s0, e0 = _acceptor_interval(pos, strand)
        seq, mask = fasta.fetch_oriented(chrom, s0, e0, strand)
        oh = encode_dna_onehot(seq, mask)
        pwm = float((oh[:, 130:153] * _ACCEPTOR_LOG_ODDS).sum())
        ppt = float((oh[1, 130:146] + oh[3, 130:146]).mean())
        flank_oh = oh[:, :ANCHOR_INTRONIC_BP]
        flank_gc = float((flank_oh[1] + flank_oh[2]).sum())
        flank_valid = float(flank_oh.sum())
        flank_rbp = _count_rbp_matches_numpy(flank_oh)
        res = (pwm, ppt, flank_gc, flank_valid, flank_rbp)
        acceptor_cache[pos] = res
        return res

    def get_short_intron(span: tuple[int, int]) -> tuple[float, float, np.ndarray]:
        cached = short_intron_cache.get(span)
        if cached is not None:
            return cached
        seq, mask = fasta.fetch_oriented(chrom, span[0], span[1], strand)
        res = _sequence_stats(seq, mask)
        short_intron_cache[span] = res
        return res

    for row_idx, tx in enumerate(structures):
        tx_exons = tx.transcription_ordered_exons()
        exon_seqs: list[str] = []
        exon_masks: list[np.ndarray] = []
        exon_gc_sum = 0.0
        exon_valid_sum = 0.0
        for ex in tx_exons:
            ex_seq, ex_mask, gc_s, val_s = get_exon(ex)
            exon_seqs.append(ex_seq)
            exon_masks.append(ex_mask)
            exon_gc_sum += gc_s
            exon_valid_sum += val_s

        spliced_seq = "".join(exon_seqs)
        spliced_mask = np.concatenate(exon_masks) if len(exon_masks) > 1 else exon_masks[0]
        spliced_oh = encode_dna_onehot(spliced_seq, spliced_mask)
        rbp_counts = _count_rbp_matches_numpy(spliced_oh)

        exon_gc = exon_gc_sum / max(1.0, exon_valid_sum)
        n_introns = len(tx_exons) - 1

        if n_introns == 0:
            raw[row_idx, 6] = exon_gc
            raw[row_idx, 10] = 0.0
            raw[row_idx, 11:16] = 100.0 * rbp_counts / max(1.0, exon_valid_sum)
            continue

        donor_pwms: list[float] = []
        donor_gts: list[float] = []
        acc_pwms: list[float] = []
        acc_ppts: list[float] = []
        intron_lengths: list[int] = []
        intron_gc_sum = 0.0
        intron_valid_sum = 0.0

        for j in range(n_introns):
            up_ex = tx_exons[j]
            dn_ex = tx_exons[j + 1]
            if strand == "+":
                don_pos = up_ex[1] - 1
                acc_pos = dn_ex[0]
                intron_span = (up_ex[1], dn_ex[0])
            else:
                don_pos = up_ex[0]
                acc_pos = dn_ex[1] - 1
                intron_span = (dn_ex[1], up_ex[0])

            intron_len = intron_span[1] - intron_span[0]
            intron_lengths.append(intron_len)

            d_pwm, d_gt, d_fgc, d_fval, d_frbp = get_donor(don_pos)
            a_pwm, a_ppt, a_fgc, a_fval, a_frbp = get_acceptor(acc_pos)
            donor_pwms.append(d_pwm)
            donor_gts.append(d_gt)
            acc_pwms.append(a_pwm)
            acc_ppts.append(a_ppt)

            if intron_len <= 2 * ANCHOR_INTRONIC_BP:
                s_gc, s_val, s_rbp = get_short_intron(intron_span)
                intron_gc_sum += s_gc
                intron_valid_sum += s_val
                rbp_counts = rbp_counts + s_rbp
            else:
                intron_gc_sum += d_fgc + a_fgc
                intron_valid_sum += d_fval + a_fval
                rbp_counts = rbp_counts + d_frbp + a_frbp

        total_valid = max(1.0, exon_valid_sum + intron_valid_sum)
        raw[row_idx, 0] = float(np.mean(donor_pwms))
        raw[row_idx, 1] = float(np.min(donor_pwms))
        raw[row_idx, 2] = float(np.mean(donor_gts))
        raw[row_idx, 3] = float(np.mean(acc_pwms))
        raw[row_idx, 4] = float(np.min(acc_pwms))
        raw[row_idx, 5] = float(np.mean(acc_ppts))
        raw[row_idx, 6] = exon_gc
        raw[row_idx, 7] = intron_gc_sum / max(1.0, intron_valid_sum)
        raw[row_idx, 8] = float(np.log1p(np.median(intron_lengths)))
        raw[row_idx, 9] = float(np.log1p(np.max(intron_lengths)))
        raw[row_idx, 10] = 1.0
        raw[row_idx, 11:16] = 100.0 * rbp_counts / total_valid

    centered = raw - raw.mean(axis=0, keepdims=True)
    centered = centered - centered.mean(axis=0, keepdims=True)
    return raw, centered


def compute_day0_gene_context(record: GeneCohortRecord) -> np.ndarray:
    """Compute 4D Day-0-only gene context vector (`DAY0_GENE_CONTEXT_NAMES`)."""
    k_g = len(record.isoform_ids)
    if k_g < 1:
        raise ValueError(f"Gene {record.gene_id!r} must have at least 1 known isoform.")
    day0_counts = np.asarray(record.day0_pooled_counts, dtype=np.float64)
    if day0_counts.ndim != 1 or not np.isfinite(day0_counts).all() or (day0_counts < 0.0).any():
        raise ValueError(f"Invalid day0_pooled_counts for gene {record.gene_id!r}.")
    n_g0 = float(day0_counts.sum())
    if n_g0 <= 0.0:
        raise ValueError(f"Gene {record.gene_id!r} must have positive Day-0 total count, got {n_g0}.")
    if record.day0_oov_observed_tx_count < 0:
        raise ValueError(
            f"day0_oov_observed_tx_count must be non-negative for {record.gene_id!r}, "
            f"got {record.day0_oov_observed_tx_count}."
        )
    expected_cols = k_g + (1 if record.has_unk else 0)
    if day0_counts.shape[0] != expected_cols:
        raise ValueError(
            f"day0_pooled_counts length {day0_counts.shape[0]} does not match expected {expected_cols} "
            f"for {record.gene_id!r}."
        )

    day0_unk = float(day0_counts[-1]) if record.has_unk else 0.0
    return np.array(
        [
            float(np.log(n_g0)),
            float(np.log(float(k_g))),
            float(np.log1p(float(record.day0_oov_observed_tx_count))),
            day0_unk / n_g0,
        ],
        dtype=np.float64,
    )


def build_gene_feature_bundle(
    record: GeneCohortRecord,
    tokenization: GeneTokenization,
    structures: Sequence[TranscriptStructure],
    sqanti_rows: Mapping[str, Mapping[str, str]],
    fasta: IndexedFasta,
) -> GeneFeatureBundle:
    """Assemble `GeneFeatureBundle` strictly from Day-0 counts and safe sequence/annotations."""
    if record.gene_id != tokenization.gene_id:
        raise ValueError(
            f"Gene ID mismatch between record ({record.gene_id!r}) and tokenization ({tokenization.gene_id!r})."
        )
    if record.isoform_ids != tokenization.isoform_ids:
        raise ValueError(
            f"Isoform ID mismatch between record {record.isoform_ids!r} and tokenization {tokenization.isoform_ids!r}."
        )
    struct_ids = [s.transcript_id for s in structures]
    if struct_ids != list(record.isoform_ids):
        raise ValueError(
            f"TranscriptStructure ordering {struct_ids!r} does not match record.isoform_ids {list(record.isoform_ids)!r}."
        )

    tier0a_raw, tier0a_centered = extract_tier0a_isoform_features(record.isoform_ids, sqanti_rows)
    tier0b_iso_raw, tier0b_iso_centered = extract_tier0b_isoform_features(structures, fasta)
    gene_context = compute_day0_gene_context(record)
    site_windows = tuple(extract_site_windows(fasta, site) for site in tokenization.sites)

    m_g = len(site_windows)
    if m_g == 0:
        site_motif_delta = np.zeros((0, D_MOTIF), dtype=np.float64)
        site_motif_mean = np.zeros((0, D_MOTIF), dtype=np.float64)
    else:
        deltas = []
        means = []
        for pair in site_windows:
            phi0 = compute_choice_motif_vector(pair.choice_0)
            phi1 = compute_choice_motif_vector(pair.choice_1)
            deltas.append(phi1 - phi0)
            means.append(0.5 * (phi1 + phi0))
        site_motif_delta = np.stack(deltas, axis=0).astype(np.float64, copy=False)
        site_motif_mean = np.stack(means, axis=0).astype(np.float64, copy=False)

    return GeneFeatureBundle(
        gene_id=record.gene_id,
        tier0a_raw=tier0a_raw,
        tier0a_centered=tier0a_centered,
        tier0b_iso_raw=tier0b_iso_raw,
        tier0b_iso_centered=tier0b_iso_centered,
        gene_context=gene_context,
        site_windows=site_windows,
        site_motif_delta=site_motif_delta,
        site_motif_mean=site_motif_mean,
    )


def _collate_choice_list(
    choices: Sequence[SiteChoiceWindows],
    target_device: torch.device,
) -> dict[str, torch.Tensor]:
    """Stack a list of `SiteChoiceWindows` into batched float64 tensors on `target_device`."""
    if not choices:
        return {
            "upstream_5ss": torch.zeros((0, 4, ANCHOR_WINDOW_BP), dtype=torch.float64, device=target_device),
            "internal_3ss": torch.zeros((0, 4, ANCHOR_WINDOW_BP), dtype=torch.float64, device=target_device),
            "internal_5ss": torch.zeros((0, 4, ANCHOR_WINDOW_BP), dtype=torch.float64, device=target_device),
            "downstream_3ss": torch.zeros((0, 4, ANCHOR_WINDOW_BP), dtype=torch.float64, device=target_device),
            "scalar_struct": torch.zeros((0, 4), dtype=torch.float64, device=target_device),
        }

    return {
        "upstream_5ss": torch.from_numpy(np.stack([c.upstream_5ss for c in choices], axis=0)).to(
            dtype=torch.float64, device=target_device
        ),
        "internal_3ss": torch.from_numpy(np.stack([c.internal_3ss for c in choices], axis=0)).to(
            dtype=torch.float64, device=target_device
        ),
        "internal_5ss": torch.from_numpy(np.stack([c.internal_5ss for c in choices], axis=0)).to(
            dtype=torch.float64, device=target_device
        ),
        "downstream_3ss": torch.from_numpy(np.stack([c.downstream_3ss for c in choices], axis=0)).to(
            dtype=torch.float64, device=target_device
        ),
        "scalar_struct": torch.from_numpy(np.stack([c.scalar_struct for c in choices], axis=0)).to(
            dtype=torch.float64, device=target_device
        ),
    }


def collate_site_windows(
    sites: Sequence[SitePairWindows],
    *,
    device: torch.device | str = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Collate `SitePairWindows` into `(choice_0_batch, choice_1_batch)` float64 tensor dicts."""
    target_device = torch.device(device)
    c0_list = [s.choice_0 for s in sites]
    c1_list = [s.choice_1 for s in sites]
    return _collate_choice_list(c0_list, target_device), _collate_choice_list(c1_list, target_device)
