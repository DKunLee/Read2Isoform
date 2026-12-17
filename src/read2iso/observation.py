"""Per-read likelihoods from minimap2 transcriptome alignments, reproducing Oarfish 0.11.0 (M6, D8).

Two stages, both per alignment and summed per read and transcript:

- Stage 1: the alignment weight p = exp((AS − AS_best) / 3) after Oarfish's default filters
  (`filter_read`), with the tail-neutral alignment score. Source: Oarfish 0.11.0
  `AlignmentFilters::filter`.
- Stage 2: stage 1 × a logistic coverage value fitted on training reads (`CoverageModel`).
  Source: Oarfish 0.11.0 `oarfish_types.rs:538-658`, `logistic_probability.rs`,
  `normalize_probability.rs`.

Withheld split: `is_withheld` marks about 10% of read names by SHA-256. Fit the coverage model on
training reads only, so withheld reads never change the fit.
"""

import hashlib
import math
import re
import subprocess
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain, groupby
from pathlib import Path

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods

_UNMAPPED = 0x4
_REVERSE = 0x10
_SUPPLEMENTARY = 0x800
_MATCH_SCORE_ONE_PRESETS = frozenset({"map-hifi", "lr:hq", "lr:hqae", "splice:hq", "asm5", "asm10", "asm20"})
_CIGAR_FULL = re.compile(r"(?:\d+[MIDNSHP=X])*")
_CIGAR_OP = re.compile(r"(\d+)([MIDNSHP=X])")
_REF_OPS = frozenset("MDN=X")
_CLIP_OPS = frozenset("SH")
_RUN_MIN = 8
_FULL_BIN = 1 - 1e-9


@dataclass(frozen=True)
class FilterSettings:
    """Oarfish 0.11.0 read and alignment filters (its defaults in alignment mode).

    Attributes:
        min_aligned_len: Minimum reference span of a kept alignment, in bases.
        min_aligned_fraction: Minimum reference span of the best alignment divided by the read length.
        score_threshold: Keep an alignment only if its adjusted score is at least this fraction of the best.
        score_prob_denom: Denominator D of the weight exp((AS − AS_best) / D).
        tail_match_score: minimap2 match score m for the poly-A tail adjustment. None takes m from the
            BAM's minimap2 `@PG` line; 0 turns the adjustment off.
    """

    min_aligned_len: int = 50
    min_aligned_fraction: float = 0.5
    score_threshold: float = 0.95
    score_prob_denom: float = 3.0
    tail_match_score: int | None = None


@dataclass(frozen=True)
class SamRecord:
    """One SAM record, reduced to the fields the filters use.

    Attributes:
        name: QNAME (read name).
        flag: SAM FLAG.
        ref_id: Index of RNAME in the transcript list; -1 for `*`.
        pos: 0-based leftmost mapping position (POS − 1).
        cigar: CIGAR string, `*` if absent.
        seq: SEQ, `*` if absent (minimap2 writes `*` on secondary records).
        score: Value of the AS tag, None if absent.
    """

    name: str
    flag: int
    ref_id: int
    pos: int
    cigar: str
    seq: str
    score: int | None


@dataclass(frozen=True)
class Alignment:
    """One weighted alignment of a kept read to a transcript.

    Attributes:
        transcript: Transcript index (reference id in the BAM header).
        start: 0-based start on the transcript.
        end: 0-based exclusive end on the transcript (start + reference span).
        weight: Stage 1 weight p = exp((AS − AS_best) / score_prob_denom).
    """

    transcript: int
    start: int
    end: int
    weight: float


@dataclass(frozen=True)
class KeptRead:
    """A read that passed the filters, with its kept alignments.

    Attributes:
        name: Read name.
        alignments: Kept alignments in file order.
    """

    name: str
    alignments: tuple[Alignment, ...]


@dataclass
class DiscardCounts:
    """Counts of reads and records seen by `read_bam`.

    Read level: `reads` = `no_mapping` + `no_valid_aln` + `aln_frac` + `kept`.
    Record level: `supplementary`, `short`, `low_score` count records, not reads.
    """

    reads: int = 0
    no_mapping: int = 0
    no_valid_aln: int = 0
    aln_frac: int = 0
    kept: int = 0
    supplementary: int = 0
    short: int = 0
    low_score: int = 0

    def count_read(self, reason: str) -> None:
        """Count one read under its filter outcome.

        Args:
            reason: One of "kept", "no_mapping", "no_valid_aln", "aln_frac".

        Raises:
            ValueError: `reason` is not a read outcome.
        """
        match reason:
            case "kept":
                self.kept += 1
            case "no_mapping":
                self.no_mapping += 1
            case "no_valid_aln":
                self.no_valid_aln += 1
            case "aln_frac":
                self.aln_frac += 1
            case _:
                raise ValueError(f"unknown read outcome {reason!r}")
        self.reads += 1


@dataclass(frozen=True)
class BamAlignments:
    """Filtered alignments of one minimap2 transcriptome BAM.

    Attributes:
        transcripts: Transcript names in reference-id order.
        lengths: Transcript lengths (int64), same order as `transcripts`.
        reads: Kept reads only, in file order.
        discards: Read and record counts.
        match_score: minimap2 match score used for the tail adjustment; 0 when off.
    """

    transcripts: tuple[str, ...]
    lengths: np.ndarray
    reads: tuple[KeptRead, ...]
    discards: DiscardCounts
    match_score: int


@dataclass(frozen=True)
class CoverageModel:
    """Logistic coverage probabilities per transcript bin (stage 2).

    Attributes:
        lengths: Transcript lengths (int64), indexed by transcript id.
        bin_width: Target bin width in bases; each transcript uses ceil(L / bin_width) equal bins.
        bin_probs: Per transcript, the probability P_b of each bin. Zeros for transcripts with no training alignment.
    """

    lengths: np.ndarray
    bin_width: int
    bin_probs: tuple[np.ndarray, ...]

    @classmethod
    def fit(
        cls,
        reads: Iterable[KeptRead],
        lengths: np.ndarray,
        bin_width: int = 100,
        growth_rate: float = 2.0,
    ) -> "CoverageModel":
        """Fit the coverage model on the given reads, which must be training reads only.

        Args:
            reads: Kept training reads.
            lengths: Transcript lengths, indexed by transcript id.
            bin_width: Target bin width in bases.
            growth_rate: Steepness of the logistic in (E − c_b) / E.

        Returns:
            The fitted model.
        """
        lengths = np.asarray(lengths, dtype=np.int64)
        counts = [np.zeros(_nbins(int(n), bin_width)) for n in lengths]
        total_weight = np.zeros(len(lengths), dtype=np.int64)
        for read in reads:
            for aln in read.alignments:
                for b, frac in _evidence_bins(aln.start, aln.end, int(lengths[aln.transcript]), bin_width):
                    counts[aln.transcript][b] += frac
                total_weight[aln.transcript] += 1
        probs = tuple(_logistic_probs(counts[t], int(total_weight[t]), growth_rate) for t in range(len(lengths)))
        return cls(lengths=lengths, bin_width=bin_width, bin_probs=probs)

    def value(self, transcript: int, start: int, end: int) -> float:
        """Coverage value of one alignment: the overlap-weighted mean of P_b over its evidence bins.

        Args:
            transcript: Transcript id.
            start: 0-based start on the transcript.
            end: 0-based exclusive end on the transcript.

        Returns:
            The value in (0, 1), or 0.5 if the alignment has no evidence bins. 0.0 for a transcript
            with no training alignment, so callers must handle a zero value.
        """
        bins = _evidence_bins(start, end, int(self.lengths[transcript]), self.bin_width)
        total = sum(frac for _, frac in bins)
        if total <= 0.0:
            return 0.5
        probs = self.bin_probs[transcript]
        return float(sum(frac * probs[b] for b, frac in bins) / total)

    def has_support(self, transcript: int) -> bool:
        """Return True iff `transcript` has positive training-partition coverage support.

        Args:
            transcript: 0-based transcript id in `[0, len(self.bin_probs))`.

        Returns:
            True when `any(self.bin_probs[transcript] > 0.0)`, False when untrained (all-zero bins).

        Raises:
            IndexError: `transcript < 0` or `transcript >= len(self.bin_probs)`.
        """
        if isinstance(transcript, bool) or transcript < 0 or transcript >= len(self.bin_probs):
            raise IndexError(f"transcript index {transcript} out of range [0, {len(self.bin_probs)})")
        return bool(np.any(self.bin_probs[transcript] > 0.0))


def minimap2_match_score(command_line: str) -> int:
    """Return the minimap2 match score m used by the tail adjustment.

    `-A <int>` (or `-A<int>`) sets m. Without `-A`, m is 1 for the presets map-hifi, lr:hq, lr:hqae,
    splice:hq, asm5, asm10, asm20 (`-x <preset>`, `-x<preset>`, or bundled as `-ax <preset>`), else 2.
    The last occurrence wins, as in getopt.

    Args:
        command_line: The minimap2 command line, as in the `CL` field of the `@PG` header line.

    Returns:
        The match score.

    Raises:
        ValueError: `-A` has no integer value.
    """
    tokens = command_line.split()
    match_value: int | None = None
    preset: str | None = None
    for i, token in enumerate(tokens):
        if len(token) < 2 or not token.startswith("-") or token.startswith("--"):
            continue
        letters = token[1:]
        for j, letter in enumerate(letters):
            if letter not in "Ax":
                continue
            value = letters[j + 1 :] or (tokens[i + 1] if i + 1 < len(tokens) else "")
            if letter == "A":
                match_value = int(value)
            else:
                preset = value
            break
    if match_value is not None:
        return match_value
    return 1 if preset in _MATCH_SCORE_ONE_PRESETS else 2


def terminal_run(seq: str, base: str = "A") -> int:
    """Return the length of a run of `base` at the start of `seq`, tolerating sparse other bases.

    Walks `seq` from its first character. n counts the characters seen, including the current one.
    A character equal to `base` (after upper-casing) sets the run end to n. Any other character adds
    one error, and the walk stops when errors × 10 > max(n, 10). Callers pass the read reversed to
    measure a run at its end.

    Args:
        seq: Bases to walk.
        base: Base of the run, upper case.

    Returns:
        The run length, or 0 if it is shorter than 8.
    """
    best = 0
    errors = 0
    for n, char in enumerate(seq, start=1):
        if char.upper() == base:
            best = n
        else:
            errors += 1
            if errors * 10 > max(n, 10):
                break
    return best if best >= _RUN_MIN else 0


def filter_read(
    records: Sequence[SamRecord], settings: FilterSettings, match_score: int
) -> tuple[tuple[Alignment, ...], str]:
    """Apply Oarfish's read filters and weights to the records of one read.

    Record-level counts (`supplementary`, `short`, `low_score`) are not returned; `read_bam` keeps them.

    Args:
        records: All records of one read, in file order.
        settings: Filter settings.
        match_score: minimap2 match score m for the tail adjustment; 0 turns it off.

    Returns:
        The kept alignments (empty unless the outcome is "kept") and the outcome: "kept", "no_mapping"
        (no mapped record), "no_valid_aln" (nothing kept or best score ≤ 0), or "aln_frac" (best
        alignment covers too little of the read).

    Raises:
        ValueError: A mapped record has no AS tag, or a CIGAR string is malformed.
    """
    return _filter_read(records, settings, match_score, DiscardCounts())


def _filter_read(
    records: Sequence[SamRecord], settings: FilterSettings, match_score: int, counts: DiscardCounts
) -> tuple[tuple[Alignment, ...], str]:
    read_len = next((len(rec.seq) for rec in records if rec.seq != "*"), 0)
    tail = _tail_run(records, match_score)
    best = -math.inf
    fraction = 0.0
    has_mapped = False
    kept: list[tuple[SamRecord, int, int]] = []
    for rec in records:
        if rec.flag & _UNMAPPED:
            continue
        has_mapped = True
        if rec.score is None:
            raise ValueError(f"read {rec.name!r}: mapped record has no AS tag")
        if rec.flag & _SUPPLEMENTARY:
            counts.supplementary += 1
            continue
        ops = _cigar_ops(rec.cigar)
        span = _ref_span(ops)
        if span < settings.min_aligned_len:
            counts.short += 1
            continue
        score = _adjusted_score(rec.score, rec.flag, _clip_right(ops), tail, match_score)
        kept.append((rec, score, span))
        if score > best:
            best = score
            fraction = span / read_len if read_len else 0.0
    if not kept or best <= 0:
        return (), ("no_valid_aln" if has_mapped else "no_mapping")
    if fraction < settings.min_aligned_fraction:
        return (), "aln_frac"
    alignments = []
    for rec, score, span in kept:
        if score / best < settings.score_threshold:
            counts.low_score += 1
            continue
        weight = math.exp((score - best) / settings.score_prob_denom)
        alignments.append(Alignment(transcript=rec.ref_id, start=rec.pos, end=rec.pos + span, weight=weight))
    return tuple(alignments), "kept"


def _tail_run(records: Sequence[SamRecord], match_score: int) -> tuple[int, int]:
    """Return (n, strand bit) of the poly-A tail of the first SEQ-bearing record; (0, 0) when off."""
    if match_score <= 0:
        return 0, 0
    first = next((rec for rec in records if rec.seq != "*"), None)
    if first is None:
        return 0, 0
    return terminal_run(first.seq[::-1]), first.flag & _REVERSE


def _adjusted_score(score: int, flag: int, clip_right: int, tail: tuple[int, int], match_score: int) -> int:
    n, strand = tail
    if n == 0 or (flag & _REVERSE) != strand:
        return score
    return score - match_score * max(0, n - clip_right)


def _cigar_ops(cigar: str) -> list[tuple[int, str]]:
    if cigar == "*":
        return []
    if _CIGAR_FULL.fullmatch(cigar) is None:
        raise ValueError(f"malformed CIGAR {cigar!r}")
    return [(int(n), op) for n, op in _CIGAR_OP.findall(cigar)]


def _ref_span(ops: Sequence[tuple[int, str]]) -> int:
    return sum(n for n, op in ops if op in _REF_OPS)


def _clip_right(ops: Sequence[tuple[int, str]]) -> int:
    if ops and ops[-1][1] in _CLIP_OPS:
        return ops[-1][0]
    return 0


def is_withheld(read_name: str, split_seed: int = 0) -> bool:
    """Return True if the read belongs to the withheld 10% (G9).

    Args:
        read_name: Read name.
        split_seed: Seed of the split.

    Returns:
        True when the first 8 bytes of SHA-256("<split_seed>:<read_name>") (big-endian) are divisible by 10.
    """
    digest = hashlib.sha256(f"{split_seed}:{read_name}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 10 == 0


def _nbins(length: int, bin_width: int) -> int:
    return -(-length // bin_width)


def _evidence_bins(start: int, end: int, length: int, bin_width: int) -> list[tuple[int, float]]:
    """Return (bin, fraction) for the evidence bins of [start, end) on a transcript of `length`.

    Fraction is the overlap divided by the bin width. The last overlapped bin is dropped when it is
    partly covered and some other overlapped bin is fully covered.
    """
    nbins = _nbins(length, bin_width)
    width = length / nbins
    s = min(max(start, 0), length)
    e = min(max(end, 0), length)
    first = min(math.floor(s / width), nbins - 1)
    last = min(max(math.ceil(e / width), first + 1), nbins)
    overlaps: list[tuple[int, float]] = []
    for b in range(first, last):
        bin_start = b * width
        bin_end = min((b + 1) * width, length)
        overlap = min(e, bin_end) - max(s, bin_start)
        if overlap > 0:
            overlaps.append((b, overlap / (bin_end - bin_start)))
    if overlaps and overlaps[-1][1] < _FULL_BIN and any(frac >= _FULL_BIN for _, frac in overlaps):
        return overlaps[:-1]
    return overlaps


def _logistic_probs(counts: np.ndarray, total_weight: int, growth_rate: float) -> np.ndarray:
    """Return P_b for one transcript from its evidence counts and total alignment weight."""
    if total_weight == 0:
        return np.zeros(counts.shape)
    smoothed = (counts + total_weight / 100.0).astype(np.float32)
    total = float(smoothed.sum(dtype=np.float64))
    if total <= 1e-8:
        return np.zeros(counts.shape)
    mean = total / counts.size
    with np.errstate(over="ignore"):
        probs = 1.0 / (1.0 + np.exp(-growth_rate * (mean - smoothed.astype(np.float64)) / mean))
    return np.clip(probs, 1e-8, 0.99999)


def _read_entries(read: KeptRead, coverage: CoverageModel | None) -> dict[int, float]:
    """Sum one read's alignment terms per transcript: p (stage 1) or p × coverage value (stage 2)."""
    entries: dict[int, float] = {}
    for aln in read.alignments:
        term = aln.weight if coverage is None else aln.weight * coverage.value(aln.transcript, aln.start, aln.end)
        entries[aln.transcript] = entries.get(aln.transcript, 0.0) + term
    return entries


def _positive_entries(read: KeptRead, entries: dict[int, float]) -> dict[int, float]:
    positive = {t: v for t, v in entries.items() if v > 0.0}
    if not positive:
        raise ValueError(f"read {read.name!r} has zero likelihood for every transcript considered")
    return positive


def _csr(rows: list[int], cols: list[int], data: list[float], shape: tuple[int, int]) -> sparse.csr_array:
    matrix = sparse.csr_array(
        (np.array(data, dtype=np.float64), (np.array(rows, dtype=np.int64), np.array(cols, dtype=np.int64))),
        shape=shape,
    )
    matrix.sort_indices()
    return matrix


def transcriptome_likelihoods(
    reads: Sequence[KeptRead], coverage: CoverageModel | None = None
) -> tuple[sparse.csr_array, np.ndarray]:
    """Build the read × transcript likelihood matrix over all transcripts with an alignment.

    Args:
        reads: Kept reads, one row each, in order.
        coverage: None for stage 1; a fitted model for stage 2.

    Returns:
        The R × T matrix and the column → transcript id array (sorted, int64).

    Raises:
        ValueError: A read has zero likelihood for every transcript (for example, stage 2 with only
            transcripts unseen in training).
    """
    columns = np.array(sorted({aln.transcript for read in reads for aln in read.alignments}), dtype=np.int64)
    column_of = {int(t): j for j, t in enumerate(columns)}
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    for i, read in enumerate(reads):
        for t, value in _positive_entries(read, _read_entries(read, coverage)).items():
            rows.append(i)
            cols.append(column_of[t])
            data.append(value)
    return _csr(rows, cols, data, (len(reads), len(columns))), columns


@dataclass(frozen=True)
class GeneLikelihoods:
    """Per-gene likelihood records and read bookkeeping for one sample.

    Attributes:
        records: One `ReadLikelihoods` per gene, in `gene_isoforms` order (R may be 0), with shape
            `(R_g, K_g)` when `include_unk=False` or `(R_g, K_g + 1)` when `include_unk=True`.
        read_names: Gene id → read names in row order.
        leaks: Gene id → 4-key dict with keys `reads` (emitted rows), `leak_same_gene` (rows with an
            alignment to an unmodeled same-gene transcript), `leak_other_gene` (rows with an alignment
            to a transcript of another gene or of unknown gene `""`), and `zero_coverage` (stage 2
            without fallback: reads not made rows because every modeled alignment has coverage value 0).
        fallback_reads: Gene id → count of emitted rows that used Protocol P1 whole-read Stage-1
            fallback (`0` when `coverage is None` or `stage1_fallback=False`).
        unk_reads: Gene id → `{"unk_only": int, "unk_shared": int}` counting emitted rows hitting only
            `UNK` vs. hitting both active `Isoform` columns and `UNK` (`0` when `include_unk=False`).
    """

    records: list[ReadLikelihoods]
    read_names: dict[str, list[str]]
    leaks: dict[str, dict[str, int]]
    fallback_reads: dict[str, int] = field(default_factory=dict)
    unk_reads: dict[str, dict[str, int]] = field(default_factory=dict)


def _validate_gene_likelihoods_inputs(
    n_transcripts: int,
    gene_isoforms: dict[str, list[int]],
    transcript_gene: Sequence[str],
    coverage: CoverageModel | None,
    include_unk: bool,
    unk_weights: Sequence[float] | np.ndarray | None,
    unk_pseudocount: float,
) -> tuple[float, np.ndarray | None]:
    if isinstance(unk_pseudocount, bool):
        raise ValueError("unk_pseudocount must be a finite non-negative float, not bool")
    alpha_unk = float(unk_pseudocount)
    if not math.isfinite(alpha_unk) or alpha_unk < 0.0:
        raise ValueError(f"unk_pseudocount must be finite and >= 0, got {unk_pseudocount}")

    w_arr: np.ndarray | None = None
    if not include_unk and unk_weights is not None:
        raise ValueError("unk_weights requires include_unk=True")
    if include_unk and unk_weights is not None:
        raw_w = np.asarray(unk_weights)
        if raw_w.dtype == np.bool_ or raw_w.ndim != 1 or raw_w.shape[0] != n_transcripts:
            raise ValueError(
                f"unk_weights must be a 1D non-bool sequence of length {n_transcripts}, "
                f"got shape {raw_w.shape} dtype {raw_w.dtype}"
            )
        w_arr = np.asarray(raw_w, dtype=np.float64)
        if not np.all(np.isfinite(w_arr)) or np.any(w_arr < 0.0):
            raise ValueError("unk_weights must contain only finite non-negative values")

    if coverage is not None and (len(coverage.lengths) != n_transcripts or len(coverage.bin_probs) != n_transcripts):
        raise ValueError(
            f"coverage length mismatch: expected {n_transcripts} transcripts, "
            f"got lengths={len(coverage.lengths)} bin_probs={len(coverage.bin_probs)}"
        )

    for gene, isoforms in gene_isoforms.items():
        if len(isoforms) == 0:
            raise ValueError(f"gene {gene!r} has an empty isoform list")
        if len(set(isoforms)) != len(isoforms):
            raise ValueError(f"gene {gene!r} lists an isoform more than once")
        for t in isoforms:
            if isinstance(t, bool) or t < 0 or t >= n_transcripts:
                raise ValueError(f"gene {gene!r}: transcript index {t} out of range [0, {n_transcripts})")
            if include_unk and transcript_gene[t] != gene:
                raise ValueError(
                    f"gene {gene!r}: isoform transcript {t} has transcript_gene={transcript_gene[t]!r}"
                )

    return alpha_unk, w_arr


def _build_gene_models(
    gene_isoforms: dict[str, list[int]],
    transcript_gene: Sequence[str],
    include_unk: bool,
    w_arr: np.ndarray | None,
    alpha_unk: float,
) -> tuple[dict[str, dict[int, int]], dict[str, dict[int, float]], dict[str, set[int]], dict[int, list[str]]]:
    same_gene_transcripts: dict[str, list[int]] = {}
    if include_unk:
        for j, g in enumerate(transcript_gene):
            if g != "":
                same_gene_transcripts.setdefault(g, []).append(j)

    column_of: dict[str, dict[int, int]] = {}
    omega_by_gene: dict[str, dict[int, float]] = {}
    modeled_set: dict[str, set[int]] = {}
    candidate_genes: dict[int, list[str]] = {}

    for gene, isoforms in gene_isoforms.items():
        column_of[gene] = {t: j for j, t in enumerate(isoforms)}
        omega_set = set(isoforms)
        omega_g: dict[int, float] = {}
        if include_unk:
            u_g = [j for j in same_gene_transcripts.get(gene, ()) if j not in omega_set]
            if u_g:
                w_g = sum(float(w_arr[j]) for j in u_g) if w_arr is not None else 0.0
                denom = w_g + alpha_unk
                if denom > 0.0:
                    pseudo_each = alpha_unk / len(u_g)
                    for j in u_g:
                        w_j = float(w_arr[j]) if w_arr is not None else 0.0
                        omega_g[j] = (w_j + pseudo_each) / denom
                else:
                    uniform = 1.0 / len(u_g)
                    for j in u_g:
                        omega_g[j] = uniform
            modeled = omega_set | {j for j, wgt in omega_g.items() if wgt > 0.0}
        else:
            modeled = omega_set

        omega_by_gene[gene] = omega_g
        modeled_set[gene] = modeled
        for t in modeled:
            candidate_genes.setdefault(t, []).append(gene)

    return column_of, omega_by_gene, modeled_set, candidate_genes


def gene_likelihoods(
    reads: Sequence[KeptRead],
    gene_isoforms: dict[str, list[int]],
    transcript_gene: Sequence[str],
    sample_id: str,
    time: float,
    replicate: int,
    coverage: CoverageModel | None = None,
    *,
    include_unk: bool = False,
    unk_weights: Sequence[float] | np.ndarray | None = None,
    unk_pseudocount: float = 1.0,
    stage1_fallback: bool = False,
) -> GeneLikelihoods:
    """Build one `ReadLikelihoods` per gene from the reads' alignments to its isoforms (and optional UNK pool).

    A read is a row of a gene if it has at least one positive-likelihood alignment to that gene's modeled
    candidate set (`gene_isoforms[g]`, plus positive-weight same-gene out-of-vocabulary transcripts `U_g`
    when `include_unk=True`). Alignments outside the modeled set are counted in `leaks`. When `coverage`
    is provided and `stage1_fallback=True` (Protocol Mode P1), any read hitting an unsupported active
    candidate in gene `g` falls back across the entire row of `(read, g)` to Stage-1 alignment weights.

    Args:
        reads: Kept reads in sample order.
        gene_isoforms: Gene id → ordered list of `K_g >= 1` active isoform transcript ids.
        transcript_gene: Length-`T` sequence mapping each transcript id to its `gene_id` (`""` if unknown).
        sample_id: Sample identifier for the output records.
        time: Sampling time for the output records.
        replicate: Replicate index for the output records.
        coverage: None for Stage 1; a fitted `CoverageModel` for Stage 2.
        include_unk: When True, append column `K_g` pooling same-gene transcripts outside `gene_isoforms[g]`.
        unk_weights: Optional length-`T` non-negative expected read-count weights (`num_reads = N_0 * pi_0`)
            used to weight transcripts within `U_g` when `include_unk=True` (must be None when False).
        unk_pseudocount: Non-negative total symmetric pseudo-weight added uniformly across `U_g` (`>= 0.0`).
        stage1_fallback: When True and `coverage is not None`, apply Protocol Mode P1 whole-read Stage-1
            fallback whenever any aligned active candidate of gene `g` lacks coverage support.

    Returns:
        `GeneLikelihoods` holding per-gene `records`, `read_names`, `leaks`, `fallback_reads`, and `unk_reads`.

    Raises:
        ValueError: Invalid `gene_isoforms`, out-of-range transcript ids, invalid `unk_weights` or
            `unk_pseudocount`, `transcript_gene` mismatch under `include_unk=True`, or `coverage` length mismatch.
    """
    n_transcripts = len(transcript_gene)
    alpha_unk, w_arr = _validate_gene_likelihoods_inputs(
        n_transcripts, gene_isoforms, transcript_gene, coverage, include_unk, unk_weights, unk_pseudocount
    )
    column_of, omega_by_gene, modeled_set, candidate_genes = _build_gene_models(
        gene_isoforms, transcript_gene, include_unk, w_arr, alpha_unk
    )

    row_names: dict[str, list[str]] = {gene: [] for gene in gene_isoforms}
    row_entries: dict[str, list[dict[int, float]]] = {gene: [] for gene in gene_isoforms}
    leaks: dict[str, dict[str, int]] = {
        gene: {"reads": 0, "leak_same_gene": 0, "leak_other_gene": 0, "zero_coverage": 0}
        for gene in gene_isoforms
    }
    fallback_reads: dict[str, int] = dict.fromkeys(gene_isoforms, 0)
    unk_reads: dict[str, dict[str, int]] = {gene: {"unk_only": 0, "unk_shared": 0} for gene in gene_isoforms}

    for read in reads:
        e1: dict[int, float] = {}
        for aln in read.alignments:
            t = aln.transcript
            if isinstance(t, bool) or t < 0 or t >= n_transcripts:
                raise ValueError(f"read {read.name!r}: transcript index {t} out of range [0, {n_transcripts})")
            w = aln.weight
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"read {read.name!r}: alignment weight must be finite and > 0, got {w}")
            e1[t] = e1.get(t, 0.0) + w

        hit_genes = dict.fromkeys(g for t in e1 for g in candidate_genes.get(t, ()))
        if not hit_genes:
            continue

        e2: dict[int, float] | None = None
        if coverage is not None:
            e2 = {}
            for aln in read.alignments:
                t = aln.transcript
                if t in candidate_genes:
                    e2[t] = e2.get(t, 0.0) + aln.weight * coverage.value(t, aln.start, aln.end)

        for gene in hit_genes:
            modeled = modeled_set[gene]
            t_rg = [t for t in e1 if t in modeled]
            if coverage is None:
                chosen = e1
            elif not stage1_fallback:
                assert e2 is not None
                chosen = e2
                if all(chosen[t] <= 0.0 for t in t_rg):
                    leaks[gene]["zero_coverage"] += 1
                    continue
            else:
                assert e2 is not None
                if all(coverage.has_support(t) and e2[t] > 0.0 for t in t_rg):
                    chosen = e2
                else:
                    chosen = e1
                    fallback_reads[gene] += 1

            isoform_col = column_of[gene]
            omega_g = omega_by_gene[gene]
            row_dict: dict[int, float] = {}
            has_active = False
            a_unk = 0.0
            for t in t_rg:
                val = chosen[t]
                if val <= 0.0:
                    continue
                if t in isoform_col:
                    row_dict[isoform_col[t]] = val
                    has_active = True
                elif include_unk and t in omega_g:
                    a_unk += omega_g[t] * val
            if include_unk and a_unk > 0.0:
                row_dict[len(gene_isoforms[gene])] = a_unk

            row_names[gene].append(read.name)
            row_entries[gene].append(row_dict)
            leaks[gene]["reads"] += 1
            outside = [t for t in e1 if t not in modeled]
            if any(transcript_gene[t] == gene for t in outside):
                leaks[gene]["leak_same_gene"] += 1
            if any(transcript_gene[t] != gene for t in outside):
                leaks[gene]["leak_other_gene"] += 1
            if include_unk and a_unk > 0.0:
                if has_active:
                    unk_reads[gene]["unk_shared"] += 1
                else:
                    unk_reads[gene]["unk_only"] += 1

    records = []
    n_extra = 1 if include_unk else 0
    for gene, isoforms in gene_isoforms.items():
        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        for i, entries in enumerate(row_entries[gene]):
            for j, value in entries.items():
                rows.append(i)
                cols.append(j)
                data.append(value)
        matrix = _csr(rows, cols, data, (len(row_names[gene]), len(isoforms) + n_extra))
        records.append(ReadLikelihoods(gene_id=gene, sample_id=sample_id, time=time, replicate=replicate, a=matrix))
    return GeneLikelihoods(
        records=records,
        read_names=row_names,
        leaks=leaks,
        fallback_reads=fallback_reads,
        unk_reads=unk_reads,
    )


def read_bam(path: Path, settings: FilterSettings = FilterSettings()) -> BamAlignments:  # noqa: B008
    """Filter and weight every read of a minimap2 transcriptome BAM.

    Records are grouped by consecutive read name, in minimap2 output order. The BAM is streamed
    through `samtools view -h`.

    Args:
        path: BAM file of minimap2 transcriptome alignments.
        settings: Filter settings.

    Returns:
        The transcripts, the kept reads, the discard counts, and the match score used.

    Raises:
        RuntimeError: `samtools view` exits with an error.
        ValueError: A record has an RNAME missing from the header, a mapped record has no AS tag,
            or a CIGAR is malformed.
    """
    with _samtools_view(path) as lines:
        header, body = _split_header(lines)
        transcripts, lengths, minimap2_pg = _parse_header(header)
        match_score = _resolve_match_score(settings, minimap2_pg)
        ref_index = {name: i for i, name in enumerate(transcripts)}
        records = (_parse_record(line, ref_index) for line in body)
        counts = DiscardCounts()
        kept: list[KeptRead] = []
        for _, group in groupby(records, key=lambda rec: rec.name):
            group_records = list(group)
            alignments, reason = _filter_read(group_records, settings, match_score, counts)
            counts.count_read(reason)
            if reason == "kept":
                kept.append(KeptRead(name=group_records[0].name, alignments=alignments))
    return BamAlignments(
        transcripts=tuple(transcripts),
        lengths=np.array(lengths, dtype=np.int64),
        reads=tuple(kept),
        discards=counts,
        match_score=match_score,
    )


@contextmanager
def _samtools_view(path: Path) -> Iterator[Iterator[str]]:
    """Yield the text lines of `samtools view -h <path>`, streamed."""
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(["samtools", "view", "-h", str(path)], stdout=subprocess.PIPE, stderr=err, text=True)
        assert proc.stdout is not None
        try:
            yield proc.stdout
        finally:
            proc.stdout.close()
            proc.wait()
        if proc.returncode != 0:
            err.seek(0)
            detail = err.read().decode(errors="replace").strip()
            raise RuntimeError(f"samtools view failed for {path} (exit {proc.returncode}): {detail}")


def _split_header(lines: Iterator[str]) -> tuple[list[str], Iterator[str]]:
    header: list[str] = []
    for line in lines:
        if not line.startswith("@"):
            return header, chain([line], lines)
        header.append(line.rstrip("\n"))
    return header, iter(())


def _tags(fields: Iterable[str]) -> dict[str, str]:
    return dict(field.split(":", 1) for field in fields if ":" in field)


def _parse_header(header: Sequence[str]) -> tuple[list[str], list[int], dict[str, str] | None]:
    """Return transcript names, lengths, and the first minimap2 `@PG` tags (None if absent)."""
    names: list[str] = []
    lengths: list[int] = []
    minimap2_pg: dict[str, str] | None = None
    for line in header:
        fields = line.split("\t")
        if fields[0] == "@SQ":
            tags = _tags(fields[1:])
            names.append(tags["SN"])
            lengths.append(int(tags["LN"]))
        elif fields[0] == "@PG" and minimap2_pg is None:
            tags = _tags(fields[1:])
            if tags.get("ID") == "minimap2" or tags.get("PN") == "minimap2":
                minimap2_pg = tags
    return names, lengths, minimap2_pg


def _resolve_match_score(settings: FilterSettings, minimap2_pg: dict[str, str] | None) -> int:
    if settings.tail_match_score is not None:
        return settings.tail_match_score
    if minimap2_pg is None:
        return 0
    command_line = minimap2_pg.get("CL")
    if command_line is None:
        return 2
    return minimap2_match_score(command_line)


def _parse_record(line: str, ref_index: dict[str, int]) -> SamRecord:
    fields = line.rstrip("\n").split("\t")
    rname = fields[2]
    if rname == "*":
        ref_id = -1
    elif rname in ref_index:
        ref_id = ref_index[rname]
    else:
        raise ValueError(f"read {fields[0]!r}: RNAME {rname!r} is not in the @SQ header")
    score = next((int(tag[len("AS:i:") :]) for tag in fields[11:] if tag.startswith("AS:i:")), None)
    return SamRecord(
        name=fields[0],
        flag=int(fields[1]),
        ref_id=ref_id,
        pos=int(fields[3]) - 1,
        cigar=fields[5],
        seq=fields[9],
        score=score,
    )
