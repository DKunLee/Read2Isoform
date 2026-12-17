"""Sequence-level simulator of ONT direct-cDNA-like reads for M6 (ROADMAP M6; plan task 18).

Per gene: a noise-free trajectory π(t) (`trajectories.py`) and per-sample truth
π_s = softmax(log π(t_s) + u_s), u_s ~ N(0, σ_s² I) (`simulate.per_sample_truth`). Per sample s,
n_s ~ Poisson(min(depth, depth_cap)) reads are drawn; read isoform k ~ π_s. For a read from isoform k
of length ℓ, in transcript coordinates [b, e):

- 3' end gap g ~ q(g) ∝ (1 − η)^g on g = 0…g_max; e = ℓ − g.
- 5' start: X ~ Geometric(ρ) on {1, 2, …}, ρ = 1/truncation_mean. If X < e, b = e − X (truncated).
  Otherwise the read is full length and b = τ ~ Uniform{0…τ_max} (missing 5' bases). The start law
  t(b | e) = h(e − b)·[b ≥ 1] + S(e)·[b ≤ τ_max]/(τ_max + 1), with h(x) = ρ(1 − ρ)^(x−1) and
  S(x) = (1 − ρ)^(x−1), sums to 1 over b = 0…e − 1.
- Template = transcript[b:e] + poly(A) of length Uniform{polya_min…polya_max}; reverse-complemented with
  probability rc_fraction. Per template base: deleted with probability del_rate, else substituted with
  probability sub_rate; after each template base, one uniform base is inserted with probability ins_rate.

Oracle (exact likelihood of the read's genomic span): a_rk = q(ℓ_k − e_k) · t(b_k | e_k) when the read's
genomic positions equal the positions of a contiguous interval [b_k, e_k) of isoform k, else 0. Strand,
poly(A) and error terms are the same for every compatible isoform, so they are left out.

Randomness: one `default_rng([seed, …])` stream per (gene, purpose), one per sample for the read shuffle,
and one for the role and outlier draws. Changing depth leaves trajectories and replicate noise unchanged.
"""

import csv
import gzip
import hashlib
import json
import re
import tomllib
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from functools import cached_property
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods, save_dataset
from read2iso.simulate import _git_provenance, _valid_weights, allocate, per_sample_truth
from read2iso.switches import count_switches, min_pairwise_gap, switch_labels
from read2iso.trajectories import FAMILIES, GENERATORS, Trajectory, generate_borderline, generate_main

BASES = "ACGT"
_BASE_BYTES = np.frombuffer(BASES.encode("ascii"), dtype=np.uint8)
_BASE_CODE = np.full(256, -1, dtype=np.int64)
_BASE_CODE[_BASE_BYTES] = np.arange(4)
_COMPLEMENT = str.maketrans("ACGT", "TGCA")
_TX_RE = re.compile(r'transcript_id "([^"]+)"')

# Stream layout: [seed, _GLOBAL, sub] for the role and outlier draws, [seed, _GENE, g, purpose]
# per gene, [seed, _SHUFFLE, s] per sample. The gene purposes match simulate.py.
_GLOBAL, _ROLE_STREAM, _OUTLIER_STREAM = 0, 0, 1
_GENE, _TRAJECTORY, _NOISE, _READS = 1, 0, 2, 3
_SHUFFLE = 2

_READ_COLUMNS = (
    "read_id", "sample_id", "gene_id", "isoform_index", "transcript_id", "row", "strand", "start", "end",
    "end_gap", "full_length", "five_prime_fuzz", "polya_len", "n_sub", "n_ins", "n_del", "read_len",
)


def _rng(seed: int, *path: int) -> np.random.Generator:
    return np.random.default_rng([seed, *path])


@dataclass(frozen=True)
class ReadModel:
    """Read-generation model; every field is validated in `__post_init__`.

    Attributes:
        end_gap_decay: η, geometric decay of the 3' end gap, 0 < η < 1.
        end_gap_max: g_max, largest 3' end gap, ≥ 0.
        truncation_mean: 1/ρ, mean 5' truncation distance, > 1.
        five_prime_fuzz: τ_max, largest count of missing 5' bases in a full-length read, ≥ 0.
        polya_min: Smallest poly(A) length, ≥ 0.
        polya_max: Largest poly(A) length, ≥ polya_min.
        rc_fraction: Probability that a read is reverse-complemented, in [0, 1].
        sub_rate: Substitution probability per kept template base, in [0, 1).
        ins_rate: Insertion probability per template base, in [0, 1).
        del_rate: Deletion probability per template base, in [0, 1).
    """

    end_gap_decay: float
    end_gap_max: int
    truncation_mean: float
    five_prime_fuzz: int
    polya_min: int
    polya_max: int
    rc_fraction: float
    sub_rate: float
    ins_rate: float
    del_rate: float

    def __post_init__(self) -> None:
        checks = [
            (0 < self.end_gap_decay < 1, "0 < end_gap_decay < 1"),
            (self.end_gap_max >= 0, "end_gap_max ≥ 0"),
            (self.truncation_mean > 1, "truncation_mean > 1"),
            (self.five_prime_fuzz >= 0, "five_prime_fuzz ≥ 0"),
            (self.polya_min >= 0, "polya_min ≥ 0"),
            (self.polya_max >= self.polya_min, "polya_max ≥ polya_min"),
            (0 <= self.rc_fraction <= 1, "0 ≤ rc_fraction ≤ 1"),
            (0 <= self.sub_rate < 1, "0 ≤ sub_rate < 1"),
            (0 <= self.ins_rate < 1, "0 ≤ ins_rate < 1"),
            (0 <= self.del_rate < 1, "0 ≤ del_rate < 1"),
        ]
        failed = [msg for ok, msg in checks if not ok]
        if failed:
            raise ValueError("invalid read model: " + "; ".join(failed))

    @property
    def _rho(self) -> float:
        return 1.0 / self.truncation_mean

    def end_gap_pmf(self) -> np.ndarray:
        """q(g) ∝ (1 − η)^g for g = 0…g_max, normalized (length g_max + 1)."""
        weights = (1.0 - self.end_gap_decay) ** np.arange(self.end_gap_max + 1)
        return weights / weights.sum()

    def start_pmf(self, e: int) -> np.ndarray:
        """t(b | e) for b = 0…e − 1; sums to 1.

        Raises:
            ValueError: e < five_prime_fuzz + 1.
        """
        return self._start_terms(np.arange(e), e)

    def span_likelihood(self, b: int, e: int, length: int) -> float:
        """q(length − e) · t(b | e) for a span [b, e) of an isoform of `length`; 0.0 outside the model.

        Raises:
            ValueError: e < five_prime_fuzz + 1 for a span inside the 3' gap range (start law undefined).
        """
        gap = length - e
        if not (0 <= gap <= self.end_gap_max and 0 <= b < e <= length):
            return 0.0
        return float(self.end_gap_pmf()[gap] * self._start_terms(np.array([b]), e)[0])

    def _start_terms(self, b: np.ndarray, e: int) -> np.ndarray:
        if e < self.five_prime_fuzz + 1:
            raise ValueError(f"start law needs e ≥ five_prime_fuzz + 1 = {self.five_prime_fuzz + 1}, got e = {e}")
        rho = self._rho
        truncated = np.where(b >= 1, rho * (1.0 - rho) ** (e - b - 1), 0.0)
        full = np.where(b <= self.five_prime_fuzz, (1.0 - rho) ** (e - 1) / (self.five_prime_fuzz + 1), 0.0)
        return truncated + full


@dataclass(frozen=True)
class ReadSimConfig:
    """Read simulator settings, read from the `[readsim]` table of a TOML file.

    Attributes:
        times: Sampling times, ≥ 3 strictly increasing values.
        replicates: Replicate samples per time, ≥ 1.
        delta_sim: Switch threshold δ_sim, 0 < δ < 1.
        replicate_sd: Replicate noise SD σ on the logit scale, ≥ 0.
        outlier_fraction: Fraction of samples with inflated noise, in [0, 1].
        outlier_sd_scale: Noise multiplier for outlier samples, ≥ 1.
        borderline_fraction: Fraction of genes drawn as borderline crossings, in [0, 1].
        families: Trajectory family weights (non-negative, positive sum).
        generators: Trajectory generator weights (non-negative, positive sum).
        depth_cap: Cap on the gene mean count before the Poisson read draw, > 0.
        read_model: Read-generation model.
    """

    times: tuple[float, ...]
    replicates: int
    delta_sim: float
    replicate_sd: float
    outlier_fraction: float
    outlier_sd_scale: float
    borderline_fraction: float
    families: dict[str, float]
    generators: dict[str, float]
    depth_cap: float
    read_model: ReadModel

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=np.float64)
        checks = [
            (t.size >= 3 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0), "times: ≥ 3 strictly increasing values"),
            (self.replicates >= 1, "replicates ≥ 1"),
            (0 < self.delta_sim < 1, "0 < delta_sim < 1"),
            (self.replicate_sd >= 0, "replicate_sd ≥ 0"),
            (0 <= self.outlier_fraction <= 1, "0 ≤ outlier_fraction ≤ 1"),
            (self.outlier_sd_scale >= 1, "outlier_sd_scale ≥ 1"),
            (0 <= self.borderline_fraction <= 1, "0 ≤ borderline_fraction ≤ 1"),
            (set(self.families) <= set(FAMILIES) and _valid_weights(self.families), f"families: non-negative weights over {FAMILIES}, positive sum"),
            (set(self.generators) <= set(GENERATORS) and _valid_weights(self.generators), f"generators: non-negative weights over {GENERATORS}, positive sum"),
            (self.depth_cap > 0, "depth_cap > 0"),
        ]
        failed = [msg for ok, msg in checks if not ok]
        if failed:
            raise ValueError("invalid read simulation config: " + "; ".join(failed))

    @classmethod
    def from_dict(cls, d: dict) -> "ReadSimConfig":
        d = dict(d)
        rm = d["read_model"]
        d["read_model"] = ReadModel(
            end_gap_decay=float(rm["end_gap_decay"]),
            end_gap_max=int(rm["end_gap_max"]),
            truncation_mean=float(rm["truncation_mean"]),
            five_prime_fuzz=int(rm["five_prime_fuzz"]),
            polya_min=int(rm["polya_min"]),
            polya_max=int(rm["polya_max"]),
            rc_fraction=float(rm["rc_fraction"]),
            sub_rate=float(rm["sub_rate"]),
            ins_rate=float(rm["ins_rate"]),
            del_rate=float(rm["del_rate"]),
        )
        d["times"] = tuple(float(t) for t in d["times"])
        d["replicates"] = int(d["replicates"])
        for key in ("delta_sim", "replicate_sd", "outlier_fraction", "outlier_sd_scale", "borderline_fraction", "depth_cap"):
            d[key] = float(d[key])
        d["families"] = {str(k): float(v) for k, v in d["families"].items()}
        d["generators"] = {str(k): float(v) for k, v in d["generators"].items()}
        return cls(**d)

    @classmethod
    def from_toml(cls, path: str | Path) -> "ReadSimConfig":
        with open(path, "rb") as f:
            return cls.from_dict(tomllib.load(f)["readsim"])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["times"] = list(self.times)
        return d


@dataclass(frozen=True)
class Isoform:
    """One isoform: genomic exons and its sequence in transcript orientation.

    Attributes:
        transcript_id: Transcript identifier.
        strand: '+' or '-'. Transcript positions run 5'→3' along this strand.
        exons: (start, end) per exon, 1-based inclusive, sorted ascending, non-overlapping.
        sequence: Transcript sequence, 5'→3'.
    """

    transcript_id: str
    strand: str
    exons: tuple[tuple[int, int], ...]
    sequence: str

    def __post_init__(self) -> None:
        problems = []
        if self.strand not in ("+", "-"):
            problems.append(f"strand must be '+' or '-', got {self.strand!r}")
        if not self.exons:
            problems.append("no exons")
        if any(s > e for s, e in self.exons):
            problems.append("exon with start > end")
        if any(nxt[0] <= prev[1] for prev, nxt in zip(self.exons, self.exons[1:], strict=False)):
            problems.append("exons unsorted or overlapping")
        if len(self.sequence) != self.length:
            problems.append(f"sequence length {len(self.sequence)} != exon length {self.length}")
        if problems:
            raise ValueError(f"isoform {self.transcript_id!r}: " + "; ".join(problems))

    @property
    def length(self) -> int:
        return sum(e - s + 1 for s, e in self.exons)

    @cached_property
    def _transcript_coords(self) -> np.ndarray:
        """Genomic coordinate of each transcript position, in transcript order."""
        if self.strand == "+":
            parts = [np.arange(s, e + 1, dtype=np.int64) for s, e in self.exons]
        else:
            parts = [np.arange(e, s - 1, -1, dtype=np.int64) for s, e in reversed(self.exons)]
        return np.concatenate(parts)

    @cached_property
    def _index_of(self) -> dict[int, int]:
        return {int(g): i for i, g in enumerate(self._transcript_coords)}

    def genomic_positions(self, b: int, e: int) -> np.ndarray:
        """Genomic coordinates of transcript positions b…e − 1 (0-based from the 5' end), in transcript order.

        Raises:
            ValueError: not 0 ≤ b < e ≤ length.
        """
        if not 0 <= b < e <= self.length:
            raise ValueError(f"need 0 ≤ b < e ≤ {self.length}, got b={b}, e={e}")
        return self._transcript_coords[b:e].copy()

    def locate(self, positions: np.ndarray) -> tuple[int, int] | None:
        """(b, e) with `positions` equal to `genomic_positions(b, e)`, or None.

        The first position fixes b uniquely, because genomic coordinates within an isoform are unique.
        """
        pos = np.asarray(positions, dtype=np.int64)
        if pos.ndim != 1 or pos.size == 0:
            return None
        b = self._index_of.get(int(pos[0]))
        if b is None or b + pos.size > self.length:
            return None
        e = b + pos.size
        if not np.array_equal(self._transcript_coords[b:e], pos):
            return None
        return b, e


@dataclass(frozen=True)
class Gene:
    """A gene and its isoforms (all on one strand of one sequence).

    Attributes:
        gene_id: Gene identifier.
        seqid: Chromosome or contig name shared by all isoforms.
        isoforms: Isoforms in gene-set order; K = len(isoforms).
        depth: Gene mean count from the gene set, before the depth cap.
    """

    gene_id: str
    seqid: str
    isoforms: tuple[Isoform, ...]
    depth: float


def load_genes(gene_set: Path, gff: Path, transcripts: Path) -> list[Gene]:
    """Load the genes of a gene-set TSV, with exons from a GTF-style GFF and sequences from a FASTA.

    The GFF may be gzip-compressed (`.gz`). The FASTA is read as a stream and only the isoforms of the
    gene set are kept. Sequences are upper-cased.

    Returns:
        Genes in gene-set row order, isoforms in `isoform_ids` order.

    Raises:
        ValueError: an isoform has no exons or no sequence, a gene's isoforms differ in seqid or
            strand, a sequence length differs from the exon length, a sequence has non-ACGT characters,
            or the gene-set row is malformed.
    """
    rows = _read_gene_set(gene_set)
    wanted = {tx for _, _, ids in rows for tx in ids}
    exon_lines = _read_exon_lines(gff, wanted)
    sequences = _read_sequences(transcripts, wanted)
    return [_build_gene(gene_id, depth, ids, exon_lines, sequences) for gene_id, depth, ids in rows]


def _read_gene_set(path: Path) -> list[tuple[str, float, tuple[str, ...]]]:
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            ids = tuple(x.strip() for x in row["isoform_ids"].split(","))
            if not all(ids):
                raise ValueError(f"gene {row['gene_id']}: empty isoform id in {row['isoform_ids']!r}")
            if len(ids) != int(row["n_isoforms"]):
                raise ValueError(f"gene {row['gene_id']}: {len(ids)} isoform ids but n_isoforms = {row['n_isoforms']}")
            rows.append((row["gene_id"], float(row["mean_count"]), ids))
    return rows


def _read_exon_lines(path: Path, wanted: set[str]) -> dict[str, list[tuple[str, str, int, int]]]:
    """(seqid, strand, start, end) of every exon line of the wanted transcripts."""
    opener = gzip.open if path.suffix == ".gz" else open
    found: dict[str, list[tuple[str, str, int, int]]] = {}
    with opener(path, "rt") as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.rstrip("\n").split("\t")
            if len(cols) != 9 or cols[2] != "exon":
                continue
            match = _TX_RE.search(cols[8])
            if match and match.group(1) in wanted:
                found.setdefault(match.group(1), []).append((cols[0], cols[6], int(cols[3]), int(cols[4])))
    return found


def _read_sequences(path: Path, wanted: set[str]) -> dict[str, str]:
    """Sequence of each wanted FASTA record; the record id is the first whitespace token of the header."""
    parts: dict[str, list[str]] = {}
    current: list[str] | None = None
    with open(path) as f:
        for line in f:
            if line.startswith(">"):
                name = (line[1:].split() or [""])[0]
                if name in wanted:
                    if name in parts:
                        raise ValueError(f"{path}: duplicate record {name!r}")
                    current = parts.setdefault(name, [])
                else:
                    current = None
            elif current is not None:
                current.append(line.strip())
    return {name: "".join(chunks).upper() for name, chunks in parts.items()}


def _build_gene(gene_id: str, depth: float, ids: tuple[str, ...], exon_lines: dict, sequences: dict[str, str]) -> Gene:
    for tx in ids:
        if tx not in exon_lines:
            raise ValueError(f"gene {gene_id}: isoform {tx} has no exons in the GFF")
        if tx not in sequences:
            raise ValueError(f"gene {gene_id}: isoform {tx} has no sequence in the transcript FASTA")
    lines = [line for tx in ids for line in exon_lines[tx]]
    seqids = {seqid for seqid, _, _, _ in lines}
    strands = {strand for _, strand, _, _ in lines}
    if len(seqids) != 1 or len(strands) != 1:
        raise ValueError(f"gene {gene_id}: isoforms differ in seqid or strand (seqids {sorted(seqids)}, strands {sorted(strands)})")
    strand = strands.pop()
    isoforms = []
    for tx in ids:
        seq = sequences[tx]
        bad = set(seq) - set(BASES)
        if bad:
            raise ValueError(f"gene {gene_id}: transcript {tx} sequence has non-ACGT characters {sorted(bad)}")
        exons = tuple(sorted((s, e) for _, _, s, e in exon_lines[tx]))
        isoforms.append(Isoform(tx, strand, exons, seq))
    return Gene(gene_id, seqids.pop(), tuple(isoforms), depth)


def oracle_row(gene: Gene, positions: np.ndarray, model: ReadModel) -> np.ndarray:
    """Oracle likelihoods of one read over the K isoforms of `gene` (length K).

    Entry k is `model.span_likelihood(b_k, e_k, length_k)` where (b_k, e_k) = isoform k's `locate(positions)`;
    0.0 when the positions are not a contiguous span of isoform k.
    """
    row = np.zeros(len(gene.isoforms))
    for k, iso in enumerate(gene.isoforms):
        span = iso.locate(positions)
        if span is not None:
            row[k] = model.span_likelihood(span[0], span[1], iso.length)
    return row


def mutate(rng: np.random.Generator, template: str, model: ReadModel) -> tuple[str, int, int, int]:
    """Apply deletions, substitutions and insertions to a template (vectorized).

    Returns:
        (read, n_sub, n_ins, n_del).

    Raises:
        ValueError: the template has a character other than A, C, G, T.
    """
    codes = _BASE_CODE[np.frombuffer(template.encode("ascii"), dtype=np.uint8)]
    if np.any(codes < 0):
        raise ValueError("template has characters other than A, C, G, T")
    n = codes.size
    deleted = rng.random(n) < model.del_rate
    substituted = ~deleted & (rng.random(n) < model.sub_rate)
    codes = np.where(substituted, (codes + rng.integers(1, 4, size=n)) % 4, codes)
    inserted = rng.random(n) < model.ins_rate
    inserted_codes = rng.integers(0, 4, size=n)
    keep = np.stack([~deleted, inserted], axis=1).ravel()
    emitted = np.stack([codes, inserted_codes], axis=1).ravel()[keep]
    read = _BASE_BYTES[emitted].tobytes().decode("ascii")
    return read, int(substituted.sum()), int(inserted.sum()), int(deleted.sum())


@dataclass(frozen=True)
class _Read:
    """One simulated read; its id is assigned after the per-sample shuffle."""

    sample_id: str
    gene_id: str
    isoform_index: int
    transcript_id: str
    row: int
    strand: str
    start: int
    end: int
    end_gap: int
    full_length: bool
    five_prime_fuzz: int | None
    polya_len: int
    n_sub: int
    n_ins: int
    n_del: int
    sequence: str
    oracle: np.ndarray


@dataclass(frozen=True)
class _GeneDraw:
    """One gene's trajectory, sample truth, switch labels and simulated reads."""

    family: str
    generator: str
    borderline: bool
    traj: Trajectory
    pi_t: np.ndarray
    u: np.ndarray
    pi_s: np.ndarray
    switch_labels: np.ndarray
    n_switches: int
    switch_labels_oracle: np.ndarray
    n_switches_oracle: int
    min_gap: float
    depth: float
    depth_used: float
    reads: list[list[_Read]]


@dataclass(frozen=True)
class SimResult:
    """Output of `simulate_reads`.

    Attributes:
        records: Oracle records, gene-major then sample order.
        n_isoforms: Gene id → K.
        truth: Truth arrays (see `write_dataset` for their meaning); padded to K_max with NaN, '' or False.
        fastq: Sample id → [(read id, sequence)] in file order.
        read_table: One dict per read, keys as `_READ_COLUMNS`.
    """

    records: list[ReadLikelihoods]
    n_isoforms: dict[str, int]
    truth: dict[str, np.ndarray]
    fastq: dict[str, list[tuple[str, str]]]
    read_table: list[dict]


def _gene_roles(cfg: ReadSimConfig, n_genes: int, seed: int) -> list[tuple[str, str, bool]]:
    """(family, generator, borderline) per gene; counts from the config, order shuffled by the seed."""
    n_border = int(round(cfg.borderline_fraction * n_genes))
    roles = []
    for gen, n in allocate(cfg.generators, n_border, GENERATORS).items():
        roles += [("borderline", gen, True)] * n
    for fam, n_fam in allocate(cfg.families, n_genes - n_border, FAMILIES).items():
        for gen, n in allocate(cfg.generators, n_fam, GENERATORS).items():
            roles += [(fam, gen, False)] * n
    order = _rng(seed, _GLOBAL, _ROLE_STREAM).permutation(len(roles))
    return [roles[i] for i in order]


def _check_genes(cfg: ReadSimConfig, genes: list[Gene]) -> None:
    if not genes:
        raise ValueError("genes is empty")
    ids = [g.gene_id for g in genes]
    if len(set(ids)) != len(ids):
        raise ValueError("gene ids must be unique")
    short = [g.gene_id for g in genes if len(g.isoforms) < 2]
    if short:
        raise ValueError(f"genes with fewer than 2 isoforms (switch labels need K ≥ 2): {short[:5]}")
    limit = cfg.read_model.end_gap_max + cfg.read_model.five_prime_fuzz + 1
    too_short = [iso.transcript_id for g in genes for iso in g.isoforms if iso.length < limit]
    if too_short:
        raise ValueError(f"isoforms shorter than end_gap_max + five_prime_fuzz + 1 = {limit}: {too_short[:5]}")


def _trajectory(cfg: ReadSimConfig, times: np.ndarray, g: int, seed: int, k: int, role: tuple[str, str, bool]) -> Trajectory:
    family, generator, borderline = role
    rng = _rng(seed, _GENE, g, _TRAJECTORY)
    if borderline:
        return generate_borderline(rng, times, k, generator, cfg.delta_sim)
    return generate_main(rng, times, k, family, generator, cfg.delta_sim)


def _draw_read(rng: np.random.Generator, model: ReadModel, gene: Gene, k: int, sample_id: str, row: int,
               end_gap_pmf: np.ndarray) -> _Read:
    iso = gene.isoforms[k]
    end_gap = int(rng.choice(end_gap_pmf.size, p=end_gap_pmf))
    e = iso.length - end_gap
    x = int(rng.geometric(model._rho))
    if x < e:
        start, full_length, fuzz = e - x, False, None
    else:
        fuzz = int(rng.integers(0, model.five_prime_fuzz + 1))
        start, full_length = fuzz, True
    polya_len = int(rng.integers(model.polya_min, model.polya_max + 1))
    template = iso.sequence[start:e] + "A" * polya_len
    rc = bool(rng.random() < model.rc_fraction)
    if rc:
        template = template.translate(_COMPLEMENT)[::-1]
    read, n_sub, n_ins, n_del = mutate(rng, template, model)
    if not read:
        raise RuntimeError(f"empty read from {iso.transcript_id} of gene {gene.gene_id} in sample {sample_id}")
    return _Read(
        sample_id=sample_id, gene_id=gene.gene_id, isoform_index=k, transcript_id=iso.transcript_id, row=row,
        strand="-" if rc else "+", start=start, end=e, end_gap=end_gap, full_length=full_length,
        five_prime_fuzz=fuzz, polya_len=polya_len, n_sub=n_sub, n_ins=n_ins, n_del=n_del, sequence=read,
        oracle=oracle_row(gene, iso.genomic_positions(start, e), model),
    )


def _simulate_gene_reads(cfg: ReadSimConfig, gene: Gene, g: int, seed: int, sample_ids: list[str], pi_s: np.ndarray) -> list[list[_Read]]:
    """Reads of one gene: one list per sample, in generation order."""
    model = cfg.read_model
    rng = _rng(seed, _GENE, g, _READS)
    depth = min(gene.depth, cfg.depth_cap)
    end_gap_pmf = model.end_gap_pmf()
    k = len(gene.isoforms)
    per_sample = []
    for s, sample_id in enumerate(sample_ids):
        n = int(rng.poisson(depth))
        labels = rng.choice(k, size=n, p=pi_s[s])
        reads: list[_Read] = []
        for label in labels:
            reads.append(_draw_read(rng, model, gene, int(label), sample_id, len(reads), end_gap_pmf))
        per_sample.append(reads)
    return per_sample


def _draw_gene(cfg: ReadSimConfig, gene: Gene, g: int, seed: int, role: tuple[str, str, bool], times: np.ndarray,
               sample_time_index: np.ndarray, noise_sd: np.ndarray, sample_ids: list[str]) -> _GeneDraw:
    family, generator, borderline = role
    k = len(gene.isoforms)
    n_t, n_rep, delta = times.size, cfg.replicates, cfg.delta_sim
    traj = _trajectory(cfg, times, g, seed, k, role)
    pi_t = traj.at(times)
    u = _rng(seed, _GENE, g, _NOISE).normal(size=(len(sample_ids), k)) * noise_sd[:, None]
    pi_s = per_sample_truth(pi_t[sample_time_index], u)
    # oracle reference: labels from the replicate-averaged true π_s (samples are time-major)
    pi_oracle = pi_s.reshape(n_t, n_rep, k).mean(axis=1)
    return _GeneDraw(
        family=family, generator=generator, borderline=borderline, traj=traj, pi_t=pi_t, u=u, pi_s=pi_s,
        switch_labels=switch_labels(pi_t, delta), n_switches=count_switches(pi_t, delta),
        switch_labels_oracle=switch_labels(pi_oracle, delta), n_switches_oracle=count_switches(pi_oracle, delta),
        min_gap=min_pairwise_gap(pi_t), depth=gene.depth, depth_used=min(gene.depth, cfg.depth_cap),
        reads=_simulate_gene_reads(cfg, gene, g, seed, sample_ids, pi_s),
    )


def _record(gene: Gene, sample_id: str, time: float, replicate: int, reads: list[_Read]) -> ReadLikelihoods:
    k = len(gene.isoforms)
    dense = np.array([r.oracle for r in reads], dtype=np.float64).reshape(len(reads), k)
    return ReadLikelihoods(gene.gene_id, sample_id, time, replicate, sparse.csr_array(dense))


def _table_row(read_id: str, r: _Read) -> dict:
    return {
        "read_id": read_id, "sample_id": r.sample_id, "gene_id": r.gene_id, "isoform_index": r.isoform_index,
        "transcript_id": r.transcript_id, "row": r.row, "strand": r.strand, "start": r.start, "end": r.end,
        "end_gap": r.end_gap, "full_length": r.full_length, "five_prime_fuzz": r.five_prime_fuzz,
        "polya_len": r.polya_len, "n_sub": r.n_sub, "n_ins": r.n_ins, "n_del": r.n_del, "read_len": len(r.sequence),
    }


def _name_reads(seed: int, sample_ids: list[str], draws: list[_GeneDraw]) -> tuple[dict[str, list[tuple[str, str]]], list[dict]]:
    """Per sample: shuffle the reads of all genes and assign ids `{sample_id}_{i:07d}` in shuffled order."""
    fastq: dict[str, list[tuple[str, str]]] = {}
    read_table: list[dict] = []
    for s, sample_id in enumerate(sample_ids):
        pooled = [r for draw in draws for r in draw.reads[s]]
        order = _rng(seed, _SHUFFLE, s).permutation(len(pooled))
        fastq[sample_id] = []
        for i, j in enumerate(order):
            read = pooled[j]
            read_id = f"{sample_id}_{i:07d}"
            fastq[sample_id].append((read_id, read.sequence))
            read_table.append(_table_row(read_id, read))
    return fastq, read_table


def _pad_stack(arrays: list[np.ndarray], trailing: tuple[int, ...], fill, dtype) -> np.ndarray:
    """Stack per-gene arrays; each array fills the leading corner of a `(len(arrays), *trailing)` block."""
    out = np.full((len(arrays), *trailing), fill, dtype=dtype)
    for g, a in enumerate(arrays):
        out[(g, *(slice(0, n) for n in a.shape))] = a
    return out


def _assemble_truth(genes: list[Gene], draws: list[_GeneDraw], times: np.ndarray, sample_ids: list[str],
                    sample_time_index: np.ndarray, sample_replicate: np.ndarray, is_outlier: np.ndarray) -> dict[str, np.ndarray]:
    k_max = max(len(g.isoforms) for g in genes)
    n_t, n_s = times.size, len(sample_ids)
    id_width = max(len(iso.transcript_id) for g in genes for iso in g.isoforms)
    return {
        "times": times,
        "sample_id": np.array(sample_ids),
        "sample_time_index": sample_time_index,
        "sample_replicate": sample_replicate,
        "sample_is_outlier": is_outlier,
        "gene_id": np.array([g.gene_id for g in genes]),
        "n_isoforms": np.array([len(g.isoforms) for g in genes], dtype=np.int64),
        "isoform_ids": _pad_stack([np.array([iso.transcript_id for iso in g.isoforms]) for g in genes], (k_max,), "", f"<U{id_width}"),
        "isoform_length": _pad_stack([np.array([iso.length for iso in g.isoforms], dtype=np.float64) for g in genes], (k_max,), np.nan, np.float64),
        "family": np.array([d.family for d in draws]),
        "generator": np.array([d.generator for d in draws]),
        "borderline": np.array([d.borderline for d in draws], dtype=bool),
        "shape_family": np.array([d.traj.family for d in draws]),
        "traj_shape": np.array([d.traj.shape for d in draws]),
        "traj_start": _pad_stack([d.traj.start for d in draws], (k_max,), np.nan, np.float64),
        "traj_end": _pad_stack([d.traj.end for d in draws], (k_max,), np.nan, np.float64),
        "traj_center": np.array([d.traj.center for d in draws], dtype=np.float64),
        "traj_width": np.array([d.traj.width for d in draws], dtype=np.float64),
        "pi_traj": _pad_stack([d.pi_t for d in draws], (n_t, k_max), np.nan, np.float64),
        "pi_sample": _pad_stack([d.pi_s for d in draws], (n_s, k_max), np.nan, np.float64),
        "noise_u": _pad_stack([d.u for d in draws], (n_s, k_max), np.nan, np.float64),
        "switch_labels": _pad_stack([d.switch_labels for d in draws], (n_t - 1, k_max, k_max), False, bool),
        "n_switches": np.array([d.n_switches for d in draws], dtype=np.int64),
        "switch_labels_oracle": _pad_stack([d.switch_labels_oracle for d in draws], (n_t - 1, k_max, k_max), False, bool),
        "n_switches_oracle": np.array([d.n_switches_oracle for d in draws], dtype=np.int64),
        "min_gap": np.array([d.min_gap for d in draws], dtype=np.float64),
        "depth": np.array([d.depth for d in draws], dtype=np.float64),
        "depth_used": np.array([d.depth_used for d in draws], dtype=np.float64),
        "n_reads": np.array([[len(reads) for reads in d.reads] for d in draws], dtype=np.int64),
    }


def simulate_reads(cfg: ReadSimConfig, genes: list[Gene], seed: int) -> SimResult:
    """Simulate reads, their FASTQ sequences, truth tables and oracle likelihood records.

    Args:
        cfg: Read simulator settings.
        genes: Genes with their isoforms; K ≥ 2 each, unique gene ids.
        seed: Seed for every random stream.

    Raises:
        ValueError: invalid genes, or an isoform too short for the read model's 3' gap and 5' fuzz.
        RuntimeError: a simulated read has no bases after mutation.
    """
    _check_genes(cfg, genes)
    times = np.asarray(cfg.times, dtype=np.float64)
    n_t, n_rep = times.size, cfg.replicates
    sample_time_index = np.repeat(np.arange(n_t), n_rep)
    sample_replicate = np.tile(np.arange(n_rep), n_t)
    sample_ids = [f"t{i}_r{r}" for i, r in zip(sample_time_index, sample_replicate, strict=True)]
    n_s = len(sample_ids)
    is_outlier = np.zeros(n_s, dtype=bool)
    n_out = int(round(cfg.outlier_fraction * n_s))
    is_outlier[_rng(seed, _GLOBAL, _OUTLIER_STREAM).choice(n_s, size=n_out, replace=False)] = True
    noise_sd = np.where(is_outlier, cfg.replicate_sd * cfg.outlier_sd_scale, cfg.replicate_sd)

    roles = _gene_roles(cfg, len(genes), seed)
    draws = [
        _draw_gene(cfg, gene, g, seed, role, times, sample_time_index, noise_sd, sample_ids)
        for g, (gene, role) in enumerate(zip(genes, roles, strict=True))
    ]
    records = [
        _record(gene, sample_ids[s], float(times[sample_time_index[s]]), int(sample_replicate[s]), draw.reads[s])
        for gene, draw in zip(genes, draws, strict=True)
        for s in range(n_s)
    ]
    fastq, read_table = _name_reads(seed, sample_ids, draws)
    truth = _assemble_truth(genes, draws, times, sample_ids, sample_time_index, sample_replicate, is_outlier)
    return SimResult(
        records=records,
        n_isoforms={g.gene_id: len(g.isoforms) for g in genes},
        truth=truth,
        fastq=fastq,
        read_table=read_table,
    )


def _cell(value) -> str:
    if value is None:
        return "NA"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _gzip_lines(path: Path, lines: Iterable[str]) -> None:
    """Write text lines to a gzip file with no name and mtime 0, so equal input gives equal bytes."""
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz:
        for line in lines:
            gz.write(line.encode("utf-8"))


def _write_fastq(path: Path, reads: list[tuple[str, str]]) -> None:
    _gzip_lines(path, (f"@{read_id}\n{seq}\n+\n{'5' * len(seq)}\n" for read_id, seq in reads))


def _write_read_table(path: Path, rows: list[dict]) -> None:
    body = ("\t".join(_cell(row[c]) for c in _READ_COLUMNS) + "\n" for row in sorted(rows, key=lambda r: r["read_id"]))
    _gzip_lines(path, ["\t".join(_READ_COLUMNS) + "\n", *body])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dataset(out: str | Path, cfg: ReadSimConfig, genes: list[Gene], seed: int, inputs: dict[str, Path]) -> Path:
    """Simulate and write one dataset into a new directory.

    Files: `reads_<sample_id>.fastq.gz` (quality '5' × length), `truth_reads.tsv.gz` (one row per read,
    sorted by read id, None as `NA`), `truth.npz` (see `simulate_reads`), `likelihoods.npz` (oracle via
    `save_dataset`) and `meta.json`. The same seed and inputs give the same bytes, except the git fields
    of `meta.json`.

    Args:
        out: Output directory; created if missing.
        cfg: Read simulator settings.
        genes: Genes with their isoforms.
        seed: Seed for every random stream.
        inputs: Name → input file path; each is recorded with its SHA-256 in `meta.json`.

    Raises:
        FileExistsError: `out` exists and is not empty.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    res = simulate_reads(cfg, genes, seed)
    out.mkdir(parents=True, exist_ok=True)
    for sample_id, reads in res.fastq.items():
        _write_fastq(out / f"reads_{sample_id}.fastq.gz", reads)
    _write_read_table(out / "truth_reads.tsv.gz", res.read_table)
    np.savez_compressed(out / "truth.npz", **res.truth)
    save_dataset(out / "likelihoods.npz", res.records, res.n_isoforms)
    truth = res.truth
    meta = {
        "package": {"name": "read2iso", "version": version("read2iso")},
        "config": cfg.to_dict(),
        "seed": seed,
        **_git_provenance(),
        "proportion_unit": "read-generation (D6)",
        "inputs": {name: {"path": str(path), "sha256": _sha256(path)} for name, path in inputs.items()},
        "samples": [
            {
                "sample_id": str(truth["sample_id"][s]),
                "time": float(truth["times"][truth["sample_time_index"][s]]),
                "replicate": int(truth["sample_replicate"][s]),
                "is_outlier": bool(truth["sample_is_outlier"][s]),
            }
            for s in range(truth["sample_id"].size)
        ],
        "reads_per_sample": {sample_id: len(reads) for sample_id, reads in res.fastq.items()},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return out
