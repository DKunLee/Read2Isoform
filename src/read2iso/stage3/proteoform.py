"""Deterministic ORF / 50 nt EJC PTC-NMD & Xu et al. 2026 proteoform survival engine (`M15-T1`).

Implements `read2iso.stage3.proteoform` matching `proteoform.pyi` (`D037`/`D038`/`D044`):
  - Deterministic `50 nt` EJC-NMD rule monotonic in stop-to-last-EJC distance and threshold.
  - `D037`-isolated deterministic `Xu et al. 2026` gene split partitioning (`xu_train`/`xu_val`/`xu_test`).
  - Calibrated deterministic `float64` L2-regularized logistic regression (`ProteoformSurvivalModel`)
    fitted strictly on `xu_train` with analytical gradients (`scipy.optimize.minimize` L-BFGS-B).
  - Gene-level MS proteoform concordance evaluation with exact Mann-Whitney U AUROC and paired
    gene-level percentile bootstrap `95%` CI against an RNA-only baseline.
  - Native parsers for `Xu et al. 2026` GTF exons, `best_orf.tsv`, `hybrid_percolator.tsv`, and
    expression matrices (`.tsv`/`.tsv.gz`/`.csv`/`.json`/`.zip`, plus lazy `pyarrow` for `.parquet`).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import zipfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TextIO

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from read2iso.stage2.guards import Stage2SplitGuard

STAGE3_SCHEMA_VERSION: int = 1
EJC_NMD_DISTANCE_NT: int = 50
DEFAULT_MS_PERCOLATOR_Q_THRESHOLD: float = 0.01
XU2026_SPLIT_ROLES: frozenset[str] = frozenset({"xu_train", "xu_val", "xu_test"})

Strand = Literal["+", "-"]
XuSplitRole = Literal["xu_train", "xu_val", "xu_test"]
ProteoformFate = Literal[
    "canonical_coding",
    "alternative_coding",
    "ptc_nmd",
    "uorf_repressed",
    "apa_truncated",
    "noncoding_or_no_orf",
]

_VALID_STRANDS: frozenset[str] = frozenset({"+", "-"})
_PROB_EPS: float = 1e-12
_STD_EPS: float = 1e-12

_GTF_TX_ID_RE = re.compile(r'transcript_id(?:\s+"([^"]+)"|\s+\'([^\']+)\'|\s+([^;\s]+)|=([^;\s]+))')
_PROTEIN_ID_SPLIT_RE = re.compile(r"[,;\s]+")

_EXPRESSION_METADATA_COLS: frozenset[str] = frozenset(
    {
        "pb_acc", "pb", "transcript_id", "isoform", "id", "tx_id", "transcript", "annot_transcript_id",
        "gene_id", "gene_name", "gene", "chrom", "chr", "strand", "length", "len", "exons",
        "structural_category", "subcategory", "associated_gene", "associated_transcript",
        "annot_gene_id", "annot_gene_name", "coding", "orf_length", "orf_len", "orf_start", "orf_end",
        "cds_length", "cds_len", "num_exons", "exon_count", "n_exons", "tx_len", "transcript_len",
        "transcript_length", "transcript_length_nt", "uniprot_id", "protein_id",
    }
)

__all__ = [
    "DEFAULT_MS_PERCOLATOR_Q_THRESHOLD",
    "EJC_NMD_DISTANCE_NT",
    "STAGE3_SCHEMA_VERSION",
    "XU2026_SPLIT_ROLES",
    "EjcNmdAuditMetrics",
    "EjcNmdResult",
    "ExonInterval",
    "ProteoformConcordanceReport",
    "ProteoformFate",
    "ProteoformSurvivalConfig",
    "ProteoformSurvivalModel",
    "ProteoformSurvivalPrediction",
    "Strand",
    "TranscriptOrfRecord",
    "XuProteoformObservation",
    "XuSplitRole",
    "assign_xu2026_gene_splits",
    "evaluate_ejc_nmd",
    "evaluate_ejc_nmd_rule",
    "evaluate_proteoform_concordance",
    "extract_proteoform_features",
    "load_xu2026_expression_counts",
    "parse_xu2026_best_orf",
    "parse_xu2026_gtf_exons",
    "parse_xu2026_percolator_ms",
]


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(
    value: object,
    name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {out!r}")
    if min_value is not None:
        if min_exclusive and out <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {out}")
        if not min_exclusive and out < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None:
        if max_exclusive and out >= max_value:
            raise ValueError(f"{name} must be < {max_value}, got {out}")
        if not max_exclusive and out > max_value:
            raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _parse_float_vector(raw: object, name: str, *, positive: bool = False) -> np.ndarray:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"Fitted model payload must include numeric {name} sequence")
    if positive:
        vals = [_require_float(v, f"{name}[i]", min_value=0.0, min_exclusive=True) for v in raw]
    else:
        vals = [_require_float(v, f"{name}[i]") for v in raw]
    return np.asarray(vals, dtype=np.float64)


def _canonical_gene_key(gene_id: str) -> str:
    cleaned = gene_id.strip()
    if cleaned.startswith("ENSG") and "." in cleaned:
        return cleaned.split(".", 1)[0]
    return cleaned


@dataclass(frozen=True)
class ExonInterval:
    """1-based closed genomic exon interval `[start, end]` (`1 <= start <= end`)."""

    start: int
    end: int

    def __post_init__(self) -> None:
        start = _require_int(self.start, "start", min_value=1)
        end = _require_int(self.end, "end", min_value=start)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)

    def length(self) -> int:
        """Return exon length in nucleotides (`end - start + 1 >= 1`)."""
        return self.end - self.start + 1


@dataclass(frozen=True)
class TranscriptOrfRecord:
    """Transcript exon structure, ORF coordinates, regulatory features, and RNA abundance.

    Invariants:
        - `transcript_id`, `gene_id`, and `chrom` are non-empty strings.
        - `exons` is non-empty; `transcript_length_nt >= 1`.
        - When `orf_start_1based` and `orf_end_1based` are present,
          `1 <= orf_start_1based <= orf_end_1based <= transcript_length_nt` and `orf_length_nt >= 3`.
        - `rna_tpm_or_count >= 0.0`, `0.0 <= rna_gene_fraction <= 1.0`.
        - `uorf_count >= 0`, `utr3_length_nt >= 0`, `apa_shortening_nt >= 0`.
    """

    transcript_id: str
    gene_id: str
    chrom: str
    strand: Strand
    exons: tuple[ExonInterval, ...]
    transcript_length_nt: int
    orf_start_1based: int | None
    orf_end_1based: int | None
    orf_length_nt: int
    has_upstream_uorf: bool = False
    uorf_count: int = 0
    utr3_length_nt: int = 0
    apa_shortening_nt: int = 0
    rna_tpm_or_count: float = 0.0
    rna_gene_fraction: float = 0.0
    uniprot_canonical_match: bool = False
    is_annotated_fsm: bool = False
    coding_exon_count: int = 0

    def __post_init__(self) -> None:
        _require_non_empty_str(self.transcript_id, "transcript_id")
        _require_non_empty_str(self.gene_id, "gene_id")
        _require_non_empty_str(self.chrom, "chrom")
        if self.strand not in _VALID_STRANDS:
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        if isinstance(self.exons, (str, bytes)) or not isinstance(self.exons, Sequence) or len(self.exons) == 0:
            raise ValueError("exons must be a non-empty sequence of ExonInterval")
        exon_tuple = tuple(self.exons)
        for idx, exon in enumerate(exon_tuple):
            if not isinstance(exon, ExonInterval):
                raise ValueError(f"exons[{idx}] must be an ExonInterval, got {type(exon).__name__}")
        object.__setattr__(self, "exons", exon_tuple)

        tx_len = _require_int(self.transcript_length_nt, "transcript_length_nt", min_value=1)
        object.__setattr__(self, "transcript_length_nt", tx_len)

        if (self.orf_start_1based is None) != (self.orf_end_1based is None):
            raise ValueError("orf_start_1based and orf_end_1based must both be None or both be integers")
        if self.orf_start_1based is not None and self.orf_end_1based is not None:
            orf_start = _require_int(self.orf_start_1based, "orf_start_1based", min_value=1, max_value=tx_len)
            orf_end = _require_int(self.orf_end_1based, "orf_end_1based", min_value=orf_start, max_value=tx_len)
            orf_len = _require_int(self.orf_length_nt, "orf_length_nt", min_value=3)
            object.__setattr__(self, "orf_start_1based", orf_start)
            object.__setattr__(self, "orf_end_1based", orf_end)
            object.__setattr__(self, "orf_length_nt", orf_len)
        else:
            orf_len = _require_int(self.orf_length_nt, "orf_length_nt", min_value=0)
            object.__setattr__(self, "orf_length_nt", orf_len)

        _require_bool(self.has_upstream_uorf, "has_upstream_uorf")
        object.__setattr__(self, "uorf_count", _require_int(self.uorf_count, "uorf_count", min_value=0))
        object.__setattr__(self, "utr3_length_nt", _require_int(self.utr3_length_nt, "utr3_length_nt", min_value=0))
        object.__setattr__(
            self, "apa_shortening_nt", _require_int(self.apa_shortening_nt, "apa_shortening_nt", min_value=0)
        )
        object.__setattr__(
            self, "rna_tpm_or_count", _require_float(self.rna_tpm_or_count, "rna_tpm_or_count", min_value=0.0)
        )
        object.__setattr__(
            self,
            "rna_gene_fraction",
            _require_float(self.rna_gene_fraction, "rna_gene_fraction", min_value=0.0, max_value=1.0),
        )
        _require_bool(self.uniprot_canonical_match, "uniprot_canonical_match")
        _require_bool(self.is_annotated_fsm, "is_annotated_fsm")
        object.__setattr__(
            self, "coding_exon_count", _require_int(self.coding_exon_count, "coding_exon_count", min_value=0)
        )


@dataclass(frozen=True)
class EjcNmdResult:
    """Deterministic biophysical `50 nt` EJC PTC-NMD evaluation for one transcript."""

    transcript_id: str
    gene_id: str
    is_coding: bool
    n_exons: int
    last_exon_junction_pos_1based: int | None
    distance_stop_to_last_ejc_nt: int
    n_junctions_downstream_of_stop: int
    is_ptc_nmd: bool
    nmd_escape_rule: str
    fate: ProteoformFate


@dataclass(frozen=True)
class XuProteoformObservation:
    """One `D037`-clean `Xu et al. 2026` transcript observation with MS peptide detection label."""

    record: TranscriptOrfRecord
    ejc_nmd: EjcNmdResult
    ms_detected: bool
    ms_best_qvalue: float | None
    ms_peptide_count: int
    reference_is_nmd: bool | None
    split_role: XuSplitRole

    def __post_init__(self) -> None:
        if not isinstance(self.record, TranscriptOrfRecord):
            raise ValueError(f"record must be TranscriptOrfRecord, got {type(self.record).__name__}")
        if not isinstance(self.ejc_nmd, EjcNmdResult):
            raise ValueError(f"ejc_nmd must be EjcNmdResult, got {type(self.ejc_nmd).__name__}")
        _require_bool(self.ms_detected, "ms_detected")
        if self.ms_best_qvalue is not None:
            qval = _require_float(self.ms_best_qvalue, "ms_best_qvalue", min_value=0.0, max_value=1.0)
            object.__setattr__(self, "ms_best_qvalue", qval)
        object.__setattr__(
            self, "ms_peptide_count", _require_int(self.ms_peptide_count, "ms_peptide_count", min_value=0)
        )
        if self.reference_is_nmd is not None:
            _require_bool(self.reference_is_nmd, "reference_is_nmd")
        if self.split_role not in XU2026_SPLIT_ROLES:
            raise ValueError(f"split_role must be one of {sorted(XU2026_SPLIT_ROLES)}, got {self.split_role!r}")


@dataclass(frozen=True)
class ProteoformSurvivalConfig:
    """Hyperparameters for deterministic L2-regularized proteoform survival calibration.

    Invariants:
        - `ejc_threshold_nt >= 1`, `ridge_l2 > 0.0`, `max_iter >= 10`, `tol > 0.0`.
    """

    ejc_threshold_nt: int = EJC_NMD_DISTANCE_NT
    ridge_l2: float = 1.0
    max_iter: int = 500
    tol: float = 1e-8
    seed: int = 42
    include_rna_expression: bool = True
    include_uniprot_canonical: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "ejc_threshold_nt", _require_int(self.ejc_threshold_nt, "ejc_threshold_nt", min_value=1)
        )
        object.__setattr__(
            self, "ridge_l2", _require_float(self.ridge_l2, "ridge_l2", min_value=0.0, min_exclusive=True)
        )
        object.__setattr__(self, "max_iter", _require_int(self.max_iter, "max_iter", min_value=10))
        object.__setattr__(self, "tol", _require_float(self.tol, "tol", min_value=0.0, min_exclusive=True))
        object.__setattr__(self, "seed", _require_int(self.seed, "seed"))
        _require_bool(self.include_rna_expression, "include_rna_expression")
        _require_bool(self.include_uniprot_canonical, "include_uniprot_canonical")


@dataclass(frozen=True)
class ProteoformSurvivalPrediction:
    """Calibrated proteoform survival probability and biophysical fate for one transcript."""

    transcript_id: str
    gene_id: str
    survival_prob: float
    logit_score: float
    is_ptc_nmd: bool
    fate: ProteoformFate


@dataclass(frozen=True)
class EjcNmdAuditMetrics:
    """Binary classification metrics for the deterministic `50 nt` EJC-NMD rule."""

    n_evaluated: int
    tp: int
    fp: int
    tn: int
    fn: int
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class ProteoformConcordanceReport:
    """Held-out `Xu et al. 2026` MS proteoform concordance and gene-bootstrap CI report.

    Definition:
        `model_concordance` is the fraction of informative held-out multi-isoform genes
        (genes having `>= 2` isoforms with at least one `ms_detected=True` and at least one
        `ms_detected=False`) for which the isoform with highest predicted `survival_prob` is
        `ms_detected=True`. `rna_only_baseline_concordance` ranks isoforms within the same genes
        by RNA abundance (breaking ties by `transcript_length_nt`).
    """

    split_name: str
    n_genes: int
    n_transcripts: int
    model_concordance: float
    rna_only_baseline_concordance: float
    concordance_lift: float
    auroc: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    ci_strictly_positive: bool
    ejc_nmd_metrics: EjcNmdAuditMetrics


def _sort_exons_5prime_to_3prime(exons: Sequence[ExonInterval], strand: Strand) -> tuple[ExonInterval, ...]:
    if strand == "+":
        return tuple(sorted(exons, key=lambda e: (e.start, e.end)))
    return tuple(sorted(exons, key=lambda e: (-e.start, -e.end)))


def _classify_coding_fate(record: TranscriptOrfRecord, *, is_ptc_nmd: bool) -> ProteoformFate:
    if is_ptc_nmd:
        return "ptc_nmd"
    if record.has_upstream_uorf or record.uorf_count > 0:
        return "uorf_repressed"
    if record.apa_shortening_nt > 0:
        return "apa_truncated"
    if record.uniprot_canonical_match:
        return "canonical_coding"
    return "alternative_coding"


def evaluate_ejc_nmd(
    record: TranscriptOrfRecord,
    *,
    ejc_threshold_nt: int = EJC_NMD_DISTANCE_NT,
) -> EjcNmdResult:
    """Evaluate the deterministic `50 nt` EJC PTC-NMD rule on one `TranscriptOrfRecord`.

    Rules:
        - Exons are ordered in 5' -> 3' transcription direction (ascending genomic `start` on `+`,
          descending genomic `start` on `-`) to compute cumulative exon-junction transcript
          coordinates `J_1 < J_2 < ... < J_{E-1}`.
        - `distance_stop_to_last_ejc_nt = J_{E-1} - orf_end_1based` for multi-exon coding
          transcripts (and `0` for noncoding or single-exon transcripts).
        - `is_ptc_nmd` is `True` iff the transcript is coding, `len(exons) >= 2`,
          `n_junctions_downstream_of_stop >= 1`, and
          `distance_stop_to_last_ejc_nt >= ejc_threshold_nt`.
        - Monotonicity: increasing `distance_stop_to_last_ejc_nt` never turns `is_ptc_nmd`
          from `True` to `False`; increasing `ejc_threshold_nt` never turns `is_ptc_nmd`
          from `False` to `True`.
    """
    if not isinstance(record, TranscriptOrfRecord):
        raise ValueError(f"record must be TranscriptOrfRecord, got {type(record).__name__}")
    threshold = _require_int(ejc_threshold_nt, "ejc_threshold_nt", min_value=1)

    ordered_exons = _sort_exons_5prime_to_3prime(record.exons, record.strand)
    n_exons = len(ordered_exons)
    is_coding = (
        record.orf_start_1based is not None
        and record.orf_end_1based is not None
        and record.orf_length_nt >= 3
    )

    junctions: list[int] = []
    cum_len = 0
    for exon in ordered_exons[:-1]:
        cum_len += exon.length()
        junctions.append(cum_len)
    last_ejc: int | None = junctions[-1] if junctions else None

    if not is_coding:
        return EjcNmdResult(
            transcript_id=record.transcript_id,
            gene_id=record.gene_id,
            is_coding=False,
            n_exons=n_exons,
            last_exon_junction_pos_1based=last_ejc,
            distance_stop_to_last_ejc_nt=0,
            n_junctions_downstream_of_stop=0,
            is_ptc_nmd=False,
            nmd_escape_rule="noncoding_or_no_orf",
            fate="noncoding_or_no_orf",
        )

    if n_exons < 2 or last_ejc is None:
        return EjcNmdResult(
            transcript_id=record.transcript_id,
            gene_id=record.gene_id,
            is_coding=True,
            n_exons=n_exons,
            last_exon_junction_pos_1based=None,
            distance_stop_to_last_ejc_nt=0,
            n_junctions_downstream_of_stop=0,
            is_ptc_nmd=False,
            nmd_escape_rule="single_exon_no_ejc",
            fate=_classify_coding_fate(record, is_ptc_nmd=False),
        )

    assert record.orf_end_1based is not None
    orf_end = record.orf_end_1based
    distance = int(last_ejc - orf_end)
    n_junc_down = sum(1 for j in junctions if j > orf_end)
    is_ptc_nmd = bool(is_coding and n_exons >= 2 and n_junc_down >= 1 and distance >= threshold)

    if is_ptc_nmd:
        escape_rule = "none"
    elif n_junc_down == 0:
        escape_rule = "stop_in_terminal_exon"
    else:
        escape_rule = f"within_{threshold}nt_of_last_ejc"

    return EjcNmdResult(
        transcript_id=record.transcript_id,
        gene_id=record.gene_id,
        is_coding=True,
        n_exons=n_exons,
        last_exon_junction_pos_1based=last_ejc,
        distance_stop_to_last_ejc_nt=distance,
        n_junctions_downstream_of_stop=n_junc_down,
        is_ptc_nmd=is_ptc_nmd,
        nmd_escape_rule=escape_rule,
        fate=_classify_coding_fate(record, is_ptc_nmd=is_ptc_nmd),
    )


def assign_xu2026_gene_splits(
    gene_ids: Sequence[str],
    *,
    split_guard: Stage2SplitGuard,
    train_frac: float = 0.6,
    val_frac: float = 0.2,
    seed: int = 42,
) -> dict[str, XuSplitRole]:
    """Deterministically partition `D037`-clean genes into disjoint `xu_train`/`xu_val`/`xu_test` splits.

    Raises:
        ValueError: Invalid fractions (`train_frac <= 0`, `val_frac <= 0`, or
            `train_frac + val_frac >= 1.0`).
    """
    if isinstance(gene_ids, (str, bytes)) or not isinstance(gene_ids, Sequence):
        raise ValueError("gene_ids must be a sequence of gene ID strings")
    if not hasattr(split_guard, "is_gene_forbidden") or not callable(split_guard.is_gene_forbidden):
        raise ValueError("split_guard must provide a callable is_gene_forbidden(gene_id) method")

    t_frac = _require_float(train_frac, "train_frac", min_value=0.0, min_exclusive=True, max_value=1.0, max_exclusive=True)
    v_frac = _require_float(val_frac, "val_frac", min_value=0.0, min_exclusive=True, max_value=1.0, max_exclusive=True)
    if t_frac + v_frac >= 1.0:
        raise ValueError(f"train_frac + val_frac must be < 1.0, got {t_frac + v_frac:.6f}")
    seed_int = _require_int(seed, "seed")

    groups: dict[str, list[str]] = {}
    for raw_gid in gene_ids:
        gid = _require_non_empty_str(raw_gid, "gene_id").strip()
        if split_guard.is_gene_forbidden(gid):
            continue
        key = _canonical_gene_key(gid)
        if key not in groups:
            groups[key] = []
        if gid not in groups[key]:
            groups[key].append(gid)

    sorted_keys = sorted(groups.keys())
    n = len(sorted_keys)
    if n == 0:
        return {}

    rng = np.random.default_rng(seed_int)
    perm = rng.permutation(n)

    if n >= 3:
        n_train = max(1, min(n - 2, int(math.floor(n * t_frac))))
        n_val = max(1, min(n - n_train - 1, int(math.floor(n * v_frac))))
    elif n == 2:
        n_train = 1
        n_val = 1
    else:
        n_train = 1
        n_val = 0

    assignments: dict[str, XuSplitRole] = {}
    for rank_idx, orig_idx in enumerate(perm):
        key = sorted_keys[int(orig_idx)]
        role: XuSplitRole
        if rank_idx < n_train:
            role = "xu_train"
        elif rank_idx < n_train + n_val:
            role = "xu_val"
        else:
            role = "xu_test"
        for gid in sorted(groups[key]):
            assignments[gid] = role
    return assignments


def extract_proteoform_features(
    record: TranscriptOrfRecord,
    ejc_result: EjcNmdResult,
    *,
    include_rna_expression: bool = True,
    include_uniprot_canonical: bool = True,
) -> np.ndarray:
    """Extract deterministic, finite 1-D `float64` proteoform survival feature vector."""
    if not isinstance(record, TranscriptOrfRecord):
        raise ValueError(f"record must be TranscriptOrfRecord, got {type(record).__name__}")
    if not isinstance(ejc_result, EjcNmdResult):
        raise ValueError(f"ejc_result must be EjcNmdResult, got {type(ejc_result).__name__}")
    inc_rna = _require_bool(include_rna_expression, "include_rna_expression")
    inc_uniprot = _require_bool(include_uniprot_canonical, "include_uniprot_canonical")

    utr5_len = (record.orf_start_1based - 1) if record.orf_start_1based is not None else 0
    orf_fraction = min(1.0, max(0.0, float(record.orf_length_nt) / float(record.transcript_length_nt)))
    pos_ejc_dist = max(0, int(ejc_result.distance_stop_to_last_ejc_nt))
    neg_ejc_margin = max(0, -int(ejc_result.distance_stop_to_last_ejc_nt))

    feats: list[float] = [
        1.0 if ejc_result.is_coding else 0.0,
        1.0 if ejc_result.is_ptc_nmd else 0.0,
        math.log1p(float(record.orf_length_nt)),
        math.log1p(float(record.transcript_length_nt)),
        orf_fraction,
        math.log1p(float(ejc_result.n_exons)),
        math.log1p(float(record.coding_exon_count)),
        math.log1p(float(pos_ejc_dist)),
        math.log1p(float(neg_ejc_margin)),
        math.log1p(float(ejc_result.n_junctions_downstream_of_stop)),
        1.0 if record.has_upstream_uorf else 0.0,
        math.log1p(float(record.uorf_count)),
        math.log1p(float(utr5_len)),
        math.log1p(float(record.utr3_length_nt)),
        math.log1p(float(record.apa_shortening_nt)),
        1.0 if record.is_annotated_fsm else 0.0,
    ]
    if inc_rna:
        feats.append(math.log1p(float(record.rna_tpm_or_count)))
        feats.append(float(record.rna_gene_fraction))
    if inc_uniprot:
        feats.append(1.0 if record.uniprot_canonical_match else 0.0)

    arr = np.asarray(feats, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("Extracted proteoform feature vector contains non-finite values")
    return arr


class ProteoformSurvivalModel:
    """Calibrated, deterministic L2-regularized proteoform survival model (`M15-C1`)."""

    config: ProteoformSurvivalConfig
    is_fitted: bool
    weights: np.ndarray | None
    bias: float

    def __init__(self, config: ProteoformSurvivalConfig | None = None) -> None:
        cfg = config if config is not None else ProteoformSurvivalConfig()
        if not isinstance(cfg, ProteoformSurvivalConfig):
            raise ValueError(f"config must be ProteoformSurvivalConfig or None, got {type(cfg).__name__}")
        self.config = cfg
        self.is_fitted = False
        self.weights = None
        self.bias = 0.0
        self._feature_mean: np.ndarray | None = None
        self._feature_std: np.ndarray | None = None

    def fit(
        self,
        train_observations: Sequence[XuProteoformObservation],
    ) -> ProteoformSurvivalModel:
        """Fit strictly on `xu_train` observations.

        Raises:
            ValueError: Empty `train_observations`, any observation with
                `split_role != "xu_train"`, or single-class `ms_detected` labels.
        """
        if isinstance(train_observations, (str, bytes)) or not isinstance(train_observations, Sequence):
            raise ValueError("train_observations must be a sequence of XuProteoformObservation")
        if len(train_observations) == 0:
            raise ValueError("train_observations must be non-empty")

        feat_rows: list[np.ndarray] = []
        labels: list[float] = []
        for idx, obs in enumerate(train_observations):
            if not isinstance(obs, XuProteoformObservation):
                raise ValueError(f"train_observations[{idx}] must be XuProteoformObservation")
            if obs.split_role != "xu_train":
                raise ValueError(
                    f"Split leakage detected at index {idx}: expected split_role='xu_train', "
                    f"got {obs.split_role!r}"
                )
            feat_rows.append(
                extract_proteoform_features(
                    obs.record,
                    obs.ejc_nmd,
                    include_rna_expression=self.config.include_rna_expression,
                    include_uniprot_canonical=self.config.include_uniprot_canonical,
                )
            )
            labels.append(1.0 if obs.ms_detected else 0.0)

        x_mat = np.vstack(feat_rows).astype(np.float64, copy=False)
        y_vec = np.asarray(labels, dtype=np.float64)
        n_samples, n_features = x_mat.shape

        pos_count = int(np.sum(y_vec > 0.5))
        if pos_count == 0 or pos_count == n_samples:
            raise ValueError("train_observations must contain both ms_detected=True and ms_detected=False examples")

        mean = np.mean(x_mat, axis=0, dtype=np.float64)
        std = np.std(x_mat, axis=0, dtype=np.float64)
        std = np.where(std < _STD_EPS, 1.0, std)
        x_std = (x_mat - mean) / std

        ridge_l2 = float(self.config.ridge_l2)
        inv_n = 1.0 / float(n_samples)
        reg_scale = ridge_l2 * inv_n

        p_prior = min(1.0 - _PROB_EPS, max(_PROB_EPS, float(pos_count) * inv_n))
        theta0 = np.zeros(n_features + 1, dtype=np.float64)
        theta0[-1] = math.log(p_prior / (1.0 - p_prior))

        def _objective_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:-1]
            b = float(theta[-1])
            z = x_std @ w + b
            # Numerically stable logistic negative log-likelihood: mean(log(1 + exp(z)) - y * z)
            nll = float(np.mean(np.logaddexp(0.0, z) - y_vec * z))
            reg = 0.5 * reg_scale * float(np.dot(w, w))
            probs = expit(z)
            diff = (probs - y_vec) * inv_n
            grad = np.empty_like(theta)
            grad[:-1] = x_std.T @ diff + reg_scale * w
            grad[-1] = float(np.sum(diff))
            return nll + reg, grad

        result = minimize(
            _objective_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            options={
                "maxiter": int(self.config.max_iter),
                "ftol": float(self.config.tol),
                "gtol": float(self.config.tol),
            },
        )
        theta_opt = np.asarray(result.x, dtype=np.float64)
        if not np.all(np.isfinite(theta_opt)):
            raise ValueError("L-BFGS-B optimization produced non-finite parameters")

        self._feature_mean = mean.astype(np.float64, copy=True)
        self._feature_std = std.astype(np.float64, copy=True)
        self.weights = theta_opt[:-1].astype(np.float64, copy=True)
        self.bias = float(theta_opt[-1])
        self.is_fitted = True
        return self

    def predict_one(
        self,
        record: TranscriptOrfRecord,
        ejc_result: EjcNmdResult | None = None,
    ) -> ProteoformSurvivalPrediction:
        """Predict finite `survival_prob in (0, 1)` and `ProteoformFate` for one transcript."""
        if (
            not self.is_fitted
            or self.weights is None
            or self._feature_mean is None
            or self._feature_std is None
        ):
            raise ValueError("ProteoformSurvivalModel must be fitted before calling predict_one")
        if not isinstance(record, TranscriptOrfRecord):
            raise ValueError(f"record must be TranscriptOrfRecord, got {type(record).__name__}")
        ejc = (
            ejc_result
            if ejc_result is not None
            else evaluate_ejc_nmd(record, ejc_threshold_nt=self.config.ejc_threshold_nt)
        )
        x = extract_proteoform_features(
            record,
            ejc,
            include_rna_expression=self.config.include_rna_expression,
            include_uniprot_canonical=self.config.include_uniprot_canonical,
        )
        if x.shape != self.weights.shape:
            raise ValueError(f"Feature dimension mismatch: expected {self.weights.shape}, got {x.shape}")

        x_std = (x - self._feature_mean) / self._feature_std
        logit = float(np.dot(x_std, self.weights) + self.bias)
        if not math.isfinite(logit):
            raise ValueError(f"Non-finite logit_score predicted for transcript {record.transcript_id!r}")
        raw_prob = float(expit(logit))
        survival_prob = min(1.0 - _PROB_EPS, max(_PROB_EPS, raw_prob))

        return ProteoformSurvivalPrediction(
            transcript_id=record.transcript_id,
            gene_id=record.gene_id,
            survival_prob=survival_prob,
            logit_score=logit,
            is_ptc_nmd=ejc.is_ptc_nmd,
            fate=ejc.fate,
        )

    def predict_batch(
        self,
        records: Sequence[TranscriptOrfRecord],
    ) -> tuple[ProteoformSurvivalPrediction, ...]:
        """Predict proteoform survival across a sequence of transcripts."""
        if isinstance(records, (str, bytes)) or not isinstance(records, Sequence):
            raise ValueError("records must be a sequence of TranscriptOrfRecord")
        return tuple(self.predict_one(rec) for rec in records)

    def to_dict(self) -> dict[str, object]:
        """Serialize fitted parameters and config to a JSON-safe dictionary."""
        return {
            "schema_version": STAGE3_SCHEMA_VERSION,
            "config": {
                "ejc_threshold_nt": int(self.config.ejc_threshold_nt),
                "ridge_l2": float(self.config.ridge_l2),
                "max_iter": int(self.config.max_iter),
                "tol": float(self.config.tol),
                "seed": int(self.config.seed),
                "include_rna_expression": bool(self.config.include_rna_expression),
                "include_uniprot_canonical": bool(self.config.include_uniprot_canonical),
            },
            "is_fitted": bool(self.is_fitted),
            "weights": [float(v) for v in self.weights] if self.weights is not None else None,
            "bias": float(self.bias),
            "feature_mean": [float(v) for v in self._feature_mean] if self._feature_mean is not None else None,
            "feature_std": [float(v) for v in self._feature_std] if self._feature_std is not None else None,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ProteoformSurvivalModel:
        """Reconstruct a fitted `ProteoformSurvivalModel` from a serialized dictionary."""
        if not isinstance(payload, Mapping):
            raise ValueError(f"payload must be a Mapping, got {type(payload).__name__}")
        if payload.get("schema_version") != STAGE3_SCHEMA_VERSION:
            raise ValueError(f"Unsupported schema_version {payload.get('schema_version')!r}; expected {STAGE3_SCHEMA_VERSION}")
        raw_cfg = payload.get("config")
        if not isinstance(raw_cfg, Mapping):
            raise ValueError("payload['config'] must be a Mapping")
        cfg = ProteoformSurvivalConfig(
            ejc_threshold_nt=_require_int(raw_cfg.get("ejc_threshold_nt"), "config.ejc_threshold_nt", min_value=1),
            ridge_l2=_require_float(raw_cfg.get("ridge_l2"), "config.ridge_l2", min_value=0.0, min_exclusive=True),
            max_iter=_require_int(raw_cfg.get("max_iter"), "config.max_iter", min_value=10),
            tol=_require_float(raw_cfg.get("tol"), "config.tol", min_value=0.0, min_exclusive=True),
            seed=_require_int(raw_cfg.get("seed"), "config.seed"),
            include_rna_expression=_require_bool(raw_cfg.get("include_rna_expression"), "config.include_rna_expression"),
            include_uniprot_canonical=_require_bool(raw_cfg.get("include_uniprot_canonical"), "config.include_uniprot_canonical"),
        )
        model = cls(config=cfg)
        is_fitted = _require_bool(payload.get("is_fitted"), "is_fitted")
        model.bias = _require_float(payload.get("bias"), "bias")
        if is_fitted:
            weights = _parse_float_vector(payload.get("weights"), "weights")
            mean = _parse_float_vector(payload.get("feature_mean"), "feature_mean")
            std = _parse_float_vector(payload.get("feature_std"), "feature_std", positive=True)
            if not (weights.ndim == 1 and weights.shape == mean.shape == std.shape and weights.size > 0):
                raise ValueError("weights, feature_mean, and feature_std must be non-empty 1-D arrays of equal length")
            model.weights, model._feature_mean, model._feature_std, model.is_fitted = weights, mean, std, True
        return model


def evaluate_ejc_nmd_rule(
    observations: Sequence[XuProteoformObservation],
) -> EjcNmdAuditMetrics:
    """Audit deterministic `50 nt` EJC-NMD predictions against `reference_is_nmd` labels."""
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence):
        raise ValueError("observations must be a sequence of XuProteoformObservation")

    tp = 0
    fp = 0
    tn = 0
    fn = 0
    for idx, obs in enumerate(observations):
        if not isinstance(obs, XuProteoformObservation):
            raise ValueError(f"observations[{idx}] must be XuProteoformObservation")
        if obs.reference_is_nmd is None:
            continue
        pred = obs.ejc_nmd.is_ptc_nmd
        truth = obs.reference_is_nmd
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and not truth:
            tn += 1
        else:
            fn += 1

    n_eval = tp + fp + tn + fn
    accuracy = float(tp + tn) / float(n_eval) if n_eval > 0 else 0.0
    precision = float(tp) / float(tp + fp) if (tp + fp) > 0 else 0.0
    recall = float(tp) / float(tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    return EjcNmdAuditMetrics(
        n_evaluated=n_eval,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        accuracy=accuracy,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def _exact_mann_whitney_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    pos_mask = labels > 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    ranks = rankdata(scores, method="average")
    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    u_stat = sum_pos_ranks - float(n_pos * (n_pos + 1)) / 2.0
    auroc = u_stat / float(n_pos * n_neg)
    return min(1.0, max(0.0, float(auroc)))


def evaluate_proteoform_concordance(
    observations: Sequence[XuProteoformObservation],
    model: ProteoformSurvivalModel,
    *,
    split_name: str,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> ProteoformConcordanceReport:
    """Evaluate held-out gene-level MS proteoform concordance and paired bootstrap `95%` CI."""
    if isinstance(observations, (str, bytes)) or not isinstance(observations, Sequence) or len(observations) == 0:
        raise ValueError("observations must be a non-empty sequence of XuProteoformObservation")
    if not isinstance(model, ProteoformSurvivalModel) or not model.is_fitted:
        raise ValueError("model must be a fitted ProteoformSurvivalModel")
    clean_split = _require_non_empty_str(split_name, "split_name").strip()
    n_boot = _require_int(n_bootstrap, "n_bootstrap", min_value=1)
    seed_int = _require_int(seed, "seed")

    ejc_metrics = evaluate_ejc_nmd_rule(observations)

    preds: list[ProteoformSurvivalPrediction] = []
    labels = np.empty(len(observations), dtype=np.float64)
    scores = np.empty(len(observations), dtype=np.float64)
    gene_groups: dict[str, list[tuple[XuProteoformObservation, ProteoformSurvivalPrediction]]] = {}

    for idx, obs in enumerate(observations):
        pred = model.predict_one(obs.record, obs.ejc_nmd)
        preds.append(pred)
        labels[idx] = 1.0 if obs.ms_detected else 0.0
        scores[idx] = pred.logit_score
        gene_groups.setdefault(obs.record.gene_id, []).append((obs, pred))

    auroc = _exact_mann_whitney_auroc(labels, scores)

    model_hits_list: list[float] = []
    rna_hits_list: list[float] = []
    for gid in sorted(gene_groups.keys()):
        items = gene_groups[gid]
        if len(items) < 2:
            continue
        has_pos = any(obs.ms_detected for obs, _ in items)
        has_neg = any(not obs.ms_detected for obs, _ in items)
        if not (has_pos and has_neg):
            continue

        best_model_obs, _ = max(
            items,
            key=lambda pair: (
                pair[1].survival_prob,
                pair[1].logit_score,
                pair[0].record.transcript_length_nt,
                pair[0].record.transcript_id,
            ),
        )
        best_rna_obs, _ = max(
            items,
            key=lambda pair: (
                pair[0].record.rna_tpm_or_count,
                pair[0].record.transcript_length_nt,
                pair[0].record.transcript_id,
            ),
        )
        model_hits_list.append(1.0 if best_model_obs.ms_detected else 0.0)
        rna_hits_list.append(1.0 if best_rna_obs.ms_detected else 0.0)

    n_genes = len(model_hits_list)
    n_transcripts = len(observations)

    if n_genes == 0:
        return ProteoformConcordanceReport(
            split_name=clean_split,
            n_genes=0,
            n_transcripts=n_transcripts,
            model_concordance=0.0,
            rna_only_baseline_concordance=0.0,
            concordance_lift=0.0,
            auroc=auroc,
            bootstrap_ci_low=0.0,
            bootstrap_ci_high=0.0,
            ci_strictly_positive=False,
            ejc_nmd_metrics=ejc_metrics,
        )

    model_hits = np.asarray(model_hits_list, dtype=np.float64)
    rna_hits = np.asarray(rna_hits_list, dtype=np.float64)
    diffs = model_hits - rna_hits

    model_conc = float(np.mean(model_hits))
    rna_conc = float(np.mean(rna_hits))
    lift = float(model_conc - rna_conc)

    rng = np.random.default_rng(seed_int)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sample_idx = rng.integers(0, n_genes, size=n_genes)
        boot_means[b] = float(np.mean(diffs[sample_idx]))

    ci_low = float(np.percentile(boot_means, 2.5))
    ci_high = float(np.percentile(boot_means, 97.5))

    return ProteoformConcordanceReport(
        split_name=clean_split,
        n_genes=n_genes,
        n_transcripts=n_transcripts,
        model_concordance=model_conc,
        rna_only_baseline_concordance=rna_conc,
        concordance_lift=lift,
        auroc=auroc,
        bootstrap_ci_low=ci_low,
        bootstrap_ci_high=ci_high,
        ci_strictly_positive=bool(ci_low > 0.0),
        ejc_nmd_metrics=ejc_metrics,
    )


def _select_zip_member(
    zf: zipfile.ZipFile,
    *,
    zip_member: str | None,
    preferred_substrings: tuple[str, ...],
    allowed_suffixes: tuple[str, ...],
) -> str:
    if zip_member is not None:
        if zip_member not in zf.namelist():
            raise FileNotFoundError(f"Zip member {zip_member!r} not found in archive")
        return zip_member
    candidates = [
        name
        for name in zf.namelist()
        if not name.endswith("/") and not name.startswith("__MACOSX/") and "/__MACOSX/" not in name
    ]
    for sub in preferred_substrings:
        sub_low = sub.lower()
        for name in candidates:
            if sub_low in name.lower():
                return name
    for suf in allowed_suffixes:
        for name in candidates:
            if name.lower().endswith(suf):
                return name
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not locate matching file in zip archive (candidates={candidates[:10]!r})"
    )


def _open_text_source(
    path_or_zip: str | Path,
    *,
    zip_member: str | None = None,
    preferred_substrings: tuple[str, ...] = (),
    allowed_suffixes: tuple[str, ...] = (".tsv", ".txt", ".csv", ".gtf", ".json"),
) -> tuple[TextIO, zipfile.ZipFile | None, str]:
    p = Path(path_or_zip)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    low = p.name.lower()
    if low.endswith(".zip"):
        zf = zipfile.ZipFile(p, "r")
        try:
            member = _select_zip_member(
                zf,
                zip_member=zip_member,
                preferred_substrings=preferred_substrings,
                allowed_suffixes=allowed_suffixes,
            )
            raw_stream = zf.open(member, "r")
            if member.lower().endswith(".gz"):
                gz_stream = gzip.GzipFile(fileobj=raw_stream, mode="rb")
                return io.TextIOWrapper(gz_stream, encoding="utf-8", errors="replace"), zf, member
            return io.TextIOWrapper(raw_stream, encoding="utf-8", errors="replace"), zf, member
        except Exception:
            zf.close()
            raise
    if low.endswith(".gz"):
        return gzip.open(p, mode="rt", encoding="utf-8", errors="replace"), None, p.name
    return p.open(mode="r", encoding="utf-8", errors="replace"), None, p.name


def _find_column(fieldnames: Sequence[str], candidates: tuple[str, ...]) -> str | None:
    lower_map = {col.strip().lower(): col for col in fieldnames}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _parse_int_cell(raw: object) -> int | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"na", "nan", "none", "null", "."}:
        return None
    try:
        return int(text)
    except ValueError:
        try:
            val = float(text)
        except ValueError:
            return None
        if not math.isfinite(val):
            return None
        return int(round(val))


def _parse_float_cell(raw: object) -> float | None:
    if raw is None:
        return None
    text = str(raw).strip()
    if not text or text.lower() in {"na", "nan", "none", "null", "."}:
        return None
    try:
        val = float(text)
    except ValueError:
        return None
    return val if math.isfinite(val) else None


def parse_xu2026_gtf_exons(
    gtf_path: str | Path,
    *,
    allowed_transcripts: frozenset[str] | None = None,
) -> dict[str, tuple[str, Strand, tuple[ExonInterval, ...]]]:
    """Parse exon intervals (`transcript_id -> (chrom, strand, exons)`) from a `Xu et al. 2026` GTF."""
    stream, zf, _ = _open_text_source(
        gtf_path,
        preferred_substrings=("transcript", "gtf"),
        allowed_suffixes=(".gtf", ".gtf.gz", ".gff", ".gff3"),
    )
    raw_exons: dict[str, tuple[str, Strand, list[ExonInterval]]] = {}
    try:
        for line in stream:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            if parts[2] != "exon":
                continue
            strand_raw = parts[6].strip()
            if strand_raw not in _VALID_STRANDS:
                continue
            match = _GTF_TX_ID_RE.search(parts[8])
            if match is None:
                continue
            tx_id = next((grp for grp in match.groups() if grp), "").strip()
            if not tx_id:
                continue
            if allowed_transcripts is not None and tx_id not in allowed_transcripts:
                continue
            try:
                start = int(parts[3])
                end = int(parts[4])
                interval = ExonInterval(start=start, end=end)
            except ValueError:
                continue
            chrom = parts[0].strip()
            strand: Strand = "+" if strand_raw == "+" else "-"
            entry = raw_exons.get(tx_id)
            if entry is None:
                raw_exons[tx_id] = (chrom, strand, [interval])
            else:
                entry[2].append(interval)
    finally:
        stream.close()
        if zf is not None:
            zf.close()

    parsed: dict[str, tuple[str, Strand, tuple[ExonInterval, ...]]] = {}
    for tx_id, (chrom, strand, intervals) in raw_exons.items():
        parsed[tx_id] = (chrom, strand, _sort_exons_5prime_to_3prime(intervals, strand))
    return parsed


def _sniff_delimiter(header_line: str, member_name: str) -> str:
    if "\t" in header_line:
        return "\t"
    if "," in header_line or member_name.lower().endswith(".csv") or member_name.lower().endswith(".csv.gz"):
        return ","
    return "\t"


def _parse_best_orf_row(
    row: Mapping[str, object],
    *,
    id_col: str,
    len_col: str | None,
    start_col: str,
    end_col: str,
    orf_len_col: str | None,
) -> tuple[str, tuple[int, int, int, int]] | None:
    raw_id = row.get(id_col)
    if raw_id is None:
        return None
    pb_acc = str(raw_id).strip()
    if not pb_acc:
        return None
    orf_start = _parse_int_cell(row.get(start_col))
    orf_end = _parse_int_cell(row.get(end_col))
    if orf_start is None or orf_end is None or orf_start < 1 or orf_end < orf_start:
        return None
    orf_len = _parse_int_cell(row.get(orf_len_col)) if orf_len_col is not None else None
    if orf_len is None or orf_len < 1:
        orf_len = orf_end - orf_start + 1
    tx_len = _parse_int_cell(row.get(len_col)) if len_col is not None else None
    if tx_len is None or tx_len < orf_end:
        tx_len = orf_end
    return pb_acc, (tx_len, orf_start, orf_end, orf_len)


def parse_xu2026_best_orf(
    orf_path_or_zip: str | Path,
    *,
    zip_member: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Parse `best_orf.tsv` (`pb_acc -> (tx_len, orf_start_1based, orf_end_1based, orf_len)`)."""
    stream, zf, member_name = _open_text_source(
        orf_path_or_zip,
        zip_member=zip_member,
        preferred_substrings=("best_orf", "orf"),
        allowed_suffixes=(".tsv", ".tsv.gz", ".txt", ".csv"),
    )
    results: dict[str, tuple[int, int, int, int]] = {}
    try:
        header_line = stream.readline()
        if not header_line:
            return results
        delim = _sniff_delimiter(header_line, member_name)
        fieldnames = [col.strip() for col in next(csv.reader([header_line], delimiter=delim))]
        id_col = _find_column(fieldnames, ("pb_acc", "pb", "transcript_id", "isoform", "tx_id", "id", "acc"))
        len_col = _find_column(fieldnames, ("len", "tx_len", "transcript_len", "transcript_length", "transcript_length_nt", "seq_len"))
        start_col = _find_column(fieldnames, ("orf_start", "orf_start_1based", "cds_start", "start"))
        end_col = _find_column(fieldnames, ("orf_end", "orf_end_1based", "cds_end", "end"))
        orf_len_col = _find_column(fieldnames, ("orf_len", "orf_length", "orf_length_nt", "cds_len"))
        if id_col is None or start_col is None or end_col is None:
            raise ValueError(f"best_orf table missing required columns; found headers: {fieldnames!r}")

        for row in csv.DictReader(stream, fieldnames=fieldnames, delimiter=delim):
            parsed = _parse_best_orf_row(
                row, id_col=id_col, len_col=len_col, start_col=start_col, end_col=end_col, orf_len_col=orf_len_col
            )
            if parsed is None:
                continue
            pb_acc, candidate = parsed
            prev = results.get(pb_acc)
            if prev is None or candidate[3] > prev[3]:
                results[pb_acc] = candidate
    finally:
        stream.close()
        if zf is not None:
            zf.close()
    return results


def _extract_percolator_tokens(row: Mapping[str, object], prot_col: str) -> list[str]:
    chunks: list[str] = []
    raw_prots = row.get(prot_col)
    if isinstance(raw_prots, str) and raw_prots.strip():
        chunks.append(raw_prots)
    extra = row.get("_extra_cols")
    if isinstance(extra, list):
        chunks.extend(item for item in extra if isinstance(item, str) and item.strip())
    tokens: list[str] = []
    for chunk in chunks:
        for tok in _PROTEIN_ID_SPLIT_RE.split(chunk):
            cleaned = tok.strip().strip('"').strip("'")
            if cleaned:
                tokens.append(cleaned)
    return list(dict.fromkeys(tokens))


def parse_xu2026_percolator_ms(
    percolator_path_or_zip: str | Path,
    *,
    q_threshold: float = DEFAULT_MS_PERCOLATOR_Q_THRESHOLD,
    zip_member: str | None = None,
) -> dict[str, tuple[float, int]]:
    """Parse `hybrid_percolator.tsv` at `q <= q_threshold` (`protein_or_tx_id -> (best_q, n_peptides)`)."""
    q_max = _require_float(q_threshold, "q_threshold", min_value=0.0, max_value=1.0)
    stream, zf, member_name = _open_text_source(
        percolator_path_or_zip,
        zip_member=zip_member,
        preferred_substrings=("percolator", "hybrid"),
        allowed_suffixes=(".tsv", ".tsv.gz", ".txt", ".csv"),
    )
    best_q_by_id: dict[str, float] = {}
    peptides_by_id: dict[str, set[str]] = {}
    row_count_by_id: dict[str, int] = {}
    try:
        header_line = stream.readline()
        if not header_line:
            return {}
        delim = _sniff_delimiter(header_line, member_name)
        fieldnames = [col.strip() for col in next(csv.reader([header_line], delimiter=delim))]
        q_col = _find_column(fieldnames, ("q-value", "q_value", "qvalue", "percolator q-value", "fdr", "q"))
        prot_col = _find_column(
            fieldnames, ("proteinids", "protein_ids", "proteinid", "protein_id", "proteins", "protein", "transcript_id", "pb_acc")
        )
        pep_col = _find_column(fieldnames, ("peptide", "sequence", "peptide_sequence", "psmid", "psm_id"))
        if q_col is None or prot_col is None:
            raise ValueError(f"Percolator table missing q-value or proteinIds columns; found headers: {fieldnames!r}")

        for row in csv.DictReader(stream, fieldnames=fieldnames, delimiter=delim, restkey="_extra_cols"):
            qval = _parse_float_cell(row.get(q_col))
            if qval is None or qval < 0.0 or qval > q_max:
                continue
            tokens = _extract_percolator_tokens(row, prot_col)
            if not tokens:
                continue
            pep_raw = row.get(pep_col) if pep_col is not None else None
            pep_str = str(pep_raw).strip() if pep_raw is not None and str(pep_raw).strip() else None
            for pid in tokens:
                prev_q = best_q_by_id.get(pid)
                if prev_q is None or qval < prev_q:
                    best_q_by_id[pid] = qval
                row_count_by_id[pid] = row_count_by_id.get(pid, 0) + 1
                if pep_str is not None:
                    peptides_by_id.setdefault(pid, set()).add(pep_str)
    finally:
        stream.close()
        if zf is not None:
            zf.close()

    return {pid: (best_q, len(peptides_by_id[pid]) if pid in peptides_by_id else row_count_by_id[pid]) for pid, best_q in best_q_by_id.items()}


def _select_expression_columns(fieldnames: Sequence[str], id_col: str, sample_prefix: str | None) -> list[str]:
    clean_prefix = sample_prefix.strip() if isinstance(sample_prefix, str) and sample_prefix.strip() else None
    non_id_cols = [c for c in fieldnames if c != id_col]
    if clean_prefix is not None:
        matched = [c for c in non_id_cols if c.startswith(clean_prefix)]
        if not matched:
            low_pref = clean_prefix.lower()
            matched = [c for c in non_id_cols if c.lower().startswith(low_pref)]
        if not matched:
            raise ValueError(f"No expression columns match sample_prefix={sample_prefix!r}; columns={list(fieldnames)!r}")
        return matched
    selected = [c for c in non_id_cols if c.strip().lower() not in _EXPRESSION_METADATA_COLS]
    return selected if selected else non_id_cols


def _mean_nonneg_values(row: Mapping[str, object], cols: Sequence[str]) -> float | None:
    vals = [v for c in cols if (v := _parse_float_cell(row.get(c))) is not None and v >= 0.0]
    return float(sum(vals) / len(vals)) if vals else None


def _load_expression_from_json_mapping(raw_obj: Mapping[object, object], sample_prefix: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    for raw_key, raw_val in raw_obj.items():
        tx_id = str(raw_key).strip()
        if not tx_id:
            continue
        if isinstance(raw_val, Mapping):
            cols = _select_expression_columns([str(k) for k in raw_val], id_col="__id__", sample_prefix=sample_prefix)
            mean_val = _mean_nonneg_values({str(k): v for k, v in raw_val.items()}, cols)
            if mean_val is not None:
                out[tx_id] = mean_val
        else:
            parsed = _parse_float_cell(raw_val) if not isinstance(raw_val, bool) else None
            if parsed is not None and parsed >= 0.0:
                out[tx_id] = parsed
    return out


def _load_expression_from_json_rows(raw_rows: Sequence[object], sample_prefix: str | None) -> dict[str, float]:
    rows = [r for r in raw_rows if isinstance(r, Mapping)]
    if not rows:
        return {}
    fieldnames = [str(k) for k in rows[0]]
    id_col = _find_column(fieldnames, ("pb_acc", "pb", "transcript_id", "isoform", "tx_id", "id", "transcript")) or fieldnames[0]
    val_cols = _select_expression_columns(fieldnames, id_col=id_col, sample_prefix=sample_prefix)
    out: dict[str, float] = {}
    for row in rows:
        tx_id = str(row.get(id_col, "")).strip()
        if not tx_id:
            continue
        mean_val = _mean_nonneg_values(row, val_cols)
        if mean_val is not None:
            out[tx_id] = out.get(tx_id, 0.0) + mean_val
    return out


def _load_expression_from_json(raw_obj: object, sample_prefix: str | None) -> dict[str, float]:
    if isinstance(raw_obj, Mapping):
        return _load_expression_from_json_mapping(raw_obj, sample_prefix)
    if isinstance(raw_obj, list):
        return _load_expression_from_json_rows(raw_obj, sample_prefix)
    raise ValueError(f"Unsupported JSON expression payload type: {type(raw_obj).__name__}")


def _load_expression_from_parquet(path: Path, sample_prefix: str | None) -> dict[str, float]:
    try:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("pyarrow is required to read .parquet expression files") from exc

    table = pq.read_table(path)
    fieldnames = list(table.column_names)
    if not fieldnames:
        return {}
    id_col = (
        _find_column(
            fieldnames, ("pb_acc", "pb", "transcript_id", "isoform", "tx_id", "id", "transcript", "annot_transcript_id")
        )
        or fieldnames[0]
    )
    val_cols = _select_expression_columns(fieldnames, id_col=id_col, sample_prefix=sample_prefix)
    id_values = table[id_col].to_pylist()
    numeric_arrays: list[np.ndarray] = []
    for col in val_cols:
        col_list = table[col].to_pylist()
        arr = np.asarray(
            [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) else np.nan for v in col_list],
            dtype=np.float64,
        )
        numeric_arrays.append(arr)

    if not numeric_arrays:
        return {}
    stacked = np.vstack(numeric_arrays)  # shape (n_cols, n_rows)
    out: dict[str, float] = {}
    for row_idx, raw_id in enumerate(id_values):
        if raw_id is None:
            continue
        tx_id = str(raw_id).strip()
        if not tx_id:
            continue
        col_vals = stacked[:, row_idx]
        valid = col_vals[np.isfinite(col_vals) & (col_vals >= 0.0)]
        if valid.size > 0:
            out[tx_id] = out.get(tx_id, 0.0) + float(np.mean(valid))
    return out


def load_xu2026_expression_counts(
    expression_path: str | Path,
    *,
    sample_prefix: str | None = None,
) -> dict[str, float]:
    """Load isoform RNA abundance from `.tsv`/`.tsv.gz`/`.csv`/`.json` or `.parquet` (optional `pyarrow`)."""
    p = Path(expression_path)
    if not p.exists():
        raise FileNotFoundError(f"Expression file not found: {p}")

    low = p.name.lower()
    if low.endswith(".parquet"):
        return _load_expression_from_parquet(p, sample_prefix=sample_prefix)

    stream, zf, member_name = _open_text_source(
        p,
        preferred_substrings=("expression", "count", "tpm"),
        allowed_suffixes=(".tsv", ".tsv.gz", ".csv", ".csv.gz", ".json", ".json.gz", ".txt"),
    )
    try:
        m_low = member_name.lower()
        if m_low.endswith(".json") or m_low.endswith(".json.gz"):
            raw_obj = json.load(stream)
            return _load_expression_from_json(raw_obj, sample_prefix=sample_prefix)

        header_line = stream.readline()
        if not header_line:
            return {}
        delim = _sniff_delimiter(header_line, member_name)
        fieldnames = [col.strip() for col in next(csv.reader([header_line], delimiter=delim))]
        if not fieldnames:
            return {}
        id_col = (
            _find_column(
                fieldnames,
                ("pb_acc", "pb", "transcript_id", "isoform", "tx_id", "id", "transcript", "annot_transcript_id"),
            )
            or fieldnames[0]
        )
        val_cols = _select_expression_columns(fieldnames, id_col=id_col, sample_prefix=sample_prefix)
        reader = csv.DictReader(stream, fieldnames=fieldnames, delimiter=delim)

        out: dict[str, float] = {}
        for row in reader:
            raw_id = row.get(id_col)
            if raw_id is None:
                continue
            tx_id = str(raw_id).strip()
            if not tx_id:
                continue
            vals = [v for c in val_cols if (v := _parse_float_cell(row.get(c))) is not None and v >= 0.0]
            if vals:
                out[tx_id] = out.get(tx_id, 0.0) + float(sum(vals) / len(vals))
        return out
    finally:
        stream.close()
        if zf is not None:
            zf.close()
