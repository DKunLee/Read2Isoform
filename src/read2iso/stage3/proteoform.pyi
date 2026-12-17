"""Public interface stub for `read2iso.stage3.proteoform` (`M15-T1`, `D037`/`D038`/`D044`).

Deterministic ORF / 50 nt EJC PTC-NMD / 5'uORF / 3'APA proteoform survival engine grounded
against real `Xu et al. 2026` cortical neuron proteogenomics (`V47` GTF + `best_orf.tsv` +
`full_expression.parquet` + `hybrid_percolator.tsv` at `q <= 0.01`).

Invariants:
  - Strictly `D037`-isolated: `confirmation_locked` chromosomes (`chr8`/`chr9`/`chr18`) and
    `20` `M02` reporting genes are unconditionally excluded from all splits and metrics.
  - Deterministic `50 nt` EJC-NMD rule: monotonic in stop-to-last-EJC distance and threshold.
  - `ProteoformSurvivalModel.fit` accepts `xu_train` observations exclusively (raises on any
    `xu_val`/`xu_test` leakage) and predicts finite `float64` probabilities strictly in `(0, 1)`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.stage2.guards import Stage2SplitGuard

STAGE3_SCHEMA_VERSION: int
EJC_NMD_DISTANCE_NT: int
DEFAULT_MS_PERCOLATOR_Q_THRESHOLD: float
XU2026_SPLIT_ROLES: frozenset[str]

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


@dataclass(frozen=True)
class ExonInterval:
    """1-based closed genomic exon interval `[start, end]` (`1 <= start <= end`)."""

    start: int
    end: int

    def length(self) -> int:
        """Return exon length in nucleotides (`end - start + 1 >= 1`)."""
        ...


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
    has_upstream_uorf: bool = ...
    uorf_count: int = ...
    utr3_length_nt: int = ...
    apa_shortening_nt: int = ...
    rna_tpm_or_count: float = ...
    rna_gene_fraction: float = ...
    uniprot_canonical_match: bool = ...
    is_annotated_fsm: bool = ...
    coding_exon_count: int = ...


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


@dataclass(frozen=True)
class ProteoformSurvivalConfig:
    """Hyperparameters for deterministic L2-regularized proteoform survival calibration.

    Invariants:
        - `ejc_threshold_nt >= 1`, `ridge_l2 > 0.0`, `max_iter >= 10`, `tol > 0.0`.
    """

    ejc_threshold_nt: int = ...
    ridge_l2: float = ...
    max_iter: int = ...
    tol: float = ...
    seed: int = ...
    include_rna_expression: bool = ...
    include_uniprot_canonical: bool = ...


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


def evaluate_ejc_nmd(
    record: TranscriptOrfRecord,
    *,
    ejc_threshold_nt: int = ...,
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
    ...


def assign_xu2026_gene_splits(
    gene_ids: Sequence[str],
    *,
    split_guard: Stage2SplitGuard,
    train_frac: float = ...,
    val_frac: float = ...,
    seed: int = ...,
) -> dict[str, XuSplitRole]:
    """Deterministically partition `D037`-clean genes into disjoint `xu_train`/`xu_val`/`xu_test` splits.

    Raises:
        ValueError: Invalid fractions (`train_frac <= 0`, `val_frac <= 0`, or
            `train_frac + val_frac >= 1.0`).
    """
    ...


def extract_proteoform_features(
    record: TranscriptOrfRecord,
    ejc_result: EjcNmdResult,
    *,
    include_rna_expression: bool = ...,
    include_uniprot_canonical: bool = ...,
) -> np.ndarray:
    """Extract deterministic, finite 1-D `float64` proteoform survival feature vector."""
    ...


class ProteoformSurvivalModel:
    """Calibrated, deterministic L2-regularized proteoform survival model (`M15-C1`)."""

    config: ProteoformSurvivalConfig
    is_fitted: bool
    weights: np.ndarray | None
    bias: float

    def __init__(self, config: ProteoformSurvivalConfig | None = None) -> None: ...

    def fit(
        self,
        train_observations: Sequence[XuProteoformObservation],
    ) -> ProteoformSurvivalModel:
        """Fit strictly on `xu_train` observations.

        Raises:
            ValueError: Empty `train_observations`, any observation with
                `split_role != "xu_train"`, or single-class `ms_detected` labels.
        """
        ...

    def predict_one(
        self,
        record: TranscriptOrfRecord,
        ejc_result: EjcNmdResult | None = None,
    ) -> ProteoformSurvivalPrediction:
        """Predict finite `survival_prob in (0, 1)` and `ProteoformFate` for one transcript."""
        ...

    def predict_batch(
        self,
        records: Sequence[TranscriptOrfRecord],
    ) -> tuple[ProteoformSurvivalPrediction, ...]:
        """Predict proteoform survival across a sequence of transcripts."""
        ...

    def to_dict(self) -> dict[str, object]:
        """Serialize fitted parameters and config to a JSON-safe dictionary."""
        ...

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> ProteoformSurvivalModel:
        """Reconstruct a fitted `ProteoformSurvivalModel` from a serialized dictionary."""
        ...


def evaluate_ejc_nmd_rule(
    observations: Sequence[XuProteoformObservation],
) -> EjcNmdAuditMetrics:
    """Audit deterministic `50 nt` EJC-NMD predictions against `reference_is_nmd` labels."""
    ...


def evaluate_proteoform_concordance(
    observations: Sequence[XuProteoformObservation],
    model: ProteoformSurvivalModel,
    *,
    split_name: str,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> ProteoformConcordanceReport:
    """Evaluate held-out gene-level MS proteoform concordance and paired bootstrap `95%` CI."""
    ...


def parse_xu2026_gtf_exons(
    gtf_path: str | Path,
    *,
    allowed_transcripts: frozenset[str] | None = None,
) -> dict[str, tuple[str, Strand, tuple[ExonInterval, ...]]]:
    """Parse exon intervals (`transcript_id -> (chrom, strand, exons)`) from a `Xu et al. 2026` GTF."""
    ...


def parse_xu2026_best_orf(
    orf_path_or_zip: str | Path,
    *,
    zip_member: str | None = None,
) -> dict[str, tuple[int, int, int, int]]:
    """Parse `best_orf.tsv` (`pb_acc -> (tx_len, orf_start_1based, orf_end_1based, orf_len)`)."""
    ...


def parse_xu2026_percolator_ms(
    percolator_path_or_zip: str | Path,
    *,
    q_threshold: float = ...,
    zip_member: str | None = None,
) -> dict[str, tuple[float, int]]:
    """Parse `hybrid_percolator.tsv` at `q <= q_threshold` (`protein_or_tx_id -> (best_q, n_peptides)`)."""
    ...


def load_xu2026_expression_counts(
    expression_path: str | Path,
    *,
    sample_prefix: str | None = ...,
) -> dict[str, float]:
    """Load isoform RNA abundance from `.tsv`/`.tsv.gz`/`.csv`/`.json` or `.parquet` (optional `pyarrow`)."""
    ...
