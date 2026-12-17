"""Public interface stub for `read2iso.stage2.eval_gs2` (`M14-T3`, `D037`/`D038`/`D040`).

Implements rigorous `Gate G-S2` evaluation:
  - `Normalized Recovery` against Mean-Shift / Rhaister baselines on every split (`R03`-honest).
  - Full-length pairwise coordination `Delta J_{m,m'}` recovery & swap-invariant agreement metrics.
  - Paired gene-level nonparametric bootstrap `95%` confidence intervals (`D011`/`D038`).
  - Strictly evaluation-only `AlphaGenome` API & `AlphaGenome Atlas` AVI comparator guard
    (`usage_policy == "EVAL_ONLY_NEVER_TRAIN"`, `allow_training_on_eval_only_outputs == False`).
  - Single-touch `test` receipt (`SingleTouchTestReceipt` with cryptographic SHA-256) preventing
    repeated test peeking and keeping `confirmation_locked` unconditionally untouched.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import Stage2Dataset
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

GATE_GS2_SCHEMA_VERSION: int
EVAL_ONLY_CACHE_MARKER: Literal["EVAL_ONLY_NEVER_TRAIN"]

GateStatus = Literal["PASS", "FAIL", "NOT_AVAILABLE"]
ExpectedDirection = Literal["inclusion_up", "inclusion_down", "cryptic_activation"]
AlphaGenomeSource = Literal["alphagenome_api", "alphagenome_atlas_avi"]


@dataclass(frozen=True)
class CrypticExonLocusSpec:
    """Reference genomic specification for one state-gated double-hit cryptic-exon benchmark locus."""

    locus_id: str
    gene_symbol: str
    gene_id: str
    perturbation_id: str
    chrom: str
    pos_1based: int
    ref: str
    alt: str
    window_start_1based: int
    window_end_1based: int
    expected_direction: ExpectedDirection
    tissue_ontology: str
    is_d037_confirmation_chrom: bool = ...
    notes: str = ...


@dataclass(frozen=True)
class AlphaGenomeEvalRecord:
    """One strictly evaluation-only `AlphaGenome` / `Atlas` AVI comparator measurement."""

    locus_id: str
    gene_symbol: str
    source: AlphaGenomeSource
    variant_key: str
    tissue_ontology: str
    splice_score: float | None
    avi_score: float | None
    rna_log2fc: float | None
    status: Literal["OK", "NOT_AVAILABLE", "ERROR"]
    retrieved_utc: str
    provenance_note: str


class EvalOnlyAlphaGenomeGuard:
    """Enforces `D037`/`D038` isolation on external `AlphaGenome` / `Atlas` AVI comparator caches.

    Rules:
        - `allow_training_on_eval_only_outputs` MUST be `False` (any `True` raises `ValueError`).
        - Permits loading ONLY when `mode == "eval_test"` (`"train"` or `"val"` raises `ValueError`).
        - Verifies cache JSON carries `usage_policy == "EVAL_ONLY_NEVER_TRAIN"` and valid SHA-256.
    """

    def __init__(self, *, allow_training_on_eval_only_outputs: bool = ...) -> None: ...

    def assert_eval_only_mode(self, mode: SplitGuardMode) -> None:
        """Raise `ValueError` unless `mode == "eval_test"`."""
        ...

    def validate_cache_payload(self, payload: Mapping[str, object]) -> None:
        """Validate `EVAL_ONLY_NEVER_TRAIN` policy marker and required audit fields."""
        ...


@dataclass(frozen=True)
class PairedBootstrapCI:
    """Paired gene-level nonparametric bootstrap confidence interval for `candidate - comparator`."""

    metric_name: str
    comparator_name: str
    n_genes: int
    n_bootstrap: int
    seed: int
    mean_diff: float
    ci_low: float
    ci_high: float
    ci_strictly_positive: bool


@dataclass(frozen=True)
class NormalizedRecoveryResult:
    """Normalized Recovery of perturbation isoform shift relative to a null/baseline error.

    Definition:
        `normalized_recovery = 1.0 - (candidate_error / baseline_error)`
        where error is the `w_g`-weighted mean isoform JSD (or L1 shift error) across identifiable
        perturbation contrasts. Positive values indicate strict improvement over `baseline_name`;
        `<= 0.0` indicates non-improvement; when `baseline_error <= eps`, returns `0.0` with
        `degenerate_baseline=True`.
    """

    split_name: str
    model_name: str
    baseline_name: str
    candidate_error: float
    baseline_error: float
    normalized_recovery: float
    n_contrasts: int
    degenerate_baseline: bool


@dataclass(frozen=True)
class DeltaJMetricResult:
    """Full-length pairwise coordination `Delta J_{m,m'}` evaluation across multi-site genes."""

    model_name: str
    n_genes_with_pairs: int
    n_active_pairs: int
    mean_abs_delta_j: float
    observed_delta_j_corr: float | None
    delta_j_mae: float | None
    bootstrap_vs_marginal_ci: PairedBootstrapCI | None
    status: GateStatus


@dataclass(frozen=True)
class SplitEvalSummary:
    """Honest per-split quantitative summary for one model on `val` or `test`."""

    split_name: str
    model_name: str
    n_samples: int
    n_identifiable_samples: int
    n_contrasts: int
    weighted_read_nll: float
    mean_jsd: float
    mean_l1: float
    normalized_recovery_vs_meanshift: NormalizedRecoveryResult | None
    normalized_recovery_vs_rhaister: NormalizedRecoveryResult | None
    delta_j_metrics: DeltaJMetricResult


@dataclass(frozen=True)
class SingleTouchTestReceipt:
    """Cryptographic audit receipt proving one-shot, leak-free `test` evaluation (`D037`)."""

    schema_version: int
    evaluated_utc: str
    checkpoint_path: str
    checkpoint_sha256: str
    manifest_sha256: str
    test_sample_ids: tuple[str, ...]
    test_gene_count: int
    confirmation_locked_touched: bool
    receipt_sha256: str


@dataclass(frozen=True)
class GateGS2Report:
    """Complete, `R03`-honest `Gate G-S2` evaluation report across all models, splits, and comparators."""

    schema_version: int
    overall_status: GateStatus
    subgate_statuses: Mapping[str, GateStatus]
    split_summaries: Mapping[str, Mapping[str, SplitEvalSummary]]
    paired_bootstrap_cis: tuple[PairedBootstrapCI, ...]
    alphagenome_eval_records: tuple[AlphaGenomeEvalRecord, ...]
    cryptic_exon_loci: tuple[CrypticExonLocusSpec, ...]
    test_receipt: SingleTouchTestReceipt
    notes: tuple[str, ...]


def load_eval_only_alphagenome_cache(
    cache_path: str | Path,
    *,
    mode: SplitGuardMode = ...,
    guard: EvalOnlyAlphaGenomeGuard | None = None,
) -> tuple[AlphaGenomeEvalRecord, ...]:
    """Load strictly evaluation-only `AlphaGenome` / `Atlas` AVI records from an audited JSON cache."""
    ...


def compute_normalized_recovery(
    candidate_errors: Mapping[str, float],
    baseline_errors: Mapping[str, float],
    *,
    split_name: str,
    model_name: str,
    baseline_name: str,
    weights: Mapping[str, float] | None = None,
    eps: float = ...,
) -> NormalizedRecoveryResult:
    """Compute `w_g`-weighted `Normalized Recovery = 1 - E_cand / E_base` over shared gene/contrast keys."""
    ...


def compute_delta_j_metrics(
    dataset: Stage2Dataset,
    predictions: Mapping[tuple[str, str], BaselinePrediction],
    *,
    model_name: str,
    marginal_predictions: Mapping[tuple[str, str], BaselinePrediction] | None = None,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> DeltaJMetricResult:
    """Compute swap-invariant `Delta J_{m,m'}` coordination metrics and paired CI vs. `J = 0` marginal ablation."""
    ...


def paired_gene_bootstrap_ci(
    candidate_by_gene: Mapping[str, float],
    comparator_by_gene: Mapping[str, float],
    *,
    metric_name: str,
    comparator_name: str,
    higher_is_better: bool = ...,
    n_bootstrap: int = ...,
    alpha: float = ...,
    seed: int = ...,
) -> PairedBootstrapCI:
    """Compute deterministic paired gene-level percentile bootstrap CI for improvement over `comparator`."""
    ...


def evaluate_gate_gs2(
    *,
    test_dataset: Stage2Dataset,
    predictions_by_model: Mapping[str, Mapping[tuple[str, str], BaselinePrediction]],
    primary_model_name: str,
    split_guard: Stage2SplitGuard,
    checkpoint_path: str | Path,
    checkpoint_sha256: str,
    split_name: str = ...,
    alphagenome_records: Sequence[AlphaGenomeEvalRecord] = ...,
    cryptic_exon_loci: Sequence[CrypticExonLocusSpec] = ...,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> GateGS2Report:
    """Execute single-touch `Gate G-S2` evaluation and return an `R03`-honest `GateGS2Report`.

    Rules:
        - Refuses empty `test_dataset`, missing `primary_model_name`, or `confirmation_locked` samples.
        - Never relaxes thresholds: `overall_status == "PASS"` requires every required sub-gate
          (`beat_meanshift_ci`, `beat_rhaister_ci`, `beat_marginal_delta_j_ci`,
          `beat_static_baselines_ci`) to be `"PASS"`; absent cohorts are recorded `"NOT_AVAILABLE"`.
    """
    ...
