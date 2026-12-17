"""Public interface stub for `read2iso.stage1r.capture_v2` (`M12.5-T1`, `D038`/`D040`).

Implements hierarchical Empirical-Bayes platform capture calibration for `Stage 1R-C`:
  - Level 1: Sequence-feature ridge prior over `(log_length, short_hinge_lt700,
    long_hinge_gt4000, gc, gc5_minus_gc3, internal_polya_density)` for graceful fallback on
    unseen/novel `Mode B` transcripts and `D037`-locked genes.
  - Level 2: Empirical-Bayes shrunk per-transcript log-capture residual `u_t = (n_t / (n_t + tau)) * r_bar_t`
    fitted strictly on `train`-split multi-platform cohorts with `D037`-locked genes
    (`chr8/9/18` + `20` `M02` reporting genes) unconditionally excluded.

Strictly additive to `M11` (`observation_v2.py`) and `M12` (`calibration_eval.py`);
zero modifications to frozen `src/read2iso/*.py` or existing `.pyi` contracts.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.calibration_eval import CrossPlatformPairResult
from read2iso.stage1r.observation_v2 import PlatformType, RegularizedEMConfig

CAPTURE_V2_SCHEMA_VERSION: str
NUISANCE_FEATURE_NAMES: tuple[str, ...]


def strip_ensembl_version(identifier: str) -> str:
    """Return `identifier` with any trailing Ensembl `.version` suffix removed (e.g. `ENSG000001.12` -> `ENSG000001`)."""
    ...


def resolve_d037_forbidden_genes(
    confirmation_chromosomes: Sequence[str],
    reporting_gene_ids: Sequence[str],
    gene_chromosomes: Mapping[str, str],
) -> frozenset[str]:
    """Resolve exact and version-stripped `D037`-locked gene IDs on confirmation chromosomes or in M02 reporting genes."""
    ...


@dataclass(frozen=True)
class TranscriptNuisanceFeatures:
    """Sequence-derived technical capture nuisance features for one transcript.

    Invariants:
        - `transcript_id` and `gene_id` are non-empty strings.
        - `length > 0`.
        - `gc`, `gc5`, and `gc3` are finite floats in `[0.0, 1.0]`.
        - `internal_polya_density` is a finite float in `[0.0, 1.0]`.
    """

    transcript_id: str
    gene_id: str
    length: int
    gc: float
    gc5: float
    gc3: float
    internal_polya_density: float
    chromosome: str = ...


@dataclass(frozen=True)
class HierarchicalCaptureConfig:
    """Hyperparameters for hierarchical Empirical-Bayes capture calibration (`M12.5`).

    Invariants:
        - `0 < short_hinge_nt < long_hinge_nt`.
        - `ridge_lambda >= 0.0`, `eb_tau > 0.0`.
        - `0.0 < min_expr_prop < 1.0`, `min_gene_reads > 0.0`, `log_eps > 0.0`.
        - `0.0 < min_weight < max_weight`.
        - `max_isoforms_per_gene >= 2`.
        - `terminal_window_nt >= 1`, `polya_window_nt >= 1`, `0.0 < polya_min_a_fraction <= 1.0`.
    """

    short_hinge_nt: float = ...
    long_hinge_nt: float = ...
    ridge_lambda: float = ...
    eb_tau: float = ...
    min_expr_prop: float = ...
    min_gene_reads: float = ...
    log_eps: float = ...
    min_weight: float = ...
    max_weight: float = ...
    max_isoforms_per_gene: int = ...
    terminal_window_nt: int = ...
    polya_window_nt: int = ...
    polya_min_a_fraction: float = ...


@dataclass(frozen=True)
class HierarchicalCaptureCalibrator:
    """Fitted hierarchical Empirical-Bayes platform capture efficiency model `w_t^(p) > 0`.

    Combines a Level-1 ridge prior over `NUISANCE_FEATURE_NAMES` with a Level-2 Empirical-Bayes
    shrunk per-transcript residual `u_t`. For unseen/novel transcripts (`n_t == 0`) or genes in
    `excluded_gene_ids` (`D037` locked genes), `u_t = 0.0` so prediction falls back cleanly to Level 1.
    """

    platform: PlatformType
    config: HierarchicalCaptureConfig
    feature_names: tuple[str, ...]
    feature_mean: np.ndarray
    feature_std: np.ndarray
    level1_coef: np.ndarray
    level1_intercept: float
    level2_log_residuals: Mapping[str, float]
    level2_obs_counts: Mapping[str, int]
    excluded_gene_ids: frozenset[str]
    training_sample_ids: tuple[str, ...]

    def level1_log_weights(
        self,
        features: Sequence[TranscriptNuisanceFeatures],
    ) -> np.ndarray:
        """Predict unclipped Level-1 sequence-feature prior log-weights `mu_t` for `features`."""
        ...

    def capture_weights(
        self,
        transcript_ids: Sequence[str],
        features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
        *,
        gene_ids: Sequence[str] | None = None,
        allow_level2: bool = ...,
    ) -> np.ndarray:
        """Predict strictly positive finite capture weights `w_t in [min_weight, max_weight]`.

        Sign convention matches `PlatformCaptureCalibrator`: `w_t = observed / reference`, so
        multiplying `ReadLikelihoods` column `k` by `w_k` makes EM infer `pi_k proportional to c_k / w_k`.
        When `allow_level2=False`, or `transcript_id` is unseen, or its `gene_id` (exact or
        version-stripped) is in `excluded_gene_ids`, Level-2 residual is forced to `0.0`.
        """
        ...

    def calibrate_likelihoods(
        self,
        record: ReadLikelihoods,
        transcript_ids: Sequence[str],
        features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
        *,
        allow_level2: bool = ...,
    ) -> ReadLikelihoods:
        """Return a new `ReadLikelihoods` with columns scaled by `capture_weights(...)` (canonical CSR).

        Raises:
            ValueError: If `len(transcript_ids) != record.n_isoforms`.
        """
        ...

    def audit_no_forbidden_genes(
        self,
        transcript_to_gene: Mapping[str, str],
        forbidden_gene_ids: Sequence[str] | frozenset[str] | None = None,
    ) -> tuple[str, ...]:
        """Return sorted tuple of any `level2_log_residuals` transcripts belonging to forbidden genes (empty == clean)."""
        ...


def extract_transcript_nuisance_features(
    fasta_path: str | Path,
    *,
    terminal_window_nt: int = ...,
    polya_window_nt: int = ...,
    polya_min_a_fraction: float = ...,
    gene_chromosomes: Mapping[str, str] | None = None,
) -> dict[str, TranscriptNuisanceFeatures]:
    """Parse plain or gzipped transcript FASTA and extract `TranscriptNuisanceFeatures` per transcript ID.

    Supports GENCODE pipe headers (`tid|gid|...`) and single-token spike-in headers (`tid`).
    Internal poly(A) density excludes the terminal 3' `polya_window_nt` bases to avoid conflating
    canonical 3' poly(A) tails with internal A-rich priming tracts.
    """
    ...


def fit_hierarchical_calibrators(
    counts_by_context: Mapping[str, Mapping[PlatformType, Mapping[str, Mapping[str, float]]]],
    *,
    sample_split_roles: Mapping[str, SplitRole],
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
    forbidden_gene_ids: Sequence[str] | frozenset[str] = ...,
    sample_id_map: Mapping[tuple[str, PlatformType], str] | None = None,
    config: HierarchicalCaptureConfig | None = None,
) -> dict[PlatformType, HierarchicalCaptureCalibrator]:
    """Fit per-platform `HierarchicalCaptureCalibrator` models strictly on `train`-split contexts.

    Args:
        counts_by_context: Nested mapping `context_id -> platform -> gene_id -> transcript_id -> count`.
        sample_split_roles: Authoritative split roles; every training context (and mapped sample ID
            if `sample_id_map` is provided) must have role `"train"`.
        features_by_transcript: Optional sequence-feature map for Level-1 ridge prior.
        forbidden_gene_ids: Gene IDs (exact or Ensembl base) excluded from BOTH Level-1 and Level-2 fitting.
        sample_id_map: Optional `(context_id, platform) -> manifest sample_id` map checked against `sample_split_roles`.
        config: Optional `HierarchicalCaptureConfig`.

    Raises:
        ValueError: Empty `counts_by_context`, any non-`"train"` or missing split role (leakage guard),
            invalid platform key, negative/non-finite counts, or zero eligible shared training genes.
    """
    ...


def evaluate_hierarchical_cross_platform_pair(
    split_name: str,
    platform_a: PlatformType,
    platform_b: PlatformType,
    records_a: Mapping[str, ReadLikelihoods],
    records_b: Mapping[str, ReadLikelihoods],
    gene_to_transcripts_a: Mapping[str, Sequence[str]],
    gene_to_transcripts_b: Mapping[str, Sequence[str]],
    calibrator_a: HierarchicalCaptureCalibrator | None,
    calibrator_b: HierarchicalCaptureCalibrator | None,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
    *,
    allow_level2: bool = ...,
    em_config: RegularizedEMConfig | None = None,
    max_mae: float = ...,
) -> CrossPlatformPairResult:
    """Compare regularized-EM isoform proportions across two platforms before/after hierarchical calibration.

    Raises:
        ValueError: No shared genes with matching ordered transcript IDs, or `max_mae <= 0`.
    """
    ...


def save_hierarchical_calibrator(
    path: str | Path,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator],
) -> str:
    """Persist a platform map of `HierarchicalCaptureCalibrator` objects as canonical UTF-8 JSON; return SHA-256 digest."""
    ...


def load_hierarchical_calibrator(
    path: str | Path,
) -> dict[PlatformType, HierarchicalCaptureCalibrator]:
    """Load and validate a persisted `HierarchicalCaptureCalibrator` JSON bundle."""
    ...
