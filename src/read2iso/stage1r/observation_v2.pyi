"""Public interface stub for `read2iso.stage1r.observation_v2` (`M11-T2`, `D038`).

Provides unified `spearfish` delta-mapping + `minimap2` BAM observation adapters,
RT/PCR artifact filtering (preserving `D037` `Artifact` vs. `Isoform` `UNK` decomposition),
training-only length+GC `PlatformCaptureCalibrator` (`ONT_CDNA` <-> `ONT_DRNA` <-> `PACBIO_KINNEX`),
and collapse-proof regularized Phase-2 EM over canonical `ReadLikelihoods`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.observation import CoverageModel, KeptRead

PlatformType = Literal["ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX", "ILLUMINA_SR"]
ArtifactClass = Literal["CLEAN", "RT_TEMPLATE_SWITCH", "INTERNAL_POLYA_PRIMING", "NONCANONICAL_LOW_SUPPORT"]

@dataclass(frozen=True)
class SpearfishHit:
    """One read-to-transcript delta-mapping record parsed from `spearfish` TSV or PAF output.

    Attributes:
        read_name: Query read identifier.
        transcript_id: Target transcript identifier.
        start: 0-based inclusive start coordinate on target transcript.
        end: 0-based exclusive end coordinate on target transcript (`end > start`).
        delta_score: Non-positive score difference `score - score_best <= 0.0` (0.0 for best hit).
        mapq: Optional mapping quality (`>= 0`).
        read_length: Query read length in nucleotides (`> 0`).
    """

    read_name: str
    transcript_id: str
    start: int
    end: int
    delta_score: float
    read_length: int
    mapq: int = ...

@dataclass(frozen=True)
class ArtifactFilterConfig:
    """Thresholds for flagging RT template-switching and internal poly(A) priming artifacts."""

    min_repeat_len_for_rt_switch: int = ...
    min_polya_a_fraction: float = ...
    polya_window_nt: int = ...
    min_canonical_junction_support: int = ...

@dataclass(frozen=True)
class ReadArtifactCall:
    """Per-read artifact verdict preserving `D037` `Artifact` vs. `Isoform` accounting."""

    read_name: str
    artifact_class: ArtifactClass
    is_artifact: bool
    reason: str

@dataclass(frozen=True)
class CaptureCalibrationConfig:
    """Configuration for length + GC platform capture-bias calibration (`CQN`/spline offset)."""

    n_length_knots: int = ...
    n_gc_knots: int = ...
    ridge_lambda: float = ...
    min_weight: float = ...
    max_weight: float = ...

@dataclass(frozen=True)
class PlatformCaptureCalibrator:
    """Fitted platform capture efficiency model `w(length, gc) > 0` for one `PlatformType`.

    Fitted strictly on training/control transcripts (zero held-out leakage). Applies bounded
    positive multiplicative capture corrections to per-isoform likelihood columns so
    cross-platform `ONT_CDNA` <-> `ONT_DRNA` <-> `PACBIO_KINNEX` abundance estimates align
    within `< 0.02` MAE.
    """

    platform: PlatformType
    config: CaptureCalibrationConfig
    length_knots: np.ndarray
    gc_knots: np.ndarray
    coef: np.ndarray
    intercept: float

    @classmethod
    def fit(
        cls,
        platform: PlatformType,
        transcript_lengths: np.ndarray,
        transcript_gc: np.ndarray,
        observed_counts: np.ndarray,
        reference_abundances: np.ndarray,
        config: CaptureCalibrationConfig | None = None,
    ) -> PlatformCaptureCalibrator:
        """Fit regularized log-capture spline `log w(L, GC)` from training/control observations.

        Raises:
            ValueError: Shape mismatch, non-positive lengths, GC outside `[0, 1]`,
                negative counts/abundances, or fewer than `4` positive-abundance training points.
        """
        ...

    def capture_weights(
        self,
        transcript_lengths: np.ndarray,
        transcript_gc: np.ndarray,
    ) -> np.ndarray:
        """Predict strictly positive finite capture efficiency weights `w_k in [min_weight, max_weight]`."""
        ...

    def calibrate_likelihoods(
        self,
        record: ReadLikelihoods,
        transcript_lengths: np.ndarray,
        transcript_gc: np.ndarray,
    ) -> ReadLikelihoods:
        """Return a new `ReadLikelihoods` with columns scaled by `capture_weights(L, GC)` (canonical CSR)."""
        ...

@dataclass(frozen=True)
class RegularizedEMConfig:
    """Configuration for collapse-proof regularized Phase-2 EM (`D038`).

    Attributes:
        prior_strength: Symmetric or prior-weighted Dirichlet pseudocount mass `alpha_0 > 0` preventing
            spurious collapse to zero on supported isoforms.
        damping: Step damping `beta in (0, 1]` for monotone safeguarded updates (`1.0` = standard MAP-EM).
        min_prob: Strictly positive numerical floor `epsilon_min > 0` on supported columns.
        tol: KKT stopping tolerance (`<= 1e-10`).
        max_iter: Maximum EM iterations (`>= 1`).
    """

    prior_strength: float = ...
    damping: float = ...
    min_prob: float = ...
    tol: float = ...
    max_iter: int = ...

@dataclass(frozen=True)
class RegularizedEMResult:
    """Output of `fit_regularized_phase2_em` with explicit monotonicity, KKT, and collapse diagnostics."""

    pi: np.ndarray
    penalized_ll: float
    data_ll: float
    kkt_residual: float
    n_iter: int
    converged: bool
    monotone_violations: int
    collapsed_supported_isoforms: int

def parse_spearfish_tsv(path: str | Path) -> tuple[SpearfishHit, ...]:
    """Stream-parse `spearfish` TSV delta-mapping output into validated `SpearfishHit` records."""
    ...

def parse_spearfish_paf(path: str | Path) -> tuple[SpearfishHit, ...]:
    """Stream-parse `spearfish` PAF output (with `de`/`AS` or `ds` delta tags) into validated `SpearfishHit` records."""
    ...

def spearfish_hits_to_kept_reads(
    hits: Sequence[SpearfishHit],
    transcript_to_index: Mapping[str, int],
    *,
    score_prob_denom: float = ...,
    min_delta_score: float | None = ...,
) -> tuple[KeptRead, ...]:
    """Convert `SpearfishHit` records to canonical `read2iso.observation.KeptRead` with weights `exp(delta / D)`.

    Raises:
        ValueError: `score_prob_denom <= 0` or invalid hit coordinates.
    """
    ...

def classify_read_artifacts(
    read_names: Sequence[str],
    *,
    junction_direct_repeat_lengths: Mapping[str, int] | None = None,
    downstream_genomic_sequences: Mapping[str, str] | None = None,
    canonical_junction_support: Mapping[str, int] | None = None,
    config: ArtifactFilterConfig | None = None,
) -> tuple[ReadArtifactCall, ...]:
    """Classify each read as `CLEAN` or a specific RT/PCR artifact class without dropping reads silently."""
    ...

def fit_regularized_phase2_em(
    record: ReadLikelihoods,
    prior_pi: np.ndarray | None = None,
    config: RegularizedEMConfig | None = None,
    *,
    capture_weights: np.ndarray | None = None,
) -> RegularizedEMResult:
    """Fit damped Dirichlet-regularized Phase-2 EM on canonical `ReadLikelihoods`.

    When `capture_weights` (`w > 0`) is supplied, optimizes the concave read-fraction
    objective over `theta_k = w_k * pi_k / sum_j(w_j * pi_j)` and maps back to molar
    isoform abundances via `pi_k = (theta_k / w_k) / sum_j(theta_j / w_j)`.

    Guarantees:
        - `pi` sums to `1.0` within `1e-12`, `np.all(np.isfinite(pi))`, and every isoform column with
          nonzero read likelihood support satisfies `pi[k] >= config.min_prob` (`collapsed_supported_isoforms == 0`).
        - Penalized log-likelihood is non-decreasing across iterations (`monotone_violations == 0`, within `1e-12` tolerance).
        - When `converged` is `True`, `kkt_residual <= config.tol`.

    Raises:
        ValueError: Invalid `prior_pi` shape/entries, invalid `capture_weights`, or invalid `RegularizedEMConfig`.
    """
    ...

def build_calibrated_gene_likelihoods(
    kept_reads: Sequence[KeptRead],
    transcript_ids: Sequence[str],
    gene_id: str,
    sample_id: str,
    *,
    time: float = ...,
    replicate: int = ...,
    transcript_lengths: np.ndarray | None = None,
    transcript_gc: np.ndarray | None = None,
    calibrator: PlatformCaptureCalibrator | None = None,
    coverage_model: CoverageModel | None = None,
    artifact_calls: Mapping[str, ReadArtifactCall] | None = None,
    unk_transcript_indices: Sequence[int] = ...,
    include_unk_column: bool = ...,
) -> tuple[ReadLikelihoods, Mapping[str, int]]:
    """Build platform-calibrated canonical `ReadLikelihoods` (`a_srk`) and `D037` `Artifact` vs. `Isoform` read counts.

    Returns:
        `(record, accounting)` where `accounting` contains `"clean_known_reads"`,
        `"isoform_unk_reads"`, `"artifact_unk_reads"`, and `"total_reads"`.
    """
    ...
