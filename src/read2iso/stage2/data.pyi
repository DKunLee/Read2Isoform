"""Public interface stub for `read2iso.stage2.data` (`M13-T1`, `D037`/`D038`/`D040`).

Loads split-isolated `IsoPerturbBench v1` `Layer B` read-likelihood shards (`a_srk`),
applies persisted `M12.5` `HierarchicalCaptureCalibrator` weights (`capture_v2.py`),
computes `w_g(kappa_design)` identifiability weights (`tokenizer_v2.py`) so unidentifiable
loci do not corrupt gradients, and assembles within-platform `(treated, control)` perturbation
`Delta` contrast pairs.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.capture_v2 import HierarchicalCaptureCalibrator, TranscriptNuisanceFeatures
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage1r.tokenizer_v2 import DesignIdentifiabilityReport
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

@dataclass(frozen=True)
class IdentifiabilityWeightConfig:
    """Hyperparameters mapping `DesignIdentifiabilityReport` (`kappa_design`, `ker G`) to `w_g in [0, 1]`.

    Invariants:
        - `1.0 <= kappa_good < kappa_bad`.
        - `0.0 <= unidentifiable_weight < 1.0` (default `0.0`).
        - `decay_power > 0.0` (default `1.0`).
    """

    kappa_good: float = ...
    kappa_bad: float = ...
    unidentifiable_weight: float = ...
    decay_power: float = ...


def compute_kappa_weight(
    report: DesignIdentifiabilityReport,
    config: IdentifiabilityWeightConfig | None = None,
) -> float:
    """Compute monotone bounded gene-level supervision weight `w_g(kappa_design) in [unidentifiable_weight, 1.0]`.

    Rules:
        - Returns `config.unidentifiable_weight` (default `0.0`) whenever
          `report.status == "UNIDENTIFIABLE"`, `report.nullspace_dim > 0`,
          `not np.isfinite(report.kappa_design)`, or `report.kappa_design >= config.kappa_bad`.
        - Returns `1.0` whenever full-rank and `report.kappa_design <= config.kappa_good`.
        - Smoothly decays via `unidentifiable_weight + (1 - unidentifiable_weight) * (1 - t) ** decay_power`
          for `t = (log(kappa_design) - log(kappa_good)) / (log(kappa_bad) - log(kappa_good))` in `(0, 1)`.
    """
    ...


@dataclass(frozen=True)
class Stage2DataConfig:
    """Configuration for loading `Stage 2` `Layer B` datasets from `data/isoperturbbench_v1/`."""

    allowed_roles: frozenset[SplitRole] = ...
    mode: SplitGuardMode = ...
    max_genes_per_shard: int | None = ...
    max_reads_per_gene: int | None = ...
    min_reads_per_gene: int = ...
    apply_capture_calibration: bool = ...
    allow_level2_calibration: bool = ...
    cis_in_dim: int = ...
    iso_in_dim: int = ...
    unk_in_dim: int = ...
    identifiability_config: IdentifiabilityWeightConfig = ...
    seed: int = ...


@dataclass(frozen=True)
class GeneLayerBSample:
    """One `D037`-clean `(sample, gene)` `Layer B` observation paired with centered site/isoform inputs.

    Shape invariants:
        - `K_total = likelihoods.n_isoforms == len(transcript_ids) >= 2`.
        - `K_known = K_total - 1` if `has_unk` else `K_total` (`K_known >= 1`).
        - `anchor_logits` has shape `(K_total,)`, finite float64, zero-centered (`abs(mean) < 1e-10`).
        - `b_tilde` has shape `(K_known, M_sites)` with entries in `{-0.5, +0.5}` (`M_sites >= 0`).
        - `active_pairs` contains pairs `(m, mp)` with `0 <= m < mp < M_sites`.
        - `site_choice0_features` and `site_choice1_features` have shape `(M_sites, D_cis_in)`.
        - `pair_distances` has shape `(len(active_pairs),)` with finite non-negative values.
        - `isoform_features` has shape `(K_known, D_iso_in)` and is within-gene centered when `K_known > 1`.
        - `unk_features` has shape `(D_unk_in,)`.
        - `0.0 <= identifiability_weight <= 1.0`.
    """

    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    platform: PlatformType
    batch_id: str
    is_control: bool
    gene_id: str
    transcript_ids: tuple[str, ...]
    has_unk: bool
    likelihoods: ReadLikelihoods
    identifiability: DesignIdentifiabilityReport
    identifiability_weight: float
    anchor_logits: np.ndarray
    b_tilde: np.ndarray
    active_pairs: tuple[tuple[int, int], ...]
    site_choice0_features: np.ndarray
    site_choice1_features: np.ndarray
    pair_distances: np.ndarray
    isoform_features: np.ndarray
    unk_features: np.ndarray
    is_mode_b_expanded: bool = ...


@dataclass(frozen=True)
class WithinPlatformContrastPair:
    """Matched within-platform `(treated, control)` gene pair canceling residual platform/lab capture bias (`D040`).

    Invariants:
        - `treated.cohort_id == control.cohort_id`
        - `treated.cell_context == control.cell_context`
        - `treated.platform == control.platform`
        - `treated.gene_id == control.gene_id`
        - `treated.transcript_ids == control.transcript_ids`
        - `control.is_control` is `True` and `treated.is_control` is `False`.
    """

    cohort_id: str
    cell_context: str
    platform: PlatformType
    gene_id: str
    treated: GeneLayerBSample
    control: GeneLayerBSample


@dataclass(frozen=True)
class LayerBBatch:
    """Collated mini-batch of `GeneLayerBSample` records and matched within-platform `Delta` contrast pairs."""

    samples: tuple[GeneLayerBSample, ...]
    contrast_pairs: tuple[WithinPlatformContrastPair, ...]
    platform_indices: np.ndarray
    batch_indices: np.ndarray
    identifiability_weights: np.ndarray


class Stage2Dataset:
    """Immutable, `D037`-audited collection of `GeneLayerBSample` records and within-platform contrast pairs."""

    samples: tuple[GeneLayerBSample, ...]
    contrast_pairs: tuple[WithinPlatformContrastPair, ...]

    def __init__(
        self,
        samples: Sequence[GeneLayerBSample],
        contrast_pairs: Sequence[WithinPlatformContrastPair] = ...,
    ) -> None: ...

    def __len__(self) -> int: ...

    def __getitem__(self, index: int) -> GeneLayerBSample: ...

    def gene_ids(self) -> frozenset[str]:
        """Return unique gene IDs present in `samples`."""
        ...

    def platform_vocab(self) -> tuple[PlatformType, ...]:
        """Return sorted unique `PlatformType` values present in `samples`."""
        ...

    def batch_vocab(self) -> tuple[str, ...]:
        """Return sorted unique `batch_id` strings present in `samples`."""
        ...


def build_within_platform_contrasts(
    samples: Sequence[GeneLayerBSample],
) -> tuple[WithinPlatformContrastPair, ...]:
    """Deterministically pair non-control samples with matching controls on `(cohort_id, cell_context, platform, gene_id)`."""
    ...


def load_stage2_split_dataset(
    store_root: str | Path,
    split_guard: Stage2SplitGuard,
    *,
    calibrators: Mapping[PlatformType, HierarchicalCaptureCalibrator] | None = None,
    features_by_transcript: Mapping[str, TranscriptNuisanceFeatures] | None = None,
    config: Stage2DataConfig | None = None,
) -> Stage2Dataset:
    """Load split-isolated `Layer B` shards from `store_root`, enforce `D037` gene filtering, calibrate `a_srk`, and compute `w_g(kappa_design)`.

    Raises:
        ValueError: Invalid `config`, disallowed split roles, or `D037` leakage violation.
    """
    ...


def collate_layer_b_batch(
    samples: Sequence[GeneLayerBSample],
    *,
    platform_to_index: Mapping[PlatformType, int] | None = None,
    batch_to_index: Mapping[str, int] | None = None,
    contrast_pairs: Sequence[WithinPlatformContrastPair] = ...,
) -> LayerBBatch:
    """Collate `samples` into a `LayerBBatch` with deterministic platform/batch indices and `w_g` weights.

    Raises:
        ValueError: Empty `samples` or unknown platform/batch when explicit vocabularies are provided.
    """
    ...
