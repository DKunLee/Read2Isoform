"""Public interface stub for `read2iso.stage2.rebuild_corpus` (`M14.6-T1`, `D037`/`D045`/`D046`).

Native `Stage 2-D` corpus alignment, identifiability repair, empirical KD-efficacy extraction,
assay-split `Delta J` supervision tagging, and `K562` `Transport` regime partitioning:
  1. Enforces a single `train`-defined transcript vocabulary (`gene_id -> tuple[str, ...]`)
     identically across `train`, `val`, `test`, and `transport` (eliminating per-split
     isoform-index scrambling).
  2. Restores `identifiability_weight = 1.0` strictly on zero-ambiguity diagonal RSEM designs
     (`max row nnz <= 1`, `n_reads > 0`) while leaving multi-mapping/ambiguous long-read
     `ker G` / `kappa_design` weights 100% untouched.
  3. Extracts leak-free empirical RBP knockdown efficacy (`log2fc` and basal control TPM)
     from local ENCODE RSEM/Kallisto quantification TSVs without touching `test` labels.
  4. Classifies samples into assay-split `Delta J` supervision regimes (`long_read_phased` vs.
     `short_read_diagonal`) and masks degenerate 0-count corners during `Delta J` supervision.
  5. Partitions held-out `K562` overlapping-RBP experiments strictly as a separate `Transport`
     regime diagnostic (`0` `K562` contamination in `train`/`val`, `0` overlap with the
     canonical `76`-RBP disjoint `test` partition).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage2.data import GeneLayerBSample, Stage2Dataset
from read2iso.stage2.encode_perturb import (
    EncodeCorpusBuildConfig,
    EncodeExperimentRecord,
    MultiAxisSplitPolicy,
)
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

REBUILD_CORPUS_SCHEMA_VERSION: int
AssaySupervisionMode = Literal["long_read_phased", "short_read_diagonal"]
LONG_READ_PLATFORMS: frozenset[PlatformType]


@dataclass(frozen=True)
class TranscriptVocabMap:
    """Immutable `train`-defined per-gene transcript ordering enforced across all splits.

    Invariants:
        - Every `gene_id` maps to a non-empty tuple of unique transcript IDs (`len >= 2`).
        - Deterministic canonical ordering (`vocab_sha256` binds gene/transcript tuples).
    """

    schema_version: int
    transcripts_by_gene: Mapping[str, tuple[str, ...]]
    n_genes: int
    vocab_sha256: str


@dataclass(frozen=True)
class IdentifiabilityRepairSummary:
    """Audit summary of strictly diagonal RSEM identifiability restoration."""

    n_total_samples: int
    n_previously_identifiable: int
    n_restored_diagonal: int
    n_remaining_ambiguous_unidentifiable: int
    n_identifiable_genes_before: int
    n_identifiable_genes_after: int


@dataclass(frozen=True)
class KdEfficacyRecord:
    """Empirical knockdown efficacy and basal expression metadata for one perturbation sample.

    Invariants:
        - Controls satisfy `is_control == True` and `kd_log2fc == 0.0`.
        - `kd_efficacy_score in [0.0, 1.0]` (`0.0` at control or no knockdown, `1.0` for strong KD).
        - `basal_ctrl_tpm >= 0.0`.
    """

    sample_id: str
    perturbation_id: str
    cell_context: str
    is_control: bool
    target_gene_id: str | None
    treated_tpm: float | None
    basal_ctrl_tpm: float
    kd_log2fc: float
    kd_efficacy_score: float
    is_empirical: bool


@dataclass(frozen=True)
class AssaySupervisionTag:
    """Per-sample assay supervision metadata gating pairwise `Delta J` training loss."""

    sample_id: str
    gene_id: str
    platform: PlatformType
    assay_mode: AssaySupervisionMode
    delta_j_supervision_weight: float
    n_nondegenerate_corners: int


@dataclass(frozen=True)
class TransportSplitSummary:
    """Auditable partition summary for held-out `K562` overlapping-RBP `Transport` experiments (`D045`).

    Invariants:
        - `transport_rbps` is a strict subset of `train_rbps` (seen perturbation in unseen cell context).
        - `transport_rbps` has ZERO overlap with `disjoint_test_rbps` and `val_rbps`.
        - `train` and `val` remain 100% free of `transport_cell_line` (`K562`).
    """

    transport_cell_line: str
    n_transport_experiments: int
    n_transport_rbps: int
    transport_rbps: tuple[str, ...]
    disjoint_overlap_count: int
    val_overlap_count: int
    d037_clean: bool


def is_strictly_diagonal_likelihoods(likelihoods: ReadLikelihoods) -> bool:
    """Return `True` iff `likelihoods.n_reads > 0` and every read maps to at most `1` isoform."""
    ...


def restore_diagonal_rsem_identifiability(
    dataset: Stage2Dataset,
) -> tuple[Stage2Dataset, IdentifiabilityRepairSummary]:
    """Restore `identifiability_weight = 1.0` strictly on zero-ambiguity diagonal RSEM samples.

    Non-diagonal multi-mapping long-read samples keep their original `ker G` / `kappa_design`
    `identifiability_weight` untouched.
    """
    ...


def extract_train_transcript_vocab(train_dataset: Stage2Dataset) -> TranscriptVocabMap:
    """Extract canonical `train`-defined `gene_id -> transcript_ids` vocabulary from `train_dataset`.

    Raises:
        ValueError: Empty `train_dataset` or inconsistent transcript tuples for the same `gene_id`.
    """
    ...


def verify_transcript_vocab_alignment(
    dataset: Stage2Dataset,
    vocab: TranscriptVocabMap,
) -> tuple[bool, tuple[str, ...]]:
    """Verify every shared gene in `dataset` uses the exact `vocab.transcripts_by_gene` tuple."""
    ...


def build_aligned_stage2_dataset(
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    sample_metadata: Mapping[str, Mapping[str, object]],
    *,
    selected_gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
    fixed_vocab: TranscriptVocabMap | None = None,
    cohort_id: str = ...,
    platform: PlatformType = ...,
    config: EncodeCorpusBuildConfig | None = None,
    restore_diagonal_identifiability: bool = ...,
) -> tuple[Stage2Dataset, IdentifiabilityRepairSummary]:
    """Assemble a `D037`-audited `Stage2Dataset` aligned to `fixed_vocab` with optional diagonal repair.

    Guarantees:
        - When `fixed_vocab` is provided, every gene present in `fixed_vocab` receives the exact
          `fixed_vocab.transcripts_by_gene[gid]` ordering (`0` scrambled isoform indices across splits).
        - Control-bound `anchor_logits` (`bind_control_anchors`) are strictly enforced.
    """
    ...


def classify_sample_assay_supervision(
    sample: GeneLayerBSample,
    *,
    short_read_delta_j_weight: float = ...,
    long_read_delta_j_weight: float = ...,
    min_corner_prob: float = ...,
) -> AssaySupervisionTag:
    """Tag a sample as `long_read_phased` or `short_read_diagonal` and compute its `Delta J` supervision weight.

    Invariants:
        - Long-read platforms (`ONT_CDNA`, `ONT_DRNA`, `PACBIO_KINNEX`, `PACBIO_MASSEQ`) receive
          `long_read_delta_j_weight` (default `1.0`).
        - Diagonal short-read samples receive `short_read_delta_j_weight` (default `0.0` for
          assay-split supervision, or downweighted only when all 4 corners exceed `min_corner_prob`).
    """
    ...


def compute_delta_j_supervision_mask(
    samples: Sequence[GeneLayerBSample],
    *,
    short_read_delta_j_weight: float = ...,
    long_read_delta_j_weight: float = ...,
    min_corner_prob: float = ...,
) -> np.ndarray:
    """Return a finite `float64` array of shape `(len(samples),)` with per-sample `Delta J` weights."""
    ...


def extract_empirical_kd_efficacy(
    dataset: Stage2Dataset,
    *,
    quant_dir: str | Path | None = None,
    symbol_to_gene_id: Mapping[str, str] | None = None,
    control_basal_tpm_by_gene: Mapping[str, float] | None = None,
    nominal_kd_log2fc: float = ...,
) -> dict[str, KdEfficacyRecord]:
    """Compute leak-free per-sample KD efficacy records from local ENCODE quant TSVs or nominal fallback.

    Rules:
        - Control samples always receive `kd_log2fc = 0.0` and `kd_efficacy_score = 0.0`.
        - Never accesses any files outside `quant_dir` or any held-out `test` split labels when
          `control_basal_tpm_by_gene` is supplied from `train` controls.
    """
    ...


def partition_k562_transport_experiments(
    experiments: Sequence[EncodeExperimentRecord],
    *,
    train_rbps: frozenset[str],
    val_rbps: frozenset[str],
    disjoint_test_rbps: frozenset[str],
    policy: MultiAxisSplitPolicy,
    transport_cell_line: str = ...,
) -> tuple[tuple[EncodeExperimentRecord, ...], TransportSplitSummary]:
    """Select held-out `K562` experiments whose target RBP is in `train_rbps` and disjoint from `val`/`test`.

    Raises:
        ValueError: Invalid policy or `transport_cell_line` not in `policy.test_cell_lines`.
    """
    ...
