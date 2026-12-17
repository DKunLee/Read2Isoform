"""Public interface stub for `read2iso.stage2.features` (`M14-T1`, `D037`/`D038`/`D041`).

Bridges real `GRCh38` genomic sequences + GENCODE v44 annotations, persisted isoform
perturbation count matrices (`Longcell` Jurkat, `LongBench` lung lines, and Option A
public ENCODE RBP KD / `SRRM4` tables), and Colab-extracted open-weight backbone caches
(`johahi/flashzoi-replicate-0` MIT, `google/cellgemma-e4b` Apache 2.0) into `D037`-audited
`Stage2Dataset` objects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage2.data import GeneLayerBSample, Stage2DataConfig, Stage2Dataset
from read2iso.stage2.guards import (
    BackboneRole,
    OpenWeightLicenseRegistry,
    SplitGuardMode,
    Stage2SplitGuard,
)

FEATURE_CACHE_SCHEMA_VERSION: int

PerturbationVectorSource = Literal["cached_cellgemma", "deterministic_context"]


@dataclass(frozen=True)
class GenomicLocusSpec:
    """Annotated `GRCh38` gene locus and splice-junction coordinate specification.

    Invariants:
        - `0 <= window_start <= tx_start < tx_end <= window_end`.
        - `strand` is `"+"` or `"-"`.
        - Every `(donor, acceptor)` in `exon_junction_coords` satisfies `donor < acceptor`.
    """

    gene_id: str
    gene_symbol: str
    chrom: str
    strand: Literal["+", "-"]
    tx_start: int
    tx_end: int
    window_start: int
    window_end: int
    exon_junction_coords: tuple[tuple[int, int], ...]
    transcript_ids: tuple[str, ...]


@dataclass(frozen=True)
class GeneSequenceWindow:
    """Extracted uppercase DNA sequence window (`A/C/G/T/N`) centered on a `D037`-clean gene locus.

    Invariants:
        - `len(sequence) == window_bp > 0`.
        - `0.0 <= gc_fraction <= 1.0`.
        - `len(sequence_sha256) == 64` (lowercase hex SHA-256 of UTF-8 `sequence`).
    """

    locus: GenomicLocusSpec
    sequence: str
    center_bp: int
    window_bp: int
    site_offsets_bp: tuple[tuple[int, int], ...]
    gc_fraction: float
    sequence_sha256: str


@dataclass(frozen=True)
class PerturbationDescriptor:
    """Cell-context and perturbation vector triple bound to one `sample_id`.

    Invariants:
        - `cell_state_vector`, `pert_vector`, and `control_pert_vector` are finite 1-D `float64` arrays.
        - `pert_vector.shape == control_pert_vector.shape`.
        - Whenever `is_control is True`, `np.array_equal(pert_vector, control_pert_vector)` holds
          identically so `CellGemmaLoRABackbone` emits exact zero `z_trans`.
    """

    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    moa_family: str
    is_control: bool
    cell_state_vector: np.ndarray
    pert_vector: np.ndarray
    control_pert_vector: np.ndarray
    source_kind: PerturbationVectorSource


@dataclass(frozen=True)
class FeatureCacheManifest:
    """Cryptographically verified metadata paired with an open-weight `.npz` embedding cache."""

    schema_version: int
    backbone_model_id: str
    backbone_role: BackboneRole
    embedding_dim: int
    n_entries: int
    weights_sha256: str
    entry_keys: tuple[str, ...]
    metadata: Mapping[str, object]


class CachedEmbeddingStore:
    """Atomic, SHA-256-verified `.npz` + `.json` store for open-weight `cis`/`trans` embeddings.

    Security & Licensing Invariants:
        - Every `save` and `load` calls `assert_trainable_backbone_allowed(backbone_model_id)`
          so `AlphaGenome`, `AlphaGenome Atlas`, `AlphaGenome 2`, and `AlphaFold 3` embeddings
          can NEVER be persisted into or loaded from a training feature cache (`D037`/`D038`).
        - All arrays are validated finite (`np.all(np.isfinite(arr))`) and loaded with
          `allow_pickle=False`.
    """

    def __init__(
        self,
        *,
        backbone_model_id: str,
        backbone_role: BackboneRole,
        embeddings: Mapping[str, np.ndarray],
        metadata: Mapping[str, object] | None = None,
        registry: OpenWeightLicenseRegistry | None = None,
    ) -> None: ...

    @property
    def manifest(self) -> FeatureCacheManifest: ...

    def keys(self) -> tuple[str, ...]:
        """Return sorted tuple of cached embedding keys."""
        ...

    def contains(self, key: str) -> bool:
        """Return `True` if `key` is stored."""
        ...

    def get(self, key: str) -> np.ndarray:
        """Return a read-only `float64` copy of the cached embedding for `key`."""
        ...

    def save(self, cache_path: str | Path) -> FeatureCacheManifest:
        """Atomically persist `<cache_path>` (`.npz`) and `<cache_path>.manifest.json` with SHA-256."""
        ...

    @classmethod
    def load(
        cls,
        cache_path: str | Path,
        *,
        expected_sha256: str | None = None,
        registry: OpenWeightLicenseRegistry | None = None,
    ) -> CachedEmbeddingStore:
        """Load, license-verify, and SHA-256-verify a persisted `CachedEmbeddingStore` (`allow_pickle=False`)."""
        ...


def extract_gene_junction_windows(
    gtf_path: str | Path,
    fasta_path: str | Path,
    gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    *,
    window_bp: int = ...,
    max_genes: int | None = ...,
    allow_d037_eval_only: bool = ...,
) -> dict[str, GeneSequenceWindow]:
    """Extract centered `GRCh38` DNA windows & exon-junction offsets for requested genes.

    Rules:
        - By default (`allow_d037_eval_only=False`), enforces `split_guard.filter_gene_ids` and
          rejects any gene on `confirmation_chromosomes` (`chr8`, `chr9`, `chr18`) or `20` `M02`
          reporting genes so `D037`-locked loci never enter training/val feature caches.
        - `window_bp` must be a positive even integer (`N`-padded cleanly at contig boundaries).
        - Negative-strand genes are reverse-complemented into `5' -> 3'` transcript orientation.
    """
    ...


def build_perturbation_descriptors(
    samples: Sequence[GeneLayerBSample],
    *,
    cell_embedding_store: CachedEmbeddingStore | None = None,
    pert_embedding_store: CachedEmbeddingStore | None = None,
    state_dim: int = ...,
    pert_dim: int = ...,
) -> dict[str, PerturbationDescriptor]:
    """Build deterministic or `CellGemma`-cached `(cell_state, pert, control_pert)` vectors keyed by `sample_id`.

    Guarantees:
        - Every sample with `sample.is_control is True` satisfies
          `np.array_equal(desc.pert_vector, desc.control_pert_vector)`.
        - Non-control samples in a `(cohort_id, cell_context)` share that context's canonical
          `control_pert_vector` while having a distinct `pert_vector` unless `perturbation_id`
          equals the control label.
    """
    ...


def apply_cached_backbone_embeddings(
    dataset: Stage2Dataset,
    cis_embedding_store: CachedEmbeddingStore,
    *,
    split_guard: Stage2SplitGuard,
    strict: bool = ...,
) -> Stage2Dataset:
    """Attach verified open-weight `Flashzoi` cis-embeddings to `GeneLayerBSample` records.

    Key convention in `cis_embedding_store`:
        - Per-gene site-choice arrays keyed as `f"{gene_id}::choice0"` and `f"{gene_id}::choice1"`
          with shape `(M_sites, D_cis_in)` (or exact base Ensembl ID without version suffix).
        - Raises `ValueError` if `split_guard.audit_gene_ids_clean` fails, if embedding shapes do
          not match `(M_sites, D_cis_in)`, or if a gene is missing when `strict=True`.
        - Rebuilds `WithinPlatformContrastPair`s deterministically on the updated samples.
    """
    ...


def load_perturbation_matrix_samples(
    tsv_path: str | Path,
    *,
    cohort_id: str,
    cell_context: str,
    platform: PlatformType,
    batch_id: str,
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode = ...,
    control_perturbation_ids: frozenset[str] = ...,
    moa_by_perturbation: Mapping[str, str] | None = None,
    data_config: Stage2DataConfig | None = None,
    max_genes: int | None = ...,
) -> Stage2Dataset:
    """Ingest a persisted isoform count/proportion perturbation TSV into a `D037`-audited `Stage2Dataset`.

    Supported long-format tabular schemas (auto-detected from header):
        1. Canonical read2iso schema: `sample_id, perturbation_id, gene_id, transcript_id, count`
           (optional `cell_context`, `moa_family`, `is_control`).
        2. `Longcell` Jurkat isoform summary schema (`gene`, `isoform`/`transcript_id`,
           `perturbation`/`guide`/`group`, count/proportion columns).

    Rules:
        - Calls `split_guard.assert_roles_allowed(allowed_roles, mode=mode)`.
        - Filters out all `D037`-forbidden genes via `split_guard.filter_gene_ids`.
        - Constructs diagonal unit-likelihood `ReadLikelihoods` preserving exact isoform counts,
          computes `DesignIdentifiabilityReport` & `w_g(kappa_design)`, and pairs within-platform
          `(treated, control)` `WithinPlatformContrastPair`s.
    """
    ...


def merge_stage2_datasets(
    datasets: Sequence[Stage2Dataset],
    *,
    split_guard: Stage2SplitGuard,
) -> Stage2Dataset:
    """Merge multiple `D037`-audited `Stage2Dataset` instances and rebuild within-platform contrasts.

    Raises:
        ValueError: Empty `datasets` or any `D037`-forbidden gene detected across inputs.
    """
    ...
