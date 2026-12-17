"""Public interface stub for `read2iso.stage3.ppi_rewire` (`M15-T2`, `D037`/`D038`/`D045`).

Implements leak-free `STRING v12` + `Reactome` isoform-rewired interactome construction:
  1. Strict `STRING v12` channel hygiene (`D045`): admits ONLY `experimental` and `database`
     channels (`combined_exp_db_score = 1 - (1 - e) * (1 - d) >= 0.7`, top `m = 32` neighbors);
     hard-excludes `textmining` and `coexpression` (`tscore`/`ascore`) to prevent ENCODE/Perturb-seq
     leakage.
  2. Bounded deterministic isoform edge retention `w_iso(r, g, k) in [0, 1]` and zero-centered
     within-gene isoform contrast deltas (`abs(mean) < 1e-12`).
  3. Symmetric `K_static` (canonical gene-level leak-free `STRING`) and `K_iso` (isoform-rewired
     `Iso2Struct-PPI`) kernels with exact `< 1e-12` `0 <-> 1` site-label permutation invariance
     in `CPU float64`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from read2iso.stage3.domains_idr import IsoformStructuralDelta

ALLOWED_STRING_CHANNELS: frozenset[str]
FORBIDDEN_STRING_CHANNELS: frozenset[str]
DEFAULT_STRING_MIN_CONFIDENCE: float
DEFAULT_STRING_TOP_M: int

PpiSource = Literal["string_v12_exp_db", "reactome"]


@dataclass(frozen=True)
class StringChannelScores:
    """Normalized `[0, 1]` `STRING v12` channel scores (`textmining`/`coexpression` audited & excluded)."""

    experimental: float
    database: float
    textmining: float = ...
    coexpression: float = ...


@dataclass(frozen=True)
class RawPpiEdge:
    """Unfiltered raw `STRING v12` or `Reactome` gene–gene interaction edge."""

    gene_a: str
    gene_b: str
    source: PpiSource
    channels: StringChannelScores
    reactome_pathway_id: str | None = ...
    interface_domain_ids: tuple[str, ...] = ...


@dataclass(frozen=True)
class LeakFreePpiEdge:
    """Hygiene-verified undirected PPI edge scored strictly from `experimental` + `database` channels."""

    gene_a: str
    gene_b: str
    source: PpiSource
    combined_exp_db_score: float
    interface_domain_ids: tuple[str, ...] = ...
    reactome_pathway_id: str | None = ...


@dataclass(frozen=True)
class StringChannelHygieneConfig:
    """Strict `D045` `STRING v12` channel & degree-cap hygiene configuration.

    Invariants:
        - `0.0 < min_confidence <= 1.0` (default `0.7`).
        - `top_m_neighbors >= 1` (default `32`).
        - `strict_reject_forbidden_channels` MUST be `True` (setting `False` raises `ValueError`).
    """

    min_confidence: float = ...
    top_m_neighbors: int = ...
    strict_reject_forbidden_channels: bool = ...


@dataclass(frozen=True)
class StringHygieneAudit:
    """Cryptographically auditable summary of `STRING v12` channel filtering (`D045`)."""

    n_raw_edges: int
    n_retained_edges: int
    n_dropped_below_threshold: int
    n_dropped_top_m_cap: int
    n_forbidden_channel_only_excluded: int
    max_degree_after_cap: int
    used_channels: tuple[str, ...]
    forbidden_channels_excluded: bool


@dataclass(frozen=True)
class IsoformPpiRewiringConfig:
    """Bounded convex weights mapping proteoform survival & structural deltas to `w_iso in [0, 1]`.

    Invariants:
        - `nmd_weight >= 0`, `domain_weight >= 0`, `topology_weight >= 0`,
          and `abs(nmd_weight + domain_weight + topology_weight - 1.0) < 1e-9`.
        - `0.0 <= min_retention < max_retention <= 1.0`.
        - `0.0 <= reactome_boost <= 0.5`.
    """

    nmd_weight: float = ...
    domain_weight: float = ...
    topology_weight: float = ...
    min_retention: float = ...
    max_retention: float = ...
    reactome_boost: float = ...


@dataclass(frozen=True)
class IsoformEdgeRetention:
    """Isoform-specific edge retention `w_iso(r, g, k)` and zero-centered within-gene contrast."""

    gene_id: str
    transcript_id: str
    partner_gene_id: str
    base_edge_weight: float
    retention_w_iso: float
    rewired_edge_weight: float
    delta_from_gene_mean: float


@dataclass(frozen=True)
class GeneIsoformPpiKernel:
    """Symmetric gene-level static (`K_static`) and isoform-rewired (`K_iso`) PPI kernels."""

    gene_ids: tuple[str, ...]
    gene_static_kernel: np.ndarray
    isoform_rewired_kernel: np.ndarray
    isoform_retention_by_gene: Mapping[str, np.ndarray]
    centered_isoform_deltas_by_gene: Mapping[str, np.ndarray]
    hygiene_audit: StringHygieneAudit


def combine_exp_db_score(experimental: float, database: float) -> float:
    """Compute leak-free noisy-OR score `1 - (1 - e) * (1 - d)` from `experimental` and `database` in `[0, 1]`.

    Raises:
        ValueError: Non-finite input or value outside `[0.0, 1.0]`.
    """
    ...


def filter_leak_free_ppi_edges(
    raw_edges: Sequence[RawPpiEdge],
    *,
    config: StringChannelHygieneConfig | None = None,
    forbidden_genes: frozenset[str] = ...,
) -> tuple[tuple[LeakFreePpiEdge, ...], StringHygieneAudit]:
    """Filter raw PPI edges strictly by `experimental + database >= min_confidence` and top-`m` degree cap.

    Guarantees:
        - Edges supported solely by `textmining` or `coexpression` are always excluded and counted in
          `audit.n_forbidden_channel_only_excluded`.
        - Self-loops and edges touching `forbidden_genes` (`D037`) are unconditionally excluded.
        - Undirected duplicate edges are merged by taking the maximum `combined_exp_db_score`.
        - Every surviving node has degree `<= config.top_m_neighbors` (deterministic tie-breaking).
    """
    ...


def compute_isoform_edge_retention(
    survival_prob: float,
    structural_delta: IsoformStructuralDelta,
    edge: LeakFreePpiEdge,
    *,
    config: IsoformPpiRewiringConfig | None = None,
) -> float:
    """Compute bounded isoform edge retention `w_iso in [min_retention, max_retention]`.

    Guarantees:
        - Monotonically non-decreasing in `survival_prob` and `structural_delta.rigid_domain_retention`.
        - Monotonically non-increasing in `structural_delta.structural_disruption_score`.
        - Domain-interface overlap (`edge.interface_domain_ids`) and `Reactome` curation modulate
          retention while preserving `[min_retention, max_retention]` bounds.
    """
    ...


def build_gene_isoform_ppi_kernel(
    gene_ids: Sequence[str],
    leak_free_edges: Sequence[LeakFreePpiEdge],
    isoform_survival_by_gene: Mapping[str, Mapping[str, float]],
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
    transcript_order_by_gene: Mapping[str, Sequence[str]],
    *,
    hygiene_audit: StringHygieneAudit,
    config: IsoformPpiRewiringConfig | None = None,
    control_isoform_usage_by_gene: Mapping[str, np.ndarray] | None = None,
) -> GeneIsoformPpiKernel:
    """Construct symmetric zero-diagonal `K_static` and `K_iso` kernels plus centered isoform deltas.

    Invariants:
        - Both `gene_static_kernel` and `isoform_rewired_kernel` are finite `(N, N)` symmetric
          `float64` matrices with zero diagonal and entries in `[0.0, 1.0]`.
        - `centered_isoform_deltas_by_gene[g]` has zero mean (`abs(mean) < 1e-12`).
        - Only control/basal `control_isoform_usage_by_gene` may be supplied (never treated counts).
    """
    ...


def verify_ppi_site_swap_invariance(
    kernel: GeneIsoformPpiKernel,
    b_tilde: np.ndarray,
    gene_id: str,
    *,
    tol: float = ...,
) -> float:
    """Verify `0 <-> 1` site-label polarity swap leaves isoform PPI retention & contrast invariant `< tol`."""
    ...
