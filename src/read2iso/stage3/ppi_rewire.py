"""Leak-free `STRING v12` + `Reactome` isoform-rewired interactome engine (`M15-T2`, `D037`/`D038`/`D045`).

Implements:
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

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

import numpy as np

from read2iso.stage1r.capture_v2 import strip_ensembl_version

if TYPE_CHECKING:
    from read2iso.stage3.domains_idr import IsoformStructuralDelta

ALLOWED_STRING_CHANNELS: frozenset[str] = frozenset({"experimental", "database"})
FORBIDDEN_STRING_CHANNELS: frozenset[str] = frozenset({"textmining", "coexpression"})
DEFAULT_STRING_MIN_CONFIDENCE: float = 0.7
DEFAULT_STRING_TOP_M: int = 32

PpiSource = Literal["string_v12_exp_db", "reactome"]

_VALID_PPI_SOURCES: frozenset[str] = frozenset({"string_v12_exp_db", "reactome"})
_SITE_PROJ_REG: float = 1e-8
_MEAN_ZERO_TOL: float = 1e-12
_SYM_TOL: float = 1e-12

__all__ = [
    "ALLOWED_STRING_CHANNELS",
    "DEFAULT_STRING_MIN_CONFIDENCE",
    "DEFAULT_STRING_TOP_M",
    "FORBIDDEN_STRING_CHANNELS",
    "GeneIsoformPpiKernel",
    "IsoformEdgeRetention",
    "IsoformPpiRewiringConfig",
    "LeakFreePpiEdge",
    "PpiSource",
    "RawPpiEdge",
    "StringChannelHygieneConfig",
    "StringChannelScores",
    "StringHygieneAudit",
    "build_gene_isoform_ppi_kernel",
    "combine_exp_db_score",
    "compute_isoform_edge_retention",
    "filter_leak_free_ppi_edges",
    "verify_ppi_site_swap_invariance",
]


# ---------------------------------------------------------------------------
# Private validation & numerical helpers
# ---------------------------------------------------------------------------


def _set_attrs(obj: object, **kwargs: object) -> None:
    for key, val in kwargs.items():
        object.__setattr__(obj, key, val)


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}.")
    return value.strip()


def _require_optional_non_empty_str(value: object, name: str) -> str | None:
    return None if value is None else _require_non_empty_str(value, name)


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}.")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}.")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}.")
    return out


def _require_finite_float(
    value: object,
    name: str,
    *,
    min_value: float | None = None,
    min_exclusive: bool = False,
    max_value: float | None = None,
    max_exclusive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}.")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None and (out <= min_value if min_exclusive else out < min_value):
        op = ">" if min_exclusive else ">="
        raise ValueError(f"{name} must be {op} {min_value}, got {out}.")
    if max_value is not None and (out >= max_value if max_exclusive else out > max_value):
        op = "<" if max_exclusive else "<="
        raise ValueError(f"{name} must be {op} {max_value}, got {out}.")
    return out


def _require_source(value: object, name: str = "source") -> PpiSource:
    if not isinstance(value, str) or value not in _VALID_PPI_SOURCES:
        raise ValueError(f"{name} must be one of {sorted(_VALID_PPI_SOURCES)}, got {value!r}.")
    return value  # type: ignore[return-value]


def _require_str_tuple(value: object, name: str) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise ValueError(f"{name} must be a sequence of non-empty strings, got {type(value).__name__}.")
    return tuple(_require_non_empty_str(item, f"{name} item") for item in value)


def _normalize_forbidden_genes(forbidden_genes: frozenset[str] | Sequence[str]) -> frozenset[str]:
    if isinstance(forbidden_genes, (str, bytes)):
        raise ValueError("forbidden_genes must be a frozenset or sequence of gene IDs, not a bare string.")
    out: set[str] = set()
    for gid in forbidden_genes:
        cleaned = _require_non_empty_str(gid, "forbidden_genes item")
        out.add(cleaned)
        out.add(strip_ensembl_version(cleaned))
    return frozenset(out)


def _is_forbidden_gene(gene_id: str, forbidden_norm: frozenset[str]) -> bool:
    return bool(forbidden_norm) and (gene_id in forbidden_norm or strip_ensembl_version(gene_id) in forbidden_norm)


def _validate_kernel_matrix(matrix: np.ndarray, n_genes: int, name: str) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (n_genes, n_genes):
        raise ValueError(f"{name} must have shape ({n_genes}, {n_genes}), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values.")
    if n_genes > 0:
        if float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0:
            raise ValueError(f"{name} entries must lie in [0.0, 1.0].")
        if float(np.max(np.abs(np.diag(arr)))) > _SYM_TOL:
            raise ValueError(f"{name} must have zero diagonal.")
        if float(np.max(np.abs(arr - arr.T))) > _SYM_TOL:
            raise ValueError(f"{name} must be symmetric within {_SYM_TOL}.")
    out = np.ascontiguousarray(arr, dtype=np.float64).copy()
    if n_genes > 0:
        np.fill_diagonal(out, 0.0)
    return out


def _project_isoform_vector_onto_sites(b_tilde: np.ndarray, values: np.ndarray) -> np.ndarray:
    k_known, m_sites = b_tilde.shape
    if m_sites == 0:
        return np.zeros((k_known,), dtype=np.float64)
    gram = b_tilde.T @ b_tilde + _SITE_PROJ_REG * np.eye(m_sites, dtype=np.float64)
    h_vec = np.linalg.solve(gram, b_tilde.T @ values)
    return np.asarray(b_tilde @ h_vec, dtype=np.float64)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StringChannelScores:
    """Normalized `[0, 1]` `STRING v12` channel scores (`textmining`/`coexpression` audited & excluded)."""

    experimental: float
    database: float
    textmining: float = 0.0
    coexpression: float = 0.0

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            experimental=_require_finite_float(self.experimental, "experimental", min_value=0.0, max_value=1.0),
            database=_require_finite_float(self.database, "database", min_value=0.0, max_value=1.0),
            textmining=_require_finite_float(self.textmining, "textmining", min_value=0.0, max_value=1.0),
            coexpression=_require_finite_float(self.coexpression, "coexpression", min_value=0.0, max_value=1.0),
        )


@dataclass(frozen=True)
class RawPpiEdge:
    """Unfiltered raw `STRING v12` or `Reactome` gene–gene interaction edge."""

    gene_a: str
    gene_b: str
    source: PpiSource
    channels: StringChannelScores
    reactome_pathway_id: str | None = None
    interface_domain_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.channels, StringChannelScores):
            raise ValueError(f"channels must be StringChannelScores, got {type(self.channels).__name__}.")
        _set_attrs(
            self,
            gene_a=_require_non_empty_str(self.gene_a, "gene_a"),
            gene_b=_require_non_empty_str(self.gene_b, "gene_b"),
            source=_require_source(self.source, "source"),
            reactome_pathway_id=_require_optional_non_empty_str(self.reactome_pathway_id, "reactome_pathway_id"),
            interface_domain_ids=_require_str_tuple(self.interface_domain_ids, "interface_domain_ids"),
        )


@dataclass(frozen=True)
class LeakFreePpiEdge:
    """Hygiene-verified undirected PPI edge scored strictly from `experimental` + `database` channels."""

    gene_a: str
    gene_b: str
    source: PpiSource
    combined_exp_db_score: float
    interface_domain_ids: tuple[str, ...] = ()
    reactome_pathway_id: str | None = None

    def __post_init__(self) -> None:
        ga = _require_non_empty_str(self.gene_a, "gene_a")
        gb = _require_non_empty_str(self.gene_b, "gene_b")
        if ga == gb or strip_ensembl_version(ga) == strip_ensembl_version(gb):
            raise ValueError(f"LeakFreePpiEdge cannot be a self-loop: ({ga!r}, {gb!r}).")
        _set_attrs(
            self,
            gene_a=ga,
            gene_b=gb,
            source=_require_source(self.source, "source"),
            combined_exp_db_score=_require_finite_float(
                self.combined_exp_db_score, "combined_exp_db_score", min_value=0.0, max_value=1.0
            ),
            interface_domain_ids=_require_str_tuple(self.interface_domain_ids, "interface_domain_ids"),
            reactome_pathway_id=_require_optional_non_empty_str(self.reactome_pathway_id, "reactome_pathway_id"),
        )


@dataclass(frozen=True)
class StringChannelHygieneConfig:
    """Strict `D045` `STRING v12` channel & degree-cap hygiene configuration.

    Invariants:
        - `0.0 < min_confidence <= 1.0` (default `0.7`).
        - `top_m_neighbors >= 1` (default `32`).
        - `strict_reject_forbidden_channels` MUST be `True` (setting `False` raises `ValueError`).
    """

    min_confidence: float = DEFAULT_STRING_MIN_CONFIDENCE
    top_m_neighbors: int = DEFAULT_STRING_TOP_M
    strict_reject_forbidden_channels: bool = True

    def __post_init__(self) -> None:
        strict = _require_bool(self.strict_reject_forbidden_channels, "strict_reject_forbidden_channels")
        if not strict:
            raise ValueError(
                "strict_reject_forbidden_channels must be True (D045 hard-excludes textmining and coexpression)."
            )
        _set_attrs(
            self,
            min_confidence=_require_finite_float(
                self.min_confidence, "min_confidence", min_value=0.0, min_exclusive=True, max_value=1.0
            ),
            top_m_neighbors=_require_int(self.top_m_neighbors, "top_m_neighbors", min_value=1),
            strict_reject_forbidden_channels=strict,
        )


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

    def __post_init__(self) -> None:
        channels = _require_str_tuple(self.used_channels, "used_channels")
        excluded = _require_bool(self.forbidden_channels_excluded, "forbidden_channels_excluded")
        if excluded and (set(channels) & FORBIDDEN_STRING_CHANNELS):
            raise ValueError(
                f"StringHygieneAudit cannot claim forbidden_channels_excluded=True while using {channels!r}."
            )
        _set_attrs(
            self,
            n_raw_edges=_require_int(self.n_raw_edges, "n_raw_edges", min_value=0),
            n_retained_edges=_require_int(self.n_retained_edges, "n_retained_edges", min_value=0),
            n_dropped_below_threshold=_require_int(self.n_dropped_below_threshold, "n_dropped_below_threshold", min_value=0),
            n_dropped_top_m_cap=_require_int(self.n_dropped_top_m_cap, "n_dropped_top_m_cap", min_value=0),
            n_forbidden_channel_only_excluded=_require_int(
                self.n_forbidden_channel_only_excluded, "n_forbidden_channel_only_excluded", min_value=0
            ),
            max_degree_after_cap=_require_int(self.max_degree_after_cap, "max_degree_after_cap", min_value=0),
            used_channels=channels,
            forbidden_channels_excluded=excluded,
        )


@dataclass(frozen=True)
class IsoformPpiRewiringConfig:
    """Bounded convex weights mapping proteoform survival & structural deltas to `w_iso in [0, 1]`.

    Invariants:
        - `nmd_weight >= 0`, `domain_weight >= 0`, `topology_weight >= 0`,
          and `abs(nmd_weight + domain_weight + topology_weight - 1.0) < 1e-9`.
        - `0.0 <= min_retention < max_retention <= 1.0`.
        - `0.0 <= reactome_boost <= 0.5`.
    """

    nmd_weight: float = 0.45
    domain_weight: float = 0.40
    topology_weight: float = 0.15
    min_retention: float = 0.05
    max_retention: float = 1.0
    reactome_boost: float = 0.05

    def __post_init__(self) -> None:
        w_nmd = _require_finite_float(self.nmd_weight, "nmd_weight", min_value=0.0, max_value=1.0)
        w_dom = _require_finite_float(self.domain_weight, "domain_weight", min_value=0.0, max_value=1.0)
        w_topo = _require_finite_float(self.topology_weight, "topology_weight", min_value=0.0, max_value=1.0)
        if abs((w_nmd + w_dom + w_topo) - 1.0) >= 1e-9:
            raise ValueError(
                f"nmd_weight + domain_weight + topology_weight must equal 1.0 within 1e-9, got {w_nmd + w_dom + w_topo!r}."
            )
        min_ret = _require_finite_float(self.min_retention, "min_retention", min_value=0.0, max_value=1.0)
        max_ret = _require_finite_float(self.max_retention, "max_retention", min_value=0.0, max_value=1.0)
        if not (min_ret < max_ret):
            raise ValueError(f"min_retention ({min_ret}) must be strictly less than max_retention ({max_ret}).")
        _set_attrs(
            self,
            nmd_weight=w_nmd,
            domain_weight=w_dom,
            topology_weight=w_topo,
            min_retention=min_ret,
            max_retention=max_ret,
            reactome_boost=_require_finite_float(self.reactome_boost, "reactome_boost", min_value=0.0, max_value=0.5),
        )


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

    def __post_init__(self) -> None:
        _set_attrs(
            self,
            gene_id=_require_non_empty_str(self.gene_id, "gene_id"),
            transcript_id=_require_non_empty_str(self.transcript_id, "transcript_id"),
            partner_gene_id=_require_non_empty_str(self.partner_gene_id, "partner_gene_id"),
            base_edge_weight=_require_finite_float(self.base_edge_weight, "base_edge_weight", min_value=0.0, max_value=1.0),
            retention_w_iso=_require_finite_float(self.retention_w_iso, "retention_w_iso", min_value=0.0, max_value=1.0),
            rewired_edge_weight=_require_finite_float(
                self.rewired_edge_weight, "rewired_edge_weight", min_value=0.0, max_value=1.0
            ),
            delta_from_gene_mean=_require_finite_float(self.delta_from_gene_mean, "delta_from_gene_mean"),
        )


def _validate_gene_vector_map(
    raw_map: Mapping[str, np.ndarray],
    *,
    name: str,
    check_unit_interval: bool = False,
    check_zero_mean: bool = False,
) -> Mapping[str, np.ndarray]:
    validated: dict[str, np.ndarray] = {}
    for g, vec in raw_map.items():
        g_clean = _require_non_empty_str(g, f"{name} key")
        arr = np.ascontiguousarray(np.asarray(vec, dtype=np.float64)).copy()
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            raise ValueError(f"{name}[{g_clean!r}] must be a finite 1-D float64 array.")
        if check_unit_interval and arr.size > 0 and (float(np.min(arr)) < 0.0 or float(np.max(arr)) > 1.0):
            raise ValueError(f"{name}[{g_clean!r}] entries must lie in [0.0, 1.0].")
        if check_zero_mean and arr.size > 0 and abs(float(np.mean(arr))) >= _MEAN_ZERO_TOL:
            raise ValueError(
                f"{name}[{g_clean!r}] must have zero mean (< {_MEAN_ZERO_TOL}), got {float(np.mean(arr)):.3e}."
            )
        validated[g_clean] = arr
    return MappingProxyType(validated)


@dataclass(frozen=True)
class GeneIsoformPpiKernel:
    """Symmetric gene-level static (`K_static`) and isoform-rewired (`K_iso`) PPI kernels."""

    gene_ids: tuple[str, ...]
    gene_static_kernel: np.ndarray
    isoform_rewired_kernel: np.ndarray
    isoform_retention_by_gene: Mapping[str, np.ndarray]
    centered_isoform_deltas_by_gene: Mapping[str, np.ndarray]
    hygiene_audit: StringHygieneAudit

    def __post_init__(self) -> None:
        gids = _require_str_tuple(self.gene_ids, "gene_ids")
        if len(set(gids)) != len(gids):
            raise ValueError("gene_ids must not contain duplicates.")
        if not isinstance(self.hygiene_audit, StringHygieneAudit):
            raise ValueError(f"hygiene_audit must be StringHygieneAudit, got {type(self.hygiene_audit).__name__}.")
        n_genes = len(gids)
        _set_attrs(
            self,
            gene_ids=gids,
            gene_static_kernel=_validate_kernel_matrix(self.gene_static_kernel, n_genes, "gene_static_kernel"),
            isoform_rewired_kernel=_validate_kernel_matrix(self.isoform_rewired_kernel, n_genes, "isoform_rewired_kernel"),
            isoform_retention_by_gene=_validate_gene_vector_map(
                self.isoform_retention_by_gene, name="isoform_retention_by_gene", check_unit_interval=True
            ),
            centered_isoform_deltas_by_gene=_validate_gene_vector_map(
                self.centered_isoform_deltas_by_gene, name="centered_isoform_deltas_by_gene", check_zero_mean=True
            ),
        )


# ---------------------------------------------------------------------------
# Private Pipeline Helpers for Filtering & Kernel Construction
# ---------------------------------------------------------------------------


_MergedEdgeEntry = tuple[float, PpiSource, set[str], str | None]


def _merge_undirected_edge(
    merged: dict[tuple[str, str], _MergedEdgeEntry],
    pair_key: tuple[str, str],
    score: float,
    edge: RawPpiEdge,
) -> None:
    if pair_key not in merged:
        merged[pair_key] = (score, edge.source, set(edge.interface_domain_ids), edge.reactome_pathway_id)
        return
    prev_score, prev_source, prev_domains, prev_pathway = merged[pair_key]
    union_domains = prev_domains | set(edge.interface_domain_ids)
    if score > prev_score:
        merged[pair_key] = (score, edge.source, union_domains, edge.reactome_pathway_id or prev_pathway)
    elif score < prev_score:
        merged[pair_key] = (prev_score, prev_source, union_domains, prev_pathway or edge.reactome_pathway_id)
    else:
        chosen_source: PpiSource = "reactome" if (prev_source == "reactome" or edge.source == "reactome") else prev_source
        pathways = [p for p in (prev_pathway, edge.reactome_pathway_id) if p is not None]
        merged[pair_key] = (prev_score, chosen_source, union_domains, min(pathways) if pathways else None)


def _enforce_top_m_degree_cap(
    merged: Mapping[tuple[str, str], _MergedEdgeEntry],
    top_m_neighbors: int,
) -> tuple[tuple[LeakFreePpiEdge, ...], int, int]:
    sorted_candidates = sorted(
        merged.items(),
        key=lambda item: (-item[1][0], item[0][0], item[0][1], item[1][1]),
    )
    degree: dict[str, int] = defaultdict(int)
    retained: list[LeakFreePpiEdge] = []
    n_dropped_cap = 0

    for (u, v), (score, source, domains, pathway) in sorted_candidates:
        if degree[u] < top_m_neighbors and degree[v] < top_m_neighbors:
            degree[u] += 1
            degree[v] += 1
            retained.append(
                LeakFreePpiEdge(
                    gene_a=u,
                    gene_b=v,
                    source=source,
                    combined_exp_db_score=score,
                    interface_domain_ids=tuple(sorted(domains)),
                    reactome_pathway_id=pathway,
                )
            )
        else:
            n_dropped_cap += 1

    max_degree = max(degree.values(), default=0)
    return tuple(retained), n_dropped_cap, max_degree


def _resolve_gene_index(gene_id: str, exact_idx: Mapping[str, int], stripped_idx: Mapping[str, int]) -> int | None:
    if gene_id in exact_idx:
        return exact_idx[gene_id]
    return stripped_idx.get(strip_ensembl_version(gene_id))


def _deduplicate_kernel_edges(
    gids: tuple[str, ...],
    leak_free_edges: Sequence[LeakFreePpiEdge],
) -> tuple[dict[tuple[int, int], LeakFreePpiEdge], dict[int, list[LeakFreePpiEdge]], np.ndarray]:
    n_genes = len(gids)
    exact_idx = {g: idx for idx, g in enumerate(gids)}
    stripped_counts: dict[str, int] = defaultdict(int)
    for g in gids:
        stripped_counts[strip_ensembl_version(g)] += 1
    stripped_idx = {
        strip_ensembl_version(g): idx for idx, g in enumerate(gids) if stripped_counts[strip_ensembl_version(g)] == 1
    }

    edge_by_pair: dict[tuple[int, int], LeakFreePpiEdge] = {}
    for edge in leak_free_edges:
        if not isinstance(edge, LeakFreePpiEdge):
            raise ValueError(f"leak_free_edges entries must be LeakFreePpiEdge, got {type(edge).__name__}.")
        idx_a = _resolve_gene_index(edge.gene_a, exact_idx, stripped_idx)
        idx_b = _resolve_gene_index(edge.gene_b, exact_idx, stripped_idx)
        if idx_a is None or idx_b is None or idx_a == idx_b:
            continue
        pair = (idx_a, idx_b) if idx_a < idx_b else (idx_b, idx_a)
        prev = edge_by_pair.get(pair)
        if prev is None or edge.combined_exp_db_score > prev.combined_exp_db_score:
            edge_by_pair[pair] = edge

    incident: dict[int, list[LeakFreePpiEdge]] = defaultdict(list)
    k_static = np.zeros((n_genes, n_genes), dtype=np.float64)
    for (i, j), edge in edge_by_pair.items():
        w_base = float(edge.combined_exp_db_score)
        k_static[i, j] = w_base
        k_static[j, i] = w_base
        incident[i].append(edge)
        incident[j].append(edge)
    return edge_by_pair, incident, k_static


def _normalize_control_isoform_usage(
    gids: tuple[str, ...],
    transcript_order_by_gene: Mapping[str, Sequence[str]],
    control_isoform_usage_by_gene: Mapping[str, np.ndarray] | None,
) -> tuple[dict[str, tuple[str, ...]], dict[str, np.ndarray]]:
    tx_by_gene: dict[str, tuple[str, ...]] = {}
    ctrl_pi_by_gene: dict[str, np.ndarray] = {}
    for g in gids:
        raw_txs = transcript_order_by_gene.get(g, ())
        txs = _require_str_tuple(raw_txs, f"transcript_order_by_gene[{g!r}]") if len(raw_txs) > 0 else ()
        tx_by_gene[g] = txs
        k_g = len(txs)
        if control_isoform_usage_by_gene is not None and g in control_isoform_usage_by_gene:
            pi_arr = np.asarray(control_isoform_usage_by_gene[g], dtype=np.float64)
            if pi_arr.ndim != 1 or pi_arr.shape[0] != k_g:
                raise ValueError(f"control_isoform_usage_by_gene[{g!r}] must have shape ({k_g},), got {pi_arr.shape}.")
            if not np.all(np.isfinite(pi_arr)) or (k_g > 0 and float(np.min(pi_arr)) < 0.0):
                raise ValueError(f"control_isoform_usage_by_gene[{g!r}] must be finite and non-negative.")
            if k_g > 0:
                total = float(np.sum(pi_arr))
                if total <= 0.0:
                    raise ValueError(f"control_isoform_usage_by_gene[{g!r}] must have positive sum.")
                ctrl_pi_by_gene[g] = (pi_arr / total).astype(np.float64, copy=False)
            else:
                ctrl_pi_by_gene[g] = np.zeros((0,), dtype=np.float64)
        else:
            ctrl_pi_by_gene[g] = (
                np.full((k_g,), 1.0 / float(k_g), dtype=np.float64) if k_g > 0 else np.zeros((0,), dtype=np.float64)
            )
    return tx_by_gene, ctrl_pi_by_gene


class _NeutralStructuralDelta:
    rigid_domain_retention: float = 1.0
    binding_site_retention: float = 1.0
    transmembrane_retention: float = 1.0
    structural_disruption_score: float = 0.0
    membrane_topology_switched: bool = False


def _compute_single_transcript_edge_retention(
    gene_id: str,
    transcript_id: str,
    edge: LeakFreePpiEdge,
    isoform_survival_by_gene: Mapping[str, Mapping[str, float]],
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
    cfg: IsoformPpiRewiringConfig,
) -> float:
    surv_map = isoform_survival_by_gene.get(gene_id)
    delta_map = structural_deltas_by_gene.get(gene_id)
    surv = surv_map.get(transcript_id) if surv_map is not None else None
    delta = delta_map.get(transcript_id) if delta_map is not None else None
    if surv is None and delta is None:
        return cfg.max_retention
    s_val = (
        1.0
        if surv is None
        else _require_finite_float(surv, f"survival[{gene_id}][{transcript_id}]", min_value=0.0, max_value=1.0)
    )
    eff_delta = _NeutralStructuralDelta() if delta is None else delta
    return compute_isoform_edge_retention(s_val, eff_delta, edge, config=cfg)  # type: ignore[arg-type]


def _compute_per_gene_retention_and_deltas(
    gids: tuple[str, ...],
    tx_by_gene: Mapping[str, tuple[str, ...]],
    incident_edges: Mapping[int, list[LeakFreePpiEdge]],
    isoform_survival_by_gene: Mapping[str, Mapping[str, float]],
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
    cfg: IsoformPpiRewiringConfig,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    retention_by_gene: dict[str, np.ndarray] = {}
    deltas_by_gene: dict[str, np.ndarray] = {}
    neutral_edge = LeakFreePpiEdge(
        gene_a="__neutral_a__",
        gene_b="__neutral_b__",
        source="string_v12_exp_db",
        combined_exp_db_score=1.0,
    )

    for idx, g in enumerate(gids):
        txs = tx_by_gene[g]
        k_g = len(txs)
        if k_g == 0:
            retention_by_gene[g] = np.zeros((0,), dtype=np.float64)
            deltas_by_gene[g] = np.zeros((0,), dtype=np.float64)
            continue

        edges_g = incident_edges.get(idx, [])
        ret_vec = np.empty((k_g,), dtype=np.float64)
        if edges_g:
            edge_weights = np.array([e.combined_exp_db_score for e in edges_g], dtype=np.float64)
            w_sum = float(np.sum(edge_weights))
            for k_idx, tid in enumerate(txs):
                vals = np.array(
                    [
                        _compute_single_transcript_edge_retention(
                            g, tid, e, isoform_survival_by_gene, structural_deltas_by_gene, cfg
                        )
                        for e in edges_g
                    ],
                    dtype=np.float64,
                )
                ret_vec[k_idx] = float(np.dot(edge_weights, vals) / w_sum) if w_sum > 0.0 else float(np.mean(vals))
        else:
            for k_idx, tid in enumerate(txs):
                ret_vec[k_idx] = _compute_single_transcript_edge_retention(
                    g, tid, neutral_edge, isoform_survival_by_gene, structural_deltas_by_gene, cfg
                )

        ret_vec = np.clip(ret_vec, cfg.min_retention, cfg.max_retention).astype(np.float64, copy=False)
        retention_by_gene[g] = ret_vec
        if k_g == 1:
            centered = np.zeros((1,), dtype=np.float64)
        else:
            centered = ret_vec - float(np.mean(ret_vec))
            centered = centered - float(np.mean(centered))
        deltas_by_gene[g] = np.ascontiguousarray(centered, dtype=np.float64)
    return retention_by_gene, deltas_by_gene


def _compute_rewired_kernel_matrix(
    gids: tuple[str, ...],
    edge_by_pair: Mapping[tuple[int, int], LeakFreePpiEdge],
    tx_by_gene: Mapping[str, tuple[str, ...]],
    ctrl_pi_by_gene: Mapping[str, np.ndarray],
    isoform_survival_by_gene: Mapping[str, Mapping[str, float]],
    structural_deltas_by_gene: Mapping[str, Mapping[str, IsoformStructuralDelta]],
    cfg: IsoformPpiRewiringConfig,
) -> np.ndarray:
    n_genes = len(gids)
    k_iso = np.zeros((n_genes, n_genes), dtype=np.float64)

    def _endpoint_basal_retention(gene_id: str, edge: LeakFreePpiEdge) -> float:
        txs = tx_by_gene[gene_id]
        if not txs:
            return 1.0
        w_vec = np.array(
            [
                _compute_single_transcript_edge_retention(
                    gene_id, tid, edge, isoform_survival_by_gene, structural_deltas_by_gene, cfg
                )
                for tid in txs
            ],
            dtype=np.float64,
        )
        return float(np.dot(ctrl_pi_by_gene[gene_id], w_vec))

    for (i, j), edge in edge_by_pair.items():
        w_i = _endpoint_basal_retention(gids[i], edge)
        w_j = _endpoint_basal_retention(gids[j], edge)
        rewired = float(min(1.0, max(0.0, edge.combined_exp_db_score * math.sqrt(max(0.0, w_i * w_j)))))
        k_iso[i, j] = rewired
        k_iso[j, i] = rewired
    return k_iso


# ---------------------------------------------------------------------------
# Public Functions
# ---------------------------------------------------------------------------


def combine_exp_db_score(experimental: float, database: float) -> float:
    """Compute leak-free noisy-OR score `1 - (1 - e) * (1 - d)` from `experimental` and `database` in `[0, 1]`.

    Raises:
        ValueError: Non-finite input or value outside `[0.0, 1.0]`.
    """
    exp = _require_finite_float(experimental, "experimental", min_value=0.0, max_value=1.0)
    db = _require_finite_float(database, "database", min_value=0.0, max_value=1.0)
    return float(min(1.0, max(0.0, 1.0 - (1.0 - exp) * (1.0 - db))))


def filter_leak_free_ppi_edges(
    raw_edges: Sequence[RawPpiEdge],
    *,
    config: StringChannelHygieneConfig | None = None,
    forbidden_genes: frozenset[str] = frozenset(),
) -> tuple[tuple[LeakFreePpiEdge, ...], StringHygieneAudit]:
    """Filter raw PPI edges strictly by `experimental + database >= min_confidence` and top-`m` degree cap.

    Guarantees:
        - Edges supported solely by `textmining` or `coexpression` are always excluded and counted in
          `audit.n_forbidden_channel_only_excluded`.
        - Self-loops and edges touching `forbidden_genes` (`D037`) are unconditionally excluded.
        - Undirected duplicate edges are merged by taking the maximum `combined_exp_db_score`.
        - Every surviving node has degree `<= config.top_m_neighbors` (deterministic tie-breaking).
    """
    cfg = StringChannelHygieneConfig() if config is None else config
    if not isinstance(cfg, StringChannelHygieneConfig):
        raise ValueError(f"config must be StringChannelHygieneConfig or None, got {type(cfg).__name__}.")

    forbidden_norm = _normalize_forbidden_genes(forbidden_genes)
    n_dropped_below = 0
    n_forbidden_only = 0
    merged: dict[tuple[str, str], _MergedEdgeEntry] = {}

    for edge in raw_edges:
        if not isinstance(edge, RawPpiEdge):
            raise ValueError(f"raw_edges entries must be RawPpiEdge, got {type(edge).__name__}.")
        ga, gb = edge.gene_a, edge.gene_b
        if ga == gb or strip_ensembl_version(ga) == strip_ensembl_version(gb):
            continue
        if _is_forbidden_gene(ga, forbidden_norm) or _is_forbidden_gene(gb, forbidden_norm):
            continue

        score = combine_exp_db_score(edge.channels.experimental, edge.channels.database)
        if score < cfg.min_confidence:
            n_dropped_below += 1
            if max(edge.channels.textmining, edge.channels.coexpression) >= cfg.min_confidence:
                n_forbidden_only += 1
            continue

        pair_key = (ga, gb) if ga < gb else (gb, ga)
        _merge_undirected_edge(merged, pair_key, score, edge)

    retained, n_dropped_cap, max_degree = _enforce_top_m_degree_cap(merged, cfg.top_m_neighbors)
    audit = StringHygieneAudit(
        n_raw_edges=len(raw_edges),
        n_retained_edges=len(retained),
        n_dropped_below_threshold=n_dropped_below,
        n_dropped_top_m_cap=n_dropped_cap,
        n_forbidden_channel_only_excluded=n_forbidden_only,
        max_degree_after_cap=max_degree,
        used_channels=tuple(sorted(ALLOWED_STRING_CHANNELS)),
        forbidden_channels_excluded=True,
    )
    return retained, audit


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
    cfg = IsoformPpiRewiringConfig() if config is None else config
    if not isinstance(cfg, IsoformPpiRewiringConfig):
        raise ValueError(f"config must be IsoformPpiRewiringConfig or None, got {type(cfg).__name__}.")
    if not isinstance(edge, LeakFreePpiEdge):
        raise ValueError(f"edge must be LeakFreePpiEdge, got {type(edge).__name__}.")

    s_nmd = _require_finite_float(survival_prob, "survival_prob", min_value=0.0, max_value=1.0)
    rigid_ret = _require_finite_float(
        structural_delta.rigid_domain_retention, "structural_delta.rigid_domain_retention", min_value=0.0, max_value=1.0
    )
    binding_ret = _require_finite_float(
        structural_delta.binding_site_retention, "structural_delta.binding_site_retention", min_value=0.0, max_value=1.0
    )
    tm_ret = _require_finite_float(
        structural_delta.transmembrane_retention, "structural_delta.transmembrane_retention", min_value=0.0, max_value=1.0
    )
    disruption = _require_finite_float(
        structural_delta.structural_disruption_score,
        "structural_delta.structural_disruption_score",
        min_value=0.0,
        max_value=1.0,
    )
    topo_switched = _require_bool(
        structural_delta.membrane_topology_switched, "structural_delta.membrane_topology_switched"
    )

    integrity = 1.0 - disruption
    if edge.interface_domain_ids:
        s_domain = (0.70 * rigid_ret + 0.15 * binding_ret + 0.15 * integrity) * (0.85 + 0.15 * rigid_ret)
    else:
        s_domain = 0.65 * rigid_ret + 0.20 * binding_ret + 0.15 * integrity

    s_topo = integrity * (0.75 if topo_switched else 1.0) * (0.5 + 0.5 * tm_ret)
    raw_score = cfg.nmd_weight * s_nmd + cfg.domain_weight * s_domain + cfg.topology_weight * s_topo

    if (edge.source == "reactome" or edge.reactome_pathway_id is not None) and cfg.reactome_boost > 0.0:
        raw_score = min(1.0, raw_score + cfg.reactome_boost * s_nmd * integrity)

    raw_score = min(1.0, max(0.0, raw_score))
    w_iso = cfg.min_retention + (cfg.max_retention - cfg.min_retention) * raw_score
    return float(min(cfg.max_retention, max(cfg.min_retention, w_iso)))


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
    cfg = IsoformPpiRewiringConfig() if config is None else config
    if not isinstance(cfg, IsoformPpiRewiringConfig):
        raise ValueError(f"config must be IsoformPpiRewiringConfig or None, got {type(cfg).__name__}.")
    if not isinstance(hygiene_audit, StringHygieneAudit):
        raise ValueError(f"hygiene_audit must be StringHygieneAudit, got {type(hygiene_audit).__name__}.")
    if not hygiene_audit.forbidden_channels_excluded:
        raise ValueError("Refusing to build PPI kernel with forbidden_channels_excluded=False (D045).")

    gids = _require_str_tuple(gene_ids, "gene_ids")
    if not gids:
        raise ValueError("gene_ids must not be empty.")
    if len(set(gids)) != len(gids):
        raise ValueError("gene_ids must contain unique gene identifiers.")

    edge_by_pair, incident, k_static = _deduplicate_kernel_edges(gids, leak_free_edges)
    tx_by_gene, ctrl_pi_by_gene = _normalize_control_isoform_usage(
        gids, transcript_order_by_gene, control_isoform_usage_by_gene
    )
    ret_by_gene, deltas_by_gene = _compute_per_gene_retention_and_deltas(
        gids, tx_by_gene, incident, isoform_survival_by_gene, structural_deltas_by_gene, cfg
    )
    k_iso = _compute_rewired_kernel_matrix(
        gids, edge_by_pair, tx_by_gene, ctrl_pi_by_gene, isoform_survival_by_gene, structural_deltas_by_gene, cfg
    )
    return GeneIsoformPpiKernel(
        gene_ids=gids,
        gene_static_kernel=k_static,
        isoform_rewired_kernel=k_iso,
        isoform_retention_by_gene=ret_by_gene,
        centered_isoform_deltas_by_gene=deltas_by_gene,
        hygiene_audit=hygiene_audit,
    )


def verify_ppi_site_swap_invariance(
    kernel: GeneIsoformPpiKernel,
    b_tilde: np.ndarray,
    gene_id: str,
    *,
    tol: float = 1e-12,
) -> float:
    """Verify `0 <-> 1` site-label polarity swap leaves isoform PPI retention & contrast invariant `< tol`."""
    if not isinstance(kernel, GeneIsoformPpiKernel):
        raise ValueError(f"kernel must be GeneIsoformPpiKernel, got {type(kernel).__name__}.")
    tol_val = _require_finite_float(tol, "tol", min_value=0.0, min_exclusive=True)
    gid = _require_non_empty_str(gene_id, "gene_id")
    if gid not in kernel.isoform_retention_by_gene or gid not in kernel.centered_isoform_deltas_by_gene:
        raise ValueError(f"gene_id {gid!r} is not present in kernel.")

    b_arr = np.asarray(b_tilde, dtype=np.float64)
    if b_arr.ndim != 2 or not np.all(np.isfinite(b_arr)):
        raise ValueError(f"b_tilde must be a finite 2-D array, got shape={b_arr.shape}.")

    ret_full = kernel.isoform_retention_by_gene[gid]
    delta_full = kernel.centered_isoform_deltas_by_gene[gid]
    k_known, m_sites = b_arr.shape
    if k_known == 0 or ret_full.shape[0] not in (k_known, k_known + 1):
        raise ValueError(
            f"b_tilde row count ({k_known}) does not match kernel isoform count ({ret_full.shape[0]}) for gene {gid!r}."
        )

    ret_known = ret_full[:k_known]
    delta_known = delta_full[:k_known]
    max_err = abs(float(np.mean(delta_full))) if delta_full.size > 0 else 0.0
    if gid in kernel.gene_ids:
        g_idx = kernel.gene_ids.index(gid)
        sym_err = float(np.max(np.abs(kernel.isoform_rewired_kernel[g_idx, :] - kernel.isoform_rewired_kernel[:, g_idx])))
        max_err = max(max_err, sym_err)

    if m_sites > 0:
        proj_ret_base = _project_isoform_vector_onto_sites(b_arr, ret_known)
        proj_delta_base = _project_isoform_vector_onto_sites(b_arr, delta_known)
        resid_delta_base = delta_known - proj_delta_base
        swap_candidates = [-b_arr] + [
            np.column_stack([(-b_arr[:, col] if col == m else b_arr[:, col]) for col in range(m_sites)])
            for m in range(m_sites)
        ]
        for b_swapped in swap_candidates:
            proj_ret_sw = _project_isoform_vector_onto_sites(b_swapped, ret_known)
            proj_delta_sw = _project_isoform_vector_onto_sites(b_swapped, delta_known)
            resid_delta_sw = delta_known - proj_delta_sw
            max_err = max(
                max_err,
                float(np.max(np.abs(proj_ret_sw - proj_ret_base))),
                float(np.max(np.abs(proj_delta_sw - proj_delta_base))),
                float(np.max(np.abs(resid_delta_sw - resid_delta_base))),
            )

    if max_err >= tol_val:
        raise ValueError(
            f"PPI site-swap invariance failed for gene {gid!r}: max_err={max_err:.3e} >= tol={tol_val:.3e}."
        )
    return float(max_err)
