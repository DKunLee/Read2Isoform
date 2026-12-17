"""Stage 2 real sequence, perturbation matrix, and open-weight backbone embedding features (`M14-T1`, `D037`/`D038`/`D041`).

Bridges real `GRCh38` genomic sequences + GENCODE v44 annotations, persisted isoform
perturbation count matrices (`Longcell` Jurkat, `LongBench` lung lines, and Option A
public ENCODE RBP KD / `SRRM4` tables), and Colab-extracted open-weight backbone caches
(`johahi/flashzoi-replicate-0` MIT, `google/cellgemma-e4b` Apache 2.0) into `D037`-audited
`Stage2Dataset` objects.
"""

from __future__ import annotations

import gzip
import hashlib
import hmac
import io
import json
import math
import os
import re
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal, TextIO, get_args

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2DataConfig,
    Stage2Dataset,
    build_within_platform_contrasts,
    compute_kappa_weight,
)
from read2iso.stage2.guards import (
    BackboneRole,
    OpenWeightLicenseRegistry,
    SplitGuardMode,
    Stage2SplitGuard,
    assert_trainable_backbone_allowed,
)

FEATURE_CACHE_SCHEMA_VERSION: int = 1
PerturbationVectorSource = Literal["cached_cellgemma", "deterministic_context"]

_VALID_BACKBONE_ROLES: frozenset[str] = frozenset({"trans", "cis", "joint"})
_VALID_STRANDS: frozenset[str] = frozenset({"+", "-"})
_VALID_SOURCE_KINDS: frozenset[str] = frozenset({"cached_cellgemma", "deterministic_context"})
_VALID_PLATFORMS: frozenset[str] = frozenset(get_args(PlatformType))
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DNA_ALLOWED: frozenset[str] = frozenset({"A", "C", "G", "T", "N"})
_DNA_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")
_DNA_SANITIZE_RE = re.compile(r"[^ACGTN]")
_GTF_QUOTED_ATTR_RE = re.compile(r'([A-Za-z0-9_]+)\s+"([^"]*)"')
_MAX_BINARY_SITES: int = 4
_PROPORTION_PSEUDO_DEPTH: float = 100.0
_MANIFEST_REQUIRED_FIELDS: tuple[str, ...] = (
    "schema_version", "backbone_model_id", "backbone_role", "embedding_dim",
    "n_entries", "weights_sha256", "entry_keys", "metadata",
)
_DEFAULT_CONTROL_PERTURBATION_IDS: frozenset[str] = frozenset(
    {"Nontarget", "nontarget", "NON_TARGETING", "non_targeting", "CTRL", "ctrl", "Control", "control", "NT", "WT", "DMSO", "scrambled", "FMR1_RESCUE"}
)

__all__ = [
    "FEATURE_CACHE_SCHEMA_VERSION", "CachedEmbeddingStore", "FeatureCacheManifest", "GeneSequenceWindow",
    "GenomicLocusSpec", "PerturbationDescriptor", "PerturbationVectorSource", "apply_cached_backbone_embeddings",
    "build_perturbation_descriptors", "extract_gene_junction_windows", "load_perturbation_matrix_samples", "merge_stage2_datasets",
]


def _require_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_int(value: object, name: str, *, min_value: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {type(value).__name__}")
    out = int(value)
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    return out


def _require_float(value: object, name: str, *, min_value: float | None = None, max_value: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_value is not None and out < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {out}")
    if max_value is not None and out > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {out}")
    return out


def _require_platform(value: object, name: str) -> PlatformType:
    if not isinstance(value, str) or value not in _VALID_PLATFORMS:
        raise ValueError(f"{name} must be one of {sorted(_VALID_PLATFORMS)}, got {value!r}")
    return value  # type: ignore[return-value]


def _normalize_chromosome(chrom: str) -> str:
    cleaned = _require_non_empty_str(chrom, "chromosome").strip()
    body = cleaned[3:] if cleaned.lower().startswith("chr") else cleaned
    if not body:
        raise ValueError(f"Invalid chromosome name: {chrom!r}")
    return f"chr{body.lower()}"


def _open_text_maybe_gz(path: Path) -> TextIO:
    with path.open("rb") as fh:
        is_gz = fh.read(2) == b"\x1f\x8b"
    return gzip.open(path, mode="rt", encoding="utf-8") if is_gz else path.open(mode="r", encoding="utf-8")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _deterministic_hash_vector(tag: str, dim: int) -> np.ndarray:
    """Produce a deterministic, platform-independent float64 vector in `[-0.5, +0.5]` from SHA-256."""
    out = np.empty(dim, dtype=np.float64)
    counter, pos = 0, 0
    while pos < dim:
        digest = hashlib.sha256(f"{tag}|{counter}".encode()).digest()
        for idx in range(0, len(digest), 4):
            if pos >= dim:
                break
            out[pos] = (int.from_bytes(digest[idx : idx + 4], byteorder="big", signed=False) / float(0xFFFFFFFF)) - 0.5
            pos += 1
        counter += 1
    return out


def _validate_int_pairs(raw_pairs: Sequence[tuple[int, int]], field_name: str, *, min_first: int | None = None) -> tuple[tuple[int, int], ...]:
    if isinstance(raw_pairs, (str, bytes)):
        raise ValueError(f"{field_name} must be a sequence of (first, second) integer 2-tuples")
    out: list[tuple[int, int]] = []
    for idx, pair in enumerate(raw_pairs):
        if len(pair) != 2:
            raise ValueError(f"{field_name}[{idx}] must be a 2-tuple, got {pair!r}")
        a = _require_int(pair[0], f"{field_name}[{idx}][0]", min_value=min_first)
        b = _require_int(pair[1], f"{field_name}[{idx}][1]", min_value=min_first)
        if a >= b:
            raise ValueError(f"{field_name}[{idx}] violates first < second: {(a, b)}")
        out.append((a, b))
    return tuple(out)


def _validate_finite_1d(raw: object, name: str) -> np.ndarray:
    arr = np.asarray(raw, dtype=np.float64).copy()
    if arr.ndim != 1 or arr.shape[0] < 1:
        raise ValueError(f"{name} must be a non-empty 1-D float64 array, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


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

    def __post_init__(self) -> None:
        gid = _require_non_empty_str(self.gene_id, "gene_id")
        symbol = _require_non_empty_str(self.gene_symbol, "gene_symbol")
        chrom = _require_non_empty_str(self.chrom, "chrom")
        if self.strand not in _VALID_STRANDS:
            raise ValueError(f"strand must be '+' or '-', got {self.strand!r}")
        w_start = _require_int(self.window_start, "window_start", min_value=0)
        tx_start = _require_int(self.tx_start, "tx_start", min_value=0)
        tx_end = _require_int(self.tx_end, "tx_end", min_value=1)
        w_end = _require_int(self.window_end, "window_end", min_value=1)
        if not (0 <= w_start <= tx_start < tx_end <= w_end):
            raise ValueError(f"Coordinate invariant violated: 0 <= {w_start} <= {tx_start} < {tx_end} <= {w_end}")
        juncs = _validate_int_pairs(self.exon_junction_coords, "exon_junction_coords", min_first=0)
        if isinstance(self.transcript_ids, (str, bytes)):
            raise ValueError("transcript_ids must be a tuple of strings, not a bare string")
        tx_ids = tuple(_require_non_empty_str(tx, f"transcript_ids[{i}]") for i, tx in enumerate(self.transcript_ids))
        for attr, val in (
            ("gene_id", gid), ("gene_symbol", symbol), ("chrom", chrom), ("tx_start", tx_start), ("tx_end", tx_end),
            ("window_start", w_start), ("window_end", w_end), ("exon_junction_coords", juncs), ("transcript_ids", tx_ids),
        ):
            object.__setattr__(self, attr, val)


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

    def __post_init__(self) -> None:
        if not isinstance(self.locus, GenomicLocusSpec):
            raise ValueError(f"locus must be GenomicLocusSpec, got {type(self.locus).__name__}")
        if not isinstance(self.sequence, str):
            raise ValueError(f"sequence must be a str, got {type(self.sequence).__name__}")
        win_bp = _require_int(self.window_bp, "window_bp", min_value=1)
        center_bp = _require_int(self.center_bp, "center_bp", min_value=0)
        if len(self.sequence) != win_bp:
            raise ValueError(f"len(sequence) ({len(self.sequence)}) must equal window_bp ({win_bp})")
        if set(self.sequence) - _DNA_ALLOWED:
            raise ValueError("sequence must contain only uppercase DNA characters in {'A', 'C', 'G', 'T', 'N'}")
        offsets = _validate_int_pairs(self.site_offsets_bp, "site_offsets_bp")
        gc = _require_float(self.gc_fraction, "gc_fraction", min_value=0.0, max_value=1.0)
        sha = _require_non_empty_str(self.sequence_sha256, "sequence_sha256")
        expected_sha = hashlib.sha256(self.sequence.encode("utf-8")).hexdigest()
        if _SHA256_RE.match(sha) is None or not hmac.compare_digest(sha, expected_sha):
            raise ValueError(f"sequence_sha256 mismatch: got {sha!r}, expected {expected_sha!r}")
        for attr, val in (("center_bp", center_bp), ("window_bp", win_bp), ("site_offsets_bp", offsets), ("gc_fraction", gc), ("sequence_sha256", sha)):
            object.__setattr__(self, attr, val)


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

    def __post_init__(self) -> None:
        sample_id = _require_non_empty_str(self.sample_id, "sample_id")
        cohort_id = _require_non_empty_str(self.cohort_id, "cohort_id")
        cell_context = _require_non_empty_str(self.cell_context, "cell_context")
        perturbation_id = _require_non_empty_str(self.perturbation_id, "perturbation_id")
        moa_family = _require_non_empty_str(self.moa_family, "moa_family")
        is_ctrl = _require_bool(self.is_control, "is_control")
        if self.source_kind not in _VALID_SOURCE_KINDS:
            raise ValueError(f"source_kind must be one of {sorted(_VALID_SOURCE_KINDS)}, got {self.source_kind!r}")
        cell_vec = _validate_finite_1d(self.cell_state_vector, "cell_state_vector")
        pert_vec = _validate_finite_1d(self.pert_vector, "pert_vector")
        ctrl_vec = _validate_finite_1d(self.control_pert_vector, "control_pert_vector")
        if pert_vec.shape != ctrl_vec.shape:
            raise ValueError(f"pert_vector.shape ({pert_vec.shape}) != control_pert_vector.shape ({ctrl_vec.shape})")
        if is_ctrl and not np.array_equal(pert_vec, ctrl_vec):
            raise ValueError("Control sample must satisfy exact np.array_equal(pert_vector, control_pert_vector)")
        for attr, val in (
            ("sample_id", sample_id), ("cohort_id", cohort_id), ("cell_context", cell_context), ("perturbation_id", perturbation_id),
            ("moa_family", moa_family), ("is_control", is_ctrl), ("cell_state_vector", cell_vec), ("pert_vector", pert_vec), ("control_pert_vector", ctrl_vec),
        ):
            object.__setattr__(self, attr, val)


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

    def __post_init__(self) -> None:
        schema_ver = _require_int(self.schema_version, "schema_version", min_value=1)
        model_id = _require_non_empty_str(self.backbone_model_id, "backbone_model_id")
        if self.backbone_role not in _VALID_BACKBONE_ROLES:
            raise ValueError(f"backbone_role must be one of {sorted(_VALID_BACKBONE_ROLES)}, got {self.backbone_role!r}")
        emb_dim = _require_int(self.embedding_dim, "embedding_dim", min_value=1)
        n_entries = _require_int(self.n_entries, "n_entries", min_value=0)
        sha = _require_non_empty_str(self.weights_sha256, "weights_sha256")
        if _SHA256_RE.match(sha) is None:
            raise ValueError(f"weights_sha256 must be a 64-character lowercase hex digest, got {sha!r}")
        if isinstance(self.entry_keys, (str, bytes)):
            raise ValueError("entry_keys must be a tuple of strings, not a bare string")
        keys_t = tuple(_require_non_empty_str(k, f"entry_keys[{i}]") for i, k in enumerate(self.entry_keys))
        if len(set(keys_t)) != len(keys_t) or len(keys_t) != n_entries:
            raise ValueError(f"entry_keys must have {n_entries} unique entries, got {len(keys_t)}")
        if not isinstance(self.metadata, Mapping):
            raise ValueError(f"metadata must be a Mapping, got {type(self.metadata).__name__}")
        for attr, val in (
            ("schema_version", schema_ver), ("backbone_model_id", model_id), ("embedding_dim", emb_dim),
            ("n_entries", n_entries), ("weights_sha256", sha), ("entry_keys", keys_t), ("metadata", MappingProxyType(dict(self.metadata))),
        ):
            object.__setattr__(self, attr, val)


def _build_npz_payload(sorted_keys: tuple[str, ...], arrays: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    keys_bytes = json.dumps(list(sorted_keys), ensure_ascii=False).encode("utf-8")
    payload: dict[str, np.ndarray] = {"entry_keys_json": np.frombuffer(keys_bytes, dtype=np.uint8).copy()}
    for idx, key in enumerate(sorted_keys):
        payload[f"arr_{idx}"] = np.ascontiguousarray(arrays[key], dtype=np.float64)
    return payload


def _compute_npz_sha256(sorted_keys: tuple[str, ...], arrays: Mapping[str, np.ndarray]) -> str:
    buf = io.BytesIO()
    np.savez(buf, **_build_npz_payload(sorted_keys, arrays))
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _parse_manifest_file(manifest_path: Path, *, registry: OpenWeightLicenseRegistry | None) -> FeatureCacheManifest:
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in embedding cache manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise ValueError(f"Embedding cache manifest must be a JSON object, got {type(raw).__name__}")
    for field_name in _MANIFEST_REQUIRED_FIELDS:
        if field_name not in raw:
            raise ValueError(f"Missing required field {field_name!r} in manifest {manifest_path}")

    schema_ver = _require_int(raw["schema_version"], "schema_version", min_value=1)
    if schema_ver != FEATURE_CACHE_SCHEMA_VERSION:
        raise ValueError(f"Unsupported schema_version {schema_ver}; expected {FEATURE_CACHE_SCHEMA_VERSION}")
    model_id = _require_non_empty_str(raw["backbone_model_id"], "backbone_model_id").strip()
    role_raw = raw["backbone_role"]
    if not isinstance(role_raw, str) or role_raw not in _VALID_BACKBONE_ROLES:
        raise ValueError(f"Invalid backbone_role {role_raw!r} in manifest {manifest_path}")
    assert_trainable_backbone_allowed(model_id, registry=registry)
    if not isinstance(raw["entry_keys"], list) or not isinstance(raw["metadata"], Mapping):
        raise ValueError("manifest.entry_keys must be a list and manifest.metadata must be a JSON object")

    return FeatureCacheManifest(
        schema_version=schema_ver,
        backbone_model_id=model_id,
        backbone_role=role_raw,  # type: ignore[arg-type]
        embedding_dim=_require_int(raw["embedding_dim"], "embedding_dim", min_value=1),
        n_entries=_require_int(raw["n_entries"], "n_entries", min_value=0),
        weights_sha256=_require_non_empty_str(raw["weights_sha256"], "weights_sha256").strip().lower(),
        entry_keys=tuple(_require_non_empty_str(k, f"entry_keys[{i}]") for i, k in enumerate(raw["entry_keys"])),
        metadata=raw["metadata"],
    )


def _verify_npz_digest(npz_path: Path, manifest_sha: str, expected_sha256: str | None) -> None:
    actual_sha = _sha256_file(npz_path)
    if not hmac.compare_digest(actual_sha, manifest_sha):
        raise ValueError(f"SHA-256 mismatch for {npz_path}: manifest={manifest_sha}, actual={actual_sha}")
    if expected_sha256 is not None:
        exp_clean = _require_non_empty_str(expected_sha256, "expected_sha256").strip().lower()
        if _SHA256_RE.match(exp_clean) is None or not hmac.compare_digest(actual_sha, exp_clean):
            raise ValueError(f"SHA-256 mismatch vs expected_sha256 for {npz_path}: expected={exp_clean}, actual={actual_sha}")


def _load_verified_npz_arrays(npz_path: Path, expected_keys: tuple[str, ...]) -> dict[str, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as archive:
        archive_files = set(archive.files)
        if "entry_keys_json" not in archive_files:
            if archive_files != set(expected_keys):
                raise ValueError(f"Archive keys {sorted(archive_files)} != manifest entry_keys in {npz_path}")
            return {key: np.asarray(archive[key], dtype=np.float64) for key in expected_keys}
        raw_bytes = np.asarray(archive["entry_keys_json"], dtype=np.uint8).tobytes()
        try:
            archive_keys_obj = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupted entry_keys_json in {npz_path}: {exc}") from exc
        if not isinstance(archive_keys_obj, list):
            raise ValueError(f"entry_keys_json in {npz_path} must decode to a list")
        archive_keys = tuple(_require_non_empty_str(k, f"archive_keys[{i}]") for i, k in enumerate(archive_keys_obj))
        if archive_keys != expected_keys or archive_files != ({f"arr_{i}" for i in range(len(archive_keys))} | {"entry_keys_json"}):
            raise ValueError(f"Archive keys/entries mismatch manifest in {npz_path}")
        return {key: np.asarray(archive[f"arr_{idx}"], dtype=np.float64) for idx, key in enumerate(archive_keys)}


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
    ) -> None:
        model_id = _require_non_empty_str(backbone_model_id, "backbone_model_id").strip()
        if backbone_role not in _VALID_BACKBONE_ROLES:
            raise ValueError(f"backbone_role must be one of {sorted(_VALID_BACKBONE_ROLES)}, got {backbone_role!r}")
        assert_trainable_backbone_allowed(model_id, registry=registry)
        if not isinstance(embeddings, Mapping) or len(embeddings) == 0:
            raise ValueError("embeddings must be a non-empty Mapping[str, np.ndarray]")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise ValueError(f"metadata must be a Mapping or None, got {type(metadata).__name__}")

        clean_arrays: dict[str, np.ndarray] = {}
        embedding_dim: int | None = None
        for raw_key in sorted(embeddings.keys()):
            key = _require_non_empty_str(raw_key, "embedding key")
            arr = np.asarray(embeddings[raw_key], dtype=np.float64).copy()
            if arr.ndim < 1 or arr.shape[-1] < 1 or not np.all(np.isfinite(arr)):
                raise ValueError(f"Embedding {key!r} must be finite with ndim >= 1 and last dim >= 1, got {arr.shape}")
            dim = int(arr.shape[-1])
            if embedding_dim is None:
                embedding_dim = dim
            elif dim != embedding_dim:
                raise ValueError(f"Inconsistent embedding_dim for {key!r}: got {dim}, expected {embedding_dim}")
            arr.setflags(write=False)
            clean_arrays[key] = arr

        assert embedding_dim is not None
        sorted_keys = tuple(sorted(clean_arrays.keys()))
        self._registry: OpenWeightLicenseRegistry | None = registry
        self._arrays: dict[str, np.ndarray] = clean_arrays
        self._manifest: FeatureCacheManifest = FeatureCacheManifest(
            schema_version=FEATURE_CACHE_SCHEMA_VERSION,
            backbone_model_id=model_id,
            backbone_role=backbone_role,
            embedding_dim=embedding_dim,
            n_entries=len(sorted_keys),
            weights_sha256=_compute_npz_sha256(sorted_keys, clean_arrays),
            entry_keys=sorted_keys,
            metadata=dict(metadata) if metadata is not None else {},
        )

    @property
    def manifest(self) -> FeatureCacheManifest:
        return self._manifest

    def keys(self) -> tuple[str, ...]:
        """Return sorted tuple of cached embedding keys."""
        return self._manifest.entry_keys

    def contains(self, key: str) -> bool:
        """Return `True` if `key` is stored."""
        return isinstance(key, str) and key in self._arrays

    def get(self, key: str) -> np.ndarray:
        """Return a read-only `float64` copy of the cached embedding for `key`."""
        if key not in self._arrays:
            raise KeyError(key)
        copy_arr = self._arrays[key].copy()
        copy_arr.setflags(write=False)
        return copy_arr

    def save(self, cache_path: str | Path) -> FeatureCacheManifest:
        """Atomically persist `<cache_path>` (`.npz`) and `<cache_path>.manifest.json` with SHA-256."""
        assert_trainable_backbone_allowed(self._manifest.backbone_model_id, registry=self._registry)
        npz_path = Path(cache_path)
        manifest_path = Path(f"{npz_path}.manifest.json")
        npz_path.parent.mkdir(parents=True, exist_ok=True)

        payload = _build_npz_payload(self._manifest.entry_keys, self._arrays)
        tmp_npz: Path | None = None
        tmp_manifest: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(mode="wb", dir=npz_path.parent, prefix=f".{npz_path.name}.", suffix=".tmp", delete=False) as fh_npz:
                tmp_npz = Path(fh_npz.name)
                np.savez(fh_npz, **payload)
                fh_npz.flush()
                os.fsync(fh_npz.fileno())

            out_manifest = FeatureCacheManifest(
                schema_version=FEATURE_CACHE_SCHEMA_VERSION,
                backbone_model_id=self._manifest.backbone_model_id,
                backbone_role=self._manifest.backbone_role,
                embedding_dim=self._manifest.embedding_dim,
                n_entries=self._manifest.n_entries,
                weights_sha256=_sha256_file(tmp_npz),
                entry_keys=self._manifest.entry_keys,
                metadata=dict(self._manifest.metadata),
            )
            manifest_dict = {
                "schema_version": out_manifest.schema_version, "backbone_model_id": out_manifest.backbone_model_id,
                "backbone_role": out_manifest.backbone_role, "embedding_dim": out_manifest.embedding_dim,
                "n_entries": out_manifest.n_entries, "weights_sha256": out_manifest.weights_sha256,
                "entry_keys": list(out_manifest.entry_keys), "metadata": dict(out_manifest.metadata),
            }
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=manifest_path.parent, prefix=f".{manifest_path.name}.", suffix=".tmp", delete=False
            ) as fh_m:
                tmp_manifest = Path(fh_m.name)
                fh_m.write(json.dumps(manifest_dict, indent=2, sort_keys=True, allow_nan=False) + "\n")
                fh_m.flush()
                os.fsync(fh_m.fileno())

            os.replace(tmp_npz, npz_path)
            tmp_npz = None
            os.replace(tmp_manifest, manifest_path)
            tmp_manifest = None
        finally:
            if tmp_npz is not None:
                tmp_npz.unlink(missing_ok=True)
            if tmp_manifest is not None:
                tmp_manifest.unlink(missing_ok=True)

        self._manifest = out_manifest
        return out_manifest

    @classmethod
    def load(
        cls,
        cache_path: str | Path,
        *,
        expected_sha256: str | None = None,
        registry: OpenWeightLicenseRegistry | None = None,
    ) -> CachedEmbeddingStore:
        """Load, license-verify, and SHA-256-verify a persisted `CachedEmbeddingStore` (`allow_pickle=False`)."""
        npz_path = Path(cache_path)
        manifest_path = Path(f"{npz_path}.manifest.json")
        if not npz_path.is_file():
            raise FileNotFoundError(f"Embedding cache .npz file not found: {npz_path}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Embedding cache manifest not found: {manifest_path}")

        parsed_manifest = _parse_manifest_file(manifest_path, registry=registry)
        _verify_npz_digest(npz_path, parsed_manifest.weights_sha256, expected_sha256)
        embeddings = _load_verified_npz_arrays(npz_path, parsed_manifest.entry_keys)

        store = cls(
            backbone_model_id=parsed_manifest.backbone_model_id,
            backbone_role=parsed_manifest.backbone_role,
            embeddings=embeddings,
            metadata=dict(parsed_manifest.metadata),
            registry=registry,
        )
        if store.manifest.embedding_dim != parsed_manifest.embedding_dim or store.manifest.entry_keys != parsed_manifest.entry_keys:
            raise ValueError("Loaded embedding store dimensions or entry_keys disagree with manifest")
        store._manifest = parsed_manifest
        return store


def _parse_gtf_attributes(attr_field: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for match in _GTF_QUOTED_ATTR_RE.finditer(attr_field):
        attrs.setdefault(match.group(1), match.group(2))
    if attrs:
        return attrs
    for item in attr_field.split(";"):
        tok = item.strip()
        if tok:
            sep_parts = tok.split("=", 1) if "=" in tok else tok.split(None, 1)
            if len(sep_parts) == 2:
                attrs.setdefault(sep_parts[0].strip(), sep_parts[1].strip().strip('"'))
    return attrs


def _fast_extract_gtf_gene_id(attr_col: str) -> tuple[str, dict[str, str] | None]:
    gi_pos = attr_col.find('gene_id "')
    if gi_pos != -1:
        val_start = gi_pos + 9
        val_end = attr_col.find('"', val_start)
        return (attr_col[val_start:val_end].strip() if val_end != -1 else ""), None
    attrs = _parse_gtf_attributes(attr_col)
    return attrs.get("gene_id", "").strip(), attrs


class _GeneGTFAccumulator:
    __slots__ = ("chrom", "exons_by_tx", "gene_symbol", "has_gene_feature", "strand", "transcript_ids", "tx_end", "tx_start")

    def __init__(self, chrom: str, strand: Literal["+", "-"], gene_symbol: str, start0: int, end0: int) -> None:
        self.chrom, self.strand, self.gene_symbol = chrom, strand, gene_symbol
        self.tx_start, self.tx_end, self.has_gene_feature = start0, end0, False
        self.transcript_ids: set[str] = set()
        self.exons_by_tx: dict[str, list[tuple[int, int]]] = defaultdict(list)


@dataclass(frozen=True)
class _ParsedGTFRecord:
    matched_req: list[str]
    gtf_gid: str
    chrom: str
    feature: str
    strand: Literal["+", "-"]
    start0: int
    end0: int
    gene_symbol: str
    tx_id: str


def _parse_gtf_target_line(
    line: str,
    exact_targets: set[str],
    base_to_requested: Mapping[str, list[str]],
) -> _ParsedGTFRecord | None:
    if not line or line[0] == "#":
        return None
    fields = line.rstrip("\r\n").split("\t")
    if len(fields) < 9 or fields[2] not in ("gene", "transcript", "exon"):
        return None
    gtf_gid, parsed_attrs = _fast_extract_gtf_gene_id(fields[8])
    if not gtf_gid:
        return None
    matched_req = [gtf_gid] if gtf_gid in exact_targets else base_to_requested.get(strip_ensembl_version(gtf_gid), [])
    if not matched_req:
        return None
    strand_raw = fields[6].strip()
    start0, end0 = int(fields[3]) - 1, int(fields[4])
    if strand_raw not in _VALID_STRANDS or start0 < 0 or end0 <= start0:
        return None
    attrs = parsed_attrs if parsed_attrs is not None else _parse_gtf_attributes(fields[8])
    gene_symbol = (attrs.get("gene_name") or attrs.get("gene_symbol") or gtf_gid).strip() or gtf_gid
    return _ParsedGTFRecord(
        matched_req=matched_req, gtf_gid=gtf_gid, chrom=fields[0].strip(), feature=fields[2],
        strand=strand_raw,  # type: ignore[arg-type]
        start0=start0, end0=end0, gene_symbol=gene_symbol, tx_id=attrs.get("transcript_id", "").strip(),
    )


def _update_gtf_accumulator(acc: _GeneGTFAccumulator, rec: _ParsedGTFRecord) -> None:
    if rec.feature == "gene":
        acc.tx_start, acc.tx_end, acc.gene_symbol, acc.has_gene_feature = rec.start0, rec.end0, rec.gene_symbol, True
        return
    if not acc.has_gene_feature:
        acc.tx_start = min(acc.tx_start, rec.start0)
        acc.tx_end = max(acc.tx_end, rec.end0)
    if rec.tx_id:
        acc.transcript_ids.add(rec.tx_id)
        if rec.feature == "exon":
            acc.exons_by_tx[rec.tx_id].append((rec.start0, rec.end0))


def _scan_gtf_for_genes(
    gtf_file: Path,
    eligible_ids: tuple[str, ...],
    split_guard: Stage2SplitGuard,
    *,
    allow_eval: bool,
) -> tuple[dict[str, _GeneGTFAccumulator], set[str]]:
    conf_chroms = frozenset(_normalize_chromosome(c) for c in split_guard.manifest.policy.confirmation_chromosomes)
    exact_targets = set(eligible_ids)
    base_to_requested: dict[str, list[str]] = defaultdict(list)
    for gid in eligible_ids:
        base_to_requested[strip_ensembl_version(gid)].append(gid)

    acc_by_req: dict[str, _GeneGTFAccumulator] = {}
    blocked_req: set[str] = set()
    with _open_text_maybe_gz(gtf_file) as fh:
        for line in fh:
            rec = _parse_gtf_target_line(line, exact_targets, base_to_requested)
            if rec is None:
                continue
            if not allow_eval and (
                _normalize_chromosome(rec.chrom) in conf_chroms
                or split_guard.is_gene_forbidden(rec.gtf_gid)
                or split_guard.is_gene_forbidden(rec.gene_symbol)
            ):
                for req_gid in rec.matched_req:
                    blocked_req.add(req_gid)
                    acc_by_req.pop(req_gid, None)
                continue
            for req_gid in rec.matched_req:
                if req_gid in blocked_req:
                    continue
                acc = acc_by_req.get(req_gid)
                if acc is None:
                    acc = _GeneGTFAccumulator(rec.chrom, rec.strand, rec.gene_symbol, rec.start0, rec.end0)
                    acc_by_req[req_gid] = acc
                elif acc.chrom != rec.chrom or acc.strand != rec.strand:
                    continue
                _update_gtf_accumulator(acc, rec)
    return acc_by_req, blocked_req


def _load_needed_fasta_contigs(fasta_path: Path, needed_chroms: set[str]) -> dict[str, str]:
    """Load only requested contigs from plain or gzipped FASTA, indexed by normalized chromosome name."""
    needed_norm = {_normalize_chromosome(c) for c in needed_chroms}
    contigs: dict[str, str] = {}
    current_norm: str | None = None
    chunks: list[str] = []

    def _flush() -> None:
        nonlocal current_norm, chunks
        if current_norm is not None and current_norm not in contigs:
            contigs[current_norm] = _DNA_SANITIZE_RE.sub("N", "".join(chunks).upper())
        current_norm, chunks = None, []

    with _open_text_maybe_gz(fasta_path) as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(">"):
                _flush()
                if len(contigs) >= len(needed_norm):
                    break
                header_parts = line[1:].strip().split()
                if header_parts:
                    norm = _normalize_chromosome(header_parts[0])
                    if norm in needed_norm and norm not in contigs:
                        current_norm = norm
            elif current_norm is not None:
                stripped = line.strip()
                if stripped:
                    chunks.append(stripped)
        _flush()
    return contigs


def _extract_centered_window_seq(contig_seq: str, raw_start: int, raw_end: int, window_bp: int, strand: Literal["+", "-"]) -> str:
    contig_len = len(contig_seq)
    if raw_end <= 0 or raw_start >= contig_len:
        fwd_seq = "N" * window_bp
    else:
        fwd_seq = ("N" * max(0, -raw_start)) + contig_seq[max(0, raw_start) : min(contig_len, raw_end)] + ("N" * max(0, raw_end - contig_len))
    return fwd_seq.translate(_DNA_COMPLEMENT)[::-1] if strand == "-" else fwd_seq


def _build_gene_sequence_window(gid: str, acc: _GeneGTFAccumulator, contig_seq: str, win_bp: int) -> GeneSequenceWindow:
    junction_set: set[tuple[int, int]] = set()
    for exons in acc.exons_by_tx.values():
        sorted_exons = sorted(exons)
        for idx in range(len(sorted_exons) - 1):
            donor, acceptor = sorted_exons[idx][1], sorted_exons[idx + 1][0]
            if donor < acceptor:
                junction_set.add((donor, acceptor))
    junctions = tuple(sorted(junction_set))
    center_bp = (acc.tx_start + acc.tx_end) // 2
    raw_start, raw_end = center_bp - (win_bp // 2), center_bp - (win_bp // 2) + win_bp

    locus = GenomicLocusSpec(
        gene_id=gid, gene_symbol=acc.gene_symbol, chrom=acc.chrom, strand=acc.strand,
        tx_start=acc.tx_start, tx_end=acc.tx_end, window_start=max(0, min(raw_start, acc.tx_start)),
        window_end=max(raw_end, acc.tx_end), exon_junction_coords=junctions, transcript_ids=tuple(sorted(acc.transcript_ids)),
    )
    seq = _extract_centered_window_seq(contig_seq, raw_start, raw_end, win_bp, acc.strand)
    offsets = sorted(
        (d_off, a_off)
        for j_s, j_e in junctions
        for d_off, a_off in (((j_s - raw_start, j_e - raw_start) if acc.strand == "+" else (raw_end - j_e, raw_end - j_s)),)
        if 0 <= d_off < a_off <= win_bp
    )
    return GeneSequenceWindow(
        locus=locus, sequence=seq, center_bp=center_bp, window_bp=win_bp, site_offsets_bp=tuple(offsets),
        gc_fraction=float(seq.count("G") + seq.count("C")) / float(win_bp),
        sequence_sha256=hashlib.sha256(seq.encode("utf-8")).hexdigest(),
    )


def extract_gene_junction_windows(
    gtf_path: str | Path,
    fasta_path: str | Path,
    gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    *,
    window_bp: int = 8192,
    max_genes: int | None = None,
    allow_d037_eval_only: bool = False,
) -> dict[str, GeneSequenceWindow]:
    """Extract centered `GRCh38` DNA windows & exon-junction offsets for requested genes.

    Rules:
        - By default (`allow_d037_eval_only=False`), enforces `split_guard.filter_gene_ids` and
          rejects any gene on `confirmation_chromosomes` (`chr8`, `chr9`, `chr18`) or `20` `M02`
          reporting genes so `D037`-locked loci never enter training/val feature caches.
        - `window_bp` must be a positive even integer (`N`-padded cleanly at contig boundaries).
        - Negative-strand genes are reverse-complemented into `5' -> 3'` transcript orientation.
    """
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    if isinstance(gene_ids, (str, bytes)):
        raise ValueError("gene_ids must be a sequence of gene ID strings, not a bare string")
    win_bp = _require_int(window_bp, "window_bp", min_value=2)
    if win_bp % 2 != 0:
        raise ValueError(f"window_bp must be a positive even integer, got {win_bp}")
    max_g = None if max_genes is None else _require_int(max_genes, "max_genes", min_value=1)
    allow_eval = _require_bool(allow_d037_eval_only, "allow_d037_eval_only")

    gtf_file, fasta_file = Path(gtf_path), Path(fasta_path)
    if not gtf_file.is_file():
        raise FileNotFoundError(f"GTF file not found: {gtf_file}")
    if not fasta_file.is_file():
        raise FileNotFoundError(f"FASTA file not found: {fasta_file}")

    cleaned_ids = list(dict.fromkeys(_require_non_empty_str(g, f"gene_ids[{i}]").strip() for i, g in enumerate(gene_ids)))
    eligible_ids = tuple(cleaned_ids) if allow_eval else split_guard.filter_gene_ids(cleaned_ids)
    if not eligible_ids:
        return {}

    acc_by_req, blocked_req = _scan_gtf_for_genes(gtf_file, eligible_ids, split_guard, allow_eval=allow_eval)
    selected_req = [gid for gid in eligible_ids if gid in acc_by_req and gid not in blocked_req]
    if max_g is not None:
        selected_req = selected_req[:max_g]
    if not selected_req:
        return {}

    contigs = _load_needed_fasta_contigs(fasta_file, {acc_by_req[gid].chrom for gid in selected_req})
    return {
        gid: _build_gene_sequence_window(gid, acc_by_req[gid], contigs[_normalize_chromosome(acc_by_req[gid].chrom)], win_bp)
        for gid in selected_req
        if _normalize_chromosome(acc_by_req[gid].chrom) in contigs
    }


def _validate_optional_store_dim(store: CachedEmbeddingStore | None, expected_dim: int, name: str) -> None:
    if store is None:
        return
    if not isinstance(store, CachedEmbeddingStore):
        raise ValueError(f"{name} must be CachedEmbeddingStore or None, got {type(store).__name__}")
    if store.manifest.embedding_dim != expected_dim:
        raise ValueError(f"{name}.embedding_dim ({store.manifest.embedding_dim}) != expected ({expected_dim})")


def _lookup_1d_store_vector(store: CachedEmbeddingStore | None, candidate_keys: Sequence[str], expected_dim: int, store_name: str) -> np.ndarray | None:
    if store is None:
        return None
    for key in candidate_keys:
        if store.contains(key):
            vec = store.get(key)
            if vec.ndim != 1 or vec.shape != (expected_dim,):
                raise ValueError(f"{store_name}[{key!r}] must have 1-D shape ({expected_dim},), got {vec.shape}")
            return vec.copy()
    return None


def _collect_unique_sample_meta(samples: Sequence[GeneLayerBSample]) -> dict[str, tuple[str, str, str, str, bool]]:
    sample_meta: dict[str, tuple[str, str, str, str, bool]] = {}
    for item in samples:
        if not isinstance(item, GeneLayerBSample):
            raise ValueError(f"Expected GeneLayerBSample, got {type(item).__name__}")
        meta = (item.cohort_id, item.cell_context, item.perturbation_id, item.moa_family, item.is_control)
        prev = sample_meta.get(item.sample_id)
        if prev is not None and prev != meta:
            raise ValueError(f"Conflicting metadata for sample_id {item.sample_id!r}: {prev!r} vs {meta!r}")
        sample_meta[item.sample_id] = meta
    return sample_meta


def _resolve_context_control_vector(
    cohort_id: str,
    cell_context: str,
    sids: Sequence[str],
    sample_meta: Mapping[str, tuple[str, str, str, str, bool]],
    pert_embedding_store: CachedEmbeddingStore | None,
    pert_dim: int,
) -> tuple[str, np.ndarray, bool]:
    ctrl_sids = [sid for sid in sids if sample_meta[sid][4]]
    if ctrl_sids:
        ctrl_label = sorted({sample_meta[sid][2] for sid in ctrl_sids})[0]
        lookup_keys = [f"{cohort_id}::{cell_context}::{ctrl_label}", f"{cell_context}::{ctrl_label}", ctrl_label, *ctrl_sids]
    else:
        ctrl_label = "__CONTROL__"
        lookup_keys = [
            f"{cohort_id}::{cell_context}::__CONTROL__",
            f"{cohort_id}::{cell_context}::control",
            f"{cell_context}::__CONTROL__",
            "__CONTROL__",
            "control",
        ]
    cached = _lookup_1d_store_vector(pert_embedding_store, lookup_keys, pert_dim, "pert_embedding_store")
    if cached is not None:
        return ctrl_label, cached, True
    return ctrl_label, _deterministic_hash_vector(f"pert|{cohort_id}|{cell_context}|{ctrl_label}", pert_dim), False


def build_perturbation_descriptors(
    samples: Sequence[GeneLayerBSample],
    *,
    cell_embedding_store: CachedEmbeddingStore | None = None,
    pert_embedding_store: CachedEmbeddingStore | None = None,
    state_dim: int = 32,
    pert_dim: int = 16,
) -> dict[str, PerturbationDescriptor]:
    """Build deterministic or `CellGemma`-cached `(cell_state, pert, control_pert)` vectors keyed by `sample_id`.

    Guarantees:
        - Every sample with `sample.is_control is True` satisfies
          `np.array_equal(desc.pert_vector, desc.control_pert_vector)`.
        - Non-control samples in a `(cohort_id, cell_context)` share that context's canonical
          `control_pert_vector` while having a distinct `pert_vector` unless `perturbation_id`
          equals the control label.
    """
    s_dim = _require_int(state_dim, "state_dim", min_value=1)
    p_dim = _require_int(pert_dim, "pert_dim", min_value=1)
    _validate_optional_store_dim(cell_embedding_store, s_dim, "cell_embedding_store")
    _validate_optional_store_dim(pert_embedding_store, p_dim, "pert_embedding_store")

    sample_meta = _collect_unique_sample_meta(samples)
    if not sample_meta:
        return {}

    samples_by_context: dict[tuple[str, str], list[str]] = defaultdict(list)
    for sid in sorted(sample_meta.keys()):
        samples_by_context[(sample_meta[sid][0], sample_meta[sid][1])].append(sid)

    descriptors: dict[str, PerturbationDescriptor] = {}
    for (cohort_id, cell_context), sids in sorted(samples_by_context.items()):
        ctrl_label, ctrl_vec_base, ctrl_cached = _resolve_context_control_vector(
            cohort_id, cell_context, sids, sample_meta, pert_embedding_store, p_dim
        )
        for sid in sids:
            c_id, c_ctx, pert_id, moa_family, is_ctrl = sample_meta[sid]
            cached_cell = _lookup_1d_store_vector(cell_embedding_store, (sid, f"{c_id}::{c_ctx}", c_ctx), s_dim, "cell_embedding_store")
            cell_vec = cached_cell if cached_cell is not None else _deterministic_hash_vector(f"cell|{c_id}|{c_ctx}", s_dim)

            ctrl_vec = ctrl_vec_base.copy()
            if is_ctrl or pert_id == ctrl_label:
                pert_vec, pert_cached = ctrl_vec.copy(), ctrl_cached
            else:
                cached_pert = _lookup_1d_store_vector(
                    pert_embedding_store, (sid, f"{c_id}::{c_ctx}::{pert_id}", f"{c_ctx}::{pert_id}", pert_id), p_dim, "pert_embedding_store"
                )
                pert_cached = cached_pert is not None
                pert_vec = cached_pert if cached_pert is not None else _deterministic_hash_vector(f"pert|{c_id}|{c_ctx}|{pert_id}", p_dim)

            source_kind: PerturbationVectorSource = "cached_cellgemma" if (cached_cell is not None or pert_cached) else "deterministic_context"
            descriptors[sid] = PerturbationDescriptor(
                sample_id=sid, cohort_id=c_id, cell_context=c_ctx, perturbation_id=pert_id, moa_family=moa_family,
                is_control=is_ctrl, cell_state_vector=cell_vec, pert_vector=pert_vec, control_pert_vector=ctrl_vec, source_kind=source_kind,
            )
    return descriptors


def _find_cis_choice_keys(store: CachedEmbeddingStore, gid: str) -> tuple[str, str] | None:
    for prefix in (gid, strip_ensembl_version(gid)):
        k0, k1 = f"{prefix}::choice0", f"{prefix}::choice1"
        has0, has1 = store.contains(k0), store.contains(k1)
        if has0 and has1:
            return k0, k1
        if has0 != has1:
            raise ValueError(f"Incomplete cis embedding pair for gene {gid!r}: has {k0!r}={has0}, has {k1!r}={has1}")
    return None


def apply_cached_backbone_embeddings(
    dataset: Stage2Dataset,
    cis_embedding_store: CachedEmbeddingStore,
    *,
    split_guard: Stage2SplitGuard,
    strict: bool = True,
) -> Stage2Dataset:
    """Attach verified open-weight `Flashzoi` cis-embeddings to `GeneLayerBSample` records.

    Key convention in `cis_embedding_store`:
        - Per-gene site-choice arrays keyed as `f"{gene_id}::choice0"` and `f"{gene_id}::choice1"`
          with shape `(M_sites, D_cis_in)` (or exact base Ensembl ID without version suffix).
        - Raises `ValueError` if `split_guard.audit_gene_ids_clean` fails, if embedding shapes do
          not match `(M_sites, D_cis_in)`, or if a gene is missing when `strict=True`.
        - Rebuilds `WithinPlatformContrastPair`s deterministically on the updated samples.
    """
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    if not isinstance(cis_embedding_store, CachedEmbeddingStore):
        raise ValueError(f"cis_embedding_store must be CachedEmbeddingStore, got {type(cis_embedding_store).__name__}")
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    strict_flag = _require_bool(strict, "strict")
    assert_trainable_backbone_allowed(cis_embedding_store.manifest.backbone_model_id, registry=cis_embedding_store._registry)

    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in dataset.samples])
    if leaked:
        raise ValueError(f"D037 forbidden genes detected in dataset: {leaked[:10]}")

    d_cis = cis_embedding_store.manifest.embedding_dim
    updated_samples: list[GeneLayerBSample] = []
    for sample in dataset.samples:
        matched_keys = _find_cis_choice_keys(cis_embedding_store, sample.gene_id)
        if matched_keys is None:
            if strict_flag:
                raise ValueError(f"Missing cached cis embeddings for gene {sample.gene_id!r}")
            updated_samples.append(sample)
            continue
        c0, c1 = cis_embedding_store.get(matched_keys[0]), cis_embedding_store.get(matched_keys[1])
        expected_shape = (int(sample.b_tilde.shape[1]), d_cis)
        if c0.ndim != 2 or c1.ndim != 2 or c0.shape != expected_shape or c1.shape != expected_shape:
            raise ValueError(f"Cis embedding shape mismatch for {sample.gene_id!r}: expected {expected_shape}, got {c0.shape} and {c1.shape}")
        updated_samples.append(replace(sample, site_choice0_features=c0.copy(), site_choice1_features=c1.copy()))

    return Stage2Dataset(samples=updated_samples, contrast_pairs=build_within_platform_contrasts(updated_samples))


def _parse_bool_cell(raw: str, field_name: str) -> bool:
    low = raw.strip().lower()
    if low in {"true", "1", "t", "yes", "y"}:
        return True
    if low in {"false", "0", "f", "no", "n"}:
        return False
    raise ValueError(f"Invalid boolean value for {field_name}: {raw!r}")


def _parse_non_negative_float(raw: str, field_name: str) -> float:
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in {"na", "nan", "null", "none", "."}:
        raise ValueError(f"Missing or non-numeric value for {field_name}: {raw!r}")
    val = float(cleaned)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{field_name} must be finite and >= 0, got {raw!r}")
    return val


def _find_column(header_map: Mapping[str, int], aliases: Sequence[str]) -> int | None:
    return next((header_map[name] for name in aliases if name in header_map), None)


def _is_unk_transcript(tx_id: str) -> bool:
    up = tx_id.strip().upper()
    return up == "UNK" or up.endswith(":UNK") or up.startswith("UNK_")


def _compute_anchor_logits_from_likelihoods(record: ReadLikelihoods) -> np.ndarray:
    k_total, a = record.n_isoforms, record.a
    if a.shape[0] == 0 or a.nnz == 0:
        return np.zeros(k_total, dtype=np.float64)
    row_counts, row_starts = np.diff(a.indptr), a.indptr[:-1]
    scaled = a.data / np.repeat(np.maximum.reduceat(a.data, row_starts), row_counts)
    responsibilities = scaled / np.repeat(np.add.reduceat(scaled, row_starts), row_counts)
    soft_counts = np.bincount(a.indices, weights=responsibilities, minlength=k_total).astype(np.float64)
    probs = (soft_counts + 0.5) / (float(np.sum(soft_counts)) + 0.5 * float(k_total))
    logits = np.log(probs)
    logits -= float(np.mean(logits))
    return logits


def _build_binary_site_topology(k_known: int) -> tuple[np.ndarray, tuple[tuple[int, int], ...]]:
    m_sites = min(int(math.ceil(math.log2(k_known))), _MAX_BINARY_SITES)
    b_tilde = np.array([[0.5 if ((k >> m) & 1) else -0.5 for m in range(m_sites)] for k in range(k_known)], dtype=np.float64)
    pair_list = [
        (m, mp)
        for m in range(m_sites)
        for mp in range(m + 1, m_sites)
        if len({(float(b_tilde[k, m]), float(b_tilde[k, mp])) for k in range(k_known)}) == 4
    ]
    return b_tilde, tuple(pair_list)


def _build_default_site_and_isoform_features(
    gene_id: str,
    transcript_ids: tuple[str, ...],
    has_unk: bool,
    is_mode_b_expanded: bool,
    cis_in_dim: int,
    iso_in_dim: int,
    unk_in_dim: int,
) -> tuple[np.ndarray, tuple[tuple[int, int], ...], np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k_known = len(transcript_ids) - 1 if has_unk else len(transcript_ids)
    known_tx = transcript_ids[:k_known]
    iso_feat = np.vstack([_deterministic_hash_vector(f"tx|{tx_id}", iso_in_dim) for tx_id in known_tx]).astype(np.float64)
    if k_known > 1:
        iso_feat = iso_feat - np.mean(iso_feat, axis=0, keepdims=True)

    if k_known < 2:
        b_tilde, active_pairs = np.zeros((k_known, 0), dtype=np.float64), ()
        c0, c1, pair_distances = np.zeros((0, cis_in_dim), dtype=np.float64), np.zeros((0, cis_in_dim), dtype=np.float64), np.zeros(0, dtype=np.float64)
    else:
        b_tilde, active_pairs = _build_binary_site_topology(k_known)
        m_sites = int(b_tilde.shape[1])
        c0, c1 = np.empty((m_sites, cis_in_dim), dtype=np.float64), np.empty((m_sites, cis_in_dim), dtype=np.float64)
        for m in range(m_sites):
            tx0 = [known_tx[k] for k in range(k_known) if b_tilde[k, m] < 0.0]
            tx1 = [known_tx[k] for k in range(k_known) if b_tilde[k, m] > 0.0]
            c0[m] = (
                np.mean([_deterministic_hash_vector(f"tx|{tx}", cis_in_dim) for tx in tx0], axis=0)
                if tx0
                else _deterministic_hash_vector(f"site0|{gene_id}|{m}", cis_in_dim)
            )
            c1[m] = (
                np.mean([_deterministic_hash_vector(f"tx|{tx}", cis_in_dim) for tx in tx1], axis=0)
                if tx1
                else _deterministic_hash_vector(f"site1|{gene_id}|{m}", cis_in_dim)
            )
        pair_distances = np.array([float(mp - m) for m, mp in active_pairs], dtype=np.float64)

    unk_feat = _deterministic_hash_vector(f"unk|{gene_id}", unk_in_dim)
    unk_summary = (math.log1p(float(k_known)), 1.0 if has_unk else 0.0, 1.0 if is_mode_b_expanded else 0.0)
    for i in range(min(unk_in_dim, len(unk_summary))):
        unk_feat[i] = unk_summary[i]
    return b_tilde, active_pairs, c0, c1, pair_distances, iso_feat, unk_feat


def _scale_counts_to_max_reads(int_counts: np.ndarray, max_reads: int) -> np.ndarray:
    total = int(np.sum(int_counts))
    if total <= max_reads:
        return int_counts
    exact = int_counts.astype(np.float64) * (float(max_reads) / float(total))
    floored = np.floor(exact).astype(np.int64)
    remainder = int(max_reads - int(np.sum(floored)))
    if remainder > 0:
        for idx in np.argsort(-(exact - floored), kind="stable")[:remainder]:
            floored[idx] += 1
    return floored


def _counts_to_diagonal_likelihoods(
    gene_id: str,
    sample_id: str,
    raw_counts: Sequence[float],
    min_reads_per_gene: int,
    max_reads_per_gene: int | None,
) -> ReadLikelihoods | None:
    int_counts = np.array([1 if (c > 0.0 and int(round(c)) == 0) else int(round(c)) for c in raw_counts], dtype=np.int64)
    if max_reads_per_gene is not None:
        int_counts = _scale_counts_to_max_reads(int_counts, max_reads_per_gene)
    n_reads = int(np.sum(int_counts))
    if n_reads < min_reads_per_gene:
        return None
    col_indices = np.repeat(np.arange(len(raw_counts), dtype=np.int32), int_counts)
    mat = sparse.csr_array((np.ones(n_reads, dtype=np.float64), col_indices, np.arange(n_reads + 1, dtype=np.int32)), shape=(n_reads, len(raw_counts)))
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=mat)


@dataclass(frozen=True)
class _ParsedSampleMeta:
    sample_id: str
    perturbation_id: str
    cell_context: str
    moa_family: str
    batch_id: str
    is_control: bool


@dataclass(frozen=True)
class _LongSchemaColumns:
    gene: int
    tx: int
    count: int | None
    prop: int | None
    depth: int | None
    sample: int | None
    pert: int | None
    cell_ctx: int | None
    moa: int | None
    is_ctrl: int | None
    batch: int | None
    chrom: int | None


@dataclass(frozen=True)
class _TSVParseContext:
    tsv_file: Path
    cohort_id: str
    default_cell_context: str
    default_batch_id: str
    norm_control_ids: frozenset[str]
    moa_by_perturbation: Mapping[str, str] | None
    conf_chroms: frozenset[str]


def _resolve_moa_family(perturbation_id: str, raw_moa: str | None, is_control: bool, moa_by_perturbation: Mapping[str, str] | None) -> str:
    if raw_moa is not None and raw_moa.strip():
        return raw_moa.strip()
    if moa_by_perturbation is not None:
        mapped = moa_by_perturbation.get(perturbation_id)
        if mapped is not None and mapped.strip():
            return mapped.strip()
    return "control" if is_control else "unknown"


def _register_parsed_sample(sample_meta: dict[str, _ParsedSampleMeta], meta: _ParsedSampleMeta, tsv_file: Path) -> None:
    existing = sample_meta.get(meta.sample_id)
    if existing is None:
        sample_meta[meta.sample_id] = meta
    elif existing != meta:
        raise ValueError(f"Conflicting sample metadata for {meta.sample_id!r} in {tsv_file}: {existing!r} vs {meta!r}")


def _split_tsv_row(raw_line: str, delimiter: str, expected_cols: int, line_no: int, tsv_file: Path) -> list[str]:
    fields = [f.strip().strip('"') for f in raw_line.rstrip("\r\n").split(delimiter)]
    if len(fields) == expected_cols + 1:
        fields = fields[1:]
    if len(fields) < expected_cols:
        raise ValueError(f"Malformed row at line {line_no} in {tsv_file}")
    return fields


def _parse_longcell_sig_rows(
    fh: TextIO,
    raw_headers: list[str],
    header_map: Mapping[str, int],
    delimiter: str,
    ctx: _TSVParseContext,
) -> tuple[dict[str, _ParsedSampleMeta], dict[tuple[str, str], dict[str, float]], set[str]]:
    idx_gene, idx_g1, idx_g2 = header_map["gene"], header_map["group1"], header_map["group2"]
    idx_a1, idx_b1, idx_a2, idx_b2 = header_map["alpha1"], header_map["beta1"], header_map["alpha2"], header_map["beta2"]
    idx_site, idx_chrom = header_map.get("site"), _find_column(header_map, ("chrom", "chromosome", "chr"))
    sample_meta: dict[str, _ParsedSampleMeta] = {}
    counts: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    chrom_blocked: set[str] = set()

    for line_no, raw_line in enumerate(fh, start=2):
        if not raw_line.strip():
            continue
        fields = _split_tsv_row(raw_line, delimiter, len(raw_headers), line_no, ctx.tsv_file)
        gene_id = _require_non_empty_str(fields[idx_gene], f"gene at line {line_no}").strip()
        if idx_chrom is not None and fields[idx_chrom] and _normalize_chromosome(fields[idx_chrom]) in ctx.conf_chroms:
            chrom_blocked.add(gene_id)
            continue
        site_tok = fields[idx_site].strip() if idx_site is not None else ""
        if not site_tok or site_tok.upper() == "NA":
            site_tok = f"site_{line_no}"
        tx_in, tx_out = f"{site_tok}:included", f"{site_tok}:excluded"
        for pert_raw, a_raw, b_raw in ((fields[idx_g1], fields[idx_a1], fields[idx_b1]), (fields[idx_g2], fields[idx_a2], fields[idx_b2])):
            pert_id = _require_non_empty_str(pert_raw, f"group at line {line_no}").strip()
            is_ctrl = pert_id.lower() in ctx.norm_control_ids
            sid = f"{ctx.cohort_id}:{ctx.default_cell_context}:{pert_id}"
            moa = _resolve_moa_family(pert_id, None, is_ctrl, ctx.moa_by_perturbation)
            _register_parsed_sample(sample_meta, _ParsedSampleMeta(sid, pert_id, ctx.default_cell_context, moa, ctx.default_batch_id, is_ctrl), ctx.tsv_file)
            counts[(sid, gene_id)][tx_in] = _parse_non_negative_float(a_raw, f"alpha at line {line_no}")
            counts[(sid, gene_id)][tx_out] = _parse_non_negative_float(b_raw, f"beta at line {line_no}")
    return sample_meta, counts, chrom_blocked


def _resolve_long_schema_columns(header_map: Mapping[str, int], raw_headers: list[str], tsv_file: Path) -> _LongSchemaColumns:
    idx_gene = _find_column(header_map, ("gene_id", "gene", "ensembl_gene_id"))
    idx_tx = _find_column(header_map, ("transcript_id", "isoform", "isoform_id", "transcript"))
    idx_count = _find_column(header_map, ("count", "counts", "read_count", "num_reads", "exprs", "expression", "umi"))
    idx_prop = _find_column(header_map, ("proportion", "prop", "psi", "ratio", "fraction"))
    if idx_gene is None or idx_tx is None or (idx_count is None and idx_prop is None):
        raise ValueError(f"Unsupported perturbation TSV schema in {tsv_file}: headers={raw_headers!r}.")
    return _LongSchemaColumns(
        gene=idx_gene, tx=idx_tx, count=idx_count, prop=idx_prop,
        depth=_find_column(header_map, ("total_reads", "total_count", "depth", "n_reads")),
        sample=_find_column(header_map, ("sample_id", "sample")),
        pert=_find_column(header_map, ("perturbation_id", "perturbation", "guide", "grna", "group", "condition", "target")),
        cell_ctx=_find_column(header_map, ("cell_context", "cell_line", "cell_type")),
        moa=_find_column(header_map, ("moa_family", "moa")),
        is_ctrl=_find_column(header_map, ("is_control", "control")),
        batch=_find_column(header_map, ("batch_id", "batch")),
        chrom=_find_column(header_map, ("chrom", "chromosome", "chr")),
    )


def _extract_row_count(fields: list[str], cols: _LongSchemaColumns, line_no: int) -> float:
    if cols.count is not None:
        return _parse_non_negative_float(fields[cols.count], f"count at line {line_no}")
    assert cols.prop is not None
    prop = _parse_non_negative_float(fields[cols.prop], f"proportion at line {line_no}")
    depth = (
        _parse_non_negative_float(fields[cols.depth], f"depth at line {line_no}")
        if (cols.depth is not None and fields[cols.depth].strip())
        else _PROPORTION_PSEUDO_DEPTH
    )
    return prop * depth


def _opt_cell(fields: list[str], col_idx: int | None, default: str) -> str:
    if col_idx is not None and fields[col_idx].strip():
        return fields[col_idx].strip()
    return default


def _parse_long_format_rows(
    fh: TextIO,
    raw_headers: list[str],
    header_map: Mapping[str, int],
    delimiter: str,
    ctx: _TSVParseContext,
) -> tuple[dict[str, _ParsedSampleMeta], dict[tuple[str, str], dict[str, float]], set[str]]:
    cols = _resolve_long_schema_columns(header_map, raw_headers, ctx.tsv_file)
    fallback_pert = "Nontarget" if "cell" in header_map else ctx.tsv_file.stem
    sample_meta: dict[str, _ParsedSampleMeta] = {}
    counts: dict[tuple[str, str], dict[str, float]] = defaultdict(lambda: defaultdict(float))
    chrom_blocked: set[str] = set()

    for line_no, raw_line in enumerate(fh, start=2):
        if not raw_line.strip():
            continue
        fields = _split_tsv_row(raw_line, delimiter, len(raw_headers), line_no, ctx.tsv_file)
        gene_id = _require_non_empty_str(fields[cols.gene], f"gene_id at line {line_no}").strip()
        tx_id = _require_non_empty_str(fields[cols.tx], f"transcript_id at line {line_no}").strip()
        if cols.chrom is not None and fields[cols.chrom] and _normalize_chromosome(fields[cols.chrom]) in ctx.conf_chroms:
            chrom_blocked.add(gene_id)
            continue
        row_ctx = _opt_cell(fields, cols.cell_ctx, ctx.default_cell_context)
        row_batch = _opt_cell(fields, cols.batch, ctx.default_batch_id)
        pert_id = _opt_cell(fields, cols.pert, fallback_pert)
        sample_id = _opt_cell(fields, cols.sample, f"{ctx.cohort_id}:{row_ctx}:{pert_id}")
        is_ctrl = (
            _parse_bool_cell(fields[cols.is_ctrl], f"is_control at line {line_no}")
            if (cols.is_ctrl is not None and fields[cols.is_ctrl].strip())
            else pert_id.lower() in ctx.norm_control_ids
        )
        moa = _resolve_moa_family(pert_id, fields[cols.moa] if cols.moa is not None else None, is_ctrl, ctx.moa_by_perturbation)
        _register_parsed_sample(sample_meta, _ParsedSampleMeta(sample_id, pert_id, row_ctx, moa, row_batch, is_ctrl), ctx.tsv_file)
        counts[(sample_id, gene_id)][tx_id] += _extract_row_count(fields, cols, line_no)
    return sample_meta, counts, chrom_blocked


def _parse_perturbation_tsv_rows(ctx: _TSVParseContext) -> tuple[dict[str, _ParsedSampleMeta], dict[tuple[str, str], dict[str, float]], set[str]]:
    with _open_text_maybe_gz(ctx.tsv_file) as fh:
        header_line = next((line.rstrip("\r\n") for line in fh if line.strip()), "")
        if not header_line:
            raise ValueError(f"Empty perturbation matrix TSV: {ctx.tsv_file}")
        delimiter = "\t" if "\t" in header_line else ","
        raw_headers = [h.strip().strip('"') for h in header_line.split(delimiter)]
        header_map = {h.lower(): idx for idx, h in enumerate(raw_headers) if h}
        if all(col in header_map for col in ("gene", "group1", "group2", "alpha1", "beta1", "alpha2", "beta2")):
            return _parse_longcell_sig_rows(fh, raw_headers, header_map, delimiter, ctx)
        return _parse_long_format_rows(fh, raw_headers, header_map, delimiter, ctx)


def _build_gene_matrix_samples(
    gid: str,
    raw_tx_set: set[str],
    sample_ids: Sequence[str],
    counts_by_sample_gene: Mapping[tuple[str, str], Mapping[str, float]],
    sample_meta: Mapping[str, _ParsedSampleMeta],
    *,
    cohort_id: str,
    platform: PlatformType,
    cfg: Stage2DataConfig,
) -> list[GeneLayerBSample]:
    if len(raw_tx_set) < 2:
        return []
    tx_ids = tuple([*sorted(tx for tx in raw_tx_set if not _is_unk_transcript(tx)), *sorted(tx for tx in raw_tx_set if _is_unk_transcript(tx))])
    has_unk = len(tx_ids) >= 2 and _is_unk_transcript(tx_ids[-1])
    is_mode_b = any("CRYPTIC" in tx.upper() or tx.upper().startswith("MODEB_") for tx in tx_ids)
    b_tilde, active_pairs, site_c0, site_c1, pair_distances, iso_feat, unk_feat = _build_default_site_and_isoform_features(
        gid, tx_ids, has_unk, is_mode_b, cfg.cis_in_dim, cfg.iso_in_dim, cfg.unk_in_dim
    )

    out: list[GeneLayerBSample] = []
    for sid in sorted(sample_ids):
        tx_counts = counts_by_sample_gene[(sid, gid)]
        record = _counts_to_diagonal_likelihoods(
            gid, sid, [float(tx_counts.get(tx, 0.0)) for tx in tx_ids], cfg.min_reads_per_gene, cfg.max_reads_per_gene
        )
        if record is None:
            continue
        ident_report = compute_design_identifiability(record, gene_id=gid)
        meta = sample_meta[sid]
        out.append(
            GeneLayerBSample(
                sample_id=sid, cohort_id=cohort_id, cell_context=meta.cell_context, perturbation_id=meta.perturbation_id,
                moa_family=meta.moa_family, platform=platform, batch_id=meta.batch_id, is_control=meta.is_control,
                gene_id=gid, transcript_ids=tx_ids, has_unk=has_unk, likelihoods=record, identifiability=ident_report,
                identifiability_weight=compute_kappa_weight(ident_report, cfg.identifiability_config),
                anchor_logits=_compute_anchor_logits_from_likelihoods(record), b_tilde=b_tilde, active_pairs=active_pairs,
                site_choice0_features=site_c0, site_choice1_features=site_c1, pair_distances=pair_distances,
                isoform_features=iso_feat, unk_features=unk_feat, is_mode_b_expanded=is_mode_b,
            )
        )
    return out


def load_perturbation_matrix_samples(
    tsv_path: str | Path,
    *,
    cohort_id: str,
    cell_context: str,
    platform: PlatformType,
    batch_id: str,
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode = "train",
    control_perturbation_ids: frozenset[str] = _DEFAULT_CONTROL_PERTURBATION_IDS,
    moa_by_perturbation: Mapping[str, str] | None = None,
    data_config: Stage2DataConfig | None = None,
    max_genes: int | None = None,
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
    clean_cohort = _require_non_empty_str(cohort_id, "cohort_id").strip()
    clean_ctx = _require_non_empty_str(cell_context, "cell_context").strip()
    plat = _require_platform(platform, "platform")
    clean_batch = _require_non_empty_str(batch_id, "batch_id").strip()
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    split_guard.assert_roles_allowed(allowed_roles, mode=mode)
    if isinstance(control_perturbation_ids, (str, bytes)):
        raise ValueError("control_perturbation_ids must be a frozenset[str], not a bare string")
    norm_ctrl_ids = frozenset(_require_non_empty_str(cid, "control_perturbation_ids item").strip().lower() for cid in control_perturbation_ids)
    cfg = data_config if data_config is not None else Stage2DataConfig(allowed_roles=allowed_roles, mode=mode)
    if not isinstance(cfg, Stage2DataConfig):
        raise ValueError(f"data_config must be Stage2DataConfig or None, got {type(data_config).__name__}")
    max_g = None if max_genes is None else _require_int(max_genes, "max_genes", min_value=1)
    tsv_file = Path(tsv_path)
    if not tsv_file.is_file():
        raise FileNotFoundError(f"Perturbation matrix TSV not found: {tsv_file}")

    parse_ctx = _TSVParseContext(
        tsv_file=tsv_file, cohort_id=clean_cohort, default_cell_context=clean_ctx, default_batch_id=clean_batch,
        norm_control_ids=norm_ctrl_ids, moa_by_perturbation=moa_by_perturbation,
        conf_chroms=frozenset(_normalize_chromosome(c) for c in split_guard.manifest.policy.confirmation_chromosomes),
    )
    sample_meta, counts_by_sample_gene, chrom_blocked = _parse_perturbation_tsv_rows(parse_ctx)
    eligible_genes = split_guard.filter_gene_ids(sorted({gid for (_, gid) in counts_by_sample_gene if gid not in chrom_blocked}))

    tx_by_gene: dict[str, set[str]] = defaultdict(set)
    samples_for_gene: dict[str, list[str]] = defaultdict(list)
    for sid, gid in sorted(counts_by_sample_gene.keys()):
        if gid not in chrom_blocked:
            samples_for_gene[gid].append(sid)
            tx_by_gene[gid].update(counts_by_sample_gene[(sid, gid)].keys())

    built_samples: list[GeneLayerBSample] = []
    kept_genes = 0
    for gid in eligible_genes:
        if max_g is not None and kept_genes >= max_g:
            break
        gene_samples = _build_gene_matrix_samples(
            gid, tx_by_gene.get(gid, set()), samples_for_gene[gid], counts_by_sample_gene, sample_meta,
            cohort_id=clean_cohort, platform=plat, cfg=cfg,
        )
        if gene_samples:
            built_samples.extend(gene_samples)
            kept_genes += 1

    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in built_samples])
    if leaked:
        raise ValueError(f"D037 forbidden genes detected in loaded perturbation matrix dataset: {leaked[:10]}")
    return Stage2Dataset(samples=built_samples, contrast_pairs=build_within_platform_contrasts(built_samples))


def merge_stage2_datasets(
    datasets: Sequence[Stage2Dataset],
    *,
    split_guard: Stage2SplitGuard,
) -> Stage2Dataset:
    """Merge multiple `D037`-audited `Stage2Dataset` instances and rebuild within-platform contrasts.

    Raises:
        ValueError: Empty `datasets` or any `D037`-forbidden gene detected across inputs.
    """
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    if isinstance(datasets, (str, bytes)) or len(datasets) == 0:
        raise ValueError("datasets must be a non-empty sequence of Stage2Dataset instances")

    merged_samples: list[GeneLayerBSample] = []
    for idx, ds in enumerate(datasets):
        if not isinstance(ds, Stage2Dataset):
            raise ValueError(f"datasets[{idx}] must be Stage2Dataset, got {type(ds).__name__}")
        merged_samples.extend(ds.samples)

    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in merged_samples])
    if leaked:
        raise ValueError(f"D037 forbidden genes detected in merged Stage 2 dataset: {leaked[:10]}")
    return Stage2Dataset(samples=merged_samples, contrast_pairs=build_within_platform_contrasts(merged_samples))
