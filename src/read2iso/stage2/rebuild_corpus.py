"""Stage 2-D corpus alignment, diagonal identifiability repair, KD efficacy, `Delta J` masks, and `K562` `Transport` split (`M14.6-T1`, `D037`/`D045`/`D046`).

Implements the five `M14.6-C1` Stage 2-D corpus hygiene guarantees:
  1. Single `train`-defined per-gene transcript vocabulary (`gene_id -> tuple[str, ...]`)
     enforced identically across `train`, `val`, `test`, and `transport` (`0` scrambled genes).
  2. Native diagonal-RSEM/Kallisto identifiability restoration (`numerical_rank = K`,
     `nullspace_dim = 0`, `kappa_design = 1.0`, `zero_support_isoforms = ()`,
     `identifiability_weight = 1.0`) strictly on zero-ambiguity diagonal likelihoods
     (`n_reads > 0`, `max row nnz <= 1`), leaving multi-mapping / long-read `ker G` and
     `kappa_design` weights 100% untouched.
  3. Leak-free empirical RBP knockdown efficacy (`kd_log2fc`, `kd_efficacy_score in [0, 1]`,
     `basal_ctrl_tpm >= 0`) extracted strictly from target-RBP expression in local ENCODE
     RSEM/Kallisto quantification TSVs with graceful nominal fallback (`is_empirical=False`).
  4. Assay-split `Delta J` supervision classification (`long_read_phased` vs.
     `short_read_diagonal`) masking degenerate 0-count corners (`p_corner <= min_corner_prob`).
  5. Strict `K562` `Transport` experiment partitioning (`transport_rbps subset train_rbps`,
     `0` overlap with `val_rbps` and `disjoint_test_rbps`, `0` `K562` in `train`/`val`).
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Literal

import numpy as np

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import SplitRole
from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage1r.observation_v2 import PlatformType
from read2iso.stage1r.tokenizer_v2 import (
    DesignIdentifiabilityReport,
    compute_design_identifiability,
)
from read2iso.stage2.data import (
    GeneLayerBSample,
    IdentifiabilityWeightConfig,
    Stage2Dataset,
    build_within_platform_contrasts,
    compute_kappa_weight,
)
from read2iso.stage2.encode_perturb import (
    EncodeCorpusBuildConfig,
    EncodeExperimentRecord,
    MultiAxisSplitPolicy,
    _coerce_str_tuple,
    _extract_rsem_gene_tx,
    _find_column,
    _open_text_maybe_gz,
    _parse_non_negative_float,
    _require_bool,
    _require_float,
    _require_int,
    _require_non_empty_str,
    _require_platform,
    _resolve_sample_metadata,
    _select_ordered_gene_transcripts,
    bind_control_anchors,
    normalize_rbp_symbol,
)
from read2iso.stage2.features import (
    _build_default_site_and_isoform_features,
    _compute_anchor_logits_from_likelihoods,
    _counts_to_diagonal_likelihoods,
    _is_unk_transcript,
)
from read2iso.stage2.guards import SplitGuardMode, Stage2SplitGuard

REBUILD_CORPUS_SCHEMA_VERSION: int = 1
AssaySupervisionMode = Literal["long_read_phased", "short_read_diagonal"]
LONG_READ_PLATFORMS: frozenset[PlatformType] = frozenset({"ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX"})

_VALID_ASSAY_MODES: frozenset[str] = frozenset({"long_read_phased", "short_read_diagonal"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ENCFF_RE = re.compile(r"(ENCFF[0-9A-Za-z]+)")
_ENCSR_REP_RE = re.compile(r"(ENCSR[0-9A-Za-z]+_rep[0-9]+)")
_ENCSR_RE = re.compile(r"(ENCSR[0-9A-Za-z]+)")
_SAFE_STEM_RE = re.compile(r"[^A-Za-z0-9_.-]+")
_KD_PSEUDOCOUNT_TPM: float = 1.0
_QUANT_FILE_SUFFIXES: tuple[str, ...] = (".tsv.gz", ".txt.gz", ".tsv", ".txt")
_TX_ID_COL_ALIASES: tuple[str, ...] = ("transcript_id", "target_id", "isoform_id", "isoform", "transcript")
_GENE_ID_COL_ALIASES: tuple[str, ...] = ("gene_id", "gene", "ensembl_gene_id")
_TPM_COL_ALIASES: tuple[str, ...] = ("tpm",)
_FPKM_COL_ALIASES: tuple[str, ...] = ("fpkm",)
_COUNT_COL_ALIASES: tuple[str, ...] = ("expected_count", "est_counts", "count", "counts", "numreads", "num_reads")

__all__ = [
    "LONG_READ_PLATFORMS",
    "REBUILD_CORPUS_SCHEMA_VERSION",
    "AssaySupervisionMode",
    "AssaySupervisionTag",
    "IdentifiabilityRepairSummary",
    "KdEfficacyRecord",
    "TranscriptVocabMap",
    "TransportSplitSummary",
    "build_aligned_stage2_dataset",
    "classify_sample_assay_supervision",
    "compute_delta_j_supervision_mask",
    "extract_empirical_kd_efficacy",
    "extract_train_transcript_vocab",
    "is_strictly_diagonal_likelihoods",
    "partition_k562_transport_experiments",
    "restore_diagonal_rsem_identifiability",
    "verify_transcript_vocab_alignment",
]


def _set_attrs(obj: object, **kwargs: object) -> None:
    for attr, val in kwargs.items():
        object.__setattr__(obj, attr, val)


def _compute_vocab_sha256(transcripts_by_gene: Mapping[str, tuple[str, ...]]) -> str:
    payload = {
        "schema_version": REBUILD_CORPUS_SCHEMA_VERSION,
        "transcripts_by_gene": {gid: list(transcripts_by_gene[gid]) for gid in sorted(transcripts_by_gene)},
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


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

    def __post_init__(self) -> None:
        schema_ver = _require_int(self.schema_version, "schema_version", min_value=1)
        if not isinstance(self.transcripts_by_gene, Mapping):
            raise ValueError(f"transcripts_by_gene must be a Mapping, got {type(self.transcripts_by_gene).__name__}")
        cleaned: dict[str, tuple[str, ...]] = {}
        for raw_gid, raw_txs in self.transcripts_by_gene.items():
            gid = _require_non_empty_str(raw_gid, "transcripts_by_gene key")
            txs = _coerce_str_tuple(raw_txs, f"transcripts_by_gene[{gid!r}]")
            if len(txs) < 2:
                raise ValueError(f"transcripts_by_gene[{gid!r}] must have len >= 2, got {len(txs)}")
            if len(set(txs)) != len(txs):
                raise ValueError(f"transcripts_by_gene[{gid!r}] contains duplicate transcript IDs")
            cleaned[gid] = txs
        ordered = {gid: cleaned[gid] for gid in sorted(cleaned)}
        n_genes = _require_int(self.n_genes, "n_genes", min_value=0)
        if n_genes != len(ordered):
            raise ValueError(f"n_genes ({n_genes}) != len(transcripts_by_gene) ({len(ordered)})")
        sha = _require_non_empty_str(self.vocab_sha256, "vocab_sha256").lower()
        if _SHA256_RE.match(sha) is None:
            raise ValueError(f"vocab_sha256 must be a 64-character lowercase hex digest, got {sha!r}")
        _set_attrs(
            self,
            schema_version=schema_ver,
            transcripts_by_gene=MappingProxyType(ordered),
            n_genes=n_genes,
            vocab_sha256=sha,
        )


@dataclass(frozen=True)
class IdentifiabilityRepairSummary:
    """Audit summary of strictly diagonal RSEM identifiability restoration."""

    n_total_samples: int
    n_previously_identifiable: int
    n_restored_diagonal: int
    n_remaining_ambiguous_unidentifiable: int
    n_identifiable_genes_before: int
    n_identifiable_genes_after: int

    def __post_init__(self) -> None:
        n_tot = _require_int(self.n_total_samples, "n_total_samples", min_value=0)
        n_prev = _require_int(self.n_previously_identifiable, "n_previously_identifiable", min_value=0)
        n_rest = _require_int(self.n_restored_diagonal, "n_restored_diagonal", min_value=0)
        n_rem = _require_int(
            self.n_remaining_ambiguous_unidentifiable,
            "n_remaining_ambiguous_unidentifiable",
            min_value=0,
        )
        n_gb = _require_int(self.n_identifiable_genes_before, "n_identifiable_genes_before", min_value=0)
        n_ga = _require_int(self.n_identifiable_genes_after, "n_identifiable_genes_after", min_value=0)
        if n_prev + n_rest + n_rem > n_tot:
            raise ValueError(
                f"Sample breakdown ({n_prev} + {n_rest} + {n_rem}) exceeds n_total_samples ({n_tot})"
            )
        _set_attrs(
            self,
            n_total_samples=n_tot,
            n_previously_identifiable=n_prev,
            n_restored_diagonal=n_rest,
            n_remaining_ambiguous_unidentifiable=n_rem,
            n_identifiable_genes_before=n_gb,
            n_identifiable_genes_after=n_ga,
        )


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

    def __post_init__(self) -> None:
        sid = _require_non_empty_str(self.sample_id, "sample_id")
        pert = _require_non_empty_str(self.perturbation_id, "perturbation_id")
        ctx = _require_non_empty_str(self.cell_context, "cell_context")
        is_ctrl = _require_bool(self.is_control, "is_control")
        tgt_gid = None if self.target_gene_id is None else _require_non_empty_str(self.target_gene_id, "target_gene_id")
        tr_tpm = None if self.treated_tpm is None else _require_float(self.treated_tpm, "treated_tpm", min_value=0.0)
        basal = _require_float(self.basal_ctrl_tpm, "basal_ctrl_tpm", min_value=0.0)
        log2fc = _require_float(self.kd_log2fc, "kd_log2fc")
        score = _require_float(self.kd_efficacy_score, "kd_efficacy_score", min_value=0.0, max_value=1.0)
        is_emp = _require_bool(self.is_empirical, "is_empirical")
        if is_ctrl and (log2fc != 0.0 or score != 0.0):
            raise ValueError(
                f"Control KdEfficacyRecord must have kd_log2fc == 0.0 and kd_efficacy_score == 0.0; "
                f"got kd_log2fc={log2fc}, kd_efficacy_score={score}"
            )
        _set_attrs(
            self,
            sample_id=sid,
            perturbation_id=pert,
            cell_context=ctx,
            is_control=is_ctrl,
            target_gene_id=tgt_gid,
            treated_tpm=tr_tpm,
            basal_ctrl_tpm=basal,
            kd_log2fc=log2fc,
            kd_efficacy_score=score,
            is_empirical=is_emp,
        )


@dataclass(frozen=True)
class AssaySupervisionTag:
    """Per-sample assay supervision metadata gating pairwise `Delta J` training loss."""

    sample_id: str
    gene_id: str
    platform: PlatformType
    assay_mode: AssaySupervisionMode
    delta_j_supervision_weight: float
    n_nondegenerate_corners: int

    def __post_init__(self) -> None:
        sid = _require_non_empty_str(self.sample_id, "sample_id")
        gid = _require_non_empty_str(self.gene_id, "gene_id")
        plat = _require_platform(self.platform, "platform")
        if not isinstance(self.assay_mode, str) or self.assay_mode not in _VALID_ASSAY_MODES:
            raise ValueError(f"assay_mode must be one of {sorted(_VALID_ASSAY_MODES)}, got {self.assay_mode!r}")
        weight = _require_float(self.delta_j_supervision_weight, "delta_j_supervision_weight", min_value=0.0)
        corners = _require_int(self.n_nondegenerate_corners, "n_nondegenerate_corners", min_value=0)
        if corners > 4:
            raise ValueError(f"n_nondegenerate_corners must be <= 4, got {corners}")
        _set_attrs(
            self,
            sample_id=sid,
            gene_id=gid,
            platform=plat,
            delta_j_supervision_weight=weight,
            n_nondegenerate_corners=corners,
        )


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

    def __post_init__(self) -> None:
        cell_line = _require_non_empty_str(self.transport_cell_line, "transport_cell_line")
        n_exp = _require_int(self.n_transport_experiments, "n_transport_experiments", min_value=0)
        n_rbps = _require_int(self.n_transport_rbps, "n_transport_rbps", min_value=0)
        rbps = _coerce_str_tuple(self.transport_rbps, "transport_rbps")
        if len(rbps) != n_rbps:
            raise ValueError(f"n_transport_rbps ({n_rbps}) != len(transport_rbps) ({len(rbps)})")
        disj_ov = _require_int(self.disjoint_overlap_count, "disjoint_overlap_count", min_value=0)
        val_ov = _require_int(self.val_overlap_count, "val_overlap_count", min_value=0)
        clean = _require_bool(self.d037_clean, "d037_clean")
        _set_attrs(
            self,
            transport_cell_line=cell_line,
            n_transport_experiments=n_exp,
            n_transport_rbps=n_rbps,
            transport_rbps=rbps,
            disjoint_overlap_count=disj_ov,
            val_overlap_count=val_ov,
            d037_clean=clean,
        )


def is_strictly_diagonal_likelihoods(likelihoods: ReadLikelihoods) -> bool:
    """Return `True` iff `likelihoods.n_reads > 0` and every read maps to at most `1` isoform."""
    if not isinstance(likelihoods, ReadLikelihoods):
        raise ValueError(f"likelihoods must be ReadLikelihoods, got {type(likelihoods).__name__}")
    if likelihoods.n_reads <= 0:
        return False
    row_nnz = np.diff(likelihoods.a.indptr)
    return bool(row_nnz.size > 0 and int(np.max(row_nnz)) <= 1)


def _build_diagonal_identifiability_report(likelihoods: ReadLikelihoods, *, gene_id: str) -> DesignIdentifiabilityReport:
    k_iso = int(likelihoods.n_isoforms)
    return DesignIdentifiabilityReport(
        gene_id=gene_id,
        n_reads=int(likelihoods.n_reads),
        n_isoforms=k_iso,
        numerical_rank=k_iso,
        nullspace_dim=0,
        kappa_design=1.0,
        singular_values=np.ones(k_iso, dtype=np.float64),
        collinear_pairs=(),
        zero_support_isoforms=(),
        status="IDENTIFIABLE",
    )


def restore_diagonal_rsem_identifiability(
    dataset: Stage2Dataset,
) -> tuple[Stage2Dataset, IdentifiabilityRepairSummary]:
    """Restore `identifiability_weight = 1.0` strictly on zero-ambiguity diagonal RSEM samples.

    Non-diagonal multi-mapping long-read samples keep their original `ker G` / `kappa_design`
    `identifiability_weight` untouched.
    """
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")

    repaired_samples: list[GeneLayerBSample] = []
    n_prev = 0
    n_restored = 0
    n_remaining = 0
    genes_before: set[str] = set()
    genes_after: set[str] = set()

    for sample in dataset.samples:
        was_identifiable = float(sample.identifiability_weight) > 0.0
        if was_identifiable:
            n_prev += 1
            genes_before.add(sample.gene_id)
            genes_after.add(sample.gene_id)
            repaired_samples.append(sample)
            continue

        if is_strictly_diagonal_likelihoods(sample.likelihoods) and sample.likelihoods.n_isoforms >= 2:
            diag_report = _build_diagonal_identifiability_report(sample.likelihoods, gene_id=sample.gene_id)
            repaired_samples.append(replace(sample, identifiability=diag_report, identifiability_weight=1.0))
            n_restored += 1
            genes_after.add(sample.gene_id)
        else:
            repaired_samples.append(sample)
            n_remaining += 1

    repaired_dataset = Stage2Dataset(
        samples=repaired_samples,
        contrast_pairs=build_within_platform_contrasts(repaired_samples),
    )
    summary = IdentifiabilityRepairSummary(
        n_total_samples=len(repaired_samples),
        n_previously_identifiable=n_prev,
        n_restored_diagonal=n_restored,
        n_remaining_ambiguous_unidentifiable=n_remaining,
        n_identifiable_genes_before=len(genes_before),
        n_identifiable_genes_after=len(genes_after),
    )
    return repaired_dataset, summary


def extract_train_transcript_vocab(train_dataset: Stage2Dataset) -> TranscriptVocabMap:
    """Extract canonical `train`-defined `gene_id -> transcript_ids` vocabulary from `train_dataset`.

    Raises:
        ValueError: Empty `train_dataset` or inconsistent transcript tuples for the same `gene_id`.
    """
    if not isinstance(train_dataset, Stage2Dataset):
        raise ValueError(f"train_dataset must be Stage2Dataset, got {type(train_dataset).__name__}")
    if not train_dataset.samples:
        raise ValueError("train_dataset must be non-empty to extract a transcript vocabulary")

    vocab_map: dict[str, tuple[str, ...]] = {}
    for sample in train_dataset.samples:
        gid = sample.gene_id
        tx_tuple = tuple(sample.transcript_ids)
        if len(tx_tuple) < 2 or len(set(tx_tuple)) != len(tx_tuple):
            raise ValueError(f"Invalid transcript_ids for gene {gid!r}: {tx_tuple!r}")
        existing = vocab_map.get(gid)
        if existing is not None and existing != tx_tuple:
            raise ValueError(
                f"Inconsistent transcript_ids for gene {gid!r} in train_dataset: {existing!r} vs {tx_tuple!r}"
            )
        vocab_map[gid] = tx_tuple

    ordered = {gid: vocab_map[gid] for gid in sorted(vocab_map)}
    return TranscriptVocabMap(
        schema_version=REBUILD_CORPUS_SCHEMA_VERSION,
        transcripts_by_gene=ordered,
        n_genes=len(ordered),
        vocab_sha256=_compute_vocab_sha256(ordered),
    )


def verify_transcript_vocab_alignment(
    dataset: Stage2Dataset,
    vocab: TranscriptVocabMap,
) -> tuple[bool, tuple[str, ...]]:
    """Verify every shared gene in `dataset` uses the exact `vocab.transcripts_by_gene` tuple."""
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    if not isinstance(vocab, TranscriptVocabMap):
        raise ValueError(f"vocab must be TranscriptVocabMap, got {type(vocab).__name__}")

    mismatched: set[str] = set()
    for sample in dataset.samples:
        expected = vocab.transcripts_by_gene.get(sample.gene_id)
        if expected is not None and tuple(sample.transcript_ids) != expected:
            mismatched.add(sample.gene_id)

    sorted_mismatched = tuple(sorted(mismatched))
    return len(sorted_mismatched) == 0, sorted_mismatched


def _build_aligned_samples_for_gene(
    gid: str,
    sample_ids: Sequence[str],
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    resolved_meta: Mapping[str, object],
    cfg: EncodeCorpusBuildConfig,
    ident_cfg: IdentifiabilityWeightConfig,
    fixed_vocab: TranscriptVocabMap | None,
) -> list[GeneLayerBSample]:
    if fixed_vocab is not None and gid in fixed_vocab.transcripts_by_gene:
        tx_ids = fixed_vocab.transcripts_by_gene[gid]
    else:
        tx_ids = _select_ordered_gene_transcripts(gid, sample_ids, sample_gene_counts, cfg)
        if len(tx_ids) < cfg.min_transcripts_per_gene:
            return []

    has_unk = len(tx_ids) >= 2 and _is_unk_transcript(tx_ids[-1])
    is_mode_b = any("CRYPTIC" in tx.upper() or tx.upper().startswith("MODEB_") for tx in tx_ids)
    b_tilde, active_pairs, site_c0, site_c1, pair_distances, iso_feat, unk_feat = (
        _build_default_site_and_isoform_features(
            gid,
            tx_ids,
            has_unk,
            is_mode_b,
            cfg.cis_in_dim,
            cfg.iso_in_dim,
            cfg.unk_in_dim,
        )
    )

    out: list[GeneLayerBSample] = []
    for sid in sample_ids:
        tx_map = sample_gene_counts[sid].get(gid)
        if tx_map is None:
            continue
        if not isinstance(tx_map, Mapping):
            raise ValueError(f"sample_gene_counts[{sid!r}][{gid!r}] must be a Mapping")
        if not tx_map:
            continue
        raw_counts = [
            _require_float(tx_map.get(tx, 0.0), f"count[{sid!r}][{gid!r}][{tx!r}]", min_value=0.0)
            for tx in tx_ids
        ]
        record = _counts_to_diagonal_likelihoods(
            gid,
            sid,
            raw_counts,
            cfg.min_reads_per_gene,
            cfg.max_reads_per_gene,
        )
        if record is None:
            continue
        ident_report = compute_design_identifiability(record, gene_id=gid)
        meta = resolved_meta[sid]
        out.append(
            GeneLayerBSample(
                sample_id=sid,
                cohort_id=meta.cohort_id,  # type: ignore[attr-defined]
                cell_context=meta.cell_context,  # type: ignore[attr-defined]
                perturbation_id=meta.perturbation_id,  # type: ignore[attr-defined]
                moa_family=meta.moa_family,  # type: ignore[attr-defined]
                platform=meta.platform,  # type: ignore[attr-defined]
                batch_id=meta.batch_id,  # type: ignore[attr-defined]
                is_control=meta.is_control,  # type: ignore[attr-defined]
                gene_id=gid,
                transcript_ids=tx_ids,
                has_unk=has_unk,
                likelihoods=record,
                identifiability=ident_report,
                identifiability_weight=compute_kappa_weight(ident_report, ident_cfg),
                anchor_logits=_compute_anchor_logits_from_likelihoods(record),
                b_tilde=b_tilde,
                active_pairs=active_pairs,
                site_choice0_features=site_c0,
                site_choice1_features=site_c1,
                pair_distances=pair_distances,
                isoform_features=iso_feat,
                unk_features=unk_feat,
                is_mode_b_expanded=is_mode_b,
            )
        )
    return out


def _summarize_unrepaired_identifiability(dataset: Stage2Dataset) -> IdentifiabilityRepairSummary:
    ident_genes = {s.gene_id for s in dataset.samples if float(s.identifiability_weight) > 0.0}
    n_prev = sum(1 for s in dataset.samples if float(s.identifiability_weight) > 0.0)
    return IdentifiabilityRepairSummary(
        n_total_samples=len(dataset.samples),
        n_previously_identifiable=n_prev,
        n_restored_diagonal=0,
        n_remaining_ambiguous_unidentifiable=len(dataset.samples) - n_prev,
        n_identifiable_genes_before=len(ident_genes),
        n_identifiable_genes_after=len(ident_genes),
    )


def _resolve_all_sample_metadata(
    sample_ids: Sequence[str],
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    sample_metadata: Mapping[str, Mapping[str, object]],
    *,
    default_cohort: str,
    default_platform: PlatformType,
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
) -> dict[str, object]:
    manifest_roles = {a.sample_id: a.role for a in split_guard.manifest.assignments}
    heldout_contexts = split_guard.manifest.policy.heldout_cell_contexts
    resolved: dict[str, object] = {}
    for sid in sample_ids:
        if not isinstance(sample_gene_counts[sid], Mapping):
            raise ValueError(f"sample_gene_counts[{sid!r}] must be a Mapping")
        if sid not in sample_metadata:
            raise ValueError(f"Missing sample_metadata entry for sample_id {sid!r}")
        if sid in manifest_roles:
            assigned_role = manifest_roles[sid]
            if assigned_role == "confirmation_locked" or assigned_role not in allowed_roles:
                raise ValueError(
                    f"D037 split isolation violation: sample {sid!r} has manifest role {assigned_role!r} "
                    f"disallowed for allowed_roles={sorted(allowed_roles)} in mode={mode!r}"
                )
        raw_ctx = sample_metadata[sid].get("cell_context")
        if mode in {"train", "val"} and isinstance(raw_ctx, str) and raw_ctx.strip() in heldout_contexts:
            raise ValueError(
                f"D037/K562 split isolation violation: sample {sid!r} has held-out cell_context {raw_ctx.strip()!r} "
                f"disallowed in mode={mode!r}"
            )
        resolved[sid] = _resolve_sample_metadata(
            sid,
            sample_metadata[sid],
            default_cohort=default_cohort,
            default_platform=default_platform,
            split_guard=split_guard,
            allowed_roles=allowed_roles,
            mode=mode,
        )
    return resolved


def build_aligned_stage2_dataset(
    sample_gene_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    sample_metadata: Mapping[str, Mapping[str, object]],
    *,
    selected_gene_ids: Sequence[str],
    split_guard: Stage2SplitGuard,
    allowed_roles: frozenset[SplitRole],
    mode: SplitGuardMode,
    fixed_vocab: TranscriptVocabMap | None = None,
    cohort_id: str = "encode_rbp_kd",
    platform: PlatformType = "ILLUMINA_SR",
    config: EncodeCorpusBuildConfig | None = None,
    restore_diagonal_identifiability: bool = True,
) -> tuple[Stage2Dataset, IdentifiabilityRepairSummary]:
    """Assemble a `D037`-audited `Stage2Dataset` aligned to `fixed_vocab` with optional diagonal repair.

    Guarantees:
        - When `fixed_vocab` is provided, every gene present in `fixed_vocab` receives the exact
          `fixed_vocab.transcripts_by_gene[gid]` ordering (`0` scrambled isoform indices across splits).
        - Control-bound `anchor_logits` (`bind_control_anchors`) are strictly enforced.
    """
    if not isinstance(sample_gene_counts, Mapping) or not isinstance(sample_metadata, Mapping):
        raise ValueError("sample_gene_counts and sample_metadata must be Mappings")
    if not isinstance(split_guard, Stage2SplitGuard):
        raise ValueError(f"split_guard must be Stage2SplitGuard, got {type(split_guard).__name__}")
    split_guard.assert_roles_allowed(allowed_roles, mode=mode)
    if fixed_vocab is not None and not isinstance(fixed_vocab, TranscriptVocabMap):
        raise ValueError(f"fixed_vocab must be TranscriptVocabMap or None, got {type(fixed_vocab).__name__}")
    clean_cohort = _require_non_empty_str(cohort_id, "cohort_id")
    clean_platform = _require_platform(platform, "platform")
    cfg = config if config is not None else EncodeCorpusBuildConfig()
    if not isinstance(cfg, EncodeCorpusBuildConfig):
        raise ValueError(f"config must be EncodeCorpusBuildConfig or None, got {type(config).__name__}")
    restore_flag = _require_bool(restore_diagonal_identifiability, "restore_diagonal_identifiability")

    dedup_genes = tuple(dict.fromkeys(_coerce_str_tuple(selected_gene_ids, "selected_gene_ids")))
    eligible_genes = split_guard.filter_gene_ids(dedup_genes)[: cfg.max_genes]
    if not eligible_genes or not sample_gene_counts:
        return Stage2Dataset(samples=(), contrast_pairs=()), IdentifiabilityRepairSummary(0, 0, 0, 0, 0, 0)

    sample_ids = sorted(sample_gene_counts.keys())
    resolved_meta = _resolve_all_sample_metadata(
        sample_ids,
        sample_gene_counts,
        sample_metadata,
        default_cohort=clean_cohort,
        default_platform=clean_platform,
        split_guard=split_guard,
        allowed_roles=allowed_roles,
        mode=mode,
    )

    ident_cfg = IdentifiabilityWeightConfig()
    built_samples = [
        sample
        for gid in eligible_genes
        for sample in _build_aligned_samples_for_gene(
            gid,
            sample_ids,
            sample_gene_counts,
            resolved_meta,
            cfg,
            ident_cfg,
            fixed_vocab,
        )
    ]
    leaked = split_guard.audit_gene_ids_clean([s.gene_id for s in built_samples])
    if leaked:
        raise ValueError(f"D037 forbidden genes detected in aligned Stage 2 dataset: {leaked[:10]}")

    dataset = bind_control_anchors(
        Stage2Dataset(samples=built_samples, contrast_pairs=build_within_platform_contrasts(built_samples))
    )
    if restore_flag:
        dataset, summary = restore_diagonal_rsem_identifiability(dataset)
    else:
        summary = _summarize_unrepaired_identifiability(dataset)

    if fixed_vocab is not None:
        aligned, bad_genes = verify_transcript_vocab_alignment(dataset, fixed_vocab)
        if not aligned:
            raise ValueError(f"Transcript vocabulary alignment failed for genes: {bad_genes[:10]}")
    return dataset, summary


def _empirical_known_probabilities(sample: GeneLayerBSample) -> np.ndarray | None:
    record = sample.likelihoods
    a = record.a
    if a.shape[0] == 0 or a.nnz == 0:
        return None
    k_total = record.n_isoforms
    row_counts = np.diff(a.indptr)
    row_starts = a.indptr[:-1]
    row_max = np.maximum.reduceat(a.data, row_starts)
    scaled = a.data / np.repeat(row_max, row_counts)
    row_sums = np.add.reduceat(scaled, row_starts)
    responsibilities = scaled / np.repeat(row_sums, row_counts)
    soft_counts = np.bincount(a.indices, weights=responsibilities, minlength=k_total).astype(np.float64)
    k_known = int(sample.b_tilde.shape[0])
    known_counts = soft_counts[:k_known]
    known_sum = float(np.sum(known_counts))
    if known_sum <= 0.0 or not math.isfinite(known_sum):
        return None
    return known_counts / known_sum


def _count_sample_nondegenerate_corners(sample: GeneLayerBSample, min_corner_prob: float) -> int:
    if not sample.active_pairs:
        return 0
    pi_known = _empirical_known_probabilities(sample)
    if pi_known is None:
        return 0
    b_tilde = sample.b_tilde
    min_corners = 4
    for m, mp in sample.active_pairs:
        bm = b_tilde[:, m]
        bmp = b_tilde[:, mp]
        corners = (
            float(np.sum(pi_known[(bm < 0.0) & (bmp < 0.0)])),
            float(np.sum(pi_known[(bm < 0.0) & (bmp > 0.0)])),
            float(np.sum(pi_known[(bm > 0.0) & (bmp < 0.0)])),
            float(np.sum(pi_known[(bm > 0.0) & (bmp > 0.0)])),
        )
        nondeg = sum(1 for p in corners if p > min_corner_prob)
        if nondeg < min_corners:
            min_corners = nondeg
    return min_corners


def classify_sample_assay_supervision(
    sample: GeneLayerBSample,
    *,
    short_read_delta_j_weight: float = 0.0,
    long_read_delta_j_weight: float = 1.0,
    min_corner_prob: float = 0.01,
) -> AssaySupervisionTag:
    """Tag a sample as `long_read_phased` or `short_read_diagonal` and compute its `Delta J` supervision weight.

    Invariants:
        - Long-read platforms (`ONT_CDNA`, `ONT_DRNA`, `PACBIO_KINNEX`, `PACBIO_MASSEQ`) receive
          `long_read_delta_j_weight` (default `1.0`).
        - Diagonal short-read samples receive `short_read_delta_j_weight` (default `0.0` for
          assay-split supervision, or downweighted only when all 4 corners exceed `min_corner_prob`).
    """
    if not isinstance(sample, GeneLayerBSample):
        raise ValueError(f"sample must be GeneLayerBSample, got {type(sample).__name__}")
    sr_w = _require_float(short_read_delta_j_weight, "short_read_delta_j_weight", min_value=0.0)
    lr_w = _require_float(long_read_delta_j_weight, "long_read_delta_j_weight", min_value=0.0)
    min_p = _require_float(min_corner_prob, "min_corner_prob", min_value=0.0, max_value=1.0)

    assay_mode: AssaySupervisionMode = (
        "long_read_phased" if sample.platform in LONG_READ_PLATFORMS else "short_read_diagonal"
    )
    n_nondegenerate = _count_sample_nondegenerate_corners(sample, min_p)
    base_weight = lr_w if assay_mode == "long_read_phased" else sr_w
    weight = base_weight if (len(sample.active_pairs) > 0 and n_nondegenerate == 4) else 0.0

    return AssaySupervisionTag(
        sample_id=sample.sample_id,
        gene_id=sample.gene_id,
        platform=sample.platform,
        assay_mode=assay_mode,
        delta_j_supervision_weight=weight,
        n_nondegenerate_corners=n_nondegenerate,
    )


def compute_delta_j_supervision_mask(
    samples: Sequence[GeneLayerBSample],
    *,
    short_read_delta_j_weight: float = 0.0,
    long_read_delta_j_weight: float = 1.0,
    min_corner_prob: float = 0.01,
) -> np.ndarray:
    """Return a finite `float64` array of shape `(len(samples),)` with per-sample `Delta J` weights."""
    if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
        raise ValueError(f"samples must be a Sequence of GeneLayerBSample, got {type(samples).__name__}")
    sr_w = _require_float(short_read_delta_j_weight, "short_read_delta_j_weight", min_value=0.0)
    lr_w = _require_float(long_read_delta_j_weight, "long_read_delta_j_weight", min_value=0.0)
    min_p = _require_float(min_corner_prob, "min_corner_prob", min_value=0.0, max_value=1.0)

    if not samples:
        return np.zeros(0, dtype=np.float64)

    weights = [
        classify_sample_assay_supervision(
            sample,
            short_read_delta_j_weight=sr_w,
            long_read_delta_j_weight=lr_w,
            min_corner_prob=min_p,
        ).delta_j_supervision_weight
        for sample in samples
    ]
    return np.asarray(weights, dtype=np.float64)


def _log2fc_to_efficacy_score(kd_log2fc: float) -> float:
    if kd_log2fc >= 0.0:
        return 0.0
    score = 1.0 - (2.0**kd_log2fc)
    return float(min(max(score, 0.0), 1.0))


def _strip_quant_suffix(filename: str) -> str | None:
    low = filename.lower()
    for suffix in _QUANT_FILE_SUFFIXES:
        if low.endswith(suffix):
            return filename[: -len(suffix)]
    return None


def _index_quant_dir(quant_dir: str | Path | None) -> tuple[Path | None, dict[str, Path], dict[str, Path]]:
    if quant_dir is None:
        return None, {}, {}
    root = Path(quant_dir)
    if not root.is_dir():
        return None, {}, {}
    resolved_root = root.resolve()
    exact_index: dict[str, Path] = {}
    lower_index: dict[str, Path] = {}
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        try:
            resolved_entry = entry.resolve()
        except OSError:
            continue
        if not resolved_entry.is_relative_to(resolved_root) or not resolved_entry.is_file():
            continue
        stem = _strip_quant_suffix(entry.name)
        if stem is None:
            continue
        exact_index.setdefault(stem, resolved_entry)
        lower_index.setdefault(stem.lower(), resolved_entry)
    return resolved_root, exact_index, lower_index


def _resolve_sample_quant_file(
    sample_id: str,
    exact_index: Mapping[str, Path],
    lower_index: Mapping[str, Path],
) -> Path | None:
    if not exact_index:
        return None
    candidates: list[str] = [sample_id]
    sanitized = _SAFE_STEM_RE.sub("_", sample_id).strip("_")
    if sanitized and sanitized != sample_id:
        candidates.append(sanitized)
    for pattern in (_ENCFF_RE, _ENCSR_REP_RE, _ENCSR_RE):
        match = pattern.search(sample_id)
        if match is not None:
            candidates.append(match.group(1))
    for cand in candidates:
        if cand in exact_index:
            return exact_index[cand]
    for cand in candidates:
        low = cand.lower()
        if low in lower_index:
            return lower_index[low]
    return None


def _resolve_gene_expr_columns(header_line: str, path: Path) -> tuple[str, int | None, int | None, int, int]:
    delimiter = "\t" if "\t" in header_line else ","
    raw_headers = [h.strip().strip('"') for h in header_line.split(delimiter)]
    header_map = {h.lower(): idx for idx, h in enumerate(raw_headers) if h}
    idx_tx = _find_column(header_map, _TX_ID_COL_ALIASES)
    idx_gene = _find_column(header_map, _GENE_ID_COL_ALIASES)
    idx_val: int | None = None
    for aliases in (_TPM_COL_ALIASES, _FPKM_COL_ALIASES, _COUNT_COL_ALIASES):
        found = _find_column(header_map, aliases)
        if found is not None:
            idx_val = found
            break
    if idx_val is None or (idx_gene is None and idx_tx is None):
        raise ValueError(f"Unsupported quant TSV schema in {path}: headers={raw_headers!r}")
    min_cols = max(idx_val, idx_gene if idx_gene is not None else 0, idx_tx if idx_tx is not None else 0) + 1
    return delimiter, idx_tx, idx_gene, idx_val, min_cols


def _extract_gene_expr_row(
    fields: list[str],
    idx_tx: int | None,
    idx_gene: int | None,
    idx_val: int,
    line_no: int,
    path: Path,
) -> tuple[str, float] | None:
    val = _parse_non_negative_float(fields[idx_val], f"expression at line {line_no}")
    if idx_tx is not None:
        extracted = _extract_rsem_gene_tx(fields, idx_tx, idx_gene, line_no, path)
        return (extracted[0], val) if extracted is not None else None
    assert idx_gene is not None
    return _require_non_empty_str(fields[idx_gene], f"gene_id at line {line_no}"), val


def _parse_gene_expression_tsv(path: Path) -> dict[str, float]:
    """Parse per-gene expression (preferring `TPM`, then `FPKM`, then expected counts) from a quant TSV."""
    totals: dict[str, float] = defaultdict(float)
    with _open_text_maybe_gz(path) as fh:
        header_line = next((line.rstrip("\r\n") for line in fh if line.strip() and not line.lstrip().startswith("#")), "")
        if not header_line:
            raise ValueError(f"Empty transcript quantification TSV: {path}")
        delimiter, idx_tx, idx_gene, idx_val, min_cols = _resolve_gene_expr_columns(header_line, path)
        for line_no, raw_line in enumerate(fh, start=2):
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue
            fields = [f.strip().strip('"') for f in raw_line.rstrip("\r\n").split(delimiter)]
            if len(fields) < min_cols:
                raise ValueError(f"Malformed row at line {line_no} in {path}: expected >= {min_cols} columns")
            parsed = _extract_gene_expr_row(fields, idx_tx, idx_gene, idx_val, line_no, path)
            if parsed is not None:
                totals[parsed[0]] += parsed[1]

    out: dict[str, float] = {gid: float(val) for gid, val in totals.items()}
    stripped_totals: dict[str, float] = defaultdict(float)
    for gid, val in totals.items():
        stripped_totals[strip_ensembl_version(gid)] += float(val)
    for stripped, val in stripped_totals.items():
        out.setdefault(stripped, float(val))
    return out


def _normalize_symbol_map(symbol_to_gene_id: Mapping[str, str] | None) -> dict[str, str]:
    if symbol_to_gene_id is None:
        return {}
    if not isinstance(symbol_to_gene_id, Mapping):
        raise ValueError(f"symbol_to_gene_id must be a Mapping or None, got {type(symbol_to_gene_id).__name__}")
    lookup: dict[str, str] = {}
    for raw_sym, raw_gid in symbol_to_gene_id.items():
        sym = _require_non_empty_str(raw_sym, "symbol_to_gene_id key")
        gid = _require_non_empty_str(raw_gid, f"symbol_to_gene_id[{sym!r}]")
        lookup[sym] = gid
        lookup[sym.upper()] = gid
        lookup[normalize_rbp_symbol(sym)] = gid
    return lookup


def _normalize_basal_map(control_basal_tpm_by_gene: Mapping[str, float] | None) -> dict[str, float]:
    if control_basal_tpm_by_gene is None:
        return {}
    if not isinstance(control_basal_tpm_by_gene, Mapping):
        raise ValueError(
            f"control_basal_tpm_by_gene must be a Mapping or None, got {type(control_basal_tpm_by_gene).__name__}"
        )
    lookup: dict[str, float] = {}
    for raw_gid, raw_tpm in control_basal_tpm_by_gene.items():
        gid = _require_non_empty_str(raw_gid, "control_basal_tpm_by_gene key")
        tpm = _require_float(raw_tpm, f"control_basal_tpm_by_gene[{gid!r}]", min_value=0.0)
        lookup[gid] = tpm
        lookup.setdefault(strip_ensembl_version(gid), tpm)
    return lookup


def _lookup_gene_value(mapping: Mapping[str, float], gene_id: str) -> float | None:
    if gene_id in mapping:
        return float(mapping[gene_id])
    stripped = strip_ensembl_version(gene_id)
    if stripped in mapping:
        return float(mapping[stripped])
    return None


@dataclass(frozen=True)
class _SampleKdMeta:
    sample_id: str
    cohort_id: str
    cell_context: str
    perturbation_id: str
    batch_id: str
    is_control: bool


def _collect_sample_kd_metadata(dataset: Stage2Dataset) -> dict[str, _SampleKdMeta]:
    meta_by_sid: dict[str, _SampleKdMeta] = {}
    for sample in dataset.samples:
        cur = _SampleKdMeta(
            sample_id=sample.sample_id,
            cohort_id=sample.cohort_id,
            cell_context=sample.cell_context,
            perturbation_id=sample.perturbation_id,
            batch_id=sample.batch_id,
            is_control=sample.is_control,
        )
        prev = meta_by_sid.get(sample.sample_id)
        if prev is not None and (
            prev.perturbation_id != cur.perturbation_id
            or prev.cell_context != cur.cell_context
            or prev.is_control != cur.is_control
        ):
            raise ValueError(f"Conflicting metadata for sample_id {sample.sample_id!r}: {prev!r} vs {cur!r}")
        meta_by_sid[sample.sample_id] = cur
    return meta_by_sid


def _resolve_target_gene_id(
    perturbation_id: str,
    symbol_lookup: Mapping[str, str],
    basal_lookup: Mapping[str, float],
    treated_expr: Mapping[str, float] | None,
) -> str | None:
    norm_rbp = normalize_rbp_symbol(perturbation_id)
    for key in (perturbation_id, norm_rbp, perturbation_id.upper()):
        if key in symbol_lookup:
            return symbol_lookup[key]
    for key in (perturbation_id, norm_rbp):
        if key in basal_lookup or (treated_expr is not None and _lookup_gene_value(treated_expr, key) is not None):
            return key
    return None


def _resolve_basal_ctrl_tpm(
    meta: _SampleKdMeta,
    target_gene_id: str | None,
    basal_lookup: Mapping[str, float],
    ctrl_metas: Sequence[_SampleKdMeta],
    ctrl_expr_by_sid: Mapping[str, Mapping[str, float]],
) -> tuple[float, bool]:
    if target_gene_id is None:
        return 0.0, False
    supplied = _lookup_gene_value(basal_lookup, target_gene_id)
    if supplied is not None:
        return supplied, True

    tiers = (
        [c for c in ctrl_metas if c.cohort_id == meta.cohort_id and c.cell_context == meta.cell_context and c.batch_id == meta.batch_id],
        [c for c in ctrl_metas if c.cohort_id == meta.cohort_id and c.cell_context == meta.cell_context],
        [c for c in ctrl_metas if c.cell_context == meta.cell_context],
        list(ctrl_metas),
    )
    for tier in tiers:
        vals = [
            v
            for ctrl in tier
            if (expr := ctrl_expr_by_sid.get(ctrl.sample_id)) is not None
            and (v := _lookup_gene_value(expr, target_gene_id)) is not None
        ]
        if vals:
            return float(np.mean(vals)), True
    return 0.0, False


def extract_empirical_kd_efficacy(
    dataset: Stage2Dataset,
    *,
    quant_dir: str | Path | None = None,
    symbol_to_gene_id: Mapping[str, str] | None = None,
    control_basal_tpm_by_gene: Mapping[str, float] | None = None,
    nominal_kd_log2fc: float = -2.0,
) -> dict[str, KdEfficacyRecord]:
    """Compute leak-free per-sample KD efficacy records from local ENCODE quant TSVs or nominal fallback.

    Rules:
        - Control samples always receive `kd_log2fc = 0.0` and `kd_efficacy_score = 0.0`.
        - Never accesses any files outside `quant_dir` or any held-out `test` split labels when
          `control_basal_tpm_by_gene` is supplied from `train` controls.
    """
    if not isinstance(dataset, Stage2Dataset):
        raise ValueError(f"dataset must be Stage2Dataset, got {type(dataset).__name__}")
    nom_l2fc = _require_float(nominal_kd_log2fc, "nominal_kd_log2fc")
    nom_score = _log2fc_to_efficacy_score(nom_l2fc)
    symbol_lookup = _normalize_symbol_map(symbol_to_gene_id)
    basal_lookup = _normalize_basal_map(control_basal_tpm_by_gene)

    sample_meta = _collect_sample_kd_metadata(dataset)
    if not sample_meta:
        return {}

    _, exact_index, lower_index = _index_quant_dir(quant_dir)
    parsed_file_cache: dict[Path, dict[str, float]] = {}

    def _get_expr(sid: str) -> dict[str, float] | None:
        qpath = _resolve_sample_quant_file(sid, exact_index, lower_index)
        if qpath is None:
            return None
        if qpath not in parsed_file_cache:
            parsed_file_cache[qpath] = _parse_gene_expression_tsv(qpath)
        return parsed_file_cache[qpath]

    ctrl_metas = [sample_meta[sid] for sid in sorted(sample_meta) if sample_meta[sid].is_control]
    ctrl_expr_by_sid: dict[str, dict[str, float]] = {}
    if control_basal_tpm_by_gene is None and exact_index:
        for ctrl in ctrl_metas:
            expr = _get_expr(ctrl.sample_id)
            if expr is not None:
                ctrl_expr_by_sid[ctrl.sample_id] = expr

    records: dict[str, KdEfficacyRecord] = {}
    for sid in sorted(sample_meta):
        meta = sample_meta[sid]
        if meta.is_control:
            has_ctrl_expr = bool(ctrl_expr_by_sid.get(sid))
            records[sid] = KdEfficacyRecord(
                sample_id=sid,
                perturbation_id=meta.perturbation_id,
                cell_context=meta.cell_context,
                is_control=True,
                target_gene_id=None,
                treated_tpm=None,
                basal_ctrl_tpm=0.0,
                kd_log2fc=0.0,
                kd_efficacy_score=0.0,
                is_empirical=has_ctrl_expr,
            )
            continue

        treated_expr = _get_expr(sid)
        target_gid = _resolve_target_gene_id(meta.perturbation_id, symbol_lookup, basal_lookup, treated_expr)
        treated_tpm = (
            _lookup_gene_value(treated_expr, target_gid)
            if (treated_expr is not None and target_gid is not None)
            else None
        )
        basal_tpm, has_basal = _resolve_basal_ctrl_tpm(meta, target_gid, basal_lookup, ctrl_metas, ctrl_expr_by_sid)

        if treated_tpm is not None and has_basal:
            kd_log2fc = float(math.log2((treated_tpm + _KD_PSEUDOCOUNT_TPM) / (basal_tpm + _KD_PSEUDOCOUNT_TPM)))
            kd_score = _log2fc_to_efficacy_score(kd_log2fc)
            is_emp = True
        else:
            kd_log2fc = nom_l2fc
            kd_score = nom_score
            is_emp = False

        records[sid] = KdEfficacyRecord(
            sample_id=sid,
            perturbation_id=meta.perturbation_id,
            cell_context=meta.cell_context,
            is_control=False,
            target_gene_id=target_gid,
            treated_tpm=treated_tpm,
            basal_ctrl_tpm=basal_tpm,
            kd_log2fc=kd_log2fc,
            kd_efficacy_score=kd_score,
            is_empirical=is_emp,
        )
    return records


def _normalize_rbp_set(raw: object, name: str) -> frozenset[str]:
    if isinstance(raw, (str, bytes)):
        raise ValueError(f"{name} must be a frozenset[str], not a bare string")
    try:
        items = list(raw)  # type: ignore[arg-type]
    except TypeError as exc:
        raise ValueError(f"{name} must be an iterable of strings, got {type(raw).__name__}") from exc
    return frozenset(normalize_rbp_symbol(_require_non_empty_str(r, f"{name} item")) for r in items)


def partition_k562_transport_experiments(
    experiments: Sequence[EncodeExperimentRecord],
    *,
    train_rbps: frozenset[str],
    val_rbps: frozenset[str],
    disjoint_test_rbps: frozenset[str],
    policy: MultiAxisSplitPolicy,
    transport_cell_line: str = "K562",
) -> tuple[tuple[EncodeExperimentRecord, ...], TransportSplitSummary]:
    """Select held-out `K562` experiments whose target RBP is in `train_rbps` and disjoint from `val`/`test`.

    Raises:
        ValueError: Invalid policy or `transport_cell_line` not in `policy.test_cell_lines`.
    """
    if isinstance(experiments, (str, bytes)) or not isinstance(experiments, Sequence):
        raise ValueError(f"experiments must be a Sequence of EncodeExperimentRecord, got {type(experiments).__name__}")
    for idx, exp in enumerate(experiments):
        if not isinstance(exp, EncodeExperimentRecord):
            raise ValueError(f"experiments[{idx}] must be EncodeExperimentRecord, got {type(exp).__name__}")
    if not isinstance(policy, MultiAxisSplitPolicy):
        raise ValueError(f"policy must be MultiAxisSplitPolicy, got {type(policy).__name__}")
    if policy.allow_training_on_eval_only_outputs is not False:
        raise ValueError("policy.allow_training_on_eval_only_outputs must be False (D037/D038)")

    clean_cell = _require_non_empty_str(transport_cell_line, "transport_cell_line")
    test_cells_lower = {c.strip().lower() for c in policy.test_cell_lines}
    if clean_cell.lower() not in test_cells_lower:
        raise ValueError(
            f"transport_cell_line {clean_cell!r} must be in policy.test_cell_lines={sorted(policy.test_cell_lines)}"
        )

    norm_train = _normalize_rbp_set(train_rbps, "train_rbps")
    norm_val = _normalize_rbp_set(val_rbps, "val_rbps") | policy.val_rbps
    norm_disjoint = _normalize_rbp_set(disjoint_test_rbps, "disjoint_test_rbps") | policy.test_rbps
    eligible_rbps = norm_train - norm_val - norm_disjoint

    target_cell_lower = clean_cell.lower()
    selected: list[EncodeExperimentRecord] = []
    for exp in experiments:
        if exp.is_control:
            continue
        if exp.biosample.strip().lower() != target_cell_lower:
            continue
        norm_rbp = normalize_rbp_symbol(exp.target_rbp)
        if norm_rbp in eligible_rbps:
            selected.append(exp)

    selected.sort(key=lambda e: (e.experiment_accession, normalize_rbp_symbol(e.target_rbp)))
    transport_rbps = tuple(sorted({normalize_rbp_symbol(e.target_rbp) for e in selected}))
    transport_rbp_set = set(transport_rbps)
    disjoint_overlap = len(transport_rbp_set & norm_disjoint)
    val_overlap = len(transport_rbp_set & norm_val)
    d037_clean = (
        disjoint_overlap == 0
        and val_overlap == 0
        and policy.allow_training_on_eval_only_outputs is False
        and target_cell_lower in test_cells_lower
    )

    summary = TransportSplitSummary(
        transport_cell_line=clean_cell,
        n_transport_experiments=len(selected),
        n_transport_rbps=len(transport_rbps),
        transport_rbps=transport_rbps,
        disjoint_overlap_count=disjoint_overlap,
        val_overlap_count=val_overlap,
        d037_clean=d037_clean,
    )
    return tuple(selected), summary
