"""5-day continuous-time dynamical validation on companion series GSE245323 (M09, D035).

Implements the public surface specified in
`docs/m09-fiveday-and-layerb/interface-contract-fiveday.md`
(v1.1, Built-In Safeguards M9-S1 & M9-S3, Resolved Q3, and Mandatory Director
Safeguards M9-D1 & M9-D3):
- Schema-validating RSEM loader (`audit_and_load_gse245323_rsem`) across all 24
  `GSE245323` samples (`Days 0, 1, 2, 3, 5`; `5, 5, 5, 4, 5` replicates).
- Strict 1-to-1 `GENCODE v32 <-> v28` FSM mapping (`build_fiveday_cohort`) rejecting
  duplicate-ENST collisions, enforcing base-ID confirmation masking across all 325
  `D037` confirmation genes (`assert_fiveday_confirmation_masked`), and recording
  read-only `Q3` survival diagnostics at `min_sample_count in {10.0, 15.0, 20.0}`.
- Zero-Day-2-leakage PCA projection (`project_heldout_samples_onto_pca`),
  unconstrained multi-horizon direct baseline (`SeqDirectFourDay`), and full three-test
  `D035` validation (`run_m09_fiveday_validation`).
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import io
import math
import re
import tarfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

import numpy as np
import scipy.interpolate as interp
import scipy.optimize as opt
import scipy.special as sp
import torch
from torch import nn

from read2iso.forecast.baselines import (
    BaselineFitConfig,
    PersistenceBaseline,
    ShrunkPersistenceBaseline,
    assert_confirmation_masked,
    dirichlet_multinomial_loglik,
    multinomial_loglik_and_ceiling,
)
from read2iso.forecast.cellstate import (
    CellStatePCAResult,
    fit_training_fold_cellstate_pca,
)
from read2iso.forecast.evaluate import permute_features_stratified
from read2iso.forecast.features import (
    D_ISO0B,
    D_MOTIF,
    GeneFeatureBundle,
    MotifScannerEncoder,
    SitePairWindows,
    assert_no_leaked_columns,
    collate_site_windows,
    compute_choice_motif_vector,
    compute_day0_gene_context,
)
from read2iso.forecast.model import (
    GateG3Report,
    SeqCoordODE,
    SeqCoordODEConfig,
    fit_shrunk_persistence_multiday,
    verify_gate_g3,
)
from read2iso.tokenizer import (
    CONFIRMATION_CHROMS,
    LAYER_B_CASE_STUDY_GENES,
    GeneTokenization,
    LayerACohort,
    RepresentationMode,
    compute_active_sites_and_pairs,
)

GSE245323_URL: str = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245323/suppl/GSE245323_RAW.tar"
)

# Authoritative 24-sample manifest (Verified from m2-series-matrix-excerpt.txt:76-99):
# tuple of (gsm_id, day_float, replicate_int)
GSE245323_SAMPLES: tuple[tuple[str, float, int], ...] = (
    ("GSM7840858", 0.0, 1),
    ("GSM7840859", 0.0, 2),
    ("GSM7840860", 0.0, 3),
    ("GSM7840861", 0.0, 4),
    ("GSM7840862", 0.0, 5),
    ("GSM7840863", 1.0, 1),
    ("GSM7840864", 1.0, 2),
    ("GSM7840865", 1.0, 3),
    ("GSM7840866", 1.0, 4),
    ("GSM7840867", 1.0, 5),
    ("GSM7840868", 2.0, 1),
    ("GSM7840869", 2.0, 2),
    ("GSM7840870", 2.0, 3),
    ("GSM7840871", 2.0, 4),
    ("GSM7840872", 2.0, 5),
    ("GSM7840873", 3.0, 1),
    ("GSM7840874", 3.0, 2),
    ("GSM7840875", 3.0, 3),
    ("GSM7840876", 3.0, 5),
    ("GSM7840877", 5.0, 1),
    ("GSM7840878", 5.0, 2),
    ("GSM7840879", 5.0, 4),
    ("GSM7840880", 5.0, 5),
    ("GSM7840881", 5.0, 6),
)

FiveDayDirectVariant = Literal["tier0a_only", "tier0b_lean", "full"]

__all__ = [
    "FiveDayCohort",
    "FiveDayDirectVariant",
    "FiveDayGeneRecord",
    "FiveDayMappingAudit",
    "GSE245323_SAMPLES",
    "GSE245323_URL",
    "M09FiveDayReport",
    "MultiHorizonBootstrapComparison",
    "MultiHorizonMetrics",
    "RSEMDataset",
    "SeqDirectFourDay",
    "assert_fiveday_confirmation_masked",
    "audit_and_load_gse245323_rsem",
    "build_fiveday_cohort",
    "project_heldout_samples_onto_pca",
    "run_m09_fiveday_validation",
    "strip_ensembl_version",
]

_DEFAULT_TIER0B_LEAN_CONFIG = SeqCoordODEConfig(variant="tier0b_lean")
_DEFAULT_BASELINE_FIT_CONFIG = BaselineFitConfig()

_ENSEMBL_VERSION_RE = re.compile(r"\.\d+(?=_|$)")
_Q3_DIAGNOSTIC_THRESHOLDS: tuple[float, ...] = (10.0, 15.0, 20.0)
_REQUIRED_RSEM_COLUMNS: tuple[str, ...] = ("transcript_id", "gene_id", "expected_count", "TPM")
_VALID_DIRECT_VARIANTS: frozenset[str] = frozenset({"tier0a_only", "tier0b_lean", "full"})
_DAY2_MODEL_ORDER: tuple[str, ...] = (
    "B0",
    "B1",
    "B2_interp_linear",
    "B2_interp_spline",
    "A1_no_features",
    "A2_shuffled_lean",
    "SeqCoordODE_tier0a",
    "SeqCoordODE_tier0a_instantaneous",
    "SeqCoordODE_tier0b_lean",
    "SeqCoordODE_tier0b_lean_instantaneous",
    "SeqCoordODE_full",
    "SeqCoordODE_full_instantaneous",
)
_FOURDAY_MODEL_ORDER: tuple[str, ...] = (
    "B0",
    "B1",
    "B2_4day_tier0a",
    "B2_4day_tier0b_lean",
    "B2_4day_full",
    "A1_no_features",
    "A2_shuffled_lean",
    "SeqCoordODE_tier0a",
    "SeqCoordODE_tier0a_instantaneous",
    "SeqCoordODE_tier0b_lean",
    "SeqCoordODE_tier0b_lean_instantaneous",
    "SeqCoordODE_full",
    "SeqCoordODE_full_instantaneous",
)


# ---------------------------------------------------------------------------
# Public Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RSEMDataset:
    """Parsed 24-sample RSEM isoform and gene matrices from `GSE245323_RAW.tar`."""

    sample_ids: tuple[str, ...]
    sample_times: np.ndarray
    sample_replicates: tuple[int, ...]
    isoform_ids: tuple[str, ...]
    isoform_gene_ids: tuple[str, ...]
    isoform_expected_counts: np.ndarray
    isoform_tpm: np.ndarray
    gene_ids: tuple[str, ...]
    gene_expected_counts: np.ndarray
    source_files: tuple[str, ...]


@dataclass(frozen=True)
class FiveDayMappingAudit:
    """Reproducible audit of `GSE245324` -> `GSE245323` (`GENCODE v32 <-> v28`) FSM mapping (`M09-C1`)."""

    total_gse245324_usable_genes: int
    n_mapped_usable_genes: int
    n_dev_genes: int
    n_conf_genes_masked: int
    n_site_level_dev: int
    n_isoform_level_dev: int
    exact_version_tx_matches: int
    base_id_tx_matches: int
    excluded_no_fsm_genes: int
    excluded_duplicate_enst_genes: int
    excluded_missing_in_rsem_genes: int
    excluded_low_count_genes: int
    excluded_single_token_genes: int
    dev_gene_counts_by_min_sample_count: Mapping[str, int]
    per_gene_rows: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class FiveDayGeneRecord:
    """One gene in the 5-day `GSE245323` cohort (`confirmation` genes hard-masked with `NaN` on `t > 0`)."""

    gene_id: str
    base_gene_id: str
    chrom: str
    strand: Literal["+", "-"]
    split: Literal["development", "confirmation"]
    m2_split: Literal["tuning", "reporting", "none"]
    is_encoder_train_excluded: bool
    isoform_ids: tuple[str, ...]
    mapped_enst_ids: tuple[str, ...]
    mapping_match_modes: tuple[Literal["exact", "base_id"], ...]
    has_unk: bool
    token_names: tuple[str, ...]
    token_counts: np.ndarray
    token_tpm: np.ndarray
    day0_pooled_counts: np.ndarray
    day0_oov_observed_tx_count: int
    targets_masked: bool


@dataclass(frozen=True)
class FiveDayCohort:
    """Complete `GSE245323` 5-day cohort with `D037` confirmation masking and mapping audit."""

    genes: tuple[FiveDayGeneRecord, ...]
    sample_ids: tuple[str, ...]
    sample_times: np.ndarray
    sample_replicates: tuple[int, ...]
    confirmation_targets_masked: bool
    audit: FiveDayMappingAudit


@dataclass(frozen=True)
class MultiHorizonMetrics:
    """Out-of-fold metrics for one named horizon (e.g., `'day1'`, `'day2'`, `'day3'`, `'day5'`, `'combined'`)."""

    horizon: str
    eval_time: float | None
    n_genes: int
    n_changing_genes: int
    total_reads: float
    multinomial_ll_per_read: float
    ceiling_ll_per_read: float
    dm_ll_per_read: float
    gap_closed: float
    mean_ae_all: float
    mean_ae_changing: float
    mean_jsd_all: float
    direction_accuracy: float
    n_direction_tokens: int
    boundary_estimate_rate: float


@dataclass(frozen=True)
class MultiHorizonBootstrapComparison:
    """Paired `2,000`-draw gene-bootstrap 95% CI comparing `candidate - reference` on a named horizon."""

    candidate: str
    reference: str
    horizon: str
    delta_multinomial_ll_per_read: float
    ci95_multinomial_ll_per_read: tuple[float, float]
    delta_dm_ll_per_read: float
    ci95_dm_ll_per_read: tuple[float, float]
    delta_gap_closed: float
    ci95_gap_closed: tuple[float, float]
    delta_mean_ae_all: float
    ci95_mean_ae_all: tuple[float, float]
    passes_strictly_positive_ll: bool


@dataclass(frozen=True)
class M09FiveDayReport:
    """Complete `D035` 5-day dynamical validation report (`Test 1` Day 2, `Test 2` 2D vs 4-day, `Test 3` kappa lag)."""

    mapping_audit: Mapping[str, object]
    cellstate_full_fold_summaries: tuple[Mapping[str, object], ...]
    cellstate_day2_holdout_summaries: tuple[Mapping[str, object], ...]
    day2_c_interpolation_errors: Mapping[str, Mapping[str, float]]
    day2_metrics_by_model: Mapping[str, MultiHorizonMetrics]
    day2_comparisons: Mapping[str, MultiHorizonBootstrapComparison]
    fourday_metrics_by_model: Mapping[str, Mapping[str, MultiHorizonMetrics]]
    fourday_comparisons: Mapping[str, MultiHorizonBootstrapComparison]
    learned_kappa_summaries: Mapping[str, Mapping[str, float]]
    tpm_sensitivity_summary: Mapping[str, Mapping[str, float]]
    gate_g3_fiveday: GateG3Report
    dm_concentration_day2_cv: float
    dm_concentration_fourday_cv: float


# ---------------------------------------------------------------------------
# Internal Validation and Utility Helpers
# ---------------------------------------------------------------------------


def strip_ensembl_version(identifier: str) -> str:
    """Strip `.version` suffix from Ensembl `ENSG`/`ENST` identifiers; leave other IDs unchanged."""
    if not isinstance(identifier, str):
        raise TypeError(f"identifier must be a str, got {type(identifier).__name__}.")
    if identifier.startswith(("ENSG", "ENST")):
        return _ENSEMBL_VERSION_RE.sub("", identifier)
    return identifier


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_nonnegative_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}.")
    return fval


def _validate_positive_float(name: str, value: float) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"{name} must be a positive finite float, got {value!r}.")
    return fval


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _jsd_nats(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    safe_m = np.where(m > 0.0, m, 1.0)
    log_m = np.log(safe_m)
    kl_pm = float(np.where(p > 0.0, p * (np.log(np.where(p > 0.0, p, 1.0)) - log_m), 0.0).sum())
    kl_qm = float(np.where(q > 0.0, q * (np.log(np.where(q > 0.0, q, 1.0)) - log_m), 0.0).sum())
    return max(0.0, 0.5 * (kl_pm + kl_qm))


def _horizon_label(day_val: float) -> str:
    rounded = round(float(day_val))
    if abs(float(day_val) - float(rounded)) <= 1e-9:
        return f"day{int(rounded)}"
    return f"day{float(day_val):g}"


def _open_text_maybe_gzip(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, mode="rt", encoding="utf-8", newline="")
    return path.open(mode="r", encoding="utf-8", newline="")


def _extract_site_windows_raw_pair(
    wins: Sequence[SitePairWindows],
    *,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract deterministic `(M, D_MOTIF)` raw motif vectors directly from `SitePairWindows`."""
    if not wins:
        empty = torch.zeros((0, D_MOTIF), dtype=torch.float64, device=device)
        return empty, empty
    raw0 = np.stack([compute_choice_motif_vector(w.choice_0) for w in wins], axis=0).astype(np.float64, copy=False)
    raw1 = np.stack([compute_choice_motif_vector(w.choice_1) for w in wins], axis=0).astype(np.float64, copy=False)
    return (
        torch.as_tensor(raw0, dtype=torch.float64, device=device),
        torch.as_tensor(raw1, dtype=torch.float64, device=device),
    )


# ---------------------------------------------------------------------------
# 1. Schema-Validating RSEM Loader (`audit_and_load_gse245323_rsem`)
# ---------------------------------------------------------------------------


def _is_isoforms_results_filename(basename: str) -> bool:
    if basename.startswith("._"):
        return False
    return basename.endswith(".isoforms.results") or basename.endswith(".isoforms.results.gz")


def _match_expected_gsm(
    basename: str,
    gsm_patterns: Sequence[tuple[str, re.Pattern[str]]],
) -> str | None:
    matched = [gsm for gsm, pat in gsm_patterns if pat.search(basename) is not None]
    if len(matched) > 1:
        raise ValueError(
            f"RSEM isoform file {basename!r} ambiguously matches multiple expected sample IDs: {matched!r}."
        )
    return matched[0] if matched else None


def _parse_rsem_isoform_stream(
    text_stream: IO[str],
    source_name: str,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Parse one RSEM `.isoforms.results` TSV stream with strict schema and finiteness validation."""
    reader = csv.DictReader(text_stream, delimiter="\t")
    if reader.fieldnames is None:
        raise ValueError(f"RSEM isoform file {source_name!r} is empty or lacks a header.")
    header_set = set(reader.fieldnames)
    missing_cols = [col for col in _REQUIRED_RSEM_COLUMNS if col not in header_set]
    if missing_cols:
        raise ValueError(
            f"RSEM isoform file {source_name!r} is missing required columns {missing_cols!r}; "
            f"found {reader.fieldnames!r}."
        )

    tx_ids: list[str] = []
    gene_ids: list[str] = []
    counts_list: list[float] = []
    tpm_list: list[float] = []
    seen_tx: set[str] = set()

    for line_no, row in enumerate(reader, start=2):
        raw_tx = row.get("transcript_id")
        raw_gene = row.get("gene_id")
        raw_cnt = row.get("expected_count")
        raw_tpm = row.get("TPM")
        if raw_tx is None or raw_gene is None or raw_cnt is None or raw_tpm is None:
            raise ValueError(f"Truncated RSEM row at line {line_no} in {source_name!r}.")
        tx_id = raw_tx.strip()
        gene_id = raw_gene.strip()
        if not tx_id or not gene_id:
            raise ValueError(f"Empty transcript_id or gene_id at line {line_no} in {source_name!r}.")
        if tx_id in seen_tx:
            raise ValueError(f"Duplicate transcript_id {tx_id!r} in RSEM file {source_name!r}.")
        seen_tx.add(tx_id)

        try:
            cnt = float(raw_cnt)
            tpm = float(raw_tpm)
        except ValueError as exc:
            raise ValueError(
                f"Non-numeric expected_count/TPM at line {line_no} ({tx_id!r}) in {source_name!r}."
            ) from exc

        if not math.isfinite(cnt) or cnt < 0.0:
            raise ValueError(
                f"Invalid negative or non-finite expected_count={cnt!r} for {tx_id!r} in {source_name!r}."
            )
        if not math.isfinite(tpm) or tpm < 0.0:
            raise ValueError(
                f"Invalid negative or non-finite TPM={tpm!r} for {tx_id!r} in {source_name!r}."
            )

        tx_ids.append(tx_id)
        gene_ids.append(gene_id)
        counts_list.append(cnt)
        tpm_list.append(tpm)

    if not tx_ids:
        raise ValueError(f"RSEM isoform file {source_name!r} contains zero transcript rows.")

    return (
        tx_ids,
        gene_ids,
        np.asarray(counts_list, dtype=np.float64),
        np.asarray(tpm_list, dtype=np.float64),
    )


def audit_and_load_gse245323_rsem(
    tar_or_dir_path: str | Path,
    *,
    expected_samples: Sequence[tuple[str, float, int]] = GSE245323_SAMPLES,
) -> RSEMDataset:
    """Load and validate all 24 `GSE245323` RSEM `.isoforms.results[.gz]` files from tar or dir."""
    if not expected_samples:
        raise ValueError("expected_samples must not be empty.")

    sample_ids_list: list[str] = []
    sample_times_list: list[float] = []
    sample_reps_list: list[int] = []
    seen_gsm: set[str] = set()
    for entry in expected_samples:
        if len(entry) != 3:
            raise ValueError(f"Each expected_samples entry must be (gsm_id, day, replicate), got {entry!r}.")
        gsm_id = str(entry[0]).strip()
        day_val = _validate_nonnegative_float("sample day", entry[1])
        rep_val = _validate_positive_int("sample replicate", entry[2])
        if not gsm_id:
            raise ValueError("Sample ID in expected_samples must be non-empty.")
        if gsm_id in seen_gsm:
            raise ValueError(f"Duplicate sample ID {gsm_id!r} in expected_samples.")
        seen_gsm.add(gsm_id)
        sample_ids_list.append(gsm_id)
        sample_times_list.append(day_val)
        sample_reps_list.append(rep_val)

    gsm_patterns = [
        (gsm, re.compile(rf"(?<![A-Za-z0-9]){re.escape(gsm)}(?![A-Za-z0-9])")) for gsm in sample_ids_list
    ]

    src_path = Path(tar_or_dir_path)
    if not src_path.exists():
        raise FileNotFoundError(f"GSE245323 RSEM path not found: {src_path}")

    parsed_by_gsm: dict[str, tuple[str, list[str], list[str], np.ndarray, np.ndarray]] = {}

    if src_path.is_dir():
        matched_paths: dict[str, list[Path]] = defaultdict(list)
        for file_path in sorted(src_path.rglob("*")):
            if not file_path.is_file():
                continue
            if not _is_isoforms_results_filename(file_path.name):
                continue
            gsm = _match_expected_gsm(file_path.name, gsm_patterns)
            if gsm is not None:
                matched_paths[gsm].append(file_path)

        duplicates = {gsm: [p.name for p in paths] for gsm, paths in matched_paths.items() if len(paths) > 1}
        if duplicates:
            raise ValueError(f"Duplicate RSEM isoform files matched expected GSMs in {src_path}: {duplicates!r}.")
        missing = [gsm for gsm in sample_ids_list if gsm not in matched_paths]
        if missing:
            raise ValueError(f"Missing expected GSM RSEM isoform files in {src_path}: {missing!r}.")

        for gsm in sample_ids_list:
            fpath = matched_paths[gsm][0]
            with _open_text_maybe_gzip(fpath) as fh:
                tx_ids, g_ids, cnts, tpms = _parse_rsem_isoform_stream(fh, fpath.name)
            parsed_by_gsm[gsm] = (fpath.name, tx_ids, g_ids, cnts, tpms)
    else:
        with tarfile.open(src_path, mode="r:*") as tf:
            matched_members: dict[str, list[tarfile.TarInfo]] = defaultdict(list)
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                basename = Path(member.name).name
                if not _is_isoforms_results_filename(basename):
                    continue
                gsm = _match_expected_gsm(basename, gsm_patterns)
                if gsm is not None:
                    matched_members[gsm].append(member)

            duplicates = {
                gsm: [Path(m.name).name for m in mems]
                for gsm, mems in matched_members.items()
                if len(mems) > 1
            }
            if duplicates:
                raise ValueError(
                    f"Duplicate RSEM isoform files matched expected GSMs in archive {src_path}: {duplicates!r}."
                )
            missing = [gsm for gsm in sample_ids_list if gsm not in matched_members]
            if missing:
                raise ValueError(f"Missing expected GSM RSEM isoform files in archive {src_path}: {missing!r}.")

            for gsm in sample_ids_list:
                member = matched_members[gsm][0]
                basename = Path(member.name).name
                raw_fh = tf.extractfile(member)
                if raw_fh is None:
                    raise ValueError(f"Could not extract tar member {member.name!r} from {src_path}.")
                with raw_fh:
                    if basename.endswith(".gz"):
                        with gzip.GzipFile(fileobj=raw_fh, mode="rb") as gz_fh:
                            with io.TextIOWrapper(gz_fh, encoding="utf-8", newline="") as text_fh:
                                tx_ids, g_ids, cnts, tpms = _parse_rsem_isoform_stream(text_fh, basename)
                    else:
                        with io.TextIOWrapper(raw_fh, encoding="utf-8", newline="") as text_fh:
                            tx_ids, g_ids, cnts, tpms = _parse_rsem_isoform_stream(text_fh, basename)
                parsed_by_gsm[gsm] = (basename, tx_ids, g_ids, cnts, tpms)

    # Align all samples onto sample 0's transcript ordering and verify identical (tx_id -> gene_id) mapping.
    first_gsm = sample_ids_list[0]
    _, ref_tx_ids, ref_gene_ids, _, _ = parsed_by_gsm[first_gsm]
    n_tx = len(ref_tx_ids)
    n_samples = len(sample_ids_list)
    tx_to_row = {tx_id: idx for idx, tx_id in enumerate(ref_tx_ids)}

    isoform_expected_counts = np.empty((n_tx, n_samples), dtype=np.float64)
    isoform_tpm = np.empty((n_tx, n_samples), dtype=np.float64)
    source_files: list[str] = []

    for s_idx, gsm in enumerate(sample_ids_list):
        src_name, tx_ids, g_ids, cnts, tpms = parsed_by_gsm[gsm]
        source_files.append(src_name)
        if len(tx_ids) != n_tx:
            raise ValueError(
                f"Transcript count mismatch in {src_name!r} ({len(tx_ids)}) vs {source_files[0]!r} ({n_tx})."
            )
        if tx_ids == ref_tx_ids:
            if g_ids != ref_gene_ids:
                raise ValueError(f"gene_id mapping mismatch in {src_name!r} vs {source_files[0]!r}.")
            isoform_expected_counts[:, s_idx] = cnts
            isoform_tpm[:, s_idx] = tpms
        else:
            if set(tx_ids) != set(ref_tx_ids):
                raise ValueError(f"Transcript ID set mismatch in {src_name!r} vs {source_files[0]!r}.")
            for row_i, (tx_id, gid) in enumerate(zip(tx_ids, g_ids, strict=True)):
                target_row = tx_to_row[tx_id]
                if ref_gene_ids[target_row] != gid:
                    raise ValueError(
                        f"Inconsistent gene_id for transcript {tx_id!r} in {src_name!r}: "
                        f"expected {ref_gene_ids[target_row]!r}, got {gid!r}."
                    )
                isoform_expected_counts[target_row, s_idx] = cnts[row_i]
                isoform_tpm[target_row, s_idx] = tpms[row_i]

    gene_ids_sorted = tuple(sorted(set(ref_gene_ids)))
    gene_to_idx = {gid: idx for idx, gid in enumerate(gene_ids_sorted)}
    gene_row_indices = np.array([gene_to_idx[gid] for gid in ref_gene_ids], dtype=np.int64)
    gene_expected_counts = np.zeros((len(gene_ids_sorted), n_samples), dtype=np.float64)
    np.add.at(gene_expected_counts, gene_row_indices, isoform_expected_counts)

    return RSEMDataset(
        sample_ids=tuple(sample_ids_list),
        sample_times=np.asarray(sample_times_list, dtype=np.float64),
        sample_replicates=tuple(sample_reps_list),
        isoform_ids=tuple(ref_tx_ids),
        isoform_gene_ids=tuple(ref_gene_ids),
        isoform_expected_counts=isoform_expected_counts,
        isoform_tpm=isoform_tpm,
        gene_ids=gene_ids_sorted,
        gene_expected_counts=gene_expected_counts,
        source_files=tuple(source_files),
    )


# ---------------------------------------------------------------------------
# 2. Strict 1-to-1 FSM Mapping & `M9-S1` Confirmation Masking
# ---------------------------------------------------------------------------


def _load_sqanti_fsm_mapping(sqanti_classification_path: str | Path) -> dict[str, str]:
    """Load `isoform -> associated_transcript` strictly for `full-splice_match` known catalog isoforms."""
    req_cols = ("isoform", "structural_category", "associated_transcript")
    assert_no_leaked_columns(req_cols)

    path = Path(sqanti_classification_path)
    if not path.exists():
        raise FileNotFoundError(f"SQANTI3 classification file not found: {path}")

    fsm_map: dict[str, str] = {}
    with _open_text_maybe_gzip(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if reader.fieldnames is None:
            raise ValueError(f"SQANTI3 classification file {path} is empty or lacks a header.")
        header_set = set(reader.fieldnames)
        missing = [c for c in req_cols if c not in header_set]
        if missing:
            raise ValueError(f"SQANTI3 classification file {path} missing required columns {missing!r}.")
        for row in reader:
            iso_id = (row["isoform"] or "").strip()
            struct_cat = (row["structural_category"] or "").strip()
            assoc_tx = (row["associated_transcript"] or "").strip()
            if (
                iso_id
                and struct_cat == "full-splice_match"
                and assoc_tx
                and assoc_tx.lower() not in {"novel", "na"}
            ):
                fsm_map[iso_id] = assoc_tx
    return fsm_map


def build_fiveday_cohort(
    gse245324_cohort: LayerACohort,
    gse245324_tokenizations: Mapping[str, GeneTokenization],
    gse245324_features: Mapping[str, GeneFeatureBundle],
    sqanti_classification_path: str | Path,
    rsem_dataset: RSEMDataset,
    *,
    min_sample_count: float = 20.0,
    min_day0_share: float = 0.05,
) -> tuple[FiveDayCohort, dict[str, GeneTokenization], dict[str, GeneFeatureBundle]]:
    """Build strict 1-to-1 FSM 5-day cohort with `M9-S1` base-ID confirmation masking & re-centered features."""
    assert_confirmation_masked(gse245324_cohort)
    min_cnt = _validate_nonnegative_float("min_sample_count", min_sample_count)
    min_d0 = _validate_nonnegative_float("min_day0_share", min_day0_share)
    if min_d0 >= 1.0:
        raise ValueError(f"min_day0_share must be in [0.0, 1.0), got {min_day0_share!r}.")

    sample_times = np.asarray(rsem_dataset.sample_times, dtype=np.float64)
    day0_mask = np.isclose(sample_times, 0.0)
    pos_mask = sample_times > 0.0
    if not np.any(day0_mask) or not np.any(pos_mask):
        raise ValueError("rsem_dataset.sample_times must contain both Day-0 (0.0) and positive (> 0.0) samples.")

    sqanti_fsm = _load_sqanti_fsm_mapping(sqanti_classification_path)

    # Safeguard M9-S1: match all 325 D037 confirmation genes & case-study genes by exact and base ENSG ID.
    conf_exact_ids = {r.gene_id for r in gse245324_cohort.genes if r.split == "confirmation"}
    conf_base_ids = {strip_ensembl_version(gid) for gid in conf_exact_ids}
    case_exact_ids = set(LAYER_B_CASE_STUDY_GENES)
    case_base_ids = {strip_ensembl_version(gid) for gid in case_exact_ids}

    # Index RSEM transcripts per gene (both exact gene_id and stripped base gene_id).
    rsem_gene_tx_exact: dict[str, list[int]] = defaultdict(list)
    rsem_gene_tx_base: dict[str, list[int]] = defaultdict(list)
    for tx_idx, rsem_gid in enumerate(rsem_dataset.isoform_gene_ids):
        rsem_gene_tx_exact[rsem_gid].append(tx_idx)
        rsem_gene_tx_base[strip_ensembl_version(rsem_gid)].append(tx_idx)

    records: list[FiveDayGeneRecord] = []
    out_tokenizations: dict[str, GeneTokenization] = {}
    out_features: dict[str, GeneFeatureBundle] = {}
    per_gene_rows: list[Mapping[str, object]] = []

    n_dev_genes = 0
    n_conf_genes_masked = 0
    n_site_level_dev = 0
    n_isoform_level_dev = 0
    exact_version_tx_matches = 0
    base_id_tx_matches = 0
    excluded_no_fsm_genes = 0
    excluded_duplicate_enst_genes = 0
    excluded_missing_in_rsem_genes = 0
    excluded_low_count_genes = 0
    excluded_single_token_genes = 0
    dev_counts_by_thresh: dict[str, int] = {f"{t:.1f}": 0 for t in _Q3_DIAGNOSTIC_THRESHOLDS}

    for rec in gse245324_cohort.genes:
        gid = rec.gene_id
        base_gid = strip_ensembl_version(gid)
        is_conf = (
            rec.split == "confirmation"
            or gid in conf_exact_ids
            or base_gid in conf_base_ids
            or rec.chrom in CONFIRMATION_CHROMS
            or rec.m2_split == "reporting"
        )
        split: Literal["development", "confirmation"] = "confirmation" if is_conf else "development"
        is_case = (gid in case_exact_ids) or (base_gid in case_base_ids)
        is_excluded = bool(rec.is_encoder_train_excluded or is_conf or is_case)

        gene_rsem_tx_indices = rsem_gene_tx_exact.get(gid)
        if gene_rsem_tx_indices is None:
            gene_rsem_tx_indices = rsem_gene_tx_base.get(base_gid)

        if not gene_rsem_tx_indices:
            excluded_missing_in_rsem_genes += 1
            per_gene_rows.append(
                {
                    "gene_id": gid,
                    "base_gene_id": base_gid,
                    "chrom": rec.chrom,
                    "split": split,
                    "status": "excluded_missing_in_rsem",
                    "n_gse245324_isoforms": len(rec.isoform_ids),
                    "n_matched_fsm": 0,
                    "n_retained_isoforms": 0,
                    "has_unk": False,
                    "n_tokens": 0,
                    "n_exact_tx_matches": 0,
                    "n_base_id_tx_matches": 0,
                    "representation_mode": "excluded",
                }
            )
            continue

        # Local transcript lookup strictly within this gene's GENCODE v28 RSEM transcripts.
        local_tx_exact: dict[str, int] = {}
        local_tx_base: dict[str, list[int]] = defaultdict(list)
        for tx_idx in gene_rsem_tx_indices:
            rsem_tx_id = rsem_dataset.isoform_ids[tx_idx]
            local_tx_exact[rsem_tx_id] = tx_idx
            local_tx_base[strip_ensembl_version(rsem_tx_id)].append(tx_idx)

        matched_fsms: list[tuple[int, str, str, int, Literal["exact", "base_id"], str]] = []
        for iso_idx, tcons_id in enumerate(rec.isoform_ids):
            assoc_tx = sqanti_fsm.get(tcons_id)
            if assoc_tx is None:
                continue
            assoc_base = strip_ensembl_version(assoc_tx)
            if assoc_tx in local_tx_exact:
                tx_idx = local_tx_exact[assoc_tx]
                matched_fsms.append((iso_idx, tcons_id, assoc_tx, tx_idx, "exact", assoc_base))
            else:
                base_hits = local_tx_base.get(assoc_base, [])
                if len(base_hits) == 1:
                    tx_idx = base_hits[0]
                    matched_rsem_tx = rsem_dataset.isoform_ids[tx_idx]
                    matched_fsms.append((iso_idx, tcons_id, matched_rsem_tx, tx_idx, "base_id", assoc_base))

        if not matched_fsms:
            excluded_no_fsm_genes += 1
            per_gene_rows.append(
                {
                    "gene_id": gid,
                    "base_gene_id": base_gid,
                    "chrom": rec.chrom,
                    "split": split,
                    "status": "excluded_no_fsm",
                    "n_gse245324_isoforms": len(rec.isoform_ids),
                    "n_matched_fsm": 0,
                    "n_retained_isoforms": 0,
                    "has_unk": False,
                    "n_tokens": 0,
                    "n_exact_tx_matches": 0,
                    "n_base_id_tx_matches": 0,
                    "representation_mode": "excluded",
                }
            )
            continue

        # Reject duplicate-ENST collisions (two distinct TCONS mapping to the same base ENST).
        matched_base_ensts = [item[5] for item in matched_fsms]
        if len(set(matched_base_ensts)) != len(matched_base_ensts):
            excluded_duplicate_enst_genes += 1
            per_gene_rows.append(
                {
                    "gene_id": gid,
                    "base_gene_id": base_gid,
                    "chrom": rec.chrom,
                    "split": split,
                    "status": "excluded_duplicate_enst",
                    "n_gse245324_isoforms": len(rec.isoform_ids),
                    "n_matched_fsm": len(matched_fsms),
                    "n_retained_isoforms": 0,
                    "has_unk": False,
                    "n_tokens": 0,
                    "n_exact_tx_matches": 0,
                    "n_base_id_tx_matches": 0,
                    "representation_mode": "excluded",
                }
            )
            continue

        gene_tx_counts = rsem_dataset.isoform_expected_counts[gene_rsem_tx_indices, :]  # (T_g, S)
        gene_totals = gene_tx_counts.sum(axis=0)  # (S,)
        min_obs_sample_count = float(gene_totals.min())
        day0_total = float(gene_totals[day0_mask].sum())

        if day0_total > 0.0:
            retained = [
                item
                for item in matched_fsms
                if (float(rsem_dataset.isoform_expected_counts[item[3], day0_mask].sum()) / day0_total) >= min_d0
            ]
        else:
            retained = []

        retained_tx_set = {item[3] for item in retained}
        # Confirmation-safe has_unk rule: static GENCODE v28 catalog membership only (zero t > 0 inspection).
        unmapped_rsem_tx_indices = [idx for idx in gene_rsem_tx_indices if idx not in retained_tx_set]
        has_unk = len(unmapped_rsem_tx_indices) > 0
        c_g = len(retained) + (1 if has_unk else 0)

        # Read-only Q3 survival diagnostics across {10.0, 15.0, 20.0} on development genes only.
        if split == "development" and day0_total > 0.0 and len(retained) >= 1 and c_g >= 2:
            for thresh in _Q3_DIAGNOSTIC_THRESHOLDS:
                if min_obs_sample_count >= thresh:
                    dev_counts_by_thresh[f"{thresh:.1f}"] += 1

        if day0_total <= 0.0 or min_obs_sample_count < min_cnt:
            excluded_low_count_genes += 1
            per_gene_rows.append(
                {
                    "gene_id": gid,
                    "base_gene_id": base_gid,
                    "chrom": rec.chrom,
                    "split": split,
                    "status": "excluded_low_count",
                    "n_gse245324_isoforms": len(rec.isoform_ids),
                    "n_matched_fsm": len(matched_fsms),
                    "n_retained_isoforms": len(retained),
                    "has_unk": has_unk,
                    "n_tokens": c_g,
                    "n_exact_tx_matches": 0,
                    "n_base_id_tx_matches": 0,
                    "representation_mode": "excluded",
                }
            )
            continue

        if len(retained) == 0 or c_g < 2:
            excluded_single_token_genes += 1
            per_gene_rows.append(
                {
                    "gene_id": gid,
                    "base_gene_id": base_gid,
                    "chrom": rec.chrom,
                    "split": split,
                    "status": "excluded_single_token",
                    "n_gse245324_isoforms": len(rec.isoform_ids),
                    "n_matched_fsm": len(matched_fsms),
                    "n_retained_isoforms": len(retained),
                    "has_unk": has_unk,
                    "n_tokens": c_g,
                    "n_exact_tx_matches": 0,
                    "n_base_id_tx_matches": 0,
                    "representation_mode": "excluded",
                }
            )
            continue

        keep_iso_indices = [item[0] for item in retained]
        retained_tcons = tuple(item[1] for item in retained)
        mapped_ensts = tuple(item[2] for item in retained)
        retained_rsem_rows = [item[3] for item in retained]
        match_modes = tuple(item[4] for item in retained)
        token_names = (*retained_tcons, "UNK") if has_unk else retained_tcons

        known_counts = rsem_dataset.isoform_expected_counts[retained_rsem_rows, :].T  # (S, K'_g)
        known_tpm = rsem_dataset.isoform_tpm[retained_rsem_rows, :].T  # (S, K'_g)

        if has_unk:
            unk_counts = rsem_dataset.isoform_expected_counts[unmapped_rsem_tx_indices, :].sum(axis=0, keepdims=True).T
            unk_tpm = rsem_dataset.isoform_tpm[unmapped_rsem_tx_indices, :].sum(axis=0, keepdims=True).T
            token_counts = np.hstack([known_counts, unk_counts]).astype(np.float64, copy=True)
            token_tpm = np.hstack([known_tpm, unk_tpm]).astype(np.float64, copy=True)
            day0_oov_observed = int(
                (rsem_dataset.isoform_expected_counts[unmapped_rsem_tx_indices, :][:, day0_mask].sum(axis=1) > 0.0).sum()
            )
        else:
            token_counts = known_counts.astype(np.float64, copy=True)
            token_tpm = known_tpm.astype(np.float64, copy=True)
            day0_oov_observed = 0

        day0_pooled_counts = token_counts[day0_mask, :].sum(axis=0).astype(np.float64, copy=True)

        targets_masked = bool(is_conf)
        if targets_masked:
            token_counts[pos_mask, :] = np.nan
            token_tpm[pos_mask, :] = np.nan

        record = FiveDayGeneRecord(
            gene_id=gid,
            base_gene_id=base_gid,
            chrom=rec.chrom,
            strand=rec.strand,
            split=split,
            m2_split=rec.m2_split,
            is_encoder_train_excluded=is_excluded,
            isoform_ids=retained_tcons,
            mapped_enst_ids=mapped_ensts,
            mapping_match_modes=match_modes,
            has_unk=has_unk,
            token_names=token_names,
            token_counts=token_counts,
            token_tpm=token_tpm,
            day0_pooled_counts=day0_pooled_counts,
            day0_oov_observed_tx_count=day0_oov_observed,
            targets_masked=targets_masked,
        )
        records.append(record)

        n_exact_g = sum(1 for m in match_modes if m == "exact")
        n_base_g = sum(1 for m in match_modes if m == "base_id")
        exact_version_tx_matches += n_exact_g
        base_id_tx_matches += n_base_g

        rep_mode_str = "masked_confirmation"
        has_tok_and_feat = (gid in gse245324_tokenizations) and (gid in gse245324_features)
        if split == "development" and not has_tok_and_feat:
            raise KeyError(
                f"Development gene {gid!r} is missing from gse245324_tokenizations or gse245324_features."
            )

        if has_tok_and_feat:
            old_tok = gse245324_tokenizations[gid]
            old_feat = gse245324_features[gid]
            k_prime = len(keep_iso_indices)

            b_binary_new = np.asarray(old_tok.b_binary[keep_iso_indices, :], dtype=np.int64).copy()
            b_tilde_new = b_binary_new.astype(np.float64) - 0.5
            active_sites_new, active_pairs_new, p_tilde_new, design_rank_new = compute_active_sites_and_pairs(
                b_binary_new
            )
            b_tilde_active_new = (
                b_tilde_new[:, list(active_sites_new)].copy()
                if active_sites_new
                else np.zeros((k_prime, 0), dtype=np.float64)
            )
            m_g = len(old_tok.sites)
            has_multiway = any(ev.event_type == "multiway_internal" for ev in old_tok.nonbinary_events)
            unique_rows = len({tuple(row) for row in b_binary_new.tolist()})
            rep_mode_new: RepresentationMode = (
                "site_level"
                if (k_prime >= 2 and m_g >= 1 and len(active_sites_new) >= 1 and not has_multiway and unique_rows == k_prime)
                else "isoform_level"
            )
            rep_mode_str = rep_mode_new

            out_tokenizations[gid] = GeneTokenization(
                gene_id=old_tok.gene_id,
                chrom=old_tok.chrom,
                strand=old_tok.strand,
                isoform_ids=retained_tcons,
                sites=old_tok.sites,
                active_site_indices=active_sites_new,
                b_binary=b_binary_new,
                b_tilde=b_tilde_new,
                b_tilde_active=b_tilde_active_new,
                active_pairs=active_pairs_new,
                p_tilde=p_tilde_new,
                design_rank=design_rank_new,
                representation_mode=rep_mode_new,
                nonbinary_events=old_tok.nonbinary_events,
                intervening_exonic_nt=old_tok.intervening_exonic_nt,
            )

            t0a_raw_new = np.asarray(old_feat.tier0a_raw[keep_iso_indices, :], dtype=np.float64).copy()
            t0a_c_new = t0a_raw_new - t0a_raw_new.mean(axis=0, keepdims=True)
            t0a_c_new = t0a_c_new - t0a_c_new.mean(axis=0, keepdims=True)

            t0b_raw_new = np.asarray(old_feat.tier0b_iso_raw[keep_iso_indices, :], dtype=np.float64).copy()
            t0b_c_new = t0b_raw_new - t0b_raw_new.mean(axis=0, keepdims=True)
            t0b_c_new = t0b_c_new - t0b_c_new.mean(axis=0, keepdims=True)

            gene_context_new = compute_day0_gene_context(record)  # type: ignore[arg-type]
            out_features[gid] = GeneFeatureBundle(
                gene_id=old_feat.gene_id,
                tier0a_raw=t0a_raw_new,
                tier0a_centered=t0a_c_new,
                tier0b_iso_raw=t0b_raw_new,
                tier0b_iso_centered=t0b_c_new,
                gene_context=gene_context_new,
                site_windows=old_feat.site_windows,
                site_motif_delta=old_feat.site_motif_delta.copy(),
                site_motif_mean=old_feat.site_motif_mean.copy(),
            )

        if split == "development":
            n_dev_genes += 1
            if rep_mode_str == "site_level":
                n_site_level_dev += 1
            else:
                n_isoform_level_dev += 1
        else:
            n_conf_genes_masked += 1

        per_gene_rows.append(
            {
                "gene_id": gid,
                "base_gene_id": base_gid,
                "chrom": rec.chrom,
                "split": split,
                "status": "mapped",
                "n_gse245324_isoforms": len(rec.isoform_ids),
                "n_matched_fsm": len(matched_fsms),
                "n_retained_isoforms": len(retained),
                "has_unk": has_unk,
                "n_tokens": c_g,
                "n_exact_tx_matches": n_exact_g,
                "n_base_id_tx_matches": n_base_g,
                "representation_mode": rep_mode_str,
            }
        )

    audit = FiveDayMappingAudit(
        total_gse245324_usable_genes=len(gse245324_cohort.genes),
        n_mapped_usable_genes=len(records),
        n_dev_genes=n_dev_genes,
        n_conf_genes_masked=n_conf_genes_masked,
        n_site_level_dev=n_site_level_dev,
        n_isoform_level_dev=n_isoform_level_dev,
        exact_version_tx_matches=exact_version_tx_matches,
        base_id_tx_matches=base_id_tx_matches,
        excluded_no_fsm_genes=excluded_no_fsm_genes,
        excluded_duplicate_enst_genes=excluded_duplicate_enst_genes,
        excluded_missing_in_rsem_genes=excluded_missing_in_rsem_genes,
        excluded_low_count_genes=excluded_low_count_genes,
        excluded_single_token_genes=excluded_single_token_genes,
        dev_gene_counts_by_min_sample_count=dev_counts_by_thresh,
        per_gene_rows=tuple(per_gene_rows),
    )
    cohort = FiveDayCohort(
        genes=tuple(records),
        sample_ids=rsem_dataset.sample_ids,
        sample_times=sample_times.copy(),
        sample_replicates=rsem_dataset.sample_replicates,
        confirmation_targets_masked=True,
        audit=audit,
    )
    assert_fiveday_confirmation_masked(cohort)
    return cohort, out_tokenizations, out_features


def assert_fiveday_confirmation_masked(cohort: FiveDayCohort) -> None:
    """Raise `ValueError` if any confirmation gene is unmasked or holds finite `t > 0` counts/TPM (`M9-S1`)."""
    if not cohort.confirmation_targets_masked:
        raise ValueError("FiveDayCohort.confirmation_targets_masked must be True (Safeguard M9-S1).")

    times = np.asarray(cohort.sample_times, dtype=np.float64)
    day0_mask = np.isclose(times, 0.0)
    pos_mask = times > 0.0
    if not np.any(day0_mask) or not np.any(pos_mask):
        raise ValueError("FiveDayCohort.sample_times must contain both Day-0 (0.0) and positive (> 0.0) samples.")

    for rec in cohort.genes:
        must_be_conf = (
            rec.split == "confirmation"
            or rec.chrom in CONFIRMATION_CHROMS
            or rec.m2_split == "reporting"
        )
        if not must_be_conf:
            continue
        if rec.split != "confirmation":
            raise ValueError(
                f"Confirmation gene {rec.gene_id!r} (chrom={rec.chrom!r}, m2_split={rec.m2_split!r}) "
                f"has invalid split={rec.split!r} (Safeguard M9-S1)."
            )
        if not rec.targets_masked:
            raise ValueError(
                f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) has targets_masked=False (Safeguard M9-S1)."
            )
        cnt_d0 = np.asarray(rec.token_counts[day0_mask, :], dtype=np.float64)
        tpm_d0 = np.asarray(rec.token_tpm[day0_mask, :], dtype=np.float64)
        if not np.isfinite(cnt_d0).all() or (cnt_d0 < 0.0).any():
            raise ValueError(
                f"Confirmation gene {rec.gene_id!r} has non-finite or negative Day-0 token_counts."
            )
        if not np.isfinite(tpm_d0).all() or (tpm_d0 < 0.0).any():
            raise ValueError(
                f"Confirmation gene {rec.gene_id!r} has non-finite or negative Day-0 token_tpm."
            )
        cnt_pos = np.asarray(rec.token_counts[pos_mask, :], dtype=np.float64)
        tpm_pos = np.asarray(rec.token_tpm[pos_mask, :], dtype=np.float64)
        if not np.isnan(cnt_pos).all():
            raise ValueError(
                f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) contains non-NaN t > 0 token_counts (M9-S1)."
            )
        if not np.isnan(tpm_pos).all():
            raise ValueError(
                f"Confirmation gene {rec.gene_id!r} ({rec.chrom}) contains non-NaN t > 0 token_tpm (M9-S1)."
            )


# ---------------------------------------------------------------------------
# 3. Gene-Order-Invariant Held-Out PCA Projection (`M9-S3`, `M9-D3`)
# ---------------------------------------------------------------------------


def project_heldout_samples_onto_pca(
    pca_result: CellStatePCAResult,
    train_gene_counts: np.ndarray,
    heldout_gene_counts: np.ndarray,
    *,
    gene_ids: Sequence[str],
) -> np.ndarray:
    """Project held-out samples (e.g., `Day 2`) onto a frozen training-sample PCA basis (`Safeguard M9-S3`)."""
    gene_ids_list = [str(g) for g in gene_ids]
    n_genes = len(gene_ids_list)
    if n_genes == 0:
        raise ValueError("gene_ids must not be empty.")
    if len(set(gene_ids_list)) != n_genes:
        raise ValueError("gene_ids must not contain duplicates (M9-D3).")

    pca_gene_ids = tuple(pca_result.gene_ids)
    pca_gene_set = set(pca_gene_ids)
    input_gene_set = set(gene_ids_list)
    if input_gene_set != pca_gene_set:
        missing = sorted(pca_gene_set - input_gene_set)[:5]
        extra = sorted(input_gene_set - pca_gene_set)[:5]
        raise ValueError(
            f"gene_ids set does not match pca_result.gene_ids (missing={missing!r}, extra={extra!r}) (M9-D3)."
        )

    train_raw = np.asarray(train_gene_counts)
    heldout_raw = np.asarray(heldout_gene_counts)
    if train_raw.dtype == np.bool_ or heldout_raw.dtype == np.bool_:
        raise ValueError("train_gene_counts and heldout_gene_counts must be numeric arrays, not bool.")
    train_arr = np.asarray(train_raw, dtype=np.float64)
    heldout_arr = np.asarray(heldout_raw, dtype=np.float64)

    if train_arr.ndim != 2 or train_arr.shape[0] != n_genes:
        raise ValueError(
            f"train_gene_counts must have shape ({n_genes}, S_train), got {train_arr.shape}."
        )
    if heldout_arr.ndim != 2 or heldout_arr.shape[0] != n_genes or heldout_arr.shape[1] < 1:
        raise ValueError(
            f"heldout_gene_counts must have shape ({n_genes}, S_heldout >= 1), got {heldout_arr.shape}."
        )
    if train_arr.shape[1] != len(pca_result.sample_times):
        raise ValueError(
            f"train_gene_counts columns ({train_arr.shape[1]}) must match len(pca_result.sample_times) "
            f"({len(pca_result.sample_times)})."
        )

    if not np.isfinite(train_arr).all() or (train_arr < 0.0).any():
        raise ValueError("train_gene_counts must contain only finite non-negative values.")
    if not np.isfinite(heldout_arr).all() or (heldout_arr < 0.0).any():
        raise ValueError("heldout_gene_counts must contain only finite non-negative values.")

    # Safeguard M9-D3: explicitly align both matrices onto pca_result.gene_ids exact ordering.
    idx_map = {gid: i for i, gid in enumerate(gene_ids_list)}
    reorder = [idx_map[gid] for gid in pca_gene_ids]
    train_aligned = train_arr[reorder, :]
    heldout_aligned = heldout_arr[reorder, :]

    train_lib = train_aligned.sum(axis=0)
    heldout_lib = heldout_aligned.sum(axis=0)
    if not np.isfinite(train_lib).all() or (train_lib <= 0.0).any():
        raise ValueError(
            "Every training sample column must have strictly positive library size (R16 zero-denominator guard)."
        )
    if not np.isfinite(heldout_lib).all() or (heldout_lib <= 0.0).any():
        raise ValueError(
            "Every held-out sample column must have strictly positive library size (R16 zero-denominator guard)."
        )

    pca_times = np.asarray(pca_result.sample_times, dtype=np.float64)
    day0_mask = np.isclose(pca_times, 0.0)
    if not np.any(day0_mask):
        raise ValueError("pca_result.sample_times must contain at least one Day-0 (0.0) sample (M9-D3).")

    span_scale = float(pca_result.span_scale)
    if not math.isfinite(span_scale) or span_scale <= 0.0:
        raise ValueError(f"pca_result.span_scale must be finite and positive, got {span_scale!r}.")

    components = np.asarray(pca_result.components, dtype=np.float64)
    if components.shape != (2, n_genes) or not np.isfinite(components).all():
        raise ValueError(
            f"pca_result.components must be finite with shape (2, {n_genes}), got {components.shape}."
        )

    train_cpm = (1e6 * train_aligned / train_lib[np.newaxis, :]).T  # (S_train, G)
    train_log = np.log2(1.0 + train_cpm)
    mean_train_log = train_log.mean(axis=0, keepdims=True)
    train_centered = train_log - mean_train_log

    heldout_cpm = (1e6 * heldout_aligned / heldout_lib[np.newaxis, :]).T  # (S_heldout, G)
    heldout_log = np.log2(1.0 + heldout_cpm)
    heldout_centered = heldout_log - mean_train_log

    train_scores = train_centered @ components.T  # (S_train, 2)
    u0_mean = train_scores[day0_mask].mean(axis=0)  # (2,)
    heldout_scores = heldout_centered @ components.T  # (S_heldout, 2)
    c_heldout = (heldout_scores - u0_mean[np.newaxis, :]) / span_scale
    return c_heldout.astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 4. Unconstrained Multi-Horizon Baseline (`SeqDirectFourDay`, `M9-D1`)
# ---------------------------------------------------------------------------


@dataclass
class _PackedMultiDayBatch:
    """Pre-packed `torch.float64` tensors for vectorized multi-day direct regression."""

    n_genes: int
    c_max: int
    day0_pad: torch.Tensor
    n0_totals: torch.Tensor
    tok_mask: torch.Tensor
    has_unk_rows: torch.Tensor
    has_unk_cols: torch.Tensor
    target_pad: torch.Tensor
    target_row_totals: torch.Tensor
    total_target_reads: float
    t0a_flat: torch.Tensor
    t0b_iso_flat: torch.Tensor
    iso_gene_idx: torch.Tensor
    iso_col_idx: torch.Tensor
    iso_counts_inv: torch.Tensor
    ctx_std_mat: torch.Tensor
    site_raw_0: torch.Tensor
    site_raw_1: torch.Tensor
    edge_iso_idx: torch.Tensor
    edge_site_idx: torch.Tensor
    edge_b_val: torch.Tensor
    target_time_index: torch.Tensor


class SeqDirectFourDay(nn.Module):
    """Unconstrained multi-horizon direct regression baseline (`B2-4day` & `B2-3day` Day-2 interpolation)."""

    def __init__(
        self,
        target_times: Sequence[float],
        *,
        variant: FiveDayDirectVariant = "tier0b_lean",
        tier0a_dim: int = 14,
        tier0b_iso_dim: int = D_ISO0B,
        gene_context_dim: int = 4,
        embed_dim: int = 16,
        hidden_dim: int = 24,
        lean_site_weight_decay: float = 1e-1,
    ) -> None:
        super().__init__()
        raw_t = np.asarray(target_times)
        if raw_t.dtype == np.bool_ or raw_t.ndim != 1 or raw_t.size == 0:
            raise ValueError(f"target_times must be a non-empty 1D float sequence, got shape {raw_t.shape}.")
        t_arr = np.asarray(raw_t, dtype=np.float64)
        if not np.isfinite(t_arr).all() or bool((t_arr <= 0.0).any()):
            raise ValueError("target_times must contain only finite strictly positive values.")
        if t_arr.size >= 2 and bool((np.diff(t_arr) <= 0.0).any()):
            raise ValueError("target_times must be strictly increasing.")

        if variant not in _VALID_DIRECT_VARIANTS:
            raise ValueError(
                f"Unsupported variant {variant!r}; expected one of {sorted(_VALID_DIRECT_VARIANTS)}."
            )

        self.target_times: tuple[float, ...] = tuple(float(x) for x in t_arr)
        self.n_horizons: int = len(self.target_times)
        self.variant: FiveDayDirectVariant = variant
        self.tier0a_dim = _validate_positive_int("tier0a_dim", tier0a_dim)
        self.tier0b_iso_dim = _validate_positive_int("tier0b_iso_dim", tier0b_iso_dim)
        self.gene_context_dim = _validate_positive_int("gene_context_dim", gene_context_dim)
        self.embed_dim = _validate_positive_int("embed_dim", embed_dim)
        self.hidden_dim = _validate_positive_int("hidden_dim", hidden_dim)
        self.lean_site_weight_decay = _validate_nonnegative_float("lean_site_weight_decay", lean_site_weight_decay)
        self._uses_tier0b_iso: bool = self.variant in {"tier0b_lean", "full"}

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            self.anchor = ShrunkPersistenceBaseline(use_feature_prior=True, iso_feature_dim=self.tier0a_dim)
            self.register_buffer("_ctx_mean", torch.zeros((self.gene_context_dim,), dtype=torch.float64))
            self.register_buffer("_ctx_std", torch.ones((self.gene_context_dim,), dtype=torch.float64))
            self.register_buffer("_motif_delta_rms", torch.ones((D_MOTIF,), dtype=torch.float64))

            self.unk_head = nn.Sequential(
                nn.Linear(self.gene_context_dim, self.hidden_dim, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float64),
            )
            self._zero_last_linear(self.unk_head)

            iso_in_dim = self.tier0a_dim + 1 + (self.tier0b_iso_dim if self._uses_tier0b_iso else 0)
            self.iso_head = nn.Sequential(
                nn.Linear(iso_in_dim, self.hidden_dim, dtype=torch.float64),
                nn.Tanh(),
                nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float64),
            )
            self._zero_last_linear(self.iso_head)

            if self.variant == "full":
                self.motif_encoder: MotifScannerEncoder | None = MotifScannerEncoder(
                    embed_dim=self.embed_dim,
                    hidden_dim=self.hidden_dim,
                )
                self.site_readout: nn.Sequential | None = nn.Sequential(
                    nn.Linear(2 * self.embed_dim, self.hidden_dim, dtype=torch.float64),
                    nn.Tanh(),
                    nn.Linear(self.hidden_dim, self.n_horizons, dtype=torch.float64),
                )
                self._zero_last_linear(self.site_readout)
                self.lean_site_linear: nn.Linear | None = None
            elif self.variant == "tier0b_lean":
                self.motif_encoder = None
                self.site_readout = None
                self.lean_site_linear = nn.Linear(D_MOTIF, self.n_horizons, bias=False, dtype=torch.float64)
                nn.init.zeros_(self.lean_site_linear.weight)
            else:
                self.motif_encoder = None
                self.site_readout = None
                self.lean_site_linear = None

    @staticmethod
    def _zero_last_linear(seq: nn.Sequential) -> None:
        last = seq[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def _device(self) -> torch.device:
        return next(self.parameters()).device

    def _site_antisymmetric_readout(
        self,
        delta_e: torch.Tensor,
        mean_e: torch.Tensor,
    ) -> torch.Tensor:
        assert self.site_readout is not None
        h_pos = self.site_readout(torch.cat([delta_e, mean_e], dim=-1))
        h_neg = self.site_readout(torch.cat([-delta_e, mean_e], dim=-1))
        return 0.5 * (h_pos - h_neg)

    def _forward_gene_logits(
        self,
        record: FiveDayGeneRecord,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(eta0 (C_g,), logits_h (H, C_g))` in `torch.float64`."""
        device = self._device()
        k_g = len(record.isoform_ids)
        if features.tier0a_centered.shape != (k_g, self.tier0a_dim):
            raise ValueError(
                f"Expected tier0a_centered shape {(k_g, self.tier0a_dim)}, got {features.tier0a_centered.shape}."
            )
        if features.gene_context.shape != (self.gene_context_dim,):
            raise ValueError(
                f"Expected gene_context shape {(self.gene_context_dim,)}, got {features.gene_context.shape}."
            )
        if self._uses_tier0b_iso and features.tier0b_iso_centered.shape != (k_g, self.tier0b_iso_dim):
            raise ValueError(
                f"Expected tier0b_iso_centered shape {(k_g, self.tier0b_iso_dim)}, "
                f"got {features.tier0b_iso_centered.shape}."
            )

        pi0_shrunk = self.anchor.shrunk_day0_probs_tensor(record, features).to(dtype=torch.float64, device=device)  # type: ignore[arg-type]
        eta0 = torch.log(torch.clamp(pi0_shrunk, min=1e-300))  # (C_g,)
        eta0_known = eta0[:k_g]
        eta0_known_c = eta0_known - eta0_known.mean()

        ctx = torch.as_tensor(features.gene_context, dtype=torch.float64, device=device)
        ctx_std = (ctx - self._ctx_mean) / self._ctx_std
        unk_delta = self.unk_head(ctx_std)  # (H,)

        t0a = torch.as_tensor(features.tier0a_centered, dtype=torch.float64, device=device)
        iso_parts = [t0a, eta0_known_c.unsqueeze(1)]
        if self._uses_tier0b_iso:
            t0b = torch.as_tensor(features.tier0b_iso_centered, dtype=torch.float64, device=device)
            iso_parts.insert(1, t0b)
        raw_iso = self.iso_head(torch.cat(iso_parts, dim=1))  # (K_g, H)
        known_delta = raw_iso - raw_iso.mean(dim=0, keepdim=True)

        if (
            tokenization.representation_mode == "site_level"
            and len(tokenization.active_site_indices) > 0
            and (self.motif_encoder is not None or self.lean_site_linear is not None)
        ):
            active_wins = [features.site_windows[m] for m in tokenization.active_site_indices]
            if self.motif_encoder is not None:
                c0_b, c1_b = collate_site_windows(active_wins, device=device)
                delta_e, mean_e = self.motif_encoder(c0_b, c1_b)
                g_site = self._site_antisymmetric_readout(delta_e, mean_e)  # (M_act, H)
            else:
                assert self.lean_site_linear is not None
                raw0, raw1 = _extract_site_windows_raw_pair(active_wins, device=device)
                delta_r_tilde = (raw1 - raw0) / self._motif_delta_rms.unsqueeze(0)
                g_site = self.lean_site_linear(delta_r_tilde)  # (M_act, H)
            b_act = torch.as_tensor(tokenization.b_tilde_active, dtype=torch.float64, device=device)
            raw_site = b_act @ g_site  # (K_g, H)
            known_delta = known_delta + (raw_site - raw_site.mean(dim=0, keepdim=True))

        if record.has_unk:
            delta_all = torch.cat([known_delta, unk_delta.unsqueeze(0)], dim=0)  # (C_g, H)
        else:
            delta_all = known_delta  # (C_g, H)

        logits_h = eta0.unsqueeze(0) + delta_all.T  # (H, C_g)
        return eta0, logits_h

    def _precompute_site_raw(
        self,
        records: Sequence[FiveDayGeneRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
    ) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        if self.motif_encoder is None and self.lean_site_linear is None:
            return out

        all_wins: list[SitePairWindows] = []
        slices: list[tuple[str, int, int]] = []
        offset = 0
        for rec in records:
            tok = tokenizations[rec.gene_id]
            if tok.representation_mode != "site_level" or not tok.active_site_indices:
                continue
            feat = features[rec.gene_id]
            m_act = len(tok.active_site_indices)
            for m in tok.active_site_indices:
                all_wins.append(feat.site_windows[m])
            slices.append((rec.gene_id, offset, offset + m_act))
            offset += m_act

        if all_wins:
            if self.motif_encoder is not None:
                c0_b, c1_b = collate_site_windows(all_wins, device="cpu")
                with torch.no_grad():
                    raw0 = self.motif_encoder.extract_raw_features(c0_b)
                    raw1 = self.motif_encoder.extract_raw_features(c1_b)
            else:
                raw0, raw1 = _extract_site_windows_raw_pair(all_wins, device="cpu")
            for gid, s0, s1 in slices:
                out[gid] = (raw0[s0:s1], raw1[s0:s1])
        return out

    def _update_motif_delta_rms(
        self,
        pre_train_raw: Mapping[str, tuple[torch.Tensor, torch.Tensor]],
    ) -> None:
        if self.variant != "tier0b_lean":
            return
        deltas = [raw1 - raw0 for raw0, raw1 in pre_train_raw.values() if raw0.shape[0] > 0]
        if not deltas:
            self._motif_delta_rms.fill_(1.0)
            return
        all_delta = torch.cat(deltas, dim=0).to(dtype=torch.float64, device=self._motif_delta_rms.device)
        rms = torch.sqrt(torch.mean(all_delta * all_delta, dim=0))
        self._motif_delta_rms.copy_(torch.clamp(rms, min=1e-6))

    def _pack_records(
        self,
        records: Sequence[FiveDayGeneRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        *,
        target_mask: np.ndarray,
        target_time_index: np.ndarray,
        precomputed_site_raw: Mapping[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> _PackedMultiDayBatch:
        n_genes = len(records)
        c_max = max(len(rec.token_names) for rec in records)
        n_target_samples = int(np.sum(target_mask))

        day0_pad = torch.zeros((n_genes, c_max), dtype=torch.float64)
        tok_mask = torch.zeros((n_genes, c_max), dtype=torch.bool)
        has_unk_arr = torch.zeros((n_genes,), dtype=torch.bool)
        unk_col_idx = torch.full((n_genes,), -1, dtype=torch.long)
        target_pad = torch.zeros((n_genes, n_target_samples, c_max), dtype=torch.float64)

        t0a_chunks: list[torch.Tensor] = []
        t0b_chunks: list[torch.Tensor] = []
        iso_gene_chunks: list[torch.Tensor] = []
        iso_col_chunks: list[torch.Tensor] = []
        iso_counts_inv = torch.zeros((n_genes, 1), dtype=torch.float64)
        ctx_std_mat = torch.zeros((n_genes, self.gene_context_dim), dtype=torch.float64)

        pre_raw0_chunks: list[torch.Tensor] = []
        pre_raw1_chunks: list[torch.Tensor] = []
        edge_iso_chunks: list[torch.Tensor] = []
        edge_site_chunks: list[torch.Tensor] = []
        edge_b_chunks: list[torch.Tensor] = []
        iso_offset = 0
        site_offset = 0

        for b_idx, rec in enumerate(records):
            k_g = len(rec.isoform_ids)
            c_g = len(rec.token_names)
            feat = features[rec.gene_id]
            tok = tokenizations[rec.gene_id]

            day0_pad[b_idx, :c_g] = torch.from_numpy(rec.day0_pooled_counts.astype(np.float64, copy=False))
            tok_mask[b_idx, :c_g] = True
            if rec.has_unk:
                has_unk_arr[b_idx] = True
                unk_col_idx[b_idx] = k_g
            target_pad[b_idx, :, :c_g] = torch.from_numpy(
                rec.token_counts[target_mask, :].astype(np.float64, copy=False)
            )

            t0a_chunks.append(torch.from_numpy(feat.tier0a_centered.astype(np.float64, copy=False)))
            t0b_chunks.append(torch.from_numpy(feat.tier0b_iso_centered.astype(np.float64, copy=False)))
            iso_gene_chunks.append(torch.full((k_g,), b_idx, dtype=torch.long))
            iso_col_chunks.append(torch.arange(k_g, dtype=torch.long))
            iso_counts_inv[b_idx, 0] = 1.0 / float(k_g)

            ctx = torch.from_numpy(feat.gene_context.astype(np.float64, copy=False))
            ctx_std_mat[b_idx] = (ctx - self._ctx_mean) / self._ctx_std

            if (
                (self.motif_encoder is not None or self.lean_site_linear is not None)
                and tok.representation_mode == "site_level"
                and len(tok.active_site_indices) > 0
            ):
                m_act = len(tok.active_site_indices)
                if precomputed_site_raw is not None and rec.gene_id in precomputed_site_raw:
                    r0, r1 = precomputed_site_raw[rec.gene_id]
                else:
                    wins = [feat.site_windows[m] for m in tok.active_site_indices]
                    if self.motif_encoder is not None:
                        c0_b, c1_b = collate_site_windows(wins, device="cpu")
                        with torch.no_grad():
                            r0 = self.motif_encoder.extract_raw_features(c0_b)
                            r1 = self.motif_encoder.extract_raw_features(c1_b)
                    else:
                        r0, r1 = _extract_site_windows_raw_pair(wins, device="cpu")
                pre_raw0_chunks.append(r0)
                pre_raw1_chunks.append(r1)

                b_act = torch.from_numpy(tok.b_tilde_active.astype(np.float64, copy=False))
                k_grid = torch.arange(iso_offset, iso_offset + k_g, dtype=torch.long).unsqueeze(1).expand(k_g, m_act)
                s_grid = torch.arange(site_offset, site_offset + m_act, dtype=torch.long).unsqueeze(0).expand(k_g, m_act)
                edge_iso_chunks.append(k_grid.reshape(-1))
                edge_site_chunks.append(s_grid.reshape(-1))
                edge_b_chunks.append(b_act.reshape(-1))
                site_offset += m_act

            iso_offset += k_g

        n0_totals = day0_pad.sum(dim=1, keepdim=True)
        has_unk_rows = torch.nonzero(has_unk_arr, as_tuple=False).squeeze(1)
        has_unk_cols = unk_col_idx[has_unk_rows]
        target_row_totals = target_pad.sum(dim=2)
        total_target_reads = float(target_row_totals.sum().item())

        if pre_raw0_chunks:
            site_raw_0 = torch.cat(pre_raw0_chunks, dim=0)
            site_raw_1 = torch.cat(pre_raw1_chunks, dim=0)
            edge_iso_idx = torch.cat(edge_iso_chunks, dim=0)
            edge_site_idx = torch.cat(edge_site_chunks, dim=0)
            edge_b_val = torch.cat(edge_b_chunks, dim=0)
        else:
            site_raw_0 = torch.zeros((0, D_MOTIF), dtype=torch.float64)
            site_raw_1 = torch.zeros((0, D_MOTIF), dtype=torch.float64)
            edge_iso_idx = torch.zeros((0,), dtype=torch.long)
            edge_site_idx = torch.zeros((0,), dtype=torch.long)
            edge_b_val = torch.zeros((0,), dtype=torch.float64)

        return _PackedMultiDayBatch(
            n_genes=n_genes,
            c_max=c_max,
            day0_pad=day0_pad,
            n0_totals=n0_totals,
            tok_mask=tok_mask,
            has_unk_rows=has_unk_rows,
            has_unk_cols=has_unk_cols,
            target_pad=target_pad,
            target_row_totals=target_row_totals,
            total_target_reads=total_target_reads,
            t0a_flat=torch.cat(t0a_chunks, dim=0),
            t0b_iso_flat=torch.cat(t0b_chunks, dim=0),
            iso_gene_idx=torch.cat(iso_gene_chunks, dim=0),
            iso_col_idx=torch.cat(iso_col_chunks, dim=0),
            iso_counts_inv=iso_counts_inv,
            ctx_std_mat=ctx_std_mat,
            site_raw_0=site_raw_0,
            site_raw_1=site_raw_1,
            edge_iso_idx=edge_iso_idx,
            edge_site_idx=edge_site_idx,
            edge_b_val=edge_b_val,
            target_time_index=torch.as_tensor(target_time_index, dtype=torch.long),
        )

    def _batched_nll_loss(self, packed: _PackedMultiDayBatch, phi_dm: float) -> torch.Tensor:
        device = self._device()
        b_size = packed.n_genes
        k_sum = packed.t0a_flat.shape[0]
        h_dim = self.n_horizons
        n_target_samples = int(packed.target_time_index.shape[0])

        assert self.anchor.iso_prior_linear is not None and self.anchor.unk_prior_linear is not None
        prior_logits = torch.full((b_size, packed.c_max), -torch.inf, dtype=torch.float64, device=device)
        a_known = self.anchor.iso_prior_linear(packed.t0a_flat).squeeze(-1)
        prior_logits[packed.iso_gene_idx, packed.iso_col_idx] = a_known
        if packed.has_unk_rows.numel() > 0:
            a_unk = self.anchor.unk_prior_linear(packed.ctx_std_mat[packed.has_unk_rows]).squeeze(-1)
            prior_logits[packed.has_unk_rows, packed.has_unk_cols] = a_unk
        p0_pad = torch.softmax(prior_logits, dim=1)

        kappa0 = self.anchor.kappa_0_tensor
        pi0_pad = (packed.day0_pad + kappa0 * p0_pad) / (packed.n0_totals + kappa0)
        eta0_pad = torch.where(packed.tok_mask, torch.log(torch.clamp(pi0_pad, min=1e-300)), -torch.inf)
        eta0_known = eta0_pad[packed.iso_gene_idx, packed.iso_col_idx]

        eta0_means = torch.zeros((b_size,), dtype=torch.float64, device=device)
        eta0_means.index_add_(0, packed.iso_gene_idx, eta0_known)
        eta0_means = eta0_means * packed.iso_counts_inv.squeeze(1)
        eta0_known_c = eta0_known - eta0_means[packed.iso_gene_idx]

        unk_delta = self.unk_head(packed.ctx_std_mat)  # (B, H)

        iso_parts = [packed.t0a_flat, eta0_known_c.unsqueeze(1)]
        if self._uses_tier0b_iso:
            iso_parts.insert(1, packed.t0b_iso_flat)
        raw_iso = self.iso_head(torch.cat(iso_parts, dim=1))  # (K_sum, H)
        iso_means = torch.zeros((b_size, h_dim), dtype=torch.float64, device=device)
        iso_means.index_add_(0, packed.iso_gene_idx, raw_iso)
        iso_means = iso_means * packed.iso_counts_inv
        known_delta = raw_iso - iso_means[packed.iso_gene_idx]

        if packed.site_raw_0.shape[0] > 0:
            if self.motif_encoder is not None:
                e0 = self.motif_encoder.net(packed.site_raw_0)
                e1 = self.motif_encoder.net(packed.site_raw_1)
                de = e1 - e0
                me = 0.5 * (e1 + e0)
                g_site = self._site_antisymmetric_readout(de, me)  # (M_sum, H)
            else:
                assert self.lean_site_linear is not None
                delta_r_tilde = (packed.site_raw_1 - packed.site_raw_0) / self._motif_delta_rms.unsqueeze(0)
                g_site = self.lean_site_linear(delta_r_tilde)  # (M_sum, H)

            edge_contrib = packed.edge_b_val.unsqueeze(1) * g_site[packed.edge_site_idx]
            raw_site = torch.zeros((k_sum, h_dim), dtype=torch.float64, device=device)
            raw_site.index_add_(0, packed.edge_iso_idx, edge_contrib)

            site_means = torch.zeros((b_size, h_dim), dtype=torch.float64, device=device)
            site_means.index_add_(0, packed.iso_gene_idx, raw_site)
            site_means = site_means * packed.iso_counts_inv
            known_delta = known_delta + (raw_site - site_means[packed.iso_gene_idx])

        delta_pad = torch.zeros((b_size, h_dim, packed.c_max), dtype=torch.float64, device=device)
        delta_pad[packed.iso_gene_idx, :, packed.iso_col_idx] = known_delta
        if packed.has_unk_rows.numel() > 0:
            delta_pad[packed.has_unk_rows, :, packed.has_unk_cols] = unk_delta[packed.has_unk_rows]

        logits_pad = eta0_pad.unsqueeze(1) + delta_pad  # (B, H, C_max)
        pi_h = torch.softmax(logits_pad, dim=2)  # (B, H, C_max)

        pi_reps = pi_h[:, packed.target_time_index.to(device=device), :]  # (B, S_targ, C_max)
        safe_mask = packed.tok_mask.unsqueeze(1).expand(b_size, n_target_samples, packed.c_max)
        pi_safe = torch.where(safe_mask, pi_reps, 1.0)
        alpha = phi_dm * pi_safe
        phi_t = torch.tensor(phi_dm, dtype=torch.float64, device=device)
        lgamma_phi = torch.lgamma(phi_t)
        dm_ll = (
            (lgamma_phi - torch.lgamma(packed.target_row_totals + phi_t)).sum()
            + (torch.lgamma(packed.target_pad + alpha) - torch.lgamma(alpha)).sum()
        )
        return -dm_ll / packed.total_target_reads

    def fit_fold(
        self,
        train_records: Sequence[FiveDayGeneRecord],
        val_records: Sequence[FiveDayGeneRecord],
        tokenizations: Mapping[str, GeneTokenization],
        features: Mapping[str, GeneFeatureBundle],
        *,
        sample_times: Sequence[float] | np.ndarray,
        dm_concentration: float,
        cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
    ) -> dict[str, object]:
        """Train unconstrained multi-horizon direct baseline using `M9-D1` multi-day anchor."""
        if not train_records:
            raise ValueError("train_records must not be empty.")
        phi_dm = _validate_positive_float("dm_concentration", dm_concentration)

        raw_st = np.asarray(sample_times)
        if raw_st.dtype == np.bool_ or raw_st.ndim != 1 or raw_st.size < 2:
            raise ValueError(f"sample_times must be a 1D sequence of length >= 2, got {raw_st.shape}.")
        times_arr = np.asarray(raw_st, dtype=np.float64)
        if not np.isfinite(times_arr).all() or bool((times_arr < 0.0).any()):
            raise ValueError("sample_times must contain only finite non-negative values.")
        if not np.any(np.isclose(times_arr, 0.0)):
            raise ValueError("sample_times must contain at least one Day-0 (0.0) sample.")
        target_mask = times_arr > 0.0
        if not np.any(target_mask):
            raise ValueError("sample_times must contain at least one positive sample time.")

        target_times_samples = times_arr[target_mask]
        unique_pos_times = np.unique(target_times_samples)
        expected_t = np.asarray(self.target_times, dtype=np.float64)
        if unique_pos_times.shape != expected_t.shape or not np.allclose(
            unique_pos_times, expected_t, rtol=0.0, atol=1e-12
        ):
            raise ValueError(
                f"Unique positive sample_times {unique_pos_times.tolist()} do not match "
                f"SeqDirectFourDay.target_times {list(self.target_times)}."
            )
        target_time_index = np.searchsorted(unique_pos_times, target_times_samples).astype(np.int64, copy=False)

        all_records = list(train_records) + list(val_records)
        n_samples = int(times_arr.shape[0])
        for rec in all_records:
            if rec.split == "confirmation" or rec.targets_masked or rec.is_encoder_train_excluded:
                raise ValueError(
                    f"Gene {rec.gene_id!r} is excluded or masked and cannot enter SeqDirectFourDay.fit_fold."
                )
            tc = np.asarray(rec.token_counts, dtype=np.float64)
            if tc.ndim != 2 or tc.shape[0] != n_samples:
                raise ValueError(
                    f"Gene {rec.gene_id!r} token_counts shape {tc.shape} does not match len(sample_times)={n_samples}."
                )
            targ_slice = tc[target_mask, :]
            if np.isnan(targ_slice).any() or not np.isfinite(targ_slice).all() or (targ_slice < 0.0).any():
                raise ValueError(f"Gene {rec.gene_id!r} contains NaN, non-finite, or negative target counts.")

        # Safeguard M9-D1: fit ShrunkPersistenceBaseline strictly via multi-day helper (never baselines.py [3:9]).
        fit_shrunk_persistence_multiday(
            self.anchor,
            train_records,
            features,
            sample_times=times_arr,
            dm_concentration=phi_dm,
            cfg=cfg,
        )
        self._ctx_mean.copy_(self.anchor._ctx_mean)
        self._ctx_std.copy_(self.anchor._ctx_std)

        # Reset output heads to zero for exact epoch-0 equivalence with B1.
        self._zero_last_linear(self.unk_head)
        self._zero_last_linear(self.iso_head)
        if self.site_readout is not None:
            self._zero_last_linear(self.site_readout)
        if self.lean_site_linear is not None:
            nn.init.zeros_(self.lean_site_linear.weight)

        pre_train_raw = self._precompute_site_raw(train_records, tokenizations, features)
        self._update_motif_delta_rms(pre_train_raw)
        pre_val_raw = self._precompute_site_raw(val_records, tokenizations, features) if val_records else {}

        packed_train = self._pack_records(
            train_records,
            tokenizations,
            features,
            target_mask=target_mask,
            target_time_index=target_time_index,
            precomputed_site_raw=pre_train_raw,
        )
        if packed_train.total_target_reads <= 0.0:
            raise ValueError("train_records has zero total positive-time target reads.")
        packed_val = (
            self._pack_records(
                val_records,
                tokenizations,
                features,
                target_mask=target_mask,
                target_time_index=target_time_index,
                precomputed_site_raw=pre_val_raw,
            )
            if val_records
            else None
        )
        if packed_val is not None and packed_val.total_target_reads <= 0.0:
            raise ValueError("val_records has zero total positive-time target reads.")

        use_minibatch = packed_train.n_genes > cfg.batch_genes

        def eval_nll(packed_data: _PackedMultiDayBatch) -> float:
            with torch.no_grad():
                return float(self._batched_nll_loss(packed_data, phi_dm).item())

        eval_target = packed_val if packed_val is not None else packed_train
        best_val_nll = eval_nll(eval_target)
        best_epoch = 0
        best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
        epochs_no_improve = 0

        lean_site_params: list[nn.Parameter] = []
        weight_params: list[nn.Parameter] = []
        bias_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if name == "lean_site_linear.weight":
                lean_site_params.append(param)
            elif name == "anchor.raw_kappa" or name.endswith(".bias"):
                bias_params.append(param)
            else:
                weight_params.append(param)

        param_groups: list[dict[str, object]] = []
        if lean_site_params:
            param_groups.append({"params": lean_site_params, "weight_decay": self.lean_site_weight_decay})
        if weight_params:
            param_groups.append({"params": weight_params, "weight_decay": cfg.weight_decay})
        if bias_params:
            param_groups.append({"params": bias_params, "weight_decay": 0.0})

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            optimizer = torch.optim.AdamW(param_groups, lr=cfg.lr)

            if use_minibatch:
                rng = np.random.default_rng(cfg.seed)
                n_tr = len(train_records)
                n_schedules = 4
                mini_schedules: list[list[_PackedMultiDayBatch]] = []
                for _ in range(n_schedules):
                    perm = rng.permutation(n_tr)
                    epoch_batches: list[_PackedMultiDayBatch] = []
                    for start in range(0, n_tr, cfg.batch_genes):
                        batch_idx = perm[start : start + cfg.batch_genes]
                        batch_recs = [train_records[int(i)] for i in batch_idx]
                        epoch_batches.append(
                            self._pack_records(
                                batch_recs,
                                tokenizations,
                                features,
                                target_mask=target_mask,
                                target_time_index=target_time_index,
                                precomputed_site_raw=pre_train_raw,
                            )
                        )
                    mini_schedules.append(epoch_batches)

            for epoch in range(1, cfg.max_epochs + 1):
                if not use_minibatch:
                    optimizer.zero_grad(set_to_none=True)
                    loss = self._batched_nll_loss(packed_train, phi_dm)
                    loss.backward()
                    optimizer.step()
                else:
                    for packed_b in mini_schedules[(epoch - 1) % n_schedules]:
                        optimizer.zero_grad(set_to_none=True)
                        loss = self._batched_nll_loss(packed_b, phi_dm)
                        loss.backward()
                        optimizer.step()

                val_nll = eval_nll(eval_target)
                if math.isfinite(val_nll) and val_nll < best_val_nll - 1e-12:
                    best_val_nll = val_nll
                    best_epoch = epoch
                    best_state = {k: v.detach().clone() for k, v in self.state_dict().items()}
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                    if epochs_no_improve >= cfg.patience:
                        break

        self.load_state_dict(best_state)
        final_train_nll = eval_nll(packed_train)
        return {
            "best_epoch": int(best_epoch),
            "best_val_nll": float(best_val_nll),
            "train_nll": float(final_train_nll),
            "kappa_0": float(self.anchor.kappa_0_value),
            "dm_concentration": float(phi_dm),
            "variant": self.variant,
            "target_times": list(self.target_times),
        }

    def predict_gene_times(
        self,
        record: FiveDayGeneRecord,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
    ) -> np.ndarray:
        """Predict `(H, C_g)` simplex shares matching `self.target_times`."""
        with torch.no_grad():
            _, logits_h = self._forward_gene_logits(record, tokenization, features)
            pi_h = torch.softmax(logits_h, dim=-1).cpu().numpy().astype(np.float64, copy=True)
            pi_h /= pi_h.sum(axis=-1, keepdims=True)
        return pi_h

    def predict_interpolated_time(
        self,
        record: FiveDayGeneRecord,
        tokenization: GeneTokenization,
        features: GeneFeatureBundle,
        query_time: float,
        *,
        interp_mode: Literal["linear", "spline"] = "linear",
    ) -> np.ndarray:
        """Predict `(C_g,)` simplex shares at `query_time` via linear or natural cubic spline logit interpolation."""
        if isinstance(query_time, bool):
            raise ValueError(f"query_time must be a finite float, got {query_time!r}.")
        qt = float(query_time)
        t_max = float(self.target_times[-1])
        if not math.isfinite(qt) or qt < 0.0 or qt > t_max:
            raise ValueError(f"query_time={qt!r} is outside valid range [0.0, {t_max}].")
        if interp_mode not in {"linear", "spline"}:
            raise ValueError(f"Unsupported interp_mode {interp_mode!r}; expected 'linear' or 'spline'.")

        with torch.no_grad():
            eta0_t, logits_h_t = self._forward_gene_logits(record, tokenization, features)
            eta0 = eta0_t.cpu().numpy().astype(np.float64, copy=False)
            logits_h = logits_h_t.cpu().numpy().astype(np.float64, copy=False)

        knot_t = np.array([0.0, *self.target_times], dtype=np.float64)
        knot_eta = np.vstack([eta0[np.newaxis, :], logits_h])  # (H + 1, C_g)

        for idx, tk in enumerate(knot_t):
            if abs(qt - float(tk)) <= 1e-12:
                pi_k = _softmax_np(knot_eta[idx])
                return (pi_k / pi_k.sum()).astype(np.float64, copy=False)

        if interp_mode == "linear":
            hi = int(np.searchsorted(knot_t, qt, side="right"))
            lo = hi - 1
            t_lo = float(knot_t[lo])
            t_hi = float(knot_t[hi])
            w = (qt - t_lo) / (t_hi - t_lo)
            eta_q = (1.0 - w) * knot_eta[lo] + w * knot_eta[hi]
        else:
            cs = interp.CubicSpline(knot_t, knot_eta, axis=0, bc_type="natural")
            eta_q = np.asarray(cs(qt), dtype=np.float64)

        pi_q = _softmax_np(eta_q)
        return (pi_q / pi_q.sum()).astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 5. Multi-Day Evaluation, Bootstrap, and Full `D035` Validation Pipeline
# ---------------------------------------------------------------------------


def _assign_fiveday_cv_folds(
    cohort: FiveDayCohort,
    *,
    n_folds: int = 5,
) -> dict[str, int]:
    """Deterministic greedy chromosome-balanced CV fold map (`0..n_folds-1` dev, `-1` confirmation)."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}.")
    chrom_counts: dict[str, int] = defaultdict(int)
    for rec in cohort.genes:
        if rec.split == "development":
            chrom_counts[rec.chrom] += 1
        elif rec.split != "confirmation":
            raise ValueError(f"Unknown cohort split {rec.split!r} for gene {rec.gene_id!r}.")
    if len(chrom_counts) < n_folds:
        raise ValueError(
            f"Need at least n_folds={n_folds} distinct development chromosomes, got {len(chrom_counts)}."
        )

    sorted_chroms = sorted(chrom_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    fold_loads = [0] * n_folds
    chrom_to_fold: dict[str, int] = {}
    for chrom, count in sorted_chroms:
        best_fold = min(range(n_folds), key=lambda f: fold_loads[f])
        chrom_to_fold[chrom] = best_fold
        fold_loads[best_fold] += count

    return {
        rec.gene_id: (-1 if rec.split == "confirmation" else chrom_to_fold[rec.chrom]) for rec in cohort.genes
    }


def _select_inner_val_split_fiveday(
    train_pool: Sequence[FiveDayGeneRecord],
) -> tuple[list[FiveDayGeneRecord], list[FiveDayGeneRecord]]:
    chrom_counts: dict[str, int] = defaultdict(int)
    for rec in train_pool:
        chrom_counts[rec.chrom] += 1
    if len(chrom_counts) < 2:
        return list(train_pool), []
    sorted_chroms = sorted(chrom_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    val_chrom = sorted_chroms[len(sorted_chroms) // 2][0]
    inner_train = [rec for rec in train_pool if rec.chrom != val_chrom]
    inner_val = [rec for rec in train_pool if rec.chrom == val_chrom]
    return inner_train, inner_val


def _estimate_dm_concentration_multiday(
    train_records: Sequence[FiveDayGeneRecord],
    sample_times: np.ndarray,
) -> float:
    """Estimate scalar `phi_DM > 0` across all replicate-bearing timepoints in `sample_times`."""
    unique_times = np.unique(sample_times)
    rep_groups = [np.where(np.isclose(sample_times, t))[0] for t in unique_times]
    rep_groups = [idx for idx in rep_groups if idx.size >= 2]
    if not rep_groups:
        raise ValueError("Need at least one timepoint with >= 2 replicates to estimate DM concentration.")

    rep_chunks: list[np.ndarray] = []
    day_prob_chunks: list[np.ndarray] = []
    row_totals_list: list[np.ndarray] = []

    for rec in train_records:
        if rec.targets_masked or rec.split == "confirmation":
            raise ValueError(f"Cannot estimate DM concentration on masked/confirmation record {rec.gene_id!r}.")
        for idxs in rep_groups:
            mat = np.asarray(rec.token_counts[idxs, :], dtype=np.float64)
            if not np.isfinite(mat).all() or (mat < 0.0).any():
                raise ValueError(f"Invalid replicate counts for {rec.gene_id!r} at indices {idxs.tolist()}.")
            row_sums = mat.sum(axis=1)
            day_sum = float(row_sums.sum())
            if day_sum <= 0.0:
                continue
            p_day = np.maximum(mat.sum(axis=0) / day_sum, 1e-6)
            p_day /= p_day.sum()
            rep_chunks.append(mat.ravel())
            day_prob_chunks.append(np.tile(p_day, int(idxs.size)))
            row_totals_list.append(row_sums)

    if not row_totals_list:
        raise ValueError("No valid replicate groups available to estimate DM concentration.")

    flat_counts = np.concatenate(rep_chunks)
    flat_probs = np.concatenate(day_prob_chunks)
    row_totals = np.concatenate(row_totals_list)
    n_rows = float(row_totals.shape[0])

    def neg_dm_ll(log_phi: float) -> float:
        phi = float(np.exp(log_phi))
        alpha = phi * flat_probs
        ll = (
            n_rows * sp.gammaln(phi)
            - float(np.sum(sp.gammaln(row_totals + phi)))
            + float(np.sum(sp.gammaln(flat_counts + alpha) - sp.gammaln(alpha)))
        )
        return -ll

    res = opt.minimize_scalar(neg_dm_ll, bounds=(0.0, float(np.log(1e4))), method="bounded")
    return float(np.clip(np.exp(float(res.x)), 1.0, 1e4))


def _slice_fiveday_record(rec: FiveDayGeneRecord, mask: np.ndarray) -> FiveDayGeneRecord:
    """Return a view-safe copy of `rec` restricted to sample columns selected by `mask` (`M9-S3`)."""
    return FiveDayGeneRecord(
        gene_id=rec.gene_id,
        base_gene_id=rec.base_gene_id,
        chrom=rec.chrom,
        strand=rec.strand,
        split=rec.split,
        m2_split=rec.m2_split,
        is_encoder_train_excluded=rec.is_encoder_train_excluded,
        isoform_ids=rec.isoform_ids,
        mapped_enst_ids=rec.mapped_enst_ids,
        mapping_match_modes=rec.mapping_match_modes,
        has_unk=rec.has_unk,
        token_names=rec.token_names,
        token_counts=rec.token_counts[mask, :].copy(),
        token_tpm=rec.token_tpm[mask, :].copy(),
        day0_pooled_counts=rec.day0_pooled_counts.copy(),
        day0_oov_observed_tx_count=rec.day0_oov_observed_tx_count,
        targets_masked=rec.targets_masked,
    )


def _mean_same_day_rep_tv(rows: np.ndarray) -> list[float]:
    shares: list[np.ndarray] = []
    for row in rows:
        tot = float(row.sum())
        if tot > 0.0:
            shares.append(row / tot)
    tvs: list[float] = []
    for i in range(len(shares)):
        for j in range(i + 1, len(shares)):
            tvs.append(0.5 * float(np.abs(shares[i] - shares[j]).sum()))
    return tvs


def _is_changing_at_time(
    rec: FiveDayGeneRecord,
    day0_mask: np.ndarray,
    target_mask: np.ndarray,
    *,
    tv_min: float,
    rep_mult: float,
) -> bool:
    day0_rows = np.asarray(rec.token_counts[day0_mask, :], dtype=np.float64)
    target_rows = np.asarray(rec.token_counts[target_mask, :], dtype=np.float64)
    day0_pooled = np.asarray(rec.day0_pooled_counts, dtype=np.float64)
    n0 = float(day0_pooled.sum())
    target_pooled = target_rows.sum(axis=0)
    nt = float(target_pooled.sum())
    if n0 <= 0.0 or nt <= 0.0:
        raise ValueError(f"Gene {rec.gene_id!r} must have positive Day-0 and target read totals (R16).")
    pi0 = day0_pooled / n0
    pit = target_pooled / nt
    tv_shift = 0.5 * float(np.abs(pit - pi0).sum())
    rep_tvs = _mean_same_day_rep_tv(day0_rows) + _mean_same_day_rep_tv(target_rows)
    mean_rep_tv = float(np.mean(rep_tvs)) if rep_tvs else 0.0
    return bool(tv_shift >= tv_min and tv_shift >= rep_mult * mean_rep_tv)


def _evaluate_multihorizon_predictions(
    records: Sequence[FiveDayGeneRecord],
    preds_by_gene: Mapping[str, np.ndarray],
    b0_by_gene: Mapping[str, np.ndarray],
    *,
    sample_times: np.ndarray,
    eval_times: Sequence[float],
    dm_concentration: float,
    cfg: BaselineFitConfig,
) -> dict[str, MultiHorizonMetrics]:
    """Compute `MultiHorizonMetrics` for each `t in eval_times` (and `'combined'` when `len(eval_times) > 1`)."""
    day0_mask = np.isclose(sample_times, 0.0)
    h_count = len(eval_times)
    per_h: list[dict[str, object]] = []

    for h_idx, t_val in enumerate(eval_times):
        t_mask = np.isclose(sample_times, float(t_val))
        mn_ll_list: list[float] = []
        ceil_ll_list: list[float] = []
        b0_ll_list: list[float] = []
        dm_ll_list: list[float] = []
        reads_list: list[float] = []
        ae_list: list[float] = []
        jsd_list: list[float] = []
        changing_list: list[bool] = []
        dir_correct = 0
        dir_total = 0
        boundary_hits = 0

        for rec in records:
            counts_t = np.asarray(rec.token_counts[t_mask, :], dtype=np.float64)
            pi_hat = np.asarray(preds_by_gene[rec.gene_id][h_idx], dtype=np.float64)
            pi_b0 = np.asarray(b0_by_gene[rec.gene_id][h_idx], dtype=np.float64)

            mn_sum, ceil_sum, n_reads = multinomial_loglik_and_ceiling(counts_t, pi_hat)
            b0_sum, _, _ = multinomial_loglik_and_ceiling(counts_t, pi_b0)
            if n_reads <= 0.0:
                raise ValueError(f"Gene {rec.gene_id!r} has zero reads at eval_time={t_val} (R16).")
            dm_sum = float(np.sum(dirichlet_multinomial_loglik(counts_t, pi_hat, dm_concentration)))

            mn_ll_list.append(mn_sum)
            ceil_ll_list.append(ceil_sum)
            b0_ll_list.append(b0_sum)
            dm_ll_list.append(dm_sum)
            reads_list.append(n_reads)

            pooled_t = counts_t.sum(axis=0)
            pi_obs = pooled_t / n_reads
            ae_list.append(float(np.mean(np.abs(pi_hat - pi_obs))))
            jsd_list.append(_jsd_nats(pi_obs, pi_hat))

            is_chg = _is_changing_at_time(
                rec,
                day0_mask,
                t_mask,
                tv_min=cfg.changing_tv_min,
                rep_mult=cfg.changing_rep_mult,
            )
            changing_list.append(is_chg)

            pi0 = np.asarray(rec.day0_pooled_counts, dtype=np.float64)
            pi0_tot = float(pi0.sum())
            if pi0_tot <= 0.0:
                raise ValueError(f"Gene {rec.gene_id!r} has zero Day-0 reads (R16).")
            pi0 = pi0 / pi0_tot
            obs_delta = pi_obs - pi0
            pred_delta = pi_hat - pi0
            sig_mask = np.abs(obs_delta) >= cfg.direction_delta_min
            if np.any(sig_mask):
                dir_total += int(sig_mask.sum())
                dir_correct += int(np.sum((obs_delta[sig_mask] * pred_delta[sig_mask]) > 0.0))

            if float(np.min(pi_hat)) < cfg.boundary_pi_tol:
                boundary_hits += 1

        per_h.append(
            {
                "label": _horizon_label(float(t_val)),
                "eval_time": float(t_val),
                "mn_ll": mn_ll_list,
                "ceil_ll": ceil_ll_list,
                "b0_ll": b0_ll_list,
                "dm_ll": dm_ll_list,
                "reads": reads_list,
                "ae": ae_list,
                "jsd": jsd_list,
                "changing": changing_list,
                "dir_correct": dir_correct,
                "dir_total": dir_total,
                "boundary_hits": boundary_hits,
            }
        )

    def _summarize(indices: Sequence[int], label: str, eval_time: float | None) -> MultiHorizonMetrics:
        mn_sum = sum(sum(per_h[i]["mn_ll"]) for i in indices)  # type: ignore[arg-type]
        ceil_sum = sum(sum(per_h[i]["ceil_ll"]) for i in indices)  # type: ignore[arg-type]
        b0_sum = sum(sum(per_h[i]["b0_ll"]) for i in indices)  # type: ignore[arg-type]
        dm_sum = sum(sum(per_h[i]["dm_ll"]) for i in indices)  # type: ignore[arg-type]
        tot_reads = sum(sum(per_h[i]["reads"]) for i in indices)  # type: ignore[arg-type]
        if tot_reads <= 0.0:
            raise ValueError(f"Zero total reads for horizon {label!r}.")

        mn_pr = mn_sum / tot_reads
        ceil_pr = ceil_sum / tot_reads
        b0_pr = b0_sum / tot_reads
        dm_pr = dm_sum / tot_reads
        denom = ceil_pr - b0_pr
        gap_closed = float((mn_pr - b0_pr) / denom) if denom > 1e-12 else float("nan")

        ae_all_vals: list[float] = []
        jsd_vals: list[float] = []
        ae_chg_vals: list[float] = []
        for i in indices:
            aes = per_h[i]["ae"]
            jsds = per_h[i]["jsd"]
            chgs = per_h[i]["changing"]
            assert isinstance(aes, list) and isinstance(jsds, list) and isinstance(chgs, list)
            ae_all_vals.extend(aes)
            jsd_vals.extend(jsds)
            for ae_v, flg in zip(aes, chgs, strict=True):
                if flg:
                    ae_chg_vals.append(ae_v)

        if len(indices) == 1:
            chg_flags = per_h[indices[0]]["changing"]
            assert isinstance(chg_flags, list)
            n_changing = sum(1 for flg in chg_flags if flg)
        else:
            n_changing = sum(
                1
                for g_idx in range(len(records))
                if any(bool(per_h[i]["changing"][g_idx]) for i in indices)  # type: ignore[index]
            )

        d_corr = sum(int(per_h[i]["dir_correct"]) for i in indices)  # type: ignore[arg-type]
        d_tot = sum(int(per_h[i]["dir_total"]) for i in indices)  # type: ignore[arg-type]
        dir_acc = float(d_corr / d_tot) if d_tot > 0 else float("nan")

        b_hits = sum(int(per_h[i]["boundary_hits"]) for i in indices)  # type: ignore[arg-type]
        n_obs = float(len(records) * len(indices))

        return MultiHorizonMetrics(
            horizon=label,
            eval_time=eval_time,
            n_genes=len(records),
            n_changing_genes=int(n_changing),
            total_reads=float(tot_reads),
            multinomial_ll_per_read=float(mn_pr),
            ceiling_ll_per_read=float(ceil_pr),
            dm_ll_per_read=float(dm_pr),
            gap_closed=float(gap_closed),
            mean_ae_all=float(np.mean(ae_all_vals)),
            mean_ae_changing=float(np.mean(ae_chg_vals)) if ae_chg_vals else float("nan"),
            mean_jsd_all=float(np.mean(jsd_vals)),
            direction_accuracy=dir_acc,
            n_direction_tokens=int(d_tot),
            boundary_estimate_rate=float(b_hits / n_obs),
        )

    out: dict[str, MultiHorizonMetrics] = {}
    for h_idx in range(h_count):
        lbl = str(per_h[h_idx]["label"])
        t_v = float(per_h[h_idx]["eval_time"])  # type: ignore[arg-type]
        out[lbl] = _summarize([h_idx], lbl, t_v)
    if h_count > 1:
        out["combined"] = _summarize(list(range(h_count)), "combined", None)
    return out


def _paired_bootstrap_multihorizon(
    records: Sequence[FiveDayGeneRecord],
    cand_preds: Mapping[str, np.ndarray],
    ref_preds: Mapping[str, np.ndarray],
    b0_preds: Mapping[str, np.ndarray],
    *,
    candidate_name: str,
    reference_name: str,
    sample_times: np.ndarray,
    eval_times: Sequence[float],
    dm_concentration: float,
    cfg: BaselineFitConfig,
) -> dict[str, MultiHorizonBootstrapComparison]:
    """Paired `2,000`-draw gene-bootstrap 95% CIs comparing `candidate - reference` across horizons."""
    n_genes = len(records)
    h_count = len(eval_times)

    per_h: list[dict[str, np.ndarray]] = []
    for h_idx, t_val in enumerate(eval_times):
        t_mask = np.isclose(sample_times, float(t_val))
        reads = np.empty((n_genes,), dtype=np.float64)
        mn_cand = np.empty((n_genes,), dtype=np.float64)
        mn_ref = np.empty((n_genes,), dtype=np.float64)
        mn_b0 = np.empty((n_genes,), dtype=np.float64)
        mn_ceil = np.empty((n_genes,), dtype=np.float64)
        dm_cand = np.empty((n_genes,), dtype=np.float64)
        dm_ref = np.empty((n_genes,), dtype=np.float64)
        ae_cand = np.empty((n_genes,), dtype=np.float64)
        ae_ref = np.empty((n_genes,), dtype=np.float64)

        for g_idx, rec in enumerate(records):
            counts_t = np.asarray(rec.token_counts[t_mask, :], dtype=np.float64)
            pi_c = np.asarray(cand_preds[rec.gene_id][h_idx], dtype=np.float64)
            pi_r = np.asarray(ref_preds[rec.gene_id][h_idx], dtype=np.float64)
            pi_b = np.asarray(b0_preds[rec.gene_id][h_idx], dtype=np.float64)

            c_ll, ceil_ll, n_r = multinomial_loglik_and_ceiling(counts_t, pi_c)
            r_ll, _, _ = multinomial_loglik_and_ceiling(counts_t, pi_r)
            b_ll, _, _ = multinomial_loglik_and_ceiling(counts_t, pi_b)

            reads[g_idx] = n_r
            mn_cand[g_idx] = c_ll
            mn_ref[g_idx] = r_ll
            mn_b0[g_idx] = b_ll
            mn_ceil[g_idx] = ceil_ll
            dm_cand[g_idx] = float(np.sum(dirichlet_multinomial_loglik(counts_t, pi_c, dm_concentration)))
            dm_ref[g_idx] = float(np.sum(dirichlet_multinomial_loglik(counts_t, pi_r, dm_concentration)))

            pi_obs = counts_t.sum(axis=0) / n_r
            ae_cand[g_idx] = float(np.mean(np.abs(pi_c - pi_obs)))
            ae_ref[g_idx] = float(np.mean(np.abs(pi_r - pi_obs)))

        per_h.append(
            {
                "reads": reads,
                "mn_cand": mn_cand,
                "mn_ref": mn_ref,
                "mn_b0": mn_b0,
                "mn_ceil": mn_ceil,
                "dm_cand": dm_cand,
                "dm_ref": dm_ref,
                "ae_cand": ae_cand,
                "ae_ref": ae_ref,
            }
        )

    rng = np.random.default_rng(cfg.seed)
    n_boot = max(1, int(cfg.n_bootstrap))
    boot_chunks: list[np.ndarray] = []
    chunk_size = 500
    for start in range(0, n_boot, chunk_size):
        sz = min(chunk_size, n_boot - start)
        boot_chunks.append(rng.integers(0, n_genes, size=(sz, n_genes), dtype=np.int32))

    specs: list[tuple[str, Sequence[int]]] = [
        (_horizon_label(float(t_val)), [h_idx]) for h_idx, t_val in enumerate(eval_times)
    ]
    if h_count > 1:
        specs.append(("combined", list(range(h_count))))

    out: dict[str, MultiHorizonBootstrapComparison] = {}
    for h_name, idxs in specs:
        reads = sum((per_h[i]["reads"] for i in idxs), np.zeros((n_genes,), dtype=np.float64))
        d_mn = sum(
            (per_h[i]["mn_cand"] - per_h[i]["mn_ref"] for i in idxs),
            np.zeros((n_genes,), dtype=np.float64),
        )
        d_dm = sum(
            (per_h[i]["dm_cand"] - per_h[i]["dm_ref"] for i in idxs),
            np.zeros((n_genes,), dtype=np.float64),
        )
        denom_vec = sum(
            (per_h[i]["mn_ceil"] - per_h[i]["mn_b0"] for i in idxs),
            np.zeros((n_genes,), dtype=np.float64),
        )
        d_ae = (
            sum(
                (per_h[i]["ae_cand"] - per_h[i]["ae_ref"] for i in idxs),
                np.zeros((n_genes,), dtype=np.float64),
            )
            / float(len(idxs))
        )

        tot_reads = float(reads.sum())
        tot_denom = float(denom_vec.sum())
        denom_pr = tot_denom / tot_reads if tot_reads > 0.0 else 0.0

        point_mn = float(d_mn.sum() / tot_reads)
        point_dm = float(d_dm.sum() / tot_reads)
        point_gap = float(d_mn.sum() / tot_denom) if denom_pr > 1e-12 else float("nan")
        point_ae = float(d_ae.mean())

        boot_mn = np.empty((n_boot,), dtype=np.float64)
        boot_dm = np.empty((n_boot,), dtype=np.float64)
        boot_gap = np.empty((n_boot,), dtype=np.float64)
        boot_ae = np.empty((n_boot,), dtype=np.float64)

        pos = 0
        for idx_chunk in boot_chunks:
            sz = idx_chunk.shape[0]
            r_sum = reads[idx_chunk].sum(axis=1)
            mn_sum = d_mn[idx_chunk].sum(axis=1)
            dm_sum = d_dm[idx_chunk].sum(axis=1)
            den_sum = denom_vec[idx_chunk].sum(axis=1)
            den_pr_b = den_sum / np.where(r_sum > 0.0, r_sum, 1.0)
            valid_den = (r_sum > 0.0) & (den_pr_b > 1e-12)
            boot_mn[pos : pos + sz] = mn_sum / r_sum
            boot_dm[pos : pos + sz] = dm_sum / r_sum
            boot_gap[pos : pos + sz] = np.where(valid_den, mn_sum / np.where(valid_den, den_sum, 1.0), np.nan)
            boot_ae[pos : pos + sz] = d_ae[idx_chunk].mean(axis=1)
            pos += sz

        ci_mn = (float(np.percentile(boot_mn, 2.5)), float(np.percentile(boot_mn, 97.5)))
        ci_dm = (float(np.percentile(boot_dm, 2.5)), float(np.percentile(boot_dm, 97.5)))
        if np.any(np.isfinite(boot_gap)):
            ci_gap = (float(np.nanpercentile(boot_gap, 2.5)), float(np.nanpercentile(boot_gap, 97.5)))
        else:
            ci_gap = (float("nan"), float("nan"))
        ci_ae = (float(np.percentile(boot_ae, 2.5)), float(np.percentile(boot_ae, 97.5)))

        out[h_name] = MultiHorizonBootstrapComparison(
            candidate=candidate_name,
            reference=reference_name,
            horizon=h_name,
            delta_multinomial_ll_per_read=point_mn,
            ci95_multinomial_ll_per_read=ci_mn,
            delta_dm_ll_per_read=point_dm,
            ci95_dm_ll_per_read=ci_dm,
            delta_gap_closed=point_gap,
            ci95_gap_closed=ci_gap,
            delta_mean_ae_all=point_ae,
            ci95_mean_ae_all=ci_ae,
            passes_strictly_positive_ll=bool(ci_mn[0] > 0.0 and ci_dm[0] > 0.0),
        )

    return out


def _collect_model_kappas(
    model: SeqCoordODE,
    records: Sequence[FiveDayGeneRecord],
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    bucket: dict[str, list[float]],
) -> None:
    """Collect learned finite-kappa damping rates (`unk`, `iso`, `site`, `pair`, `all`) on `records`."""
    with torch.no_grad():
        for rec in records:
            tok = tokenizations[rec.gene_id]
            feat = features[rec.gene_id]
            _, _, kappa_all, _, slices, _, _ = model._precompute_single_gene_ode_terms(rec, tok, feat)
            k_np = kappa_all.cpu().numpy().astype(np.float64, copy=False)
            for key in ("unk", "iso", "site", "pair"):
                s, e = slices[key]
                if e > s:
                    vals = k_np[s:e].tolist()
                    bucket[key].extend(vals)
                    bucket["all"].extend(vals)


def _summarize_kappa_bucket(bucket: Mapping[str, Sequence[float]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in ("all", "iso", "site", "pair", "unk"):
        vals = np.asarray(bucket.get(key, ()), dtype=np.float64)
        out[f"{key}_count"] = float(vals.size)
        if vals.size == 0:
            for stat in ("mean", "min", "q10", "q25", "q50", "q75", "q90", "max"):
                out[f"{key}_{stat}"] = float("nan")
        else:
            out[f"{key}_mean"] = float(np.mean(vals))
            out[f"{key}_min"] = float(np.min(vals))
            out[f"{key}_q10"] = float(np.percentile(vals, 10.0))
            out[f"{key}_q25"] = float(np.percentile(vals, 25.0))
            out[f"{key}_q50"] = float(np.percentile(vals, 50.0))
            out[f"{key}_q75"] = float(np.percentile(vals, 75.0))
            out[f"{key}_q90"] = float(np.percentile(vals, 90.0))
            out[f"{key}_max"] = float(np.max(vals))
    return out


def _summarize_c_errors(fold_errors: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(fold_errors, dtype=np.float64)
    summary: dict[str, float] = {
        "mean_l2_error": float(np.mean(arr)),
        "std_l2_error": float(np.std(arr)),
        "median_l2_error": float(np.median(arr)),
        "min_l2_error": float(np.min(arr)),
        "max_l2_error": float(np.max(arr)),
    }
    for idx, val in enumerate(fold_errors):
        summary[f"fold_{idx}"] = float(val)
    return summary


def _compute_tpm_sensitivity_summary(
    records: Sequence[FiveDayGeneRecord],
    fourday_preds: Mapping[str, Mapping[str, np.ndarray]],
    *,
    sample_times: np.ndarray,
    eval_times: Sequence[float],
    cfg: BaselineFitConfig,
) -> dict[str, dict[str, float]]:
    """`D006` TPM molecule-share sensitivity check across `(Days 1, 2, 3, 5)` for every 4-day model."""
    day0_mask = np.isclose(sample_times, 0.0)
    out: dict[str, dict[str, float]] = {}

    for model_name, preds_by_gene in fourday_preds.items():
        ae_vals: list[float] = []
        jsd_vals: list[float] = []
        dir_correct = 0
        dir_total = 0

        for h_idx, t_val in enumerate(eval_times):
            t_mask = np.isclose(sample_times, float(t_val))
            for rec in records:
                tpm_t = np.asarray(rec.token_tpm[t_mask, :], dtype=np.float64)
                tpm_d0 = np.asarray(rec.token_tpm[day0_mask, :], dtype=np.float64)
                pooled_t = tpm_t.sum(axis=0)
                pooled_d0 = tpm_d0.sum(axis=0)
                tot_t = float(pooled_t.sum())
                tot_d0 = float(pooled_d0.sum())
                if tot_t <= 0.0 or tot_d0 <= 0.0:
                    continue
                theta_obs = pooled_t / tot_t
                theta_d0 = pooled_d0 / tot_d0
                pi_hat = np.asarray(preds_by_gene[rec.gene_id][h_idx], dtype=np.float64)

                ae_vals.append(float(np.mean(np.abs(pi_hat - theta_obs))))
                jsd_vals.append(_jsd_nats(theta_obs, pi_hat))

                obs_delta = theta_obs - theta_d0
                pred_delta = pi_hat - theta_d0
                sig_mask = np.abs(obs_delta) >= cfg.direction_delta_min
                if np.any(sig_mask):
                    dir_total += int(sig_mask.sum())
                    dir_correct += int(np.sum((obs_delta[sig_mask] * pred_delta[sig_mask]) > 0.0))

        out[model_name] = {
            "mean_ae_tpm": float(np.mean(ae_vals)) if ae_vals else float("nan"),
            "mean_jsd_tpm": float(np.mean(jsd_vals)) if jsd_vals else float("nan"),
            "direction_accuracy_tpm": float(dir_correct / dir_total) if dir_total > 0 else float("nan"),
            "n_direction_tokens_tpm": float(dir_total),
            "n_valid_gene_horizons": float(len(ae_vals)),
        }
    return out


def _aggregate_gate_g3_reports(reports: Sequence[GateG3Report]) -> GateG3Report:
    if not reports:
        raise ValueError("Cannot aggregate empty GateG3Report sequence.")
    return GateG3Report(
        passed=all(r.passed for r in reports),
        max_share_drift_vs_tight=max(r.max_share_drift_vs_tight for r in reports),
        max_label_swap_discrepancy=max(r.max_label_swap_discrepancy for r in reports),
        contraction_verified=all(r.contraction_verified for r in reports),
        max_contraction_ratio_excess=max(r.max_contraction_ratio_excess for r in reports),
        site2_only_grad_j_abs=max(r.site2_only_grad_j_abs for r in reports),
        nfe_standard=sum(r.nfe_standard for r in reports),
        nfe_tight=sum(r.nfe_tight for r in reports),
    )


def _select_rsem_pca_rows(
    inner_train: Sequence[FiveDayGeneRecord],
    rsem_dataset: RSEMDataset,
    forbidden_rsem_gene_ids: set[str],
) -> tuple[list[int], list[str], dict[str, str]]:
    """Map `inner_train` genes onto exact RSEM gene rows, strictly excluding `forbidden_rsem_gene_ids` (`M9-D3`)."""
    rsem_exact_idx = {gid: i for i, gid in enumerate(rsem_dataset.gene_ids)}
    rsem_base_idx: dict[str, list[int]] = defaultdict(list)
    for i, gid in enumerate(rsem_dataset.gene_ids):
        rsem_base_idx[strip_ensembl_version(gid)].append(i)

    row_indices: list[int] = []
    selected_gene_ids: list[str] = []
    gene_chroms: dict[str, str] = {}
    seen_rows: set[int] = set()

    for rec in inner_train:
        r_idx: int | None = rsem_exact_idx.get(rec.gene_id)
        if r_idx is None:
            hits = rsem_base_idx.get(rec.base_gene_id, [])
            if len(hits) == 1:
                r_idx = hits[0]
        if r_idx is None or r_idx in seen_rows:
            continue
        exact_rsem_gid = rsem_dataset.gene_ids[r_idx]
        if exact_rsem_gid in forbidden_rsem_gene_ids:
            continue
        seen_rows.add(r_idx)
        row_indices.append(r_idx)
        selected_gene_ids.append(exact_rsem_gid)
        gene_chroms[exact_rsem_gid] = rec.chrom

    if len(row_indices) < 3:
        raise ValueError(
            f"Need at least 3 non-forbidden inner-train genes in rsem_dataset for PCA, got {len(row_indices)}."
        )
    return row_indices, selected_gene_ids, gene_chroms


def _run_m09_fiveday_validation_with_artifacts(
    cohort: FiveDayCohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    rsem_dataset: RSEMDataset,
    *,
    model_cfg: SeqCoordODEConfig = _DEFAULT_TIER0B_LEAN_CONFIG,
    baseline_cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
) -> tuple[
    M09FiveDayReport,
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, np.ndarray]],
    dict[str, int],
]:
    """Run all 3 `D035` 5-day tests and return `(report, day2_oof, fourday_oof, fold_map)`."""
    assert_fiveday_confirmation_masked(cohort)
    sample_times = np.asarray(cohort.sample_times, dtype=np.float64)
    if rsem_dataset.sample_ids != cohort.sample_ids or not np.allclose(
        rsem_dataset.sample_times, sample_times, rtol=0.0, atol=1e-12
    ):
        raise ValueError("rsem_dataset sample_ids/sample_times must match FiveDayCohort exactly.")

    day2_mask = np.isclose(sample_times, 2.0)
    if not np.any(day2_mask):
        raise ValueError("FiveDayCohort.sample_times must contain Day-2 (2.0) samples for Test 1.")
    obs_mask = ~day2_mask
    obs_times = sample_times[obs_mask].copy()
    obs_pos_times = np.unique(obs_times[obs_times > 0.0])
    full_pos_times = np.unique(sample_times[sample_times > 0.0])
    if obs_pos_times.size < 2 or not (float(obs_pos_times[0]) < 2.0 < float(obs_pos_times[-1])):
        raise ValueError(
            f"Non-Day-2 positive sample_times {obs_pos_times.tolist()} must bracket Day 2 (2.0) for Test 1."
        )
    obs_sample_ids = tuple(sid for sid, keep in zip(cohort.sample_ids, obs_mask, strict=True) if keep)

    dev_records = [rec for rec in cohort.genes if rec.split == "development"]
    if not dev_records:
        raise ValueError("FiveDayCohort contains no development-split genes.")
    for rec in dev_records:
        if rec.gene_id not in tokenizations:
            raise KeyError(f"Missing GeneTokenization for development gene {rec.gene_id!r}.")
        if rec.gene_id not in features:
            raise KeyError(f"Missing GeneFeatureBundle for development gene {rec.gene_id!r}.")

    fold_map = _assign_fiveday_cv_folds(cohort, n_folds=baseline_cfg.n_folds)

    # Safeguard M9-S1 & M9-D3: base-ID confirmation + case-study union for exact RSEM PCA blocking.
    conf_base_ids = {rec.base_gene_id for rec in cohort.genes if rec.split == "confirmation"}
    case_base_ids = {strip_ensembl_version(g) for g in LAYER_B_CASE_STUDY_GENES}

    # Pre-slice Day-2-excluded views once for Safeguard M9-S3 (zero Day-2 leakage).
    obs_record_by_id: dict[str, FiveDayGeneRecord] = {
        rec.gene_id: _slice_fiveday_record(rec, obs_mask) for rec in dev_records
    }

    day2_oof: dict[str, dict[str, np.ndarray]] = {m: {} for m in _DAY2_MODEL_ORDER}
    fourday_oof: dict[str, dict[str, np.ndarray]] = {m: {} for m in _FOURDAY_MODEL_ORDER}

    cellstate_full_summaries: list[dict[str, object]] = []
    cellstate_day2_summaries: list[dict[str, object]] = []
    c_err_buckets: dict[str, list[float]] = {
        "ode": [],
        "linear_chord": [],
        "cubic_spline": [],
        "day1_persist": [],
    }
    fold_dm_phis_d2: list[float] = []
    fold_dm_phis_full: list[float] = []
    kappa_buckets: dict[str, dict[str, list[float]]] = {
        m: {"all": [], "iso": [], "site": [], "pair": [], "unk": []}
        for m in ("SeqCoordODE_tier0a", "SeqCoordODE_tier0b_lean", "SeqCoordODE_full")
    }
    g3_reports: list[GateG3Report] = []

    for fold in range(baseline_cfg.n_folds):
        eval_records = [rec for rec in dev_records if fold_map[rec.gene_id] == fold]
        train_pool = [
            rec
            for rec in dev_records
            if fold_map[rec.gene_id] != fold and not rec.is_encoder_train_excluded
        ]
        if not eval_records or not train_pool:
            raise ValueError(
                f"Fold {fold} has empty train_pool ({len(train_pool)}) or eval_records ({len(eval_records)})."
            )
        inner_train, inner_val = _select_inner_val_split_fiveday(train_pool)

        # Safeguard M9-D3: map union of forbidden stripped base IDs onto exact strings in rsem_dataset.gene_ids.
        eval_base_ids = {r.base_gene_id for r in eval_records}
        inner_val_base_ids = {r.base_gene_id for r in inner_val}
        forbidden_base_ids = conf_base_ids | eval_base_ids | inner_val_base_ids | case_base_ids
        forbidden_rsem_ids = {
            gid for gid in rsem_dataset.gene_ids if strip_ensembl_version(gid) in forbidden_base_ids
        }

        pca_rows, pca_gene_ids, pca_gene_chroms = _select_rsem_pca_rows(
            inner_train, rsem_dataset, forbidden_rsem_ids
        )
        rsem_train_full = rsem_dataset.gene_expected_counts[pca_rows, :]  # (G_pca, S)
        rsem_train_obs = rsem_train_full[:, obs_mask].copy()  # (G_pca, S_obs)
        rsem_train_day2 = rsem_train_full[:, day2_mask].copy()  # (G_pca, S_day2)

        # Independently permuted features for A2_shuffled_lean (shared across Test 1 & Test 2 for fold).
        perm_train_feats = permute_features_stratified(
            inner_train,  # type: ignore[arg-type]
            tokenizations,
            features,
            seed=model_cfg.seed + 2000 * fold + 101,
        )
        perm_val_feats = (
            permute_features_stratified(
                inner_val,  # type: ignore[arg-type]
                tokenizations,
                features,
                seed=model_cfg.seed + 2000 * fold + 202,
            )
            if inner_val
            else {}
        )
        a2_fold_feats = {**perm_train_feats, **perm_val_feats}

        # ===================================================================
        # TEST 1: Held-Out Day-2 Interpolation (`Safeguard M9-S3`)
        # ===================================================================
        train_pool_obs = [obs_record_by_id[r.gene_id] for r in train_pool]
        inner_train_obs = [obs_record_by_id[r.gene_id] for r in inner_train]
        inner_val_obs = [obs_record_by_id[r.gene_id] for r in inner_val]
        eval_obs = [obs_record_by_id[r.gene_id] for r in eval_records]

        pca_d2 = fit_training_fold_cellstate_pca(
            rsem_train_obs,
            obs_times,
            gene_ids=pca_gene_ids,
            sample_ids=obs_sample_ids,
            gene_chroms=pca_gene_chroms,
            forbidden_gene_ids=forbidden_rsem_ids,
        )
        c_hat_day2 = project_heldout_samples_onto_pca(
            pca_d2,
            rsem_train_obs,
            rsem_train_day2,
            gene_ids=pca_gene_ids,
        )
        c_hat_day2_mean = c_hat_day2.mean(axis=0)
        cellstate_day2_summaries.append(
            {
                "fold": fold,
                "n_pca_genes": len(pca_d2.gene_ids),
                "explained_variance_ratio": [float(x) for x in pca_d2.explained_variance_ratio],
                "between_day_variance_share": float(pca_d2.between_day_variance_share),
                "bend_angle_deg": float(pca_d2.bend_angle_deg) if pca_d2.bend_angle_deg is not None else None,
                "within_day_rms": float(pca_d2.within_day_rms),
                "span_scale": float(pca_d2.span_scale),
                "c_hat_day2_mean": [float(c_hat_day2_mean[0]), float(c_hat_day2_mean[1])],
            }
        )

        # Non-ODE c(2) interpolators strictly from pca_d2.day_means (no Day-2 data!).
        sorted_obs_t = sorted(pca_d2.day_means.keys())
        t_lo = max(t for t in sorted_obs_t if t < 2.0)
        t_hi = min(t for t in sorted_obs_t if t > 2.0)
        w_lin = (2.0 - t_lo) / (t_hi - t_lo)
        c_lin = (1.0 - w_lin) * pca_d2.day_means[t_lo] + w_lin * pca_d2.day_means[t_hi]
        c_cs = np.asarray(
            interp.CubicSpline(
                np.asarray(sorted_obs_t, dtype=np.float64),
                np.stack([pca_d2.day_means[t] for t in sorted_obs_t], axis=0),
                axis=0,
                bc_type="natural",
            )(2.0),
            dtype=np.float64,
        )
        c_d1 = pca_d2.day_means[t_lo]

        c_err_buckets["linear_chord"].append(float(np.linalg.norm(c_lin - c_hat_day2_mean)))
        c_err_buckets["cubic_spline"].append(float(np.linalg.norm(c_cs - c_hat_day2_mean)))
        c_err_buckets["day1_persist"].append(float(np.linalg.norm(c_d1 - c_hat_day2_mean)))

        fold_phi_d2 = _estimate_dm_concentration_multiday(train_pool_obs, obs_times)
        fold_dm_phis_d2.append(fold_phi_d2)

        b0_d2 = PersistenceBaseline(baseline_cfg.b0_boundary_pseudocount).fit(train_pool_obs)  # type: ignore[arg-type]
        b1_d2 = ShrunkPersistenceBaseline(use_feature_prior=True)
        fit_shrunk_persistence_multiday(
            b1_d2,
            train_pool_obs,
            features,
            sample_times=obs_times,
            dm_concentration=fold_phi_d2,
            cfg=baseline_cfg,
        )

        b2_3day = SeqDirectFourDay(
            obs_pos_times,
            variant="tier0b_lean",
            embed_dim=baseline_cfg.embed_dim,
            hidden_dim=baseline_cfg.hidden_dim,
            lean_site_weight_decay=model_cfg.lean_site_weight_decay,
        )
        b2_3day.fit_fold(
            inner_train_obs,
            inner_val_obs,
            tokenizations,
            features,
            sample_times=obs_times,
            dm_concentration=fold_phi_d2,
            cfg=baseline_cfg,
        )

        d2_ode_specs: tuple[tuple[str, str, str, int, Mapping[str, GeneFeatureBundle]], ...] = (
            ("A1_no_features", "A1_no_features", "finite_kappa", 1, features),
            ("A2_shuffled_lean", "A2_shuffled_lean", "finite_kappa", 2, a2_fold_feats),
            ("SeqCoordODE_tier0a", "tier0a_only", "finite_kappa", 3, features),
            ("SeqCoordODE_tier0a_instantaneous", "tier0a_only", "instantaneous", 4, features),
            ("SeqCoordODE_tier0b_lean", "tier0b_lean", "finite_kappa", 5, features),
            ("SeqCoordODE_tier0b_lean_instantaneous", "tier0b_lean", "instantaneous", 6, features),
            ("SeqCoordODE_full", "full", "finite_kappa", 7, features),
            ("SeqCoordODE_full_instantaneous", "full", "instantaneous", 8, features),
        )
        d2_ode_models: dict[str, SeqCoordODE] = {}
        for m_name, var_name, dyn_mode, s_off, tr_feats in d2_ode_specs:
            ode_m = SeqCoordODE(
                dataclasses.replace(
                    model_cfg,
                    variant=var_name,  # type: ignore[arg-type]
                    dynamics_mode=dyn_mode,  # type: ignore[arg-type]
                )
            )
            ode_m.fit_fold_multiday(
                inner_train_obs,
                inner_val_obs,
                tokenizations,
                tr_feats,
                pca_d2,
                sample_times=obs_times,
                dm_concentration=fold_phi_d2,
                seed=model_cfg.seed + 1000 * fold + s_off,
            )
            d2_ode_models[m_name] = ode_m

        with torch.no_grad():
            c_ode_d2 = (
                d2_ode_models["SeqCoordODE_tier0b_lean"]
                .cell_ode.integrate((0.0, 2.0))
                .c[1]
                .cpu()
                .numpy()
                .astype(np.float64, copy=False)
            )
        c_err_buckets["ode"].append(float(np.linalg.norm(c_ode_d2 - c_hat_day2_mean)))

        for rec in eval_obs:
            gid = rec.gene_id
            tok = tokenizations[gid]
            feat = features[gid]
            p_b0 = b0_d2.predict_gene(rec, fold=fold).pi_day3  # type: ignore[arg-type]
            p_b1 = b1_d2.predict_gene(rec, feat, fold=fold).pi_day3  # type: ignore[arg-type]
            day2_oof["B0"][gid] = p_b0[np.newaxis, :]
            day2_oof["B1"][gid] = p_b1[np.newaxis, :]
            day2_oof["B2_interp_linear"][gid] = b2_3day.predict_interpolated_time(
                rec, tok, feat, 2.0, interp_mode="linear"
            )[np.newaxis, :]
            day2_oof["B2_interp_spline"][gid] = b2_3day.predict_interpolated_time(
                rec, tok, feat, 2.0, interp_mode="spline"
            )[np.newaxis, :]
            for m_name, ode_m in d2_ode_models.items():
                pi_d2 = ode_m.predict_gene_times(rec, tok, feat, (0.0, 2.0))[1]
                day2_oof[m_name][gid] = pi_d2[np.newaxis, :]

        # ===================================================================
        # TEST 2 & TEST 3: Full 4-Horizon CV (`Days 1, 2, 3, 5`, 24 samples)
        # ===================================================================
        pca_full = fit_training_fold_cellstate_pca(
            rsem_train_full,
            sample_times,
            gene_ids=pca_gene_ids,
            sample_ids=cohort.sample_ids,
            gene_chroms=pca_gene_chroms,
            forbidden_gene_ids=forbidden_rsem_ids,
        )
        cellstate_full_summaries.append(
            {
                "fold": fold,
                "n_pca_genes": len(pca_full.gene_ids),
                "explained_variance_ratio": [float(x) for x in pca_full.explained_variance_ratio],
                "between_day_variance_share": float(pca_full.between_day_variance_share),
                "bend_angle_deg": float(pca_full.bend_angle_deg) if pca_full.bend_angle_deg is not None else None,
                "within_day_rms": float(pca_full.within_day_rms),
                "span_scale": float(pca_full.span_scale),
            }
        )

        fold_phi_full = _estimate_dm_concentration_multiday(train_pool, sample_times)
        fold_dm_phis_full.append(fold_phi_full)

        b0_full = PersistenceBaseline(baseline_cfg.b0_boundary_pseudocount).fit(train_pool)  # type: ignore[arg-type]
        b1_full = ShrunkPersistenceBaseline(use_feature_prior=True)
        fit_shrunk_persistence_multiday(
            b1_full,
            train_pool,
            features,
            sample_times=sample_times,
            dm_concentration=fold_phi_full,
            cfg=baseline_cfg,
        )

        b2_4day_models: dict[str, SeqDirectFourDay] = {}
        for m_name, var_name in (
            ("B2_4day_tier0a", "tier0a_only"),
            ("B2_4day_tier0b_lean", "tier0b_lean"),
            ("B2_4day_full", "full"),
        ):
            b2_m = SeqDirectFourDay(
                full_pos_times,
                variant=var_name,  # type: ignore[arg-type]
                embed_dim=baseline_cfg.embed_dim,
                hidden_dim=baseline_cfg.hidden_dim,
                lean_site_weight_decay=model_cfg.lean_site_weight_decay,
            )
            b2_m.fit_fold(
                inner_train,
                inner_val,
                tokenizations,
                features,
                sample_times=sample_times,
                dm_concentration=fold_phi_full,
                cfg=baseline_cfg,
            )
            b2_4day_models[m_name] = b2_m

        full_ode_specs: tuple[tuple[str, str, str, int, Mapping[str, GeneFeatureBundle]], ...] = (
            ("A1_no_features", "A1_no_features", "finite_kappa", 11, features),
            ("A2_shuffled_lean", "A2_shuffled_lean", "finite_kappa", 12, a2_fold_feats),
            ("SeqCoordODE_tier0a", "tier0a_only", "finite_kappa", 13, features),
            ("SeqCoordODE_tier0a_instantaneous", "tier0a_only", "instantaneous", 14, features),
            ("SeqCoordODE_tier0b_lean", "tier0b_lean", "finite_kappa", 15, features),
            ("SeqCoordODE_tier0b_lean_instantaneous", "tier0b_lean", "instantaneous", 16, features),
            ("SeqCoordODE_full", "full", "finite_kappa", 17, features),
            ("SeqCoordODE_full_instantaneous", "full", "instantaneous", 18, features),
        )
        full_ode_models: dict[str, SeqCoordODE] = {}
        for m_name, var_name, dyn_mode, s_off, tr_feats in full_ode_specs:
            ode_m = SeqCoordODE(
                dataclasses.replace(
                    model_cfg,
                    variant=var_name,  # type: ignore[arg-type]
                    dynamics_mode=dyn_mode,  # type: ignore[arg-type]
                )
            )
            ode_m.fit_fold_multiday(
                inner_train,
                inner_val,
                tokenizations,
                tr_feats,
                pca_full,
                sample_times=sample_times,
                dm_concentration=fold_phi_full,
                seed=model_cfg.seed + 1000 * fold + s_off,
            )
            full_ode_models[m_name] = ode_m

        eval_grid = (0.0, *(float(t) for t in full_pos_times))
        h_len = len(full_pos_times)
        for rec in eval_records:
            gid = rec.gene_id
            tok = tokenizations[gid]
            feat = features[gid]
            p_b0 = b0_full.predict_gene(rec, fold=fold).pi_day3  # type: ignore[arg-type]
            p_b1 = b1_full.predict_gene(rec, feat, fold=fold).pi_day3  # type: ignore[arg-type]
            fourday_oof["B0"][gid] = np.tile(p_b0[np.newaxis, :], (h_len, 1))
            fourday_oof["B1"][gid] = np.tile(p_b1[np.newaxis, :], (h_len, 1))
            for m_name, b2_m in b2_4day_models.items():
                fourday_oof[m_name][gid] = b2_m.predict_gene_times(rec, tok, feat)
            for m_name, ode_m in full_ode_models.items():
                fourday_oof[m_name][gid] = ode_m.predict_gene_times(rec, tok, feat, eval_grid)[1:]

        # Learned kappa diagnostics across finite-kappa ODE variants.
        for m_name in ("SeqCoordODE_tier0a", "SeqCoordODE_tier0b_lean", "SeqCoordODE_full"):
            _collect_model_kappas(full_ode_models[m_name], eval_records, tokenizations, features, kappa_buckets[m_name])

        # Gate G3 on 5-day schedule (0.0, 1.0, 2.0, 3.0, 5.0), prioritizing site_level genes.
        site_eval = [r for r in eval_records if tokenizations[r.gene_id].representation_mode == "site_level"]
        iso_eval = [r for r in eval_records if tokenizations[r.gene_id].representation_mode != "site_level"]
        g3_subset = (site_eval[:6] + iso_eval[:2])[:8] if (site_eval or iso_eval) else eval_records[:4]
        g3_reports.append(
            verify_gate_g3(
                full_ode_models["SeqCoordODE_tier0b_lean"],
                g3_subset,
                tokenizations,
                features,
                eval_times=eval_grid,
            )
        )

    dm_phi_d2 = float(np.mean(fold_dm_phis_d2))
    dm_phi_full = float(np.mean(fold_dm_phis_full))

    # Evaluate Test 1 (Day 2) metrics and paired bootstrap comparisons.
    day2_metrics_by_model: dict[str, MultiHorizonMetrics] = {
        m_name: _evaluate_multihorizon_predictions(
            dev_records,
            day2_oof[m_name],
            day2_oof["B0"],
            sample_times=sample_times,
            eval_times=(2.0,),
            dm_concentration=dm_phi_d2,
            cfg=baseline_cfg,
        )["day2"]
        for m_name in _DAY2_MODEL_ORDER
    }

    day2_comp_pairs: tuple[tuple[str, str, str], ...] = (
        ("SeqCoordODE_tier0b_lean_vs_B1", "SeqCoordODE_tier0b_lean", "B1"),
        ("SeqCoordODE_tier0b_lean_vs_B2_interp_linear", "SeqCoordODE_tier0b_lean", "B2_interp_linear"),
        ("SeqCoordODE_tier0b_lean_vs_B2_interp_spline", "SeqCoordODE_tier0b_lean", "B2_interp_spline"),
        ("SeqCoordODE_tier0b_lean_vs_A1_no_features", "SeqCoordODE_tier0b_lean", "A1_no_features"),
        ("SeqCoordODE_tier0b_lean_vs_A2_shuffled_lean", "SeqCoordODE_tier0b_lean", "A2_shuffled_lean"),
        (
            "SeqCoordODE_tier0b_lean_vs_instantaneous",
            "SeqCoordODE_tier0b_lean",
            "SeqCoordODE_tier0b_lean_instantaneous",
        ),
        ("SeqCoordODE_tier0a_vs_B1", "SeqCoordODE_tier0a", "B1"),
        ("SeqCoordODE_tier0a_vs_instantaneous", "SeqCoordODE_tier0a", "SeqCoordODE_tier0a_instantaneous"),
        ("SeqCoordODE_full_vs_B1", "SeqCoordODE_full", "B1"),
        ("SeqCoordODE_full_vs_instantaneous", "SeqCoordODE_full", "SeqCoordODE_full_instantaneous"),
        ("SeqCoordODE_tier0b_lean_vs_SeqCoordODE_tier0a", "SeqCoordODE_tier0b_lean", "SeqCoordODE_tier0a"),
        ("SeqCoordODE_tier0b_lean_vs_SeqCoordODE_full", "SeqCoordODE_tier0b_lean", "SeqCoordODE_full"),
    )
    day2_comparisons: dict[str, MultiHorizonBootstrapComparison] = {
        key: _paired_bootstrap_multihorizon(
            dev_records,
            day2_oof[cand],
            day2_oof[ref],
            day2_oof["B0"],
            candidate_name=cand,
            reference_name=ref,
            sample_times=sample_times,
            eval_times=(2.0,),
            dm_concentration=dm_phi_d2,
            cfg=baseline_cfg,
        )["day2"]
        for key, cand, ref in day2_comp_pairs
    }

    # Evaluate Test 2 & Test 3 (4-horizon CV) metrics and paired bootstrap comparisons.
    fourday_metrics_by_model: dict[str, Mapping[str, MultiHorizonMetrics]] = {
        m_name: _evaluate_multihorizon_predictions(
            dev_records,
            fourday_oof[m_name],
            fourday_oof["B0"],
            sample_times=sample_times,
            eval_times=tuple(float(t) for t in full_pos_times),
            dm_concentration=dm_phi_full,
            cfg=baseline_cfg,
        )
        for m_name in _FOURDAY_MODEL_ORDER
    }

    fourday_comp_pairs: tuple[tuple[str, str, str, bool], ...] = (
        ("SeqCoordODE_tier0b_lean_vs_B1", "SeqCoordODE_tier0b_lean", "B1", False),
        ("SeqCoordODE_tier0b_lean_vs_B2_4day_tier0b_lean", "SeqCoordODE_tier0b_lean", "B2_4day_tier0b_lean", True),
        ("SeqCoordODE_tier0b_lean_vs_B2_4day_tier0a", "SeqCoordODE_tier0b_lean", "B2_4day_tier0a", False),
        ("SeqCoordODE_tier0b_lean_vs_B2_4day_full", "SeqCoordODE_tier0b_lean", "B2_4day_full", False),
        ("SeqCoordODE_tier0b_lean_vs_A1_no_features", "SeqCoordODE_tier0b_lean", "A1_no_features", False),
        ("SeqCoordODE_tier0b_lean_vs_A2_shuffled_lean", "SeqCoordODE_tier0b_lean", "A2_shuffled_lean", False),
        (
            "SeqCoordODE_tier0b_lean_vs_instantaneous",
            "SeqCoordODE_tier0b_lean",
            "SeqCoordODE_tier0b_lean_instantaneous",
            True,
        ),
        ("SeqCoordODE_tier0a_vs_B2_4day_tier0a", "SeqCoordODE_tier0a", "B2_4day_tier0a", False),
        ("SeqCoordODE_tier0a_vs_instantaneous", "SeqCoordODE_tier0a", "SeqCoordODE_tier0a_instantaneous", False),
        ("SeqCoordODE_full_vs_B2_4day_full", "SeqCoordODE_full", "B2_4day_full", False),
        ("SeqCoordODE_full_vs_instantaneous", "SeqCoordODE_full", "SeqCoordODE_full_instantaneous", False),
        ("SeqCoordODE_tier0b_lean_vs_SeqCoordODE_tier0a", "SeqCoordODE_tier0b_lean", "SeqCoordODE_tier0a", False),
        ("SeqCoordODE_tier0b_lean_vs_SeqCoordODE_full", "SeqCoordODE_tier0b_lean", "SeqCoordODE_full", False),
    )
    fourday_comparisons: dict[str, MultiHorizonBootstrapComparison] = {}
    for prefix, cand, ref, include_per_horizon in fourday_comp_pairs:
        res_map = _paired_bootstrap_multihorizon(
            dev_records,
            fourday_oof[cand],
            fourday_oof[ref],
            fourday_oof["B0"],
            candidate_name=cand,
            reference_name=ref,
            sample_times=sample_times,
            eval_times=tuple(float(t) for t in full_pos_times),
            dm_concentration=dm_phi_full,
            cfg=baseline_cfg,
        )
        fourday_comparisons[f"{prefix}_combined"] = res_map["combined"]
        if include_per_horizon:
            for t_val in full_pos_times:
                lbl = _horizon_label(float(t_val))
                fourday_comparisons[f"{prefix}_{lbl}"] = res_map[lbl]

    learned_kappa_summaries = {m_name: _summarize_kappa_bucket(bucket) for m_name, bucket in kappa_buckets.items()}
    tpm_sensitivity_summary = _compute_tpm_sensitivity_summary(
        dev_records,
        fourday_oof,
        sample_times=sample_times,
        eval_times=tuple(float(t) for t in full_pos_times),
        cfg=baseline_cfg,
    )
    day2_c_interpolation_errors = {k: _summarize_c_errors(v) for k, v in c_err_buckets.items()}
    gate_g3_fiveday = _aggregate_gate_g3_reports(g3_reports)

    audit_summary: dict[str, object] = {
        "total_gse245324_usable_genes": cohort.audit.total_gse245324_usable_genes,
        "n_mapped_usable_genes": cohort.audit.n_mapped_usable_genes,
        "n_dev_genes": cohort.audit.n_dev_genes,
        "n_conf_genes_masked": cohort.audit.n_conf_genes_masked,
        "n_site_level_dev": cohort.audit.n_site_level_dev,
        "n_isoform_level_dev": cohort.audit.n_isoform_level_dev,
        "exact_version_tx_matches": cohort.audit.exact_version_tx_matches,
        "base_id_tx_matches": cohort.audit.base_id_tx_matches,
        "excluded_no_fsm_genes": cohort.audit.excluded_no_fsm_genes,
        "excluded_duplicate_enst_genes": cohort.audit.excluded_duplicate_enst_genes,
        "excluded_missing_in_rsem_genes": cohort.audit.excluded_missing_in_rsem_genes,
        "excluded_low_count_genes": cohort.audit.excluded_low_count_genes,
        "excluded_single_token_genes": cohort.audit.excluded_single_token_genes,
        "dev_gene_counts_by_min_sample_count": dict(cohort.audit.dev_gene_counts_by_min_sample_count),
        "n_per_gene_rows": len(cohort.audit.per_gene_rows),
    }

    report = M09FiveDayReport(
        mapping_audit=audit_summary,
        cellstate_full_fold_summaries=tuple(cellstate_full_summaries),
        cellstate_day2_holdout_summaries=tuple(cellstate_day2_summaries),
        day2_c_interpolation_errors=day2_c_interpolation_errors,
        day2_metrics_by_model=day2_metrics_by_model,
        day2_comparisons=day2_comparisons,
        fourday_metrics_by_model=fourday_metrics_by_model,
        fourday_comparisons=fourday_comparisons,
        learned_kappa_summaries=learned_kappa_summaries,
        tpm_sensitivity_summary=tpm_sensitivity_summary,
        gate_g3_fiveday=gate_g3_fiveday,
        dm_concentration_day2_cv=dm_phi_d2,
        dm_concentration_fourday_cv=dm_phi_full,
    )
    return report, day2_oof, fourday_oof, fold_map


def run_m09_fiveday_validation(
    cohort: FiveDayCohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    rsem_dataset: RSEMDataset,
    *,
    model_cfg: SeqCoordODEConfig = _DEFAULT_TIER0B_LEAN_CONFIG,
    baseline_cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
) -> M09FiveDayReport:
    """Execute all 3 `D035` 5-day tests (`Day 2`, `2D vs 4-day`, `kappa lag`) + `tier0b_lean` ablation."""
    report, _, _, _ = _run_m09_fiveday_validation_with_artifacts(
        cohort,
        tokenizations,
        features,
        rsem_dataset,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
    )
    return report
