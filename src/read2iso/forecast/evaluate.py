"""5-fold Layer A CV (Gates G2, G3, G4), Simulations S1-S3, and Testbed A Layer B evaluation (M08).

Defines the public surface specified in
`docs/m08-contractive-cellstate-ode/interface-contract-evaluate.md`
(v1.1, Safeguards M8-S1, M8-S3, M8-S4, & M8-S5):
- `SpanTruncationModel` (`Safeguard M8-S1`): Per-alignment start/end span likelihood implementing
  `CoverageModel` duck-typed protocol (`lengths`, `bin_probs`, `value`, `has_support`), clamping
  coordinates and guarding `e < five_prime_fuzz + 1` so `.value(...)` never raises `ValueError`,
  matching `ReadModel.span_likelihood` when `uncapped_end_gap_tail=False` and supporting uncapped
  geometric 3'-gap decay when `uncapped_end_gap_tail=True`.
- `run_m08_layer_a_cv` (`Safeguard M8-S3`): 5-fold chromosome-grouped CV enforcing the 325-gene
  `D037` confirmation + held-out fold + inner-val + case-study `forbidden_gene_ids` PCA guard,
  independently permuted `inner_train` / `inner_val` splits for from-scratch `A2_shuffled`, and
  pinned `GateG2Result` / `GateG4Result` boolean and sign conventions.
- `apply_vocabulary_dropout_eval` (`Safeguard M8-S4`): Out-of-fold isoform dropout recomputing
  `compute_active_sites_and_pairs`, re-centered `tier0a_centered` & `tier0b_iso_centered`,
  `gene_context`, `unk_isoform_counts`, and `(2,)` pooled Day-3/Day-5 `true_unk_shares`.
- `Testbed A` coordination/nullspace (`ker G`, `Delta ell_prof`) and `Step 3/3A` truncation
  sensitivity benchmarks with `--max-cal-seeds` calibration probe support (`Safeguard M8-S5`).
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
import time
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
import torch

from read2iso.benchmark import source_hash
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    HorizonMetrics,
    PairedBootstrapComparison,
    PersistenceBaseline,
    SeqDirectSpline,
    ShrunkPersistenceBaseline,
    _select_inner_val_split,
    assert_confirmation_masked,
    assign_chromosome_cv_folds,
    evaluate_oof_predictions,
    paired_gene_bootstrap,
)
from read2iso.forecast.cellstate import (
    CellStatePCAResult,
    fit_training_fold_cellstate_pca,
    load_training_fold_gene_counts,
)
from read2iso.forecast.features import (
    D_ISO0B,
    D_MOTIF,
    GeneFeatureBundle,
    IndexedFasta,
    SitePairWindows,
    build_gene_feature_bundle,
    compute_day0_gene_context,
)
from read2iso.forecast.model import (
    CHECKPOINT_SCHEMA_VERSION,
    CenteredJointObjective,
    GateG3Report,
    SeqCoordODE,
    SeqCoordODEConfig,
    SingleGeneCoordModel,
    fit_centered_joint,
    save_seq_coord_ode_checkpoint,
    verify_gate_g3,
)
from read2iso.joint import pack_gene, run_lbfgs
from read2iso.likelihoods import ReadLikelihoods
from read2iso.observation import (
    CoverageModel,
    FilterSettings,
    KeptRead,
    gene_likelihoods,
    is_withheld,
    read_bam,
)
from read2iso.readsim import Gene, Isoform, ReadModel, mutate, oracle_row
from read2iso.tokenizer import (
    LAYER_B_CASE_STUDY_GENES,
    GeneCohortRecord,
    GeneTokenization,
    LayerACohort,
    RepresentationMode,
    SplicingTokenizer,
    TranscriptStructure,
    compute_active_sites_and_pairs,
)

__all__ = [
    "GateG2Result",
    "GateG4Result",
    "GaussNewtonJDiagnostics",
    "M08LayerACVReport",
    "M09LeanAblationReport",
    "SpanTruncationModel",
    "apply_vocabulary_dropout_eval",
    "build_testbed_a_gene_family",
    "compute_gauss_newton_j_diagnostics",
    "freeze_m10_model_manifest",
    "make_zero_bridge_likelihoods",
    "permute_features_stratified",
    "run_m08_layer_a_cv",
    "run_m09_tier0b_lean_ablation_cv",
    "run_simulations_s1_s3",
    "run_step3_truncation_sensitivity",
    "run_testbed_a_coordination_benchmark",
]

# Canonical 2x2 centered design matrix for (00, 10, 01, 11): columns (b_tilde_1, b_tilde_2, b_tilde_1 * b_tilde_2).
_X_2X2: np.ndarray = np.array(
    [
        [-0.5, -0.5, 0.25],
        [0.5, -0.5, -0.25],
        [-0.5, 0.5, -0.25],
        [0.5, 0.5, 0.25],
    ],
    dtype=np.float64,
)

_M08_MODEL_ORDER: tuple[str, ...] = (
    "B0",
    "B1",
    "B2_tier0a",
    "B2",
    "A1_no_features",
    "A2_shuffled",
    "SeqCoordODE_tier0a",
    "SeqCoordODE_instantaneous",
    "SeqCoordODE_full",
)

_M09_MODEL_ORDER: tuple[str, ...] = (
    "B0",
    "B1",
    "B2_tier0a",
    "B2",
    "A1_no_features",
    "A2_shuffled",
    "A2_shuffled_lean",
    "SeqCoordODE_tier0a",
    "SeqCoordODE_instantaneous",
    "SeqCoordODE_tier0b_lean",
    "SeqCoordODE_full",
)

_M09_FREEZE_CANDIDATES: tuple[str, ...] = (
    "SeqCoordODE_tier0a",
    "SeqCoordODE_tier0b_lean",
    "SeqCoordODE_full",
)

_MINIMAP2_ARGS: tuple[str, ...] = ("--eqx", "-N", "100", "-ax", "map-ont")
_DNA_BASES: np.ndarray = np.array(list("ACGT"))


@dataclass(frozen=True)
class GateG2Result:
    """Prespecified Gate G2 evaluation summary (`M08-C2`, `D037`, `Safeguard M8-S3`)."""

    passed: bool
    beats_b1: bool
    matches_or_beats_b2_gap: bool
    beats_a2_shuffled: bool
    full_vs_b1_day3: PairedBootstrapComparison
    full_vs_b1_day5: PairedBootstrapComparison
    full_vs_b1_combined: PairedBootstrapComparison
    full_vs_b2_day3: PairedBootstrapComparison
    full_vs_b2_day5: PairedBootstrapComparison
    full_vs_b2_combined: PairedBootstrapComparison
    full_vs_b2_tier0a_combined: PairedBootstrapComparison
    full_vs_a1_combined: PairedBootstrapComparison
    full_vs_a2_combined: PairedBootstrapComparison
    finite_vs_instantaneous_combined: PairedBootstrapComparison


@dataclass(frozen=True)
class GateG4Result:
    """Prespecified Gate G4 (`UNK` MAE, `S3` recovery, & `D037` decomposition; `Safeguard M8-S3`)."""

    passed: bool
    unk_mae_beats_day0: bool
    s3_hidden_recovery_beats_persistence: bool
    model_unk_mae_all: float
    day0_unk_mae_all: float
    delta_unk_mae: float
    delta_unk_mae_ci95: tuple[float, float]
    s3_n_eval_genes: int
    s3_model_unk_mae: float
    s3_persistence_unk_mae: float
    s3_delta_mae: float
    s3_delta_mae_ci95: tuple[float, float]
    s3_pearson_r: float
    unk_decomposition_by_horizon: Mapping[str, Mapping[str, float]]


@dataclass(frozen=True)
class M08LayerACVReport:
    """Complete 5-fold chromosome-grouped `Layer A` evaluation bundle (`Gates G2, G3, G4`)."""

    gate_g2: GateG2Result
    gate_g3: GateG3Report
    gate_g4: GateG4Result
    metrics_by_model: Mapping[str, Mapping[str, HorizonMetrics]]
    dm_concentration: float
    cellstate_fold_summaries: tuple[Mapping[str, object], ...]
    fold_summaries: tuple[Mapping[str, object], ...]


@dataclass(frozen=True)
class GaussNewtonJDiagnostics:
    """Observational identifiability (`ker G`) & profile support (`Delta ell_prof`) for `J` (`M08-C4`)."""

    n_reads: int
    n_bridging_reads: int
    bridging_fraction: float
    singular_values: np.ndarray
    ker_g_dim: int
    ker_g_has_j_component: bool
    max_null_j_loading: float
    j_profile_maximizer: float
    delta_ell_prof: float
    weak_evidence_flag: bool
    profile_support_interval_1p92: tuple[float, float]
    concordance_hat: float
    boundary_flag: bool


@dataclass(frozen=True)
class M09LeanAblationReport:
    """5-fold `GSE245324` `Option B` `tier0b_lean` vs. `tier0a`/`full`/`B2`/`A2_shuffled_lean` report."""

    metrics_by_model: Mapping[str, Mapping[str, HorizonMetrics]]
    subgroup_metrics_by_model: Mapping[str, Mapping[str, Mapping[str, float]]]
    lean_vs_b1_combined: PairedBootstrapComparison
    lean_vs_b2_combined: PairedBootstrapComparison
    lean_vs_b2_tier0a_combined: PairedBootstrapComparison
    lean_vs_tier0a_combined: PairedBootstrapComparison
    lean_vs_full_combined: PairedBootstrapComparison
    lean_vs_a2_lean_combined: PairedBootstrapComparison
    gate_g3_lean: GateG3Report
    gate_g3_tier0a: GateG3Report
    gate_g4_lean: GateG4Result
    gate_g4_tier0a: GateG4Result
    dm_concentration: float
    checkpoint_paths_by_model: Mapping[str, tuple[str, ...]]
    fold_summaries: tuple[Mapping[str, object], ...]


_DEFAULT_SEQ_COORD_ODE_CONFIG = SeqCoordODEConfig()
_DEFAULT_TIER0B_LEAN_CONFIG = SeqCoordODEConfig(variant="tier0b_lean")
_DEFAULT_BASELINE_FIT_CONFIG = BaselineFitConfig()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def _phi_to_pi_2x2(phi: np.ndarray) -> np.ndarray:
    return _softmax_np(_X_2X2 @ np.asarray(phi, dtype=np.float64))


def _to_dense_4col(a_matrix: np.ndarray | sp.csr_array | sp.csr_matrix) -> np.ndarray:
    arr = a_matrix.toarray() if sp.issparse(a_matrix) else np.asarray(a_matrix)
    if arr.dtype == np.bool_ or arr.ndim != 2 or arr.shape[1] != 4:
        raise ValueError(f"a_matrix must be 2D with 4 columns, got shape {arr.shape} dtype {arr.dtype}.")
    out = np.asarray(arr, dtype=np.float64)
    if not np.isfinite(out).all() or (out < 0.0).any():
        raise ValueError("a_matrix must contain only finite non-negative entries.")
    if out.shape[0] > 0:
        row_sums = out.sum(axis=1)
        if np.any(row_sums <= 0.0):
            raise ValueError("a_matrix must not contain all-zero rows when R > 0.")
    return out


def _paired_bootstrap_mean_diff(
    deltas: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, tuple[float, float]]:
    """Return `(mean_delta, (ci_lo, ci_hi))` via deterministic paired gene-bootstrap."""
    arr = np.asarray(deltas, dtype=np.float64)
    if arr.size == 0:
        return 0.0, (0.0, 0.0)
    point = float(np.mean(arr))
    n_boot = max(1, int(n_bootstrap))
    rng = np.random.default_rng(int(seed))
    n = arr.shape[0]
    boot_means = np.empty((n_boot,), dtype=np.float64)
    chunk_size = 500
    pos = 0
    for start in range(0, n_boot, chunk_size):
        sz = min(chunk_size, n_boot - start)
        idx = rng.integers(0, n, size=(sz, n), dtype=np.int32)
        boot_means[pos : pos + sz] = arr[idx].mean(axis=1)
        pos += sz
    return point, (float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5)))


def _safe_pearson_r(x: np.ndarray, y: np.ndarray) -> float:
    xa = np.asarray(x, dtype=np.float64).ravel()
    ya = np.asarray(y, dtype=np.float64).ravel()
    if xa.size < 2 or xa.size != ya.size:
        return 0.0
    dx = xa - xa.mean()
    dy = ya - ya.mean()
    denom = float(np.sqrt(np.sum(dx * dx) * np.sum(dy * dy)))
    if denom <= 1e-15:
        return 0.0
    return float(np.clip(np.sum(dx * dy) / denom, -1.0, 1.0))


def _derangement(rng: np.random.Generator, n: int) -> np.ndarray:
    """Return a deterministic-RNG permutation of `0..n-1` with no fixed points when `n >= 2`."""
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    perm = rng.permutation(n)
    if np.any(perm == np.arange(n)):
        # Cyclic shift of a random permutation has zero fixed points for all n >= 2.
        order = rng.permutation(n)
        perm = np.empty((n,), dtype=np.int64)
        perm[order] = np.roll(order, -1)
    return perm


# ---------------------------------------------------------------------------
# 1. SpanTruncationModel (Safeguard M8-S1, Oracle 3)
# ---------------------------------------------------------------------------


class SpanTruncationModel:
    """`Step 3A` per-alignment start/end truncation model (`CoverageModel` protocol, `Safeguard M8-S1`).

    Clamps `[start, end)` to `[0, L]` and guards `e < five_prime_fuzz + 1` inside `.value(...)` so
    short or boundary spans never raise `ValueError`, matching `ReadModel.span_likelihood` when
    `uncapped_end_gap_tail=False` and using uncapped geometric 3'-gap decay when
    `uncapped_end_gap_tail=True` on `minimap2` alignments (`length - end > end_gap_max`).
    """

    lengths: np.ndarray
    bin_probs: tuple[np.ndarray, ...]
    end_gap_decay: float
    end_gap_max: int
    truncation_mean: float
    five_prime_fuzz: int
    uncapped_end_gap_tail: bool

    def __init__(
        self,
        lengths: Sequence[int] | np.ndarray,
        read_model: ReadModel,
        *,
        supported_mask: np.ndarray | None = None,
        uncapped_end_gap_tail: bool = False,
    ) -> None:
        raw_lengths = np.asarray(lengths)
        if raw_lengths.dtype == np.bool_ or raw_lengths.ndim != 1 or raw_lengths.size == 0:
            raise ValueError(f"lengths must be a non-empty 1D integer sequence, got shape {raw_lengths.shape}.")
        lengths_arr = np.asarray(raw_lengths, dtype=np.int64).copy()
        if np.any(lengths_arr < 0):
            raise ValueError("lengths must be non-negative.")

        n_tx = int(lengths_arr.shape[0])
        if supported_mask is None:
            mask_arr = np.ones((n_tx,), dtype=bool)
        else:
            mask_arr = np.asarray(supported_mask, dtype=bool)
            if mask_arr.ndim != 1 or mask_arr.shape[0] != n_tx:
                raise ValueError(
                    f"supported_mask must be 1D of length {n_tx}, got shape {mask_arr.shape}."
                )

        self.lengths = lengths_arr
        self.bin_probs = tuple(
            np.ones((1,), dtype=np.float64) if bool(mask_arr[t]) else np.zeros((1,), dtype=np.float64)
            for t in range(n_tx)
        )
        self.end_gap_decay = float(read_model.end_gap_decay)
        self.end_gap_max = int(read_model.end_gap_max)
        self.truncation_mean = float(read_model.truncation_mean)
        self.five_prime_fuzz = int(read_model.five_prime_fuzz)
        self.uncapped_end_gap_tail = bool(uncapped_end_gap_tail)
        self._end_gap_pmf = np.asarray(read_model.end_gap_pmf(), dtype=np.float64).copy()
        self._rho = 1.0 / self.truncation_mean

    @classmethod
    def fit(
        cls,
        reads: Sequence[KeptRead],
        lengths: Sequence[int] | np.ndarray,
        *,
        end_gap_max: int = 80,
        five_prime_fuzz: int = 25,
        uncapped_end_gap_tail: bool = True,
        split_seed: int | None = 0,
    ) -> SpanTruncationModel:
        """Estimate `(end_gap_decay, truncation_mean)` strictly from non-withheld training alignments."""
        if isinstance(split_seed, bool) or (
            split_seed is not None and not isinstance(split_seed, (int, np.integer))
        ):
            raise ValueError(f"split_seed must be an integer or None, got {split_seed!r}.")
        seed_int: int | None = None if split_seed is None else int(split_seed)
        raw_lengths = np.asarray(lengths)
        if raw_lengths.dtype == np.bool_ or raw_lengths.ndim != 1 or raw_lengths.size == 0:
            raise ValueError(f"lengths must be a non-empty 1D integer sequence, got shape {raw_lengths.shape}.")
        lengths_arr = np.asarray(raw_lengths, dtype=np.int64).copy()
        if np.any(lengths_arr < 0):
            raise ValueError("lengths must be non-negative.")
        if isinstance(end_gap_max, bool) or int(end_gap_max) < 0:
            raise ValueError(f"end_gap_max must be >= 0, got {end_gap_max!r}.")
        if isinstance(five_prime_fuzz, bool) or int(five_prime_fuzz) < 0:
            raise ValueError(f"five_prime_fuzz must be >= 0, got {five_prime_fuzz!r}.")

        n_tx = int(lengths_arr.shape[0])
        supported = np.zeros((n_tx,), dtype=bool)
        fuzz = int(five_prime_fuzz)

        sum_w = 0.0
        sum_w_gap = 0.0
        n_uncens = 0.0
        sum_dist_uncens = 0.0
        sum_dist_cens = 0.0

        for read in reads:
            if bool(getattr(read, "withheld", False)):
                continue
            if seed_int is not None and is_withheld(read.name, split_seed=seed_int):
                continue
            for aln in read.alignments:
                t_idx = int(aln.transcript)
                if t_idx < 0 or t_idx >= n_tx:
                    continue
                supported[t_idx] = True
                tx_len = int(lengths_arr[t_idx])
                b = max(0, int(aln.start))
                e = min(tx_len, int(aln.end))
                w = float(aln.weight)
                if tx_len <= 0 or b >= e or not math.isfinite(w) or w <= 0.0:
                    continue
                gap = tx_len - e
                sum_w += w
                sum_w_gap += w * float(gap)
                if b > fuzz:
                    n_uncens += w
                    sum_dist_uncens += w * float(e - b)
                else:
                    sum_dist_cens += w * float(max(0, e - 1))

        if sum_w <= 0.0:
            # Explicit safe fallback when training partition has zero valid alignments (R16).
            eta_hat = 0.05
            trunc_mean_hat = 2000.0
        else:
            mean_gap = sum_w_gap / sum_w
            eta_hat = float(np.clip(1.0 / (1.0 + max(0.0, mean_gap)), 1e-4, 1.0 - 1e-4))
            total_exposure = sum_dist_uncens + sum_dist_cens
            if n_uncens > 0.0 and total_exposure > n_uncens:
                trunc_mean_hat = float(np.clip(total_exposure / n_uncens, 1.01, 1e6))
            elif n_uncens > 0.0:
                trunc_mean_hat = 1.01
            else:
                trunc_mean_hat = float(np.clip(max(2000.0, 2.0 * (sum_dist_cens / sum_w)), 1.01, 1e6))

        rm = ReadModel(
            end_gap_decay=eta_hat,
            end_gap_max=int(end_gap_max),
            truncation_mean=trunc_mean_hat,
            five_prime_fuzz=fuzz,
            polya_min=0,
            polya_max=0,
            rc_fraction=0.0,
            sub_rate=0.0,
            ins_rate=0.0,
            del_rate=0.0,
        )
        return cls(
            lengths_arr,
            rm,
            supported_mask=supported,
            uncapped_end_gap_tail=uncapped_end_gap_tail,
        )

    def _validate_transcript(self, transcript: int) -> int:
        if isinstance(transcript, bool) or not isinstance(transcript, (int, np.integer)):
            raise IndexError(f"transcript index must be an integer, got {transcript!r}")
        t_idx = int(transcript)
        if t_idx < 0 or t_idx >= len(self.lengths):
            raise IndexError(f"transcript index {t_idx} out of range [0, {len(self.lengths)})")
        return t_idx

    def has_support(self, transcript: int) -> bool:
        """Return `True` iff `transcript` has positive training-partition support (`IndexError` out of range)."""
        t_idx = self._validate_transcript(transcript)
        return bool(np.any(self.bin_probs[t_idx] > 0.0))

    def value(self, transcript: int, start: int, end: int) -> float:
        """Return span likelihood `q(L - e) * t(b | e) >= 0.0` without raising `ValueError` (`M8-S1`)."""
        t_idx = self._validate_transcript(transcript)
        if not self.has_support(t_idx):
            return 0.0

        tx_len = int(self.lengths[t_idx])
        b = max(0, int(start))
        e = min(tx_len, int(end))
        if tx_len <= 0 or b >= e:
            return 0.0

        gap = tx_len - e
        if not self.uncapped_end_gap_tail:
            if gap > self.end_gap_max:
                return 0.0
            q_val = float(self._end_gap_pmf[gap])
        else:
            eta = self.end_gap_decay
            q_val = max(eta * ((1.0 - eta) ** gap), 1e-300)

        rho = self._rho
        one_minus_rho = 1.0 - rho
        trunc_term = (rho * (one_minus_rho ** (e - b - 1))) if b >= 1 else 0.0
        if e >= self.five_prime_fuzz + 1:
            full_term = ((one_minus_rho ** (e - 1)) / float(self.five_prime_fuzz + 1)) if b <= self.five_prime_fuzz else 0.0
        else:
            full_term = (one_minus_rho ** (e - 1)) / float(e)
        t_val = trunc_term + full_term
        return float(q_val * t_val)


# ---------------------------------------------------------------------------
# 2. Stratified Feature Permutation & S3 Vocabulary Dropout (M8-S3, M8-S4)
# ---------------------------------------------------------------------------


def permute_features_stratified(
    records: Sequence[GeneCohortRecord],
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    seed: int,
) -> dict[str, GeneFeatureBundle]:
    """Return new `GeneFeatureBundle` dict with isoform & site features permuted within strata (`A2`)."""
    rng = np.random.default_rng(int(seed))
    if not records:
        return {}

    # 1. Group genes by (representation_mode, K_g, M_g); merge singletons into (representation_mode, K_g).
    fine_groups: dict[tuple[str, int, int], list[GeneCohortRecord]] = defaultdict(list)
    for rec in records:
        tok = tokenizations[rec.gene_id]
        fine_groups[(tok.representation_mode, len(rec.isoform_ids), len(tok.sites))].append(rec)

    strata: dict[tuple[object, ...], list[GeneCohortRecord]] = defaultdict(list)
    for key, group in fine_groups.items():
        if len(group) >= 2:
            strata[("fine", key[0], key[1], key[2])].extend(group)
        else:
            strata[("coarse", key[0], key[1])].extend(group)

    donor_by_gene: dict[str, GeneCohortRecord] = {}
    for _key in sorted(strata, key=str):
        group = strata[_key]
        perm = _derangement(rng, len(group))
        for idx, rec in enumerate(group):
            donor_by_gene[rec.gene_id] = group[int(perm[idx])]

    # 2. Collect global site pool across records for site-window / motif permutation.
    site_pool: list[tuple[SitePairWindows, np.ndarray, np.ndarray]] = []
    for rec in records:
        feat = features[rec.gene_id]
        for m, pair_win in enumerate(feat.site_windows):
            site_pool.append(
                (
                    pair_win,
                    feat.site_motif_delta[m].copy(),
                    feat.site_motif_mean[m].copy(),
                )
            )
    pool_size = len(site_pool)

    out: dict[str, GeneFeatureBundle] = {}
    for rec in records:
        gid = rec.gene_id
        orig = features[gid]
        donor = features[donor_by_gene[gid].gene_id]
        k_g = len(rec.isoform_ids)

        row_perm = _derangement(rng, k_g) if k_g >= 2 else np.arange(k_g, dtype=np.int64)
        t0a_raw = donor.tier0a_raw[row_perm, :].copy()
        t0a_c = t0a_raw - t0a_raw.mean(axis=0, keepdims=True)
        t0a_c = t0a_c - t0a_c.mean(axis=0, keepdims=True)

        t0b_raw = donor.tier0b_iso_raw[row_perm, :].copy()
        t0b_c = t0b_raw - t0b_raw.mean(axis=0, keepdims=True)
        t0b_c = t0b_c - t0b_c.mean(axis=0, keepdims=True)

        m_g = len(orig.site_windows)
        if m_g == 0 or pool_size == 0:
            new_wins: tuple[SitePairWindows, ...] = ()
            new_delta = np.zeros((0, D_MOTIF), dtype=np.float64)
            new_mean = np.zeros((0, D_MOTIF), dtype=np.float64)
        else:
            drawn = rng.integers(0, pool_size, size=m_g)
            wins_list: list[SitePairWindows] = []
            deltas = np.empty((m_g, D_MOTIF), dtype=np.float64)
            means = np.empty((m_g, D_MOTIF), dtype=np.float64)
            for m in range(m_g):
                src_win, src_d, src_m = site_pool[int(drawn[m])]
                flip = bool(rng.integers(0, 2))
                c0 = src_win.choice_1 if flip else src_win.choice_0
                c1 = src_win.choice_0 if flip else src_win.choice_1
                wins_list.append(
                    SitePairWindows(
                        site_id=orig.site_windows[m].site_id,
                        choice_0=c0,
                        choice_1=c1,
                    )
                )
                deltas[m] = -src_d if flip else src_d.copy()
                means[m] = src_m.copy()
            new_wins = tuple(wins_list)
            new_delta = deltas
            new_mean = means

        out[gid] = GeneFeatureBundle(
            gene_id=orig.gene_id,
            tier0a_raw=t0a_raw,
            tier0a_centered=t0a_c,
            tier0b_iso_raw=t0b_raw,
            tier0b_iso_centered=t0b_c,
            gene_context=orig.gene_context.copy(),
            site_windows=new_wins,
            site_motif_delta=new_delta,
            site_motif_mean=new_mean,
        )

    return out


def apply_vocabulary_dropout_eval(
    record: GeneCohortRecord,
    tokenization: GeneTokenization,
    features: GeneFeatureBundle,
    *,
    dropped_isoform_idx: int,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle, np.ndarray]:
    """Pool `dropped_isoform_idx` into `UNK` and return `(rec', tok', feat', true_unk_shares)` (`M8-S4`).

    Recomputes `compute_active_sites_and_pairs` on remaining `K'_g = K_g - 1` rows in `tok'`,
    re-centers `tier0a_centered` and `tier0b_iso_centered` and recomputes `gene_context` from `rec'`
    in `feat'`, routes dropped isoform counts strictly into `unk_isoform_counts` (`unk_artifact_counts`
    unchanged), and returns `true_unk_shares` of shape `(2,)` for pooled Day 3 and Day 5.
    """
    if record.split != "development" or record.targets_masked:
        raise ValueError(
            f"apply_vocabulary_dropout_eval requires an unmasked development gene, "
            f"got split={record.split!r}, targets_masked={record.targets_masked!r}."
        )
    k_g = len(record.isoform_ids)
    if k_g < 2:
        raise ValueError(f"apply_vocabulary_dropout_eval requires K_g >= 2, got K_g={k_g} for {record.gene_id!r}.")
    if isinstance(dropped_isoform_idx, bool) or not isinstance(dropped_isoform_idx, (int, np.integer)):
        raise ValueError(f"dropped_isoform_idx must be an int in [0, {k_g}), got {dropped_isoform_idx!r}.")
    drop_idx = int(dropped_isoform_idx)
    if drop_idx < 0 or drop_idx >= k_g:
        raise ValueError(f"dropped_isoform_idx={drop_idx} out of range [0, {k_g}) for {record.gene_id!r}.")

    keep = [i for i in range(k_g) if i != drop_idx]
    k_prime = k_g - 1

    # 1. Updated GeneCohortRecord
    isoform_ids_p = tuple(record.isoform_ids[i] for i in keep)
    token_names_p = (*isoform_ids_p, "UNK")
    u_transcript_ids_p = (*record.u_transcript_ids, record.isoform_ids[drop_idx])

    counts_raw = np.asarray(record.token_counts, dtype=np.float64)
    dropped_col = counts_raw[:, drop_idx]
    kept_known = counts_raw[:, keep]
    if record.has_unk:
        new_unk_col = counts_raw[:, -1] + dropped_col
    else:
        new_unk_col = dropped_col.copy()
    token_counts_p = np.concatenate([kept_known, new_unk_col[:, None]], axis=1)

    unk_artifact_counts_p = np.asarray(record.unk_artifact_counts, dtype=np.float64).copy()
    unk_isoform_counts_p = np.asarray(record.unk_isoform_counts, dtype=np.float64) + dropped_col
    day0_pooled_counts_p = token_counts_p[0:3, :].sum(axis=0)
    day0_unk_isoform_count_p = float(unk_isoform_counts_p[0:3].sum())
    day0_oov_observed_tx_count_p = int(record.day0_oov_observed_tx_count) + (
        1 if float(dropped_col[0:3].sum()) > 0.0 else 0
    )

    rec_p = GeneCohortRecord(
        gene_id=record.gene_id,
        chrom=record.chrom,
        strand=record.strand,
        split=record.split,
        m2_split=record.m2_split,
        is_encoder_train_excluded=record.is_encoder_train_excluded,
        isoform_ids=isoform_ids_p,
        has_unk=True,
        token_names=token_names_p,
        u_transcript_ids=u_transcript_ids_p,
        token_counts=token_counts_p,
        unk_artifact_counts=unk_artifact_counts_p,
        unk_isoform_counts=unk_isoform_counts_p,
        day0_pooled_counts=day0_pooled_counts_p,
        day0_unk_artifact_count=float(record.day0_unk_artifact_count),
        day0_unk_isoform_count=day0_unk_isoform_count_p,
        day0_oov_observed_tx_count=day0_oov_observed_tx_count_p,
        targets_masked=False,
    )

    # 2. Updated GeneTokenization
    b_binary_p = np.asarray(tokenization.b_binary[keep, :], dtype=np.int8).copy()
    b_tilde_p = b_binary_p.astype(np.float64) - 0.5
    active_sites_p, active_pairs_p, p_tilde_p, design_rank_p = compute_active_sites_and_pairs(b_binary_p)
    b_tilde_active_p = (
        b_tilde_p[:, list(active_sites_p)].copy()
        if active_sites_p
        else np.zeros((k_prime, 0), dtype=np.float64)
    )
    m_g = len(tokenization.sites)
    has_multiway = any(ev.event_type == "multiway_internal" for ev in tokenization.nonbinary_events)
    unique_rows = len({tuple(row) for row in b_binary_p.tolist()})
    rep_mode_p: RepresentationMode = (
        "site_level"
        if (k_prime >= 2 and m_g >= 1 and not has_multiway and unique_rows == k_prime)
        else "isoform_level"
    )
    tok_p = GeneTokenization(
        gene_id=tokenization.gene_id,
        chrom=tokenization.chrom,
        strand=tokenization.strand,
        isoform_ids=isoform_ids_p,
        sites=tokenization.sites,
        active_site_indices=active_sites_p,
        b_binary=b_binary_p,
        b_tilde=b_tilde_p,
        b_tilde_active=b_tilde_active_p,
        active_pairs=active_pairs_p,
        p_tilde=p_tilde_p,
        design_rank=design_rank_p,
        representation_mode=rep_mode_p,
        nonbinary_events=tokenization.nonbinary_events,
        intervening_exonic_nt=tokenization.intervening_exonic_nt,
    )

    # 3. Updated GeneFeatureBundle
    t0a_raw_p = np.asarray(features.tier0a_raw[keep, :], dtype=np.float64).copy()
    t0a_c_p = t0a_raw_p - t0a_raw_p.mean(axis=0, keepdims=True)
    t0a_c_p = t0a_c_p - t0a_c_p.mean(axis=0, keepdims=True)

    t0b_raw_p = np.asarray(features.tier0b_iso_raw[keep, :], dtype=np.float64).copy()
    t0b_c_p = t0b_raw_p - t0b_raw_p.mean(axis=0, keepdims=True)
    t0b_c_p = t0b_c_p - t0b_c_p.mean(axis=0, keepdims=True)

    gene_context_p = compute_day0_gene_context(rec_p)
    feat_p = GeneFeatureBundle(
        gene_id=features.gene_id,
        tier0a_raw=t0a_raw_p,
        tier0a_centered=t0a_c_p,
        tier0b_iso_raw=t0b_raw_p,
        tier0b_iso_centered=t0b_c_p,
        gene_context=gene_context_p,
        site_windows=features.site_windows,
        site_motif_delta=features.site_motif_delta.copy(),
        site_motif_mean=features.site_motif_mean.copy(),
    )

    # 4. Pooled Day-3 and Day-5 true UNK shares, shape (2,)
    d3_tot = float(token_counts_p[3:6, :].sum())
    d5_tot = float(token_counts_p[6:9, :].sum())
    if d3_tot <= 0.0 or d5_tot <= 0.0:
        raise ValueError(f"Non-positive Day-3 ({d3_tot}) or Day-5 ({d5_tot}) total counts for {record.gene_id!r}.")
    true_unk_shares = np.array(
        [
            float(token_counts_p[3:6, -1].sum()) / d3_tot,
            float(token_counts_p[6:9, -1].sum()) / d5_tot,
        ],
        dtype=np.float64,
    )
    return rec_p, tok_p, feat_p, true_unk_shares


# ---------------------------------------------------------------------------
# 3. Gauss-Newton Nullspace & Zero-Bridge Control (Oracle 1)
# ---------------------------------------------------------------------------


def make_zero_bridge_likelihoods(
    a_matrix: np.ndarray | sp.csr_array | sp.csr_matrix,
) -> sp.csr_array:
    """Construct exact zero-bridge control (`a_{r,00} a_{r,11} == a_{r,10} a_{r,01}` so `A d == 0`)."""
    a = _to_dense_4col(a_matrix)
    n_reads = a.shape[0]
    if n_reads == 0:
        return sp.csr_array((0, 4), dtype=np.float64)

    # Site-1 marginal (0 vs 1): cols (0, 2) vs (1, 3); Site-2 marginal: cols (0, 1) vs (2, 3).
    m1_0 = a[:, 0] + a[:, 2]
    m1_1 = a[:, 1] + a[:, 3]
    m2_0 = a[:, 0] + a[:, 1]
    m2_1 = a[:, 2] + a[:, 3]

    diff1 = np.abs(m1_0 - m1_1)
    diff2 = np.abs(m2_0 - m2_1)
    even_rows = (np.arange(n_reads) % 2) == 0
    choose_site1 = (diff1 > diff2) | ((diff1 == diff2) & even_rows)

    out = np.empty((n_reads, 4), dtype=np.float64)
    # Pure Site-1 marginal rows: 0.5 * (m1_0, m1_1, m1_0, m1_1) -> A' d == 0 AND a00*a11 == a10*a01.
    out[choose_site1, 0] = 0.5 * m1_0[choose_site1]
    out[choose_site1, 1] = 0.5 * m1_1[choose_site1]
    out[choose_site1, 2] = 0.5 * m1_0[choose_site1]
    out[choose_site1, 3] = 0.5 * m1_1[choose_site1]
    # Pure Site-2 marginal rows: 0.5 * (m2_0, m2_0, m2_1, m2_1) -> A' d == 0 AND a00*a11 == a10*a01.
    choose_site2 = ~choose_site1
    out[choose_site2, 0] = 0.5 * m2_0[choose_site2]
    out[choose_site2, 1] = 0.5 * m2_0[choose_site2]
    out[choose_site2, 2] = 0.5 * m2_1[choose_site2]
    out[choose_site2, 3] = 0.5 * m2_1[choose_site2]

    return sp.csr_array(out)


def compute_gauss_newton_j_diagnostics(
    a_matrix: np.ndarray | sp.csr_array | sp.csr_matrix,
    phi_centered: Sequence[float] | np.ndarray,
    *,
    sv_tol: float = 1e-8,
    weak_ll_tol: float = 0.5,
    j_grid_bounds: tuple[float, float] = (-4.0, 4.0),
    n_grid: int = 161,
) -> GaussNewtonJDiagnostics:
    """Compute Gauss-Newton nullspace `ker G(phi)` and profile support `Delta ell_prof` for `J`."""
    a = _to_dense_4col(a_matrix)
    phi = np.asarray(phi_centered, dtype=np.float64)
    if phi.ndim != 1 or phi.shape[0] != 3 or not np.isfinite(phi).all():
        raise ValueError(f"phi_centered must be a finite length-3 sequence, got {phi_centered!r}.")
    if not math.isfinite(sv_tol) or sv_tol <= 0.0:
        raise ValueError(f"sv_tol must be finite and > 0, got {sv_tol!r}.")
    if not math.isfinite(weak_ll_tol) or weak_ll_tol < 0.0:
        raise ValueError(f"weak_ll_tol must be finite and >= 0, got {weak_ll_tol!r}.")
    if len(j_grid_bounds) != 2 or not (math.isfinite(j_grid_bounds[0]) and math.isfinite(j_grid_bounds[1])):
        raise ValueError(f"j_grid_bounds must be two finite floats, got {j_grid_bounds!r}.")
    if j_grid_bounds[0] >= j_grid_bounds[1]:
        raise ValueError(f"j_grid_bounds must satisfy low < high, got {j_grid_bounds!r}.")
    if isinstance(n_grid, bool) or int(n_grid) < 2:
        raise ValueError(f"n_grid must be >= 2, got {n_grid!r}.")

    pi = _phi_to_pi_2x2(phi)
    concordance_hat = float(pi[0] + pi[3])
    boundary_flag = bool(float(np.min(pi)) < 1e-6)

    n_reads = int(a.shape[0])
    if n_reads == 0:
        return GaussNewtonJDiagnostics(
            n_reads=0,
            n_bridging_reads=0,
            bridging_fraction=0.0,
            singular_values=np.zeros((3,), dtype=np.float64),
            ker_g_dim=3,
            ker_g_has_j_component=True,
            max_null_j_loading=1.0,
            j_profile_maximizer=0.0,
            delta_ell_prof=0.0,
            weak_evidence_flag=True,
            profile_support_interval_1p92=(float(j_grid_bounds[0]), float(j_grid_bounds[1])),
            concordance_hat=concordance_hat,
            boundary_flag=boundary_flag,
        )

    row_max = np.max(a, axis=1)
    d_dot = np.abs(a[:, 0] - a[:, 1] - a[:, 2] + a[:, 3])
    n_bridging = int(np.sum(d_dot > 1e-12 * row_max))
    bridging_fraction = float(n_bridging) / float(n_reads)

    # Gauss-Newton Fisher factor M = (A @ J_pi) / p[:, None]
    j_pi = (np.diag(pi) - np.outer(pi, pi)) @ _X_2X2  # (4, 3)
    p_vec = np.maximum(a @ pi, 1e-300)
    m_mat = (a @ j_pi) / p_vec[:, None]
    _, s_vals, vt = np.linalg.svd(m_mat, full_matrices=True)
    singular_values = np.zeros((3,), dtype=np.float64)
    singular_values[: len(s_vals)] = s_vals

    null_mask = singular_values < sv_tol
    ker_g_dim = int(np.sum(null_mask))
    if ker_g_dim > 0:
        max_null_j_loading = float(np.max(np.abs(vt[null_mask, 2])))
        ker_g_has_j_component = bool(max_null_j_loading > 1e-6)
    else:
        max_null_j_loading = 0.0
        ker_g_has_j_component = False

    # Profile log-likelihood ell_prof(J) = max_{h1, h2} sum_r log (A_norm @ pi(h1, h2, J))_r
    row_sums = a.sum(axis=1)
    a_norm = a / row_sums[:, None]
    j_grid = np.linspace(float(j_grid_bounds[0]), float(j_grid_bounds[1]), int(n_grid))
    ell_prof = np.empty((int(n_grid),), dtype=np.float64)

    def _neg_ll_and_grad(h_vec: np.ndarray, j_val: float) -> tuple[float, np.ndarray]:
        phi_cur = np.array([h_vec[0], h_vec[1], j_val], dtype=np.float64)
        pi_cur = _phi_to_pi_2x2(phi_cur)
        p_cur = np.maximum(a_norm @ pi_cur, 1e-300)
        nll = -float(np.sum(np.log(p_cur)))
        w_pi = (1.0 / p_cur) @ a_norm
        d_eta = pi_cur * (w_pi - float(np.dot(pi_cur, w_pi)))
        grad_h = -(d_eta @ _X_2X2[:, :2])
        return nll, grad_h

    # Sweep outward from center grid point with warm-starting for fast convergence.
    mid = int(n_grid) // 2
    h_init = np.clip(phi[:2].copy(), -12.0, 12.0)
    bounds_h = [(-20.0, 20.0), (-20.0, 20.0)]

    res_mid = opt.minimize(
        _neg_ll_and_grad,
        h_init,
        args=(float(j_grid[mid]),),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds_h,
        options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 60},
    )
    ell_prof[mid] = -float(res_mid.fun)
    h_right = res_mid.x.copy()
    for idx in range(mid + 1, int(n_grid)):
        res = opt.minimize(
            _neg_ll_and_grad,
            h_right,
            args=(float(j_grid[idx]),),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_h,
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 40},
        )
        ell_prof[idx] = -float(res.fun)
        h_right = res.x.copy()

    h_left = res_mid.x.copy()
    for idx in range(mid - 1, -1, -1):
        res = opt.minimize(
            _neg_ll_and_grad,
            h_left,
            args=(float(j_grid[idx]),),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds_h,
            options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 40},
        )
        ell_prof[idx] = -float(res.fun)
        h_left = res.x.copy()

    best_idx = int(np.argmax(ell_prof))
    ell_max = float(ell_prof[best_idx])
    ell_min = float(np.min(ell_prof))
    delta_ell_prof = float(max(0.0, ell_max - ell_min))
    j_profile_maximizer = float(j_grid[best_idx])
    weak_evidence_flag = bool(delta_ell_prof < weak_ll_tol)
    supported_j = j_grid[ell_prof >= ell_max - 1.92]
    support_interval = (float(supported_j[0]), float(supported_j[-1]))

    return GaussNewtonJDiagnostics(
        n_reads=n_reads,
        n_bridging_reads=n_bridging,
        bridging_fraction=bridging_fraction,
        singular_values=singular_values,
        ker_g_dim=ker_g_dim,
        ker_g_has_j_component=ker_g_has_j_component,
        max_null_j_loading=max_null_j_loading,
        j_profile_maximizer=j_profile_maximizer,
        delta_ell_prof=delta_ell_prof,
        weak_evidence_flag=weak_evidence_flag,
        profile_support_interval_1p92=support_interval,
        concordance_hat=concordance_hat,
        boundary_flag=boundary_flag,
    )


# ---------------------------------------------------------------------------
# 4. 5-Fold Layer A CV (Gates G2, G3, G4; Safeguards M8-S3 & M8-S4)
# ---------------------------------------------------------------------------


def _select_deterministic_dropout_idx(record: GeneCohortRecord) -> int:
    """Select second-largest Day-0 known isoform deterministically without touching Day-3/Day-5 targets."""
    k_g = len(record.isoform_ids)
    day0_known = np.asarray(record.day0_pooled_counts[:k_g], dtype=np.float64)
    order = np.argsort(-day0_known, kind="mergesort")
    return int(order[1])


def _compute_unk_decomposition(
    records: Sequence[GeneCohortRecord],
    model_preds: Mapping[str, GeneForecastPrediction],
) -> dict[str, dict[str, float]]:
    """Compute observed/predicted UNK shares and D037 Artifact vs. Isoform decomposition by horizon."""
    out: dict[str, dict[str, float]] = {}
    for horizon in ("day3", "day5", "combined"):
        obs_unk_shares: list[float] = []
        pred_unk_shares: list[float] = []
        day0_unk_shares: list[float] = []
        obs_art_shares: list[float] = []
        obs_iso_shares: list[float] = []
        art_reads_tot = 0.0
        unk_reads_tot = 0.0

        for rec in records:
            pred = model_preds[rec.gene_id]
            d0_tot = float(rec.day0_pooled_counts.sum())
            d0_unk = (float(rec.day0_pooled_counts[-1]) / d0_tot) if (rec.has_unk and d0_tot > 0.0) else 0.0
            day0_unk_shares.append(d0_unk)

            slices = [slice(3, 6)] if horizon == "day3" else ([slice(6, 9)] if horizon == "day5" else [slice(3, 6), slice(6, 9)])
            pred_vals = [float(pred.pi_day3[-1]) if rec.has_unk else 0.0] if horizon == "day3" else (
                [float(pred.pi_day5[-1]) if rec.has_unk else 0.0]
                if horizon == "day5"
                else [
                    float(pred.pi_day3[-1]) if rec.has_unk else 0.0,
                    float(pred.pi_day5[-1]) if rec.has_unk else 0.0,
                ]
            )
            pred_unk_shares.append(float(np.mean(pred_vals)))

            u_s, a_s, i_s = [], [], []
            for sl in slices:
                tot = float(rec.token_counts[sl, :].sum())
                if tot > 0.0:
                    u_cnt = float(rec.token_counts[sl, -1].sum()) if rec.has_unk else 0.0
                    a_cnt = float(rec.unk_artifact_counts[sl].sum())
                    i_cnt = float(rec.unk_isoform_counts[sl].sum())
                    u_s.append(u_cnt / tot)
                    a_s.append(a_cnt / tot)
                    i_s.append(i_cnt / tot)
                    art_reads_tot += a_cnt
                    unk_reads_tot += u_cnt
            obs_unk_shares.append(float(np.mean(u_s)) if u_s else 0.0)
            obs_art_shares.append(float(np.mean(a_s)) if a_s else 0.0)
            obs_iso_shares.append(float(np.mean(i_s)) if i_s else 0.0)

        out[horizon] = {
            "observed_unk_mean_share": float(np.mean(obs_unk_shares)) if obs_unk_shares else 0.0,
            "predicted_unk_mean_share": float(np.mean(pred_unk_shares)) if pred_unk_shares else 0.0,
            "day0_unk_mean_share": float(np.mean(day0_unk_shares)) if day0_unk_shares else 0.0,
            "observed_unk_artifact_mean_share": float(np.mean(obs_art_shares)) if obs_art_shares else 0.0,
            "observed_unk_isoform_mean_share": float(np.mean(obs_iso_shares)) if obs_iso_shares else 0.0,
            "observed_unk_artifact_read_fraction": (art_reads_tot / unk_reads_tot) if unk_reads_tot > 0.0 else 0.0,
        }
    return out


def _run_m08_layer_a_cv_with_artifacts(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    counts_csv_path: str | Path,
    tx2gene_path: str | Path,
    model_cfg: SeqCoordODEConfig,
    baseline_cfg: BaselineFitConfig,
) -> tuple[
    M08LayerACVReport,
    dict[str, dict[str, GeneForecastPrediction]],
    dict[str, int],
]:
    """Run full 5-fold M08 CV and return `(report, oof_preds, fold_map)`."""
    assert_confirmation_masked(cohort)
    fold_map = assign_chromosome_cv_folds(cohort, n_folds=baseline_cfg.n_folds)

    dev_records = [rec for rec in cohort.genes if rec.split == "development"]
    if not dev_records:
        raise ValueError("LayerACohort contains no development-split genes.")
    for rec in dev_records:
        if rec.gene_id not in tokenizations:
            raise KeyError(f"Missing GeneTokenization for development gene {rec.gene_id!r}.")
        if rec.gene_id not in features:
            raise KeyError(f"Missing GeneFeatureBundle for development gene {rec.gene_id!r}.")

    conf_gene_ids = {rec.gene_id for rec in cohort.genes if rec.split == "confirmation"}
    oof_preds: dict[str, dict[str, GeneForecastPrediction]] = {name: {} for name in _M08_MODEL_ORDER}
    fold_dm_phis: list[float] = []
    cellstate_fold_summaries: list[dict[str, object]] = []
    fold_summaries: list[dict[str, object]] = []
    g3_reports: list[GateG3Report] = []

    s3_model_aes: list[float] = []
    s3_pers_aes: list[float] = []
    s3_pred_flat: list[float] = []
    s3_true_flat: list[float] = []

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

        inner_train, inner_val = _select_inner_val_split(train_pool)

        # Safeguard M8-S3: block all 325 D037 confirmation genes + eval + inner_val + case-study genes.
        forbidden_gene_ids = (
            conf_gene_ids
            | {r.gene_id for r in eval_records}
            | {r.gene_id for r in inner_val}
            | set(LAYER_B_CASE_STUDY_GENES)
        )
        allowed_train_ids = {r.gene_id for r in inner_train}
        train_gene_ids, train_gene_counts = load_training_fold_gene_counts(
            counts_csv_path,
            tx2gene_path,
            allowed_train_gene_ids=allowed_train_ids,
            sample_columns=cohort.sample_ids,
        )
        gene_chroms = {r.gene_id: r.chrom for r in inner_train}
        cellstate_pca = fit_training_fold_cellstate_pca(
            train_gene_counts,
            cohort.sample_times,
            gene_ids=train_gene_ids,
            sample_ids=cohort.sample_ids,
            gene_chroms=gene_chroms,
            forbidden_gene_ids=forbidden_gene_ids,
        )
        cellstate_fold_summaries.append(
            {
                "fold": fold,
                "n_pca_genes": len(cellstate_pca.gene_ids),
                "explained_variance_ratio": [float(x) for x in cellstate_pca.explained_variance_ratio],
                "between_day_variance_share": float(cellstate_pca.between_day_variance_share),
                "bend_angle_deg": (
                    float(cellstate_pca.bend_angle_deg) if cellstate_pca.bend_angle_deg is not None else None
                ),
                "within_day_rms": float(cellstate_pca.within_day_rms),
                "span_scale": float(cellstate_pca.span_scale),
            }
        )

        # M07 baselines
        b0 = PersistenceBaseline(baseline_cfg.b0_boundary_pseudocount).fit(train_pool)
        b1 = ShrunkPersistenceBaseline(use_feature_prior=True).fit_fold(train_pool, features, baseline_cfg)
        fold_dm_phi = float(b1.dm_concentration_)
        fold_dm_phis.append(fold_dm_phi)

        b2_t0a = SeqDirectSpline(
            variant="B2_tier0a",
            embed_dim=baseline_cfg.embed_dim,
            hidden_dim=baseline_cfg.hidden_dim,
        )
        b2_t0a_info = b2_t0a.fit_fold(inner_train, inner_val, tokenizations, features, baseline_cfg)

        b2 = SeqDirectSpline(
            variant="B2",
            embed_dim=baseline_cfg.embed_dim,
            hidden_dim=baseline_cfg.hidden_dim,
        )
        b2_info = b2.fit_fold(inner_train, inner_val, tokenizations, features, baseline_cfg)

        # M08 SeqCoordODE models
        a1_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="A1_no_features", dynamics_mode="finite_kappa"))
        a1_info = a1_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 1,
        )

        # Safeguard M8-S3: independent inner_train and inner_val permutations for A2_shuffled.
        perm_train_feats = permute_features_stratified(
            inner_train,
            tokenizations,
            features,
            seed=model_cfg.seed + 1000 * fold + 101,
        )
        perm_val_feats = permute_features_stratified(
            inner_val,
            tokenizations,
            features,
            seed=model_cfg.seed + 1000 * fold + 202,
        )
        a2_train_val_feats = {**perm_train_feats, **perm_val_feats}
        a2_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="A2_shuffled", dynamics_mode="finite_kappa"))
        a2_info = a2_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            a2_train_val_feats,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 2,
        )

        t0a_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="tier0a_only", dynamics_mode="finite_kappa"))
        t0a_info = t0a_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 3,
        )

        inst_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="full", dynamics_mode="instantaneous"))
        inst_info = inst_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 4,
        )

        full_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="full", dynamics_mode="finite_kappa"))
        full_info = full_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 5,
        )

        # Gate G3 audit on a bounded slice of fold eval records
        g3_subset = eval_records[: min(len(eval_records), 16)]
        g3_reports.append(verify_gate_g3(full_model, g3_subset, tokenizations, features))

        # Predict on unmodified outer eval_records (including for A2_shuffled per M8-S3)
        for rec in eval_records:
            gid = rec.gene_id
            tok = tokenizations[gid]
            feat = features[gid]
            oof_preds["B0"][gid] = b0.predict_gene(rec, fold=fold)
            oof_preds["B1"][gid] = b1.predict_gene(rec, feat, fold=fold)
            oof_preds["B2_tier0a"][gid] = b2_t0a.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["B2"][gid] = b2.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["A1_no_features"][gid] = a1_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["A2_shuffled"][gid] = a2_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_tier0a"][gid] = t0a_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_instantaneous"][gid] = inst_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_full"][gid] = full_model.predict_gene(rec, tok, feat, fold=fold)

            # Out-of-fold S3 vocabulary dropout evaluation on K_g >= 2 genes
            if len(rec.isoform_ids) >= 2:
                drop_idx = _select_deterministic_dropout_idx(rec)
                rec_p, tok_p, feat_p, true_unk = apply_vocabulary_dropout_eval(
                    rec,
                    tok,
                    feat,
                    dropped_isoform_idx=drop_idx,
                )
                pred_p = full_model.predict_gene(rec_p, tok_p, feat_p, fold=fold)
                b1_p = b1.predict_gene(rec_p, feat_p, fold=fold)
                mod_unk = np.array([float(pred_p.pi_day3[-1]), float(pred_p.pi_day5[-1])], dtype=np.float64)
                pers_unk = np.array([float(b1_p.pi_day3[-1]), float(b1_p.pi_day5[-1])], dtype=np.float64)
                s3_model_aes.append(float(np.mean(np.abs(mod_unk - true_unk))))
                s3_pers_aes.append(float(np.mean(np.abs(pers_unk - true_unk))))
                s3_pred_flat.extend(mod_unk.tolist())
                s3_true_flat.extend(true_unk.tolist())

        fold_summaries.append(
            {
                "fold": fold,
                "n_train_pool": len(train_pool),
                "n_inner_train": len(inner_train),
                "n_inner_val": len(inner_val),
                "n_eval": len(eval_records),
                "dm_concentration": fold_dm_phi,
                "b2_tier0a": b2_t0a_info,
                "b2": b2_info,
                "A1_no_features": a1_info,
                "A2_shuffled": a2_info,
                "SeqCoordODE_tier0a": t0a_info,
                "SeqCoordODE_instantaneous": inst_info,
                "SeqCoordODE_full": full_info,
            }
        )

    common_dm_phi = float(np.mean(fold_dm_phis))
    metrics_by_model: dict[str, Mapping[str, HorizonMetrics]] = {
        name: evaluate_oof_predictions(
            dev_records,
            oof_preds[name],
            b0_predictions=oof_preds["B0"],
            dm_concentration=common_dm_phi,
            cfg=baseline_cfg,
        )
        for name in _M08_MODEL_ORDER
    }

    def _boot(cand: str, ref: str) -> dict[str, PairedBootstrapComparison]:
        return paired_gene_bootstrap(
            dev_records,
            oof_preds[cand],
            oof_preds[ref],
            b0_preds=oof_preds["B0"],
            candidate_name=cand,
            reference_name=ref,
            dm_concentration=common_dm_phi,
            cfg=baseline_cfg,
        )

    full_vs_b1 = _boot("SeqCoordODE_full", "B1")
    full_vs_b2 = _boot("SeqCoordODE_full", "B2")
    full_vs_b2_t0a = _boot("SeqCoordODE_full", "B2_tier0a")
    full_vs_a1 = _boot("SeqCoordODE_full", "A1_no_features")
    full_vs_a2 = _boot("SeqCoordODE_full", "A2_shuffled")
    finite_vs_inst = _boot("SeqCoordODE_full", "SeqCoordODE_instantaneous")

    # Pinned Gate G2 booleans (Safeguard M8-S3)
    beats_b1 = bool(
        full_vs_b1["combined"].passes_strictly_positive_ll
        and full_vs_b1["day5"].passes_strictly_positive_ll
    )
    matches_or_beats_b2_gap = bool(
        metrics_by_model["SeqCoordODE_full"]["combined"].gap_closed
        >= metrics_by_model["B2"]["combined"].gap_closed
    )
    beats_a2_shuffled = bool(full_vs_a2["combined"].passes_strictly_positive_ll)
    gate_g2 = GateG2Result(
        passed=bool(beats_b1 and matches_or_beats_b2_gap and beats_a2_shuffled),
        beats_b1=beats_b1,
        matches_or_beats_b2_gap=matches_or_beats_b2_gap,
        beats_a2_shuffled=beats_a2_shuffled,
        full_vs_b1_day3=full_vs_b1["day3"],
        full_vs_b1_day5=full_vs_b1["day5"],
        full_vs_b1_combined=full_vs_b1["combined"],
        full_vs_b2_day3=full_vs_b2["day3"],
        full_vs_b2_day5=full_vs_b2["day5"],
        full_vs_b2_combined=full_vs_b2["combined"],
        full_vs_b2_tier0a_combined=full_vs_b2_t0a["combined"],
        full_vs_a1_combined=full_vs_a1["combined"],
        full_vs_a2_combined=full_vs_a2["combined"],
        finite_vs_instantaneous_combined=finite_vs_inst["combined"],
    )

    # Aggregate Gate G3 worst-case across folds
    gate_g3 = GateG3Report(
        passed=all(r.passed for r in g3_reports),
        max_share_drift_vs_tight=float(max(r.max_share_drift_vs_tight for r in g3_reports)),
        max_label_swap_discrepancy=float(max(r.max_label_swap_discrepancy for r in g3_reports)),
        contraction_verified=all(r.contraction_verified for r in g3_reports),
        max_contraction_ratio_excess=float(max(r.max_contraction_ratio_excess for r in g3_reports)),
        site2_only_grad_j_abs=float(max(r.site2_only_grad_j_abs for r in g3_reports)),
        nfe_standard=int(max(r.nfe_standard for r in g3_reports)),
        nfe_tight=int(max(r.nfe_tight for r in g3_reports)),
    )

    # Gate G4 (Safeguard M8-S3 sign conventions: delta = model_mae - ref_mae, negative = model better)
    model_unk_aes = np.empty((len(dev_records),), dtype=np.float64)
    day0_unk_aes = np.empty((len(dev_records),), dtype=np.float64)
    for idx, rec in enumerate(dev_records):
        pred = oof_preds["SeqCoordODE_full"][rec.gene_id]
        if rec.has_unk:
            d0_tot = float(rec.day0_pooled_counts.sum())
            d0_u = float(rec.day0_pooled_counts[-1]) / d0_tot if d0_tot > 0.0 else 0.0
            d3_tot = float(rec.token_counts[3:6, :].sum())
            d5_tot = float(rec.token_counts[6:9, :].sum())
            obs3 = float(rec.token_counts[3:6, -1].sum()) / d3_tot if d3_tot > 0.0 else 0.0
            obs5 = float(rec.token_counts[6:9, -1].sum()) / d5_tot if d5_tot > 0.0 else 0.0
            p3 = float(pred.pi_day3[-1])
            p5 = float(pred.pi_day5[-1])
            model_unk_aes[idx] = 0.5 * (abs(p3 - obs3) + abs(p5 - obs5))
            day0_unk_aes[idx] = 0.5 * (abs(d0_u - obs3) + abs(d0_u - obs5))
        else:
            model_unk_aes[idx] = 0.0
            day0_unk_aes[idx] = 0.0

    model_unk_mae_all = float(np.mean(model_unk_aes))
    day0_unk_mae_all = float(np.mean(day0_unk_aes))
    delta_unk_mae, delta_unk_mae_ci95 = _paired_bootstrap_mean_diff(
        model_unk_aes - day0_unk_aes,
        n_bootstrap=baseline_cfg.n_bootstrap,
        seed=baseline_cfg.seed + 71,
    )
    unk_mae_beats_day0 = bool(delta_unk_mae < 0.0 and delta_unk_mae_ci95[1] < 0.0)

    s3_n = len(s3_model_aes)
    if s3_n > 0:
        s3_mod_arr = np.asarray(s3_model_aes, dtype=np.float64)
        s3_per_arr = np.asarray(s3_pers_aes, dtype=np.float64)
        s3_model_unk_mae = float(np.mean(s3_mod_arr))
        s3_persistence_unk_mae = float(np.mean(s3_per_arr))
        s3_delta_mae, s3_delta_mae_ci95 = _paired_bootstrap_mean_diff(
            s3_mod_arr - s3_per_arr,
            n_bootstrap=baseline_cfg.n_bootstrap,
            seed=baseline_cfg.seed + 73,
        )
        s3_pearson_r = _safe_pearson_r(np.asarray(s3_pred_flat), np.asarray(s3_true_flat))
    else:
        s3_model_unk_mae = 0.0
        s3_persistence_unk_mae = 0.0
        s3_delta_mae = 0.0
        s3_delta_mae_ci95 = (0.0, 0.0)
        s3_pearson_r = 0.0

    s3_hidden_recovery_beats_persistence = bool(s3_delta_mae < 0.0 and s3_delta_mae_ci95[1] < 0.0)
    unk_decomp = _compute_unk_decomposition(dev_records, oof_preds["SeqCoordODE_full"])

    gate_g4 = GateG4Result(
        passed=bool(unk_mae_beats_day0 and s3_hidden_recovery_beats_persistence),
        unk_mae_beats_day0=unk_mae_beats_day0,
        s3_hidden_recovery_beats_persistence=s3_hidden_recovery_beats_persistence,
        model_unk_mae_all=model_unk_mae_all,
        day0_unk_mae_all=day0_unk_mae_all,
        delta_unk_mae=delta_unk_mae,
        delta_unk_mae_ci95=delta_unk_mae_ci95,
        s3_n_eval_genes=s3_n,
        s3_model_unk_mae=s3_model_unk_mae,
        s3_persistence_unk_mae=s3_persistence_unk_mae,
        s3_delta_mae=s3_delta_mae,
        s3_delta_mae_ci95=s3_delta_mae_ci95,
        s3_pearson_r=s3_pearson_r,
        unk_decomposition_by_horizon=unk_decomp,
    )

    report = M08LayerACVReport(
        gate_g2=gate_g2,
        gate_g3=gate_g3,
        gate_g4=gate_g4,
        metrics_by_model=metrics_by_model,
        dm_concentration=common_dm_phi,
        cellstate_fold_summaries=tuple(cellstate_fold_summaries),
        fold_summaries=tuple(fold_summaries),
    )
    return report, oof_preds, fold_map


def run_m08_layer_a_cv(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    counts_csv_path: str | Path,
    tx2gene_path: str | Path,
    model_cfg: SeqCoordODEConfig = _DEFAULT_SEQ_COORD_ODE_CONFIG,
    baseline_cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
) -> M08LayerACVReport:
    """Run 5-fold chromosome-grouped `Layer A` CV (`Gates G2, G3, G4`, `A1`, `A2`; `Safeguard M8-S3`)."""
    report, _, _ = _run_m08_layer_a_cv_with_artifacts(
        cohort,
        tokenizations,
        features,
        counts_csv_path=counts_csv_path,
        tx2gene_path=tx2gene_path,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
    )
    return report


# ---------------------------------------------------------------------------
# 5. Dirichlet-Multinomial Simulation Suite S1-S3 (Safeguard M8-S4)
# ---------------------------------------------------------------------------


def _draw_dm_counts(rng: np.random.Generator, pi: np.ndarray, depth: int, phi_dm: float) -> np.ndarray:
    alpha = np.maximum(phi_dm * np.asarray(pi, dtype=np.float64), 1e-6)
    p_draw = rng.dirichlet(alpha)
    return rng.multinomial(int(depth), p_draw).astype(np.float64)


def _make_synthetic_pca(sample_ids: tuple[str, ...], sample_times: np.ndarray) -> CellStatePCAResult:
    """Construct a deterministic curved 2D CellStatePCAResult for simulation S1."""
    t_max = float(np.max(sample_times))
    raw_c = np.stack(
        [
            np.sin(0.5 * math.pi * sample_times / max(t_max, 1e-6)),
            0.5 * (1.0 - np.cos(math.pi * sample_times / max(t_max, 1e-6))),
        ],
        axis=1,
    )
    # Normalize span at t_max to 1.0
    c_tmax = raw_c[sample_times == t_max].mean(axis=0)
    span = float(np.linalg.norm(c_tmax))
    c_hat = raw_c / max(span, 1e-12)
    day_means = {float(t): c_hat[sample_times == t].mean(axis=0) for t in np.unique(sample_times)}
    return CellStatePCAResult(
        sample_ids=sample_ids,
        sample_times=sample_times.copy(),
        c_hat=c_hat,
        c0=np.zeros((2,), dtype=np.float64),
        day_means=day_means,
        components=np.zeros((2, 3), dtype=np.float64),
        gene_ids=("SIM_G0", "SIM_G1", "SIM_G2"),
        explained_variance_ratio=np.array([0.75, 0.20], dtype=np.float64),
        between_day_variance_share=0.95,
        bend_angle_deg=28.0,
        within_day_rms=0.05,
        span_scale=span,
    )


def run_simulations_s1_s3(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    model_cfg: SeqCoordODEConfig = _DEFAULT_SEQ_COORD_ODE_CONFIG,
    seed: int = 20261122,
) -> dict[str, object]:
    """Run Dirichlet-multinomial simulation suite `S1-S3` (`Safeguard M8-S4`)."""
    assert_confirmation_masked(cohort)
    rng = np.random.default_rng(int(seed))
    dev_records = [rec for rec in cohort.genes if rec.split == "development" and not rec.is_encoder_train_excluded]
    multi_records = [rec for rec in dev_records if len(rec.isoform_ids) >= 2]
    if len(multi_records) < 4:
        raise ValueError(f"run_simulations_s1_s3 requires at least 4 K_g >= 2 development genes, got {len(multi_records)}.")

    # ---- S1: Planted feature sensitivity recovery vs. negative-control genes ----
    n_s1 = min(len(multi_records), 160)
    chosen_idx = rng.choice(len(multi_records), size=n_s1, replace=False)
    s1_base = [multi_records[int(i)] for i in sorted(chosen_idx.tolist())]
    n_planted = n_s1 // 2
    planted_ids = {rec.gene_id for rec in s1_base[:n_planted]}

    w_t0a = rng.normal(0.0, 0.45, size=(14,))
    w_t0b = rng.normal(0.0, 0.35, size=(D_ISO0B,))
    w_motif = rng.normal(0.0, 0.25, size=(D_MOTIF,))
    phi_dm_sim = 40.0
    sim_records: list[GeneCohortRecord] = []
    sim_features: dict[str, GeneFeatureBundle] = {}
    sim_tokens: dict[str, GeneTokenization] = {}

    for rec in s1_base:
        gid = rec.gene_id
        tok = tokenizations[gid]
        feat = features[gid]
        k_g = len(rec.isoform_ids)
        c_g = len(rec.token_names)

        d0_probs = (rec.day0_pooled_counts + 1.0) / float(rec.day0_pooled_counts.sum() + c_g)
        eta0 = np.log(np.maximum(d0_probs, 1e-8))

        if gid in planted_ids:
            signal = feat.tier0a_centered @ w_t0a + feat.tier0b_iso_centered @ w_t0b
            if len(tok.active_site_indices) > 0:
                act_d = feat.site_motif_delta[list(tok.active_site_indices), :] @ w_motif
                signal = signal + tok.b_tilde_active @ act_d
            signal = signal - signal.mean()
            scale = float(np.std(signal))
            if scale > 1e-8:
                signal = 1.6 * (signal / scale)
        else:
            signal = rng.normal(0.0, 0.8, size=(k_g,))
            signal = signal - signal.mean()

        delta_full = np.zeros((c_g,), dtype=np.float64)
        delta_full[:k_g] = signal
        pi0 = _softmax_np(eta0)
        pi3 = _softmax_np(eta0 + 0.65 * delta_full)
        pi5 = _softmax_np(eta0 + 1.0 * delta_full)

        counts = np.zeros((9, c_g), dtype=np.float64)
        for s in range(3):
            counts[s] = _draw_dm_counts(rng, pi0, 180, phi_dm_sim)
        for s in range(3, 6):
            counts[s] = _draw_dm_counts(rng, pi3, 180, phi_dm_sim)
        for s in range(6, 9):
            counts[s] = _draw_dm_counts(rng, pi5, 180, phi_dm_sim)

        unk_col = counts[:, -1] if rec.has_unk else np.zeros((9,), dtype=np.float64)
        sim_rec = GeneCohortRecord(
            gene_id=gid,
            chrom=rec.chrom,
            strand=rec.strand,
            split="development",
            m2_split=rec.m2_split,
            is_encoder_train_excluded=False,
            isoform_ids=rec.isoform_ids,
            has_unk=rec.has_unk,
            token_names=rec.token_names,
            u_transcript_ids=rec.u_transcript_ids,
            token_counts=counts,
            unk_artifact_counts=np.zeros((9,), dtype=np.float64),
            unk_isoform_counts=unk_col.copy(),
            day0_pooled_counts=counts[0:3, :].sum(axis=0),
            day0_unk_artifact_count=0.0,
            day0_unk_isoform_count=float(unk_col[0:3].sum()),
            day0_oov_observed_tx_count=rec.day0_oov_observed_tx_count,
            targets_masked=False,
        )
        sim_records.append(sim_rec)
        sim_tokens[gid] = tok
        sim_features[gid] = dataclasses.replace(feat, gene_context=compute_day0_gene_context(sim_rec))

    # Split S1 genes into train / val / test preserving planted vs negative-control ratio
    s1_train: list[GeneCohortRecord] = []
    s1_val: list[GeneCohortRecord] = []
    s1_test_planted: list[GeneCohortRecord] = []
    s1_test_neg: list[GeneCohortRecord] = []
    for idx, rec in enumerate(sim_records):
        rem = idx % 5
        if rem in (0, 1, 2):
            s1_train.append(rec)
        elif rem == 3:
            s1_val.append(rec)
        elif rec.gene_id in planted_ids:
            s1_test_planted.append(rec)
        else:
            s1_test_neg.append(rec)
    if not s1_val:
        s1_val = s1_train[-1:]
    if not s1_test_planted:
        s1_test_planted = [r for r in sim_records if r.gene_id in planted_ids][:1]
    if not s1_test_neg:
        s1_test_neg = [r for r in sim_records if r.gene_id not in planted_ids][:1]

    s1_pca = _make_synthetic_pca(cohort.sample_ids, cohort.sample_times)
    s1_b_cfg = BaselineFitConfig(seed=int(seed), max_epochs=60, patience=15, n_bootstrap=400)
    s1_m_cfg = dataclasses.replace(
        model_cfg,
        max_epochs=min(model_cfg.max_epochs, 80),
        patience=min(model_cfg.patience, 15),
        seed=int(seed),
    )

    b0_s1 = PersistenceBaseline().fit(s1_train)
    b1_s1 = ShrunkPersistenceBaseline(use_feature_prior=True).fit_fold(s1_train, sim_features, s1_b_cfg)

    full_s1 = SeqCoordODE(dataclasses.replace(s1_m_cfg, variant="full", dynamics_mode="finite_kappa"))
    full_s1.fit_fold(s1_train, s1_val, sim_tokens, sim_features, s1_pca, dm_concentration=b1_s1.dm_concentration_, seed=int(seed) + 1)

    perm_s1_tr = permute_features_stratified(s1_train, sim_tokens, sim_features, seed=int(seed) + 101)
    perm_s1_va = permute_features_stratified(s1_val, sim_tokens, sim_features, seed=int(seed) + 202)
    a2_s1 = SeqCoordODE(dataclasses.replace(s1_m_cfg, variant="A2_shuffled", dynamics_mode="finite_kappa"))
    a2_s1.fit_fold(
        s1_train,
        s1_val,
        sim_tokens,
        {**perm_s1_tr, **perm_s1_va},
        s1_pca,
        dm_concentration=b1_s1.dm_concentration_,
        seed=int(seed) + 2,
    )

    def _eval_s1_subset(recs: Sequence[GeneCohortRecord]) -> dict[str, object]:
        p_b0 = {r.gene_id: b0_s1.predict_gene(r, fold=0) for r in recs}
        p_b1 = {r.gene_id: b1_s1.predict_gene(r, sim_features[r.gene_id], fold=0) for r in recs}
        p_full = {r.gene_id: full_s1.predict_gene(r, sim_tokens[r.gene_id], sim_features[r.gene_id], fold=0) for r in recs}
        p_a2 = {r.gene_id: a2_s1.predict_gene(r, sim_tokens[r.gene_id], sim_features[r.gene_id], fold=0) for r in recs}
        vs_b1 = paired_gene_bootstrap(
            recs, p_full, p_b1, b0_preds=p_b0, candidate_name="SeqCoordODE_full", reference_name="B1",
            dm_concentration=b1_s1.dm_concentration_, cfg=s1_b_cfg,
        )["combined"]
        vs_a2 = paired_gene_bootstrap(
            recs, p_full, p_a2, b0_preds=p_b0, candidate_name="SeqCoordODE_full", reference_name="A2_shuffled",
            dm_concentration=b1_s1.dm_concentration_, cfg=s1_b_cfg,
        )["combined"]
        return {
            "n_genes": len(recs),
            "full_vs_b1_delta_mn_ll": float(vs_b1.delta_multinomial_ll_per_read),
            "full_vs_b1_ci95": list(vs_b1.ci95_multinomial_ll_per_read),
            "full_vs_a2_delta_mn_ll": float(vs_a2.delta_multinomial_ll_per_read),
            "full_vs_a2_ci95": list(vs_a2.ci95_multinomial_ll_per_read),
            "beats_a2": bool(vs_a2.passes_strictly_positive_ll),
        }

    s1_planted_eval = _eval_s1_subset(s1_test_planted)
    s1_neg_eval = _eval_s1_subset(s1_test_neg)

    # ---- S2: Multi-horizon 3-day vs 5-day vs 9-day curved 2D c(t) with finite kappa*=0.6 vs inf ----
    schedules: dict[str, tuple[float, ...]] = {
        "3_day": (0.0, 3.0, 5.0),
        "5_day": (0.0, 1.0, 2.0, 3.0, 5.0),
        "9_day": (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0),
    }
    kappa_true = 0.6
    n_s2_genes = 24
    s2_results: dict[str, object] = {}

    def _s2_forcing(t_val: float) -> np.ndarray:
        c1 = math.sin(math.pi * t_val / 10.0)
        c2 = 0.6 * (1.0 - math.cos(math.pi * t_val / 5.0))
        return np.array([c1, c2], dtype=np.float64)

    def _integrate_linear_ode_1d(times_arr: np.ndarray, u_star_fn, kappa_val: float) -> np.ndarray:
        """Exact fine-grid RK4 integration of du/dt = -kappa * (u - u*(t)), u(0) = u*(0)."""
        t_end = float(times_arr[-1])
        n_sub = max(160, int(round(t_end * 40)))
        t_fine = np.linspace(0.0, t_end, n_sub + 1)
        u_cur = float(u_star_fn(0.0))
        u_fine = np.empty_like(t_fine)
        u_fine[0] = u_cur
        for i in range(n_sub):
            dt = float(t_fine[i + 1] - t_fine[i])
            if math.isinf(kappa_val):
                u_cur = float(u_star_fn(float(t_fine[i + 1])))
            else:
                t0_i = float(t_fine[i])
                k1 = -kappa_val * (u_cur - float(u_star_fn(t0_i)))
                k2 = -kappa_val * ((u_cur + 0.5 * dt * k1) - float(u_star_fn(t0_i + 0.5 * dt)))
                k3 = -kappa_val * ((u_cur + 0.5 * dt * k2) - float(u_star_fn(t0_i + 0.5 * dt)))
                k4 = -kappa_val * ((u_cur + dt * k3) - float(u_star_fn(t0_i + dt)))
                u_cur = u_cur + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            u_fine[i + 1] = u_cur
        return np.interp(times_arr, t_fine, u_fine)

    eval_interp_times = np.array([2.0, 4.0], dtype=np.float64)
    for sched_name, obs_times in schedules.items():
        obs_arr = np.asarray(obs_times, dtype=np.float64)
        full_grid = np.unique(np.concatenate([obs_arr, eval_interp_times]))
        obs_idx = [int(np.where(full_grid == t)[0][0]) for t in obs_arr]
        interp_idx = [int(np.where(full_grid == t)[0][0]) for t in eval_interp_times]

        fin_maes: list[float] = []
        inst_maes: list[float] = []
        fin_interp_maes: list[float] = []
        inst_interp_maes: list[float] = []
        kappa_hats: list[float] = []

        for _g in range(n_s2_genes):
            w_g = rng.normal(0.0, 1.5, size=(2,))

            def _u_star(tv: float, w: np.ndarray = w_g) -> float:
                return float(np.dot(w, _s2_forcing(tv)))

            u_true_all = _integrate_linear_ode_1d(full_grid, _u_star, kappa_true)
            u_obs = u_true_all[obs_idx] + rng.normal(0.0, 0.08, size=obs_arr.shape)

            # Fit instantaneous (w only, kappa = inf) via OLS on forcing at obs_arr
            c_obs = np.stack([_s2_forcing(float(t)) for t in obs_arr], axis=0)
            w_inst, *_ = np.linalg.lstsq(c_obs, u_obs, rcond=None)
            c_all = np.stack([_s2_forcing(float(t)) for t in full_grid], axis=0)
            u_inst_all = c_all @ w_inst
            inst_maes.append(float(np.mean(np.abs(u_inst_all[obs_idx] - u_true_all[obs_idx]))))
            inst_interp_maes.append(float(np.mean(np.abs(u_inst_all[interp_idx] - u_true_all[interp_idx]))))

            # Fit finite kappa + w jointly over a bounded kappa grid (exact conditional OLS for w!)
            best_loss = float("inf")
            best_u_all = u_inst_all
            best_k = float("inf")
            for k_cand in (0.2, 0.4, 0.6, 0.8, 1.2, 2.0, 4.0):
                b0 = _integrate_linear_ode_1d(full_grid, lambda tv: float(_s2_forcing(tv)[0]), k_cand)
                b1 = _integrate_linear_ode_1d(full_grid, lambda tv: float(_s2_forcing(tv)[1]), k_cand)
                basis = np.column_stack([b0, b1])
                w_cand, *_ = np.linalg.lstsq(basis[obs_idx], u_obs, rcond=None)
                pred_all = basis @ w_cand
                loss = float(np.mean((pred_all[obs_idx] - u_obs) ** 2))
                if loss < best_loss:
                    best_loss = loss
                    best_u_all = pred_all
                    best_k = k_cand
            fin_maes.append(float(np.mean(np.abs(best_u_all[obs_idx] - u_true_all[obs_idx]))))
            fin_interp_maes.append(float(np.mean(np.abs(best_u_all[interp_idx] - u_true_all[interp_idx]))))
            kappa_hats.append(best_k)

        s2_results[sched_name] = {
            "obs_times": list(obs_times),
            "n_genes": n_s2_genes,
            "kappa_true": kappa_true,
            "kappa_hat_median": float(np.median(kappa_hats)),
            "finite_kappa_obs_mae": float(np.mean(fin_maes)),
            "instantaneous_obs_mae": float(np.mean(inst_maes)),
            "finite_kappa_interp_mae": float(np.mean(fin_interp_maes)),
            "instantaneous_interp_mae": float(np.mean(inst_interp_maes)),
            "interp_mae_gain_finite_over_inst": float(np.mean(inst_interp_maes) - np.mean(fin_interp_maes)),
        }

    # ---- S3: Vocabulary dropout integrity & hidden-isoform recovery summary ----
    s3_recs = multi_records[: min(len(multi_records), 200)]
    max_count_diff = 0.0
    max_center_abs = 0.0
    artifact_preserved = True
    rank_ok = True
    s3_mod_aes: list[float] = []
    s3_per_aes: list[float] = []
    s3_preds_all: list[float] = []
    s3_trues_all: list[float] = []

    for rec in s3_recs:
        gid = rec.gene_id
        drop_idx = _select_deterministic_dropout_idx(rec)
        rec_p, tok_p, feat_p, true_unk = apply_vocabulary_dropout_eval(
            rec,
            tokenizations[gid],
            features[gid],
            dropped_isoform_idx=drop_idx,
        )
        max_count_diff = max(
            max_count_diff,
            float(np.max(np.abs(rec_p.token_counts.sum(axis=1) - rec.token_counts.sum(axis=1)))),
        )
        max_center_abs = max(
            max_center_abs,
            float(np.max(np.abs(feat_p.tier0a_centered.mean(axis=0)))),
            float(np.max(np.abs(feat_p.tier0b_iso_centered.mean(axis=0)))),
        )
        if not np.array_equal(rec_p.unk_artifact_counts, rec.unk_artifact_counts):
            artifact_preserved = False
        if not (1 + len(tok_p.active_site_indices) + len(tok_p.active_pairs) == tok_p.design_rank <= len(rec_p.isoform_ids)):
            rank_ok = False

        pred_p = full_s1.predict_gene(rec_p, tok_p, feat_p, fold=0)
        b1_p = b1_s1.predict_gene(rec_p, feat_p, fold=0)
        mod_u = np.array([float(pred_p.pi_day3[-1]), float(pred_p.pi_day5[-1])], dtype=np.float64)
        per_u = np.array([float(b1_p.pi_day3[-1]), float(b1_p.pi_day5[-1])], dtype=np.float64)
        s3_mod_aes.append(float(np.mean(np.abs(mod_u - true_unk))))
        s3_per_aes.append(float(np.mean(np.abs(per_u - true_unk))))
        s3_preds_all.extend(mod_u.tolist())
        s3_trues_all.extend(true_unk.tolist())

    s3_summary = {
        "n_eval_genes": len(s3_recs),
        "max_count_diff": max_count_diff,
        "max_center_abs": max_center_abs,
        "artifact_preserved": artifact_preserved,
        "design_rank_invariant_ok": rank_ok,
        "s3_model_unk_mae": float(np.mean(s3_mod_aes)) if s3_mod_aes else 0.0,
        "s3_persistence_unk_mae": float(np.mean(s3_per_aes)) if s3_per_aes else 0.0,
        "s3_delta_mae": float(np.mean(s3_mod_aes) - np.mean(s3_per_aes)) if s3_mod_aes else 0.0,
        "s3_pearson_r": _safe_pearson_r(np.asarray(s3_preds_all), np.asarray(s3_trues_all)),
    }

    return {
        "seed": int(seed),
        "s1": {
            "planted": s1_planted_eval,
            "negative_control": s1_neg_eval,
        },
        "s2": s2_results,
        "s3": s3_summary,
    }


# ---------------------------------------------------------------------------
# 6. Testbed A Gene Family Builder (Endpoint-Matched 2x2 MXE, Delta J_capture = 0)
# ---------------------------------------------------------------------------


def _plant_motif(seq_chars: list[str], pos: int, motif: str) -> None:
    if 0 <= pos and pos + len(motif) <= len(seq_chars):
        seq_chars[pos : pos + len(motif)] = list(motif)


def build_testbed_a_gene_family(
    n_genes: int,
    *,
    intervening_exonic_nt: Literal[563, 1518] = 563,
    grammar_mode: Literal[
        "planted_motif",
        "no_signal_control",
        "misspecified_higher_order",
    ] = "planted_motif",
    seed: int = 0,
) -> list[dict[str, object]]:
    """Construct endpoint-matched 4-isoform `(00, 10, 01, 11)` synthetic architectures + sequences."""
    if isinstance(n_genes, bool) or not isinstance(n_genes, int) or n_genes < 1:
        raise ValueError(f"n_genes must be a positive integer, got {n_genes!r}.")
    if intervening_exonic_nt not in (563, 1518):
        raise ValueError(f"intervening_exonic_nt must be 563 or 1518, got {intervening_exonic_nt!r}.")
    if grammar_mode not in ("planted_motif", "no_signal_control", "misspecified_higher_order"):
        raise ValueError(f"Unsupported grammar_mode {grammar_mode!r}.")

    rng = np.random.default_rng(int(seed))
    tokenizer = SplicingTokenizer()
    genes_out: list[dict[str, object]] = []

    # Endpoint-matched 2x2 MXE architecture:
    # Exon 1: [1000, 1400) (400 nt)
    # Site 1 (MXE, intron [1400, 2320)): choice_0=[1600, 1720) (120 nt), choice_1=[2000, 2120) (120 nt)
    # Exon 2 (constitutive intervening): [2320, 2320 + intervening_exonic_nt)
    # Site 2 (MXE, intron [x2, x2 + 920)): choice_0=[x2+200, x2+320) (120 nt), choice_1=[x2+600, x2+720) (120 nt)
    # Exon 3: [x2 + 920, x2 + 1320) (400 nt)
    x2 = 2320 + int(intervening_exonic_nt)
    contig_len = x2 + 2000
    ex_up = (1000, 1400)
    s1_c0, s1_c1 = (1600, 1720), (2000, 2120)
    ex_mid = (2320, x2)
    s2_c0, s2_c1 = (x2 + 200, x2 + 320), (x2 + 600, x2 + 720)
    ex_dn = (x2 + 920, x2 + 1320)

    patterns = ((0, 0), (1, 0), (0, 1), (1, 1))
    suffixes = ("00", "10", "01", "11")

    for g_idx in range(n_genes):
        gene_id = f"TESTBED_A_{grammar_mode}_{intervening_exonic_nt}_G{g_idx:04d}"
        chrom = f"chrSim{g_idx % 5 + 1}"
        seq_chars = _DNA_BASES[rng.integers(0, 4, size=contig_len)].tolist()

        # Plant canonical GT donors and AG acceptors at all splice junctions
        for _ex_s, ex_e in (ex_up, s1_c0, s1_c1, ex_mid, s2_c0, s2_c1):
            _plant_motif(seq_chars, ex_e, "GT")
        for ex_s, _ex_e in (s1_c0, s1_c1, ex_mid, s2_c0, s2_c1, ex_dn):
            _plant_motif(seq_chars, ex_s - 2, "AG")

        sign1 = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0
        sign2 = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0
        sign3 = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0

        if grammar_mode == "planted_motif":
            # Enrich RBFOX (TGCATG) in downstream intron of selected Site-1 choice & NOVA (TCAT) at Site-2 choice
            target_s1 = s1_c1 if sign1 > 0 else s1_c0
            target_s2 = s2_c1 if sign2 > 0 else s2_c0
            for offset in (18, 38, 58, 78, 98):
                _plant_motif(seq_chars, target_s1[1] + offset, "TGCATG")
                _plant_motif(seq_chars, target_s2[1] + offset, "TCAT")
            true_h_delta = np.array([0.8 * sign1, 0.8 * sign2], dtype=np.float64)
            true_j_delta = float(2.5 * sign1 * sign2)
        elif grammar_mode == "no_signal_control":
            # No motif planting; true effects are independent of sequence
            true_h_delta = np.array([0.8 * sign1, 0.8 * sign2], dtype=np.float64)
            true_j_delta = float(2.5 * sign1 * sign2)
        else:
            # Misspecified higher-order: plant motifs with sign1, sign2, but true J depends on hidden sign3 XOR
            target_s1 = s1_c1 if sign1 > 0 else s1_c0
            target_s2 = s2_c1 if sign2 > 0 else s2_c0
            for offset in (18, 42, 66):
                _plant_motif(seq_chars, target_s1[1] + offset, "TGCATG")
                _plant_motif(seq_chars, target_s2[1] + offset, "TCAT")
            true_h_delta = np.array([0.8 * sign1 * sign3, 0.8 * sign2 * sign3], dtype=np.float64)
            true_j_delta = float(2.5 * sign1 * sign2 * sign3)

        genomic_seq = "".join(seq_chars)
        fasta = IndexedFasta.from_dict({chrom: genomic_seq})

        structures: list[TranscriptStructure] = []
        isoforms: list[Isoform] = []
        sqanti_rows: dict[str, dict[str, str]] = {}

        for (b1, b2), suf in zip(patterns, suffixes, strict=True):
            tx_id = f"{gene_id}_TX{suf}"
            exons0 = (
                ex_up,
                s1_c1 if b1 == 1 else s1_c0,
                ex_mid,
                s2_c1 if b2 == 1 else s2_c0,
                ex_dn,
            )
            structures.append(
                TranscriptStructure(
                    transcript_id=tx_id,
                    gene_id=gene_id,
                    chrom=chrom,
                    strand="+",
                    exons=exons0,
                )
            )
            tx_seq = "".join(genomic_seq[s0:e0] for s0, e0 in exons0)
            # readsim.Isoform uses 1-based inclusive exons
            exons1 = tuple((s0 + 1, e0) for s0, e0 in exons0)
            isoforms.append(Isoform(transcript_id=tx_id, strand="+", exons=exons1, sequence=tx_seq))
            tx_len = len(tx_seq)
            sqanti_rows[tx_id] = {
                "isoform": tx_id,
                "length": str(tx_len),
                "exons": str(len(exons0)),
                "structural_category": "full-splice_match",
                "coding": "coding",
                "CDS_length": str(tx_len - 200),
                "CDS_start": "101",
                "CDS_end": str(tx_len - 100),
                "predicted_NMD": "FALSE",
                "within_CAGE_peak": "TRUE",
                "within_polyA_site": "TRUE",
                "polyA_motif_found": "TRUE",
                "filter_result": "Isoform",
            }

        tok = tokenizer.tokenize_gene(structures)
        # Build a placeholder Day-0 record so GeneFeatureBundle can be assembled cleanly
        dummy_counts = np.full((9, 4), 25.0, dtype=np.float64)
        rec = GeneCohortRecord(
            gene_id=gene_id,
            chrom=chrom,
            strand="+",
            split="development",
            m2_split="none",
            is_encoder_train_excluded=False,
            isoform_ids=tuple(s.transcript_id for s in structures),
            has_unk=False,
            token_names=tuple(s.transcript_id for s in structures),
            u_transcript_ids=(),
            token_counts=dummy_counts,
            unk_artifact_counts=np.zeros((9,), dtype=np.float64),
            unk_isoform_counts=np.zeros((9,), dtype=np.float64),
            day0_pooled_counts=dummy_counts[0:3, :].sum(axis=0),
            day0_unk_artifact_count=0.0,
            day0_unk_isoform_count=0.0,
            day0_oov_observed_tx_count=0,
            targets_masked=False,
        )
        feat = build_gene_feature_bundle(rec, tok, structures, sqanti_rows, fasta)
        fasta.close()

        # True Day (0, 3, 5) phi targets: Day 0 centered at (0, 0, +true_j_delta), flipping at Day 5
        true_phi_targets = np.array(
            [
                [0.0, 0.0, true_j_delta],
                [0.5 * true_h_delta[0], 0.5 * true_h_delta[1], 0.0],
                [true_h_delta[0], true_h_delta[1], -true_j_delta],
            ],
            dtype=np.float64,
        )
        genes_out.append(
            {
                "gene_id": gene_id,
                "chrom": chrom,
                "intervening_exonic_nt": int(intervening_exonic_nt),
                "grammar_mode": grammar_mode,
                "isoforms": tuple(isoforms),
                "structures": tuple(structures),
                "tokenization": tok,
                "features": feat,
                "true_h_delta": true_h_delta,
                "true_j_delta": true_j_delta,
                "true_phi_targets": true_phi_targets,
                "isoform_lengths": tuple(iso.length for iso in isoforms),
            }
        )

    return genes_out


# ---------------------------------------------------------------------------
# 7. Testbed A Coordination Benchmark (2A, 2B-1/2B-2, 2D/2E, Zero-Bridge; M8-S5)
# ---------------------------------------------------------------------------


_GRAMMAR_SEED_OFFSET: dict[str, int] = {
    "planted_motif": 101,
    "no_signal_control": 202,
    "misspecified_higher_order": 303,
}


def _oracle_row_cached(
    cache: dict[tuple[int, int, int], np.ndarray],
    gene_obj: Gene,
    read_model: ReadModel,
    k_idx: int,
    start: int,
    end: int,
) -> np.ndarray:
    """Return exact `oracle_row` memoized by `(isoform_idx, start, end)` for fixed `(gene_obj, read_model)`."""
    key = (k_idx, start, end)
    cached = cache.get(key)
    if cached is not None:
        return cached
    iso = gene_obj.isoforms[k_idx]
    row = np.asarray(oracle_row(gene_obj, iso.genomic_positions(start, end), read_model), dtype=np.float64)
    cache[key] = row
    return row


def _simulate_2x2_oracle_records(
    rng: np.random.Generator,
    gene_obj: Gene,
    read_model: ReadModel,
    times: Sequence[float],
    replicates: int,
    depth: int,
    phi_by_time: np.ndarray,
    *,
    sigma_marg: float = 0.0,
    sigma_j: float = 0.0,
    span_cache: dict[tuple[int, int, int], np.ndarray] | None = None,
) -> tuple[list[ReadLikelihoods], np.ndarray]:
    """Simulate canonical 2x2 reads and exact oracle likelihoods across `(times, replicates)`."""
    end_gap_pmf = read_model.end_gap_pmf()
    cache = span_cache if span_cache is not None else {}
    records: list[ReadLikelihoods] = []
    pi_true_samples: list[np.ndarray] = []

    for t_idx, t_val in enumerate(times):
        for rep in range(1, replicates + 1):
            phi_s = phi_by_time[t_idx].copy()
            if sigma_marg > 0.0:
                phi_s[0] += float(rng.normal(0.0, sigma_marg))
                phi_s[1] += float(rng.normal(0.0, sigma_marg))
            if sigma_j > 0.0:
                phi_s[2] += float(rng.normal(0.0, sigma_j))
            pi_s = _phi_to_pi_2x2(phi_s)
            pi_true_samples.append(pi_s)

            n_reads = max(1, int(rng.poisson(depth)))
            iso_draws = rng.choice(4, size=n_reads, p=pi_s)
            end_gaps = rng.choice(end_gap_pmf.size, size=n_reads, p=end_gap_pmf)
            x_truncs = rng.geometric(1.0 / read_model.truncation_mean, size=n_reads)
            fuzz_draws = rng.integers(0, read_model.five_prime_fuzz + 1, size=n_reads)
            rows = np.empty((n_reads, 4), dtype=np.float64)
            for r_i in range(n_reads):
                k = int(iso_draws[r_i])
                iso_len = gene_obj.isoforms[k].length
                e = iso_len - int(end_gaps[r_i])
                x = int(x_truncs[r_i])
                start = (e - x) if x < e else int(fuzz_draws[r_i])
                rows[r_i] = _oracle_row_cached(cache, gene_obj, read_model, k, start, e)
            sample_id = f"d{int(round(t_val))}_r{rep}"
            records.append(
                ReadLikelihoods(
                    gene_id=gene_obj.gene_id,
                    sample_id=sample_id,
                    time=float(t_val),
                    replicate=rep,
                    a=sp.csr_array(rows),
                )
            )
    return records, np.stack(pi_true_samples, axis=0)


def _extract_phase1_pair_features(gene_entry: Mapping[str, object]) -> np.ndarray:
    """Extract compact 2-site sequence feature vector from `GeneFeatureBundle.site_motif_delta`."""
    feat: GeneFeatureBundle = gene_entry["features"]  # type: ignore[assignment]
    d0 = feat.site_motif_delta[0]  # (24,)
    d1 = feat.site_motif_delta[1]  # (24,)
    # Focus on intronic RBP motif densities (indices 10..15) for pairwise coupling + full deltas for h
    rbp0 = d0[10:15]
    rbp1 = d1[10:15]
    outer_rbp = np.outer(rbp0, rbp1).ravel()
    return np.concatenate([np.array([1.0]), d0, d1, outer_rbp])


def _fit_phase1_prior(
    train_genes: Sequence[Mapping[str, object]],
    val_genes: Sequence[Mapping[str, object]],
) -> np.ndarray:
    """Fit ridge regression Phase-1 sequence prior mapping site features -> `(3, 3)` `prior_phi_star`."""
    x_tr = np.stack([_extract_phase1_pair_features(g) for g in train_genes], axis=0)
    y_tr = np.stack([np.asarray(g["true_phi_targets"], dtype=np.float64).ravel() for g in train_genes], axis=0)
    x_va = np.stack([_extract_phase1_pair_features(g) for g in val_genes], axis=0)
    y_va = np.stack([np.asarray(g["true_phi_targets"], dtype=np.float64).ravel() for g in val_genes], axis=0)

    d = x_tr.shape[1]
    eye = np.eye(d, dtype=np.float64)
    eye[0, 0] = 0.0  # unpenalized intercept
    best_w = np.zeros((d, 9), dtype=np.float64)
    best_mse = float("inf")
    for lam in (1e-2, 1e-1, 1.0, 10.0, 100.0):
        w = np.linalg.solve(x_tr.T @ x_tr + lam * eye, x_tr.T @ y_tr)
        mse = float(np.mean((x_va @ w - y_va) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_w = w
    return best_w


def _run_lrt_2b_null_vs_alt(
    packed,
    times: np.ndarray,
    *,
    null_mode: Literal["independent_choice", "constant_association"],
    deviation_mode: Literal["shared_J", "full_contrast"],
    kappa: float,
    lam_marg: float,
    lam_j: float,
    max_iter: int = 40,
) -> tuple[float, np.ndarray]:
    """Fit nested null vs. `coord_3d` alt (warm-started at null MLE) and return `(2 * delta_ll, pi_null)`."""
    m_null = SingleGeneCoordModel(times, mode=null_mode, kappa=kappa)
    obj_null = CenteredJointObjective(
        packed,
        m_null,
        deviation_mode=deviation_mode,
        lam_marg=lam_marg,
        lam_j=lam_j,
    )
    r_null = run_lbfgs(obj_null, max_iter=max_iter, max_eval=max_iter + 40)

    m_alt = SingleGeneCoordModel(times, mode="coord_3d", kappa=kappa)
    obj_alt = CenteredJointObjective(
        packed,
        m_alt,
        deviation_mode=deviation_mode,
        lam_marg=lam_marg,
        lam_j=lam_j,
    )
    with torch.no_grad():
        assert m_alt._raw_h is not None and m_alt._raw_j is not None and m_null._raw_h is not None
        m_alt._raw_h.copy_(m_null._raw_h)
        if null_mode == "independent_choice":
            m_alt._raw_j.zero_()
        else:
            assert m_null._raw_j0 is not None
            m_alt._raw_j.copy_(m_null._raw_j0.expand_as(m_alt._raw_j))
        if deviation_mode == "shared_J":
            assert obj_alt._raw_delta_h is not None and obj_null._raw_delta_h is not None
            obj_alt._raw_delta_h.copy_(obj_null._raw_delta_h)
        else:
            assert obj_alt._raw_u is not None and obj_null._raw_u is not None
            obj_alt._raw_u.copy_(obj_null._raw_u)
        pi_null = obj_null.log_pi().exp().cpu().numpy().astype(np.float64, copy=True)

    r_alt = run_lbfgs(obj_alt, max_iter=max_iter, max_eval=max_iter + 40)
    lr_stat = max(0.0, 2.0 * float(r_null.value - r_alt.value))
    return lr_stat, pi_null


def _init_cal_worker() -> None:
    """Pin PyTorch intra-op threads to 1 inside calibration worker processes on macOS CPU."""
    torch.set_num_threads(1)


def _calibrate_2b_single_seed(args: tuple[object, ...]) -> tuple[int, float, float]:
    """Run one observed + `n_bootstrap` parametric-bootstrap LRT seed for `2B-1`/`2B-2`."""
    (
        seed_seq_entropy,
        cal_gene_obj,
        cal_rm,
        times,
        depth,
        phi_ctrl,
        null_mode,
        dev_mode,
        kappa,
        lam_marg,
        lam_j,
        n_bootstrap,
    ) = args
    rng_local = np.random.default_rng(seed_seq_entropy)
    span_cache: dict[tuple[int, int, int], np.ndarray] = {}
    end_gap_pmf = cal_rm.end_gap_pmf()

    recs, _ = _simulate_2x2_oracle_records(
        rng_local,
        cal_gene_obj,
        cal_rm,
        times,
        3,
        int(depth),
        phi_ctrl,
        sigma_marg=0.35,
        span_cache=span_cache,
    )
    packed = pack_gene(recs)
    lr_obs, pi_null = _run_lrt_2b_null_vs_alt(
        packed,
        times,
        null_mode=null_mode,  # type: ignore[arg-type]
        deviation_mode=dev_mode,  # type: ignore[arg-type]
        kappa=float(kappa),
        lam_marg=float(lam_marg),
        lam_j=float(lam_j),
        max_iter=40,
    )

    boot_ge = 0
    for _b in range(int(n_bootstrap)):
        b_recs: list[ReadLikelihoods] = []
        for s_i, rec_s in enumerate(recs):
            n_r = rec_s.n_reads
            draws = rng_local.choice(4, size=n_r, p=pi_null[s_i])
            end_gaps = rng_local.choice(end_gap_pmf.size, size=n_r, p=end_gap_pmf)
            x_truncs = rng_local.geometric(1.0 / cal_rm.truncation_mean, size=n_r)
            fuzz_draws = rng_local.integers(0, cal_rm.five_prime_fuzz + 1, size=n_r)
            b_rows = np.empty((n_r, 4), dtype=np.float64)
            for r_i in range(n_r):
                k = int(draws[r_i])
                iso_len = cal_gene_obj.isoforms[k].length
                e = iso_len - int(end_gaps[r_i])
                x = int(x_truncs[r_i])
                start = (e - x) if x < e else int(fuzz_draws[r_i])
                b_rows[r_i] = _oracle_row_cached(span_cache, cal_gene_obj, cal_rm, k, start, e)
            b_recs.append(
                ReadLikelihoods(
                    gene_id=rec_s.gene_id,
                    sample_id=rec_s.sample_id,
                    time=rec_s.time,
                    replicate=rec_s.replicate,
                    a=sp.csr_array(b_rows),
                )
            )
        b_packed = pack_gene(b_recs)
        lr_b, _ = _run_lrt_2b_null_vs_alt(
            b_packed,
            times,
            null_mode=null_mode,  # type: ignore[arg-type]
            deviation_mode=dev_mode,  # type: ignore[arg-type]
            kappa=float(kappa),
            lam_marg=float(lam_marg),
            lam_j=float(lam_j),
            max_iter=40,
        )
        if lr_b >= lr_obs - 1e-12:
            boot_ge += 1

    p_val = float(boot_ge + 1) / float(int(n_bootstrap) + 1)
    rejected = 1 if p_val <= 0.05 else 0
    return rejected, p_val, lr_obs


def run_testbed_a_coordination_benchmark(
    cfg: Mapping[str, object],
) -> dict[str, object]:
    """Execute `Testbed A` `Layer B` coordination (`2A`, `2B-1/2B-2`, `2D/2E`, zero-bridge) benchmark."""
    t0 = time.perf_counter()
    tb: Mapping[str, object] = cfg["testbed"] if "testbed" in cfg and isinstance(cfg["testbed"], Mapping) else cfg

    seed = int(tb.get("seed", 20261122))
    s_eval = int(tb.get("s_eval", 20))
    s_cal = int(tb.get("s_cal", 100))
    n_bootstrap = int(tb.get("n_bootstrap", 99))
    depths = [int(x) for x in tb.get("depths", [100, 300])]  # type: ignore[union-attr]
    trunc_means = [float(x) for x in tb.get("truncation_means_nt", [1000000.0, 2000.0, 1000.0, 500.0])]  # type: ignore[union-attr]
    intervening_nts = [int(x) for x in tb.get("intervening_exonic_nts", [563, 1518])]  # type: ignore[union-attr]
    n_p1_train = int(tb.get("phase1_n_train_genes", 48))
    n_p1_val = int(tb.get("phase1_n_val_genes", 12))
    kappa = float(tb.get("kappa", 1.0))
    lam_prior = float(tb.get("lam_prior", 1.0))
    lam_marg = float(tb.get("lam_marg", 5.5556))
    lam_j = float(tb.get("lam_j", 5.5556))

    times = np.array([0.0, 3.0, 5.0], dtype=np.float64)
    rng = np.random.default_rng(seed)

    # 1. Fit Phase-1 sequence priors for each grammar mode (deterministic seed offsets)
    phase1_weights: dict[str, np.ndarray] = {}
    for g_mode in ("planted_motif", "no_signal_control", "misspecified_higher_order"):
        fam = build_testbed_a_gene_family(
            n_p1_train + n_p1_val,
            intervening_exonic_nt=563,
            grammar_mode=g_mode,
            seed=seed + _GRAMMAR_SEED_OFFSET[g_mode],
        )
        phase1_weights[g_mode] = _fit_phase1_prior(fam[:n_p1_train], fam[n_p1_train:])

    # 2. Scenario 2A: Constant-marginal coordination flip (Psi_1 = Psi_2 = 0.5, J* flips +-2.5 -> -+2.5)
    coordination_grid: list[dict[str, object]] = []

    for inter_nt in intervening_nts:
        eval_fam = build_testbed_a_gene_family(
            max(1, s_eval),
            intervening_exonic_nt=inter_nt,  # type: ignore[arg-type]
            grammar_mode="planted_motif",
            seed=seed + 5000 + inter_nt,
        )
        for t_mean in trunc_means:
            rm = ReadModel(
                end_gap_decay=0.05,
                end_gap_max=80,
                truncation_mean=t_mean,
                five_prime_fuzz=25,
                polya_min=0,
                polya_max=0,
                rc_fraction=0.0,
                sub_rate=0.0,
                ins_rate=0.0,
                del_rate=0.0,
            )
            span_cache_cell: dict[tuple[int, int, int], np.ndarray] = {}
            for depth in depths:
                method_j_errs: dict[str, list[float]] = defaultdict(list)
                method_c_errs: dict[str, list[float]] = defaultdict(list)
                bridge_fracs: list[float] = []
                ker_j_rates: list[float] = []
                delta_ells: list[float] = []
                zb_ker_j_rates: list[float] = []
                zb_delta_ells: list[float] = []

                for s_idx in range(s_eval):
                    g_entry = eval_fam[s_idx % len(eval_fam)]
                    gene_obj = Gene(
                        gene_id=str(g_entry["gene_id"]),
                        seqid=str(g_entry["chrom"]),
                        isoforms=g_entry["isoforms"],  # type: ignore[arg-type]
                        depth=float(depth),
                    )
                    # Gene-specific planted constant-marginal forcing (+true_j_delta -> 0 -> -true_j_delta)
                    j_delta = float(g_entry["true_j_delta"])
                    phi_star_gene = np.array(
                        [[0.0, 0.0, j_delta], [0.0, 0.0, 0.0], [0.0, 0.0, -j_delta]],
                        dtype=np.float64,
                    )
                    phi_gene_true = (
                        SingleGeneCoordModel(
                            times,
                            mode="constant_marginal_1d",
                            kappa=kappa,
                            prior_phi_star=phi_star_gene,
                            freeze_trajectory=True,
                        )
                        .phi_trajectory()
                        .detach()
                        .cpu()
                        .numpy()
                    )
                    conc_gene_true = np.array(
                        [float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in phi_gene_true]
                    )

                    # Each gene has unique sequences, so pass a per-gene span cache
                    gene_cache = span_cache_cell if len(eval_fam) == 1 else {}
                    recs, _ = _simulate_2x2_oracle_records(
                        rng,
                        gene_obj,
                        rm,
                        times,
                        3,
                        depth,
                        phi_gene_true,
                        sigma_marg=0.15,
                        span_cache=gene_cache,
                    )
                    packed = pack_gene(recs)

                    # Diagnostics on Day-5 pooled reads
                    day5_a = np.concatenate([r.a.toarray() for r in recs[6:9]], axis=0)
                    diag = compute_gauss_newton_j_diagnostics(day5_a, phi_gene_true[2], n_grid=81)
                    bridge_fracs.append(diag.bridging_fraction)
                    ker_j_rates.append(1.0 if diag.ker_g_has_j_component else 0.0)
                    delta_ells.append(diag.delta_ell_prof)

                    # Explicit zero-bridge control across all 9 samples (A d == 0 identically)
                    zb_recs = [
                        ReadLikelihoods(
                            gene_id=r.gene_id,
                            sample_id=r.sample_id,
                            time=r.time,
                            replicate=r.replicate,
                            a=make_zero_bridge_likelihoods(r.a),
                        )
                        for r in recs
                    ]
                    zb_packed = pack_gene(zb_recs)
                    zb_a = np.concatenate([r.a.toarray() for r in zb_recs[6:9]], axis=0)
                    zb_diag = compute_gauss_newton_j_diagnostics(zb_a, phi_gene_true[2], n_grid=41)
                    zb_ker_j_rates.append(1.0 if zb_diag.ker_g_has_j_component else 0.0)
                    zb_delta_ells.append(zb_diag.delta_ell_prof)

                    # Read-only 1D and 3D
                    for m_label, m_mode in (("read_only_1d", "constant_marginal_1d"), ("read_only_3d", "coord_3d")):
                        mod = SingleGeneCoordModel(times, mode=m_mode, kappa=kappa)
                        res = fit_centered_joint(
                            packed, mod, deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80
                        )
                        j_hat = res.phi_traj[:, 2]
                        c_hat = np.array([float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in res.phi_traj])
                        method_j_errs[m_label].append(float(np.mean(np.abs(j_hat - phi_gene_true[:, 2]))))
                        method_c_errs[m_label].append(float(np.mean(np.abs(c_hat - conc_gene_true))))

                    # Leak-free Phase-2 priors (strictly from sequence x_feat, zero ground-truth peeking)
                    x_feat = _extract_phase1_pair_features(g_entry)
                    for g_mode in ("planted_motif", "no_signal_control", "misspecified_higher_order"):
                        prior_phi = (x_feat @ phase1_weights[g_mode]).reshape(3, 3)
                        mod_p2 = SingleGeneCoordModel(
                            times,
                            mode="coord_3d",
                            kappa=kappa,
                            prior_phi_star=prior_phi,
                            lam_prior=lam_prior,
                        )
                        res_p2 = fit_centered_joint(
                            packed, mod_p2, deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80
                        )
                        j_hat = res_p2.phi_traj[:, 2]
                        c_hat = np.array([float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in res_p2.phi_traj])
                        method_j_errs[f"phase2_{g_mode}"].append(float(np.mean(np.abs(j_hat - phi_gene_true[:, 2]))))
                        method_c_errs[f"phase2_{g_mode}"].append(float(np.mean(np.abs(c_hat - conc_gene_true))))

                    # Explicit zero-bridge fits: read-only vs. planted-motif vs. no-signal prior
                    mod_zb_ro = SingleGeneCoordModel(times, mode="coord_3d", kappa=kappa)
                    res_zb_ro = fit_centered_joint(
                        zb_packed, mod_zb_ro, deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80
                    )
                    j_zb_ro = res_zb_ro.phi_traj[:, 2]
                    c_zb_ro = np.array([float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in res_zb_ro.phi_traj])
                    method_j_errs["zero_bridge_read_only_3d"].append(
                        float(np.mean(np.abs(j_zb_ro - phi_gene_true[:, 2])))
                    )
                    method_c_errs["zero_bridge_read_only_3d"].append(
                        float(np.mean(np.abs(c_zb_ro - conc_gene_true)))
                    )
                    for g_mode in ("planted_motif", "no_signal_control"):
                        prior_zb = (x_feat @ phase1_weights[g_mode]).reshape(3, 3)
                        mod_zb_p2 = SingleGeneCoordModel(
                            times,
                            mode="coord_3d",
                            kappa=kappa,
                            prior_phi_star=prior_zb,
                            lam_prior=lam_prior,
                        )
                        res_zb_p2 = fit_centered_joint(
                            zb_packed, mod_zb_p2, deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80
                        )
                        j_zb = res_zb_p2.phi_traj[:, 2]
                        c_zb = np.array(
                            [float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in res_zb_p2.phi_traj]
                        )
                        method_j_errs[f"zero_bridge_phase2_{g_mode}"].append(
                            float(np.mean(np.abs(j_zb - phi_gene_true[:, 2])))
                        )
                        method_c_errs[f"zero_bridge_phase2_{g_mode}"].append(
                            float(np.mean(np.abs(c_zb - conc_gene_true)))
                        )

                row: dict[str, object] = {
                    "intervening_exonic_nt": inter_nt,
                    "truncation_mean_nt": t_mean,
                    "depth": depth,
                    "s_eval": s_eval,
                    "bridging_fraction_mean": float(np.mean(bridge_fracs)),
                    "ker_g_has_j_rate": float(np.mean(ker_j_rates)),
                    "delta_ell_prof_mean": float(np.mean(delta_ells)),
                    "zero_bridge_ker_g_has_j_rate": float(np.mean(zb_ker_j_rates)),
                    "zero_bridge_delta_ell_prof_max": float(np.max(zb_delta_ells)),
                }
                for m_name, errs in method_j_errs.items():
                    row[f"{m_name}_j_mae"] = float(np.mean(errs))
                    row[f"{m_name}_concordance_mae"] = float(np.mean(method_c_errs[m_name]))
                coordination_grid.append(row)

    # 3. Controls 2B-1 (J == 0) and 2B-2 (J == +1.5 constant) with marginal replicate noise sigma_marg = 0.35
    cal_fam = build_testbed_a_gene_family(1, intervening_exonic_nt=563, grammar_mode="planted_motif", seed=seed + 9001)
    cal_gene_obj = Gene(
        gene_id=str(cal_fam[0]["gene_id"]),
        seqid=str(cal_fam[0]["chrom"]),
        isoforms=cal_fam[0]["isoforms"],  # type: ignore[arg-type]
        depth=300.0,
    )
    cal_rm = ReadModel(
        end_gap_decay=0.05,
        end_gap_max=80,
        truncation_mean=2000.0,
        five_prime_fuzz=25,
        polya_min=0,
        polya_max=0,
        rc_fraction=0.0,
        sub_rate=0.0,
        ins_rate=0.0,
        del_rate=0.0,
    )
    phi_2b1 = (
        SingleGeneCoordModel(
            times,
            mode="independent_choice",
            kappa=kappa,
            prior_phi_star=np.array([[-0.6, 0.5, 0.0], [0.0, -0.2, 0.0], [0.7, -0.6, 0.0]], dtype=np.float64),
            freeze_trajectory=True,
        )
        .phi_trajectory()
        .detach()
        .cpu()
        .numpy()
    )
    phi_2b2 = (
        SingleGeneCoordModel(
            times,
            mode="constant_association",
            kappa=kappa,
            prior_phi_star=np.array([[-0.6, 0.5, 1.5], [0.0, -0.2, 1.5], [0.7, -0.6, 1.5]], dtype=np.float64),
            freeze_trajectory=True,
        )
        .phi_trajectory()
        .detach()
        .cpu()
        .numpy()
    )

    null_calibration: list[dict[str, object]] = []
    n_workers = min(8, os.cpu_count() or 1, max(1, s_cal))
    cell_idx = 0
    if n_workers > 1 and s_cal >= 4:
        with ProcessPoolExecutor(max_workers=n_workers, initializer=_init_cal_worker) as pool:
            for ctrl_name, phi_ctrl, null_mode in (
                ("2B-1_independent", phi_2b1, "independent_choice"),
                ("2B-2_constant_J", phi_2b2, "constant_association"),
            ):
                for depth in depths:
                    for dev_mode in ("shared_J", "full_contrast"):
                        cell_idx += 1
                        seed_seqs = np.random.SeedSequence([seed, 7700 + cell_idx]).spawn(s_cal)
                        tasks = [
                            (
                                ss,
                                cal_gene_obj,
                                cal_rm,
                                times,
                                depth,
                                phi_ctrl,
                                null_mode,
                                dev_mode,
                                kappa,
                                lam_marg,
                                lam_j,
                                n_bootstrap,
                            )
                            for ss in seed_seqs
                        ]
                        results_cell = list(pool.map(_calibrate_2b_single_seed, tasks))
                        rejects = sum(r[0] for r in results_cell)
                        p_vals = [r[1] for r in results_cell]
                        lr_obs_list = [r[2] for r in results_cell]
                        null_calibration.append(
                            {
                                "control": ctrl_name,
                                "depth": depth,
                                "deviation_mode": dev_mode,
                                "s_cal": s_cal,
                                "n_bootstrap": n_bootstrap,
                                "type1_error_at_0p05": float(rejects) / float(max(1, s_cal)),
                                "mean_lr_stat": float(np.mean(lr_obs_list)) if lr_obs_list else 0.0,
                                "median_p_value": float(np.median(p_vals)) if p_vals else 1.0,
                            }
                        )
    else:
        for ctrl_name, phi_ctrl, null_mode in (
            ("2B-1_independent", phi_2b1, "independent_choice"),
            ("2B-2_constant_J", phi_2b2, "constant_association"),
        ):
            for depth in depths:
                for dev_mode in ("shared_J", "full_contrast"):
                    cell_idx += 1
                    seed_seqs = np.random.SeedSequence([seed, 7700 + cell_idx]).spawn(s_cal)
                    results_cell = [
                        _calibrate_2b_single_seed(
                            (
                                ss,
                                cal_gene_obj,
                                cal_rm,
                                times,
                                depth,
                                phi_ctrl,
                                null_mode,
                                dev_mode,
                                kappa,
                                lam_marg,
                                lam_j,
                                n_bootstrap,
                            )
                        )
                        for ss in seed_seqs
                    ]
                    rejects = sum(r[0] for r in results_cell)
                    p_vals = [r[1] for r in results_cell]
                    lr_obs_list = [r[2] for r in results_cell]
                    null_calibration.append(
                        {
                            "control": ctrl_name,
                            "depth": depth,
                            "deviation_mode": dev_mode,
                            "s_cal": s_cal,
                            "n_bootstrap": n_bootstrap,
                            "type1_error_at_0p05": float(rejects) / float(max(1, s_cal)),
                            "mean_lr_stat": float(np.mean(lr_obs_list)) if lr_obs_list else 0.0,
                            "median_p_value": float(np.median(p_vals)) if p_vals else 1.0,
                        }
                    )

    # 4. Scenarios 2D (Regime R4, sigma_J = 0.35) & 2E (Regime R3, varying marginals + J flip)
    phi_2d_true = (
        SingleGeneCoordModel(
            times,
            mode="constant_marginal_1d",
            kappa=kappa,
            prior_phi_star=np.array([[0.0, 0.0, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, -2.5]], dtype=np.float64),
            freeze_trajectory=True,
        )
        .phi_trajectory()
        .detach()
        .cpu()
        .numpy()
    )
    phi_2e = (
        SingleGeneCoordModel(
            times,
            mode="coord_3d",
            kappa=kappa,
            prior_phi_star=np.array([[-0.7, 0.6, 2.0], [0.1, -0.1, 0.0], [0.8, -0.7, -2.0]], dtype=np.float64),
            freeze_trajectory=True,
        )
        .phi_trajectory()
        .detach()
        .cpu()
        .numpy()
    )
    sc_2d_shared_err: list[float] = []
    sc_2d_het_err: list[float] = []
    sc_2e_1d_err: list[float] = []
    sc_2e_3d_err: list[float] = []
    sc_cache: dict[tuple[int, int, int], np.ndarray] = {}

    for _s in range(max(1, min(s_eval, 10))):
        recs_2d, _ = _simulate_2x2_oracle_records(
            rng, cal_gene_obj, cal_rm, times, 3, 300, phi_2d_true, sigma_marg=0.15, sigma_j=0.35, span_cache=sc_cache
        )
        p_2d = pack_gene(recs_2d)
        r_sh = fit_centered_joint(
            p_2d, SingleGeneCoordModel(times, mode="coord_3d", kappa=kappa),
            deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80,
        )
        r_het = fit_centered_joint(
            p_2d, SingleGeneCoordModel(times, mode="coord_3d", kappa=kappa),
            deviation_mode="heterogeneous_r4", lam_marg=lam_marg, lam_j=lam_j, max_iter=80,
        )
        sc_2d_shared_err.append(float(np.mean(np.abs(r_sh.phi_traj[:, 2] - phi_2d_true[:, 2]))))
        sc_2d_het_err.append(float(np.mean(np.abs(r_het.phi_traj[:, 2] - phi_2d_true[:, 2]))))

        recs_2e, _ = _simulate_2x2_oracle_records(
            rng, cal_gene_obj, cal_rm, times, 3, 300, phi_2e, sigma_marg=0.15, span_cache=sc_cache
        )
        p_2e = pack_gene(recs_2e)
        r_1d = fit_centered_joint(
            p_2e, SingleGeneCoordModel(times, mode="constant_marginal_1d", kappa=kappa),
            deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80,
        )
        r_3d = fit_centered_joint(
            p_2e, SingleGeneCoordModel(times, mode="coord_3d", kappa=kappa),
            deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=80,
        )
        sc_2e_1d_err.append(float(np.mean(np.abs(r_1d.phi_traj[:, 2] - phi_2e[:, 2]))))
        sc_2e_3d_err.append(float(np.mean(np.abs(r_3d.phi_traj[:, 2] - phi_2e[:, 2]))))

    return {
        "seed": seed,
        "s_eval": s_eval,
        "s_cal": s_cal,
        "n_bootstrap": n_bootstrap,
        "coordination_grid": coordination_grid,
        "null_calibration": null_calibration,
        "scenarios_2d_2e": {
            "scenario_2d_shared_j_mae": float(np.mean(sc_2d_shared_err)),
            "scenario_2d_heterogeneous_r4_j_mae": float(np.mean(sc_2d_het_err)),
            "scenario_2e_1d_j_mae": float(np.mean(sc_2e_1d_err)),
            "scenario_2e_3d_j_mae": float(np.mean(sc_2e_3d_err)),
        },
        "timing_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 8. Step 3 / Step 3A Truncation Sensitivity (Safeguard M8-S1)
# ---------------------------------------------------------------------------


def _parse_oarfish_quant(path: Path) -> dict[str, float]:
    out: dict[str, float] = {}
    with open(path, encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            out[row["tname"]] = float(row["num_reads"])
    return out


def run_step3_truncation_sensitivity(
    cfg: Mapping[str, object],
) -> dict[str, object]:
    """Execute `Step 3 / Step 3A` alignment & `SpanTruncationModel` sensitivity (`Safeguard M8-S1`)."""
    t0 = time.perf_counter()
    tb: Mapping[str, object] = cfg["testbed"] if "testbed" in cfg and isinstance(cfg["testbed"], Mapping) else cfg
    paths_cfg: Mapping[str, object] = cfg["paths"] if "paths" in cfg and isinstance(cfg["paths"], Mapping) else {}

    seed = int(tb.get("seed", 20261122))
    depth = int(tb.get("step3_depth", 200))
    kappa = float(tb.get("kappa", 1.0))
    lam_marg = float(tb.get("lam_marg", 5.5556))
    lam_j = float(tb.get("lam_j", 5.5556))
    step3_truncs = [float(x) for x in tb.get("step3_truncation_means_nt", [2000.0, 500.0])]  # type: ignore[union-attr]

    out_root = Path(str(cfg.get("work_dir") or paths_cfg.get("output_dir") or "results/m8/testbed_a"))
    work_dir = out_root / "step3_work"
    work_dir.mkdir(parents=True, exist_ok=True)

    mm2_bin = shutil.which("minimap2")
    samtools_bin = shutil.which("samtools")
    oarfish_bin = shutil.which("oarfish")
    if mm2_bin is None or samtools_bin is None:
        return {
            "status": "blocked_missing_binaries",
            "minimap2_available": mm2_bin is not None,
            "samtools_available": samtools_bin is not None,
            "oarfish_available": oarfish_bin is not None,
            "stages": [],
        }

    fam = build_testbed_a_gene_family(1, intervening_exonic_nt=563, grammar_mode="planted_motif", seed=seed + 303)
    g_entry = fam[0]
    gene_id = str(g_entry["gene_id"])
    isoforms: tuple[Isoform, ...] = g_entry["isoforms"]  # type: ignore[assignment]
    gene_obj = Gene(gene_id=gene_id, seqid=str(g_entry["chrom"]), isoforms=isoforms, depth=float(depth))

    tx_fa = work_dir / "transcripts.fa"
    with open(tx_fa, "w", encoding="utf-8") as fh:
        for iso in isoforms:
            fh.write(f">{iso.transcript_id}\n{iso.sequence}\n")

    times = np.array([0.0, 3.0, 5.0], dtype=np.float64)
    phi_true = np.array([[0.0, 0.0, 2.5], [0.0, 0.0, 0.0], [0.0, 0.0, -2.5]], dtype=np.float64)
    conc_true = np.array([float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in phi_true])

    rng = np.random.default_rng(seed + 404)
    stage_rows: list[dict[str, object]] = []

    for trunc_mean in step3_truncs:
        rm = ReadModel(
            end_gap_decay=0.05,
            end_gap_max=80,
            truncation_mean=trunc_mean,
            five_prime_fuzz=25,
            polya_min=10,
            polya_max=40,
            rc_fraction=0.5,
            sub_rate=0.02,
            ins_rate=0.01,
            del_rate=0.01,
        )
        end_gap_pmf = rm.end_gap_pmf()
        tag = f"trunc_{int(round(trunc_mean))}"
        sub_dir = work_dir / tag
        sub_dir.mkdir(parents=True, exist_ok=True)

        oracle_recs: list[ReadLikelihoods] = []
        stage_recs: dict[str, list[ReadLikelihoods]] = {
            "stage1": [],
            "stage2_p1": [],
            "step3a_analytical": [],
            "step3a_empirical": [],
        }
        stage_fallback: dict[str, int] = {k: 0 for k in stage_recs}
        stage_zero_cov: dict[str, int] = {k: 0 for k in stage_recs}
        stage_emitted: dict[str, int] = {k: 0 for k in stage_recs}
        pi_true_samples: list[np.ndarray] = []
        oarfish_pi_errs: list[float] = []

        for t_idx, t_val in enumerate(times):
            for rep in range(1, 4):
                sample_id = f"{tag}_d{int(round(t_val))}_r{rep}"
                pi_s = _phi_to_pi_2x2(phi_true[t_idx])
                pi_true_samples.append(pi_s)

                n_reads = max(10, int(rng.poisson(depth)))
                iso_draws = rng.choice(4, size=n_reads, p=pi_s)
                fq_path = sub_dir / f"{sample_id}.fastq"
                ora_rows = np.empty((n_reads, 4), dtype=np.float64)
                with open(fq_path, "w", encoding="utf-8") as fq:
                    for r_i, k in enumerate(iso_draws):
                        iso = isoforms[int(k)]
                        end_gap = int(rng.choice(end_gap_pmf.size, p=end_gap_pmf))
                        e = iso.length - end_gap
                        x = int(rng.geometric(1.0 / rm.truncation_mean))
                        start = (e - x) if x < e else int(rng.integers(0, rm.five_prime_fuzz + 1))
                        ora_rows[r_i] = oracle_row(gene_obj, iso.genomic_positions(start, e), rm)

                        polya_len = int(rng.integers(rm.polya_min, rm.polya_max + 1))
                        template = iso.sequence[start:e] + "A" * polya_len
                        if float(rng.random()) < rm.rc_fraction:
                            template = template.translate(str.maketrans("ACGT", "TGCA"))[::-1]
                        seq_mut, _, _, _ = mutate(rng, template, rm)
                        if not seq_mut:
                            seq_mut = "ACGT" * 15
                        fq.write(f"@{sample_id}_r{r_i}\n{seq_mut}\n+\n{'I' * len(seq_mut)}\n")

                oracle_recs.append(
                    ReadLikelihoods(
                        gene_id=gene_id,
                        sample_id=sample_id,
                        time=float(t_val),
                        replicate=rep,
                        a=sp.csr_array(ora_rows),
                    )
                )

                bam_path = sub_dir / f"{sample_id}.bam"
                with subprocess.Popen(
                    [mm2_bin, *_MINIMAP2_ARGS, str(tx_fa), str(fq_path)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                ) as mm2_proc:
                    with subprocess.Popen(
                        [samtools_bin, "view", "-b", "-o", str(bam_path), "-"],
                        stdin=mm2_proc.stdout,
                        stderr=subprocess.DEVNULL,
                    ) as sam_proc:
                        assert mm2_proc.stdout is not None
                        mm2_proc.stdout.close()
                        sam_rc = sam_proc.wait()
                    mm2_rc = mm2_proc.wait()
                if sam_rc != 0 or mm2_rc != 0:
                    raise RuntimeError(f"minimap2/samtools failed on {sample_id}: rc=({mm2_rc}, {sam_rc}).")

                bam_aln = read_bam(bam_path, FilterSettings())
                train_reads = [r for r in bam_aln.reads if not is_withheld(r.name, split_seed=0)]
                tx_order = {tx: idx for idx, tx in enumerate(bam_aln.transcripts)}
                iso_idx_list = [tx_order[iso.transcript_id] for iso in isoforms]
                tx_gene = [gene_id] * len(bam_aln.transcripts)

                cov_s2 = CoverageModel.fit(train_reads, bam_aln.lengths)
                cov_s3_ana = SpanTruncationModel(bam_aln.lengths, rm, uncapped_end_gap_tail=True)
                cov_s3_emp = SpanTruncationModel.fit(train_reads, bam_aln.lengths, uncapped_end_gap_tail=True)

                for st_name, cov_model in (
                    ("stage1", None),
                    ("stage2_p1", cov_s2),
                    ("step3a_analytical", cov_s3_ana),
                    ("step3a_empirical", cov_s3_emp),
                ):
                    gl = gene_likelihoods(
                        bam_aln.reads,
                        {gene_id: iso_idx_list},
                        tx_gene,
                        sample_id=sample_id,
                        time=float(t_val),
                        replicate=rep,
                        coverage=cov_model,  # type: ignore[arg-type]
                        stage1_fallback=True,
                    )
                    stage_recs[st_name].append(gl.records[0])
                    stage_fallback[st_name] += int(gl.fallback_reads.get(gene_id, 0))
                    stage_zero_cov[st_name] += int(gl.leaks[gene_id].get("zero_coverage", 0))
                    stage_emitted[st_name] += int(gl.leaks[gene_id].get("reads", 0))

                if oarfish_bin is not None:
                    oar_prefix = sub_dir / f"{sample_id}.oarfish"
                    proc = subprocess.run(
                        [oarfish_bin, "-j", "1", "-a", str(bam_path), "-o", str(oar_prefix), "--model-truncation"],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    quant_file = sub_dir / f"{sample_id}.oarfish.quant"
                    if proc.returncode == 0 and quant_file.exists():
                        q_map = _parse_oarfish_quant(quant_file)
                        q_vec = np.array([q_map.get(iso.transcript_id, 0.0) for iso in isoforms], dtype=np.float64)
                        q_sum = float(q_vec.sum())
                        if q_sum > 0.0:
                            oarfish_pi_errs.append(float(np.mean(np.abs(q_vec / q_sum - pi_s))))

        pi_true_arr = np.stack(pi_true_samples, axis=0)
        all_stage_inputs: list[tuple[str, list[ReadLikelihoods], int, int, int]] = [
            ("oracle", oracle_recs, 0, 0, sum(r.n_reads for r in oracle_recs)),
            (
                "stage1",
                stage_recs["stage1"],
                stage_fallback["stage1"],
                stage_zero_cov["stage1"],
                stage_emitted["stage1"],
            ),
            (
                "stage2_p1",
                stage_recs["stage2_p1"],
                stage_fallback["stage2_p1"],
                stage_zero_cov["stage2_p1"],
                stage_emitted["stage2_p1"],
            ),
            (
                "step3a_analytical",
                stage_recs["step3a_analytical"],
                stage_fallback["step3a_analytical"],
                stage_zero_cov["step3a_analytical"],
                stage_emitted["step3a_analytical"],
            ),
            (
                "step3a_empirical",
                stage_recs["step3a_empirical"],
                stage_fallback["step3a_empirical"],
                stage_zero_cov["step3a_empirical"],
                stage_emitted["step3a_empirical"],
            ),
        ]

        for st_name, recs_list, n_fb, n_zc, n_em in all_stage_inputs:
            packed = pack_gene(recs_list)
            mod = SingleGeneCoordModel(times, mode="coord_3d", kappa=kappa)
            res = fit_centered_joint(packed, mod, deviation_mode="shared_J", lam_marg=lam_marg, lam_j=lam_j, max_iter=100)
            j_mae = float(np.mean(np.abs(res.phi_traj[:, 2] - phi_true[:, 2])))
            c_hat = np.array([float(_phi_to_pi_2x2(p)[0] + _phi_to_pi_2x2(p)[3]) for p in res.phi_traj])
            c_mae = float(np.mean(np.abs(c_hat - conc_true)))
            pi_mae = float(np.mean(np.abs(res.pi - pi_true_arr)))
            stage_rows.append(
                {
                    "truncation_mean_nt": trunc_mean,
                    "stage": st_name,
                    "n_reads_emitted": n_em,
                    "fallback_reads": n_fb,
                    "zero_coverage": n_zc,
                    "j_mae": j_mae,
                    "concordance_mae": c_mae,
                    "pi_mae": pi_mae,
                    "converged": bool(res.converged),
                }
            )

        if oarfish_pi_errs:
            stage_rows.append(
                {
                    "truncation_mean_nt": trunc_mean,
                    "stage": "oarfish_model_truncation",
                    "n_reads_emitted": stage_emitted["stage1"],
                    "fallback_reads": 0,
                    "zero_coverage": 0,
                    "j_mae": None,
                    "concordance_mae": None,
                    "pi_mae": float(np.mean(oarfish_pi_errs)),
                    "converged": True,
                }
            )

    return {
        "status": "ok",
        "minimap2_available": True,
        "samtools_available": True,
        "oarfish_available": oarfish_bin is not None,
        "stages": stage_rows,
        "timing_seconds": float(time.perf_counter() - t0),
    }


# ---------------------------------------------------------------------------
# 7. M09 Option B Lean Tier 0b Ablation & M10 Freeze Manifest (`M9-S2`, `M9-S5`)
# ---------------------------------------------------------------------------


def _aggregate_gate_g3_reports(g3_reports: Sequence[GateG3Report]) -> GateG3Report:
    """Aggregate worst-case `GateG3Report` across CV folds."""
    return GateG3Report(
        passed=all(r.passed for r in g3_reports),
        max_share_drift_vs_tight=float(max(r.max_share_drift_vs_tight for r in g3_reports)),
        max_label_swap_discrepancy=float(max(r.max_label_swap_discrepancy for r in g3_reports)),
        contraction_verified=all(r.contraction_verified for r in g3_reports),
        max_contraction_ratio_excess=float(max(r.max_contraction_ratio_excess for r in g3_reports)),
        site2_only_grad_j_abs=float(max(r.site2_only_grad_j_abs for r in g3_reports)),
        nfe_standard=int(max(r.nfe_standard for r in g3_reports)),
        nfe_tight=int(max(r.nfe_tight for r in g3_reports)),
    )


def _compute_gate_g4_for_model(
    dev_records: Sequence[GeneCohortRecord],
    model_oof_preds: Mapping[str, GeneForecastPrediction],
    s3_model_aes: Sequence[float],
    s3_pers_aes: Sequence[float],
    s3_pred_flat: Sequence[float],
    s3_true_flat: Sequence[float],
    baseline_cfg: BaselineFitConfig,
) -> GateG4Result:
    """Compute prespecified `Gate G4` (`UNK` MAE, `S3` recovery, & `D037` decomposition) for one model."""
    model_unk_aes = np.empty((len(dev_records),), dtype=np.float64)
    day0_unk_aes = np.empty((len(dev_records),), dtype=np.float64)
    for idx, rec in enumerate(dev_records):
        pred = model_oof_preds[rec.gene_id]
        if rec.has_unk:
            d0_tot = float(rec.day0_pooled_counts.sum())
            d0_u = float(rec.day0_pooled_counts[-1]) / d0_tot if d0_tot > 0.0 else 0.0
            d3_tot = float(rec.token_counts[3:6, :].sum())
            d5_tot = float(rec.token_counts[6:9, :].sum())
            obs3 = float(rec.token_counts[3:6, -1].sum()) / d3_tot if d3_tot > 0.0 else 0.0
            obs5 = float(rec.token_counts[6:9, -1].sum()) / d5_tot if d5_tot > 0.0 else 0.0
            p3 = float(pred.pi_day3[-1])
            p5 = float(pred.pi_day5[-1])
            model_unk_aes[idx] = 0.5 * (abs(p3 - obs3) + abs(p5 - obs5))
            day0_unk_aes[idx] = 0.5 * (abs(d0_u - obs3) + abs(d0_u - obs5))
        else:
            model_unk_aes[idx] = 0.0
            day0_unk_aes[idx] = 0.0

    model_unk_mae_all = float(np.mean(model_unk_aes))
    day0_unk_mae_all = float(np.mean(day0_unk_aes))
    delta_unk_mae, delta_unk_mae_ci95 = _paired_bootstrap_mean_diff(
        model_unk_aes - day0_unk_aes,
        n_bootstrap=baseline_cfg.n_bootstrap,
        seed=baseline_cfg.seed + 71,
    )
    unk_mae_beats_day0 = bool(delta_unk_mae < 0.0 and delta_unk_mae_ci95[1] < 0.0)

    s3_n = len(s3_model_aes)
    if s3_n > 0:
        s3_mod_arr = np.asarray(s3_model_aes, dtype=np.float64)
        s3_per_arr = np.asarray(s3_pers_aes, dtype=np.float64)
        s3_model_unk_mae = float(np.mean(s3_mod_arr))
        s3_persistence_unk_mae = float(np.mean(s3_per_arr))
        s3_delta_mae, s3_delta_mae_ci95 = _paired_bootstrap_mean_diff(
            s3_mod_arr - s3_per_arr,
            n_bootstrap=baseline_cfg.n_bootstrap,
            seed=baseline_cfg.seed + 73,
        )
        s3_pearson_r = _safe_pearson_r(np.asarray(s3_pred_flat), np.asarray(s3_true_flat))
    else:
        s3_model_unk_mae = 0.0
        s3_persistence_unk_mae = 0.0
        s3_delta_mae = 0.0
        s3_delta_mae_ci95 = (0.0, 0.0)
        s3_pearson_r = 0.0

    s3_hidden_recovery_beats_persistence = bool(s3_delta_mae < 0.0 and s3_delta_mae_ci95[1] < 0.0)
    unk_decomp = _compute_unk_decomposition(dev_records, model_oof_preds)

    return GateG4Result(
        passed=bool(unk_mae_beats_day0 and s3_hidden_recovery_beats_persistence),
        unk_mae_beats_day0=unk_mae_beats_day0,
        s3_hidden_recovery_beats_persistence=s3_hidden_recovery_beats_persistence,
        model_unk_mae_all=model_unk_mae_all,
        day0_unk_mae_all=day0_unk_mae_all,
        delta_unk_mae=delta_unk_mae,
        delta_unk_mae_ci95=delta_unk_mae_ci95,
        s3_n_eval_genes=s3_n,
        s3_model_unk_mae=s3_model_unk_mae,
        s3_persistence_unk_mae=s3_persistence_unk_mae,
        s3_delta_mae=s3_delta_mae,
        s3_delta_mae_ci95=s3_delta_mae_ci95,
        s3_pearson_r=s3_pearson_r,
        unk_decomposition_by_horizon=unk_decomp,
    )


def _sanitize_manifest_json(obj: object) -> object:
    """Recursively convert numpy/Path values and map non-finite floats to `None` for RFC JSON."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, np.floating):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_manifest_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_manifest_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_manifest_json(v) for v in obj]
    return str(obj)


def _run_m09_tier0b_lean_ablation_cv_with_artifacts(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    counts_csv_path: str | Path,
    tx2gene_path: str | Path,
    model_cfg: SeqCoordODEConfig = _DEFAULT_TIER0B_LEAN_CONFIG,
    baseline_cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
    checkpoint_dir: str | Path | None = None,
) -> tuple[
    M09LeanAblationReport,
    dict[str, dict[str, GeneForecastPrediction]],
    dict[str, int],
]:
    """Run 5-fold M09 `Option B` lean Tier 0b ablation CV and return `(report, oof_preds, fold_map)`."""
    assert_confirmation_masked(cohort)
    fold_map = assign_chromosome_cv_folds(cohort, n_folds=baseline_cfg.n_folds)

    dev_records = [rec for rec in cohort.genes if rec.split == "development"]
    if not dev_records:
        raise ValueError("LayerACohort contains no development-split genes.")
    for rec in dev_records:
        if rec.gene_id not in tokenizations:
            raise KeyError(f"Missing GeneTokenization for development gene {rec.gene_id!r}.")
        if rec.gene_id not in features:
            raise KeyError(f"Missing GeneFeatureBundle for development gene {rec.gene_id!r}.")

    conf_gene_ids = {rec.gene_id for rec in cohort.genes if rec.split == "confirmation"}
    n_conf_genes = len(conf_gene_ids)
    oof_preds: dict[str, dict[str, GeneForecastPrediction]] = {name: {} for name in _M09_MODEL_ORDER}
    fold_dm_phis: list[float] = []
    fold_summaries: list[dict[str, object]] = []

    g3_lean_reports: list[GateG3Report] = []
    g3_tier0a_reports: list[GateG3Report] = []
    g3_full_reports: list[GateG3Report] = []

    s3_pers_aes: list[float] = []
    s3_true_flat: list[float] = []
    s3_aes_by_model: dict[str, list[float]] = {name: [] for name in _M09_FREEZE_CANDIDATES}
    s3_pred_by_model: dict[str, list[float]] = {name: [] for name in _M09_FREEZE_CANDIDATES}

    ckpt_root: Path | None = Path(checkpoint_dir) if checkpoint_dir is not None else None
    ckpt_lists: dict[str, list[str]] = defaultdict(list)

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

        inner_train, inner_val = _select_inner_val_split(train_pool)

        forbidden_gene_ids = (
            conf_gene_ids
            | {r.gene_id for r in eval_records}
            | {r.gene_id for r in inner_val}
            | set(LAYER_B_CASE_STUDY_GENES)
        )
        allowed_train_ids = {r.gene_id for r in inner_train}
        train_gene_ids, train_gene_counts = load_training_fold_gene_counts(
            counts_csv_path,
            tx2gene_path,
            allowed_train_gene_ids=allowed_train_ids,
            sample_columns=cohort.sample_ids,
        )
        gene_chroms = {r.gene_id: r.chrom for r in inner_train}
        cellstate_pca = fit_training_fold_cellstate_pca(
            train_gene_counts,
            cohort.sample_times,
            gene_ids=train_gene_ids,
            sample_ids=cohort.sample_ids,
            gene_chroms=gene_chroms,
            forbidden_gene_ids=forbidden_gene_ids,
        )

        # M07 baselines
        b0 = PersistenceBaseline(baseline_cfg.b0_boundary_pseudocount).fit(train_pool)
        b1 = ShrunkPersistenceBaseline(use_feature_prior=True).fit_fold(train_pool, features, baseline_cfg)
        fold_dm_phi = float(b1.dm_concentration_)
        fold_dm_phis.append(fold_dm_phi)

        b2_t0a = SeqDirectSpline(
            variant="B2_tier0a",
            embed_dim=baseline_cfg.embed_dim,
            hidden_dim=baseline_cfg.hidden_dim,
        )
        b2_t0a_info = b2_t0a.fit_fold(inner_train, inner_val, tokenizations, features, baseline_cfg)

        b2 = SeqDirectSpline(
            variant="B2",
            embed_dim=baseline_cfg.embed_dim,
            hidden_dim=baseline_cfg.hidden_dim,
        )
        b2_info = b2.fit_fold(inner_train, inner_val, tokenizations, features, baseline_cfg)

        # SeqCoordODE models
        a1_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="A1_no_features", dynamics_mode="finite_kappa"))
        a1_info = a1_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 1,
        )

        # Independent inner_train & inner_val feature permutations for A2_shuffled and A2_shuffled_lean.
        perm_train_feats = permute_features_stratified(
            inner_train,
            tokenizations,
            features,
            seed=model_cfg.seed + 1000 * fold + 101,
        )
        perm_val_feats = permute_features_stratified(
            inner_val,
            tokenizations,
            features,
            seed=model_cfg.seed + 1000 * fold + 202,
        )
        a2_train_val_feats = {**perm_train_feats, **perm_val_feats}
        a2_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="A2_shuffled", dynamics_mode="finite_kappa"))
        a2_info = a2_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            a2_train_val_feats,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 2,
        )

        perm_train_lean = permute_features_stratified(
            inner_train,
            tokenizations,
            features,
            seed=model_cfg.seed + 1000 * fold + 301,
        )
        perm_val_lean = permute_features_stratified(
            inner_val,
            tokenizations,
            features,
            seed=model_cfg.seed + 1000 * fold + 402,
        )
        a2_lean_train_val_feats = {**perm_train_lean, **perm_val_lean}
        a2_lean_model = SeqCoordODE(
            dataclasses.replace(model_cfg, variant="A2_shuffled_lean", dynamics_mode="finite_kappa")
        )
        a2_lean_info = a2_lean_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            a2_lean_train_val_feats,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 6,
        )

        t0a_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="tier0a_only", dynamics_mode="finite_kappa"))
        t0a_info = t0a_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 3,
        )

        inst_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="full", dynamics_mode="instantaneous"))
        inst_info = inst_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 4,
        )

        lean_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="tier0b_lean", dynamics_mode="finite_kappa"))
        lean_info = lean_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 7,
        )

        full_model = SeqCoordODE(dataclasses.replace(model_cfg, variant="full", dynamics_mode="finite_kappa"))
        full_info = full_model.fit_fold(
            inner_train,
            inner_val,
            tokenizations,
            features,
            cellstate_pca,
            dm_concentration=fold_dm_phi,
            seed=model_cfg.seed + 1000 * fold + 5,
        )

        # Persist weights-only fold checkpoints when checkpoint_dir is supplied (`M9-S5`).
        if ckpt_root is not None:
            ode_models_to_save: tuple[tuple[str, SeqCoordODE], ...] = (
                ("A1_no_features", a1_model),
                ("A2_shuffled", a2_model),
                ("A2_shuffled_lean", a2_lean_model),
                ("SeqCoordODE_tier0a", t0a_model),
                ("SeqCoordODE_instantaneous", inst_model),
                ("SeqCoordODE_tier0b_lean", lean_model),
                ("SeqCoordODE_full", full_model),
            )
            for m_name, m_obj in ode_models_to_save:
                pt_path = ckpt_root / m_name / f"fold{fold}.pt"
                save_seq_coord_ode_checkpoint(
                    m_obj,
                    pt_path,
                    dm_concentration=fold_dm_phi,
                    fold=fold,
                    excluded_confirmation_gene_count=n_conf_genes,
                    metadata={
                        "model_name": m_name,
                        "variant": m_obj.cfg.variant,
                        "dynamics_mode": m_obj.cfg.dynamics_mode,
                        "n_train_genes": len(inner_train),
                        "n_val_genes": len(inner_val),
                        "n_eval_genes": len(eval_records),
                    },
                )
                ckpt_lists[m_name].append(str(pt_path))

        # Gate G3 audits on bounded slice of fold eval records
        g3_subset = eval_records[: min(len(eval_records), 16)]
        g3_lean_reports.append(verify_gate_g3(lean_model, g3_subset, tokenizations, features))
        g3_tier0a_reports.append(verify_gate_g3(t0a_model, g3_subset, tokenizations, features))
        g3_full_reports.append(verify_gate_g3(full_model, g3_subset, tokenizations, features))

        # Out-of-fold predictions on unmodified outer eval_records
        for rec in eval_records:
            gid = rec.gene_id
            tok = tokenizations[gid]
            feat = features[gid]
            oof_preds["B0"][gid] = b0.predict_gene(rec, fold=fold)
            oof_preds["B1"][gid] = b1.predict_gene(rec, feat, fold=fold)
            oof_preds["B2_tier0a"][gid] = b2_t0a.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["B2"][gid] = b2.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["A1_no_features"][gid] = a1_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["A2_shuffled"][gid] = a2_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["A2_shuffled_lean"][gid] = a2_lean_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_tier0a"][gid] = t0a_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_instantaneous"][gid] = inst_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_tier0b_lean"][gid] = lean_model.predict_gene(rec, tok, feat, fold=fold)
            oof_preds["SeqCoordODE_full"][gid] = full_model.predict_gene(rec, tok, feat, fold=fold)

            # Out-of-fold S3 vocabulary dropout evaluation for all three M09-C4 candidate ODEs
            if len(rec.isoform_ids) >= 2:
                drop_idx = _select_deterministic_dropout_idx(rec)
                rec_p, tok_p, feat_p, true_unk = apply_vocabulary_dropout_eval(
                    rec,
                    tok,
                    feat,
                    dropped_isoform_idx=drop_idx,
                )
                b1_p = b1.predict_gene(rec_p, feat_p, fold=fold)
                pers_unk = np.array([float(b1_p.pi_day3[-1]), float(b1_p.pi_day5[-1])], dtype=np.float64)
                s3_pers_aes.append(float(np.mean(np.abs(pers_unk - true_unk))))
                s3_true_flat.extend(true_unk.tolist())

                for cand_name, cand_model in (
                    ("SeqCoordODE_tier0a", t0a_model),
                    ("SeqCoordODE_tier0b_lean", lean_model),
                    ("SeqCoordODE_full", full_model),
                ):
                    pred_p = cand_model.predict_gene(rec_p, tok_p, feat_p, fold=fold)
                    mod_unk = np.array([float(pred_p.pi_day3[-1]), float(pred_p.pi_day5[-1])], dtype=np.float64)
                    s3_aes_by_model[cand_name].append(float(np.mean(np.abs(mod_unk - true_unk))))
                    s3_pred_by_model[cand_name].extend(mod_unk.tolist())

        fold_summaries.append(
            {
                "fold": fold,
                "n_train_pool": len(train_pool),
                "n_inner_train": len(inner_train),
                "n_inner_val": len(inner_val),
                "n_eval": len(eval_records),
                "dm_concentration": fold_dm_phi,
                "b2_tier0a": b2_t0a_info,
                "b2": b2_info,
                "A1_no_features": a1_info,
                "A2_shuffled": a2_info,
                "A2_shuffled_lean": a2_lean_info,
                "SeqCoordODE_tier0a": t0a_info,
                "SeqCoordODE_instantaneous": inst_info,
                "SeqCoordODE_tier0b_lean": lean_info,
                "SeqCoordODE_full": full_info,
            }
        )

    common_dm_phi = float(np.mean(fold_dm_phis))
    metrics_by_model: dict[str, Mapping[str, HorizonMetrics]] = {
        name: evaluate_oof_predictions(
            dev_records,
            oof_preds[name],
            b0_predictions=oof_preds["B0"],
            dm_concentration=common_dm_phi,
            cfg=baseline_cfg,
        )
        for name in _M09_MODEL_ORDER
    }

    # Subgroup breakdown ("site_level" and "isoform_level")
    sub_records_map: dict[str, list[GeneCohortRecord]] = {
        "site_level": [rec for rec in dev_records if tokenizations[rec.gene_id].representation_mode == "site_level"],
        "isoform_level": [
            rec for rec in dev_records if tokenizations[rec.gene_id].representation_mode == "isoform_level"
        ],
    }
    subgroup_metrics_by_model: dict[str, dict[str, dict[str, float]]] = {}
    for name in _M09_MODEL_ORDER:
        per_sub: dict[str, dict[str, float]] = {}
        for sub_name, sub_recs in sub_records_map.items():
            if not sub_recs:
                per_sub[sub_name] = {"n_genes": 0.0, "total_reads": 0.0}
                continue
            sub_eval = evaluate_oof_predictions(
                sub_recs,
                oof_preds[name],
                b0_predictions=oof_preds["B0"],
                dm_concentration=common_dm_phi,
                cfg=baseline_cfg,
            )
            sub_comb = sub_eval["combined"]
            sub_d3 = sub_eval["day3"]
            sub_d5 = sub_eval["day5"]
            per_sub[sub_name] = {
                "n_genes": float(sub_comb.n_genes),
                "total_reads": float(sub_comb.total_reads),
                "combined_gap_closed": float(sub_comb.gap_closed),
                "day3_gap_closed": float(sub_d3.gap_closed),
                "day5_gap_closed": float(sub_d5.gap_closed),
                "combined_multinomial_ll_per_read": float(sub_comb.multinomial_ll_per_read),
                "day5_multinomial_ll_per_read": float(sub_d5.multinomial_ll_per_read),
                "combined_dm_ll_per_read": float(sub_comb.dm_ll_per_read),
                "combined_mean_ae_all": float(sub_comb.mean_ae_all),
            }
        subgroup_metrics_by_model[name] = per_sub

    def _boot(cand: str, ref: str) -> Mapping[str, PairedBootstrapComparison]:
        return paired_gene_bootstrap(
            dev_records,
            oof_preds[cand],
            oof_preds[ref],
            b0_preds=oof_preds["B0"],
            candidate_name=cand,
            reference_name=ref,
            dm_concentration=common_dm_phi,
            cfg=baseline_cfg,
        )

    lean_vs_b1 = _boot("SeqCoordODE_tier0b_lean", "B1")
    lean_vs_b2 = _boot("SeqCoordODE_tier0b_lean", "B2")
    lean_vs_b2_t0a = _boot("SeqCoordODE_tier0b_lean", "B2_tier0a")
    lean_vs_tier0a = _boot("SeqCoordODE_tier0b_lean", "SeqCoordODE_tier0a")
    lean_vs_full = _boot("SeqCoordODE_tier0b_lean", "SeqCoordODE_full")
    lean_vs_a2_lean = _boot("SeqCoordODE_tier0b_lean", "A2_shuffled_lean")

    t0a_vs_b1 = _boot("SeqCoordODE_tier0a", "B1")
    t0a_vs_a2 = _boot("SeqCoordODE_tier0a", "A2_shuffled")
    full_vs_b1 = _boot("SeqCoordODE_full", "B1")
    full_vs_a2 = _boot("SeqCoordODE_full", "A2_shuffled")

    gate_g3_lean = _aggregate_gate_g3_reports(g3_lean_reports)
    gate_g3_tier0a = _aggregate_gate_g3_reports(g3_tier0a_reports)
    gate_g3_full = _aggregate_gate_g3_reports(g3_full_reports)

    gate_g4_lean = _compute_gate_g4_for_model(
        dev_records,
        oof_preds["SeqCoordODE_tier0b_lean"],
        s3_aes_by_model["SeqCoordODE_tier0b_lean"],
        s3_pers_aes,
        s3_pred_by_model["SeqCoordODE_tier0b_lean"],
        s3_true_flat,
        baseline_cfg,
    )
    gate_g4_tier0a = _compute_gate_g4_for_model(
        dev_records,
        oof_preds["SeqCoordODE_tier0a"],
        s3_aes_by_model["SeqCoordODE_tier0a"],
        s3_pers_aes,
        s3_pred_by_model["SeqCoordODE_tier0a"],
        s3_true_flat,
        baseline_cfg,
    )
    gate_g4_full = _compute_gate_g4_for_model(
        dev_records,
        oof_preds["SeqCoordODE_full"],
        s3_aes_by_model["SeqCoordODE_full"],
        s3_pers_aes,
        s3_pred_by_model["SeqCoordODE_full"],
        s3_true_flat,
        baseline_cfg,
    )

    # Record exact bootstrap & G3/G4 candidate gate evidence inside the final fold summary
    # so `freeze_m10_model_manifest` evaluates all three M09-C4 candidates without approximation.
    fold_summaries[-1]["m09_c4_candidate_gates"] = {
        "SeqCoordODE_tier0a": {
            "gate_g3_passed": bool(gate_g3_tier0a.passed),
            "gate_g4_passed": bool(gate_g4_tier0a.passed),
            "beats_b1_combined": bool(
                t0a_vs_b1["combined"].passes_strictly_positive_ll
                and t0a_vs_b1["combined"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "beats_b1_day5": bool(
                t0a_vs_b1["day5"].passes_strictly_positive_ll
                and t0a_vs_b1["day5"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "beats_a2_combined": bool(
                t0a_vs_a2["combined"].passes_strictly_positive_ll
                and t0a_vs_a2["combined"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "b1_combined_ci95": list(t0a_vs_b1["combined"].ci95_multinomial_ll_per_read),
            "b1_day5_ci95": list(t0a_vs_b1["day5"].ci95_multinomial_ll_per_read),
            "a2_combined_ci95": list(t0a_vs_a2["combined"].ci95_multinomial_ll_per_read),
            "matched_a2_control": "A2_shuffled",
        },
        "SeqCoordODE_tier0b_lean": {
            "gate_g3_passed": bool(gate_g3_lean.passed),
            "gate_g4_passed": bool(gate_g4_lean.passed),
            "beats_b1_combined": bool(
                lean_vs_b1["combined"].passes_strictly_positive_ll
                and lean_vs_b1["combined"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "beats_b1_day5": bool(
                lean_vs_b1["day5"].passes_strictly_positive_ll
                and lean_vs_b1["day5"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "beats_a2_combined": bool(
                lean_vs_a2_lean["combined"].passes_strictly_positive_ll
                and lean_vs_a2_lean["combined"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "b1_combined_ci95": list(lean_vs_b1["combined"].ci95_multinomial_ll_per_read),
            "b1_day5_ci95": list(lean_vs_b1["day5"].ci95_multinomial_ll_per_read),
            "a2_combined_ci95": list(lean_vs_a2_lean["combined"].ci95_multinomial_ll_per_read),
            "matched_a2_control": "A2_shuffled_lean",
        },
        "SeqCoordODE_full": {
            "gate_g3_passed": bool(gate_g3_full.passed),
            "gate_g4_passed": bool(gate_g4_full.passed),
            "beats_b1_combined": bool(
                full_vs_b1["combined"].passes_strictly_positive_ll
                and full_vs_b1["combined"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "beats_b1_day5": bool(
                full_vs_b1["day5"].passes_strictly_positive_ll
                and full_vs_b1["day5"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "beats_a2_combined": bool(
                full_vs_a2["combined"].passes_strictly_positive_ll
                and full_vs_a2["combined"].ci95_multinomial_ll_per_read[0] > 0.0
            ),
            "b1_combined_ci95": list(full_vs_b1["combined"].ci95_multinomial_ll_per_read),
            "b1_day5_ci95": list(full_vs_b1["day5"].ci95_multinomial_ll_per_read),
            "a2_combined_ci95": list(full_vs_a2["combined"].ci95_multinomial_ll_per_read),
            "matched_a2_control": "A2_shuffled",
        },
    }

    checkpoint_paths_by_model: dict[str, tuple[str, ...]] = {
        m_name: tuple(paths) for m_name, paths in ckpt_lists.items()
    }

    report = M09LeanAblationReport(
        metrics_by_model=metrics_by_model,
        subgroup_metrics_by_model=subgroup_metrics_by_model,
        lean_vs_b1_combined=lean_vs_b1["combined"],
        lean_vs_b2_combined=lean_vs_b2["combined"],
        lean_vs_b2_tier0a_combined=lean_vs_b2_t0a["combined"],
        lean_vs_tier0a_combined=lean_vs_tier0a["combined"],
        lean_vs_full_combined=lean_vs_full["combined"],
        lean_vs_a2_lean_combined=lean_vs_a2_lean["combined"],
        gate_g3_lean=gate_g3_lean,
        gate_g3_tier0a=gate_g3_tier0a,
        gate_g4_lean=gate_g4_lean,
        gate_g4_tier0a=gate_g4_tier0a,
        dm_concentration=common_dm_phi,
        checkpoint_paths_by_model=checkpoint_paths_by_model,
        fold_summaries=tuple(fold_summaries),
    )
    return report, oof_preds, fold_map


def run_m09_tier0b_lean_ablation_cv(
    cohort: LayerACohort,
    tokenizations: Mapping[str, GeneTokenization],
    features: Mapping[str, GeneFeatureBundle],
    *,
    counts_csv_path: str | Path,
    tx2gene_path: str | Path,
    model_cfg: SeqCoordODEConfig = _DEFAULT_TIER0B_LEAN_CONFIG,
    baseline_cfg: BaselineFitConfig = _DEFAULT_BASELINE_FIT_CONFIG,
    checkpoint_dir: str | Path | None = None,
) -> M09LeanAblationReport:
    """Run 5-fold CV adding `SeqCoordODE_tier0b_lean` & `A2_shuffled_lean`, persisting fold checkpoints."""
    report, _, _ = _run_m09_tier0b_lean_ablation_cv_with_artifacts(
        cohort,
        tokenizations,
        features,
        counts_csv_path=counts_csv_path,
        tx2gene_path=tx2gene_path,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
        checkpoint_dir=checkpoint_dir,
    )
    return report


def freeze_m10_model_manifest(
    ablation_report: M09LeanAblationReport,
    *,
    output_manifest_path: str | Path,
    fiveday_summary_ref: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Apply pre-registered `M09-C4` selection rule strictly on dev CV and write frozen `M10` manifest."""
    if not isinstance(ablation_report, M09LeanAblationReport):
        raise TypeError(f"ablation_report must be an M09LeanAblationReport, got {type(ablation_report).__name__}.")

    metrics = ablation_report.metrics_by_model
    b1_metrics = metrics.get("B1")

    # Extract optional precomputed per-candidate bootstrap/gate evidence stored by run_m09_tier0b_lean_ablation_cv.
    precomputed_gates: Mapping[str, Mapping[str, object]] = {}
    for fs in reversed(ablation_report.fold_summaries):
        if isinstance(fs, Mapping) and isinstance(fs.get("m09_c4_candidate_gates"), Mapping):
            precomputed_gates = fs["m09_c4_candidate_gates"]  # type: ignore[assignment]
            break

    matched_controls: dict[str, str] = {
        "SeqCoordODE_tier0a": "A2_shuffled",
        "SeqCoordODE_tier0b_lean": "A2_shuffled_lean",
        "SeqCoordODE_full": "A2_shuffled",
    }

    candidate_evaluations: dict[str, dict[str, object]] = {}
    eligible_entries: list[dict[str, object]] = []

    for cand in _M09_FREEZE_CANDIDATES:
        matched_a2 = matched_controls[cand]
        cand_h = metrics.get(cand)
        if cand_h is None or "combined" not in cand_h or "day5" not in cand_h:
            candidate_evaluations[cand] = {
                "eligible": False,
                "present_in_metrics": False,
                "matched_a2_control": matched_a2,
                "rejection_reasons": ["missing_metrics"],
            }
            continue

        hm_comb = cand_h["combined"]
        hm_d5 = cand_h["day5"]
        pre = precomputed_gates.get(cand, {}) if isinstance(precomputed_gates.get(cand), Mapping) else {}

        # (a) Gate G3 & (b) Gate G4
        if cand == "SeqCoordODE_tier0b_lean":
            g3_ok = bool(ablation_report.gate_g3_lean.passed)
            g4_ok = bool(ablation_report.gate_g4_lean.passed)
        elif cand == "SeqCoordODE_tier0a":
            g3_ok = bool(ablation_report.gate_g3_tier0a.passed)
            g4_ok = bool(ablation_report.gate_g4_tier0a.passed)
        else:
            g3_ok = bool(pre.get("gate_g3_passed", False))
            g4_ok = bool(pre.get("gate_g4_passed", False))

        # (c) Beats B1 on Combined & Day-5 Multinomial LL/read (95% CI > 0)
        if cand == "SeqCoordODE_tier0b_lean":
            b1_comb_ok = bool(
                ablation_report.lean_vs_b1_combined.passes_strictly_positive_ll
                and ablation_report.lean_vs_b1_combined.ci95_multinomial_ll_per_read[0] > 0.0
            )
            if "beats_b1_day5" in pre:
                b1_d5_ok = bool(pre["beats_b1_day5"])
            elif b1_metrics is not None and "day5" in b1_metrics:
                b1_d5_ok = bool(hm_d5.multinomial_ll_per_read > b1_metrics["day5"].multinomial_ll_per_read)
            else:
                b1_d5_ok = False
        else:
            if "beats_b1_combined" in pre and "beats_b1_day5" in pre:
                b1_comb_ok = bool(pre["beats_b1_combined"])
                b1_d5_ok = bool(pre["beats_b1_day5"])
            elif b1_metrics is not None and "combined" in b1_metrics and "day5" in b1_metrics:
                b1_comb_ok = bool(hm_comb.multinomial_ll_per_read > b1_metrics["combined"].multinomial_ll_per_read)
                b1_d5_ok = bool(hm_d5.multinomial_ll_per_read > b1_metrics["day5"].multinomial_ll_per_read)
            else:
                b1_comb_ok = False
                b1_d5_ok = False
        beats_b1 = bool(b1_comb_ok and b1_d5_ok)

        # (d) Beats matched retrained shuffled control on Combined Multinomial LL/read (95% CI > 0)
        if cand == "SeqCoordODE_tier0b_lean":
            beats_a2 = bool(
                ablation_report.lean_vs_a2_lean_combined.passes_strictly_positive_ll
                and ablation_report.lean_vs_a2_lean_combined.ci95_multinomial_ll_per_read[0] > 0.0
            )
        elif "beats_a2_combined" in pre:
            beats_a2 = bool(pre["beats_a2_combined"])
        else:
            a2_metrics = metrics.get(matched_a2)
            beats_a2 = bool(
                a2_metrics is not None
                and "combined" in a2_metrics
                and hm_comb.multinomial_ll_per_read > a2_metrics["combined"].multinomial_ll_per_read
            )

        rejection_reasons: list[str] = []
        if not g3_ok:
            rejection_reasons.append("failed_gate_g3")
        if not g4_ok:
            rejection_reasons.append("failed_gate_g4")
        if not b1_comb_ok:
            rejection_reasons.append("failed_beats_b1_combined")
        if not b1_d5_ok:
            rejection_reasons.append("failed_beats_b1_day5")
        if not beats_a2:
            rejection_reasons.append(f"failed_beats_{matched_a2}")

        eligible = len(rejection_reasons) == 0
        eval_entry: dict[str, object] = {
            "model_name": cand,
            "eligible": eligible,
            "present_in_metrics": True,
            "gate_g3_passed": g3_ok,
            "gate_g4_passed": g4_ok,
            "beats_b1_combined": b1_comb_ok,
            "beats_b1_day5": b1_d5_ok,
            "beats_b1": beats_b1,
            "beats_a2_combined": beats_a2,
            "matched_a2_control": matched_a2,
            "combined_gap_closed": float(hm_comb.gap_closed),
            "combined_dm_ll_per_read": float(hm_comb.dm_ll_per_read),
            "combined_multinomial_ll_per_read": float(hm_comb.multinomial_ll_per_read),
            "day5_multinomial_ll_per_read": float(hm_d5.multinomial_ll_per_read),
            "rejection_reasons": rejection_reasons,
        }
        candidate_evaluations[cand] = eval_entry
        if eligible:
            eligible_entries.append(eval_entry)

    # Pre-registered M09-C4 tie-breaker: highest Combined Gap Closed, or highest Combined DM-LL/read within 0.10 pp (0.001).
    tie_tol = 1e-3
    selected_model: str | None = None
    selection_reason = "no_eligible_candidate_escalate"
    if eligible_entries:
        max_gap = max(float(e["combined_gap_closed"]) for e in eligible_entries)
        near_top = [e for e in eligible_entries if (max_gap - float(e["combined_gap_closed"])) <= tie_tol]
        if len(near_top) == 1:
            winner = near_top[0]
            selection_reason = "highest_combined_gap_closed"
        else:
            winner = max(
                near_top,
                key=lambda e: (float(e["combined_dm_ll_per_read"]), float(e["combined_gap_closed"])),
            )
            selection_reason = "tie_break_combined_dm_ll_per_read_within_0p10pp"
        selected_model = str(winner["model_name"])

    selected_ckpt_paths: list[str] = (
        list(ablation_report.checkpoint_paths_by_model.get(selected_model, ()))
        if selected_model is not None
        else []
    )
    checkpoint_entries: list[dict[str, object]] = []
    checkpoint_sha256_map: dict[str, str | None] = {}
    all_ckpts_verified = bool(selected_model is not None and len(selected_ckpt_paths) > 0)

    for fold_idx, p_str in enumerate(selected_ckpt_paths):
        p_obj = Path(p_str)
        sidecar_obj = Path(f"{p_obj}.json")
        if p_obj.exists():
            digest = hashlib.sha256(p_obj.read_bytes()).hexdigest()
            if sidecar_obj.exists():
                sidecar_raw = json.loads(sidecar_obj.read_text(encoding="utf-8"))
                sidecar_sha = sidecar_raw.get("state_sha256")
                if sidecar_sha != digest:
                    raise ValueError(
                        f"Checkpoint SHA-256 mismatch against sidecar for {p_obj}: "
                        f"sidecar={sidecar_sha!r}, actual={digest!r}."
                    )
            checkpoint_sha256_map[p_str] = digest
            checkpoint_entries.append(
                {
                    "fold": fold_idx,
                    "path": p_str,
                    "sidecar_path": str(sidecar_obj),
                    "sha256": digest,
                    "exists": True,
                }
            )
        else:
            all_ckpts_verified = False
            checkpoint_sha256_map[p_str] = None
            checkpoint_entries.append(
                {
                    "fold": fold_idx,
                    "path": p_str,
                    "sidecar_path": str(sidecar_obj),
                    "sha256": None,
                    "exists": False,
                }
            )

    manifest: dict[str, object] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "selected_model": selected_model,
        "selection_status": "selected" if selected_model is not None else "no_eligible_candidate_escalate",
        "selection_reason": selection_reason,
        "primary_inference_rule": "5fold_ensemble_mean_renormalized",
        "benchmark_source_hash": source_hash(),
        "dm_concentration": float(ablation_report.dm_concentration),
        "checkpoint_paths": selected_ckpt_paths,
        "checkpoint_sha256": checkpoint_sha256_map,
        "checkpoints": checkpoint_entries,
        "all_checkpoints_verified": all_ckpts_verified,
        "candidate_evaluations": candidate_evaluations,
        "selection_criteria": {
            "candidate_pool": list(_M09_FREEZE_CANDIDATES),
            "tie_break_gap_pp": 0.10,
            "tie_break_gap_fraction": tie_tol,
            "tie_break_metric": "combined_dm_ll_per_read",
        },
        "fiveday_summary_ref": (
            _sanitize_manifest_json(dict(fiveday_summary_ref)) if fiveday_summary_ref is not None else None
        ),
    }

    out_path = Path(output_manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json_bytes = (
        json.dumps(_sanitize_manifest_json(manifest), indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=out_path.parent,
            prefix=f".{out_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(json_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()

    return manifest
