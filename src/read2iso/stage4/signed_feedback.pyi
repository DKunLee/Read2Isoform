"""Public interface stub for `read2iso.stage4.signed_feedback` (`M17-T2`, `D037`/`D038`/`D046`/`D048`).

Implements the promoted `V2` Track B grouped cross-fit signed `K_iso`-gated feedback composition + bounded
protein-dependent structural availability `q(P)` + `0% K562-treated` `train`-CV-selected control-only `d2_ctrl`
Wiener damping:

  - Subtracts frozen Stage 2-D / M16 base logits (`anchor_logits + gamma_m16 * delta_eta`) first so Stage 4-B
    learns ONLY bounded residual second-order regulatory + NMD feedback.
  - Propagates source-train-only signed RBP and gene residual profiles over non-negative Stage 3 `K_iso`
    (solving `D046` unsigned-PPI overshoot on `PTBP1`, `SFPQ`, `HNRNPK`).
  - Gates regulatory feedback by bounded protein-dependent structural availability `q(P)` derived from
    knockdown fold-change and Stage 3 isoform `domain_retention`.
  - Selects control-only `d2_ctrl` Wiener damping (`selected_d2_wiener_alpha`) strictly on `HepG2` grouped CV
    (`0` `K562` treated rows, `0` `val` rows, `0` `test` rows).
  - Provides 4 aligned prediction regimes per evaluation split:
      1. `dynamic_probs`: full signed `K_iso` + dynamic `q(P)` + control-only `d2_ctrl` Wiener damping.
      2. `static_comp_probs`: `q(P)` frozen at `0.0` (tests dynamic proteoform-composition contribution).
      3. `zero_feedback_probs`: kinetic/M16 base only (`lambda = 0`, `softmax(anchor_logits + gamma_m16 * delta_eta)`).
      4. `feedback_sign_shuffled_probs`: **isolated feedback-only sign-shuffled negative control** holding direct
         base logits strictly fixed while flipping signs of only the signed feedback/coupling projections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

REPRESSOR_BENCHMARK_RBPS: frozenset[str]
FEEDBACK_SWAP_TOL: float
N_SIGNED_BASIS: int
N_ADAPTER_FEATURES: int


@dataclass(frozen=True)
class SignedFeedbackRecord:
    """One perturbation contrast record with frozen Stage 2-D / Stage 3 / Stage 4-A inputs."""

    sample_id: str
    gene_id: str
    perturbation_id: str
    rbp_symbol: str
    cell_context: str
    regime: str
    ident_weight: float
    anchor_logits: np.ndarray
    delta_eta: np.ndarray
    gamma_m16: float
    p_ctrl: np.ndarray
    p_m16_amp: np.ndarray
    p_ms: np.ndarray
    log_delta: np.ndarray
    log_synth: np.ndarray
    is_ptc_nmd: np.ndarray
    domain_retention: np.ndarray
    kd_log2fc: float
    d2_ctrl: float
    is_nmd_exosome: bool
    p_trt: np.ndarray | None = ...
    p_zo1: np.ndarray | None = ...


@dataclass(frozen=True)
class Stage3KisoGraph:
    """Non-negative Stage 3 isoform-resolved PPI integrity graph `K_iso` (`[G, G]`)."""

    gene_ids: tuple[str, ...]
    k_iso_matrix: np.ndarray


@dataclass(frozen=True)
class SignedFeedbackConfig:
    """Hyperparameters for strict `HepG2` `train`-only grouped cross-fit signed feedback."""

    ref_context: str = ...
    n_cv_folds: int = ...
    tau_rbp: float = ...
    tau_gene: float = ...
    tau_kiso: float = ...
    l2_reg: float = ...
    d2_wiener_alpha_grid: tuple[float, ...] = ...
    seed: int = ...


@dataclass(frozen=True)
class SignedFeedbackPredictionBundle:
    """Aligned simplex predictions across dynamic, static-composition, zero-feedback, and sign-shuffled regimes."""

    dynamic_probs: dict[tuple[str, str], np.ndarray]
    static_comp_probs: dict[tuple[str, str], np.ndarray]
    zero_feedback_probs: dict[tuple[str, str], np.ndarray]
    feedback_sign_shuffled_probs: dict[tuple[str, str], np.ndarray]


@dataclass(frozen=True)
class FeedbackAblationMetrics:
    """Joint JSD + `Systema Pearson Delta_pert` + paired gene-cluster bootstrap 95% CIs across all ablations."""

    split_name: str
    n_contrasts: int
    n_genes: int
    dynamic_jsd: float
    static_comp_jsd: float
    zero_feedback_jsd: float
    feedback_sign_shuffled_jsd: float
    meanshift_jsd: float
    dynamic_rec_vs_meanshift: float
    dynamic_systema_pearson: float
    static_comp_systema_pearson: float
    zero_feedback_systema_pearson: float
    feedback_sign_shuffled_systema_pearson: float
    jsd_gain_vs_zero_fb: float
    ci_low_vs_zero_fb: float
    ci_high_vs_zero_fb: float
    jsd_gain_vs_static_comp: float
    ci_low_vs_static_comp: float
    ci_high_vs_static_comp: float
    jsd_gain_vs_sign_shuffled: float
    ci_low_vs_sign_shuffled: float
    ci_high_vs_sign_shuffled: float
    systema_gain_vs_sign_shuffled: float
    repressor_dynamic_jsd: float | None
    repressor_zero_fb_jsd: float | None
    repressor_direction_acc: float | None
    nmd_dynamic_jsd: float | None
    nmd_direction_acc: float | None


@dataclass(frozen=True)
class FeedbackSwapAuditReport:
    """CPU `float64` isoform-permutation equivariance audit for dynamic & static-composition feedback."""

    n_records_audited: int
    max_dynamic_swap_err: float
    max_static_swap_err: float
    tolerance: float
    passed: bool


class CrossFitSignedFeedbackModel:
    """Strict `HepG2` `train`-only grouped cross-fit signed `K_iso` + `q(P)` + `d2_ctrl` Wiener feedback model."""

    def __init__(self, config: SignedFeedbackConfig | None = None) -> None: ...

    @property
    def is_fitted(self) -> bool: ...

    @property
    def fit_contexts_seen(self) -> frozenset[str]: ...

    @property
    def k562_treated_rows_in_fit(self) -> int: ...

    @property
    def selected_d2_wiener_alpha(self) -> float: ...

    @property
    def adapter_weights(self) -> np.ndarray: ...

    def fit(
        self,
        train_records: Sequence[SignedFeedbackRecord],
        kiso_graph: Stage3KisoGraph,
    ) -> CrossFitSignedFeedbackModel:
        """Fit strictly on `config.ref_context` (`HepG2`) `train_records` grouped by `perturbation_id`.

        Raises `ValueError` if `train_records` is empty, any record has `cell_context != config.ref_context`,
        any record is missing `p_trt`, or `kiso_graph.k_iso_matrix` contains negative/non-finite entries or
        mismatched shape.
        """
        ...

    def predict(
        self,
        records: Sequence[SignedFeedbackRecord],
        kiso_graph: Stage3KisoGraph,
        *,
        shuffle_seed: int = ...,
    ) -> SignedFeedbackPredictionBundle:
        """Predict aligned `dynamic`, `static_comp`, `zero_feedback`, and isolated `feedback_sign_shuffled` simplices.

        In `feedback_sign_shuffled`, direct base logits (`anchor_logits + gamma_m16 * delta_eta`) are held strictly
        fixed while only the signed feedback/coupling projections have their signs deterministically flipped.
        """
        ...


def evaluate_feedback_ablations(
    records: Sequence[SignedFeedbackRecord],
    bundle: SignedFeedbackPredictionBundle,
    *,
    split_name: str,
    n_bootstrap: int = ...,
    seed: int = ...,
) -> FeedbackAblationMetrics:
    """Compute `ident_weight`-weighted JSD, `REC vs MeanShift`, exact `Systema Pearson Delta_pert`, and gene-cluster CIs."""
    ...


def audit_feedback_swap_equivariance(
    model: CrossFitSignedFeedbackModel,
    records: Sequence[SignedFeedbackRecord],
    kiso_graph: Stage3KisoGraph,
    *,
    tol: float = ...,
    seed: int = ...,
) -> FeedbackSwapAuditReport:
    """Verify `< 1e-12` CPU `float64` isoform-permutation equivariance on `dynamic_probs` and `static_comp_probs`."""
    ...
