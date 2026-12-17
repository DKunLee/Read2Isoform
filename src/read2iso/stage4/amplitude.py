"""Strict train-only, 100% K562-treated-free cross-context shift-amplitude calibration (`M16-T2`).

Implements `read2iso.stage4.amplitude` matching `src/read2iso/stage4/amplitude.pyi`
(`D037`/`D038`/`D047`/`D048`):
  `gamma(c, g, r) = clip(gamma_in(f_sym(r)) / (1 + alpha_wiener * d2_ctrl(c, c_ref, g)), gamma_min, gamma_max)`

Non-negotiable invariants:
  - `fit(...)` trains strictly on `config.ref_context` (`HepG2`) `train` contrasts ONLY
    (`0` `val` rows, `0` `K562` treated rows, `0` `test` rows). Any non-`ref_context` or
    missing-`p_trt` record raises `ValueError`.
  - Every isoform feature extractor `f_sym(r)` sorts isoform vectors (`p_ctrl`, `|delta_eta|`,
    `p_ms`) in `CPU float64` prior to scalar summary extraction, guaranteeing exact site-swap
    and pair-reversal equivariance (`max_abs_err < 1e-12`).
  - Secondary oracle upper bound is strictly separated and tagged `ORACLE_DIAGNOSTIC_ONLY`.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
import torch.nn as nn

from read2iso.stage3.feedback import compute_systema_pearson_delta_pert

AMPLITUDE_SWAP_TOL: float = 1e-12
ORACLE_DIAGNOSTIC_MARKER: Literal["ORACLE_DIAGNOSTIC_ONLY"] = "ORACLE_DIAGNOSTIC_ONLY"
_FORBIDDEN_FIT_REGIMES: frozenset[str] = frozenset({"val", "test", "transport", "unseen_p", "zero_shot_c"})


@dataclass(frozen=True)
class ControlOnlyGeneStats:
    """Control-only basal dispersion, entropy, and coverage statistics for one `(cell_context, gene_id)`."""

    cell_context: str
    gene_id: str
    n_ctrl: int
    entropy: float
    norm_entropy: float
    ctrl_log_var: float
    basal_var: float
    mean_reads: float
    top1_prob: float


@dataclass(frozen=True)
class AmplitudeContrastRecord:
    """One contrast record for cross-context amplitude calibration and evaluation."""

    sample_id: str
    gene_id: str
    perturbation_id: str
    cell_context: str
    regime: str
    ident_weight: float
    anchor_logits: np.ndarray
    delta_eta: np.ndarray
    p_ctrl: np.ndarray
    p_ms: np.ndarray
    p_trt: np.ndarray | None = None
    p_zo1: np.ndarray | None = None


@dataclass(frozen=True)
class ControlOnlyAmplitudeConfig:
    """Configuration for strict `train`-only James-Stein/Wiener cross-context amplitude scaling."""

    ref_context: str = "HepG2"
    hidden_dim: int = 16
    epochs: int = 20
    lr: float = 2e-3
    weight_decay: float = 0.05
    prior_lambda: float = 0.02
    gamma_min: float = 0.05
    gamma_max: float = 1.25
    seed: int = 42


@dataclass(frozen=True)
class AmplitudeSplitMetrics:
    """Quantitative side-by-side metrics comparing raw Stage 2D vs. calibrated predictions on one split/regime."""

    split_name: str
    n_contrasts: int
    n_genes: int
    mean_gamma: float
    raw_jsd: float
    calibrated_jsd: float
    meanshift_jsd: float
    jsd_gain_vs_raw: float
    raw_rec_vs_meanshift: float
    calibrated_rec_vs_meanshift: float
    raw_systema_pearson: float
    calibrated_systema_pearson: float
    zo1_systema_pearson: float | None
    paired_bootstrap_ci_low_vs_raw: float
    paired_bootstrap_ci_high_vs_raw: float
    paired_bootstrap_ci_low_vs_meanshift: float
    paired_bootstrap_ci_high_vs_meanshift: float


@dataclass(frozen=True)
class AmplitudeSwapAuditReport:
    """Exact `CPU float64` isoform site-swap & pair-reversal equivariance audit."""

    n_records_audited: int
    max_gamma_swap_err: float
    max_pi_swap_err: float
    max_pair_reversal_err: float
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class OracleAmplitudeDiagnostic:
    """Clearly labeled `ORACLE_DIAGNOSTIC_ONLY` upper bound if labeled target-context calibration were allowed."""

    diagnostic_marker: Literal["ORACLE_DIAGNOSTIC_ONLY"]
    target_context: str
    split_name: str
    oracle_scalar_gamma: float
    oracle_jsd: float
    oracle_rec_vs_meanshift: float
    oracle_systema_pearson: float
    control_only_jsd: float
    gap_to_oracle_jsd: float
    notes: str


def _softmax_f64(logits: np.ndarray) -> np.ndarray:
    """Permutation-exact numerically stable `float64` softmax."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"logits must be a finite non-empty 1-D array, got shape {arr.shape}.")
    shifted = arr - float(np.max(arr))
    exps = np.exp(shifted)
    # Sum sorted exponentials so the denominator is bit-for-bit identical under any permutation.
    denom = float(np.sum(np.sort(exps)))
    if not math.isfinite(denom) or denom <= 0.0:
        raise ValueError("Softmax produced non-finite or non-positive denominator.")
    return np.ascontiguousarray(exps / denom, dtype=np.float64)


def _normalize_simplex_f64(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError(f"Simplex vector must be finite non-empty 1-D array, got shape {arr.shape}.")
    clipped = np.maximum(arr, 0.0)
    total = float(np.sum(np.sort(clipped)))
    if total <= 0.0 or not math.isfinite(total):
        return np.full(arr.shape, 1.0 / float(arr.size), dtype=np.float64)
    return np.ascontiguousarray(clipped / total, dtype=np.float64)


def _jsd_float64(p: np.ndarray, q: np.ndarray) -> float:
    """Compute Jensen-Shannon divergence (nats) in `float64` matching `read2iso.stage2.train._jsd_float64`."""
    p_norm = _normalize_simplex_f64(p)
    q_norm = _normalize_simplex_f64(q)
    if p_norm.shape != q_norm.shape:
        raise ValueError(f"JSD inputs must have equal shape, got {p_norm.shape} and {q_norm.shape}.")
    m = 0.5 * (p_norm + q_norm)

    kl_pm = 0.0
    p_pos = p_norm > 0.0
    if np.any(p_pos):
        kl_pm = float(np.sum(p_norm[p_pos] * (np.log(p_norm[p_pos]) - np.log(m[p_pos]))))
    kl_qm = 0.0
    q_pos = q_norm > 0.0
    if np.any(q_pos):
        kl_qm = float(np.sum(q_norm[q_pos] * (np.log(q_norm[q_pos]) - np.log(m[q_pos]))))

    jsd = 0.5 * (kl_pm + kl_qm)
    if not math.isfinite(jsd):
        return float("nan")
    return max(0.0, jsd)


def _extract_control_sample_probs_and_reads(sample: Mapping[str, object], idx: int) -> tuple[str, str, np.ndarray, float]:
    """Validate one untreated control sample and extract `(cell_context, gene_id, p_vec, reads)`."""
    is_ctrl = sample.get("is_control", False)
    if not (isinstance(is_ctrl, (bool, np.bool_)) and bool(is_ctrl)):
        raise ValueError(
            f"Refusing non-control sample at index {idx} (is_control={is_ctrl!r}) in compute_control_only_stats."
        )
    ctx = str(sample["cell_context"])
    gid = str(sample["gene_id"])
    if not ctx or not gid:
        raise ValueError(f"Sample at index {idx} has empty cell_context or gene_id.")

    default_reads = 0.0
    if sample.get("p_ctrl") is not None:
        p_vec = _normalize_simplex_f64(np.asarray(sample["p_ctrl"], dtype=np.float64))
    elif sample.get("probs") is not None:
        p_vec = _normalize_simplex_f64(np.asarray(sample["probs"], dtype=np.float64))
    elif sample.get("counts") is not None:
        cnt = np.asarray(sample["counts"], dtype=np.float64)
        if cnt.ndim != 1 or cnt.size == 0 or not np.all(np.isfinite(cnt)) or bool(np.any(cnt < 0.0)):
            raise ValueError(f"Invalid counts vector for ({ctx!r}, {gid!r}).")
        p_vec = _normalize_simplex_f64(cnt)
        default_reads = float(np.sum(cnt))
    else:
        raise ValueError(f"Control sample at index {idx} ({ctx!r}, {gid!r}) must contain 'p_ctrl', 'probs', or 'counts'.")

    reads_val = default_reads
    for key in ("total_reads", "n_reads", "reads", "mean_reads"):
        if sample.get(key) is not None:
            reads_val = float(sample[key])  # type: ignore[arg-type]
            break
    if not math.isfinite(reads_val) or reads_val < 0.0:
        raise ValueError(f"Invalid read count {reads_val!r} for ({ctx!r}, {gid!r}).")
    return ctx, gid, p_vec, reads_val


def compute_control_only_stats(
    control_samples: Sequence[Mapping[str, object]],
) -> dict[str, dict[str, ControlOnlyGeneStats]]:
    """Compute control-only per-`(cell_context, gene_id)` basal stats from untreated control records ONLY.

    Refuses any sample where `is_control` is `False` (raises `ValueError`).
    """
    grouped_probs: dict[tuple[str, str], list[np.ndarray]] = defaultdict(list)
    grouped_reads: dict[tuple[str, str], list[float]] = defaultdict(list)

    for idx, sample in enumerate(control_samples):
        ctx, gid, p_vec, reads_val = _extract_control_sample_probs_and_reads(sample, idx)
        grouped_probs[(ctx, gid)].append(p_vec)
        grouped_reads[(ctx, gid)].append(reads_val)

    out: dict[str, dict[str, ControlOnlyGeneStats]] = {}
    for (ctx, gid), p_list in sorted(grouped_probs.items()):
        k_iso = int(p_list[0].shape[0])
        if any(p.shape[0] != k_iso for p in p_list):
            raise ValueError(f"Inconsistent isoform dimension across control samples for ({ctx!r}, {gid!r}).")
        p_mat = np.stack(p_list, axis=0)
        n_ctrl = int(p_mat.shape[0])
        p_mean = _normalize_simplex_f64(np.mean(p_mat, axis=0))

        p_sorted = np.sort(np.clip(p_mean, 1e-12, 1.0))
        entropy = max(0.0, float(-np.sum(p_sorted * np.log(p_sorted))))
        norm_entropy = float(entropy / math.log(k_iso)) if k_iso > 1 else 0.0
        top1_prob = float(np.max(p_mean))
        basal_var = float(np.mean(np.sort(p_mean * (1.0 - p_mean))))

        if n_ctrl > 1:
            log_p = np.log(np.clip(p_mat, 1e-6, 1.0))
            log_p = log_p - np.mean(log_p, axis=1, keepdims=True)
            ctrl_log_var = float(np.mean(np.sort(np.var(log_p, axis=0))))
        else:
            ctrl_log_var = 0.0

        mean_reads = float(np.mean(grouped_reads[(ctx, gid)]))
        out.setdefault(ctx, {})[gid] = ControlOnlyGeneStats(
            cell_context=ctx,
            gene_id=gid,
            n_ctrl=n_ctrl,
            entropy=entropy,
            norm_entropy=norm_entropy,
            ctrl_log_var=ctrl_log_var,
            basal_var=basal_var,
            mean_reads=mean_reads,
            top1_prob=top1_prob,
        )

    return out


class ControlOnlyAmplitudeCalibrator:
    """Strict `train`-only, `100%` `K562`-treated-free James-Stein/Wiener amplitude calibrator."""

    def __init__(self, config: ControlOnlyAmplitudeConfig | None = None) -> None:
        self.config = config or ControlOnlyAmplitudeConfig()
        if self.config.gamma_min <= 0.0 or self.config.gamma_max < self.config.gamma_min:
            raise ValueError(
                f"Require 0 < gamma_min <= gamma_max, got ({self.config.gamma_min}, {self.config.gamma_max})."
            )
        if self.config.hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {self.config.hidden_dim}.")
        if self.config.prior_lambda < 0.0:
            raise ValueError(f"prior_lambda must be >= 0, got {self.config.prior_lambda}.")

        self._is_fitted: bool = False
        self._fit_contexts_seen: frozenset[str] = frozenset()
        self._k562_treated_rows_in_fit: int = 0
        self._alpha_wiener: float = 1.0
        self._ref_stats_snapshot: dict[str, ControlOnlyGeneStats] = {}
        self._ref_mu: dict[str, float] = {}
        self._ref_sd: dict[str, float] = {}
        self._mu_x: np.ndarray | None = None
        self._sd_x: np.ndarray | None = None
        self._amp_net_f64: nn.Sequential | None = None

    @property
    def is_fitted(self) -> bool:
        return self._is_fitted

    @property
    def fit_contexts_seen(self) -> frozenset[str]:
        return self._fit_contexts_seen

    @property
    def k562_treated_rows_in_fit(self) -> int:
        return self._k562_treated_rows_in_fit

    @property
    def alpha_wiener(self) -> float:
        return self._alpha_wiener

    def _compute_ref_moments(
        self,
        ref_stats: Mapping[str, ControlOnlyGeneStats],
    ) -> tuple[dict[str, float], dict[str, float]]:
        default_mu = {
            "entropy": 0.5,
            "norm_entropy": 0.5,
            "ctrl_log_var": 0.1,
            "basal_var": 0.1,
            "log_reads": 3.0,
            "top1_prob": 0.7,
        }
        if not ref_stats:
            return default_mu, {k: 1.0 for k in default_mu}

        vals: dict[str, list[float]] = {k: [] for k in default_mu}
        for st in ref_stats.values():
            if math.isfinite(st.entropy):
                vals["entropy"].append(float(st.entropy))
            if math.isfinite(st.norm_entropy):
                vals["norm_entropy"].append(float(st.norm_entropy))
            if math.isfinite(st.ctrl_log_var):
                vals["ctrl_log_var"].append(float(st.ctrl_log_var))
            if math.isfinite(st.basal_var):
                vals["basal_var"].append(float(st.basal_var))
            if math.isfinite(st.mean_reads):
                vals["log_reads"].append(float(math.log1p(max(float(st.mean_reads), 0.0))))
            if math.isfinite(st.top1_prob):
                vals["top1_prob"].append(float(st.top1_prob))

        ref_mu: dict[str, float] = {}
        ref_sd: dict[str, float] = {}
        for k, d_val in default_mu.items():
            if vals[k]:
                arr = np.asarray(vals[k], dtype=np.float64)
                ref_mu[k] = float(np.mean(arr))
                ref_sd[k] = max(float(np.std(arr)), 1e-6)
            else:
                ref_mu[k] = d_val
                ref_sd[k] = 1.0
        return ref_mu, ref_sd

    def _compute_global_ctx_shift2(
        self,
        ctx: str,
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
        ref_stats: Mapping[str, ControlOnlyGeneStats],
    ) -> float:
        if ctx == self.config.ref_context:
            return 0.0
        c_stats = control_stats_by_context.get(ctx, {})
        if not c_stats:
            return 0.0
        shared = sorted(set(c_stats) & set(ref_stats))
        if not shared:
            return 0.0
        g_diffs: list[float] = []
        for gid in shared:
            sc = c_stats[gid]
            sh = ref_stats[gid]
            g_diffs.append(
                float(
                    np.mean(
                        [
                            ((float(sc.entropy) - float(sh.entropy)) / self._ref_sd["entropy"]) ** 2,
                            ((float(sc.ctrl_log_var) - float(sh.ctrl_log_var)) / self._ref_sd["ctrl_log_var"]) ** 2,
                            (
                                (
                                    math.log1p(max(float(sc.mean_reads), 0.0))
                                    - math.log1p(max(float(sh.mean_reads), 0.0))
                                )
                                / self._ref_sd["log_reads"]
                            )
                            ** 2,
                            ((float(sc.top1_prob) - float(sh.top1_prob)) / self._ref_sd["top1_prob"]) ** 2,
                        ]
                    )
                )
            )
        return float(np.mean(g_diffs))

    def _sym_features(
        self,
        rec: AmplitudeContrastRecord,
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
        ref_stats: Mapping[str, ControlOnlyGeneStats],
        global_shift_cache: dict[str, float],
    ) -> tuple[np.ndarray, float]:
        """Compute strictly permutation- and sign-reversal-invariant `float64` features and `d2_ctrl`."""
        p_ctrl_sorted = np.sort(np.asarray(rec.p_ctrl, dtype=np.float64))
        abs_de_sorted = np.sort(np.abs(np.asarray(rec.delta_eta, dtype=np.float64)))
        p_ms_sorted = np.sort(np.asarray(rec.p_ms, dtype=np.float64))

        p_c = np.clip(p_ctrl_sorted, 1e-12, 1.0)
        h_rec = float(-np.sum(p_c * np.log(p_c)))
        top1_rec = float(p_ctrl_sorted[-1])
        de_l2 = float(math.sqrt(float(np.sum(abs_de_sorted * abs_de_sorted))))
        p_ms_c = np.clip(p_ms_sorted, 1e-12, 1.0)
        ms_ent = float(-np.sum(p_ms_c * np.log(p_ms_c)))
        k_iso = float(abs_de_sorted.size)

        ctx = rec.cell_context
        gid = rec.gene_id
        st = control_stats_by_context.get(ctx, {}).get(gid)
        hst = ref_stats.get(gid)

        # In-context features `f_sym(r)` anchor on reference-context gene stats (`hst`) when available so
        # `gamma_in` depends solely on `r` and `c_ref`, while unseen context shift acts purely via `d2_ctrl`.
        base_st = hst if hst is not None else st
        n_ctrl = float(base_st.n_ctrl) if base_st is not None else 5.0
        inv_sqrt_n = 1.0 / math.sqrt(max(n_ctrl, 1.0))
        log_reads = (
            float(math.log1p(max(float(base_st.mean_reads), 0.0)))
            if base_st is not None
            else self._ref_mu["log_reads"]
        )
        clv = float(base_st.ctrl_log_var) if base_st is not None else self._ref_mu["ctrl_log_var"]
        bvar = float(base_st.basal_var) if base_st is not None else self._ref_mu["basal_var"]

        ref_ent = float(hst.entropy) if hst is not None else self._ref_mu["entropy"]
        ref_top1 = float(hst.top1_prob) if hst is not None else self._ref_mu["top1_prob"]
        d_rec_ent = abs(h_rec - ref_ent) / self._ref_sd["entropy"]
        d_rec_top1 = abs(top1_rec - ref_top1) / self._ref_sd["top1_prob"]

        # Cross-context control-only shift `d2_ctrl(c, c_ref, g)` (identically 0.0 when `c == c_ref`)
        if ctx == self.config.ref_context:
            d2_ctx = 0.0
        else:
            if ctx not in global_shift_cache:
                global_shift_cache[ctx] = self._compute_global_ctx_shift2(ctx, control_stats_by_context, ref_stats)
            global_shift2 = global_shift_cache[ctx]

            if st is not None and hst is not None:
                diffs = [
                    (float(st.entropy) - float(hst.entropy)) / self._ref_sd["entropy"],
                    (float(st.norm_entropy) - float(hst.norm_entropy)) / self._ref_sd["norm_entropy"],
                    (float(st.ctrl_log_var) - float(hst.ctrl_log_var)) / self._ref_sd["ctrl_log_var"],
                    (float(st.basal_var) - float(hst.basal_var)) / self._ref_sd["basal_var"],
                    (
                        math.log1p(max(float(st.mean_reads), 0.0))
                        - math.log1p(max(float(hst.mean_reads), 0.0))
                    )
                    / self._ref_sd["log_reads"],
                    (float(st.top1_prob) - float(hst.top1_prob)) / self._ref_sd["top1_prob"],
                ]
                gene_shift2 = float(np.mean(np.square(diffs)))
            elif st is not None:
                diffs = [
                    (float(st.entropy) - self._ref_mu["entropy"]) / self._ref_sd["entropy"],
                    (float(st.norm_entropy) - self._ref_mu["norm_entropy"]) / self._ref_sd["norm_entropy"],
                    (float(st.ctrl_log_var) - self._ref_mu["ctrl_log_var"]) / self._ref_sd["ctrl_log_var"],
                    (float(st.basal_var) - self._ref_mu["basal_var"]) / self._ref_sd["basal_var"],
                    (math.log1p(max(float(st.mean_reads), 0.0)) - self._ref_mu["log_reads"]) / self._ref_sd["log_reads"],
                    (float(st.top1_prob) - self._ref_mu["top1_prob"]) / self._ref_sd["top1_prob"],
                ]
                gene_shift2 = float(np.mean(np.square(diffs)))
            else:
                gene_shift2 = 0.0

            d2_ctx = max(0.0, gene_shift2 + global_shift2)

        feat = np.array(
            [
                h_rec,
                top1_rec,
                de_l2,
                abs(h_rec - ms_ent),
                k_iso,
                inv_sqrt_n,
                log_reads,
                clv,
                bvar,
                d_rec_ent,
                d_rec_top1,
            ],
            dtype=np.float64,
        )
        return feat, d2_ctx

    def fit(
        self,
        train_records: Sequence[AmplitudeContrastRecord],
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    ) -> ControlOnlyAmplitudeCalibrator:
        """Fit strictly on `config.ref_context` (`HepG2`) `train_records` + control-only stats.

        Raises `ValueError` if any record in `train_records` has `cell_context != config.ref_context`
        or missing `p_trt`.
        """
        if not train_records:
            raise ValueError("train_records must be non-empty.")

        contexts_seen: set[str] = set()
        for rec in train_records:
            if rec.cell_context != self.config.ref_context:
                raise ValueError(
                    f"Strict train-only invariant violated: received cell_context={rec.cell_context!r} "
                    f"in fit(), expected strictly {self.config.ref_context!r} (0 K562 treated rows allowed)."
                )
            if rec.regime.strip().lower() in _FORBIDDEN_FIT_REGIMES:
                raise ValueError(
                    f"Strict 0-val/0-test fit invariant violated: received regime={rec.regime!r} "
                    f"on ({rec.sample_id!r}, {rec.gene_id!r}) in fit()."
                )
            if rec.p_trt is None:
                raise ValueError(f"Training record ({rec.sample_id!r}, {rec.gene_id!r}) is missing p_trt.")
            contexts_seen.add(rec.cell_context)

        fit_recs = [r for r in train_records if float(r.ident_weight) > 0.0]
        if not fit_recs:
            raise ValueError("train_records contains no records with positive ident_weight.")

        ref_stats = dict(control_stats_by_context.get(self.config.ref_context, {}))
        self._ref_stats_snapshot = ref_stats
        self._ref_mu, self._ref_sd = self._compute_ref_moments(ref_stats)

        global_shift_cache: dict[str, float] = {self.config.ref_context: 0.0}
        x_list: list[np.ndarray] = []
        de2_vals: list[float] = []
        for rec in fit_recs:
            f, _ = self._sym_features(rec, control_stats_by_context, ref_stats, global_shift_cache)
            x_list.append(f)
            abs_de = np.sort(np.abs(np.asarray(rec.delta_eta, dtype=np.float64)))
            de2_vals.append(float(np.sum(abs_de * abs_de)))

        x_fit = np.stack(x_list, axis=0)
        mu_x = np.mean(x_fit, axis=0, keepdims=True)
        sd_x_raw = np.std(x_fit, axis=0, keepdims=True)
        sd_x = np.where(sd_x_raw > 1e-6, sd_x_raw, 1.0)
        z_fit = (x_fit - mu_x) / sd_x

        self._mu_x = mu_x
        self._sd_x = sd_x
        self._alpha_wiener = float(math.sqrt(max(float(np.mean(de2_vals)), 1.0)))

        by_k: dict[int, list[int]] = defaultdict(list)
        for i, rec in enumerate(fit_recs):
            by_k[int(np.asarray(rec.delta_eta).shape[0])].append(i)

        device = torch.device("cpu")
        batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        for _, idxs in sorted(by_k.items()):
            xb = torch.tensor(z_fit[idxs], dtype=torch.float32, device=device)
            ab = torch.tensor(
                np.stack([np.asarray(fit_recs[i].anchor_logits, dtype=np.float32) for i in idxs]),
                dtype=torch.float32,
                device=device,
            )
            db = torch.tensor(
                np.stack([np.asarray(fit_recs[i].delta_eta, dtype=np.float32) for i in idxs]),
                dtype=torch.float32,
                device=device,
            )
            pb = torch.tensor(
                np.stack([_normalize_simplex_f64(fit_recs[i].p_trt).astype(np.float32) for i in idxs]),  # type: ignore[arg-type]
                dtype=torch.float32,
                device=device,
            )
            wb = torch.tensor([float(fit_recs[i].ident_weight) for i in idxs], dtype=torch.float32, device=device)
            batches.append((xb, ab, db, pb, wb))

        torch.manual_seed(self.config.seed)
        amp_net = nn.Sequential(
            nn.Linear(int(x_fit.shape[1]), self.config.hidden_dim),
            nn.LayerNorm(self.config.hidden_dim),
            nn.GELU(),
            nn.Linear(self.config.hidden_dim, 1),
        ).to(device)
        nn.init.zeros_(amp_net[-1].weight)
        nn.init.zeros_(amp_net[-1].bias)
        opt = torch.optim.AdamW(amp_net.parameters(), lr=self.config.lr, weight_decay=self.config.weight_decay)

        for _ in range(max(self.config.epochs, 0)):
            amp_net.train()
            for xb, ab, db, pb, wb in batches:
                opt.zero_grad()
                gamma = torch.exp(0.25 * torch.tanh(amp_net(xb)))
                logits = ab + gamma * db
                p_pred = torch.softmax(logits, dim=-1)
                m = 0.5 * (p_pred + pb)
                kl1 = (pb * torch.log(torch.clamp(pb, min=1e-12) / torch.clamp(m, min=1e-12))).sum(dim=-1)
                kl2 = (p_pred * torch.log(torch.clamp(p_pred, min=1e-12) / torch.clamp(m, min=1e-12))).sum(dim=-1)
                jsd_loss = (0.5 * (kl1 + kl2) * wb).mean()
                reg = self.config.prior_lambda * ((gamma - 1.0) ** 2).mean()
                (jsd_loss + reg).backward()
                opt.step()

        # Freeze weights in CPU float64 for exact < 1e-12 site-swap and pair-reversal equivariance.
        self._amp_net_f64 = amp_net.to(device=torch.device("cpu"), dtype=torch.float64).eval()
        self._fit_contexts_seen = frozenset(contexts_seen)
        self._k562_treated_rows_in_fit = 0
        self._is_fitted = True
        return self

    def predict_gamma(
        self,
        records: Sequence[AmplitudeContrastRecord],
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    ) -> dict[tuple[str, str], float]:
        """Predict strictly positive, swap-invariant amplitude factor `gamma` for each `(sample_id, gene_id)`."""
        if not self._is_fitted or self._amp_net_f64 is None or self._mu_x is None or self._sd_x is None:
            raise RuntimeError("ControlOnlyAmplitudeCalibrator must be fitted before calling predict_gamma.")
        if not records:
            return {}

        ref_stats = control_stats_by_context.get(self.config.ref_context) or self._ref_stats_snapshot
        global_shift_cache: dict[str, float] = {self.config.ref_context: 0.0}

        feats: list[np.ndarray] = []
        d2_list: list[float] = []
        for rec in records:
            f, d2 = self._sym_features(rec, control_stats_by_context, ref_stats, global_shift_cache)
            feats.append(f)
            d2_list.append(d2)

        x_mat = np.stack(feats, axis=0)
        z_mat = (x_mat - self._mu_x) / self._sd_x

        out: dict[tuple[str, str], float] = {}
        with torch.no_grad():
            for idx, rec in enumerate(records):
                z_row = torch.tensor(z_mat[idx : idx + 1], dtype=torch.float64, device=torch.device("cpu"))
                raw_val = float(self._amp_net_f64(z_row).item())
                g_in = math.exp(0.25 * math.tanh(raw_val))
                wiener_factor = 1.0 / (1.0 + self._alpha_wiener * d2_list[idx])
                gamma = float(np.clip(g_in * wiener_factor, self.config.gamma_min, self.config.gamma_max))
                out[(rec.sample_id, rec.gene_id)] = gamma
        return out

    def apply_calibration(
        self,
        records: Sequence[AmplitudeContrastRecord],
        control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    ) -> tuple[dict[tuple[str, str], float], dict[tuple[str, str], np.ndarray]]:
        """Return `(gammas, calibrated_pi)` where `calibrated_pi = softmax(anchor_logits + gamma * delta_eta)`."""
        gammas = self.predict_gamma(records, control_stats_by_context)
        calibrated_pi: dict[tuple[str, str], np.ndarray] = {}
        for rec in records:
            key = (rec.sample_id, rec.gene_id)
            gamma = gammas[key]
            logits = np.asarray(rec.anchor_logits, dtype=np.float64) + gamma * np.asarray(
                rec.delta_eta, dtype=np.float64
            )
            calibrated_pi[key] = _softmax_f64(logits)
        return gammas, calibrated_pi


def _paired_gene_bootstrap_cis(
    records: Sequence[AmplitudeContrastRecord],
    w_arr: np.ndarray,
    raw_jsds: Sequence[float],
    cal_jsds: Sequence[float],
    ms_jsds: Sequence[float],
    *,
    raw_jsd: float,
    cal_jsd: float,
    ms_jsd: float,
    n_bootstrap: int,
    seed: int,
) -> tuple[int, float, float, float, float]:
    gene_w: dict[str, float] = defaultdict(float)
    gene_raw: dict[str, float] = defaultdict(float)
    gene_cal: dict[str, float] = defaultdict(float)
    gene_ms: dict[str, float] = defaultdict(float)
    for i, rec in enumerate(records):
        wi = float(w_arr[i])
        gene_w[rec.gene_id] += wi
        gene_raw[rec.gene_id] += wi * raw_jsds[i]
        gene_cal[rec.gene_id] += wi * cal_jsds[i]
        gene_ms[rec.gene_id] += wi * ms_jsds[i]

    sorted_genes = sorted(gene_w.keys())
    n_genes = len(sorted_genes)
    if n_genes <= 1 or n_bootstrap <= 0:
        d_raw = raw_jsd - cal_jsd
        d_ms = ms_jsd - cal_jsd
        return n_genes, d_raw, d_raw, d_ms, d_ms

    gw_arr = np.asarray([gene_w[g] for g in sorted_genes], dtype=np.float64)
    graw_arr = np.asarray([gene_raw[g] for g in sorted_genes], dtype=np.float64)
    gcal_arr = np.asarray([gene_cal[g] for g in sorted_genes], dtype=np.float64)
    gms_arr = np.asarray([gene_ms[g] for g in sorted_genes], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_genes, size=(n_bootstrap, n_genes))
    bw = np.sum(gw_arr[boot_idx], axis=1)
    safe_bw = np.where(bw > 0.0, bw, 1.0)
    b_raw = np.sum(graw_arr[boot_idx], axis=1) / safe_bw
    b_cal = np.sum(gcal_arr[boot_idx], axis=1) / safe_bw
    b_ms = np.sum(gms_arr[boot_idx], axis=1) / safe_bw
    ci_raw_lo, ci_raw_hi = (float(x) for x in np.quantile(b_raw - b_cal, [0.025, 0.975]))
    ci_ms_lo, ci_ms_hi = (float(x) for x in np.quantile(b_ms - b_cal, [0.025, 0.975]))
    return n_genes, ci_raw_lo, ci_raw_hi, ci_ms_lo, ci_ms_hi


def evaluate_amplitude_predictions(
    records: Sequence[AmplitudeContrastRecord],
    gammas: Mapping[tuple[str, str], float],
    *,
    split_name: str,
    n_bootstrap: int = 1000,
    seed: int = 1337,
) -> AmplitudeSplitMetrics:
    """Compute `ident_weight`-weighted JSD, `REC vs MeanShift`, Systema `Pearson Delta_pert`, and paired gene CIs."""
    if not records:
        raise ValueError(f"evaluate_amplitude_predictions received empty records for split {split_name!r}.")

    weights: list[float] = []
    raw_jsds: list[float] = []
    cal_jsds: list[float] = []
    ms_jsds: list[float] = []
    gamma_vals: list[float] = []

    raw_pi_map: dict[tuple[str, str], np.ndarray] = {}
    cal_pi_map: dict[tuple[str, str], np.ndarray] = {}
    obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
    ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
    zo1_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pert_map: dict[tuple[str, str], str] = {}

    for rec in records:
        if rec.p_trt is None:
            raise ValueError(f"Record ({rec.sample_id!r}, {rec.gene_id!r}) missing p_trt in evaluation.")
        key = (rec.sample_id, rec.gene_id)
        if key not in gammas:
            raise ValueError(f"Missing gamma prediction for record key {key!r}.")

        g_val = float(gammas[key])
        if not math.isfinite(g_val) or g_val <= 0.0:
            raise ValueError(f"Non-positive or non-finite gamma {g_val!r} for key {key!r}.")

        anc = np.asarray(rec.anchor_logits, dtype=np.float64)
        de = np.asarray(rec.delta_eta, dtype=np.float64)
        p_obs = _normalize_simplex_f64(rec.p_trt)
        p_ctrl = _normalize_simplex_f64(rec.p_ctrl)
        p_ms = _normalize_simplex_f64(rec.p_ms)
        p_raw = _softmax_f64(anc + de)
        p_cal = _softmax_f64(anc + g_val * de)

        w_val = float(rec.ident_weight)
        weights.append(w_val if math.isfinite(w_val) and w_val > 0.0 else 0.0)
        raw_jsds.append(_jsd_float64(p_obs, p_raw))
        cal_jsds.append(_jsd_float64(p_obs, p_cal))
        ms_jsds.append(_jsd_float64(p_obs, p_ms))
        gamma_vals.append(g_val)

        raw_pi_map[key] = p_raw
        cal_pi_map[key] = p_cal
        obs_pi_map[key] = p_obs
        ctrl_pi_map[key] = p_ctrl
        pert_map[key] = rec.perturbation_id
        if rec.p_zo1 is not None:
            zo1_pi_map[key] = _normalize_simplex_f64(rec.p_zo1)

    w_arr = np.asarray(weights, dtype=np.float64)
    total_w = float(np.sum(w_arr))
    if total_w <= 0.0:
        w_arr = np.ones_like(w_arr)
        total_w = float(np.sum(w_arr))

    raw_jsd = float(np.sum(w_arr * np.asarray(raw_jsds, dtype=np.float64)) / total_w)
    cal_jsd = float(np.sum(w_arr * np.asarray(cal_jsds, dtype=np.float64)) / total_w)
    ms_jsd = float(np.sum(w_arr * np.asarray(ms_jsds, dtype=np.float64)) / total_w)

    jsd_gain_vs_raw = raw_jsd - cal_jsd
    raw_rec = (1.0 - raw_jsd / ms_jsd) if ms_jsd > 1e-12 else 0.0
    cal_rec = (1.0 - cal_jsd / ms_jsd) if ms_jsd > 1e-12 else 0.0

    raw_sys = compute_systema_pearson_delta_pert(raw_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
    cal_sys = compute_systema_pearson_delta_pert(cal_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
    zo1_sys = (
        compute_systema_pearson_delta_pert(zo1_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map)
        if zo1_pi_map
        else None
    )

    n_genes, ci_raw_lo, ci_raw_hi, ci_ms_lo, ci_ms_hi = _paired_gene_bootstrap_cis(
        records,
        w_arr,
        raw_jsds,
        cal_jsds,
        ms_jsds,
        raw_jsd=raw_jsd,
        cal_jsd=cal_jsd,
        ms_jsd=ms_jsd,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )

    return AmplitudeSplitMetrics(
        split_name=split_name,
        n_contrasts=len(records),
        n_genes=n_genes,
        mean_gamma=float(np.mean(gamma_vals)),
        raw_jsd=raw_jsd,
        calibrated_jsd=cal_jsd,
        meanshift_jsd=ms_jsd,
        jsd_gain_vs_raw=jsd_gain_vs_raw,
        raw_rec_vs_meanshift=raw_rec,
        calibrated_rec_vs_meanshift=cal_rec,
        raw_systema_pearson=float(raw_sys),
        calibrated_systema_pearson=float(cal_sys),
        zo1_systema_pearson=float(zo1_sys) if zo1_sys is not None else None,
        paired_bootstrap_ci_low_vs_raw=ci_raw_lo,
        paired_bootstrap_ci_high_vs_raw=ci_raw_hi,
        paired_bootstrap_ci_low_vs_meanshift=ci_ms_lo,
        paired_bootstrap_ci_high_vs_meanshift=ci_ms_hi,
    )


def _permute_record(rec: AmplitudeContrastRecord, perm: np.ndarray) -> AmplitudeContrastRecord:
    return AmplitudeContrastRecord(
        sample_id=rec.sample_id,
        gene_id=rec.gene_id,
        perturbation_id=rec.perturbation_id,
        cell_context=rec.cell_context,
        regime=rec.regime,
        ident_weight=rec.ident_weight,
        anchor_logits=np.asarray(rec.anchor_logits, dtype=np.float64)[perm],
        delta_eta=np.asarray(rec.delta_eta, dtype=np.float64)[perm],
        p_ctrl=np.asarray(rec.p_ctrl, dtype=np.float64)[perm],
        p_ms=np.asarray(rec.p_ms, dtype=np.float64)[perm],
        p_trt=np.asarray(rec.p_trt, dtype=np.float64)[perm] if rec.p_trt is not None else None,
        p_zo1=np.asarray(rec.p_zo1, dtype=np.float64)[perm] if rec.p_zo1 is not None else None,
    )


def audit_amplitude_swap_equivariance(
    calibrator: ControlOnlyAmplitudeCalibrator,
    records: Sequence[AmplitudeContrastRecord],
    control_stats_by_context: Mapping[str, Mapping[str, ControlOnlyGeneStats]],
    *,
    tol: float = AMPLITUDE_SWAP_TOL,
    seed: int = 1337,
) -> AmplitudeSwapAuditReport:
    """Verify exact `CPU float64` isoform-permutation & pair-reversal equivariance (`< 1e-12`)."""
    if not calibrator.is_fitted:
        raise RuntimeError("calibrator must be fitted before auditing swap equivariance.")
    if not records:
        raise ValueError("records must be non-empty for swap equivariance audit.")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0:
        raise ValueError(f"tol must be finite and strictly positive, got {tol!r}.")

    orig_gammas, orig_pis = calibrator.apply_calibration(records, control_stats_by_context)
    rng = np.random.default_rng(seed)

    max_gamma_swap_err = 0.0
    max_pi_swap_err = 0.0
    max_pair_reversal_err = 0.0

    for rec in records:
        key = (rec.sample_id, rec.gene_id)
        orig_g = orig_gammas[key]
        orig_p = orig_pis[key]
        k_iso = int(orig_p.shape[0])

        # 1. Site-swap / random non-trivial isoform permutation
        if k_iso >= 2:
            perm = rng.permutation(k_iso)
            if np.array_equal(perm, np.arange(k_iso)):
                perm = perm[::-1]
        else:
            perm = np.arange(k_iso)

        swapped_rec = _permute_record(rec, perm)
        sw_g_map, sw_p_map = calibrator.apply_calibration([swapped_rec], control_stats_by_context)
        gamma_err = abs(sw_g_map[key] - orig_g)
        pi_err = float(np.max(np.abs(sw_p_map[key] - orig_p[perm])))
        max_gamma_swap_err = max(max_gamma_swap_err, gamma_err)
        max_pi_swap_err = max(max_pi_swap_err, pi_err)

        # 2. Pair-reversal: both full order reversal `[::-1]` and sign-reversal `delta_eta -> -delta_eta`
        rev_perm = np.arange(k_iso - 1, -1, -1)
        rev_rec = _permute_record(rec, rev_perm)
        rv_g_map, rv_p_map = calibrator.apply_calibration([rev_rec], control_stats_by_context)
        rev_g_err = abs(rv_g_map[key] - orig_g)
        rev_p_err = float(np.max(np.abs(rv_p_map[key] - orig_p[rev_perm])))

        neg_rec = AmplitudeContrastRecord(
            sample_id=rec.sample_id,
            gene_id=rec.gene_id,
            perturbation_id=rec.perturbation_id,
            cell_context=rec.cell_context,
            regime=rec.regime,
            ident_weight=rec.ident_weight,
            anchor_logits=np.asarray(rec.anchor_logits, dtype=np.float64),
            delta_eta=-np.asarray(rec.delta_eta, dtype=np.float64),
            p_ctrl=np.asarray(rec.p_ctrl, dtype=np.float64),
            p_ms=np.asarray(rec.p_ms, dtype=np.float64),
            p_trt=rec.p_trt,
            p_zo1=rec.p_zo1,
        )
        neg_g_map, neg_p_map = calibrator.apply_calibration([neg_rec], control_stats_by_context)
        neg_g_err = abs(neg_g_map[key] - orig_g)
        expected_neg_pi = _softmax_f64(
            np.asarray(rec.anchor_logits, dtype=np.float64) - orig_g * np.asarray(rec.delta_eta, dtype=np.float64)
        )
        neg_p_err = float(np.max(np.abs(neg_p_map[key] - expected_neg_pi)))

        max_pair_reversal_err = max(max_pair_reversal_err, rev_g_err, rev_p_err, neg_g_err, neg_p_err)

    passed = (
        (max_gamma_swap_err < tol_f)
        and (max_pi_swap_err < tol_f)
        and (max_pair_reversal_err < tol_f)
    )
    return AmplitudeSwapAuditReport(
        n_records_audited=len(records),
        max_gamma_swap_err=max_gamma_swap_err,
        max_pi_swap_err=max_pi_swap_err,
        max_pair_reversal_err=max_pair_reversal_err,
        tolerance=tol_f,
        passed=passed,
    )


def compute_oracle_amplitude_diagnostic(
    records: Sequence[AmplitudeContrastRecord],
    control_only_jsd: float,
    *,
    target_context: str,
    split_name: str,
) -> OracleAmplitudeDiagnostic:
    """Compute secondary `ORACLE_DIAGNOSTIC_ONLY` scalar-gamma upper bound (never used in production predictions)."""
    if not records:
        raise ValueError(f"compute_oracle_amplitude_diagnostic received empty records for {split_name!r}.")

    weights: list[float] = []
    obs_list: list[np.ndarray] = []
    anc_list: list[np.ndarray] = []
    de_list: list[np.ndarray] = []
    ms_jsds: list[float] = []

    obs_pi_map: dict[tuple[str, str], np.ndarray] = {}
    ctrl_pi_map: dict[tuple[str, str], np.ndarray] = {}
    pert_map: dict[tuple[str, str], str] = {}

    for rec in records:
        if rec.p_trt is None:
            raise ValueError(f"Record ({rec.sample_id!r}, {rec.gene_id!r}) missing p_trt for oracle diagnostic.")
        key = (rec.sample_id, rec.gene_id)
        p_obs = _normalize_simplex_f64(rec.p_trt)
        p_ms = _normalize_simplex_f64(rec.p_ms)
        w_val = float(rec.ident_weight)
        weights.append(w_val if math.isfinite(w_val) and w_val > 0.0 else 0.0)
        obs_list.append(p_obs)
        anc_list.append(np.asarray(rec.anchor_logits, dtype=np.float64))
        de_list.append(np.asarray(rec.delta_eta, dtype=np.float64))
        ms_jsds.append(_jsd_float64(p_obs, p_ms))

        obs_pi_map[key] = p_obs
        ctrl_pi_map[key] = _normalize_simplex_f64(rec.p_ctrl)
        pert_map[key] = rec.perturbation_id

    w_arr = np.asarray(weights, dtype=np.float64)
    total_w = float(np.sum(w_arr))
    if total_w <= 0.0:
        w_arr = np.ones_like(w_arr)
        total_w = float(np.sum(w_arr))
    ms_jsd = float(np.sum(w_arr * np.asarray(ms_jsds, dtype=np.float64)) / total_w)

    grid = np.linspace(0.05, 1.50, 146, dtype=np.float64)
    best_gamma = 1.0
    best_jsd = float("inf")
    for cand_g in grid:
        g_f = float(cand_g)
        jsd_sum = 0.0
        for i in range(len(records)):
            p_pred = _softmax_f64(anc_list[i] + g_f * de_list[i])
            jsd_sum += float(w_arr[i]) * _jsd_float64(obs_list[i], p_pred)
        cand_jsd = jsd_sum / total_w
        if cand_jsd < best_jsd:
            best_jsd = cand_jsd
            best_gamma = g_f

    oracle_pi_map: dict[tuple[str, str], np.ndarray] = {}
    for i, rec in enumerate(records):
        oracle_pi_map[(rec.sample_id, rec.gene_id)] = _softmax_f64(anc_list[i] + best_gamma * de_list[i])

    oracle_sys = compute_systema_pearson_delta_pert(
        oracle_pi_map, obs_pi_map, ctrl_pi_map, perturbation_by_key=pert_map
    )
    oracle_rec = (1.0 - best_jsd / ms_jsd) if ms_jsd > 1e-12 else 0.0
    ctrl_only_f = float(control_only_jsd)

    return OracleAmplitudeDiagnostic(
        diagnostic_marker=ORACLE_DIAGNOSTIC_MARKER,
        target_context=target_context,
        split_name=split_name,
        oracle_scalar_gamma=best_gamma,
        oracle_jsd=best_jsd,
        oracle_rec_vs_meanshift=oracle_rec,
        oracle_systema_pearson=float(oracle_sys),
        control_only_jsd=ctrl_only_f,
        gap_to_oracle_jsd=ctrl_only_f - best_jsd,
        notes=(
            "ORACLE_DIAGNOSTIC_ONLY: scalar gamma grid-searched over [0.05, 1.50] on target-context "
            "records for upper-bound reporting only; strictly excluded from production calibration."
        ),
    )
