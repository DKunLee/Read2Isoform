"""Stiff-safe `0-720 h` event-aligned `ETD2RK` closed-loop ODE & longitudinal calibrator (`M17-T1`)."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import minimize

ETD_TAYLOR_THRESHOLD: float = 1e-6
STIFF_REL_L2_TOL: float = 1e-3
STIFF_SWAP_TOL: float = 1e-12
STIFF_HORIZON_HOURS: float = 720.0
_Arr = np.ndarray

__all__ = [
    "ETD_TAYLOR_THRESHOLD", "STIFF_HORIZON_HOURS", "STIFF_REL_L2_TOL", "STIFF_SWAP_TOL", "ClosedLoopOdeProblem",
    "ClosedLoopRolloutResult", "ClosedLoopTrajectoryCalibrator", "Etd2rkConfig", "LongitudinalGeneRecord",
    "PerturbationEvent", "StiffSolverAuditReport", "TrajectoryCalibrationConfig", "TrajectoryEvalMetrics",
    "audit_stiff_solver_against_radau", "canonical_closed_loop_rhs", "evaluate_longitudinal_cohort",
    "integrate_closed_loop_etd2rk", "integrate_closed_loop_radau_ref", "phi1_phi2_neg",
]


@dataclass(frozen=True)
class PerturbationEvent:
    t_hour: float
    gene_idx: int
    kd_factor: float

@dataclass(frozen=True)
class ClosedLoopOdeProblem:
    n_genes: int
    k_iso: int
    m0: np.ndarray
    P0: np.ndarray
    alpha_0: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    k_tl: np.ndarray
    w_iso: np.ndarray
    beta_0: float
    w_signed: np.ndarray
    t_eval_hours: np.ndarray
    events: tuple[PerturbationEvent, ...] = ()

@dataclass(frozen=True)
class Etd2rkConfig:
    dt_base_hours: float = 0.25
    dt_event_hours: float = 0.05
    event_window_hours: float = 12.0
    taylor_threshold: float = ETD_TAYLOR_THRESHOLD

@dataclass(frozen=True)
class ClosedLoopRolloutResult:
    t_eval_hours: np.ndarray
    m_traj: np.ndarray
    P_traj: np.ndarray
    psi_traj: np.ndarray
    n_substeps: int
    min_m: float
    min_P: float
    all_finite: bool
    is_qssa: Literal[False]

@dataclass(frozen=True)
class StiffSolverAuditReport:
    rel_l2_m: float
    rel_l2_P: float
    rel_l2_psi: float
    max_abs_swap_err_m: float
    max_abs_swap_err_P: float
    max_abs_swap_err_psi: float
    min_m: float
    min_P: float
    all_finite: bool
    etd2rk_runtime_ms: float
    radau_runtime_ms: float
    passed: bool

@dataclass(frozen=True)
class LongitudinalGeneRecord:
    gene_id: str
    isoform_ids: tuple[str, ...]
    psi_day0: np.ndarray
    expr_day0: np.ndarray
    is_ptc_nmd: np.ndarray
    has_upstream_uorf: np.ndarray
    ms_detected: np.ndarray
    uniprot_canonical_match: np.ndarray
    utr3_length_nt: np.ndarray
    orf_length_nt: np.ndarray
    transcript_length_nt: np.ndarray
    time_hours: tuple[float, ...]
    psi_targets: np.ndarray | None = None

@dataclass(frozen=True)
class TrajectoryCalibrationConfig:
    l2_reg: float = 1e-2
    max_beta0: float = 1.0
    min_log_gamma: float = -7.0
    max_log_gamma: float = 0.0
    seed: int = 42

@dataclass(frozen=True)
class TrajectoryEvalMetrics:
    cohort_name: str
    n_genes: int
    n_timepoints: int
    model_mae: float
    model_jsd: float
    day0_mae: float
    day0_jsd: float
    eq3_decoupled_mae: float
    eq3_decoupled_jsd: float
    linear_ar_mae: float | None
    linear_ar_jsd: float | None
    mae_gain_vs_eq3: float
    jsd_gain_vs_eq3: float
    d037_clean: bool


def _norm_simplex(arr: np.ndarray, axis: int = 0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected finite non-empty simplex array, got shape {a.shape}.")
    pos = np.maximum(a, 0.0)
    sums = np.sum(np.sort(pos, axis=axis), axis=axis, keepdims=True)
    return np.ascontiguousarray(np.where(sums > 0.0, np.divide(pos, np.where(sums > 0.0, sums, 1.0)), 1.0 / float(a.shape[axis])))

def _mean_col_jsd(p: np.ndarray, q: np.ndarray) -> float:
    lm = np.log(np.maximum(0.5 * (p + q), 1e-300))
    kp = np.sum(np.where(p > 0.0, p * (np.log(np.maximum(p, 1e-300)) - lm), 0.0), axis=0)
    kq = np.sum(np.where(q > 0.0, q * (np.log(np.maximum(q, 1e-300)) - lm), 0.0), axis=0)
    return float(np.mean(np.maximum(0.0, 0.5 * (kp + kq))))

def _build_rollout(t_eval: np.ndarray, m_traj: np.ndarray, p_traj: np.ndarray, n_sub: int) -> ClosedLoopRolloutResult:
    psi = _norm_simplex(m_traj, axis=-1) if np.all(np.isfinite(m_traj)) else np.full_like(m_traj, np.nan)
    fin = bool(np.all(np.isfinite(m_traj)) and np.all(np.isfinite(p_traj)) and np.all(np.isfinite(psi)))
    return ClosedLoopRolloutResult(t_eval.copy(), m_traj, p_traj, psi, n_sub, float(np.min(m_traj)), float(np.min(p_traj)), fin, False)

def _validate_events(events: Sequence[PerturbationEvent], n_genes: int) -> tuple[PerturbationEvent, ...]:
    evs = tuple(sorted(events, key=lambda ev: float(ev.t_hour)))
    for ev in evs:
        if not (math.isfinite(float(ev.t_hour)) and 0 <= int(ev.gene_idx) < n_genes and math.isfinite(float(ev.kd_factor)) and float(ev.kd_factor) >= 0.0):
            raise ValueError(f"Invalid PerturbationEvent: {ev!r}.")
    return evs

def _validate_problem(p: ClosedLoopOdeProblem) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, tuple[PerturbationEvent, ...]]:
    g, k = int(p.n_genes), int(p.k_iso)
    if g <= 0 or k <= 0:
        raise ValueError(f"n_genes and k_iso must be > 0, got ({g}, {k}).")
    arrs = [np.asarray(x, dtype=np.float64) for x in (p.m0, p.P0, p.alpha_0, p.delta, p.gamma, p.k_tl, p.w_iso)]
    ws = np.asarray(p.w_signed, dtype=np.float64)
    ws = ws.reshape(g, k, g) if ws.ndim == 2 and ws.shape == (g * k, g) else ws
    t_eval = np.asarray(p.t_eval_hours, dtype=np.float64)
    shapes_ok = all(a.shape == s for a, s in zip(arrs, ((g, k), (g,), (g, k), (g, k), (g,), (g,), (g, k)), strict=True)) and ws.shape == (g, k, g)
    if not shapes_ok:
        raise ValueError("ClosedLoopOdeProblem array shapes are inconsistent with (n_genes, k_iso).")
    if t_eval.ndim != 1 or t_eval.size == 0 or not np.all(np.isfinite(t_eval)) or (t_eval.size > 1 and bool(np.any(np.diff(t_eval) <= 0.0))):
        raise ValueError("t_eval_hours must be finite, non-empty, 1-D, and strictly increasing.")
    nonneg_ok = math.isfinite(float(p.beta_0)) and float(p.beta_0) >= 0.0 and bool(np.all(np.isfinite(ws)))
    if not nonneg_ok or any(not (np.all(np.isfinite(a)) and float(np.min(a)) >= 0.0) for a in arrs):
        raise ValueError("Problem parameters must be finite and non-negative (except finite w_signed).")
    return arrs, ws, t_eval, _validate_events(p.events, g)

def _kd_at(t: float, n_genes: int, events: Sequence[PerturbationEvent]) -> np.ndarray:
    kd = np.ones(n_genes, dtype=np.float64)
    for ev in events:
        if float(ev.t_hour) <= t:
            kd[int(ev.gene_idx)] = float(ev.kd_factor)
    return kd

def _synth(m: _Arr, p: _Arr, p0: _Arr, a0: _Arr, k_tl: _Arr, w_iso: _Arr, b0: float, ws: _Arr, kd: _Arr) -> tuple[_Arr, _Arr]:
    dq = np.tanh((p - p0) / (p0 + 1e-6))
    sm = a0 * kd[:, None] * np.exp(2.0 * np.tanh(0.5 * np.sum(ws * dq[None, None, :], axis=2)))
    wm = np.sum(np.sort(w_iso * m, axis=1), axis=1)
    tot_m = float(np.sum(np.sort(np.sum(np.sort(m, axis=1), axis=1))))
    return sm, (k_tl * wm) / (1.0 + b0 * tot_m)


def phi1_phi2_neg(x: np.ndarray, *, taylor_threshold: float = ETD_TAYLOR_THRESHOLD) -> tuple[np.ndarray, np.ndarray]:
    thresh, arr = float(taylor_threshold), np.asarray(x, dtype=np.float64)
    if not math.isfinite(thresh) or thresh <= 0.0 or not np.all(np.isfinite(arr)) or bool(np.any(arr < 0.0)):
        raise ValueError("Require finite taylor_threshold > 0 and finite non-negative x.")
    small = arr < thresh
    p1, p2 = np.empty_like(arr, dtype=np.float64), np.empty_like(arr, dtype=np.float64)
    if np.any(small):
        xs, x2 = arr[small], arr[small] * arr[small]
        p1[small] = 1.0 - 0.5 * xs + x2 / 6.0 - (x2 * xs) / 24.0 + (x2 * x2) / 120.0
        p2[small] = 0.5 - xs / 6.0 + x2 / 24.0 - (x2 * xs) / 120.0 + (x2 * x2) / 720.0
    if np.any(~small):
        xl = arr[~small]
        em1 = np.expm1(-xl)
        p1[~small], p2[~small] = -em1 / xl, (em1 + xl) / (xl * xl)
    return p1, p2

def canonical_closed_loop_rhs(t: float, m: np.ndarray, P: np.ndarray, problem: ClosedLoopOdeProblem) -> tuple[np.ndarray, np.ndarray]:
    if not math.isfinite(float(t)):
        raise ValueError(f"t must be finite, got {t!r}.")
    (_, p0, a0, delta, gamma, k_tl, w_iso), ws, _, evs = _validate_problem(problem)
    ma, pa = np.asarray(m, dtype=np.float64), np.asarray(P, dtype=np.float64)
    if ma.shape != (problem.n_genes, problem.k_iso) or pa.shape != (problem.n_genes,):
        raise ValueError(f"State shape mismatch: m={ma.shape}, P={pa.shape}.")
    sm, sp = _synth(ma, pa, p0, a0, k_tl, w_iso, float(problem.beta_0), ws, _kd_at(float(t), problem.n_genes, evs))
    return sm - delta * ma, sp - gamma * pa

def integrate_closed_loop_etd2rk(problem: ClosedLoopOdeProblem, cfg: Etd2rkConfig | None = None) -> ClosedLoopRolloutResult:
    conf = cfg or Etd2rkConfig()
    if conf.dt_base_hours <= 0.0 or conf.dt_event_hours <= 0.0 or conf.event_window_hours < 0.0:
        raise ValueError("Etd2rkConfig step sizes must be > 0 and event_window_hours >= 0.")
    (m0, p0, a0, delta, gamma, k_tl, w_iso), ws, t_eval, evs = _validate_problem(problem)
    g, k, n_eval, b0 = problem.n_genes, problem.k_iso, int(t_eval.size), float(problem.beta_0)
    m_traj, p_traj = np.empty((n_eval, g, k), dtype=np.float64), np.empty((n_eval, g), dtype=np.float64)
    m_c, p_c = m0.copy(), p0.copy()
    m_traj[0], p_traj[0] = m_c, p_c
    t0, t_end, ev_t, win = float(t_eval[0]), float(t_eval[-1]), [float(ev.t_hour) for ev in evs], float(conf.event_window_hours)
    stops = sorted({*(float(v) for v in t_eval), *(t for t in ev_t if t0 < t < t_end), *(t + win for t in ev_t if t0 < t + win < t_end)})
    eval_idx, n_sub = 1, 0
    for ta, tb in zip(stops[:-1], stops[1:], strict=True):
        if (span := tb - ta) <= 0.0:
            continue
        kd = _kd_at(ta, g, evs)
        in_win = any(te <= ta + 1e-12 and ta < te + win - 1e-12 for te in ev_t)
        n_steps = max(1, int(math.ceil(span / float(conf.dt_event_hours if in_win else conf.dt_base_hours))))
        h = span / float(n_steps)
        em, ep = np.exp(-delta * h), np.exp(-gamma * h)
        p1m, p2m = phi1_phi2_neg(delta * h, taylor_threshold=conf.taylor_threshold)
        p1p, p2p = phi1_phi2_neg(gamma * h, taylor_threshold=conf.taylor_threshold)
        c1m, c2m, hp1m = h * np.maximum(p1m - p2m, 0.0), h * p2m, h * p1m
        c1p, c2p, hp1p = h * np.maximum(p1p - p2p, 0.0), h * p2p, h * p1p
        for _ in range(n_steps):
            nm0, np0 = _synth(m_c, p_c, p0, a0, k_tl, w_iso, b0, ws, kd)
            nm1, np1 = _synth(em * m_c + hp1m * nm0, ep * p_c + hp1p * np0, p0, a0, k_tl, w_iso, b0, ws, kd)
            m_c, p_c = em * m_c + c1m * nm0 + c2m * nm1, ep * p_c + c1p * np0 + c2p * np1
        n_sub += n_steps
        while eval_idx < n_eval and abs(float(t_eval[eval_idx]) - tb) <= 1e-12 * max(1.0, abs(tb)):
            m_traj[eval_idx], p_traj[eval_idx] = m_c, p_c
            eval_idx += 1
    return _build_rollout(t_eval, m_traj, p_traj, n_sub)


def integrate_closed_loop_radau_ref(problem: ClosedLoopOdeProblem, *, rtol: float = 1e-12, atol: float = 1e-14) -> ClosedLoopRolloutResult:
    if rtol <= 0.0 or atol <= 0.0:
        raise ValueError(f"rtol and atol must be > 0, got ({rtol}, {atol}).")
    (m0, p0, a0, delta, gamma, k_tl, w_iso), ws, t_eval, evs = _validate_problem(problem)
    g, k, n_eval, b0, m_sz = problem.n_genes, problem.k_iso, int(t_eval.size), float(problem.beta_0), problem.n_genes * problem.k_iso
    m_traj, p_traj = np.empty((n_eval, g, k), dtype=np.float64), np.empty((n_eval, g), dtype=np.float64)
    m_traj[0], p_traj[0] = m0, p0
    t0, t_end = float(t_eval[0]), float(t_eval[-1])
    breaks = sorted({t0, t_end, *(float(ev.t_hour) for ev in evs if t0 < float(ev.t_hour) < t_end)})
    y_c, n_sub = np.concatenate([m0.reshape(m_sz), p0.reshape(g)]), 0
    for ta, tb in zip(breaks[:-1], breaks[1:], strict=True):
        kd, ev_idx = _kd_at(ta, g, evs), np.flatnonzero((t_eval > ta) & (t_eval <= tb))
        seg_t = [float(t_eval[i]) for i in ev_idx]
        if not seg_t or seg_t[-1] < tb:
            seg_t.append(tb)
        def _rhs(_t: float, y: _Arr, _kd: _Arr = kd) -> _Arr:
            ms, ps = y[:m_sz].reshape(g, k), y[m_sz:]
            sm, sp = _synth(ms, ps, p0, a0, k_tl, w_iso, b0, ws, _kd)
            return np.concatenate([(sm - delta * ms).reshape(m_sz), sp - gamma * ps])
        sol = solve_ivp(_rhs, (ta, tb), y_c, method="Radau", t_eval=np.asarray(seg_t, dtype=np.float64), rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"Radau integration failed on [{ta}, {tb}]: {sol.message}")
        n_sub, y_c = n_sub + int(sol.nfev), sol.y[:, -1].copy()
        for ci, oi in enumerate(ev_idx):
            m_traj[oi], p_traj[oi] = sol.y[:m_sz, ci].reshape(g, k), sol.y[m_sz:, ci]
    return _build_rollout(t_eval, m_traj, p_traj, n_sub)


def audit_stiff_solver_against_radau(
    problem: ClosedLoopOdeProblem, cfg: Etd2rkConfig | None = None, *, rel_l2_tol: float = STIFF_REL_L2_TOL, swap_tol: float = STIFF_SWAP_TOL
) -> StiffSolverAuditReport:
    t0 = time.perf_counter()
    etd = integrate_closed_loop_etd2rk(problem, cfg)
    etd_ms, t1 = (time.perf_counter() - t0) * 1000.0, time.perf_counter()
    ref = integrate_closed_loop_radau_ref(problem, rtol=1e-12, atol=1e-14)
    radau_ms = (time.perf_counter() - t1) * 1000.0
    rel_m, rel_p, rel_psi = (
        float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))
        for a, b in ((etd.m_traj, ref.m_traj), (etd.P_traj, ref.P_traj), (etd.psi_traj, ref.psi_traj))
    )
    if problem.k_iso >= 2:
        perm = [1, 0, *range(2, problem.k_iso)]
        ws = np.asarray(problem.w_signed, dtype=np.float64)
        ws = ws.reshape(problem.n_genes, problem.k_iso, problem.n_genes) if ws.ndim == 2 else ws
        sw = replace(
            problem, m0=np.asarray(problem.m0, dtype=np.float64)[:, perm], alpha_0=np.asarray(problem.alpha_0, dtype=np.float64)[:, perm],
            delta=np.asarray(problem.delta, dtype=np.float64)[:, perm], w_iso=np.asarray(problem.w_iso, dtype=np.float64)[:, perm], w_signed=ws[:, perm, :],
        )
        esw = integrate_closed_loop_etd2rk(sw, cfg)
        sw_m = float(np.max(np.abs(esw.m_traj[:, :, perm] - etd.m_traj)))
        sw_p, sw_psi = float(np.max(np.abs(esw.P_traj - etd.P_traj))), float(np.max(np.abs(esw.psi_traj[:, :, perm] - etd.psi_traj)))
    else:
        sw_m = sw_p = sw_psi = 0.0
    fin = bool(etd.all_finite and ref.all_finite)
    passed = bool(fin and etd.is_qssa is False and etd.min_m >= 0.0 and etd.min_P >= 0.0)
    passed = passed and max(rel_m, rel_p, rel_psi) < rel_l2_tol and max(sw_m, sw_p, sw_psi) < swap_tol
    return StiffSolverAuditReport(rel_m, rel_p, rel_psi, sw_m, sw_p, sw_psi, etd.min_m, etd.min_P, fin, etd_ms, radau_ms, passed)


def _gene_features(gene: LongitudinalGeneRecord) -> tuple[np.ndarray, np.ndarray, float, np.ndarray]:
    k, t_arr = len(gene.isoform_ids), np.asarray(gene.time_hours, dtype=np.float64)
    if k == 0 or t_arr.size < 2 or not np.all(np.isfinite(t_arr)) or bool(np.any(np.diff(t_arr) <= 0.0)):
        raise ValueError(f"Gene {gene.gene_id!r} requires >= 1 isoform and >= 2 strictly increasing finite time_hours.")
    psi0, expr0 = _norm_simplex(gene.psi_day0, axis=0), np.maximum(np.asarray(gene.expr_day0, dtype=np.float64), 0.0)
    if psi0.shape != (k,) or expr0.shape != (k,):
        raise ValueError(f"Gene {gene.gene_id!r} Day-0 vector length mismatch.")
    lp = np.log(np.clip(psi0, 1e-6, 1.0))
    lp -= float(np.mean(np.sort(lp)))
    ptc, uorf = np.asarray(gene.is_ptc_nmd, dtype=np.float64), np.asarray(gene.has_upstream_uorf, dtype=np.float64)
    ms, unip = np.asarray(gene.ms_detected, dtype=np.float64), np.asarray(gene.uniprot_canonical_match, dtype=np.float64)
    lens = [np.log1p(np.maximum(np.asarray(a, dtype=np.float64), 0.0)) for a in (gene.utr3_length_nt, gene.orf_length_nt, gene.transcript_length_nt)]
    coding = (ms + unip) * (1.0 - np.clip(ptc, 0.0, 1.0)) * (1.0 - 0.5 * np.clip(uorf, 0.0, 1.0))
    feats = np.column_stack([ptc, uorf, ms, unip, *lens, lp, np.log1p(expr0), coding])
    if feats.shape != (k, 10) or not np.all(np.isfinite(feats)):
        raise ValueError(f"Gene {gene.gene_id!r} contains invalid/non-finite isoform features.")
    return feats, lp, float(np.sum(np.sort(expr0))), t_arr[1:] - t_arr[0]


class ClosedLoopTrajectoryCalibrator:
    """Gene-disjoint longitudinal calibrator fitting scalar `beta_0`, turnover `gamma_rel`, and bounded drift on `xu_train`."""

    def __init__(self, config: TrajectoryCalibrationConfig | None = None) -> None:
        self.config = config or TrajectoryCalibrationConfig()
        if self.config.l2_reg < 0.0 or self.config.max_beta0 < 0.0 or self.config.min_log_gamma > self.config.max_log_gamma:
            raise ValueError("Invalid TrajectoryCalibrationConfig bounds or regularization.")
        self._is_fitted, self._beta_0, self._n_train_genes = False, 0.0, 0
        self._gamma_rel = math.exp(0.5 * (self.config.min_log_gamma + self.config.max_log_gamma))
        self._feat_mu, self._feat_sd = np.zeros(10, dtype=np.float64), np.ones(10, dtype=np.float64)
        self._w_direct, self._w_fb = np.zeros(10, dtype=np.float64), np.zeros(10, dtype=np.float64)

    @property
    def is_fitted(self) -> bool: return self._is_fitted
    @property
    def beta_0(self) -> float: return self._beta_0
    @property
    def gamma_rel(self) -> float: return self._gamma_rel
    @property
    def n_train_genes(self) -> int: return self._n_train_genes

    @staticmethod
    def _pred(fs: np.ndarray, lp: np.ndarray, te: float, dt: np.ndarray, b0: float, gam: float, wd: np.ndarray, wf: np.ndarray) -> np.ndarray:
        raw = fs @ wd + (1.0 / (1.0 + b0 * te)) * (fs @ wf)
        drift = 2.0 * np.tanh(0.5 * (raw - float(np.mean(np.sort(raw)))))
        eta = lp[:, None] + drift[:, None] * (1.0 - np.exp(-gam * dt))[None, :]
        exps = np.exp(eta - np.max(eta, axis=0, keepdims=True))
        return np.ascontiguousarray(exps / np.sum(np.sort(exps, axis=0), axis=0, keepdims=True), dtype=np.float64)

    def _warm_start(self, std_p: list[tuple[_Arr, _Arr, float, _Arr, _Arr]], loss_fn, d: int, l2: float) -> tuple[_Arr, float]:
        best_x, best_val = np.zeros(2 + 2 * d, dtype=np.float64), float("inf")
        for b0 in (0.0, min(0.05, self.config.max_beta0), min(0.25, self.config.max_beta0)):
            for lg in np.linspace(self.config.min_log_gamma, self.config.max_log_gamma, 4):
                gam, rx, ry = math.exp(float(lg)), [], []
                for fs, lp, te, dt, tg in std_p:
                    fb, rel_t = np.hstack([fs, (1.0 / (1.0 + b0 * te)) * fs]), 1.0 - np.exp(-gam * dt)
                    lt = np.log(np.clip(tg, 1e-6, 1.0))
                    lt -= np.mean(np.sort(lt, axis=0), axis=0, keepdims=True)
                    rx.extend(float(r) * fb for r in rel_t)
                    ry.extend(np.clip(lt[:, j] - lp, -1.9, 1.9) for j in range(dt.size))
                xm, yv = np.vstack(rx), np.concatenate(ry)
                cand = np.concatenate([[b0, float(lg)], np.linalg.solve(xm.T @ xm + max(l2, 1e-4) * float(xm.shape[0]) * np.eye(2 * d), xm.T @ yv)])
                if (val := loss_fn(cand)) < best_val:
                    best_val, best_x = val, cand
        return best_x, best_val

    def fit(self, xu_train_genes: Sequence[LongitudinalGeneRecord], *, excluded_gene_ids: AbstractSet[str] = frozenset()) -> ClosedLoopTrajectoryCalibrator:
        if not xu_train_genes:
            raise ValueError("xu_train_genes must be non-empty.")
        parsed = []
        for g in xu_train_genes:
            if g.gene_id in excluded_gene_ids or g.psi_targets is None:
                raise ValueError(f"Gene {g.gene_id!r} excluded by D037 or missing psi_targets.")
            feats, lp, te, dt = _gene_features(g)
            tgt = np.asarray(g.psi_targets, dtype=np.float64)
            if tgt.shape != (len(g.isoform_ids), dt.size) or not np.all(np.isfinite(tgt)):
                raise ValueError(f"Gene {g.gene_id!r} psi_targets invalid: {tgt.shape}.")
            parsed.append((feats, lp, te, dt, _norm_simplex(tgt, axis=0)))
        stacked = np.vstack([p[0] for p in parsed])
        self._feat_mu, self._feat_sd = np.mean(stacked, axis=0), np.maximum(np.std(stacked, axis=0), 1e-6)
        std_p = [((f - self._feat_mu) / self._feat_sd, lp, te, dt, tg) for f, lp, te, dt, tg in parsed]
        d, l2 = self._feat_mu.size, float(self.config.l2_reg)
        def _loss(params: _Arr) -> float:
            b0, gam, wd, wf = float(params[0]), math.exp(float(params[1])), params[2 : 2 + d], params[2 + d :]
            jsd = sum(_mean_col_jsd(self._pred(fs, lp, te, dt, b0, gam, wd, wf), tg) for fs, lp, te, dt, tg in std_p) / float(len(std_p))
            return jsd + 0.5 * l2 * float(np.sum(wd * wd) + np.sum(wf * wf))
        best_x, best_val = self._warm_start(std_p, _loss, d, l2)
        bnds = [(0.0, float(self.config.max_beta0)), (float(self.config.min_log_gamma), float(self.config.max_log_gamma))] + [(-5.0, 5.0)] * (2 * d)
        res = minimize(_loss, best_x, method="L-BFGS-B", bounds=bnds, options={"maxiter": 40, "ftol": 1e-9})
        opt = res.x if np.all(np.isfinite(res.x)) and float(res.fun) <= best_val else best_x
        self._beta_0 = float(np.clip(opt[0], 0.0, self.config.max_beta0))
        self._gamma_rel = math.exp(float(np.clip(opt[1], self.config.min_log_gamma, self.config.max_log_gamma)))
        self._w_direct, self._w_fb = np.asarray(opt[2 : 2 + d], dtype=np.float64).copy(), np.asarray(opt[2 + d :], dtype=np.float64).copy()
        self._n_train_genes, self._is_fitted = len(xu_train_genes), True
        return self

    def rollout_gene(self, gene: LongitudinalGeneRecord) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("ClosedLoopTrajectoryCalibrator must be fitted before rollout_gene.")
        feats, lp, te, dt = _gene_features(gene)
        return self._pred((feats - self._feat_mu) / self._feat_sd, lp, te, dt, self._beta_0, self._gamma_rel, self._w_direct, self._w_fb)

    def rollout_cohort(self, genes: Sequence[LongitudinalGeneRecord]) -> dict[str, np.ndarray]:
        return {g.gene_id: self.rollout_gene(g) for g in genes}


def _score_traj_pair(pred: _Arr, t_norm: _Arr) -> tuple[float, float]:
    p = np.asarray(pred, dtype=np.float64)
    if p.shape != t_norm.shape or not np.all(np.isfinite(p)):
        raise ValueError(f"Prediction shape/finiteness mismatch: {p.shape} vs {t_norm.shape}.")
    pn = _norm_simplex(p, axis=0)
    return float(np.mean(np.abs(pn - t_norm))), _mean_col_jsd(pn, t_norm)

def _mean_pair(pairs: Sequence[tuple[float, float]]) -> tuple[float, float]:
    return float(np.mean([x[0] for x in pairs])), float(np.mean([x[1] for x in pairs]))

def evaluate_longitudinal_cohort(
    cohort_name: str, genes: Sequence[LongitudinalGeneRecord], predictions_by_gene: Mapping[str, np.ndarray], *,
    eq3_predictions_by_gene: Mapping[str, np.ndarray], linear_ar_predictions_by_gene: Mapping[str, np.ndarray] | None = None, d037_clean: bool = True,
) -> TrajectoryEvalMetrics:
    if not genes:
        raise ValueError("genes must be non-empty.")
    m_s, d0_s, eq_s, ar_s, max_t = [], [], [], [], 0
    for g in genes:
        if g.psi_targets is None or g.gene_id not in predictions_by_gene or g.gene_id not in eq3_predictions_by_gene:
            raise ValueError(f"Missing targets or predictions for gene {g.gene_id!r}.")
        n_fut, tgt = len(g.time_hours) - 1, np.asarray(g.psi_targets, dtype=np.float64)
        if n_fut <= 0 or tgt.shape != (len(g.isoform_ids), n_fut):
            raise ValueError(f"Gene {g.gene_id!r} target shape invalid: {tgt.shape}.")
        max_t, t_norm = max(max_t, n_fut), _norm_simplex(tgt, axis=0)
        m_s.append(_score_traj_pair(predictions_by_gene[g.gene_id], t_norm))
        d0_s.append(_score_traj_pair(np.repeat(_norm_simplex(g.psi_day0, axis=0)[:, None], n_fut, axis=1), t_norm))
        eq_s.append(_score_traj_pair(eq3_predictions_by_gene[g.gene_id], t_norm))
        if linear_ar_predictions_by_gene is not None:
            if g.gene_id not in linear_ar_predictions_by_gene:
                raise ValueError(f"Missing linear AR prediction for gene {g.gene_id!r}.")
            ar_s.append(_score_traj_pair(linear_ar_predictions_by_gene[g.gene_id], t_norm))
    m_mae, m_jsd, d0_mae, d0_jsd = *_mean_pair(m_s), *_mean_pair(d0_s)
    e_mae, e_jsd, ar_mae, ar_jsd = *_mean_pair(eq_s), *(_mean_pair(ar_s) if ar_s else (None, None))
    return TrajectoryEvalMetrics(
        str(cohort_name), len(genes), max_t, m_mae, m_jsd, d0_mae, d0_jsd, e_mae, e_jsd,
        ar_mae, ar_jsd, e_mae - m_mae, e_jsd - m_jsd, bool(d037_clean),
    )
