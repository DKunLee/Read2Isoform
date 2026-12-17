"""Flux-conserving steric splice-redistribution adapter for Stage 5A (`M18A-T1`, `D037`/`D038`/`D049`)."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from scipy.integrate import solve_ivp

from read2iso.stage4.closed_loop_ode import (
    ClosedLoopOdeProblem,
    ClosedLoopRolloutResult,
    Etd2rkConfig,
    PerturbationEvent,
    integrate_closed_loop_etd2rk,
    phi1_phi2_neg,
)

CIS_ADAPTER_REL_L2_TOL: float = 1e-3
CIS_ADAPTER_SWAP_TOL: float = 1e-12
CIS_ADAPTER_FLUX_TOL: float = 1e-12
CIS_ADAPTER_NULL_TOL: float = 1e-12
CIS_ADAPTER_HORIZON_HOURS: float = 720.0

_VALID_BASES: frozenset[str] = frozenset({"A", "C", "G", "T", "U"})
_COMPLEMENT_DNA: dict[str, str] = {"A": "T", "T": "A", "G": "C", "C": "G"}
_NN_TURNER_DG: dict[str, float] = {
    "AA": -1.00, "TT": -1.00, "AT": -0.88, "TA": -0.58,
    "CA": -1.45, "TG": -1.45, "GT": -1.44, "AC": -1.44,
    "CT": -1.28, "AG": -1.28, "GA": -1.30, "TC": -1.30,
    "CG": -2.17, "GC": -2.24, "GG": -1.84, "CC": -1.84,
}

__all__ = [
    "CIS_ADAPTER_FLUX_TOL", "CIS_ADAPTER_HORIZON_HOURS", "CIS_ADAPTER_NULL_TOL", "CIS_ADAPTER_REL_L2_TOL",
    "CIS_ADAPTER_SWAP_TOL", "CisAdapterAuditReport", "CisBlockadeAdapter", "CisRedistributionConfig",
    "RedistributionEvent", "StericOligoFeatures", "audit_cis_adapter_invariants", "canonical_redistribution_rhs",
    "compute_turner_duplex_dg", "extract_steric_oligo_features", "integrate_redistribution_etd2rk",
    "integrate_redistribution_radau_ref", "redistribute_synthesis_rates",
]


@dataclass(frozen=True)
class RedistributionEvent:
    """Piecewise-constant steric splice-redistribution event acting on isoform synthesis logits at `t_hour`."""

    t_hour: float
    gene_idx: int
    delta_r: np.ndarray


@dataclass(frozen=True)
class StericOligoFeatures:
    """Biophysical and open-weight `Flashzoi` cis features for one steric-blocking ASO candidate."""

    oligo_id: str
    gene_id: str
    sequence_5to3: str
    duplex_dg_kcal: float
    gc_fraction: float
    self_hairpin_dg_kcal: float
    local_accessibility: float
    flashzoi_occlusion_norm: float
    flashzoi_coherence: float
    flashzoi_dispersion: float
    flank_seqs: tuple[str, ...] = ()


@dataclass(frozen=True)
class CisRedistributionConfig:
    """Configuration for mapping steric oligo features to flux-conserving `RedistributionEvent` rollouts."""

    max_abs_delta_r: float = 3.0
    turner_weight: float = 0.35
    accessibility_weight: float = 0.35
    flashzoi_weight: float = 0.30
    etd_cfg: Etd2rkConfig = field(default_factory=Etd2rkConfig)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.max_abs_delta_r)) or float(self.max_abs_delta_r) < 0.0:
            raise ValueError(f"max_abs_delta_r must be finite and >= 0, got {self.max_abs_delta_r!r}.")
        if any(not math.isfinite(float(v)) for v in (self.turner_weight, self.accessibility_weight, self.flashzoi_weight)):
            raise ValueError("CisRedistributionConfig weights must be finite.")


@dataclass(frozen=True)
class CisAdapterAuditReport:
    """CPU `float64` numerical invariant audit (`G-S5A.1`) vs. piecewise `Radau` and untouched `Stage 4-B` `ETD2RK`."""

    rel_l2_m: float
    rel_l2_P: float
    rel_l2_psi: float
    max_alpha_conservation_err: float
    null_max_abs_diff: float
    max_abs_swap_err_m: float
    max_abs_swap_err_P: float
    max_abs_swap_err_psi: float
    min_m: float
    min_P: float
    all_finite: bool
    is_qssa: Literal[False]
    etd2rk_runtime_ms: float
    radau_runtime_ms: float
    passed: bool


def _sorted_sum_last(arr: np.ndarray, *, keepdims: bool = False) -> np.ndarray:
    return np.sum(np.sort(np.asarray(arr, dtype=np.float64), axis=-1), axis=-1, keepdims=keepdims)


def _sorted_sum_nested(arr: np.ndarray) -> float:
    return float(np.sum(np.sort(_sorted_sum_last(arr, keepdims=False))))


def _norm_simplex(arr: np.ndarray, axis: int = -1) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"Expected finite non-empty simplex array, got shape {a.shape}.")
    pos = np.maximum(a, 0.0)
    sums = np.sum(np.sort(pos, axis=axis), axis=axis, keepdims=True)
    return np.ascontiguousarray(
        np.where(sums > 0.0, np.divide(pos, np.where(sums > 0.0, sums, 1.0)), 1.0 / float(a.shape[axis])),
        dtype=np.float64,
    )


def _clean_oligo_seq(sequence_5to3: str) -> str:
    if not isinstance(sequence_5to3, str):
        raise ValueError(f"sequence_5to3 must be a string, got {type(sequence_5to3).__name__}.")
    cleaned = sequence_5to3.strip().upper()
    if not cleaned:
        raise ValueError("sequence_5to3 must be non-empty.")
    if invalid := sorted({ch for ch in cleaned if ch not in _VALID_BASES}):
        raise ValueError(f"Invalid nucleotide character(s) outside {{A, C, G, T, U}}: {invalid}.")
    return cleaned.replace("U", "T")


def compute_turner_duplex_dg(sequence_5to3: str) -> float:
    """Compute deterministic nearest-neighbor Turner hybridization `Delta G` (kcal/mol) for an ACGTU oligo."""
    dna = _clean_oligo_seq(sequence_5to3)
    return 0.0 if len(dna) < 2 else float(math.fsum(_NN_TURNER_DG[dna[i : i + 2]] for i in range(len(dna) - 1)))


def _estimate_self_hairpin_dg(dna: str) -> tuple[float, int]:
    n = len(dna)
    if n < 7:
        return 0.0, 0
    best_dg, best_stem = 0.0, 0
    for i in range(n):
        for j in range(n - 1, i + 4, -1):
            stem = 0
            while i + stem < j - stem - 2 and _COMPLEMENT_DNA[dna[i + stem]] == dna[j - stem]:
                stem += 1
            if stem >= 2:
                dg = float(math.fsum(_NN_TURNER_DG[dna[i + k : i + k + 2]] for k in range(stem - 1)))
                best_dg, best_stem = min(best_dg, dg), max(best_stem, stem)
    return best_dg, best_stem


def _compute_flank_accessibility(flank_seqs: Sequence[str], dna: str, best_stem: int) -> float:
    scores: list[float] = []
    for raw in flank_seqs:
        if len(s := str(raw).strip().upper().replace("U", "T")) >= 10:
            end_lim = min(20, len(s) - 6)
            end_energy = sum(
                (2.2 if s[j] in {"G", "C"} else 0.9)
                for j in range(end_lim)
                if _COMPLEMENT_DNA.get(s[j], "") == s[-(j + 1)]
            )
            win = s[:60]
            f_dg, _ = _estimate_self_hairpin_dg(win) if all(ch in _COMPLEMENT_DNA for ch in win) else (0.0, 0)
            gc_frac = float(win.count("G") + win.count("C")) / float(len(win))
            dg_pen = math.tanh(max(-f_dg, 0.0) / 30.0)
            end_pen = min(1.0, end_energy / 44.0)
            scores.append(float(np.clip(1.0 - (0.45 * dg_pen + 0.45 * end_pen + 0.10 * gc_frac), 0.0, 1.0)))
    if scores:
        return float(np.clip(math.fsum(scores) / float(len(scores)), 0.0, 1.0))
    return float(np.clip(1.0 - min(1.0, float(best_stem) / max(float(len(dna)) * 0.5, 1.0)), 0.0, 1.0))


def _summarize_flashzoi(embedding: np.ndarray | None) -> tuple[float, float, float]:
    if embedding is None:
        return 0.0, 0.0, 0.0
    fz = np.asarray(embedding, dtype=np.float64)
    if fz.size == 0 or fz.ndim not in (1, 2) or not np.all(np.isfinite(fz)):
        raise ValueError(f"flashzoi_embedding must be a finite non-empty 1-D or 2-D array, got shape {fz.shape}.")
    fz2 = fz[None, :] if fz.ndim == 1 else fz
    fn = np.linalg.norm(fz2, axis=1)
    fm = np.mean(fz2, axis=0)
    fmn = float(np.linalg.norm(fm))
    coh = float(np.mean((fz2 @ fm) / (np.maximum(fn, 1e-12) * max(fmn, 1e-12)))) if fmn > 1e-12 else 0.0
    return float(np.mean(fn)), coh, float(np.std(fm))


def extract_steric_oligo_features(
    oligo_id: str,
    gene_id: str,
    sequence_5to3: str,
    *,
    flank_seqs: Sequence[str] = (),
    flashzoi_embedding: np.ndarray | None = None,
) -> StericOligoFeatures:
    """Extract deterministic biophysical thermodynamics, local accessibility, and `Flashzoi` cis summary features."""
    clean_oid = oligo_id.strip() if isinstance(oligo_id, str) else ""
    clean_gid = gene_id.strip() if isinstance(gene_id, str) else ""
    if not clean_oid or not clean_gid:
        raise ValueError("oligo_id and gene_id must be non-empty strings.")
    dna = _clean_oligo_seq(sequence_5to3)
    hairpin_dg, best_stem = _estimate_self_hairpin_dg(dna)
    fz_nm, fz_mc, fz_std = _summarize_flashzoi(flashzoi_embedding)
    return StericOligoFeatures(
        clean_oid, clean_gid, sequence_5to3.strip().upper(), compute_turner_duplex_dg(dna),
        float(dna.count("G") + dna.count("C")) / float(len(dna)), hairpin_dg,
        _compute_flank_accessibility(flank_seqs, dna, best_stem), fz_nm, fz_mc, fz_std,
        tuple(str(s) for s in flank_seqs),
    )


def redistribute_synthesis_rates(alpha_0: np.ndarray, delta_r: np.ndarray) -> np.ndarray:
    """Apply exact flux-conserving, permutation-equivariant softmax redistribution along the last isoform axis."""
    a0, dr = np.asarray(alpha_0, dtype=np.float64), np.asarray(delta_r, dtype=np.float64)
    if a0.ndim == 0 or a0.size == 0 or a0.shape != dr.shape:
        raise ValueError(f"alpha_0 and delta_r must be non-empty arrays with matching shapes, got {a0.shape} vs {dr.shape}.")
    if not (np.all(np.isfinite(a0)) and np.all(np.isfinite(dr))) or bool(np.any(a0 < 0.0)):
        raise ValueError("alpha_0 must be finite non-negative and delta_r must be finite.")
    orig_shape, k = a0.shape, a0.shape[-1]
    a2, d2 = a0.reshape(-1, k), dr.reshape(-1, k)
    out = np.zeros_like(a2, dtype=np.float64)
    for row in range(a2.shape[0]):
        ar = a2[row]
        pos = ar > 0.0
        if not np.any(pos):
            continue
        dr_pos = d2[row, pos]
        dr_rel = dr_pos - float(np.max(dr_pos))
        if not np.any(dr_rel != 0.0):
            out[row] = ar
            continue
        total = float(np.sum(np.sort(ar)))
        log_w = np.log(ar[pos]) + dr_rel
        w = np.exp(log_w - float(np.max(log_w)))
        out[row, pos] = total * (w / float(np.sum(np.sort(w))))
    return np.ascontiguousarray(out.reshape(orig_shape), dtype=np.float64)


def _is_non_null_delta_r(delta_r: np.ndarray) -> bool:
    dr = np.asarray(delta_r, dtype=np.float64)
    return bool(dr.size > 0 and float(np.max(dr) - np.min(dr)) != 0.0)


def _validate_problem_arrays(problem: ClosedLoopOdeProblem, g: int, k: int) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    arrs = [np.asarray(x, dtype=np.float64) for x in (problem.m0, problem.P0, problem.alpha_0, problem.delta, problem.gamma, problem.k_tl, problem.w_iso)]
    ws = np.asarray(problem.w_signed, dtype=np.float64)
    ws = ws.reshape(g, k, g) if ws.ndim == 2 and ws.shape == (g * k, g) else ws
    t_eval = np.asarray(problem.t_eval_hours, dtype=np.float64)
    shapes = ((g, k), (g,), (g, k), (g, k), (g,), (g,), (g, k))
    if not all(a.shape == s for a, s in zip(arrs, shapes, strict=True)) or ws.shape != (g, k, g):
        raise ValueError("ClosedLoopOdeProblem array shapes are inconsistent with (n_genes, k_iso).")
    if t_eval.ndim != 1 or t_eval.size == 0 or not np.all(np.isfinite(t_eval)):
        raise ValueError("t_eval_hours must be finite, non-empty, and 1-D.")
    if t_eval.size > 1 and bool(np.any(np.diff(t_eval) <= 0.0)):
        raise ValueError("t_eval_hours must be strictly increasing.")
    if not (math.isfinite(float(problem.beta_0)) and float(problem.beta_0) >= 0.0 and bool(np.all(np.isfinite(ws)))):
        raise ValueError("Problem beta_0 must be >= 0 and w_signed must be finite.")
    if any(not (np.all(np.isfinite(a)) and float(np.min(a)) >= 0.0) for a in arrs):
        raise ValueError("Problem rate/state arrays must be finite and non-negative.")
    return arrs, ws, t_eval


def _validate_event_lists(
    events: Sequence[PerturbationEvent], redist_events: Sequence[RedistributionEvent], g: int, k: int,
) -> tuple[tuple[PerturbationEvent, ...], tuple[RedistributionEvent, ...]]:
    pevs = tuple(sorted(events, key=lambda ev: float(ev.t_hour)))
    for ev in pevs:
        ok = math.isfinite(float(ev.t_hour)) and 0 <= int(ev.gene_idx) < g
        ok = ok and math.isfinite(float(ev.kd_factor)) and float(ev.kd_factor) >= 0.0
        if not ok:
            raise ValueError(f"Invalid PerturbationEvent: {ev!r}.")
    revs = tuple(sorted(redist_events, key=lambda ev: (float(ev.t_hour), int(ev.gene_idx))))
    for rev in revs:
        dr = np.asarray(rev.delta_r, dtype=np.float64)
        ok = math.isfinite(float(rev.t_hour)) and 0 <= int(rev.gene_idx) < g and dr.shape == (k,) and bool(np.all(np.isfinite(dr)))
        if not ok:
            raise ValueError(f"Invalid RedistributionEvent: {rev!r}.")
    return pevs, revs


def _validate_inputs(
    problem: ClosedLoopOdeProblem,
    redist_events: Sequence[RedistributionEvent],
    cfg: Etd2rkConfig | None = None,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, tuple[PerturbationEvent, ...], tuple[RedistributionEvent, ...]]:
    if cfg is not None and (cfg.dt_base_hours <= 0.0 or cfg.dt_event_hours <= 0.0 or cfg.event_window_hours < 0.0):
        raise ValueError("Etd2rkConfig step sizes must be > 0 and event_window_hours >= 0.")
    g, k = int(problem.n_genes), int(problem.k_iso)
    if g <= 0 or k <= 0:
        raise ValueError(f"n_genes and k_iso must be > 0, got ({g}, {k}).")
    arrs, ws, t_eval = _validate_problem_arrays(problem, g, k)
    pevs, revs = _validate_event_lists(problem.events, redist_events, g, k)
    return arrs, ws, t_eval, pevs, revs


def _kd_at(t: float, g: int, pevs: Sequence[PerturbationEvent]) -> np.ndarray:
    kd = np.ones(g, dtype=np.float64)
    for ev in pevs:
        if float(ev.t_hour) <= t:
            kd[int(ev.gene_idx)] = float(ev.kd_factor)
    return kd


def _cum_dr_at(t: float, g: int, k: int, revs: Sequence[RedistributionEvent]) -> np.ndarray:
    dr = np.zeros((g, k), dtype=np.float64)
    for ev in revs:
        if float(ev.t_hour) <= t:
            dr[int(ev.gene_idx)] += np.asarray(ev.delta_r, dtype=np.float64)
    return dr


def _synth_rates(
    m: np.ndarray, p: np.ndarray, p0: np.ndarray, alpha_eff: np.ndarray,
    kd: np.ndarray, k_tl: np.ndarray, w_iso: np.ndarray, b0: float, ws: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    dq = np.tanh((p - p0) / (p0 + 1e-6))
    sm = alpha_eff * kd[:, None] * np.exp(2.0 * np.tanh(0.5 * np.sum(ws * dq[None, None, :], axis=2)))
    return sm, (k_tl * _sorted_sum_last(w_iso * m, keepdims=False)) / (1.0 + b0 * _sorted_sum_nested(m))


def _build_rollout(t_eval: np.ndarray, m_traj: np.ndarray, p_traj: np.ndarray, n_sub: int) -> ClosedLoopRolloutResult:
    psi = _norm_simplex(m_traj, axis=-1) if np.all(np.isfinite(m_traj)) else np.full_like(m_traj, np.nan)
    fin = bool(np.all(np.isfinite(m_traj)) and np.all(np.isfinite(p_traj)) and np.all(np.isfinite(psi)))
    return ClosedLoopRolloutResult(t_eval.copy(), m_traj, p_traj, psi, n_sub, float(np.min(m_traj)), float(np.min(p_traj)), fin, False)


def canonical_redistribution_rhs(
    t: float, m: np.ndarray, P: np.ndarray, problem: ClosedLoopOdeProblem, redist_events: Sequence[RedistributionEvent] = (),
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact coupled `(dm/dt, dP/dt)` under piecewise-constant `PerturbationEvent` and `RedistributionEvent`."""
    if not math.isfinite(float(t)):
        raise ValueError(f"t must be finite, got {t!r}.")
    (_, p0, a0, delta, gamma, k_tl, w_iso), ws, _, pevs, revs = _validate_inputs(problem, redist_events)
    ma, pa = np.asarray(m, dtype=np.float64), np.asarray(P, dtype=np.float64)
    g, k = int(problem.n_genes), int(problem.k_iso)
    if ma.shape != (g, k) or pa.shape != (g,) or not (np.all(np.isfinite(ma)) and np.all(np.isfinite(pa))):
        raise ValueError(f"Invalid state shapes or non-finite values: m={ma.shape}, P={pa.shape}.")
    tf = float(t)
    alpha_eff = redistribute_synthesis_rates(a0, _cum_dr_at(tf, g, k, revs))
    sm, sp = _synth_rates(ma, pa, p0, alpha_eff, _kd_at(tf, g, pevs), k_tl, w_iso, float(problem.beta_0), ws)
    return sm - delta * ma, sp - gamma * pa


def integrate_redistribution_etd2rk(
    problem: ClosedLoopOdeProblem, redist_events: Sequence[RedistributionEvent] = (), cfg: Etd2rkConfig | None = None,
) -> ClosedLoopRolloutResult:
    """Integrate `problem` with steric `redist_events` via event-aligned exact-diagonal `ETD2RK` in CPU `float64`."""
    conf = cfg or Etd2rkConfig()
    (m0, p0, a0, delta, gamma, k_tl, w_iso), ws, t_eval, pevs, revs = _validate_inputs(problem, redist_events, conf)
    g, k, n_eval, b0 = int(problem.n_genes), int(problem.k_iso), int(t_eval.size), float(problem.beta_0)
    active_revs = tuple(ev for ev in revs if _is_non_null_delta_r(ev.delta_r))
    m_traj, p_traj = np.empty((n_eval, g, k), dtype=np.float64), np.empty((n_eval, g), dtype=np.float64)
    m_c, p_c = m0.copy(), p0.copy()
    m_traj[0], p_traj[0] = m_c, p_c
    t0, t_end, win = float(t_eval[0]), float(t_eval[-1]), float(conf.event_window_hours)
    ev_t = [float(ev.t_hour) for ev in pevs] + [float(ev.t_hour) for ev in active_revs]
    stops = sorted({*(float(v) for v in t_eval), *(t for t in ev_t if t0 < t < t_end), *(t + win for t in ev_t if t0 < t + win < t_end)})
    eval_idx, n_sub = 1, 0
    for ta, tb in zip(stops[:-1], stops[1:], strict=True):
        if (span := tb - ta) <= 0.0:
            continue
        kd, alpha_eff = _kd_at(ta, g, pevs), redistribute_synthesis_rates(a0, _cum_dr_at(ta, g, k, active_revs))
        in_win = any(te <= ta + 1e-12 and ta < te + win - 1e-12 for te in ev_t)
        n_steps = max(1, int(math.ceil(span / float(conf.dt_event_hours if in_win else conf.dt_base_hours))))
        h = span / float(n_steps)
        em, ep = np.exp(-delta * h), np.exp(-gamma * h)
        p1m, p2m = phi1_phi2_neg(delta * h, taylor_threshold=conf.taylor_threshold)
        p1p, p2p = phi1_phi2_neg(gamma * h, taylor_threshold=conf.taylor_threshold)
        c1m, c2m, hp1m = h * np.maximum(p1m - p2m, 0.0), h * p2m, h * p1m
        c1p, c2p, hp1p = h * np.maximum(p1p - p2p, 0.0), h * p2p, h * p1p
        for _ in range(n_steps):
            nm0, np0 = _synth_rates(m_c, p_c, p0, alpha_eff, kd, k_tl, w_iso, b0, ws)
            nm1, np1 = _synth_rates(em * m_c + hp1m * nm0, ep * p_c + hp1p * np0, p0, alpha_eff, kd, k_tl, w_iso, b0, ws)
            m_c, p_c = em * m_c + c1m * nm0 + c2m * nm1, ep * p_c + c1p * np0 + c2p * np1
        n_sub += n_steps
        while eval_idx < n_eval and abs(float(t_eval[eval_idx]) - tb) <= 1e-12 * max(1.0, abs(tb)):
            m_traj[eval_idx], p_traj[eval_idx] = m_c, p_c
            eval_idx += 1
    return _build_rollout(t_eval, m_traj, p_traj, n_sub)


def integrate_redistribution_radau_ref(
    problem: ClosedLoopOdeProblem, redist_events: Sequence[RedistributionEvent] = (), *, rtol: float = 1e-12, atol: float = 1e-14,
) -> ClosedLoopRolloutResult:
    """Integrate `problem` + `redist_events` via piecewise `scipy.integrate.solve_ivp(method='Radau')` at breakpoints."""
    if not (math.isfinite(float(rtol)) and math.isfinite(float(atol))) or rtol <= 0.0 or atol <= 0.0:
        raise ValueError(f"rtol and atol must be finite and > 0, got ({rtol!r}, {atol!r}).")
    (m0, p0, a0, delta, gamma, k_tl, w_iso), ws, t_eval, pevs, revs = _validate_inputs(problem, redist_events)
    g, k, n_eval, b0, m_sz = int(problem.n_genes), int(problem.k_iso), int(t_eval.size), float(problem.beta_0), int(problem.n_genes) * int(problem.k_iso)
    active_revs = tuple(ev for ev in revs if _is_non_null_delta_r(ev.delta_r))
    m_traj, p_traj = np.empty((n_eval, g, k), dtype=np.float64), np.empty((n_eval, g), dtype=np.float64)
    m_traj[0], p_traj[0] = m0, p0
    t0, t_end = float(t_eval[0]), float(t_eval[-1])
    ev_t = [float(ev.t_hour) for ev in pevs] + [float(ev.t_hour) for ev in active_revs]
    breaks = sorted({t0, t_end, *(t for t in ev_t if t0 < t < t_end)})
    y_c, n_sub = np.concatenate([m0.reshape(m_sz), p0.reshape(g)]), 0
    for ta, tb in zip(breaks[:-1], breaks[1:], strict=True):
        kd, alpha_eff = _kd_at(ta, g, pevs), redistribute_synthesis_rates(a0, _cum_dr_at(ta, g, k, active_revs))
        ev_idx = np.flatnonzero((t_eval > ta) & (t_eval <= tb))
        seg_t = [float(t_eval[i]) for i in ev_idx]
        if not seg_t or seg_t[-1] < tb:
            seg_t.append(tb)

        def _rhs(_t: float, y: np.ndarray, _kd: np.ndarray = kd, _ae: np.ndarray = alpha_eff) -> np.ndarray:
            ms, ps = y[:m_sz].reshape(g, k), y[m_sz:]
            sm, sp = _synth_rates(ms, ps, p0, _ae, _kd, k_tl, w_iso, b0, ws)
            return np.concatenate([(sm - delta * ms).reshape(m_sz), sp - gamma * ps])

        sol = solve_ivp(_rhs, (ta, tb), y_c, method="Radau", t_eval=np.asarray(seg_t, dtype=np.float64), rtol=float(rtol), atol=float(atol))
        if not sol.success:
            raise RuntimeError(f"Radau integration failed on [{ta}, {tb}]: {sol.message}")
        n_sub, y_c = n_sub + int(sol.nfev), sol.y[:, -1].copy()
        for ci, oi in enumerate(ev_idx):
            m_traj[oi], p_traj[oi] = sol.y[:m_sz, ci].reshape(g, k), sol.y[m_sz:, ci]
    return _build_rollout(t_eval, m_traj, p_traj, n_sub)


class CisBlockadeAdapter:
    """External steric-blockade adapter driving frozen `Stage 4-B` `ETD2RK` without modifying frozen weights."""

    config: CisRedistributionConfig

    def __init__(self, config: CisRedistributionConfig | None = None) -> None:
        self.config = config or CisRedistributionConfig()

    def build_redistribution_event(
        self, features: StericOligoFeatures, *, gene_idx: int, isoform_weights: np.ndarray, t_hour: float = 0.0,
    ) -> RedistributionEvent:
        """Convert steric oligo features + target isoform weights into a bounded `RedistributionEvent`."""
        if int(gene_idx) < 0 or not math.isfinite(float(t_hour)):
            raise ValueError(f"Expected gene_idx >= 0 and finite t_hour, got ({gene_idx!r}, {t_hour!r}).")
        w = np.asarray(isoform_weights, dtype=np.float64)
        if w.ndim != 1 or w.size == 0 or not np.all(np.isfinite(w)):
            raise ValueError(f"isoform_weights must be a finite non-empty 1-D array, got shape {w.shape}.")
        seq_len = max(len(features.sequence_5to3.strip()), 2)
        dg_step = -float(features.duplex_dg_kcal) / float(seq_len - 1)
        hairpin_pen = 0.25 * max(-float(features.self_hairpin_dg_kcal), 0.0) / float(seq_len)
        turner_sig = math.tanh(max(dg_step - hairpin_pen, 0.0) / 1.5)
        acc_sig = float(np.clip(features.local_accessibility, 0.0, 1.0))
        fz_sig = math.tanh(max(float(features.flashzoi_occlusion_norm), 0.0)) * (0.5 + 0.5 * float(np.clip(features.flashzoi_coherence, 0.0, 1.0)))
        raw_s = float(self.config.turner_weight) * turner_sig + float(self.config.accessibility_weight) * acc_sig + float(self.config.flashzoi_weight) * fz_sig
        amp = float(self.config.max_abs_delta_r) * math.tanh(max(raw_s, 0.0))
        w_c = w - float(np.sum(np.sort(w))) / float(w.size)
        w_norm = (w_c / w_max) if (w_max := float(np.max(np.abs(w_c)))) > 1e-12 else np.zeros_like(w_c)
        dr = np.clip(amp * w_norm, -float(self.config.max_abs_delta_r), float(self.config.max_abs_delta_r))
        return RedistributionEvent(float(t_hour), int(gene_idx), np.ascontiguousarray(dr, dtype=np.float64))

    def rollout(self, problem: ClosedLoopOdeProblem, redist_events: Sequence[RedistributionEvent] = ()) -> ClosedLoopRolloutResult:
        """Run flux-conserving event-aligned `ETD2RK` rollout under `self.config.etd_cfg`."""
        return integrate_redistribution_etd2rk(problem, redist_events, cfg=self.config.etd_cfg)


def audit_cis_adapter_invariants(
    problem: ClosedLoopOdeProblem,
    redist_events: Sequence[RedistributionEvent],
    cfg: Etd2rkConfig | None = None,
    *,
    rel_l2_tol: float = CIS_ADAPTER_REL_L2_TOL,
    swap_tol: float = CIS_ADAPTER_SWAP_TOL,
    flux_tol: float = CIS_ADAPTER_FLUX_TOL,
    null_tol: float = CIS_ADAPTER_NULL_TOL,
) -> CisAdapterAuditReport:
    """Audit `CisBlockadeAdapter` `0-720 h` `ETD2RK` accuracy, flux conservation, null identity, and `0 <-> 1` swap."""
    if any(not math.isfinite(float(t)) or float(t) <= 0.0 for t in (rel_l2_tol, swap_tol, flux_tol, null_tol)):
        raise ValueError("All audit tolerances must be finite and > 0.")
    t0 = time.perf_counter()
    etd = integrate_redistribution_etd2rk(problem, redist_events, cfg)
    etd_ms, t1 = (time.perf_counter() - t0) * 1000.0, time.perf_counter()
    ref = integrate_redistribution_radau_ref(problem, redist_events, rtol=1e-12, atol=1e-14)
    radau_ms = (time.perf_counter() - t1) * 1000.0
    rel_m, rel_p, rel_psi = (
        float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-12))
        for a, b in ((etd.m_traj, ref.m_traj), (etd.P_traj, ref.P_traj), (etd.psi_traj, ref.psi_traj))
    )
    (_, _, a0, _, _, _, _), ws, t_eval, _, revs = _validate_inputs(problem, redist_events, cfg or Etd2rkConfig())
    g, k, base_flux = int(problem.n_genes), int(problem.k_iso), _sorted_sum_last(a0, keepdims=False)
    max_flux_err = max(
        (float(np.max(np.abs(_sorted_sum_last(redistribute_synthesis_rates(a0, _cum_dr_at(ct, g, k, revs)), keepdims=False) - base_flux)))
         for ct in sorted({float(t_eval[0]), *(float(ev.t_hour) for ev in revs)})),
        default=0.0,
    )
    base_etd = integrate_closed_loop_etd2rk(problem, cfg)
    null_cands = (
        integrate_redistribution_etd2rk(problem, (RedistributionEvent(float(t_eval[0]), 0, np.zeros(k, dtype=np.float64)),), cfg),
        integrate_redistribution_etd2rk(problem, (), cfg),
    )
    null_diff = max(
        max(float(np.max(np.abs(c.m_traj - base_etd.m_traj))), float(np.max(np.abs(c.P_traj - base_etd.P_traj))),
            float(np.max(np.abs(c.psi_traj - base_etd.psi_traj))))
        for c in null_cands
    )
    if k >= 2:
        perm = [1, 0, *range(2, k)]
        sw_prob = replace(
            problem, m0=np.asarray(problem.m0, dtype=np.float64)[:, perm], alpha_0=np.asarray(problem.alpha_0, dtype=np.float64)[:, perm],
            delta=np.asarray(problem.delta, dtype=np.float64)[:, perm], w_iso=np.asarray(problem.w_iso, dtype=np.float64)[:, perm], w_signed=ws[:, perm, :],
        )
        sw_evs = tuple(RedistributionEvent(ev.t_hour, ev.gene_idx, np.asarray(ev.delta_r, dtype=np.float64)[perm]) for ev in redist_events)
        esw = integrate_redistribution_etd2rk(sw_prob, sw_evs, cfg)
        sw_m = float(np.max(np.abs(esw.m_traj[:, :, perm] - etd.m_traj)))
        sw_p, sw_psi = float(np.max(np.abs(esw.P_traj - etd.P_traj))), float(np.max(np.abs(esw.psi_traj[:, :, perm] - etd.psi_traj)))
    else:
        sw_m = sw_p = sw_psi = 0.0
    fin = bool(etd.all_finite and ref.all_finite)
    passed = bool(
        fin and etd.is_qssa is False and etd.min_m >= 0.0 and etd.min_P >= 0.0
        and max(rel_m, rel_p, rel_psi) < float(rel_l2_tol) and max_flux_err < float(flux_tol)
        and null_diff < float(null_tol) and max(sw_m, sw_p, sw_psi) < float(swap_tol)
    )
    return CisAdapterAuditReport(
        rel_m, rel_p, rel_psi, max_flux_err, null_diff, sw_m, sw_p, sw_psi,
        etd.min_m, etd.min_P, fin, False, etd_ms, radau_ms, passed,
    )
