"""Promoted `r1_b0_a2` cis-dynamic steric ASO planner (`M18A-T1`, `D037`/`D038`/`D045`/`D047`)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, ndtri
from scipy.stats import rankdata, spearmanr

from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage4.closed_loop_ode import phi1_phi2_neg
from read2iso.stage5.cis_adapter import _COMPLEMENT_DNA, _NN_TURNER_DG, StericOligoFeatures, redistribute_synthesis_rates

PLANNER_VARIANT_ID: str = "M18A_dream_r1_b0_a2_heb_isosimplex_multigeom_pnorm_push"
PLANNER_ABLATION_REGIMES: tuple[str, ...] = ("dynamic", "static_comp", "zero_feedback", "feedback_sign_shuffled", "random_tiling")
D037_EXCLUDED_TRAIN_CHROMS: frozenset[str] = frozenset({"chr8", "chr9", "chr18"})
AblationRegime = Literal["dynamic", "static_comp", "zero_feedback", "feedback_sign_shuffled", "random_tiling"]

# Locked 20 M02 reporting genes from reports/m2-shortlist.tsv (D037 confirmation lock).
_D037_M02_REPORTING_GENES: frozenset[str] = frozenset({
    "ENSG00000009307", "ENSG00000034713", "ENSG00000065911", "ENSG00000096746", "ENSG00000099956",
    "ENSG00000101558", "ENSG00000109046", "ENSG00000131508", "ENSG00000134440", "ENSG00000135069",
    "ENSG00000142669", "ENSG00000143933", "ENSG00000146701", "ENSG00000151729", "ENSG00000166206",
    "ENSG00000169813", "ENSG00000173660", "ENSG00000196419", "ENSG00000242265", "ENSG00000245910",
})
_N_ISO_GLOB, _N_ISO_RBP = 28, 5
_RBF_CORE_IDX: tuple[int, ...] = (0, 1, 2, 3, 5, 9, 10, 11, 12, 15, 19, 20, 21, 24, 26, 27, 28, 33, 37, 40, 43, 47, 50, 52)
_SKIP_COLS: tuple[int, ...] = (0, 1, 2, 3, 5, 7, 11, 15, 16, 19, 21, 26, 29, 30, 32, 34, 35, 36, 37, 38, 39, 40)

__all__ = [
    "D037_EXCLUDED_TRAIN_CHROMS", "PLANNER_ABLATION_REGIMES", "PLANNER_VARIANT_ID", "AblationRegime",
    "PlannerCandidateOutput", "PlannerPredictionBundle", "StericASOPlanner", "StericCandidateRecord",
    "StericPlannerConfig", "compute_candidate_headroom",
]


@dataclass(frozen=True)
class StericCandidateRecord:
    candidate_id: str
    gene_id: str
    chrom: str
    perturbation_id: str
    rbp_symbol: str
    cell_context: str
    utility_weights: np.ndarray
    p_ctrl: np.ndarray
    p_zero_fb: np.ndarray
    p_static_comp: np.ndarray
    p_dynamic: np.ndarray
    anchor_logits: np.ndarray
    delta_eta: np.ndarray
    log_delta: np.ndarray
    log_synth: np.ndarray
    domain_retention: np.ndarray
    is_ptc_nmd: np.ndarray
    gamma_m16: float
    kd_log2fc: float
    ident_weight: float
    is_nmd_exosome: bool
    k_iso_degree: float
    k_iso_max: float
    d2_ctrl: float
    safety_penalty: float
    safety_eligible: bool = True
    oligo_features: StericOligoFeatures | None = None
    flank_seqs: tuple[str, ...] = ()
    flashzoi_embedding: np.ndarray | None = None
    observed_rescue: float | None = None


@dataclass(frozen=True)
class StericPlannerConfig:
    ref_context: str = "HepG2"
    n_cv_folds: int = 4
    l2_reg: float = 1.0
    pnorm_sharp_p: float = 3.0
    safety_penalty_weight: float = 0.015
    min_headroom: float = 0.02
    excluded_train_chroms: frozenset[str] = D037_EXCLUDED_TRAIN_CHROMS
    seed: int = 42


@dataclass(frozen=True)
class PlannerCandidateOutput:
    candidate_id: str
    gene_id: str
    score: float
    expected_rescue: float
    raw_reliability_score: float
    epistemic_dispersion: float
    headroom_up: float
    headroom_down: float
    d2_ctrl: float
    safety_eligible: bool
    safety_penalty: float
    rollout_delta_6h: float
    rollout_delta_24h: float
    rollout_delta_72h: float
    log_proteoform_ratio: float


@dataclass(frozen=True)
class PlannerPredictionBundle:
    dynamic: tuple[PlannerCandidateOutput, ...]
    static_comp: tuple[PlannerCandidateOutput, ...]
    zero_feedback: tuple[PlannerCandidateOutput, ...]
    feedback_sign_shuffled: tuple[PlannerCandidateOutput, ...]
    random_tiling: tuple[PlannerCandidateOutput, ...]
    oof_raw_reliability: np.ndarray
    oof_epistemic_dispersion: np.ndarray
    oof_headroom_up: np.ndarray
    oof_d2_ctrl: np.ndarray
    oof_expected_rescue: np.ndarray


def _ssum1(a: np.ndarray) -> float: return float(np.sum(np.sort(np.asarray(a, dtype=np.float64))))
def _ssum2(a: np.ndarray, *, keepdims: bool = False) -> np.ndarray:
    return np.sum(np.sort(np.asarray(a, dtype=np.float64), axis=1), axis=1, keepdims=keepdims)
def _norm_chrom(c: str) -> str:
    s = c.strip().lower()
    return f"chr{s}" if s and not s.startswith("chr") and (s.isdigit() or s in {"x", "y", "m", "mt"}) else s
def _softmax_2d(x: np.ndarray) -> np.ndarray:
    e = np.exp(np.clip(x - np.max(x, axis=1, keepdims=True), -40.0, 0.0))
    return e / np.maximum(_ssum2(e, keepdims=True), 1e-300)


def compute_candidate_headroom(utility_weights: np.ndarray, p_ctrl: np.ndarray) -> tuple[float, float]:
    """Compute exact physical rescue headroom `(headroom_up, headroom_down)` with both entries `>= 0.0`."""
    u, p = np.asarray(utility_weights, dtype=np.float64), np.asarray(p_ctrl, dtype=np.float64)
    if u.ndim != 1 or p.ndim != 1 or u.size == 0 or u.shape != p.shape or not (np.all(np.isfinite(u)) and np.all(np.isfinite(p))):
        raise ValueError(f"utility_weights and p_ctrl must be finite non-empty 1-D arrays of equal length, got {u.shape}, {p.shape}.")
    p_pos = np.maximum(p, 0.0)
    tot = _ssum1(p_pos)
    j0 = _ssum1(u * ((p_pos / tot) if tot > 0.0 else np.full(p.shape, 1.0 / float(p.size), dtype=np.float64)))
    return max(float(np.max(u)) - j0, 0.0), max(j0 - float(np.min(u)), 0.0)


def _summarize_fz_opt(emb: np.ndarray | None) -> tuple[float, float, float]:
    if emb is None:
        return 0.0, 0.0, 0.0
    fz = np.asarray(emb, dtype=np.float64)
    if fz.size == 0 or fz.ndim not in (1, 2) or not np.all(np.isfinite(fz)):
        raise ValueError(f"flashzoi_embedding must be finite non-empty 1-D or 2-D, got {fz.shape}.")
    fz2 = fz[None, :] if fz.ndim == 1 else fz
    fn, fm = np.linalg.norm(fz2, axis=1), np.mean(fz2, axis=0)
    fmn = float(np.linalg.norm(fm))
    coh = float(np.mean((fz2 @ fm) / (np.maximum(fn, 1e-12) * max(fmn, 1e-12)))) if fmn > 1e-12 else 0.0
    return float(np.mean(fn)), coh, float(np.std(fm))


def _oligo_and_fz(rec: StericCandidateRecord) -> tuple[float, float, float, float, float, float]:
    if (of := rec.oligo_features) is not None:
        dg0 = float(of.duplex_dg_kcal) / float(max(len(of.sequence_5to3.strip()) - 1, 1))
        fn, fc, fs = float(of.flashzoi_occlusion_norm), float(of.flashzoi_coherence), float(of.flashzoi_dispersion)
        if rec.flashzoi_embedding is not None and fn == 0.0 and fs == 0.0:
            fn, fc, fs = _summarize_fz_opt(rec.flashzoi_embedding)
        return dg0, float(of.gc_fraction), float(of.local_accessibility), fn, fc, fs
    seq = str(rec.flank_seqs[0]).strip().upper().replace("U", "T") if rec.flank_seqs else ""
    if len(seq) >= 6:
        core = seq[:20]
        dg0 = sum(_NN_TURNER_DG.get(core[j : j + 2], -1.2) for j in range(len(core) - 1)) / float(max(len(core) - 1, 1))
        gc0 = (core.count("G") + core.count("C")) / float(len(core))
        if len(seq) >= 10:
            hits = sum(1.0 for j in range(min(20, len(seq) - 6)) if _COMPLEMENT_DNA.get(seq[j], "") == seq[-(j + 1)])
            acc0 = 1.0 - min(1.0, hits / 20.0)
        else:
            acc0 = 1.0
    else:
        dg0, gc0, acc0 = 0.0, 0.5, 1.0
    return dg0, gc0, acc0, *_summarize_fz_opt(rec.flashzoi_embedding)


def _validate_record(rec: StericCandidateRecord, *, require_target: bool) -> int:
    arrs = [np.asarray(getattr(rec, f), dtype=np.float64) for f in (
        "utility_weights", "p_ctrl", "p_zero_fb", "p_static_comp", "p_dynamic", "anchor_logits",
        "delta_eta", "log_delta", "log_synth", "domain_retention", "is_ptc_nmd",
    )]
    k = int(arrs[0].shape[0]) if arrs[0].ndim == 1 else 0
    if k == 0 or any(a.ndim != 1 or a.shape[0] != k or not np.all(np.isfinite(a)) for a in arrs):
        raise ValueError(f"Record {rec.candidate_id!r} has invalid/non-finite isoform arrays.")
    sc = (rec.gamma_m16, rec.kd_log2fc, rec.ident_weight, rec.k_iso_degree, rec.k_iso_max, rec.d2_ctrl, rec.safety_penalty)
    if any(not math.isfinite(float(s)) for s in sc) or float(rec.d2_ctrl) < 0.0 or float(rec.ident_weight) < 0.0:
        raise ValueError(f"Record {rec.candidate_id!r} has non-finite or invalid scalar fields.")
    if require_target and (rec.observed_rescue is None or not math.isfinite(float(rec.observed_rescue))):
        raise ValueError(f"Training record {rec.candidate_id!r} requires finite observed_rescue.")
    return k


@dataclass
class _BatchFeatures:
    X_full: np.ndarray
    X_top: np.ndarray
    k_iso_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
    h_up: np.ndarray
    h_dn: np.ndarray
    d2_ctrl: np.ndarray
    safety_pen: np.ndarray
    rbps: tuple[str, ...]
    y6: np.ndarray
    y24: np.ndarray
    y72: np.ndarray
    log_pratio: np.ndarray


def _decoupled_etd2rk_rollout(
    u: np.ndarray, pc: np.ndarray, pz: np.ndarray, pd: np.ndarray,
    ld: np.ndarray, ls: np.ndarray, ptc: np.ndarray, kd_fc: np.ndarray, d2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g, k = pc.shape
    pc_c, pz_c, pd_c = (np.clip(x, 1e-4, 1.0) / _ssum2(np.clip(x, 1e-4, 1.0), keepdims=True) for x in (pc, pz, pd))
    delta = 0.25 * np.exp(np.clip(ld, -3.0, 3.0)) * (1.0 + 0.5 * ptc)
    m0, w_iso, gamma = pc_c * np.exp(np.clip(ls, -3.0, 3.0)), np.maximum(u, 0.0), np.full(g, 0.05, dtype=np.float64)
    k_tl = 1.0 / (1.0 + 0.015 * _ssum2(m0))
    kd_f = np.where(kd_fc < 0.0, np.clip(2.0 ** np.clip(kd_fc, -10.0, 0.0), 0.05, 1.0), 1.0)
    fb_s = np.log(pd_c) - np.log(pz_c)
    ws_diag = np.clip((fb_s - _ssum2(fb_s, keepdims=True) / float(k)) / (1.0 + 0.1 * d2)[:, None], -2.0, 2.0)
    dr = np.log(pz_c) - np.log(pc_c)
    dr = np.clip(dr - _ssum2(dr, keepdims=True) / float(k), -3.0, 3.0)
    a_kd = redistribute_synthesis_rates(m0 * delta, dr) * kd_f[:, None]
    p0 = (k_tl * _ssum2(w_iso * m0)) / gamma
    m_c, p_c, inv_p0 = m0.copy(), p0.copy(), 1.0 / (p0 + 1e-6)
    psi_6 = psi_24 = psi_72 = m0
    for span, n_steps, tag in ((5.0, 3, 1), (1.0, 1, -1), (17.0, 2, 2), (48.0, 4, 3)):
        h = span / float(n_steps)
        em, ep = np.exp(-delta * h), np.exp(-gamma * h)
        p1m, p2m = phi1_phi2_neg(delta * h, taylor_threshold=1e-6)
        p1p, p2p = phi1_phi2_neg(gamma * h, taylor_threshold=1e-6)
        c1m, c2m, hp1m = h * np.maximum(p1m - p2m, 0.0), h * p2m, h * p1m
        c1p, c2p, hp1p = h * np.maximum(p1p - p2p, 0.0), h * p2p, h * p1p
        for _ in range(n_steps):
            nm0 = a_kd * np.exp(2.0 * np.tanh(0.5 * ws_diag * np.tanh((p_c - p0) * inv_p0)[:, None]))
            np0 = k_tl * _ssum2(w_iso * m_c)
            mp, pp = em * m_c + hp1m * nm0, ep * p_c + hp1p * np0
            nm1 = a_kd * np.exp(2.0 * np.tanh(0.5 * ws_diag * np.tanh((pp - p0) * inv_p0)[:, None]))
            np1 = k_tl * _ssum2(w_iso * mp)
            m_c, p_c = em * m_c + c1m * nm0 + c2m * nm1, ep * p_c + c1p * np0 + c2p * np1
        if tag > 0:
            ps_t = m_c / np.maximum(_ssum2(m_c, keepdims=True), 1e-300)
            if tag == 1:
                psi_6 = ps_t
            elif tag == 2:
                psi_24 = ps_t
            else:
                psi_72 = ps_t
    return psi_72, _ssum2(u * (psi_6 - pc)), _ssum2(u * (psi_24 - pc)), _ssum2(u * (psi_72 - pc)), np.log(np.clip(p_c / (p0 + 1e-9), 1e-4, 1e3))


def _extract_k_group_features(
    records: Sequence[StericCandidateRecord], idxs: Sequence[int], k: int,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
]:
    g, ia, inv_k = len(idxs), np.asarray(idxs, dtype=np.int64), 1.0 / float(k)
    vec_fields = (
        "utility_weights", "p_ctrl", "p_zero_fb", "p_static_comp", "p_dynamic",
        "anchor_logits", "delta_eta", "log_delta", "log_synth", "domain_retention", "is_ptc_nmd",
    )
    u, pc_r, pz, ps, pd, anc, de, ld, ls, dom, ptc = (
        np.stack([np.asarray(getattr(records[i], f), dtype=np.float64) for i in idxs], axis=0)
        for f in vec_fields
    )
    pc_p = np.maximum(pc_r, 0.0)
    pc_s = _ssum2(pc_p, keepdims=True)
    pc = np.where(pc_s > 0.0, pc_p / np.where(pc_s > 0.0, pc_s, 1.0), inv_k)
    gm = np.asarray([float(records[i].gamma_m16) for i in idxs], dtype=np.float64)
    kd_fc = np.asarray([float(records[i].kd_log2fc) for i in idxs], dtype=np.float64)
    iw = np.asarray([float(records[i].ident_weight) for i in idxs], dtype=np.float64)
    nmd = np.asarray([1.0 if bool(records[i].is_nmd_exosome) else 0.0 for i in idxs], dtype=np.float64)
    kdeg = np.asarray([math.log1p(max(float(records[i].k_iso_degree), 0.0)) for i in idxs], dtype=np.float64)
    kmax = np.asarray([math.log1p(max(float(records[i].k_iso_max), 0.0)) for i in idxs], dtype=np.float64)
    spen = np.asarray([float(records[i].safety_penalty) for i in idxs], dtype=np.float64)
    d2 = np.asarray([max(float(records[i].d2_ctrl), 0.0) for i in idxs], dtype=np.float64)
    dg0, gc0, acc0, fz_nm, fz_mc, fz_std = (np.asarray(col, dtype=np.float64) for col in zip(*[_oligo_and_fz(records[i]) for i in idxs], strict=True))
    psi_72, y6, y24, y72, lpr = _decoupled_etd2rk_rollout(u, pc, pz, pd, ld, ls, ptc, kd_fc, d2)

    lpc2, lpc3, lpc5 = np.log(np.clip(pc, 1e-2, 1.0)), np.log(np.clip(pc, 1e-3, 1.0)), np.log(np.clip(pc, 1e-5, 1.0))
    lpz, lps, lpd, lpsi72 = (np.log(np.clip(x, 1e-6, 1.0)) for x in (pz, ps, pd, psi_72))
    df_fb, df_sc, df_ds, dz_pc = lpd - lpz, lps - lpz, lpd - lps, lpz - lpc3
    is_expr, kd_abs = (pc > 1e-4).astype(np.float64), np.abs(kd_fc)
    has_kin = (np.any(ld != 0.0, axis=1) | np.any(ls != 0.0, axis=1)).astype(np.float64)
    raw_u = dom * (1.0 - ptc)
    is_fb_u = ((np.max(raw_u, axis=1) - np.min(raw_u, axis=1)) < 1e-6).astype(np.float64)
    B_glob = np.stack([a - _ssum2(a, keepdims=True) * inv_k for a in (
        lpz, df_fb, df_sc, df_ds, lpc3, lpc5, lpc2, is_expr, anc, de,
        np.tanh(df_fb), np.tanh(2.0 * df_fb), np.tanh(df_sc), df_fb * (gm[:, None] - 1.1),
        df_fb * (kd_abs[:, None] - 1.6), df_fb * kdeg[:, None], df_fb * kmax[:, None], df_fb * is_expr,
        de * is_expr, lpsi72 - lpz, u, dom, ptc, pc, has_kin[:, None] * dz_pc, has_kin[:, None] * df_fb,
        has_kin[:, None] * np.clip(ls - ld, -6.0, 6.0), is_fb_u[:, None] * df_fb,
    )], axis=2)
    rdamp = 1.0 / (1.0 + 0.50 * np.log1p(d2))
    C_rbp = np.stack([(a - _ssum2(a, keepdims=True) * inv_k) * rdamp[:, None] for a in (
        np.clip(dz_pc, -6.0, 6.0), np.clip(df_fb, -4.0, 4.0), np.clip(df_sc, -4.0, 4.0), np.clip(de, -4.0, 4.0), u,
    )], axis=2)
    iso_pack = (ia, np.ascontiguousarray(u), np.ascontiguousarray(pc), np.ascontiguousarray(B_glob), np.ascontiguousarray(C_rbp))

    p_tf2, p_tf3, p_tf4 = _softmax_2d(lpz + 2.0 * df_fb), _softmax_2d(lpz + 3.0 * df_fb), _softmax_2d(lpz + 4.0 * df_fb)
    p_pc3, p_pc4_50 = _softmax_2d(0.30 * lpc3 + 0.70 * lpz + 3.0 * df_fb), _softmax_2d(0.50 * lpc3 + 0.50 * lpz + 4.0 * df_fb)
    p_pc4_sc = _softmax_2d(0.50 * lpc3 + 0.50 * lpz + 3.5 * df_fb + 1.0 * df_sc)
    p_pc3_50 = _softmax_2d(0.50 * lpc3 + 0.50 * lpz + 3.0 * df_fb)
    p_pc_fb3, p_sc3 = _softmax_2d(lpc3 + 3.0 * df_fb), _softmax_2d(lpz + 2.5 * df_fb + 1.0 * df_sc)
    p_anc, p_anc_de = _softmax_2d(anc), _softmax_2d(anc + de)
    j0 = _ssum2(u * pc)
    hr_u, hr_d = np.maximum(np.max(u, axis=1) - j0, 0.0), np.maximum(j0 - np.min(u, axis=1), 0.0)
    y_dyn, y_sc, y_zfb, y_tf2, y_tf3, y_tf4, y_pc3, y_pc4_50, y_pc4_sc, y_pc3_50, y_pc_fb3, y_sc3, d_anc, d_anc_de = (
        _ssum2(u * (x - pc)) for x in (pd, ps, pz, p_tf2, p_tf3, p_tf4, p_pc3, p_pc4_50, p_pc4_sc, p_pc3_50, p_pc_fb3, p_sc3, p_anc, p_anc_de)
    )
    ub3, ub_pc4 = _ssum2(u * p_tf3), _ssum2(u * p_pc4_sc)
    var3, var_pc4, var_pc = _ssum2(p_tf3 * (u - ub3[:, None]) ** 2), _ssum2(p_pc4_sc * (u - ub_pc4[:, None]) ** 2), _ssum2(pc * (u - j0[:, None]) ** 2)
    sd3, sd_pc4 = np.sqrt(np.maximum(var3, 0.0)), np.sqrt(np.maximum(var_pc4, 0.0))
    slope_tf3, curv_tf3 = _ssum2(p_tf3 * (u - ub3[:, None]) * df_fb), y_tf4 - 2.0 * y_tf3 + y_tf2
    snr_tf3, snr_pc4, p_zl = y_tf3 / (sd3 + 0.05), y_pc4_sc / (sd_pc4 + 0.05), _ssum2(p_tf3 * (pc <= 1e-5))
    ent_pc, ent_tf3 = -_ssum2(pc * np.log(np.clip(pc, 1e-9, 1.0))), -_ssum2(p_tf3 * np.log(np.clip(p_tf3, 1e-9, 1.0)))
    pmax, is_p1 = np.max(pc, axis=1), (np.max(pc, axis=1) > 0.999).astype(np.float64)
    l1_dp, l1_dz, l1_ds, l1_anc = (0.5 * _ssum2(np.abs(a - b)) for a, b in ((pd, pc), (pd, pz), (pd, ps), (p_anc, pc)))
    dom_pc, dom_sh3, ptc_pc = _ssum2(dom * pc), _ssum2(dom * (p_tf3 - pc)), _ssum2(ptc * pc)
    fb_gain, sc_gain, log_hr = y_dyn - y_zfb, y_dyn - y_sc, np.log(np.maximum(hr_u, 0.005))
    cis_fb_ag = np.sign(y_zfb) * np.sign(fb_gain) * np.minimum(np.abs(y_zfb), np.abs(fb_gain))
    cov_p0_de, cov_p0_fb = _ssum2((u * pc) * de) - j0 * _ssum2(pc * de), _ssum2((u * pc) * df_fb) - j0 * _ssum2(pc * df_fb)

    xt_k = np.column_stack([
        y_pc4_sc, y_pc4_50, y_pc3, y_tf3, y_pc3_50, y_pc_fb3, y_sc3, y_dyn, y_sc, y_zfb, cis_fb_ag, snr_pc4, snr_tf3,
        np.arcsinh(y_pc4_sc / 0.03), np.arcsinh(y_pc3 / 0.03), sd3, sd_pc4, curv_tf3, slope_tf3, p_zl, j0, hr_u, log_hr,
        dom_sh3, dom_pc, ptc_pc, has_kin, has_kin * y_pc4_sc, has_kin * y_zfb, is_fb_u, pmax, is_p1, gm, kd_abs, l1_dp, l1_anc, ent_pc,
    ])
    xf_k = np.column_stack([
        y_tf3, y_pc3, y_pc4_sc, y_pc4_50, y_pc3_50, y_pc_fb3, y_sc3, y_tf2, y_tf4, y_dyn, y_sc, y_zfb, fb_gain, sc_gain,
        cis_fb_ag, d_anc, d_anc_de, cov_p0_de, cov_p0_fb, snr_tf3, snr_pc4, var3, var_pc4, var_pc, slope_tf3, curv_tf3, p_zl,
        j0, hr_u, log_hr, y_tf3 / (hr_u + 0.03), y_pc4_sc / (hr_u + 0.03), np.min(u, axis=1), pmax, is_p1,
        np.sum(pc > 1e-3, axis=1), np.full(g, math.log(float(k))), ent_pc, ent_tf3, ent_tf3 - ent_pc, l1_dp, l1_dz, l1_ds,
        l1_anc, dom_pc, dom_sh3, ptc_pc, has_kin, has_kin * y_zfb, has_kin * y_pc4_sc, is_fb_u, is_fb_u * y_pc4_sc, gm, kd_fc,
        kd_abs, iw, nmd, kdeg, kmax, spen, dg0, gc0, acc0, fz_nm, fz_mc, fz_std, y6, y24, y72, lpr,
    ])
    return ia, xf_k, xt_k, hr_u, hr_d, d2, spen, y6, y24, y72, lpr, iso_pack


def _extract_batch_features(records: Sequence[StericCandidateRecord], *, require_target: bool = False) -> _BatchFeatures:
    n = len(records)
    Xf, Xt = np.zeros((n, 70), dtype=np.float64), np.zeros((n, 37), dtype=np.float64)
    h_up, h_dn, d2_c, s_pen = (np.zeros(n, dtype=np.float64) for _ in range(4))
    y6_a, y24_a, y72_a, lpr_a = (np.zeros(n, dtype=np.float64) for _ in range(4))
    rbps = tuple(str(r.rbp_symbol).strip().upper() for r in records)
    k_iso: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    if n == 0:
        return _BatchFeatures(Xf, Xt, k_iso, h_up, h_dn, d2_c, s_pen, rbps, y6_a, y24_a, y72_a, lpr_a)
    by_k: dict[int, list[int]] = {}
    for idx, rec in enumerate(records):
        by_k.setdefault(_validate_record(rec, require_target=require_target), []).append(idx)
    for k, idxs in sorted(by_k.items()):
        ia, xf_k, xt_k, hr_u, hr_d, d2, spen, y6, y24, y72, lpr, iso_pack = _extract_k_group_features(records, idxs, k)
        Xf[ia], Xt[ia], h_up[ia], h_dn[ia], d2_c[ia], s_pen[ia] = xf_k, xt_k, hr_u, hr_d, d2, spen
        y6_a[ia], y24_a[ia], y72_a[ia], lpr_a[ia], k_iso[k] = y6, y24, y72, lpr, iso_pack
    return _BatchFeatures(Xf, Xt, k_iso, h_up, h_dn, d2_c, s_pen, rbps, y6_a, y24_a, y72_a, lpr_a)


def _make_lco_folds(records: Sequence[StericCandidateRecord], max_folds: int = 4, seed: int = 42) -> np.ndarray:
    n = len(records)
    groups = [_norm_chrom(r.chrom) for r in records]
    if len({g for g in groups if g}) < 3:
        groups = [str(r.gene_id) for r in records]
    uniq = sorted({g for g in groups if g})
    if len(uniq) < 3:
        perm, nf, folds = np.random.default_rng(seed).permutation(n), min(max_folds, max(2, n)), np.zeros(n, dtype=np.int32)
        for f in range(nf):
            folds[perm[f::nf]] = f
        return folds
    nf, counts = min(max_folds, len(uniq)), {}
    for g in groups:
        counts[g] = counts.get(g, 0) + 1
    sizes, g_to_f = [0] * nf, {}
    for g in sorted(counts, key=lambda key: (-counts[key], key)):
        bf = int(np.argmin(sizes))
        g_to_f[g], sizes[bf] = bf, sizes[bf] + counts[g]
    return np.asarray([g_to_f[g] for g in groups], dtype=np.int32)


@dataclass
class _EBRbpState:
    gvals: tuple[float, float, float, float]
    sums: tuple[dict[str, float], dict[str, float], dict[str, float], dict[str, int], dict[str, float], dict[str, int]]
    prior_m: float
    pm_p: float

    def apply(self, rbps: Sequence[str], d2: np.ndarray, sign_scale: np.ndarray | None = None) -> np.ndarray:
        gh, gr, ghr, gp = self.gvals
        sh, sr, shr, cnt, sp, cp = self.sums
        out = np.zeros((len(rbps), 4), dtype=np.float64)
        for i, r in enumerate(rbps):
            if (c := float(cnt.get(r, 0))) > 0.0:
                out[i, 0] = (sh[r] + self.prior_m * gh) / (c + self.prior_m) - gh
                out[i, 2] = (sr[r] + self.prior_m * gr) / (c + self.prior_m) - gr
                out[i, 3] = (shr[r] + self.prior_m * ghr) / (c + self.prior_m) - ghr
            if (c_p := float(cp.get(r, 0))) > 0.0:
                out[i, 1] = (sp[r] + self.pm_p * gp) / (c_p + self.pm_p) - gp
        damp = (1.0 / (1.0 + 0.50 * np.log1p(np.maximum(d2, 0.0))))[:, None]
        return out * (damp * sign_scale[:, None] if sign_scale is not None else damp)


def _fit_eb_state(
    rbps: Sequence[str], hits: np.ndarray, res: np.ndarray, hres: np.ndarray,
    pos_anc: np.ndarray, ti: np.ndarray, prior_m: float = 35.0,
) -> _EBRbpState:
    gh, gr, ghr = (float(np.mean(x[ti])) if ti.size > 0 else 0.0 for x in (hits, res, hres))
    pos_ti = ti[pos_anc[ti]]
    gp = float(np.mean(hits[pos_ti])) if pos_ti.size >= 10 else gh
    sh: dict[str, float] = {}
    sr: dict[str, float] = {}
    shr: dict[str, float] = {}
    cnt: dict[str, int] = {}
    sp: dict[str, float] = {}
    cp: dict[str, int] = {}
    for idx in ti:
        r = rbps[int(idx)]
        sh[r], sr[r] = sh.get(r, 0.0) + float(hits[idx]), sr.get(r, 0.0) + float(res[idx])
        shr[r], cnt[r] = shr.get(r, 0.0) + float(hres[idx]), cnt.get(r, 0) + 1
        if pos_anc[idx]:
            sp[r], cp[r] = sp.get(r, 0.0) + float(hits[idx]), cp.get(r, 0) + 1
    return _EBRbpState((gh, gr, ghr, gp), (sh, sr, shr, cnt, sp, cp), prior_m, max(18.0, 0.65 * prior_m))


def _fit_oof_eb_rbp(
    rbps: Sequence[str], y: np.ndarray, anc: np.ndarray, sf: np.ndarray, d2: np.ndarray, prior_m: float = 35.0,
) -> tuple[np.ndarray, _EBRbpState]:
    hits, res, pos_anc = (y >= 0.02).astype(np.float64), np.clip(y - anc, -0.40, 0.40), anc > 0.015
    hres = hits - expit(np.clip((anc - 0.025) / 0.045, -10.0, 10.0))
    tr_out = np.zeros((len(rbps), 4), dtype=np.float64)
    if len(uniq_sf := sorted(set(sf.tolist()))) >= 2:
        for f in uniq_sf:
            va, ti = np.flatnonzero(sf == f), np.flatnonzero(sf != f)
            if ti.size > 0 and va.size > 0:
                tr_out[va] = _fit_eb_state(rbps, hits, res, hres, pos_anc, ti, prior_m).apply([rbps[int(i)] for i in va], d2[va])
    return tr_out, _fit_eb_state(rbps, hits, res, hres, pos_anc, np.arange(len(rbps), dtype=np.int64), prior_m)


@dataclass
class _ConcatHEBIso:
    B_cat: np.ndarray
    C_cat: np.ndarray
    rbp_iso: np.ndarray
    idx_cat: np.ndarray
    u_pc_cat: np.ndarray
    blocks: list[tuple[int, int, int, int, int, int, np.ndarray]]
    n_rows: int
    n_iso_tot: int
    n_rbps: int


def _build_concat_heb_iso(
    k_data: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    rbp_ids: np.ndarray, n_rbps: int, mask: np.ndarray | None = None,
) -> _ConcatHEBIso:
    bp, cp, rp, ip, up, blocks, r_off, b_off = [], [], [], [], [], [], 0, 0
    for k, (ia, u, pc, B, C) in k_data.items():
        if mask is not None:
            if not np.any(m := mask[ia]):
                continue
            idx_m, u_m, pc_m, B_m, C_m = ia[m], np.ascontiguousarray(u[m]), pc[m], np.ascontiguousarray(B[m]), np.ascontiguousarray(C[m])
        else:
            idx_m, u_m, pc_m, B_m, C_m = ia, u, pc, B, C
        gm = int(idx_m.size)
        bp.append(B_m.reshape(gm * k, _N_ISO_GLOB))
        cp.append(C_m.reshape(gm * k, _N_ISO_RBP))
        rp.append(np.repeat(rbp_ids[idx_m], k))
        ip.append(idx_m)
        up.append(_ssum2(u_m * pc_m))
        blocks.append((r_off, r_off + gm, b_off, b_off + gm * k, gm, k, u_m))
        r_off, b_off = r_off + gm, b_off + gm * k
    if not bp:
        return _ConcatHEBIso(
            np.zeros((0, _N_ISO_GLOB)), np.zeros((0, _N_ISO_RBP)),
            np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int64), np.zeros(0), [], 0, 0, n_rbps,
        )
    return _ConcatHEBIso(
        np.ascontiguousarray(np.vstack(bp), dtype=np.float64),
        np.ascontiguousarray(np.vstack(cp), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(rp), dtype=np.int32),
        np.concatenate(ip), np.concatenate(up), blocks, r_off, b_off, n_rbps,
    )


def _fit_heb_iso(
    cb: _ConcatHEBIso, y_all: np.ndarray, loss_type: str, use_rbp: bool,
    lam_g: float, lam_r: float = 4e-4, init_params: np.ndarray | None = None, maxiter: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    Pg, Pr, R = _N_ISO_GLOB, _N_ISO_RBP, (cb.n_rbps if use_rbp else 0)
    w_prior = np.zeros(Pg, dtype=np.float64)
    w_prior[0], w_prior[1], w_prior[4] = 0.60, 3.00, 0.40
    if cb.n_rows == 0:
        return w_prior, np.zeros((R, Pr), dtype=np.float64)
    yt, inv_n = y_all[cb.idx_cat], 1.0 / max(float(cb.n_rows), 1.0)
    yhat, grad_iso = np.empty(cb.n_rows, dtype=np.float64), np.empty(cb.n_iso_tot, dtype=np.float64)

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        wg = params[:Pg]
        logits = cb.B_cat @ wg + (np.sum(cb.C_cat * params[Pg:].reshape(R, Pr)[cb.rbp_iso], axis=1) if R > 0 else 0.0)
        ph_cache = []
        for r0, r1, b0, b1, gm, k, u_m in cb.blocks:
            ph = _softmax_2d(logits[b0:b1].reshape(gm, k))
            ub = _ssum2(ph * u_m)
            yhat[r0:r1] = ub - cb.u_pc_cat[r0:r1]
            ph_cache.append((ph, ub))
        r = yhat - yt
        if loss_type == "mse":
            loss, dy = 0.5 * float(np.dot(r, r)) * inv_n, r * inv_n
        else:
            ar, hd = np.abs(r), 0.06
            q = ar <= hd
            loss, dy = float(np.sum(np.where(q, 0.5 * r * r, hd * (ar - 0.5 * hd)))) * inv_n, np.where(q, r, hd * np.sign(r)) * inv_n
        for (r0, r1, b0, b1, _, _, u_m), (ph, ub) in zip(cb.blocks, ph_cache, strict=True):
            grad_iso[b0:b1] = (dy[r0:r1, None] * (ph * (u_m - ub[:, None]))).ravel()
        dw = wg - w_prior
        reg, g_wg = 0.5 * lam_g * float(np.dot(dw, dw)), cb.B_cat.T @ grad_iso + lam_g * dw
        if R > 0:
            Wr = params[Pg:].reshape(R, Pr)
            g_Wr = np.column_stack([np.bincount(cb.rbp_iso, weights=grad_iso * cb.C_cat[:, j], minlength=R) + lam_r * Wr[:, j] for j in range(Pr)])
            return loss + reg + 0.5 * lam_r * float(np.sum(Wr * Wr)), np.concatenate([g_wg, g_Wr.ravel()])
        return loss + reg, g_wg

    p0 = init_params.copy() if (init_params is not None and init_params.size == Pg + R * Pr) else np.concatenate([w_prior, np.zeros(R * Pr, dtype=np.float64)])
    out = np.asarray(minimize(_obj, p0, method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-9}).x, dtype=np.float64)
    out = out if np.all(np.isfinite(out)) else p0
    return out[:Pg], out[Pg:].reshape(R, Pr) if R > 0 else np.zeros((0, Pr), dtype=np.float64)


def _pred_heb_iso(cb: _ConcatHEBIso, wg: np.ndarray, Wr: np.ndarray, n_total: int, rbp_sign_iso: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    yhat, sd_u = np.zeros(n_total, dtype=np.float64), np.zeros(n_total, dtype=np.float64)
    if cb.n_rows == 0:
        return yhat, sd_u
    logits = cb.B_cat @ wg
    if Wr.shape[0] > 0 and np.any(known := cb.rbp_iso >= 0):
        logits = logits.copy()
        rt = np.sum(cb.C_cat[known] * Wr[cb.rbp_iso[known]], axis=1)
        logits[known] += rt * rbp_sign_iso[known] if rbp_sign_iso is not None else rt
    for r0, r1, b0, b1, gm, k, u_m in cb.blocks:
        ph = _softmax_2d(logits[b0:b1].reshape(gm, k))
        ub = _ssum2(ph * u_m)
        idx_blk = cb.idx_cat[r0:r1]
        yhat[idx_blk], sd_u[idx_blk] = ub - cb.u_pc_cat[r0:r1], np.sqrt(np.maximum(_ssum2(ph * (u_m - ub[:, None]) ** 2), 0.0))
    return yhat, sd_u


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    A = X.T @ X
    A[np.diag_indices(X.shape[1])] += alpha
    A[0, 0] -= alpha - 1e-8
    return np.linalg.solve(A, X.T @ y)


def _fit_huber_irls(X: np.ndarray, y: np.ndarray, alpha: float, delta: float = 0.07, n_iter: int = 3) -> np.ndarray:
    w, pen, inv_d2 = _fit_ridge(X, y, alpha), np.full(X.shape[1], alpha, dtype=np.float64), 1.0 / (delta * delta)
    pen[0] = 1e-8
    for _ in range(n_iter):
        wt = 1.0 / np.sqrt(1.0 + ((X @ w - y) ** 2) * inv_d2)
        H = (X.T * wt) @ X
        H[np.diag_indices(X.shape[1])] += pen
        w = np.linalg.solve(H, X.T @ (wt * y))
    return w


def _fit_logistic_irls(X: np.ndarray, y_b: np.ndarray, alpha: float, max_iter: int = 6) -> np.ndarray:
    w, pen = np.zeros(X.shape[1], dtype=np.float64), np.full(X.shape[1], alpha, dtype=np.float64)
    yb = float(np.clip(np.mean(y_b), 1e-4, 1.0 - 1e-4))
    w[0], pen[0] = math.log(yb / (1.0 - yb)), 1e-6
    for _ in range(max_iter):
        p = expit(np.clip(X @ w, -20.0, 20.0))
        H = (X.T * np.maximum(p * (1.0 - p), 1e-5)) @ X
        H[np.diag_indices(X.shape[1])] += pen
        try:
            step = np.linalg.solve(H, X.T @ (p - y_b) + pen * w)
        except np.linalg.LinAlgError:
            break
        w -= step
        if float(np.max(np.abs(step))) < 1e-4:
            break
    return w


def _fit_pnorm_push(
    X: np.ndarray, y_hit: np.ndarray, p_pow: float = 2.2, fp_weight: float = 2.8,
    lam: float = 0.06, sample_w: np.ndarray | None = None, maxiter: int = 70,
) -> np.ndarray:
    n_s, d = X.shape
    pos = y_hit >= 0.5
    neg = ~pos
    if not np.any(pos) or not np.any(neg):
        return np.zeros(d, dtype=np.float64)
    wp_r = np.ones(int(np.sum(pos)), dtype=np.float64) if sample_w is None else np.maximum(sample_w[pos], 1e-6)
    wn_r = np.ones(int(np.sum(neg)), dtype=np.float64) if sample_w is None else np.maximum(sample_w[neg], 1e-6)
    wp, wn = wp_r / float(np.sum(wp_r)), wn_r / float(np.sum(wn_r))

    def _obj(w: np.ndarray) -> tuple[float, np.ndarray]:
        s = np.clip(X @ w, -24.0, 24.0)
        sp, sn = s[pos], s[neg]
        lp, ln = np.logaddexp(0.0, -sp), np.logaddexp(0.0, sn)
        loss = float(np.dot(wp, lp)) + fp_weight * float(np.dot(wn, ln**p_pow)) + 0.5 * lam * float(np.dot(w[1:], w[1:]))
        ds = np.zeros(n_s, dtype=np.float64)
        ds[pos], ds[neg] = -wp * expit(-sp), fp_weight * wn * p_pow * (np.maximum(ln, 1e-12) ** (p_pow - 1.0)) * expit(sn)
        grad = X.T @ ds
        grad[1:] += lam * w[1:]
        return loss, grad

    res = minimize(_obj, np.zeros(d, dtype=np.float64), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-7})
    w_out = np.asarray(res.x, dtype=np.float64)
    return w_out if np.all(np.isfinite(w_out)) else np.zeros(d, dtype=np.float64)


class _StdScaler:
    def __init__(self, mean: np.ndarray, inv_std: np.ndarray, clip_v: float) -> None:
        self.mean, self.inv_std, self.clip_v = mean, inv_std, clip_v

    @classmethod
    def fit(cls, A: np.ndarray, clip_v: float) -> _StdScaler:
        st = np.std(A, axis=0, keepdims=True)
        return cls(np.mean(A, axis=0, keepdims=True), np.where(st > 1e-6, 1.0 / np.where(st > 1e-6, st, 1.0), 0.0), clip_v)

    def transform(self, A: np.ndarray) -> np.ndarray:
        return np.hstack([np.ones((A.shape[0], 1), dtype=np.float64), np.clip((A - self.mean) * self.inv_std, -self.clip_v, self.clip_v)])


class _NystromRbf:
    def __init__(self, centers: np.ndarray, c2: np.ndarray, blocks: tuple[tuple[float, np.ndarray], ...]) -> None:
        self.centers, self.c2, self.blocks = centers, c2, blocks

    @classmethod
    def fit(cls, Z: np.ndarray, n_landmarks: int, seed: int) -> tuple[_NystromRbf, np.ndarray]:
        n_tr, d = Z.shape
        m = min(n_landmarks, n_tr)
        C = Z[np.random.default_rng(seed).choice(n_tr, size=m, replace=False) if m < n_tr else np.arange(n_tr)].copy()
        a2, c2 = np.sum(Z * Z, axis=1, keepdims=True), np.sum(C * C, axis=1, keepdims=True).T
        d2_cc, d2_t = np.maximum(c2.T + c2 - 2.0 * (C @ C.T), 0.0), np.maximum(a2 + c2 - 2.0 * (Z @ C.T), 0.0)
        blocks, pt = [], [np.ones((n_tr, 1), dtype=np.float64)]
        for mult in (0.9, 2.5):
            gam = 1.0 / max(mult * float(max(d, 1)), 1.0)
            vals, vecs = np.linalg.eigh(np.exp(-gam * d2_cc) + 1e-4 * np.eye(m, dtype=np.float64))
            if np.any(keep := vals > 1e-4):
                inv_s = vecs[:, keep] / np.sqrt(vals[keep])[None, :]
                blocks.append((gam, inv_s))
                pt.append(np.exp(-gam * d2_t) @ inv_s)
        return cls(C, c2, tuple(blocks)), np.hstack(pt)

    def transform(self, Z: np.ndarray) -> np.ndarray:
        d2 = np.maximum(np.sum(Z * Z, axis=1, keepdims=True) + self.c2 - 2.0 * (Z @ self.centers.T), 0.0)
        return np.hstack([np.ones((Z.shape[0], 1), dtype=np.float64), *(np.exp(-g * d2) @ s for g, s in self.blocks)])


def _fit_suite(tr_f: _BatchFeatures, y_tr: np.ndarray, tr_idx: np.ndarray, sub_folds: np.ndarray, cfg: StericPlannerConfig, seed: int) -> dict[str, Any]:
    n_t, n_all, reg = int(tr_idx.size), tr_f.X_full.shape[0], max(float(cfg.l2_reg), 1e-4)
    sc, yt = max(1.0, float(n_t) / 1000.0) * reg, y_tr[tr_idx]
    ht = (yt >= 0.02).astype(np.float64)
    tr_rbps = [tr_f.rbps[int(i)] for i in tr_idx]
    rbp_to_id = {r: idx for idx, r in enumerate(sorted(set(tr_rbps)))}
    n_rbps = len(rbp_to_id)
    tr_mask = np.zeros(n_all, dtype=bool)
    tr_mask[tr_idx] = True
    cb_tr = _build_concat_heb_iso(tr_f.k_iso_data, np.asarray([rbp_to_id.get(r, -1) for r in tr_f.rbps], dtype=np.int32), n_rbps, mask=tr_mask)

    wg_ph, Wr_ph = _fit_heb_iso(cb_tr, y_tr, "huber", False, 7e-5 * reg, maxiter=36)
    wg_pm, Wr_pm = _fit_heb_iso(cb_tr, y_tr, "mse", False, 1.0e-4 * reg, init_params=wg_ph, maxiter=22)
    wg_hh, Wr_hh = _fit_heb_iso(cb_tr, y_tr, "huber", True, 7e-5 * reg, 3.5e-4 * reg, np.concatenate([wg_ph, np.zeros(n_rbps * _N_ISO_RBP)]), 30)
    wg_hm, Wr_hm = _fit_heb_iso(cb_tr, y_tr, "mse", True, 1.0e-4 * reg, 2.0e-3 * reg, np.concatenate([wg_pm, np.zeros(n_rbps * _N_ISO_RBP)]), 22)
    ip_a, sd_a = _pred_heb_iso(cb_tr, wg_ph, Wr_ph, n_all)
    imp_a, _ = _pred_heb_iso(cb_tr, wg_pm, Wr_pm, n_all)
    ih_a, _ = _pred_heb_iso(cb_tr, wg_hh, Wr_hh, n_all)
    im_a, _ = _pred_heb_iso(cb_tr, wg_hm, Wr_hm, n_all)
    ip_tr, sd_tr, imp_tr, ih_tr, im_tr = ip_a[tr_idx], sd_a[tr_idx], imp_a[tr_idx], ih_a[tr_idx], im_a[tr_idx]

    eb_tr, eb_state = _fit_oof_eb_rbp(tr_rbps, yt, ip_tr, sub_folds, tr_f.d2_ctrl[tr_idx], 35.0)
    Xf_tr = np.column_stack([tr_f.X_full[tr_idx], ip_tr, imp_tr, sd_tr, eb_tr])
    sc_full = _StdScaler.fit(Xf_tr, 6.0)
    Zfb = sc_full.transform(Xf_tr)
    res_anc, res_imp = np.clip(yt - tr_f.X_full[tr_idx, 2], -0.35, 0.35), np.clip(yt - imp_tr, -0.35, 0.35)
    y_nsc = ndtri(np.clip(rankdata(yt) / float(n_t + 1), 1e-4, 1.0 - 1e-4))
    core_ext = np.concatenate([np.asarray(_RBF_CORE_IDX, dtype=np.intp), np.arange(tr_f.X_full.shape[1], Xf_tr.shape[1], dtype=np.intp)])
    rbf_main, Phi_tr = _NystromRbf.fit(Zfb[:, 1:][:, core_ext], 68, seed)

    feas = tr_f.h_up[tr_idx] >= float(cfg.min_headroom)
    if int(np.sum(feas)) < min(25, max(4, n_t // 2)):
        feas = np.ones(n_t, dtype=bool)
    hf, yf = ht[feas], yt[feas]
    Xp = np.column_stack([tr_f.X_top[tr_idx][feas], ip_tr[feas], imp_tr[feas]])
    Xb = np.column_stack([Xp, eb_tr[feas]])
    Xh = np.column_stack([Xb, ih_tr[feas], im_tr[feas]])
    sc_p, sc_b, sc_h = _StdScaler.fit(Xp, 5.0), _StdScaler.fit(Xb, 5.0), _StdScaler.fit(Xh, 5.0)
    Zp, Zb, Zh = sc_p.transform(Xp), sc_b.transform(Xb), sc_h.transform(Xh)
    mw = np.where(hf >= 0.5, 1.0 + 0.50 * np.clip((yf - 0.02) / 0.10, 0.0, 1.0), 1.0 + 0.50 * np.clip((0.02 - yf) / 0.10, 0.0, 1.0))
    rbf_skip, Phi_sk = _NystromRbf.fit(Zb[:, [c + 1 for c in _SKIP_COLS]], 44, seed + 13)
    return {
        "rbp_to_id": rbp_to_id, "n_rbps": n_rbps, "iso": ((wg_ph, Wr_ph), (wg_pm, Wr_pm), (wg_hh, Wr_hh), (wg_hm, Wr_hm)),
        "eb": eb_state, "sc": (sc_full, sc_p, sc_b, sc_h), "core_ext": core_ext, "rbf": (rbf_main, rbf_skip),
        "lin": (_fit_ridge(Zfb, res_anc, 550.0 * sc), _fit_ridge(Zfb, res_imp, 550.0 * sc),
                _fit_huber_irls(Zfb, res_imp, 550.0 * sc), _fit_ridge(Zfb, y_nsc, 500.0 * sc),
                _fit_ridge(Phi_tr, res_imp, 55.0 * sc), _fit_ridge(Phi_tr, y_nsc, 55.0 * sc)),
        "cls": (_fit_pnorm_push(Zp, hf, 2.2, 2.8, 0.055 * reg), _fit_pnorm_push(Zb, hf, 2.2, 2.8, 0.055 * reg),
                _fit_pnorm_push(Zb, hf, max(float(cfg.pnorm_sharp_p), 1.5), 6.0, 0.075 * reg),
                _fit_pnorm_push(Zb, hf, 2.2, 2.8, 0.06 * reg, mw), _fit_logistic_irls(Zb, hf, 55.0 * sc),
                _fit_pnorm_push(Zh, hf, 2.2, 2.8, 0.060 * reg),
                _fit_pnorm_push(np.hstack([Zb, 0.35 * Phi_sk[:, 1:]]), hf, 2.2, 2.8, 0.09 * reg, maxiter=45)),
    }


def _predict_suite(
    st: dict[str, Any], ev_f: _BatchFeatures, mask: np.ndarray | None = None, rbp_sign: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_all = ev_f.X_full.shape[0]
    idx = np.flatnonzero(mask) if mask is not None else np.arange(n_all, dtype=np.int64)
    if idx.size == 0:
        return np.zeros((0, 8)), np.zeros((0, 2)), np.zeros((0, 7))
    cb = _build_concat_heb_iso(ev_f.k_iso_data, np.asarray([st["rbp_to_id"].get(r, -1) for r in ev_f.rbps], dtype=np.int32), st["n_rbps"], mask=mask)
    rs_iso = (
        np.concatenate([np.repeat(rbp_sign[cb.idx_cat[r0:r1]], k) for r0, r1, _, _, _, k, _ in cb.blocks])
        if (rbp_sign is not None and cb.n_rows > 0)
        else None
    )
    (wph, Wph), (wpm, Wpm), (whh, Whh), (whm, Whm) = st["iso"]
    ip_a, sd_a = _pred_heb_iso(cb, wph, Wph, n_all)
    imp_a, _ = _pred_heb_iso(cb, wpm, Wpm, n_all)
    ih_a, _ = _pred_heb_iso(cb, whh, Whh, n_all, rs_iso)
    im_a, _ = _pred_heb_iso(cb, whm, Whm, n_all, rs_iso)
    ip, sd, imp, ih, im = ip_a[idx], sd_a[idx], imp_a[idx], ih_a[idx], im_a[idx]
    eb = st["eb"].apply([ev_f.rbps[int(i)] for i in idx], ev_f.d2_ctrl[idx], rbp_sign[idx] if rbp_sign is not None else None)
    sc_full, sc_p, sc_b, sc_h = st["sc"]
    Zfb = sc_full.transform(np.column_stack([ev_f.X_full[idx], ip, imp, sd, eb]))
    rbf_main, rbf_skip = st["rbf"]
    Phi = rbf_main.transform(Zfb[:, 1:][:, st["core_ext"]])
    wsr, wimr, wimh, wrl, wimk, wrk = st["lin"]
    Xp = np.column_stack([ev_f.X_top[idx], ip, imp])
    Xb = np.column_stack([Xp, eb])
    Zp, Zb, Zh = sc_p.transform(Xp), sc_b.transform(Xb), sc_h.transform(np.column_stack([Xb, ih, im]))
    Phi_sk = rbf_skip.transform(Zb[:, [c + 1 for c in _SKIP_COLS]])
    wp_p, wp_b, wp_3, wp_m, wlr, wp_h, wp_s = st["cls"]
    reg = np.column_stack([ih, im, ip, imp, ev_f.X_full[idx, 2] + Zfb @ wsr, imp + Zfb @ wimr, imp + Zfb @ wimh, imp + Phi @ wimk])
    rnk = np.column_stack([Zfb @ wrl, Phi @ wrk])
    cls = np.column_stack([Zb @ wp_b, Zh @ wp_h, Zb @ wp_3, Zb @ wp_m, Zp @ wp_p, np.hstack([Zb, 0.35 * Phi_sk[:, 1:]]) @ wp_s, np.clip(Zb @ wlr, -12.0, 12.0)])
    return reg, rnk, cls


def _transform_regime(records: Sequence[StericCandidateRecord], regime: AblationRegime, seed: int) -> tuple[list[StericCandidateRecord], np.ndarray | None]:
    if regime == "dynamic":
        return list(records), None
    if regime == "static_comp":
        return [replace(r, p_dynamic=np.asarray(r.p_static_comp, dtype=np.float64)) for r in records], None
    if regime == "zero_feedback":
        z_recs = [
            replace(
                r, p_dynamic=np.asarray(r.p_zero_fb, dtype=np.float64),
                p_static_comp=np.asarray(r.p_zero_fb, dtype=np.float64), k_iso_degree=0.0, k_iso_max=0.0,
            )
            for r in records
        ]
        return z_recs, np.zeros(len(records), dtype=np.float64)
    n = len(records)
    rng = np.random.default_rng(seed)
    keys = [(r.rbp_symbol.strip().upper(), r.gene_id.strip()) for r in records]
    uniq = sorted(set(keys))
    if n == 1:
        signs = np.array([-1.0], dtype=np.float64)
    elif len(uniq) >= 2:
        perm = rng.permutation(np.array([-1.0] * ((len(uniq) + 1) // 2) + [1.0] * (len(uniq) // 2)))
        kmap = {k: float(perm[i]) for i, k in enumerate(uniq)}
        signs = np.asarray([kmap[k] for k in keys], dtype=np.float64)
    else:
        signs = np.asarray(rng.permutation(np.array([-1.0] * ((n + 1) // 2) + [1.0] * (n // 2))), dtype=np.float64)
    out = []
    for i, r in enumerate(records):
        lpz, lpd = np.log(np.clip(np.asarray(r.p_zero_fb, dtype=np.float64), 1e-6, 1.0)), np.log(np.clip(np.asarray(r.p_dynamic, dtype=np.float64), 1e-6, 1.0))
        lg = lpz + float(signs[i]) * (lpd - lpz)
        e = np.exp(np.clip(lg - float(np.max(lg)), -40.0, 0.0))
        out.append(replace(r, p_dynamic=np.ascontiguousarray(e / max(_ssum1(e), 1e-300), dtype=np.float64)))
    return out, signs


def _build_outputs(
    records: Sequence[StericCandidateRecord], ev_f: _BatchFeatures,
    scores: np.ndarray, exp_res: np.ndarray, rel: np.ndarray, disp: np.ndarray,
) -> tuple[PlannerCandidateOutput, ...]:
    return tuple(
        PlannerCandidateOutput(
            records[i].candidate_id, records[i].gene_id, float(scores[i]), float(exp_res[i]), float(rel[i]),
            float(disp[i]), float(ev_f.h_up[i]), float(ev_f.h_dn[i]), float(ev_f.d2_ctrl[i]),
            bool(records[i].safety_eligible), float(ev_f.safety_pen[i]), float(ev_f.y6[i]),
            float(ev_f.y24[i]), float(ev_f.y72[i]), float(ev_f.log_pratio[i]),
        )
        for i in range(len(records))
    )


class StericASOPlanner:
    """Promoted `r1_b0_a2` cis-dynamic steric ASO planner over frozen `Stage 2-4` forward representations."""

    config: StericPlannerConfig

    def __init__(self, config: StericPlannerConfig | None = None) -> None:
        cfg = config or StericPlannerConfig()
        if (
            not cfg.ref_context.strip() or "K562" in cfg.ref_context.strip().upper() or int(cfg.n_cv_folds) < 2
            or not math.isfinite(float(cfg.l2_reg)) or float(cfg.l2_reg) <= 0.0
            or not math.isfinite(float(cfg.pnorm_sharp_p)) or float(cfg.pnorm_sharp_p) <= 1.0
            or not math.isfinite(float(cfg.safety_penalty_weight)) or float(cfg.safety_penalty_weight) < 0.0
            or not math.isfinite(float(cfg.min_headroom)) or float(cfg.min_headroom) < 0.0
        ):
            raise ValueError("Invalid StericPlannerConfig (K562 ref_context is forbidden; hyperparameters must be valid).")
        self.config, self._is_fitted, self._n_train_records, self._k562_rows, self._d037_rows = cfg, False, 0, 0, 0
        self._fold_suites: tuple[dict[str, Any], ...] = ()
        self._full_suite: dict[str, Any] | None = None
        self._ha_stats: tuple[np.ndarray, np.ndarray, float] = (np.zeros(8), np.ones(8), 0.0)
        self._hb_stats: tuple[tuple[float, float], ...] = ()
        self._fusion: tuple[float, float, float, float, float] = (0.06, 0.65, 0.0, 0.0, 1.0)
        e0 = np.empty(0, dtype=np.float64)
        self._oof_refs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (e0, e0, e0, e0, e0)

    @property
    def is_fitted(self) -> bool: return self._is_fitted
    @property
    def n_train_records(self) -> int: return self._n_train_records
    @property
    def k562_treated_rows_in_fit(self) -> int: return self._k562_rows
    @property
    def d037_chrom_rows_in_fit(self) -> int: return self._d037_rows

    def _enforce_governance(self, train_records: Sequence[StericCandidateRecord]) -> None:
        excl = frozenset(_norm_chrom(c) for c in (self.config.excluded_train_chroms | D037_EXCLUDED_TRAIN_CHROMS))
        for rec in train_records:
            if "K562" in rec.cell_context.strip().upper():
                raise ValueError(f"0% K562 treated fit guard violated on {rec.candidate_id!r}.")
            if _norm_chrom(rec.chrom) in excl:
                raise ValueError(f"D037 confirmation chromosome lock violated on {rec.candidate_id!r} ({rec.chrom!r}).")
            if strip_ensembl_version(rec.gene_id.strip()).upper() in _D037_M02_REPORTING_GENES:
                raise ValueError(f"D037 M02 reporting shortlist lock violated on {rec.candidate_id!r} ({rec.gene_id!r}).")
            if "gse245324" in f"{rec.cell_context} {rec.candidate_id} {rec.perturbation_id} {rec.gene_id} {rec.chrom}".lower():
                raise ValueError(f"D037 gse245324_local isolation lock violated on {rec.candidate_id!r}.")

    def _head_a_b_features(
        self, f: _BatchFeatures, reg: np.ndarray, rnk: np.ndarray, cls: np.ndarray, ha: tuple[np.ndarray, np.ndarray, float],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        ha_m, ha_s, d_med = ha
        spec = [cls[:, j] for j in range(7)] + [0.55 * f.X_top[:, 0] + 0.45 * f.X_top[:, 2]]
        z = [np.clip((c - ha_m[j]) / ha_s[j], -5.0, 5.0) for j, c in enumerate(spec)]
        rel_raw = 0.18 * z[0] + 0.14 * z[1] + 0.14 * z[2] + 0.10 * z[3] + 0.14 * z[4] + 0.08 * z[5] + 0.06 * z[6] + 0.16 * z[7]
        disp = np.std(np.column_stack([z[0], z[2], z[3], z[4], z[5], z[7]]), axis=1)
        rel = rel_raw - 0.05 * np.maximum(disp - d_med, 0.0) - 0.012 * np.tanh(0.5 * np.log1p(f.d2_ctrl))
        hit_v = np.where(f.h_up >= float(self.config.min_headroom), rel_raw, -3.5)
        mu_e = np.clip(0.26 * reg[:, 1] + 0.24 * reg[:, 3] + 0.30 * reg[:, 7] + 0.12 * np.clip(reg[:, 4], -f.h_dn, f.h_up) + 0.08 * reg[:, 6], -f.h_dn, f.h_up)
        return rel, disp, hit_v, mu_e, np.column_stack([reg[:, 4], reg[:, 0], rnk[:, 0], rnk[:, 1], hit_v])

    def _fit_oof_cv(
        self, tr_f: _BatchFeatures, y_tr: np.ndarray, folds: np.ndarray,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
        n_tr = y_tr.size
        oof_reg, oof_rnk, oof_cls = np.zeros((n_tr, 8)), np.zeros((n_tr, 2)), np.zeros((n_tr, 7))
        cov, f_suites, min_tr = np.zeros(n_tr, dtype=bool), [], min(16, max(2, n_tr // 2))
        for fi in sorted(set(folds.tolist())):
            val_i, tr_i = np.flatnonzero(folds == fi), np.flatnonzero(folds != fi)
            if tr_i.size < min_tr or val_i.size == 0:
                continue
            suite = _fit_suite(tr_f, y_tr, tr_i, folds[tr_i], self.config, int(self.config.seed) + 31 * int(fi))
            vm = np.zeros(n_tr, dtype=bool)
            vm[val_i] = True
            oof_reg[val_i], oof_rnk[val_i], oof_cls[val_i] = _predict_suite(suite, tr_f, mask=vm)
            cov[val_i] = True
            f_suites.append(suite)
        full_suite = _fit_suite(tr_f, y_tr, np.arange(n_tr, dtype=np.int64), folds, self.config, int(self.config.seed) + 997)
        if not np.all(cov):
            oof_reg[~cov], oof_rnk[~cov], oof_cls[~cov] = _predict_suite(full_suite, tr_f, mask=~cov)
        for j in (0, 1, 2, 3, 5, 6, 7):
            oof_reg[:, j] = np.clip(oof_reg[:, j], -tr_f.h_dn, tr_f.h_up)
        return f_suites, full_suite, oof_reg, oof_rnk, oof_cls

    def _select_upper_tail_fusion(
        self, sg_t: np.ndarray, st_t: np.ndarray, z_hit: np.ndarray, y_tr: np.ndarray, safety_pen: np.ndarray,
    ) -> tuple[float, float, float, float, float]:
        n_tr, sp_w = y_tr.size, float(self.config.safety_penalty_weight)
        q72, k25, pos_m = float(np.quantile(st_t, 0.72)), max(1, int(0.25 * n_tr)), y_tr >= 0.02
        n_pos, n_neg = float(np.sum(pos_m)), float(n_tr - int(np.sum(pos_m)))
        best_cfg, best_obj, best_oof = (0.06, 0.65, q72), -1e9, sg_t
        for w_h in (0.04, 0.10, 0.16):
            for gam in (0.40, 0.70, 1.05):
                for tau in (q72 - 0.10, q72 + 0.10):
                    cand = sg_t + w_h * z_hit + gam * np.logaddexp(0.0, (st_t - tau) / 0.38) - sp_w * safety_pen
                    rho = float(spearmanr(cand, y_tr).statistic) if n_tr >= 2 else 0.0
                    rho = rho if math.isfinite(rho) else 0.0
                    y25 = float(np.mean(y_tr[np.argpartition(-cand, k25 - 1)[:k25]]))
                    auroc = (
                        (float(np.sum(rankdata(cand)[pos_m])) - 0.5 * n_pos * (n_pos + 1.0)) / (n_pos * n_neg)
                        if (n_pos > 0.0 and n_neg > 0.0)
                        else 0.5
                    )
                    if (obj := 0.30 * max(0.0, rho) + 0.20 * min(1.0, max(0.0, y25) / 0.20) + 0.05 * auroc) > best_obj:
                        best_obj, best_cfg, best_oof = obj, (w_h, gam, tau), cand
        return (best_cfg[0], best_cfg[1], best_cfg[2], float(np.mean(best_oof)), max(float(np.std(best_oof)), 1e-6))

    def fit(self, train_records: Sequence[StericCandidateRecord], *, fold_ids: Sequence[int] | None = None) -> StericASOPlanner:
        """Fit strictly on `D037`-clean `HepG2` records with non-None `observed_rescue` (`0` `K562`, `0` `chr8/9/18`)."""
        if not train_records:
            raise ValueError("train_records must be non-empty.")
        self._enforce_governance(train_records)
        n_tr = len(train_records)
        tr_f = _extract_batch_features(train_records, require_target=True)
        y_tr = np.asarray([float(r.observed_rescue) if r.observed_rescue is not None else 0.0 for r in train_records], dtype=np.float64)
        if fold_ids is not None:
            if len(fold_ids) != n_tr:
                raise ValueError(f"fold_ids length ({len(fold_ids)}) must match train_records length ({n_tr}).")
            folds = np.asarray(fold_ids, dtype=np.int32)
        else:
            folds = _make_lco_folds(train_records, int(self.config.n_cv_folds), int(self.config.seed))

        f_suites, full_suite, oof_reg, oof_rnk, oof_cls = self._fit_oof_cv(tr_f, y_tr, folds)
        feas = tr_f.h_up >= float(self.config.min_headroom)
        f_fit = feas if int(np.sum(feas)) >= min(40, max(4, n_tr // 2)) else np.ones(n_tr, dtype=bool)
        spec_tr = [oof_cls[:, j] for j in range(7)] + [0.55 * tr_f.X_top[:, 0] + 0.45 * tr_f.X_top[:, 2]]
        ha_m = np.asarray([float(np.mean(c[f_fit])) for c in spec_tr], dtype=np.float64)
        ha_s = np.asarray([max(float(np.std(c[f_fit])), 1e-6) for c in spec_tr], dtype=np.float64)
        z_t = [np.clip((c - ha_m[j]) / ha_s[j], -5.0, 5.0) for j, c in enumerate(spec_tr)]
        d_med = float(np.median(np.std(np.column_stack([z_t[0], z_t[2], z_t[3], z_t[4], z_t[5], z_t[7]]), axis=1)[f_fit]))
        ha = (ha_m, ha_s, d_med)
        rel_oof, disp_tr, _, mu_e_oof, b_mat = self._head_a_b_features(tr_f, oof_reg, oof_rnk, oof_cls, ha)

        b_st = [(float(np.mean(b_mat[:, j])), max(float(np.std(b_mat[:, j])), 1e-6)) for j in range(5)]
        zb = [(b_mat[:, j] - b_st[j][0]) / b_st[j][1] for j in range(5)]
        sg_raw = 0.28 * zb[0] + 0.10 * zb[1] + 0.25 * zb[2] + 0.23 * zb[3] + 0.14 * zb[4]
        sg_st = (float(np.mean(sg_raw)), max(float(np.std(sg_raw)), 1e-6))
        st_st = (float(np.mean(mu_e_oof)), max(float(np.std(mu_e_oof)), 1e-6))
        sg_t, st_t = (sg_raw - sg_st[0]) / sg_st[1], (mu_e_oof - st_st[0]) / st_st[1]

        self._fold_suites, self._full_suite, self._ha_stats = tuple(f_suites), full_suite, ha
        self._hb_stats = tuple([*b_st, sg_st, st_st])
        self._fusion = self._select_upper_tail_fusion(sg_t, st_t, zb[4], y_tr, tr_f.safety_pen)
        self._oof_refs = (
            np.ascontiguousarray(rel_oof, dtype=np.float64), np.ascontiguousarray(disp_tr, dtype=np.float64),
            np.ascontiguousarray(tr_f.h_up, dtype=np.float64), np.ascontiguousarray(tr_f.d2_ctrl, dtype=np.float64),
            np.ascontiguousarray(mu_e_oof, dtype=np.float64),
        )
        self._n_train_records, self._k562_rows, self._d037_rows, self._is_fitted = n_tr, 0, 0, True
        return self

    def predict_regime(
        self, records: Sequence[StericCandidateRecord], *, regime: AblationRegime = "dynamic", seed: int | None = None,
    ) -> tuple[PlannerCandidateOutput, ...]:
        """Predict deterministic candidate scores and physically clamped expected rescue for one ablation regime."""
        if not self._is_fitted or self._full_suite is None:
            raise RuntimeError("StericASOPlanner must be fitted before calling predict_regime.")
        if regime not in PLANNER_ABLATION_REGIMES:
            raise ValueError(f"Unknown ablation regime {regime!r}; expected one of {PLANNER_ABLATION_REGIMES}.")
        if not records:
            return ()
        eff_seed = int(self.config.seed if seed is None else seed)
        if regime == "random_tiling":
            ev_f = _extract_batch_features(records)
            rng = np.random.default_rng(eff_seed)
            n_ev = len(records)
            sc = rng.normal(0.0, 1.0, size=n_ev) - float(self.config.safety_penalty_weight) * ev_f.safety_pen
            er = np.clip(rng.normal(0.0, 0.05, size=n_ev) * (ev_f.h_up + ev_f.h_dn), -ev_f.h_dn, ev_f.h_up)
            return _build_outputs(records, ev_f, sc, er, rng.normal(0.0, 0.5, size=n_ev), np.ones(n_ev, dtype=np.float64))
        t_recs, rbp_sign = _transform_regime(records, regime, eff_seed)
        ev_f = _extract_batch_features(t_recs)
        f_reg, f_rnk, f_cls = _predict_suite(self._full_suite, ev_f, rbp_sign=rbp_sign)
        if self._fold_suites:
            b_reg, b_rnk, b_cls = np.zeros_like(f_reg), np.zeros_like(f_rnk), np.zeros_like(f_cls)
            for s in self._fold_suites:
                r_e, k_e, c_e = _predict_suite(s, ev_f, rbp_sign=rbp_sign)
                b_reg, b_rnk, b_cls = b_reg + r_e, b_rnk + k_e, b_cls + c_e
            inv_f = 1.0 / float(len(self._fold_suites))
            ev_reg, ev_rnk, ev_cls = 0.55 * f_reg + 0.45 * b_reg * inv_f, 0.55 * f_rnk + 0.45 * b_rnk * inv_f, 0.55 * f_cls + 0.45 * b_cls * inv_f
        else:
            ev_reg, ev_rnk, ev_cls = f_reg, f_rnk, f_cls
        for j in (0, 1, 2, 3, 5, 6, 7):
            ev_reg[:, j] = np.clip(ev_reg[:, j], -ev_f.h_dn, ev_f.h_up)
        rel_ev, disp_ev, _, mu_e_ev, b_mat = self._head_a_b_features(ev_f, ev_reg, ev_rnk, ev_cls, self._ha_stats)
        zb = [(b_mat[:, j] - self._hb_stats[j][0]) / self._hb_stats[j][1] for j in range(5)]
        sg_e = ((0.28 * zb[0] + 0.10 * zb[1] + 0.25 * zb[2] + 0.23 * zb[3] + 0.14 * zb[4]) - self._hb_stats[5][0]) / self._hb_stats[5][1]
        st_e = (mu_e_ev - self._hb_stats[6][0]) / self._hb_stats[6][1]
        w_h, gam, tau, sc_mu, sc_sd = self._fusion
        raw = sg_e + w_h * zb[4] + gam * np.logaddexp(0.0, (st_e - tau) / 0.38) - float(self.config.safety_penalty_weight) * ev_f.safety_pen
        return _build_outputs(records, ev_f, (raw - sc_mu) / sc_sd, mu_e_ev, rel_ev, disp_ev)

    def predict_with_ablations(self, records: Sequence[StericCandidateRecord], *, seed: int | None = None) -> PlannerPredictionBundle:
        """Emit aligned outputs across `dynamic`, `static_comp`, `zero_feedback`, `feedback_sign_shuffled`, `random_tiling`."""
        if not self._is_fitted:
            raise RuntimeError("StericASOPlanner must be fitted before calling predict_with_ablations.")
        oof_rel, oof_disp, oof_hr, oof_d2, oof_exp = self.oof_reference_statistics()
        return PlannerPredictionBundle(
            self.predict_regime(records, regime="dynamic", seed=seed),
            self.predict_regime(records, regime="static_comp", seed=seed),
            self.predict_regime(records, regime="zero_feedback", seed=seed),
            self.predict_regime(records, regime="feedback_sign_shuffled", seed=seed),
            self.predict_regime(records, regime="random_tiling", seed=seed),
            oof_rel, oof_disp, oof_hr, oof_d2, oof_exp,
        )

    def oof_reference_statistics(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(oof_raw_reliability, oof_epistemic_dispersion, oof_headroom_up, oof_d2_ctrl, oof_expected_rescue)`."""
        if not self._is_fitted:
            raise RuntimeError("StericASOPlanner must be fitted before calling oof_reference_statistics.")
        a0, a1, a2, a3, a4 = self._oof_refs
        return (a0.copy(), a1.copy(), a2.copy(), a3.copy(), a4.copy())
