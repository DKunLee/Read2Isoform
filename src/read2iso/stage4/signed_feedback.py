"""Strict `HepG2` `train`-only grouped cross-fit signed `K_iso` feedback + `q(P)` + `d2_ctrl` Wiener damping (`M17-T2`)."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize

from read2iso.stage1r.capture_v2 import strip_ensembl_version
from read2iso.stage3.feedback import compute_systema_pearson_delta_pert

REPRESSOR_BENCHMARK_RBPS: frozenset[str] = frozenset({"PTBP1", "SFPQ", "HNRNPK"})
FEEDBACK_SWAP_TOL: float = 1e-12
N_SIGNED_BASIS: int = 8
N_ADAPTER_FEATURES: int = 18
_FORBIDDEN_FIT_REGIMES: frozenset[str] = frozenset({"val", "test", "transport", "unseen_p", "zero_shot_c"})
_DIR_SHIFT_MIN: float = 0.05
_PERT_SUFFIX_RE = re.compile(
    r"(?:_|-)(?:kd|ko|oe|crispri|crispra|crispr|shrna|sirna|aso|pert|knockdown|knockout|overexpression)$", re.IGNORECASE
)
__all__ = [
    "FEEDBACK_SWAP_TOL", "N_ADAPTER_FEATURES", "N_SIGNED_BASIS", "REPRESSOR_BENCHMARK_RBPS",
    "CrossFitSignedFeedbackModel", "FeedbackAblationMetrics", "FeedbackSwapAuditReport", "SignedFeedbackConfig",
    "SignedFeedbackPredictionBundle", "SignedFeedbackRecord", "Stage3KisoGraph",
    "audit_feedback_swap_equivariance", "evaluate_feedback_ablations",
]


@dataclass(frozen=True)
class SignedFeedbackRecord:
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
    p_trt: np.ndarray | None = None
    p_zo1: np.ndarray | None = None
@dataclass(frozen=True)
class Stage3KisoGraph:
    gene_ids: tuple[str, ...]
    k_iso_matrix: np.ndarray
@dataclass(frozen=True)
class SignedFeedbackConfig:
    ref_context: str = "HepG2"
    n_cv_folds: int = 5
    tau_rbp: float = 5.0
    tau_gene: float = 5.0
    tau_kiso: float = 1.0
    l2_reg: float = 1.0
    d2_wiener_alpha_grid: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
    seed: int = 42
@dataclass(frozen=True)
class SignedFeedbackPredictionBundle:
    dynamic_probs: dict[tuple[str, str], np.ndarray]
    static_comp_probs: dict[tuple[str, str], np.ndarray]
    zero_feedback_probs: dict[tuple[str, str], np.ndarray]
    feedback_sign_shuffled_probs: dict[tuple[str, str], np.ndarray]
@dataclass(frozen=True)
class FeedbackAblationMetrics:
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
    n_records_audited: int
    max_dynamic_swap_err: float
    max_static_swap_err: float
    tolerance: float
    passed: bool


_KGroup = tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[str, ...], tuple[str, ...], tuple[str, ...], np.ndarray | None,
]
def _ssum(arr: np.ndarray) -> float: return float(np.sum(np.sort(np.asarray(arr, dtype=np.float64))))
def _ssum_2d(mat: np.ndarray) -> np.ndarray: return np.sum(np.sort(np.asarray(mat, dtype=np.float64), axis=1), axis=1, keepdims=True)
def _req_1d(vec: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(vec, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite non-empty 1-D, got {a.shape}.")
    return a
def _c2(mat: np.ndarray) -> np.ndarray:
    a = np.asarray(mat, dtype=np.float64)
    if a.shape[1] <= 1:
        return np.zeros_like(a, dtype=np.float64)
    c = a - _ssum_2d(a) / float(a.shape[1])
    return c - _ssum_2d(c) / float(a.shape[1])
def _softmax_2d(logits: np.ndarray) -> np.ndarray:
    exps = np.exp((a := np.asarray(logits, dtype=np.float64)) - np.max(a, axis=1, keepdims=True))
    return exps / np.maximum(1e-300, _ssum_2d(exps))
def _norm_simplex(vec: np.ndarray) -> np.ndarray:
    c = np.maximum(_req_1d(vec, "simplex"), 0.0)
    return np.full(c.shape, 1.0 / float(c.size), dtype=np.float64) if ((tot := _ssum(c)) <= 0.0 or not math.isfinite(tot)) else np.ascontiguousarray(c / tot)
def _norm_simplex_2d(mat: np.ndarray) -> np.ndarray:
    c = np.maximum(np.asarray(mat, dtype=np.float64), 0.0)
    tot = _ssum_2d(c)
    return np.where(tot > 0.0, c / np.where(tot > 0.0, tot, 1.0), 1.0 / float(c.shape[1]))
def _jsd_f64(p: np.ndarray, q: np.ndarray) -> float:
    pn, qn = _norm_simplex(p), _norm_simplex(q)
    if pn.shape != qn.shape:
        raise ValueError(f"JSD shape mismatch: {pn.shape} vs {qn.shape}.")
    m = 0.5 * (pn + qn)
    k1 = _ssum(pn[pn > 0.0] * (np.log(pn[pn > 0.0]) - np.log(m[pn > 0.0]))) if np.any(pn > 0.0) else 0.0
    k2 = _ssum(qn[qn > 0.0] * (np.log(qn[qn > 0.0]) - np.log(m[qn > 0.0]))) if np.any(qn > 0.0) else 0.0
    return max(0.0, 0.5 * (k1 + k2)) if math.isfinite(k1 + k2) else float("nan")
def _validate_kiso(graph: Stage3KisoGraph) -> tuple[np.ndarray, tuple[str, ...], dict[str, int], dict[str, int]]:
    gids, k_mat = tuple(g.strip() for g in graph.gene_ids), np.asarray(graph.k_iso_matrix, dtype=np.float64)
    n_g = len(gids)
    if k_mat.ndim != 2 or k_mat.shape != (n_g, n_g) or (n_g > 0 and (not np.all(np.isfinite(k_mat)) or bool(np.any(k_mat < 0.0)))):
        raise ValueError(f"k_iso_matrix must be finite non-negative ({n_g}, {n_g}), got {k_mat.shape}.")
    exact, counts, first = {}, defaultdict(int), {}
    for i, c in enumerate(gids):
        if not c or c in exact:
            raise ValueError(f"Invalid or duplicate gene_id {c!r} in Stage3KisoGraph.")
        exact[c], base = i, strip_ensembl_version(c)
        for cand in {c.upper(), base, base.upper()}:
            counts[cand], first[cand] = counts[cand] + 1, i
    return k_mat, gids, exact, {k: v for k, v in first.items() if counts[k] == 1}
def _resolve_id(ident: str, ex: Mapping[str, int], nm: Mapping[str, int], *, strip_pert: bool = False) -> int | None:
    if not (c := ident.strip()):
        return None
    cands = [c, c.upper(), base := strip_ensembl_version(c), base.upper()]
    if strip_pert:
        cands.extend(x for t in (_PERT_SUFFIX_RE.sub("", c).strip(), *(c.split(s, 1)[0].strip() for s in ("_", "-") if s in c)) if t for x in (t, t.upper()))
    return next((ex[x] if x in ex else nm[x] for x in cands if x in ex or x in nm), None)
def _group_records(records: Sequence[SignedFeedbackRecord], *, ref_context: str, require_targets: bool) -> dict[int, _KGroup]:
    by_k: dict[int, list[tuple[int, SignedFeedbackRecord, tuple[np.ndarray, ...], np.ndarray | None]]] = defaultdict(list)
    for i, rec in enumerate(records):
        iw, gm, d2 = float(rec.ident_weight), float(rec.gamma_m16), float(rec.d2_ctrl)
        if require_targets and rec.cell_context != ref_context:
            raise ValueError(f"0% K562 / ref_context invariant violated: got {rec.cell_context!r}, expected {ref_context!r}.")
        if require_targets and (rec.regime.strip().lower() in _FORBIDDEN_FIT_REGIMES or rec.p_trt is None or not math.isfinite(iw) or iw < 0.0):
            raise ValueError(f"Invalid fit record ({rec.sample_id!r}, {rec.gene_id!r}).")
        vecs = (_req_1d(rec.anchor_logits, "anchor_logits"), _req_1d(rec.delta_eta, "delta_eta"), _norm_simplex(rec.p_ctrl),
                _req_1d(rec.log_delta, "log_delta"), _req_1d(rec.log_synth, "log_synth"), _req_1d(rec.is_ptc_nmd, "is_ptc_nmd"),
                _req_1d(rec.domain_retention, "domain_retention"))
        if any(v.shape[0] != (k_len := int(vecs[0].shape[0])) for v in vecs[1:]) or not (math.isfinite(gm) and math.isfinite(d2) and d2 >= 0.0):
            raise ValueError(f"Invalid feature length/scalar on ({rec.sample_id!r}, {rec.gene_id!r}).")
        pt: np.ndarray | None = _norm_simplex(rec.p_trt) if (require_targets and rec.p_trt is not None) else None
        if require_targets and (pt is None or pt.shape[0] != k_len):
            raise ValueError(f"p_trt length mismatch on ({rec.sample_id!r}, {rec.gene_id!r}).")
        if not require_targets or iw > 0.0:
            by_k[k_len].append((i, rec, vecs, pt))
    if require_targets and not by_k:
        raise ValueError("train_records contains no records with positive ident_weight.")
    groups: dict[int, _KGroup] = {}
    for k_len, items in sorted(by_k.items()):
        anc, de, pc, ld, ls, ptc, dom = (np.stack([x[2][j] for x in items], axis=0) for j in range(7))
        pc = _norm_simplex_2d(pc)
        gm_v = np.asarray([float(x[1].gamma_m16) for x in items], dtype=np.float64)
        kd_v = np.asarray([float(x[1].kd_log2fc) if math.isfinite(float(x[1].kd_log2fc)) else -1.0 for x in items], dtype=np.float64)
        de_gm, anc_c = _c2(gm_v[:, None] * de), _c2(anc)
        basis = np.stack([de_gm, _c2(ptc), _c2(ld), _c2(ls), _c2(pc), anc_c, _c2(np.log(np.clip(pc, 1e-4, 1.0))), _c2(dom)], axis=2)
        base = anc_c + de_gm
        q_p = np.tanh(1.0 - np.clip(np.power(2.0, np.clip(kd_v, -20.0, 20.0)), 0.05, 2.0)) * (0.5 + 0.5 * _ssum_2d(np.clip(dom, 0.0, 1.0) * pc)[:, 0])
        groups[k_len] = (
            np.asarray([x[0] for x in items], dtype=np.int64), base, _softmax_2d(base), basis,
            np.asarray([max(0.0, float(x[1].ident_weight)) for x in items], dtype=np.float64), q_p,
            np.asarray([max(0.0, float(x[1].d2_ctrl)) for x in items], dtype=np.float64),
            np.asarray([1.0 if x[1].is_nmd_exosome else 0.0 for x in items], dtype=np.float64),
            tuple(x[1].rbp_symbol.strip().upper() for x in items), tuple(x[1].perturbation_id for x in items),
            tuple(x[1].gene_id for x in items), np.stack([x[3] for x in items if x[3] is not None], axis=0) if require_targets else None)
    return groups
def _slice_group(g: _KGroup, sel: np.ndarray) -> _KGroup:
    idx = np.flatnonzero(sel) if sel.dtype == bool else sel
    return (g[0][idx], g[1][idx], g[2][idx], g[3][idx], g[4][idx], g[5][idx], g[6][idx], g[7][idx],
            tuple(g[8][i] for i in idx), tuple(g[9][i] for i in idx), tuple(g[10][i] for i in idx), g[11][idx] if g[11] is not None else None)
def _subset_groups(groups: Mapping[int, _KGroup], pert_set: frozenset[str]) -> dict[int, _KGroup]:
    return {k: _slice_group(g, m) for k, g in groups.items() if np.any(m := np.fromiter((p in pert_set for p in g[9]), dtype=bool, count=len(g[9])))}
def _compute_signed_profiles(
    groups: Mapping[int, _KGroup], *, tau_rbp: float, tau_gene: float, allowed_perts: frozenset[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    rn, rd = defaultdict(lambda: np.zeros(N_SIGNED_BASIS, dtype=np.float64)), defaultdict(lambda: np.zeros(N_SIGNED_BASIS, dtype=np.float64))
    gn, gd = defaultdict(lambda: np.zeros(N_SIGNED_BASIS, dtype=np.float64)), defaultdict(lambda: np.zeros(N_SIGNED_BASIS, dtype=np.float64))
    for sg in (_subset_groups(groups, allowed_perts) if allowed_perts is not None else groups).values():
        assert sg[11] is not None
        q, p = np.clip(sg[2], 1e-15, 1.0), np.clip(sg[11], 1e-15, 1.0)
        q, p = q / _ssum_2d(q), p / _ssum_2d(p)
        lr = np.log(q / (0.5 * (p + q)))
        g_neg = -0.5 * q * (lr - _ssum_2d(q * lr))
        num, den = sg[4][:, None] * np.einsum("nk,nkf->nf", g_neg, sg[3]), sg[4][:, None] * np.einsum("nkf,nk->nf", sg[3] * sg[3], 0.25 * q)
        for i, (rk, gk) in enumerate(zip(sg[8], sg[10], strict=True)):
            rn[rk], rd[rk], gn[gk], gd[gk] = rn[rk] + num[i], rd[rk] + den[i], gn[gk] + num[i], gd[gk] + den[i]
    return {k: rn[k] / (rd[k] + tau_rbp) for k in sorted(rn)}, {k: gn[k] / (gd[k] + tau_gene) for k in sorted(gn)}
def _lookup_kiso_nbrs(
    nodes: Sequence[int | None], prof: Mapping[str, np.ndarray], k_mat: np.ndarray,
    ex: Mapping[str, int], nm: Mapping[str, int], *, tau_kiso: float, strip_pert: bool,
) -> dict[int, np.ndarray]:
    if not (uniq := sorted({u for u in nodes if u is not None})) or k_mat.shape[0] == 0 or not prof:
        return {}
    if not (cmap := {idx: v for k, v in prof.items() if (idx := _resolve_id(k, ex, nm, strip_pert=strip_pert)) is not None}):
        return {}
    cols = np.asarray(sorted(cmap), dtype=np.int64)
    k_sub = k_mat[np.ix_(np.asarray(uniq, dtype=np.int64), cols)].copy()
    for ui, u in enumerate(uniq):
        if u in cmap:
            k_sub[ui, cols == u] = 0.0
    nbrs = (k_sub @ np.stack([cmap[int(c)] for c in cols], axis=0)) / (tau_kiso + np.sum(k_sub, axis=1, keepdims=True))
    return {u: nbrs[ui] for ui, u in enumerate(uniq)}
def _lookup_group_profiles(
    g: _KGroup, rp: Mapping[str, np.ndarray], gp: Mapping[str, np.ndarray], k_mat: np.ndarray,
    ex: Mapping[str, int], nm: Mapping[str, int], tau_kiso: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rc, gc, r_nodes, g_nodes = {}, {}, [], []
    for rk, pk, gk in zip(g[8], g[9], g[10], strict=True):
        if (rk, pk) not in rc:
            ri = _resolve_id(rk, ex, nm, strip_pert=True)
            rc[(rk, pk)] = _resolve_id(pk, ex, nm, strip_pert=True) if ri is None else ri
        if gk not in gc:
            gc[gk] = _resolve_id(gk, ex, nm, strip_pert=False)
        r_nodes.append(rc[(rk, pk)])
        g_nodes.append(gc[gk])
    rn = _lookup_kiso_nbrs(r_nodes, rp, k_mat, ex, nm, tau_kiso=tau_kiso, strip_pert=True)
    gn = _lookup_kiso_nbrs(g_nodes, gp, k_mat, ex, nm, tau_kiso=tau_kiso, strip_pert=False)
    z = np.zeros(N_SIGNED_BASIS, dtype=np.float64)
    return (np.stack([rp.get(rk, z) for rk in g[8]], axis=0), np.stack([rn[u] if (u is not None and u in rn) else z for u in r_nodes], axis=0),
            np.stack([gp.get(gk, z) for gk in g[10]], axis=0), np.stack([gn[u] if (u is not None and u in gn) else z for u in g_nodes], axis=0))
def _assemble_feats(g: _KGroup, r_own: np.ndarray, r_nbr: np.ndarray, g_own: np.ndarray, g_nbr: np.ndarray, *, static_comp: bool) -> np.ndarray:
    q_p = np.zeros_like(g[5]) if static_comp else g[5]
    gt, qp, nmd, b = (0.5 + 0.5 * q_p)[:, None], q_p[:, None], g[7][:, None], g[3]
    krp, gop, gnp, rop = (np.einsum("nkf,nf->nk", b, x) for x in (r_nbr, g_own, g_nbr, r_own))
    return np.stack([b[:, :, 0], b[:, :, 0] * qp, b[:, :, 1], b[:, :, 1] * nmd, b[:, :, 1] * qp, b[:, :, 2], b[:, :, 3], b[:, :, 4], b[:, :, 5], b[:, :, 6],
                     krp * gt, krp * qp, gop * gt, gnp * gt, b[:, :, 7], b[:, :, 7] * qp, rop * gt, rop * qp], axis=2)
def _balanced_signs(keys: Sequence[str], dim: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    if not (u := sorted(set(keys))):
        return {}
    c = np.array([-1.0] * ((len(u) + 1) // 2) + [1.0] * (len(u) // 2), dtype=np.float64)
    return {k: m[i] for i, k in enumerate(u)} if (m := np.stack([rng.permutation(c) for _ in range(dim)], axis=1)).size else {}
class CrossFitSignedFeedbackModel:
    """Strict `HepG2` `train`-only grouped cross-fit signed `K_iso` + `q(P)` + `d2_ctrl` Wiener feedback model."""
    def __init__(self, config: SignedFeedbackConfig | None = None) -> None:
        cfg = config or SignedFeedbackConfig()
        if (not cfg.ref_context.strip() or cfg.ref_context.strip().upper() == "K562" or cfg.n_cv_folds < 2 or not cfg.d2_wiener_alpha_grid
                or any(v <= 0.0 or not math.isfinite(v) for v in (cfg.tau_rbp, cfg.tau_gene, cfg.tau_kiso, cfg.l2_reg))
                or any(v < 0.0 or not math.isfinite(v) for v in cfg.d2_wiener_alpha_grid)):
            raise ValueError("Invalid SignedFeedbackConfig hyperparameter (K562 ref_context is forbidden).")
        self.config, self._is_fitted, self._k562_rows, self._fit_contexts = cfg, False, 0, frozenset()
        self._alpha, self._w = float(cfg.d2_wiener_alpha_grid[0]), np.zeros((N_ADAPTER_FEATURES,), dtype=np.float64)
        self._rbp_prof, self._gene_prof = {}, {}
    @property
    def is_fitted(self) -> bool: return self._is_fitted
    @property
    def fit_contexts_seen(self) -> frozenset[str]: return self._fit_contexts
    @property
    def k562_treated_rows_in_fit(self) -> int: return self._k562_rows
    @property
    def selected_d2_wiener_alpha(self) -> float: return self._alpha
    @property
    def adapter_weights(self) -> np.ndarray: return np.array(self._w, dtype=np.float64, copy=True)
    def _oof_base_feats(self, groups: Mapping[int, _KGroup], k_mat: np.ndarray, ex: Mapping[str, int], nm: Mapping[str, int]) -> dict[int, np.ndarray]:
        perts = sorted({p for g in groups.values() for p in g[9]})
        if (n_f := min(self.config.n_cv_folds, len(perts))) < 2:
            return {k: _assemble_feats(g, *(np.zeros((len(g[8]), N_SIGNED_BASIS), dtype=np.float64),) * 4, static_comp=False) for k, g in groups.items()}
        fmap = {p: i % n_f for i, p in enumerate(perts)}
        fprofs = {cf: _compute_signed_profiles(groups, tau_rbp=self.config.tau_rbp, tau_gene=self.config.tau_gene,
                                               allowed_perts=frozenset(p for p, fid in fmap.items() if fid != cf)) for cf in range(n_f)}
        out: dict[int, np.ndarray] = {}
        for k_len, g in groups.items():
            ro, rn, go, gn = (np.zeros((len(g[8]), N_SIGNED_BASIS), dtype=np.float64) for _ in range(4))
            f_arr = np.fromiter((fmap[p] for p in g[9]), dtype=np.int64, count=len(g[8]))
            for cf in np.unique(f_arr):
                idx, (rp, gp) = np.flatnonzero(f_arr == cf), fprofs[int(cf)]
                ro[idx], rn[idx], go[idx], gn[idx] = _lookup_group_profiles(_slice_group(g, idx), rp, gp, k_mat, ex, nm, self.config.tau_kiso)
            out[k_len] = _assemble_feats(g, ro, rn, go, gn, static_comp=False)
        return out
    def _fit_weights(self, groups: Mapping[int, _KGroup], base_feats: Mapping[int, np.ndarray], alpha: float) -> np.ndarray:
        mean_ws = max(sum(float(np.sum(g[4])) for g in groups.values()) / max(sum(g[4].shape[0] for g in groups.values()), 1), 1e-12)
        l2, packed = float(self.config.l2_reg), []
        for k_len, g in groups.items():
            assert g[11] is not None
            p = np.clip(g[11], 1e-15, 1.0)
            packed.append((g[1], base_feats[k_len] * (1.0 / (1.0 + alpha * g[6]))[:, None, None], g[4] / mean_ws, p / np.sum(p, axis=1, keepdims=True)))
        def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            loss, grad = 0.5 * l2 * float(np.dot(w, w)), l2 * w.copy()
            for base, feat, wn, p in packed:
                logits = base + np.tensordot(feat, w, axes=([2], [0]))
                exps = np.exp(logits - np.max(logits, axis=1, keepdims=True))
                q = np.clip(exps / np.maximum(1e-300, np.sum(exps, axis=1, keepdims=True)), 1e-15, 1.0)
                q = q / np.sum(q, axis=1, keepdims=True)
                m, lr = 0.5 * (p + q), np.log(q / (0.5 * (p + q)))
                loss += float(np.sum(wn * np.maximum(0.0, 0.5 * np.sum(p * np.log(p / m) + q * lr, axis=1))))
                grad += np.einsum("nk,nkf->f", wn[:, None] * (0.5 * q * (lr - np.sum(q * lr, axis=1, keepdims=True))), feat)
            return loss, grad
        return np.asarray(minimize(_loss_and_grad, np.zeros((N_ADAPTER_FEATURES,), dtype=np.float64), jac=True, method="L-BFGS-B", options={"maxiter": 100}).x)
    def _select_d2_alpha(self, groups: Mapping[int, _KGroup], k_mat: np.ndarray, ex: Mapping[str, int], nm: Mapping[str, int]) -> float:
        perts = sorted({p for g in groups.values() for p in g[9]})
        n_out, best_a = min(self.config.n_cv_folds, len(perts)), float(self.config.d2_wiener_alpha_grid[0])
        if len(self.config.d2_wiener_alpha_grid) <= 1 or n_out < 2:
            return best_a
        if max((float(np.max(g[6])) for g in groups.values()), default=0.0) <= 1e-12:
            return min(pos) if (pos := [float(a) for a in self.config.d2_wiener_alpha_grid if float(a) > 0.0]) else best_a
        of, folds, best_cv = {p: i % n_out for i, p in enumerate(perts)}, [], float("inf")
        for f in range(n_out):
            tr_g = _subset_groups(groups, frozenset(p for p, fid in of.items() if fid != f))
            va_g = _subset_groups(groups, frozenset(p for p, fid in of.items() if fid == f))
            if not tr_g or not va_g:
                continue
            rp, gp = _compute_signed_profiles(tr_g, tau_rbp=self.config.tau_rbp, tau_gene=self.config.tau_gene)
            va_f = {k: _assemble_feats(g, *_lookup_group_profiles(g, rp, gp, k_mat, ex, nm, self.config.tau_kiso), static_comp=False) for k, g in va_g.items()}
            folds.append((tr_g, va_g, self._oof_base_feats(tr_g, k_mat, ex, nm), va_f))
        for cand in self.config.d2_wiener_alpha_grid:
            af, nj, dw = float(cand), 0.0, 0.0
            for tr_g, va_g, tr_f, va_f in folds:
                wf = self._fit_weights(tr_g, tr_f, af)
                for k_len, g in va_g.items():
                    assert g[11] is not None
                    q = np.clip(_softmax_2d(g[1] + (1.0 / (1.0 + af * g[6]))[:, None] * np.tensordot(va_f[k_len], wf, axes=([2], [0]))), 1e-15, 1.0)
                    q, p = q / np.sum(q, axis=1, keepdims=True), (p0 := np.clip(g[11], 1e-15, 1.0)) / np.sum(p0, axis=1, keepdims=True)
                    m = 0.5 * (p + q)
                    nj, dw = nj + float(np.sum(g[4] * np.maximum(0.0, 0.5 * np.sum(p * np.log(p / m) + q * np.log(q / m), axis=1)))), dw + float(np.sum(g[4]))
            if (cv := nj / max(dw, 1e-12)) < best_cv - 1e-12:
                best_cv, best_a = cv, af
        return best_a
    def fit(self, train_records: Sequence[SignedFeedbackRecord], kiso_graph: Stage3KisoGraph) -> CrossFitSignedFeedbackModel:
        if not train_records or self.config.ref_context.strip().upper() == "K562":
            raise ValueError("train_records must be non-empty and ref_context cannot be K562.")
        if (k562_rows := sum(1 for r in train_records if r.cell_context.strip().upper() == "K562")) > 0:
            raise ValueError(f"0% K562 treated fit invariant violated: received {k562_rows} K562 rows.")
        k_mat, _, ex, nm = _validate_kiso(kiso_graph)
        groups = _group_records(train_records, ref_context=self.config.ref_context, require_targets=True)
        self._alpha = self._select_d2_alpha(groups, k_mat, ex, nm)
        self._w = self._fit_weights(groups, self._oof_base_feats(groups, k_mat, ex, nm), self._alpha)
        self._rbp_prof, self._gene_prof = _compute_signed_profiles(groups, tau_rbp=self.config.tau_rbp, tau_gene=self.config.tau_gene)
        self._fit_contexts, self._k562_rows, self._is_fitted = frozenset(r.cell_context for r in train_records), k562_rows, True
        return self
    def predict(
        self, records: Sequence[SignedFeedbackRecord], kiso_graph: Stage3KisoGraph, *, shuffle_seed: int = 1337,
    ) -> SignedFeedbackPredictionBundle:
        if not self._is_fitted:
            raise RuntimeError("CrossFitSignedFeedbackModel must be fitted before calling predict.")
        k_mat, _, ex, nm = _validate_kiso(kiso_graph)
        if not records:
            return SignedFeedbackPredictionBundle({}, {}, {}, {})
        groups, rng = _group_records(records, ref_context=self.config.ref_context, require_targets=False), np.random.default_rng(shuffle_seed)
        rs = _balanced_signs([r.rbp_symbol.strip().upper() for r in records], N_SIGNED_BASIS, rng)
        gs, dyn, stat, zfb, shuf = _balanced_signs([r.gene_id for r in records], N_SIGNED_BASIS, rng), {}, {}, {}, {}
        for g in groups.values():
            ro, rn, go, gn = _lookup_group_profiles(g, self._rbp_prof, self._gene_prof, k_mat, ex, nm, self.config.tau_kiso)
            sh = (1.0 / (1.0 + self._alpha * g[6]))[:, None, None]
            f_dyn, f_stat = _assemble_feats(g, ro, rn, go, gn, static_comp=False) * sh, _assemble_feats(g, ro, rn, go, gn, static_comp=True) * sh
            sr, sg = np.stack([rs[rk] for rk in g[8]], axis=0), np.stack([gs[gk] for gk in g[10]], axis=0)
            f_shuf = _assemble_feats(g, ro * sr, rn * sr, go * sg, gn * sg, static_comp=False) * sh
            p_dyn, p_stat, p_shuf = (_softmax_2d(g[1] + np.tensordot(f, self._w, axes=([2], [0]))) for f in (f_dyn, f_stat, f_shuf))
            for ri, oi in enumerate(g[0]):
                key = (records[int(oi)].sample_id, records[int(oi)].gene_id)
                zfb[key], dyn[key], stat[key], shuf[key] = (np.ascontiguousarray(arr[ri], dtype=np.float64) for arr in (g[2], p_dyn, p_stat, p_shuf))
        return SignedFeedbackPredictionBundle(dyn, stat, zfb, shuf)
def _gene_bootstrap_cis(
    records: Sequence[SignedFeedbackRecord], w_arr: np.ndarray, jmat: np.ndarray, gains: tuple[float, float, float], n_boot: int, seed: int,
) -> tuple[int, tuple[float, float], tuple[float, float], tuple[float, float]]:
    gw, gj = defaultdict(float), defaultdict(lambda: np.zeros((4,), dtype=np.float64))
    for i, rec in enumerate(records):
        gw[rec.gene_id], gj[rec.gene_id] = gw[rec.gene_id] + float(w_arr[i]), gj[rec.gene_id] + float(w_arr[i]) * jmat[:, i]
    genes = sorted(gw)
    if (n_g := len(genes)) <= 1 or n_boot <= 0:
        return n_g, (gains[0], gains[0]), (gains[1], gains[1]), (gains[2], gains[2])
    bi = np.random.default_rng(seed).integers(0, n_g, size=(n_boot, n_g))
    bw = np.sum(np.asarray([gw[g] for g in genes], dtype=np.float64)[bi], axis=1)
    boot = np.sum(np.stack([gj[g] for g in genes], axis=0)[bi], axis=1) / np.where(bw > 0.0, bw, 1.0)[:, None]
    cz, cs, cf = (tuple(float(x) for x in np.quantile(boot[:, k] - boot[:, 0], [0.025, 0.975])) for k in (2, 1, 3))
    return n_g, (cz[0], cz[1]), (cs[0], cs[1]), (cf[0], cf[1])
def _sub_jsd(idxs: Sequence[int], w_arr: np.ndarray, row: Sequence[float]) -> float | None:
    if not idxs:
        return None
    sw, sj = np.asarray([w_arr[i] for i in idxs], dtype=np.float64), np.asarray([row[i] for i in idxs], dtype=np.float64)
    return float(np.sum(sw * sj) / s) if (s := float(np.sum(sw))) > 0.0 else float(np.mean(sj))
def _sub_dir_acc(
    records: Sequence[SignedFeedbackRecord], idxs: Sequence[int],
    obs_m: Mapping[tuple[str, str], np.ndarray], ctrl_m: Mapping[tuple[str, str], np.ndarray], dyn_m: Mapping[tuple[str, str], np.ndarray],
) -> float | None:
    pairs = [(float(td), float(pd)) for i in idxs for k in ((records[i].sample_id, records[i].gene_id),)
             for td, pd in zip(obs_m[k] - ctrl_m[k], dyn_m[k] - ctrl_m[k], strict=True) if abs(float(td)) > 1e-12]
    chosen = [1.0 if td * pd > 0.0 else 0.0 for td, pd in pairs if abs(td) >= _DIR_SHIFT_MIN] or [1.0 if td * pd > 0.0 else 0.0 for td, pd in pairs]
    return float(np.mean(chosen)) if chosen else None
def evaluate_feedback_ablations(
    records: Sequence[SignedFeedbackRecord], bundle: SignedFeedbackPredictionBundle, *,
    split_name: str, n_bootstrap: int = 1000, seed: int = 1337,
) -> FeedbackAblationMetrics:
    if not records:
        raise ValueError(f"evaluate_feedback_ablations received empty records for split {split_name!r}.")
    rmaps = (bundle.dynamic_probs, bundle.static_comp_probs, bundle.zero_feedback_probs, bundle.feedback_sign_shuffled_probs)
    jrows: list[list[float]] = [[], [], [], [], []]
    pmaps: list[dict[tuple[str, str], np.ndarray]] = [{}, {}, {}, {}]
    obs_m, ctrl_m, pert_m, weights = {}, {}, {}, []
    for rec in records:
        key = (rec.sample_id, rec.gene_id)
        if rec.p_trt is None or any(key not in m for m in rmaps):
            raise ValueError(f"Missing p_trt or prediction for key {key!r} in evaluation.")
        po, pc, pm = _norm_simplex(rec.p_trt), _norm_simplex(rec.p_ctrl), _norm_simplex(rec.p_ms)
        obs_m[key], ctrl_m[key], pert_m[key] = po, pc, rec.perturbation_id
        weights.append(wv if math.isfinite(wv := float(rec.ident_weight)) and wv > 0.0 else 0.0)
        for rk, rm in enumerate(rmaps):
            pmaps[rk][key] = (pr := _norm_simplex(rm[key]))
            jrows[rk].append(_jsd_f64(po, pr))
        jrows[4].append(_jsd_f64(po, pm))
    w_arr = np.asarray(weights, dtype=np.float64)
    w_arr, tot_w = (np.ones_like(w_arr), float(len(weights))) if (tot_w := float(np.sum(w_arr))) <= 0.0 else (w_arr, tot_w)
    jmat = np.asarray(jrows, dtype=np.float64)
    dj, sj, zj, fj, mj = (float(np.sum(w_arr * jmat[k]) / tot_w) for k in range(5))
    sv = [float(compute_systema_pearson_delta_pert(pm, obs_m, ctrl_m, perturbation_by_key=pert_m)) for pm in pmaps]
    gains = (zj - dj, sj - dj, fj - dj)
    n_g, cz, cs, cf = _gene_bootstrap_cis(records, w_arr, jmat[:4], gains, n_bootstrap, seed)
    rep_i = [i for i, r in enumerate(records) if r.rbp_symbol.strip().upper() in REPRESSOR_BENCHMARK_RBPS]
    nmd_i = [i for i, r in enumerate(records) if r.is_nmd_exosome]
    return FeedbackAblationMetrics(
        split_name, len(records), n_g, dj, sj, zj, fj, mj, (1.0 - dj / mj) if mj > 1e-12 else 0.0,
        sv[0], sv[1], sv[2], sv[3], gains[0], cz[0], cz[1], gains[1], cs[0], cs[1], gains[2], cf[0], cf[1],
        sv[0] - sv[3], _sub_jsd(rep_i, w_arr, jrows[0]), _sub_jsd(rep_i, w_arr, jrows[2]),
        _sub_dir_acc(records, rep_i, obs_m, ctrl_m, pmaps[0]), _sub_jsd(nmd_i, w_arr, jrows[0]), _sub_dir_acc(records, nmd_i, obs_m, ctrl_m, pmaps[0]))
def audit_feedback_swap_equivariance(
    model: CrossFitSignedFeedbackModel, records: Sequence[SignedFeedbackRecord], kiso_graph: Stage3KisoGraph, *,
    tol: float = FEEDBACK_SWAP_TOL, seed: int = 1337,
) -> FeedbackSwapAuditReport:
    if not model.is_fitted:
        raise RuntimeError("CrossFitSignedFeedbackModel must be fitted before auditing swap equivariance.")
    if not records or not math.isfinite(tol_f := float(tol)) or tol_f <= 0.0:
        raise ValueError("records must be non-empty and tol must be finite and > 0.")
    orig, rng, max_dyn, max_stat = model.predict(records, kiso_graph, shuffle_seed=seed), np.random.default_rng(seed), 0.0, 0.0
    af = ("anchor_logits", "delta_eta", "p_ctrl", "p_m16_amp", "p_ms", "log_delta", "log_synth", "is_ptc_nmd", "domain_retention")
    for rec in records:
        key = (rec.sample_id, rec.gene_id)
        od, os_, k = orig.dynamic_probs[key], orig.static_comp_probs[key], int(orig.dynamic_probs[key].shape[0])
        sw01, rp = (np.array([1, 0, *range(2, k)], dtype=np.int64), rng.permutation(k)) if k >= 2 else (np.arange(k), np.arange(k))
        for perm in ([sw01, rp[::-1] if np.array_equal(rp, np.arange(k)) else rp] if k >= 2 else [np.arange(k)]):
            upd = {f: np.asarray(getattr(rec, f), dtype=np.float64)[perm] for f in af + tuple(f for f in ("p_trt", "p_zo1") if getattr(rec, f) is not None)}
            sw = model.predict([replace(rec, **upd)], kiso_graph, shuffle_seed=seed)
            max_dyn = max(max_dyn, float(np.max(np.abs(sw.dynamic_probs[key] - od[perm]))))
            max_stat = max(max_stat, float(np.max(np.abs(sw.static_comp_probs[key] - os_[perm]))))
    return FeedbackSwapAuditReport(len(records), max_dyn, max_stat, tol_f, (max_dyn < tol_f) and (max_stat < tol_f))
