#!/usr/bin/env python3
"""M17 Stage 4-B Fit & Single-Touch Gate G-S4 Evaluation CLI (`--val-only` preflight & single-touch `test`)."""

from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import gzip
import importlib
import importlib.util
import io
import json
import math
import re
import struct
import subprocess
import sys
import tomllib
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT / "src"), str(Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import m14_prepare_features as m14  # noqa: E402
import m15_build_stage3_bundle as m15  # noqa: E402
import m16_fit_and_eval_gs4a as m16  # noqa: E402
import m146_build_aligned_corpus as m146c  # noqa: E402
import m146_train_stage2d as m146t  # noqa: E402

from read2iso import benchmark  # noqa: E402
from read2iso.forecast.fiveday import audit_and_load_gse245323_rsem  # noqa: E402
from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage2.encode_perturb import normalize_rbp_symbol  # noqa: E402
from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt  # noqa: E402
from read2iso.stage4 import amplitude as amp  # noqa: E402
from read2iso.stage4 import closed_loop_ode as ode  # noqa: E402
from read2iso.stage4 import eval_gs4 as gs4  # noqa: E402
from read2iso.stage4 import kinetics_data as kd  # noqa: E402
from read2iso.stage4 import population_decoder as pop  # noqa: E402
from read2iso.stage4 import signed_feedback as sfb  # noqa: E402

DEFAULT_CONFIG_PATH, NMD_HOLDOUT_RBPS = Path("configs/m17_stage4b.toml"), frozenset({"UPF2", "EXOSC5"})
_RE_TID, _RE_GID = re.compile(r'transcript_id "([^"]+)"'), re.compile(r'gene_id "([^"]+)"')
_RE_GNAME, _RE_TTYPE = re.compile(r'gene_name "([^"]+)"'), re.compile(r'transcript_type "([^"]+)"')
_REQ_PATH_KEYS = (
    "m146_config_path", "refined_cellgemma_cache_path", "flashzoi_cache_path", "stage3_bundle_path", "kinetics_bundle_json", "primary_checkpoint_path",
    "corpus_dir", "gencode_gtf_gz", "m2_shortlist_tsv", "xu2026_v47_zip", "gse245323_raw_tar", "schubert_compact_dir",
    "longcell_jurkat_ctrl_tsv", "longcell_jurkat_stim_tsv")
_PQ_DTYPE = {1: "<i4", 2: "<i8", 4: "<f4", 5: "<f8"}
_GSE245324_TOKS = ("gse245324", "srr26381923", "srr26381924", "srr26381925", "srr26381926", "srr26381927", "srr26381928")
def _resolve_path(raw: str | Path, data_root: Path | None) -> Path:
    p = Path(raw)
    return p if p.is_absolute() else (c if (c := _REPO_ROOT / p).exists() or data_root is None else (data_root / p if (data_root / p).exists() else c))
def _zstd_decomp(data: bytes, usz: int) -> bytes:
    cands = (Path(sys.prefix) / "lib/libzstd.dylib", Path(sys.prefix) / "lib/libzstd.so", Path("/opt/homebrew/Caskroom/miniforge/base/lib/libzstd.dylib"))
    if lp := next((str(p) for p in cands if p.is_file()), ctypes.util.find_library("zstd")):
        fn, dst = ctypes.CDLL(lp).ZSTD_decompress, ctypes.create_string_buffer(usz)
        fn.argtypes, fn.restype = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t
        if int(fn(dst, usz, data, len(data))) == usz:
            return dst.raw
    return subprocess.run(["zstd", "-dc"], input=data, capture_output=True, check=True, timeout=120).stdout
def _rv(buf: bytes, pos: int) -> tuple[int, int]:
    res = sh = 0
    while True:
        if pos >= len(buf):
            raise ValueError("Truncated Parquet varint.")
        b, pos = buf[pos], pos + 1
        res |= (b & 0x7F) << sh
        if not (b & 0x80):
            return res, pos
        sh += 7
def _ts(buf: bytes, pos: int) -> tuple[dict[int, Any], int]:
    f, fid = {}, 0
    while pos < len(buf) and (b := buf[pos]) != 0:
        pos, t, d = pos + 1, b & 0x0F, (b >> 4) & 0x0F
        zz, pos = (0, pos) if d else _rv(buf, pos)
        fid = (fid + d) if d else ((zz >> 1) ^ -(zz & 1))
        f[fid], pos = _tv(buf, pos, t)
    return f, pos + (1 if pos < len(buf) else 0)
def _tv(buf: bytes, pos: int, t: int) -> tuple[Any, int]:
    if t in (1, 2, 3, 7):
        sz = 1 if t == 3 else 8
        return (t == 1, pos) if t < 3 else (struct.unpack("<b" if t == 3 else "<d", buf[pos : pos + sz])[0], pos + sz)
    if t in (4, 5, 6, 8):
        v, pos = _rv(buf, pos)
        return (buf[pos : pos + v], pos + v) if t == 8 else ((v >> 1) ^ -(v & 1), pos)
    if t in (9, 10):
        et, sz, pos = buf[pos] & 0x0F, (buf[pos] >> 4) & 0x0F, pos + 1
        sz, pos = _rv(buf, pos) if sz == 15 else (sz, pos)
        out: list[Any] = []
        for _ in range(sz):
            v, pos = _tv(buf, pos, et)
            out.append(v)
        return out, pos
    if t == 11:
        sz, pos = _rv(buf, pos)
        kv, pos, om = (buf[pos], pos + 1, {}) if sz else (0, pos, {})
        for _ in range(sz):
            k, pos = _tv(buf, pos, (kv >> 4) & 0x0F)
            om[k], pos = _tv(buf, pos, kv & 0x0F)
        return om, pos
    return _ts(buf, pos)
def _rle(buf: bytes, bw: int, count: int) -> list[int]:
    if bw == 0:
        return [0] * count
    out, pos, mask = [], 0, (1 << bw) - 1
    while len(out) < count and pos < len(buf):
        hdr, pos = _rv(buf, pos)
        if pos + (nb := (((hdr >> 1) * 8 * bw + 7) // 8) if (hdr & 1) else ((bw + 7) // 8)) > len(buf):
            raise ValueError("Truncated Parquet RLE/bit-packed payload.")
        vi, pos = int.from_bytes(buf[pos : pos + nb], "little"), pos + nb
        out.extend(((vi >> (i * bw)) & mask for i in range(min((hdr >> 1) * 8, count - len(out)))) if (hdr & 1) else ([vi] * min(hdr >> 1, count - len(out))))
    if len(out) != count:
        raise ValueError(f"Truncated Parquet RLE stream: decoded {len(out)}/{count}.")
    return out
def _pq_plain(pg: bytes, q: int, ctype: int, count: int) -> list[Any]:
    if ctype == 6:
        out: list[str] = []
        for _ in range(count):
            if q + 4 > len(pg) or q + 4 + (ln := struct.unpack("<I", pg[q : q + 4])[0]) > len(pg):
                raise ValueError("Truncated Parquet BYTE_ARRAY value.")
            out.append(pg[q + 4 : q + 4 + ln].decode("utf-8"))
            q += 4 + ln
        return out
    if ctype not in _PQ_DTYPE:
        raise ValueError(f"Unsupported Parquet physical type: {ctype}")
    if q + (nb := count * (dt := np.dtype(_PQ_DTYPE[ctype])).itemsize) > len(pg):
        raise ValueError(f"Truncated Parquet PLAIN numeric payload (need {nb} bytes).")
    return np.frombuffer(pg[q : q + nb], dtype=dt, count=count).tolist()
def _decode_pq_data_page(pg: bytes, ph: Mapping[int, Any], ctype: int, is_opt: bool, dic: list[Any] | None) -> list[Any]:
    nv, enc = int(ph[5][1]), int(ph[5][2])
    if is_opt:
        if len(pg) < 4 or 4 + (dl := struct.unpack("<I", pg[:4])[0]) > len(pg):
            raise ValueError("Truncated Parquet definition-level buffer.")
        dls, q = _rle(pg[4 : 4 + dl], 1, nv), 4 + dl
        nn = sum(dls)
    else:
        dls, q, nn = None, 0, nv
    if enc in (2, 8):
        if dic is None or q >= len(pg):
            raise ValueError("Missing Parquet dictionary or bit-width byte.")
        nnv = [dic[i] for i in _rle(pg[q + 1 :], pg[q], nn)]
    elif enc == 0:
        nnv = _pq_plain(pg, q, ctype, nn)
    else:
        raise ValueError(f"Unsupported Parquet page encoding: {enc}")
    if dls is None:
        return nnv
    null_v, it = (math.nan if ctype in _PQ_DTYPE else None), iter(nnv)
    return [next(it) if d == 1 else null_v for d in dls]
def _decode_pq_chunk(raw: bytes, cm: Mapping[int, Any], is_opt: bool) -> list[Any]:
    ctype, codec, n_vals, pos = int(cm[1]), int(cm[4]), int(cm[5]), int(cm[11] if cm.get(11) is not None else cm[9])
    if codec not in (0, 6):
        raise ValueError(f"Unsupported Parquet compression codec: {codec}")
    end, dic, vals = pos + int(cm[7]), None, []
    while len(vals) < n_vals and pos < end:
        ph, pos = _ts(raw, pos)
        pt, us, cs = int(ph[1]), int(ph[2]), int(ph[3])
        if pt not in (0, 2) or pos + cs > end:
            raise ValueError(f"Unsupported Parquet page type {pt} or truncated page.")
        pg, pos = (_zstd_decomp(raw[pos : pos + cs], us) if codec == 6 else raw[pos : pos + cs]), pos + cs
        if len(pg) != us:
            raise ValueError(f"Decompressed Parquet page size mismatch: {len(pg)} != {us}.")
        if pt == 2:
            dic = _pq_plain(pg, 0, ctype, int(ph[7][1]))
        else:
            vals.extend(_decode_pq_data_page(pg, ph, ctype, is_opt, dic))
    if len(vals) != n_vals:
        raise ValueError(f"Parquet column truncated: decoded {len(vals)}/{n_vals} values.")
    return vals
def _read_parquet_table(raw: bytes) -> dict[str, list[Any]]:
    if importlib.util.find_spec("pyarrow") is not None:
        return {k: list(v) for k, v in importlib.import_module("pyarrow.parquet").read_table(io.BytesIO(raw)).to_pydict().items()}
    meta, _ = _ts(raw[-8 - struct.unpack("<I", raw[-8:-4])[0] : -8], 0)
    opt_by_col: dict[str, bool] = {}
    for se in (s for s in meta[2][1:] if s.get(5) is None):
        if (rt := se.get(3, 1)) == 2:
            raise ValueError(f"Unsupported REPEATED Parquet column: {se[4]!r}")
        opt_by_col[se[4].decode("utf-8")] = rt != 0
    cols: dict[str, list[Any]] = {}
    for rg in meta[4]:
        for cc in rg[1]:
            cols.setdefault(cn := cc[3][3][-1].decode("utf-8"), []).extend(_decode_pq_chunk(raw, cc[3], opt_by_col.get(cn, True)))
    return cols
def _run_stiff_ode_audit(cfg: Mapping[str, Any]) -> ode.StiffSolverAuditReport:
    sc, gc, rng = cfg["stiff_ode"], cfg["gate_gs4"], np.random.default_rng(int(cfg["stiff_ode"]["seed"]))
    g, k, b0 = int(sc["n_genes"]), int(sc["k_iso"]), 0.02
    delta, gamma = np.exp(rng.uniform(math.log(0.08), math.log(1.8), (g, k))), np.exp(rng.uniform(math.log(0.012), math.log(0.08), (g,)))
    a0, k_tl, w_iso = rng.uniform(0.5, 4.0, (g, k)), rng.uniform(0.5, 2.0, (g,)), rng.uniform(0.2, 1.0, (g, k))
    m0, evs = a0 / delta, (ode.PerturbationEvent(24.0, 0, 0.15), ode.PerturbationEvent(240.0, min(1, g - 1), 0.25))
    p0 = (k_tl * np.sum(w_iso * m0, axis=1)) / ((1.0 + b0 * float(np.sum(m0))) * gamma)
    prob = ode.ClosedLoopOdeProblem(g, k, m0, p0, a0, delta, gamma, k_tl, w_iso, b0, rng.normal(0.0, 0.25, (g, k, g)),
                                    np.linspace(0.0, float(sc["horizon_hours"]), 25, dtype=np.float64), evs)
    etd = ode.Etd2rkConfig(float(sc["dt_base_hours"]), float(sc["dt_event_hours"]), float(sc["event_window_hours"]), float(sc["taylor_threshold"]))
    return ode.audit_stiff_solver_against_radau(prob, etd, rel_l2_tol=float(gc["max_stiff_rel_l2"]), swap_tol=float(gc["max_swap_err"]))
def _parse_gtf_index(gtf_gz: Path) -> tuple[dict[str, tuple[str, str, bool, float]], dict[str, str], set[str]]:
    tx_raw, exon_len, gid_to_sym, d037_chr = {}, defaultdict(int), {}, set()
    with gzip.open(gtf_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            if not ln or ln[0] == "#" or len(parts := ln.split("\t", 9)) < 9 or (ft := parts[2]) not in ("transcript", "exon"):
                continue
            if (m_t := _RE_TID.search(parts[8])) is None:
                continue
            bt, span = strip_ensembl_version(m_t.group(1)), max(int(parts[4]) - int(parts[3]) + 1, 0)
            if ft == "exon":
                exon_len[bt] += span
            elif (m_g := _RE_GID.search(parts[8])) is not None:
                chrom, bg = parts[0].strip(), strip_ensembl_version(m_g.group(1))
                if chrom in kd.D037_CONFIRMATION_CHROMS:
                    d037_chr.add(bg)
                if bg not in gid_to_sym and (m_n := _RE_GNAME.search(parts[8])) is not None:
                    gid_to_sym[bg] = m_n.group(1).strip().upper()
                m_ty = _RE_TTYPE.search(parts[8])
                tx_raw[bt] = (bg, chrom, m_ty is not None and "nonsense_mediated_decay" in m_ty.group(1), max(float(span), 1.0))
    return {bt: (bg, c, nmd, float(exon_len[bt]) if exon_len[bt] > 0 else sp) for bt, (bg, c, nmd, sp) in tx_raw.items()}, gid_to_sym, d037_chr
def _bridge_kiso_graph(gene_ids: tuple[str, ...], k_mat: np.ndarray, gid_to_sym: Mapping[str, str]) -> sfb.Stage3KisoGraph:
    idx_by_id, bridged = {g.upper(): i for i, g in enumerate(gene_ids)}, np.array(k_mat, dtype=np.float64, copy=True)
    pairs = [(i, idx_by_id[s]) for i, g in enumerate(gene_ids) if (s := gid_to_sym.get(strip_ensembl_version(g))) and s in idx_by_id and idx_by_id[s] != i]
    for i, j in pairs:
        bridged[i, :] = bridged[j, :] = np.maximum(bridged[i, :], bridged[j, :])
    for i, j in pairs:
        bridged[:, i] = bridged[:, j] = np.maximum(bridged[:, i], bridged[:, j])
    for i, j in pairs:
        bridged[i, j] = bridged[j, i] = 0.0
    return sfb.Stage3KisoGraph(gene_ids=gene_ids, k_iso_matrix=0.5 * (bridged + bridged.T))
def _lookup_iso_feats(
    tids: Sequence[str], kb: kd.Stage4KineticsBundle, gs: Mapping[str, kd.GencodeTranscriptStructure], gd: Mapping[str, Any]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bts = [strip_ensembl_version(t) for t in tids]
    ld = np.asarray([float(kb.tid_to_log_delta.get(t, kb.tid_to_log_delta.get(b, 0.0))) for t, b in zip(tids, bts, strict=True)])
    ls = np.asarray([float(kb.tid_to_log_synth.get(t, kb.tid_to_log_synth.get(b, 0.0))) for t, b in zip(tids, bts, strict=True)])
    ptc = np.asarray([1.0 if ((s := gs.get(b)) is not None and s.is_ptc_nmd) else 0.0 for b in bts])
    dom = np.asarray([float(np.clip(1.0 - d.structural_disruption_score, 0.0, 1.0)) if (d := gd.get(t) or gd.get(b)) else 1.0
                      for t, b in zip(tids, bts, strict=True)])
    return ld, ls, ptc, dom
def _build_fb_records(
    ds: Any, preds: tuple[Any, Any, Any], reg: str | None, ctrl: Mapping[str, Mapping[str, amp.ControlOnlyGeneStats]],
    amp_cal: amp.ControlOnlyAmplitudeCalibrator, ref_stats: Mapping[str, amp.ControlOnlyGeneStats], ctx_bundle: tuple[Any, ...],
) -> list[sfb.SignedFeedbackRecord]:
    t_perts, t_ctx, gid_to_sym, deltas_g, kbundle, gstructs, kd_recs, val_sids = ctx_bundle
    arecs = m16._build_amplitude_records(ds, preds[0], preds[1], preds[2], fixed_regime=reg, train_perts=t_perts, train_contexts=t_ctx)
    gammas, gc_m, out = amp_cal.predict_gamma(arecs, ctrl), {}, []
    tx_k = {(p.treated.sample_id, p.treated.gene_id): p.treated.transcript_ids for p in ds.contrast_pairs}
    for r in arecs:
        key, bg = (r.sample_id, r.gene_id), strip_ensembl_version(r.gene_id)
        gm, tids = float(gammas[key]), tx_k[key][: r.delta_eta.shape[0]]
        ld, ls, ptc, dom = _lookup_iso_feats(tids, kbundle, gstructs, deltas_g.get(gid_to_sym.get(bg, "")) or deltas_g.get(r.gene_id) or deltas_g.get(bg) or {})
        _, d2_ctx = amp_cal._sym_features(r, ctrl, ref_stats, gc_m)
        d2_v, rbp, kd_r = max(0.0, float(d2_ctx)), normalize_rbp_symbol(r.perturbation_id), kd_recs.get(r.sample_id)
        eff_reg = "val" if (reg == "train" and r.sample_id in val_sids) else r.regime
        out.append(sfb.SignedFeedbackRecord(
            r.sample_id, r.gene_id, r.perturbation_id, rbp, r.cell_context, eff_reg, r.ident_weight, r.anchor_logits, r.delta_eta, gm, r.p_ctrl,
            m16._softmax_f64(r.anchor_logits + gm * r.delta_eta), r.p_ms, ld, ls, ptc, dom, float(kd_r.kd_log2fc) if kd_r is not None else -1.0,
            d2_v, rbp in kd.NMD_EXOSOME_RBPS, r.p_trt, r.p_zo1))
    return out
def _eval_fb_splits(
    fb_mod: sfb.CrossFitSignedFeedbackModel, kgraph: sfb.Stage3KisoGraph, splits: Mapping[str, Any], mk_fn: Any,
    vt_ctrl: Mapping[str, Mapping[str, amp.ControlOnlyGeneStats]], cfg: Mapping[str, Any], val_only: bool,
    nmd_val_fb: Sequence[sfb.SignedFeedbackRecord] = (),
) -> tuple[dict[str, sfb.FeedbackAblationMetrics], sfb.FeedbackSwapAuditReport]:
    nb, ss, ev = int(cfg["signed_feedback"]["n_bootstrap"]), int(cfg["signed_feedback"]["shuffle_seed"]), sfb.evaluate_feedback_ablations
    val_fb, tr_fb = mk_fn("val", "val", vt_ctrl), mk_fn("transport", "Transport", vt_ctrl)
    m_split = {"val": ev(val_fb, fb_mod.predict(val_fb, kgraph, shuffle_seed=ss), split_name="val", n_bootstrap=nb, seed=ss),
               "Transport": ev(tr_fb, fb_mod.predict(tr_fb, kgraph, shuffle_seed=ss), split_name="Transport", n_bootstrap=nb, seed=ss)}
    if nmd_val_fb:
        m_split["nmd_val"] = ev(nmd_val_fb, fb_mod.predict(nmd_val_fb, kgraph, shuffle_seed=ss), split_name="nmd_val", n_bootstrap=nb, seed=ss)
    pool = [*val_fb[:24], *tr_fb[:24]]
    if not val_only and "test" in splits:
        tc_s = amp.compute_control_only_stats(m16._extract_untreated_control_samples([splits[k] for k in ("train", "val", "transport", "test")]))
        t_bun = fb_mod.predict(t_fb := mk_fn("test", None, tc_s), kgraph, shuffle_seed=ss)
        m_split["test"] = ev(t_fb, t_bun, split_name="test", n_bootstrap=nb, seed=ss)
        for reg in ("Zero_shot_c", "Unseen_p"):
            if sub := [r for r in t_fb if r.regime == reg]:
                m_split[reg] = ev(sub, t_bun, split_name=reg, n_bootstrap=nb, seed=ss)
        pool.extend(t_fb[:24])
    return m_split, sfb.audit_feedback_swap_equivariance(fb_mod, pool, kgraph, tol=float(cfg["gate_gs4"]["max_swap_err"]), seed=ss)
def _fit_rows_and_audit(
    raw_fb: Sequence[sfb.SignedFeedbackRecord], ref_ctx: str, val_sids: frozenset[str]
) -> tuple[list[sfb.SignedFeedbackRecord], list[sfb.SignedFeedbackRecord], int, int]:
    elig = [r for r in raw_fb if r.cell_context == ref_ctx and r.p_trt is not None]
    tr_fb = [r for r in elig if r.rbp_symbol.strip().upper() not in NMD_HOLDOUT_RBPS]
    nmd_fb = [r for r in elig if r.is_nmd_exosome and r.rbp_symbol.strip().upper() in NMD_HOLDOUT_RBPS]
    val_f = sum(1 for r in tr_fb if r.regime.strip().lower() == "val" or r.sample_id in val_sids)
    return tr_fb, nmd_fb, val_f, sum(1 for r in tr_fb if r.cell_context.strip().upper() == "K562")
def _run_signed_feedback(
    *, cfg: Mapping[str, Any], m146_cfg: Mapping[str, Any], paths: Mapping[str, Path],
    gid_to_sym: Mapping[str, str], split_guard: Any, registry: Any, val_only: bool,
) -> tuple[dict[str, sfb.FeedbackAblationMetrics], sfb.FeedbackSwapAuditReport, int, int, dict[str, Any], str]:
    splits, p_p, m_p, z_p, kd_r, vocab, p_sha = m16._load_m146_splits_and_predictions(
        m146_cfg=m146_cfg, corpus_dir=paths["corpus_dir"], gtf_path=paths["gencode_gtf_gz"], flashzoi_path=paths["flashzoi_cache_path"],
        refined_cellgemma_path=paths["refined_cellgemma_cache_path"], stage3_bundle_path=paths["stage3_bundle_path"],
        primary_ckpt=paths["primary_checkpoint_path"], split_guard=split_guard, registry=registry, val_only=val_only)
    kiso_k, deltas_g, _ = m146t.build_stage2d_kiso_kernel(
        stage3_bundle_path=paths["stage3_bundle_path"], train_dataset=splits["train"], vocab=vocab, cfg=m146_cfg)
    if kiso_k is None:
        raise RuntimeError("Stage 3 K_iso kernel is required for Stage 4-B signed feedback.")
    kgraph = _bridge_kiso_graph(kiso_k.gene_ids, kiso_k.isoform_rewired_kernel, gid_to_sym)
    kbundle = kd.load_stage4_kinetics_bundle(paths["kinetics_bundle_json"])
    tids_all = frozenset(strip_ensembl_version(t) for txs in vocab.transcripts_by_gene.values() for t in txs)
    gstructs, amp_r, fb_r = kd.parse_gencode_transcript_structures(paths["gencode_gtf_gz"], tids_all), cfg["amplitude"], cfg["signed_feedback"]
    ref_ctx = str(fb_r["ref_context"])
    tr_ctrl = amp.compute_control_only_stats(m16._extract_untreated_control_samples([splits["train"]]))
    vt_ctrl = amp.compute_control_only_stats(m16._extract_untreated_control_samples([splits[k] for k in ("train", "val", "transport")]))
    t_ctx, val_sids = frozenset(s.cell_context for s in splits["train"].samples), frozenset(s.sample_id for s in splits["val"].samples)
    t_perts = frozenset(normalize_rbp_symbol(s.perturbation_id) for s in splits["train"].samples if not s.is_control)
    tr_arecs = m16._build_amplitude_records(splits["train"], p_p["train"], m_p["train"], z_p["train"] if z_p else None,
                                            fixed_regime="train", train_perts=t_perts, train_contexts=t_ctx)
    amp_cal = amp.ControlOnlyAmplitudeCalibrator(amp.ControlOnlyAmplitudeConfig(
        ref_ctx, int(amp_r["hidden_dim"]), int(amp_r["epochs"]), float(amp_r["lr"]), float(amp_r["weight_decay"]),
        float(amp_r["prior_lambda"]), float(amp_r["gamma_min"]), float(amp_r["gamma_max"]), int(amp_r["seed"]))).fit(
        [r for r in tr_arecs if r.cell_context == ref_ctx and r.p_trt is not None], tr_ctrl)
    ctx_b, ref_stats = (t_perts, t_ctx, gid_to_sym, deltas_g, kbundle, gstructs, kd_r, val_sids), tr_ctrl.get(ref_ctx, {})
    def _mk(k: str, reg: str | None, c: Mapping[str, Mapping[str, amp.ControlOnlyGeneStats]]) -> list[sfb.SignedFeedbackRecord]:
        return _build_fb_records(splits[k], (p_p[k], m_p[k], z_p[k] if z_p else None), reg, c, amp_cal, ref_stats, ctx_b)
    train_fit_fb, nmd_val_fb, val_f, k562_raw = _fit_rows_and_audit(_mk("train", "train", tr_ctrl), ref_ctx, val_sids)
    fb_mod = sfb.CrossFitSignedFeedbackModel(sfb.SignedFeedbackConfig(
        ref_ctx, int(fb_r["n_cv_folds"]), float(fb_r["tau_rbp"]), float(fb_r["tau_gene"]), float(fb_r["tau_kiso"]),
        float(fb_r["l2_reg"]), tuple(float(a) for a in fb_r["d2_wiener_alpha_grid"]), int(fb_r["seed"]))).fit(train_fit_fb, kgraph)
    m_split, sw = _eval_fb_splits(fb_mod, kgraph, splits, _mk, vt_ctrl, cfg, val_only, nmd_val_fb=nmd_val_fb)
    return m_split, sw, max(fb_mod.k562_treated_rows_in_fit, k562_raw), val_f, splits, p_sha
def _build_cohort_records(
    by_g: Mapping[str, Sequence[tuple[str, np.ndarray]]], tx_meta: Mapping[str, tuple[str, str, bool, float]], hours: tuple[float, ...], max_genes: int
) -> list[ode.LongitudinalGeneRecord]:
    recs: list[tuple[float, ode.LongitudinalGeneRecord]] = []
    for bg, raw_rows in sorted(by_g.items()):
        if len(raw_rows) < 2:
            continue
        rows = sorted(raw_rows, key=lambda x: x[0])
        if float(np.min(np.sum(mat := np.stack([x[1] for x in rows], axis=0), axis=0))) < 20.0:
            continue
        tids = tuple(x[0] for x in rows)
        nmd = np.asarray([1.0 if (m := tx_meta.get(t)) is not None and m[2] else 0.0 for t in tids])
        tlen = np.asarray([m[3] if (m := tx_meta.get(t)) is not None else 2000.0 for t in tids])
        z, tgts = np.zeros(len(tids)), mat[:, 1:] / np.sum(mat[:, 1:], axis=0, keepdims=True)
        recs.append((float(np.sum(mat[:, 0])), ode.LongitudinalGeneRecord(
            bg, tids, mat[:, 0] / float(np.sum(mat[:, 0])), mat[:, 0], nmd, z, 1.0 - nmd, z, 0.25 * tlen, 0.5 * tlen, tlen, hours, tgts)))
    return [r for _, r in sorted(recs, key=lambda x: (-x[0], x[1].gene_id))[:max_genes]]
def _xu_gene_record(
    gid: str, raw_items: Sequence[Mapping[str, Any]], xu_expr: Mapping[str, tuple[float, float, float]], min_r: float
) -> ode.LongitudinalGeneRecord | None:
    items = sorted(raw_items, key=lambda o: str(o["record"]["transcript_id"]))
    e0, e1, e2 = (np.asarray([xu_expr[o["record"]["transcript_id"]][k] for o in items], dtype=np.float64) for k in range(3))
    if min(float(e0.sum()), float(e1.sum()), float(e2.sum())) < min_r:
        return None
    uorf, unip, u3, orf, tlen = (np.asarray([float(o["record"][k]) for o in items]) for k in (
        "has_upstream_uorf", "uniprot_canonical_match", "utr3_length_nt", "orf_length_nt", "transcript_length_nt"))
    ptc, msd = np.asarray([float(bool(o["ejc_nmd"]["is_ptc_nmd"])) for o in items]), np.asarray([float(bool(o["ms_detected"])) for o in items])
    return ode.LongitudinalGeneRecord(gid, tuple(str(o["record"]["transcript_id"]) for o in items), e0 / e0.sum(), e0, ptc, uorf, msd, unip, u3, orf, tlen,
                                      (0.0, 336.0, 720.0), np.column_stack([e1 / e1.sum(), e2 / e2.sum()]))
def _load_xu_splits(paths: Mapping[str, Path], d037_all: frozenset[str], min_r: float) -> dict[str, list[ode.LongitudinalGeneRecord]]:
    with zipfile.ZipFile(paths["xu2026_v47_zip"]) as zf:
        tbl = _read_parquet_table(zf.read(str(paths["xu2026_expr_member"])))
    ipsc, npc, cn = (np.mean(np.column_stack([np.asarray(tbl[c], dtype=np.float64) for c in tbl if c.startswith(p)]), axis=1) for p in ("iPSC", "NPC", "CN"))
    xu_expr = {iso: (float(a), float(b), float(c)) for iso, a, b, c in zip(tbl["isoform"], ipsc, npc, cn, strict=True)}
    xu_by_g: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for obs in m15.load_stage3_bundle(paths["stage3_bundle_path"]).get("xu2026_observations", []):
        rec = obs["record"]
        if rec["chrom"] not in kd.D037_CONFIRMATION_CHROMS and strip_ensembl_version(str(rec["gene_id"])) not in d037_all and rec["transcript_id"] in xu_expr:
            xu_by_g[(str(obs["split_role"]), str(rec["gene_id"]))].append(obs)
    xu_s: dict[str, list[ode.LongitudinalGeneRecord]] = {"xu_train": [], "xu_val": []}
    for (role, gid), items in sorted(xu_by_g.items()):
        if role in xu_s and len(items) >= 2 and (rec_obj := _xu_gene_record(gid, items, xu_expr, min_r)) is not None:
            xu_s[role].append(rec_obj)
    return xu_s
def _load_gse245323_records(tar_p: Path, tx_meta: Mapping[str, Any], d037_all: frozenset[str], max_g: int) -> list[ode.LongitudinalGeneRecord]:
    rsem = audit_and_load_gse245323_rsem(tar_p)
    days = sorted({float(d) for d in rsem.sample_times})
    dcols, gse_g = [np.flatnonzero(np.isclose(rsem.sample_times, d)) for d in days], defaultdict(list)
    for idx, (tid, gid) in enumerate(zip(rsem.isoform_ids, rsem.isoform_gene_ids, strict=True)):
        bg = strip_ensembl_version(gid)
        if bg not in d037_all and float(np.sum(dm := np.asarray([float(np.mean(rsem.isoform_expected_counts[idx, c])) for c in dcols]))) > 0.0:
            gse_g[bg].append((strip_ensembl_version(tid), dm))
    return _build_cohort_records(gse_g, tx_meta, tuple(d * 24.0 for d in days), max_g)
def _load_oarfish_mean(cdir: Path, pref: str, plat: str) -> dict[str, float]:
    acc: dict[str, float] = defaultdict(float)
    for rep in (1, 2, 3):
        with (cdir / f"schubert_{pref}_rep{rep}_{plat}.oarfish.quant").open("r", encoding="utf-8") as fh:
            for ln in fh.readlines()[1:]:
                if len(p := ln.rstrip("\r\n").split("\t")) >= 3 and (v := float(p[2])) > 0.0:
                    acc[strip_ensembl_version(p[0])] += v / 3.0
    return acc
def _load_schubert_cohort(cdir: Path, plat: str, tx_meta: Mapping[str, Any], d037_all: frozenset[str], max_g: int) -> list[ode.LongitudinalGeneRecord]:
    wt, ko, by_g = _load_oarfish_mean(cdir, "isob11", plat), _load_oarfish_mean(cdir, "e3", plat), defaultdict(list)
    for tid in set(wt) | set(ko):
        if (m := tx_meta.get(tid)) is not None and m[0] not in d037_all:
            by_g[m[0]].append((tid, np.asarray([wt.get(tid, 0.0), ko.get(tid, 0.0)], dtype=np.float64)))
    return _build_cohort_records(by_g, tx_meta, (0.0, 168.0), max_g)
def _run_longitudinal_eval(
    *, cfg: Mapping[str, Any], paths: Mapping[str, Path], tx_meta: Mapping[str, Any], d037_all: frozenset[str]
) -> dict[str, ode.TrajectoryEvalMetrics]:
    tc = cfg["trajectory"]
    xu_s = _load_xu_splits(paths, d037_all, float(tc["min_stage_reads"]))
    cal = ode.ClosedLoopTrajectoryCalibrator(ode.TrajectoryCalibrationConfig(
        float(tc["l2_reg"]), float(tc["max_beta0"]), float(tc["min_log_gamma"]), float(tc["max_log_gamma"]), int(tc["seed"])
    )).fit(xu_s["xu_train"], excluded_gene_ids=d037_all)
    xv, gsel = xu_s["xu_val"], _load_gse245323_records(paths["gse245323_raw_tar"], tx_meta, d037_all, int(tc["max_gse245323_genes"]))
    eq3_x = {g.gene_id: np.repeat(g.psi_day0[:, None], 2, axis=1) for g in xv}
    eq3_g = {g.gene_id: np.repeat(g.psi_day0[:, None], len(g.time_hours) - 1, axis=1) for g in gsel}
    ar_x = {g.gene_id: np.column_stack([0.85 * g.psi_day0 + 0.15 / len(g.isoform_ids), 0.72 * g.psi_day0 + 0.28 / len(g.isoform_ids)]) for g in xv}
    traj = {"xu_val": ode.evaluate_longitudinal_cohort("xu_val", xv, cal.rollout_cohort(xv), eq3_predictions_by_gene=eq3_x, linear_ar_predictions_by_gene=ar_x),
            "gse245323": ode.evaluate_longitudinal_cohort("gse245323", gsel, cal.rollout_cohort(gsel), eq3_predictions_by_gene=eq3_g)}
    for plat, lbl in (("kinnex", "schubert_kinnex"), ("ont", "schubert_ont")):
        ssel = _load_schubert_cohort(paths["schubert_compact_dir"], plat, tx_meta, d037_all, int(tc["max_schubert_genes"]))
        eq3_s = {g.gene_id: g.psi_day0[:, None] for g in ssel}
        traj[lbl] = ode.evaluate_longitudinal_cohort(lbl, ssel, cal.rollout_cohort(ssel), eq3_predictions_by_gene=eq3_s)
    return traj
def _prepare_runtime(argv: Sequence[str] | None) -> tuple[argparse.Namespace, dict[str, Any], Literal["val_only", "single_touch_test"], Path, dict[str, Path]]:
    ap = argparse.ArgumentParser(description="M17 Stage 4-B Fit & Gate G-S4 Evaluation CLI.")
    for flg, kw in (("--config", {"type": Path, "default": DEFAULT_CONFIG_PATH}), ("--val-only", {"action": "store_true"}),
                    ("--output", {"type": Path, "default": None}), ("--data-root", {"type": Path, "default": None})):
        ap.add_argument(flg, **kw)
    args = ap.parse_args(argv)
    with _resolve_path(args.config, args.data_root).open("rb") as fh:
        cfg = tomllib.load(fh)
    gov_c, out_c, val_only = cfg["governance"], cfg["outputs"], bool(args.val_only)
    eval_mode: Literal["val_only", "single_touch_test"] = "val_only" if val_only else "single_touch_test"
    out_path = (Path(args.output) if args.output is not None and args.output.is_absolute()
                else _resolve_path(args.output or out_c["val_report_path" if val_only else "test_report_path"], None))
    if eval_mode == "single_touch_test" and out_path.exists():
        raise gs4.Stage4BSingleTouchGuardError(f"Refusing to overwrite existing single-touch Gate G-S4 report: {out_path}")
    if not all((gov_c.get("allow_training_on_eval_only_outputs") is False, gov_c.get("include_nuisance_at_eval") is False,
                gov_c.get("schubert_zero_shot_only") is True, gov_c.get("forbid_gse245324_local") is True,
                isinstance(blk := gov_c.get("eval_only_blocked_models"), list) and bool(blk) and all(isinstance(m, str) and bool(m.strip()) for m in blk))):
        raise ValueError("Governance config invariant violated.")
    paths = {k: (Path(str(v)) if k == "xu2026_expr_member" else _resolve_path(v, args.data_root)) for k, v in cfg["paths"].items()}
    return args, cfg, eval_mode, out_path, paths
def _build_receipt(tds: Any, ckpt_path: Path, p_sha: str, msha: str, d037_t: bool) -> SingleTouchTestReceipt:
    tsids, tgcnt, utc = tuple(sorted({s.sample_id for s in tds.samples})), len(tds.gene_ids()), datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    body = {"schema_version": gs4.GATE_GS4_SCHEMA_VERSION, "evaluated_utc": utc, "checkpoint_path": str(ckpt_path), "checkpoint_sha256": p_sha,
            "manifest_sha256": msha, "test_sample_ids": list(tsids), "test_gene_count": tgcnt, "confirmation_locked_touched": d037_t}
    return SingleTouchTestReceipt(gs4.GATE_GS4_SCHEMA_VERSION, utc, str(ckpt_path), p_sha, msha, tsids, tgcnt, d037_t, m14.canonical_json_sha256(body))
def _build_gov_audit(
    gov_c: Mapping[str, Any], paths: Mapping[str, Path], manifest_p: Path, d037_t: bool, n_d037: int, k562_f: int, val_f: int
) -> gs4.Stage4BGovernanceAudit:
    ahash, ehash = benchmark.source_hash(), str(gov_c["expected_benchmark_source_hash"])
    allow_eo, inc_nuis = bool(gov_c["allow_training_on_eval_only_outputs"]), bool(gov_c["include_nuisance_at_eval"])
    sch_zs, blk_m = bool(gov_c["schubert_zero_shot_only"]), tuple(str(m) for m in gov_c["eval_only_blocked_models"])
    gse24_t = (not bool(gov_c["forbid_gse245324_local"])) or any(tok in str(p).lower() for p in (*paths.values(), manifest_p) for tok in _GSE245324_TOKS)
    gov_ok = all((not d037_t, not gse24_t, not allow_eo, not inc_nuis, sch_zs, k562_f == 0, val_f == 0, ahash == ehash))
    return gs4.Stage4BGovernanceAudit(d037_t, gse24_t, n_d037, allow_eo, blk_m, inc_nuis, int(k562_f), int(val_f), sch_zs, ahash, ehash, gov_ok)
def main(argv: Sequence[str] | None = None) -> int:
    args, cfg, eval_mode, out_path, paths = _prepare_runtime(argv)
    val_only, m146_cfg = eval_mode == "val_only", m14.load_toml_config(paths["m146_config_path"])
    manifest_p = _resolve_path(m146_cfg["governance"]["manifest_path"], args.data_root)
    c_files = ("train.tsv.gz", "val.tsv.gz", "transport.tsv.gz") + (() if val_only else ("test.tsv.gz",))
    m16._require_inputs([(k, paths[k], k in ("corpus_dir", "schubert_compact_dir")) for k in _REQ_PATH_KEYS]
                        + [("manifest_path", manifest_p, False)] + [(f, paths["corpus_dir"] / f, False) for f in c_files])
    reg, guard, gsum = m146c.verify_m146_governance(m146_cfg, manifest_p, allow_test_role=True)
    tx_meta, gid_to_sym, d037_chr = _parse_gtf_index(paths["gencode_gtf_gz"])
    d037_all = frozenset(d037_chr | {strip_ensembl_version(g) for g in kd.load_d037_reporting_genes(paths["m2_shortlist_tsv"])})
    c_m, s_m = (pop.load_longcell_gene_matrices(paths[k], min_cells=int((pc := cfg["population"])["min_cells"]))
                for k in ("longcell_jurkat_ctrl_tsv", "longcell_jurkat_stim_tsv"))
    pcfg = pop.PopulationDecoderConfig(float(pc["clip_log_factor"]), float(pc["min_dispersion"]), float(pc["ridge_cov"]), int(pc["seed"]))
    pop_m = pop.evaluate_longcell_population_decoder(c_m, s_m, cohort_name="Longcell_Jurkat", cfg=pcfg)
    stiff, traj = _run_stiff_ode_audit(cfg), _run_longitudinal_eval(cfg=cfg, paths=paths, tx_meta=tx_meta, d037_all=d037_all)
    fb_m, fb_sw, k562_f, val_f, splits, p_sha = _run_signed_feedback(
        cfg=cfg, m146_cfg=m146_cfg, paths=paths, gid_to_sym=gid_to_sym, split_guard=guard, registry=reg, val_only=val_only)
    d037_t, gov_c = bool(gsum.get("confirmation_locked_touched", False)), cfg["governance"]
    gov_audit = _build_gov_audit(gov_c, paths, manifest_p, d037_t, len(d037_all), k562_f, val_f)
    receipt = None if val_only else _build_receipt(splits["test"], paths["primary_checkpoint_path"], p_sha, str(gsum["manifest_sha256"]), d037_t)
    report = gs4.evaluate_gate_gs4(
        eval_mode=eval_mode, stiff_solver_audit=stiff, feedback_metrics_by_split=fb_m, feedback_swap_audit=fb_sw, trajectory_metrics=traj,
        population_metrics=pop_m, governance_audit=gov_audit, test_receipt=receipt, cfg=gs4.GateGS4Config(**{k: float(v) for k, v in cfg["gate_gs4"].items()}),
        notes=(f"config_path={args.config}", f"primary_checkpoint_sha256={p_sha}", f"gse245324_local_touched={gov_audit.gse245324_local_touched}"))
    written = gs4.write_single_touch_gs4_report(report, out_path)
    print(json.dumps({"eval_mode": report.eval_mode, "overall_status": report.overall_status, "subgate_statuses": dict(report.subgate_statuses),
                      "output_path": str(written), "receipt_sha256": report.test_receipt.receipt_sha256 if report.test_receipt else None}, sort_keys=True))
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
