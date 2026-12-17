#!/usr/bin/env python3
"""M18A Stage 5A Gate G-S5A Evaluation CLI (`--dev-only` preflight & single-touch `--unblind-vault`)."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
import sys
import tempfile
import tomllib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import fisher_exact, spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_PATH = str(_REPO_ROOT / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from read2iso import benchmark  # noqa: E402
from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt  # noqa: E402
from read2iso.stage4.closed_loop_ode import ClosedLoopOdeProblem, Etd2rkConfig, PerturbationEvent  # noqa: E402
from read2iso.stage4.kinetics_data import load_d037_reporting_genes  # noqa: E402
from read2iso.stage5.cis_adapter import (  # noqa: E402
    CisAdapterAuditReport,
    RedistributionEvent,
    audit_cis_adapter_invariants,
    extract_steric_oligo_features,
)
from read2iso.stage5.eval_gs5a import (  # noqa: E402
    AlphaGenomePostHocComparison,
    BlindCohortEvalMetrics,
    DevHoldoutPreflightMetrics,
    EvalModeGS5A,
    GateGS5AConfig,
    Stage5AGovernanceAudit,
    Stage5AGovernanceViolationError,
    Stage5ASingleTouchGuardError,
    _canonical_json_sha256,
    _to_json_clean,
    audit_zero_leakage_ast,
    compute_holm_adjusted_pvalues,
    deduplicate_tiling_max_packing,
    evaluate_gate_gs5a,
    write_single_touch_gs5a_report,
)
from read2iso.stage5.reliability import (  # noqa: E402
    CandidateReliabilityDecision,
    CandidateReliabilityGate,
    CandidateReliabilityInput,
    ReliabilityGateConfig,
    audit_reliability_permutation_invariance,
    evaluate_reliability_gate,
)
from read2iso.stage5.safety import (  # noqa: E402
    CandidateSafetyReport,
    MultiTissueSafetyScreener,
    MultiTissueSafetySummary,
    SafetyScreeningConfig,
    SpliceSiteWindow,
    TissueExpressionProfile,
)
from read2iso.stage5.steric_planner import (  # noqa: E402
    D037_EXCLUDED_TRAIN_CHROMS,
    PlannerCandidateOutput,
    StericASOPlanner,
    StericCandidateRecord,
    StericPlannerConfig,
)

DEFAULT_CONFIG_PATH = Path("configs/m18a_stage5a.toml")
_GSE245324_TOKENS = ("gse245324", "srr26381923", "srr26381924", "srr26381925", "srr26381926", "srr26381927", "srr26381928")
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_RE_GTF_TID = re.compile(r'transcript_id "([^"]+)"')
_RE_GTF_GID = re.compile(r'gene_id "([^"]+)"')
_RE_GTF_GNAME = re.compile(r'gene_name "([^"]+)"')
_RE_GTF_TTYPE = re.compile(r'transcript_type "([^"]+)"')
_CONTROL_ROLE_TOKENS = frozenset(
    {"nt", "ntc", "scrambled", "scramble", "scram", "control", "ctrl", "non", "nontargeting", "mock", "vehicle", "untreated"}
)
_CONTROL_ID_TOKENS = frozenset({"ctrl", "control", "scram", "scrambled", "untreated", "mock", "vehicle", "nt", "ntc"})
_EFFICACY_FIELDS = (
    "primary_rescue_score", "qpcr_productive_mrna_mean", "mean_pct_correct", "canonical_rescue", "mean_rescue",
    "rescue_score", "fold_change", "canonical_fold_change", "qpcr_fold_change", "mean_canonical_pct", "normal_pct",
    "efficacy", "score", "delta_psi",
)
_TDP43_CONTROL_KEYS = ("tdp43_abundance_control_ok", "tdp43_control_ok", "tdp43_wb_control_ok")


def _resolve_path(raw: str | Path, data_root: Path | None = None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    local_candidate = _REPO_ROOT / p
    if local_candidate.exists():
        return local_candidate
    if data_root is not None and (data_root / p).exists():
        return data_root / p
    return local_candidate


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if x.size < 2 or y.size < 2 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return 0.0
    rho = float(spearmanr(x, y).statistic)
    return rho if math.isfinite(rho) else 0.0


def _precision_at_frac(scores: np.ndarray, hits: np.ndarray, frac: float = 0.25) -> float:
    if scores.size == 0:
        return 0.0
    k = max(1, int(math.floor(frac * int(scores.size))))
    return float(np.mean(hits[np.argsort(-scores, kind="mergesort")[:k]]))


def _paired_chrom_bootstrap_delta_rho(
    scores_a: np.ndarray, scores_b: np.ndarray, y: np.ndarray, chroms: Sequence[str], *, n_bootstrap: int = 1000, seed: int = 42,
) -> tuple[float, float]:
    chrom_arr = np.asarray([str(c) for c in chroms])
    uniq = sorted(set(chrom_arr.tolist()))
    idx_by_c = {c: np.flatnonzero(chrom_arr == c) for c in uniq}
    rng = np.random.default_rng(int(seed))
    deltas = np.empty(int(n_bootstrap), dtype=np.float64)
    n_c = len(uniq)
    for b in range(int(n_bootstrap)):
        idxs = np.concatenate([idx_by_c[uniq[int(i)]] for i in rng.choice(n_c, size=n_c, replace=True)])
        deltas[b] = _safe_spearman(scores_a[idxs], y[idxs]) - _safe_spearman(scores_b[idxs], y[idxs])
    return float(np.mean(deltas)), float(np.quantile(deltas, 0.025))


def _spatial_block_permutation_p(
    scores: np.ndarray, y: np.ndarray, starts_1based: Sequence[int],
    *, block_size_nt: int = 18, n_permutations: int = 2000, seed: int = 42,
) -> float:
    n = int(scores.size)
    if n < 3:
        return 1.0
    order = np.argsort(np.asarray(starts_1based, dtype=np.int64), kind="mergesort")
    scores_ord, y_ord = scores[order], y[order]
    obs_rho = _safe_spearman(scores_ord, y_ord)
    ordered_starts = [int(starts_1based[int(i)]) for i in order]
    blocks: list[list[int]] = []
    cur_block: list[int] = [0]
    block_origin = ordered_starts[0]
    for pos in range(1, n):
        if ordered_starts[pos] - block_origin >= block_size_nt:
            blocks.append(cur_block)
            cur_block, block_origin = [pos], ordered_starts[pos]
        else:
            cur_block.append(pos)
    blocks.append(cur_block)

    rng, n_blocks, exceed = np.random.default_rng(int(seed)), len(blocks), 0
    for _ in range(int(n_permutations)):
        if n_blocks >= 3:
            perm_ord_idx: list[int] = []
            for bi in rng.permutation(n_blocks):
                blk = blocks[int(bi)]
                perm_ord_idx.extend(reversed(blk) if bool(rng.integers(0, 2)) else blk)
            y_perm_ord = y_ord[np.asarray(perm_ord_idx, dtype=np.int64)]
        else:
            y_perm_ord = np.roll(y_ord, int(rng.integers(1, n)))
        if _safe_spearman(scores_ord, y_perm_ord) >= obs_rho - 1e-12:
            exceed += 1
    return float((exceed + 1) / (int(n_permutations) + 1))


def _run_cis_adapter_audit(cfg: Mapping[str, Any]) -> CisAdapterAuditReport:
    cc, gc = cfg["cis_adapter"], cfg["gate_gs5a"]
    rng, g, k = np.random.default_rng(int(cc["seed"])), int(cc["n_genes"]), int(cc["k_iso"])
    alpha_0 = rng.uniform(0.3, 2.5, size=(g, k))
    base_delta = np.array(
        [[0.03, 0.45, 1.80, 0.15], [0.04, 0.80, 2.20, 0.25], [0.02, 0.35, 1.40, 0.12],
         [0.05, 0.60, 1.90, 0.20], [0.03, 0.50, 1.60, 0.18], [0.04, 0.70, 2.10, 0.22]], dtype=np.float64
    )
    delta = base_delta[:g, :k] if (g <= 6 and k <= 4) else np.exp(rng.uniform(math.log(0.03), math.log(2.0), size=(g, k)))
    base_gamma = np.array([0.012, 0.025, 0.06, 0.12, 0.018, 0.22], dtype=np.float64)
    gamma = base_gamma[:g] if g <= 6 else np.exp(rng.uniform(math.log(0.012), math.log(0.22), size=(g,)))
    k_tl = rng.uniform(0.5, 2.0, size=(g,))
    base_w = np.array(
        [[0.10, 1.00, 0.85, 0.25], [0.15, 0.95, 0.90, 0.30], [0.80, 0.90, 0.40, 0.20],
         [0.70, 1.00, 0.50, 0.35], [0.60, 0.85, 0.75, 0.40], [0.90, 0.70, 0.30, 0.15]], dtype=np.float64
    )
    w_iso = base_w[:g, :k] if (g <= 6 and k <= 4) else rng.uniform(0.15, 1.0, size=(g, k))
    beta_0, m0 = 0.015, alpha_0 / delta
    p0 = (k_tl * np.sum(np.sort(w_iso * m0, axis=1), axis=1)) / ((1.0 + beta_0 * float(np.sum(np.sort(m0.ravel())))) * gamma)
    t_eval = np.array([0.0, 6.0, 12.0, 18.0, 24.0, 36.0, 72.0, 120.0, 144.0, 240.0, 480.0, float(cc["horizon_hours"])], dtype=np.float64)
    problem = ClosedLoopOdeProblem(
        g, k, m0, p0, alpha_0, delta, gamma, k_tl, w_iso, beta_0, rng.normal(0.0, 0.35, size=(g, k, g)),
        t_eval, (PerturbationEvent(t_hour=12.0, gene_idx=min(2, g - 1), kd_factor=0.35),),
    )
    redist_events = (
        RedistributionEvent(24.0, 0, np.array([-2.2, +1.8, +0.2, -0.4][:k], dtype=np.float64)),
        RedistributionEvent(120.0, min(1, g - 1), np.array([-1.6, +1.4, +0.3, -0.2][:k], dtype=np.float64)),
    )
    etd_cfg = Etd2rkConfig(float(cc["dt_base_hours"]), float(cc["dt_event_hours"]), float(cc["event_window_hours"]), float(cc["taylor_threshold"]))
    return audit_cis_adapter_invariants(
        problem, redist_events, etd_cfg,
        rel_l2_tol=float(gc["max_rel_l2"]), swap_tol=float(gc["max_swap_err"]),
        flux_tol=float(gc["max_flux_err"]), null_tol=float(gc["max_null_diff"]),
    )


def _extract_valid_oligo_seq(flank_seqs: Sequence[str], fallback_len: int = 18) -> str:
    for raw in flank_seqs:
        cleaned = "".join(ch for ch in str(raw).upper().replace("U", "T") if ch in {"A", "C", "G", "T"})
        if len(cleaned) >= 15:
            return cleaned[:20]
    return ("ACGTACGTACGTACGTACGT")[:fallback_len]


def _load_optional_public_profiles(public_profiles_path: Path) -> tuple[dict[str, TissueExpressionProfile], list[str]]:
    if not public_profiles_path.is_file():
        raise FileNotFoundError(f"Configured public_safety_profiles_json not found: {public_profiles_path}")
    payload = json.loads(public_profiles_path.read_text(encoding="utf-8"))
    raw_items = payload.get("profiles", payload) if isinstance(payload, Mapping) else payload
    items = list(raw_items.values()) if isinstance(raw_items, Mapping) else list(raw_items)
    profiles: dict[str, TissueExpressionProfile] = {}
    has_gtex, has_gnomad = False, False
    for row in items:
        if not isinstance(row, Mapping):
            continue
        gid, sym = str(row.get("gene_id", "")).strip(), str(row.get("gene_symbol", "") or row.get("gene_id", "")).strip()
        if not gid or not sym:
            continue
        gtex_tpm, gtex_n = float(row.get("gtex_max_tpm", 0.0)), int(row.get("gtex_n_expressed_tissues", 0))
        pli, loeuf = _parse_float_opt(row.get("gnomad_pli")), _parse_float_opt(row.get("gnomad_loeuf"))
        has_gtex = has_gtex or gtex_tpm > 0.0 or gtex_n > 0
        has_gnomad = has_gnomad or (pli is not None) or (loeuf is not None)
        profiles[gid] = TissueExpressionProfile(
            gid, sym, max(0.0, gtex_tpm), max(0, gtex_n), str(row.get("gtex_top_tissue", "")).strip(),
            bool(row.get("hpa_essential_or_ubiquitous", False)), pli, loeuf, bool(row.get("is_haploinsufficient_risk", False)),
        )
    sources = ([*(["GTEx_v8_54tissues"] if has_gtex else []), *(["gnomAD_v4"] if has_gnomad else [])])
    return profiles, sources


def _load_public_tissue_profiles(
    stage3_bundle_path: Path, public_profiles_path: Path | None = None,
) -> tuple[dict[str, TissueExpressionProfile], tuple[str, ...]]:
    if not stage3_bundle_path.is_file():
        raise FileNotFoundError(f"Required stage3_bundle_path not found: {stage3_bundle_path}")
    payload = json.loads(stage3_bundle_path.read_text(encoding="utf-8"))
    raw_profs = payload.get("structural_profiles", [])
    items = list(raw_profs.values()) if isinstance(raw_profs, Mapping) else list(raw_profs)
    profiles: dict[str, TissueExpressionProfile] = {}
    for pr in items:
        if not isinstance(pr, Mapping):
            continue
        gid = str(pr.get("gene_id", "")).strip()
        sym = str(pr.get("gene_symbol", "") or gid).strip()
        if not gid or not sym:
            continue
        hpa_comps = pr.get("hpa_compartments") or ()
        is_ubiq = bool(len(hpa_comps) >= 2) if isinstance(hpa_comps, Sequence) else False
        profiles[gid] = TissueExpressionProfile(gid, sym, 0.0, 0, "", is_ubiq, None, None, False)
    sources = ["stage3_bundle_hpa"]
    if public_profiles_path is not None:
        ext_profiles, ext_sources = _load_optional_public_profiles(public_profiles_path)
        profiles.update(ext_profiles)
        sources.extend(ext_sources)
    return profiles, tuple(sources)


def _parse_gtf_protein_coding_exon(ln: str) -> tuple[str, str, str, str, Literal["+", "-"], int, int] | None:
    if not ln or ln[0] == "#":
        return None
    parts = ln.split("\t", 9)
    if len(parts) < 9 or parts[2] != "exon":
        return None
    attrs = parts[8]
    m_tt = _RE_GTF_TTYPE.search(attrs)
    if m_tt is None or m_tt.group(1) != "protein_coding":
        return None
    m_t, m_g = _RE_GTF_TID.search(attrs), _RE_GTF_GID.search(attrs)
    if m_t is None or m_g is None:
        return None
    tid, gid = m_t.group(1).strip(), m_g.group(1).strip()
    m_gn = _RE_GTF_GNAME.search(attrs)
    gsym = m_gn.group(1).strip() if m_gn is not None else strip_ensembl_version(gid)
    strand: Literal["+", "-"] = "-" if parts[6].strip() == "-" else "+"
    return tid, gid, gsym, parts[0].strip(), strand, int(parts[3]), int(parts[4])


def _collect_gencode_multiexon_targets(
    gencode_gtf_gz: Path, *, max_windows: int,
) -> dict[str, tuple[str, str, str, Literal["+", "-"], int, int]]:
    if not gencode_gtf_gz.is_file():
        raise FileNotFoundError(f"GENCODE v44 GTF not found: {gencode_gtf_gz}")
    tx_meta: dict[str, tuple[str, str, str, Literal["+", "-"]]] = {}
    tx_exons: dict[str, list[tuple[int, int]]] = defaultdict(list)
    seen_genes: set[str] = set()
    target_limit = max(max_windows * 2, 64)

    with gzip.open(gencode_gtf_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for ln in fh:
            parsed = _parse_gtf_protein_coding_exon(ln)
            if parsed is None:
                continue
            tid, gid, gsym, chrom, strand, start_1, end_1 = parsed
            if tid not in tx_meta:
                if gid in seen_genes:
                    continue
                if len(seen_genes) >= target_limit:
                    break
                seen_genes.add(gid)
                tx_meta[tid] = (gid, gsym, chrom, strand)
            tx_exons[tid].append((start_1, end_1))

    targets: dict[str, tuple[str, str, str, Literal["+", "-"], int, int]] = {}
    for tid, (gid, gsym, chrom, strand) in tx_meta.items():
        if len(exons := tx_exons[tid]) < 2:
            continue
        e0_start, e0_end = sorted(exons, key=lambda pair: pair[0], reverse=(strand == "-"))[0]
        jpos_tx = e0_end - e0_start + 1
        if jpos_tx >= 20:
            targets[tid] = (gid, gsym, chrom, strand, e0_end if strand == "+" else e0_start, jpos_tx)
    return targets


def _build_gencode_splice_window(
    tid: str,
    seq_chunks: Sequence[str],
    meta: tuple[str, str, str, Literal["+", "-"], int, int],
    half_window_bp: int,
    window_index: int,
) -> SpliceSiteWindow | None:
    full_seq = "".join(seq_chunks).upper().replace("U", "T")
    gid, gsym, chrom, strand, site_pos, jpos_tx = meta
    if jpos_tx - half_window_bp < 0 or jpos_tx + half_window_bp > len(full_seq):
        return None
    raw_win = full_seq[jpos_tx - half_window_bp : jpos_tx + half_window_bp]
    win_seq = "".join(ch if ch in {"A", "C", "G", "T", "N"} else "N" for ch in raw_win)
    if len(win_seq) < 2 * half_window_bp:
        return None
    site_type: Literal["donor_5ss", "acceptor_3ss"] = "donor_5ss" if window_index % 2 == 0 else "acceptor_3ss"
    return SpliceSiteWindow(tid, gid, gsym, chrom, strand, site_pos, site_type, win_seq)


def _extract_gencode_splice_windows(
    gencode_gtf_gz: Path, gencode_transcripts_fa_gz: Path, *, max_windows: int = 128, half_window_bp: int = 30,
) -> tuple[SpliceSiteWindow, ...]:
    if not gencode_transcripts_fa_gz.is_file():
        raise FileNotFoundError(f"GENCODE v44 transcripts FASTA not found: {gencode_transcripts_fa_gz}")
    targets = _collect_gencode_multiexon_targets(gencode_gtf_gz, max_windows=max_windows)
    if not targets:
        raise ValueError(f"No multi-exon protein-coding junctions found in {gencode_gtf_gz}")

    windows: list[SpliceSiteWindow] = []
    cur_tid: str | None = None
    seq_chunks: list[str] = []
    with gzip.open(gencode_transcripts_fa_gz, "rt", encoding="utf-8", errors="replace") as fh:
        for raw_ln in fh:
            if not (ln := raw_ln.strip()):
                continue
            if ln.startswith(">"):
                if cur_tid is not None and (w := _build_gencode_splice_window(cur_tid, seq_chunks, targets[cur_tid], half_window_bp, len(windows))):
                    windows.append(w)
                if len(windows) >= max_windows:
                    break
                header_tid = ln[1:].split("|", 1)[0].split()[0].strip()
                cur_tid = header_tid if header_tid in targets else None
                seq_chunks = []
            elif cur_tid is not None:
                seq_chunks.append(ln)
    if cur_tid is not None and len(windows) < max_windows:
        if w := _build_gencode_splice_window(cur_tid, seq_chunks, targets[cur_tid], half_window_bp, len(windows)):
            windows.append(w)
    if not windows:
        raise ValueError(f"Failed to extract GENCODE v44 splice windows from {gencode_transcripts_fa_gz}")
    return tuple(windows)


def _build_safety_screener(cfg: Mapping[str, Any], paths: Mapping[str, Path | None]) -> tuple[MultiTissueSafetyScreener, tuple[str, ...]]:
    sc = cfg["safety"]
    s_cfg = SafetyScreeningConfig(
        int(sc["max_mismatches"]), int(sc["splice_proximity_bp"]), bool(sc["hard_block_zero_mm_offtarget"]),
        bool(sc["hard_block_constrained_1mm_splice"]), float(sc["loeuf_constraint_cutoff"]), float(sc["pli_constraint_cutoff"]),
        float(sc["gtex_expression_tpm_cutoff"]), float(sc["max_allowed_hazard_score"]),
        float(sc["gc_min"]), float(sc["gc_max"]), int(sc["max_homopolymer_run"]),
    )
    stage3_p, gtf_p, fa_p = paths["stage3_bundle_path"], paths["gencode_gtf_gz"], paths["gencode_transcripts_fa_gz"]
    assert stage3_p is not None and gtf_p is not None and fa_p is not None
    profiles, profile_sources = _load_public_tissue_profiles(stage3_p, paths.get("public_safety_profiles_json"))
    windows = _extract_gencode_splice_windows(
        gtf_p, fa_p, max_windows=int(sc.get("max_gencode_splice_windows", 128)), half_window_bp=int(sc.get("splice_window_half_bp", 30))
    )
    return MultiTissueSafetyScreener(tissue_profiles=profiles, splice_windows=windows, config=s_cfg), (*profile_sources, "gencode_v44_gtf_fasta")


def _compute_dev_oligo_safety_fallback(flank_seqs: Sequence[str]) -> tuple[bool, float]:
    if not flank_seqs or len(seq := str(flank_seqs[0])[:20].upper()) < 15:
        return True, 0.0
    gc = (seq.count("G") + seq.count("C")) / float(len(seq))
    max_run, cur = 1, 1
    for a, b in zip(seq, seq[1:], strict=False):
        cur = (cur + 1) if a == b else 1
        max_run = max(max_run, cur)
    penalty = (0.5 if (gc < 0.30 or gc > 0.72) else 0.0) + (0.5 if max_run >= 5 else 0.0) + (0.5 if "GGGG" in seq else 0.0)
    return penalty < 1.0, penalty


def _classify_dev_bucket(row: Mapping[str, Any], train_chroms: frozenset[str], h6_chroms: frozenset[str]) -> str | None:
    if not (row.get("has_seq_window") and row.get("has_flashzoi") and row.get("chrom")):
        return None
    split, chrom = str(row["split"]), str(row["chrom"])
    if split == "val" and chrom in train_chroms:
        return "train"
    if split == "val" and chrom in h6_chroms:
        return "h6"
    return "k562" if split == "transport" else None


def _build_dev_candidate_record(
    r: Mapping[str, Any], npz: Any, k_iso_matrix: np.ndarray, gid_to_kidx: Mapping[str, int], screener: MultiTissueSafetyScreener | None,
) -> tuple[StericCandidateRecord, CandidateSafetyReport | None]:
    rid = str(r["rec_id"])
    p_ctrl, p_trt = np.asarray(npz[f"{rid}__p_ctrl"], dtype=np.float64), np.asarray(npz[f"{rid}__p_trt"], dtype=np.float64)
    dom, ptc = np.asarray(npz[f"{rid}__domain_retention"], dtype=np.float64), np.asarray(npz[f"{rid}__is_ptc_nmd"], dtype=np.float64)
    u = dom * (1.0 - ptc)
    if float(np.max(u) - np.min(u)) < 1e-6:
        u = np.zeros_like(p_ctrl)
        u[0] = 1.0
    else:
        u = u / (float(np.max(u)) + 1e-12)

    flanks = tuple(str(s) for s in (r.get("flank_seqs") or ())[:4])
    srep = screener.screen_candidate(rid, str(r["gene_id"]), _extract_valid_oligo_seq(flanks)) if screener is not None else None
    eligible, safety_pen = (srep.safety_eligible, srep.safety_penalty) if srep is not None else _compute_dev_oligo_safety_fallback(flanks)
    k_idx = gid_to_kidx.get(str(r["gene_id"]), -1)
    k_deg, k_max = (float(np.sum(k_iso_matrix[k_idx])), float(np.max(k_iso_matrix[k_idx]))) if k_idx >= 0 else (0.0, 0.0)

    rec = StericCandidateRecord(
        rid, str(r["gene_id"]), str(r["chrom"]), str(r.get("perturbation_id", r["rbp_symbol"])), str(r["rbp_symbol"]), str(r["cell_context"]),
        u, p_ctrl, np.asarray(npz[f"{rid}__p_zero_fb"], dtype=np.float64), np.asarray(npz[f"{rid}__p_static_comp"], dtype=np.float64),
        np.asarray(npz[f"{rid}__p_dynamic"], dtype=np.float64), np.asarray(npz[f"{rid}__anchor_logits"], dtype=np.float64),
        np.asarray(npz[f"{rid}__delta_eta"], dtype=np.float64), np.asarray(npz[f"{rid}__log_delta"], dtype=np.float64),
        np.asarray(npz[f"{rid}__log_synth"], dtype=np.float64), dom, ptc, float(r["gamma_m16"]), float(r["kd_log2fc"]),
        float(r["ident_weight"]), bool(r["is_nmd_exosome"]), k_deg, k_max, float(r["d2_ctrl"]), float(safety_pen), bool(eligible),
        None, flanks, np.asarray(npz[f"{rid}__flashzoi"], dtype=np.float64), float(np.dot(u, p_trt - p_ctrl)),
    )
    return rec, srep


def _load_dev_cache_splits(
    dev_cache_json: Path, dev_cache_npz: Path, *, train_chroms: frozenset[str], h6_chroms: frozenset[str],
    screener: MultiTissueSafetyScreener | None = None,
) -> tuple[list[StericCandidateRecord], list[StericCandidateRecord], list[StericCandidateRecord], tuple[CandidateSafetyReport, ...]]:
    meta = json.loads(dev_cache_json.read_text(encoding="utf-8"))
    npz = np.load(dev_cache_npz)
    k_iso_matrix = np.asarray(npz["k_iso_matrix"], dtype=np.float64)
    gid_to_kidx = {str(g): i for i, g in enumerate(meta["k_iso_gene_ids"])}
    buckets: dict[str, list[StericCandidateRecord]] = {"train": [], "h6": [], "k562": []}
    holdout_safety_reports: list[CandidateSafetyReport] = []
    for r in meta["records"]:
        if (bucket := _classify_dev_bucket(r, train_chroms, h6_chroms)) is None:
            continue
        rec, srep = _build_dev_candidate_record(r, npz, k_iso_matrix, gid_to_kidx, screener)
        buckets[bucket].append(rec)
        if bucket in ("h6", "k562") and srep is not None:
            holdout_safety_reports.append(srep)
    return buckets["train"], buckets["h6"], buckets["k562"], tuple(holdout_safety_reports)


def _outputs_to_reliability_inputs(
    outputs: Sequence[PlannerCandidateOutput], records: Sequence[StericCandidateRecord],
) -> list[CandidateReliabilityInput]:
    return [
        CandidateReliabilityInput(
            out.candidate_id, out.gene_id, out.raw_reliability_score, out.expected_rescue, out.epistemic_dispersion,
            out.headroom_up, out.d2_ctrl, out.safety_eligible, identifiability_weight=min(1.0, max(0.0, float(rec.ident_weight))),
        )
        for out, rec in zip(outputs, records, strict=True)
    ]


def _fit_planner_and_reliability(
    cfg: Mapping[str, Any], train_recs: Sequence[StericCandidateRecord],
) -> tuple[StericASOPlanner, CandidateReliabilityGate]:
    pc, rc, gc = cfg["planner"], cfg["reliability"], cfg["governance"]
    excl_chroms = frozenset(str(c) for c in gc.get("d037_excluded_train_chroms", D037_EXCLUDED_TRAIN_CHROMS))
    planner = StericASOPlanner(
        StericPlannerConfig(
            str(pc["ref_context"]), int(pc["n_cv_folds"]), float(pc["l2_reg"]), float(pc["pnorm_sharp_p"]),
            float(pc["safety_penalty_weight"]), float(pc["min_headroom"]), excl_chroms, int(pc["seed"]),
        )
    ).fit(train_recs)

    oof_rel, oof_disp, oof_hr, oof_d2, oof_exp = planner.oof_reference_statistics()
    hit_thresh = float(pc["hit_rescue_threshold"])
    oof_inputs = [
        CandidateReliabilityInput(
            rec.candidate_id, rec.gene_id, float(oof_rel[i]), float(oof_exp[i]), float(oof_disp[i]), float(oof_hr[i]),
            float(oof_d2[i]), bool(rec.safety_eligible), identifiability_weight=min(1.0, max(0.0, float(rec.ident_weight))),
        )
        for i, rec in enumerate(train_recs)
    ]
    oof_hits = [1.0 if float(rec.observed_rescue or 0.0) >= hit_thresh else 0.0 for rec in train_recs]
    rel_cfg = ReliabilityGateConfig(
        float(rc["min_headroom"]), float(rc["ood_d2_ceiling"]), float(rc["dispersion_penalty_weight"]),
        float(rc["d2_shift_penalty_weight"]), float(rc["epistemic_phys_z"]), float(rc["target_coverage"]),
        float(rc["high_conf_precision_target"]), float(rc["eb_prior_pool_size"]), float(rc["min_mad_scale"]),
        float(rc["max_scale_ratio"]), bool(rc["use_stage3_pava_calibration"]), int(rc["seed"]),
    )
    return planner, CandidateReliabilityGate(rel_cfg).fit_reference(oof_inputs, oof_hits, group_ids=[rec.chrom for rec in train_recs])


def _run_dev_holdout_preflight(
    *, cfg: Mapping[str, Any], planner: StericASOPlanner, gate: CandidateReliabilityGate,
    h6_recs: Sequence[StericCandidateRecord], k562_recs: Sequence[StericCandidateRecord],
) -> tuple[DevHoldoutPreflightMetrics, tuple[CandidateReliabilityDecision, ...]]:
    gc, hit_thresh = cfg["gate_gs5a"], float(cfg["planner"]["hit_rescue_threshold"])
    seed, n_boot = int(gc["seed"]), int(gc["n_bootstrap"])
    ev_recs, n_h6, n_k562 = [*h6_recs, *k562_recs], len(h6_recs), len(k562_recs)
    n_pooled = len(ev_recs)

    bundle = planner.predict_with_ablations(ev_recs, seed=seed)
    sc_dyn = np.asarray([o.score for o in bundle.dynamic], dtype=np.float64)
    sc_zfb = np.asarray([o.score for o in bundle.zero_feedback], dtype=np.float64)
    sc_sc = np.asarray([o.score for o in bundle.static_comp], dtype=np.float64)
    sc_shuf = np.asarray([o.score for o in bundle.feedback_sign_shuffled], dtype=np.float64)
    y_ev = np.asarray([float(r.observed_rescue or 0.0) for r in ev_recs], dtype=np.float64)
    hits_ev, chroms_ev = y_ev >= hit_thresh, [r.chrom for r in ev_recs]

    h6_dec, h6_sum = gate.decide(_outputs_to_reliability_inputs(bundle.dynamic[:n_h6], h6_recs))
    k562_dec, k562_sum = gate.decide(_outputs_to_reliability_inputs(bundle.dynamic[n_h6:], k562_recs))
    pooled_dec = (*h6_dec, *k562_dec)

    retained_mask = np.asarray([not d.abstain for d in pooled_dec], dtype=bool)
    pooled_cov = float(np.mean(retained_mask)) if n_pooled > 0 else 0.0
    pooled_ret_prec = float(np.mean(hits_ev[retained_mask])) if np.any(retained_mask) else 0.0
    d_zfb, d_zfb_lo = _paired_chrom_bootstrap_delta_rho(sc_dyn, sc_zfb, y_ev, chroms_ev, n_bootstrap=n_boot, seed=seed)
    d_sc, d_sc_lo = _paired_chrom_bootstrap_delta_rho(sc_dyn, sc_sc, y_ev, chroms_ev, n_bootstrap=n_boot, seed=seed + 1)
    d_shuf, d_shuf_lo = _paired_chrom_bootstrap_delta_rho(sc_dyn, sc_shuf, y_ev, chroms_ev, n_bootstrap=n_boot, seed=seed + 2)
    hard_ok = bool(h6_sum.hard_abstain_ok and k562_sum.hard_abstain_ok and all(((d.delta_j_low <= 0.0) == d.abstain) for d in pooled_dec))
    min_cov = float(gc["min_dev_holdout_coverage"])
    passed = all((pooled_cov >= min_cov, h6_sum.coverage >= min_cov, k562_sum.coverage >= min_cov, hard_ok, d_zfb_lo > 0.0, d_sc_lo > 0.0, d_shuf_lo > 0.0))
    return (
        DevHoldoutPreflightMetrics(
            "holdout_6chrom_val_plus_k562_transport", n_pooled, n_h6, n_k562, pooled_cov, float(h6_sum.coverage), float(k562_sum.coverage),
            pooled_ret_prec, _safe_spearman(sc_dyn, y_ev), _safe_spearman(sc_dyn[:n_h6], y_ev[:n_h6]), _safe_spearman(sc_dyn[n_h6:], y_ev[n_h6:]),
            d_zfb, d_zfb_lo, d_sc, d_sc_lo, d_shuf, d_shuf_lo, hard_ok, 0, passed,
        ),
        pooled_dec,
    )


# ---------------------------------------------------------------------------
# Single-Touch Blind Vault Loader & Evaluator (NEVER called under --dev-only)
# ---------------------------------------------------------------------------


def _resolve_contained_vault_path(sealed_vault_dir: Path, rel_name: str) -> Path:
    rel_p = Path(rel_name)
    if rel_p.is_absolute() or ".." in rel_p.parts:
        raise Stage5AGovernanceViolationError(f"Unsafe vault relative path outside sealed_vault_dir: {rel_name!r}")
    vault_root = sealed_vault_dir.resolve()
    resolved = (vault_root / rel_p).resolve()
    if not resolved.is_relative_to(vault_root):
        raise Stage5AGovernanceViolationError(f"Vault path escapes sealed_vault_dir: {rel_name!r} -> {resolved}")
    return resolved


def _verify_sealed_vault_integrity(manifest_path: Path, sealed_vault_dir: Path, expected_seal: str) -> tuple[str, str, frozenset[str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Blind vault manifest not found: {manifest_path}")
    manifest_sha = _sha256_file(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    vault_seal = str(manifest.get("vault_seal_sha256", "")).strip()
    if vault_seal != expected_seal:
        raise Stage5AGovernanceViolationError(f"Vault seal SHA-256 mismatch: manifest has {vault_seal!r}, expected {expected_seal!r}.")
    sealed_files = manifest.get("sealed_files_sha256", {})
    if not isinstance(sealed_files, Mapping) or not sealed_files:
        raise Stage5AGovernanceViolationError("Vault manifest missing sealed_files_sha256 inventory.")

    actual_hashes: dict[str, str] = {}
    for rel_name_raw, meta in sorted(sealed_files.items()):
        rel_name = str(rel_name_raw)
        resolved = _resolve_contained_vault_path(sealed_vault_dir, rel_name)
        if not resolved.is_file():
            raise Stage5AGovernanceViolationError(f"Sealed vault file missing: {resolved}")
        exp_hash = str(meta["sha256"]) if isinstance(meta, Mapping) else str(meta)
        act_hash = _sha256_file(resolved)
        if act_hash != exp_hash:
            raise Stage5AGovernanceViolationError(f"Sealed vault file integrity mismatch for {rel_name}: {act_hash} != {exp_hash}")
        actual_hashes[rel_name] = act_hash

    recomputed_seal = hashlib.sha256("\n".join(f"{k}:{actual_hashes[k]}" for k in sorted(actual_hashes)).encode("utf-8")).hexdigest()
    if recomputed_seal != expected_seal or recomputed_seal != vault_seal:
        raise Stage5AGovernanceViolationError(f"Recomputed vault seal mismatch: {recomputed_seal!r} != {expected_seal!r}")
    return recomputed_seal, manifest_sha, frozenset(actual_hashes.keys())


def _parse_strict_bool(val: Any) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        if (iv := int(val)) in (0, 1):
            return bool(iv)
        raise ValueError(f"Invalid integer boolean value: {val!r}")
    if isinstance(val, str):
        if not (s := val.strip().lower()):
            return None
        if s in {"true", "1", "yes"}:
            return True
        if s in {"false", "0", "no"}:
            return False
        raise ValueError(f"Invalid string boolean value: {val!r}")
    raise ValueError(f"Unsupported boolean value type {type(val).__name__}: {val!r}")


def _extract_tdp43_flag(mapping: Mapping[str, Any]) -> bool | None:
    for key in _TDP43_CONTROL_KEYS:
        if key in mapping and mapping[key] is not None:
            if (parsed := _parse_strict_bool(mapping[key])) is not None:
                return parsed
    return None


def _load_screen_rows(sealed_vault_dir: Path, stem: str, attested_files: frozenset[str]) -> tuple[list[dict[str, Any]], list[bool]]:
    json_rel, tsv_rel, meta_flags = f"{stem}.json", f"{stem}.tsv", []
    if json_rel in attested_files:
        payload = json.loads(_resolve_contained_vault_path(sealed_vault_dir, json_rel).read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return [dict(row) for row in payload if isinstance(row, Mapping)], meta_flags
        if isinstance(payload, Mapping):
            if (top_flag := _extract_tdp43_flag(payload)) is not None:
                meta_flags.append(top_flag)
            for key in ("oligos", "records", "rows", "data", "screen_records", "entries", "summary_by_oligo", "ed9b_primary_screen_summary"):
                val = payload.get(key)
                if isinstance(val, list) and val and isinstance(val[0], Mapping):
                    raw_rows = [dict(row) for row in val if isinstance(row, Mapping)]
                    if key == "ed9b_primary_screen_summary":
                        grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
                        for row in raw_rows:
                            if str(row.get("shrna", "")).strip() != "shTDP-43":
                                continue
                            grouped[(str(row.get("aso_name", "")).strip(), str(row.get("role", "")).strip())].append(row)
                        agg_rows: list[dict[str, Any]] = []
                        for (_, _), grp in grouped.items():
                            merged = dict(grp[0])
                            vals = [float(r["mean_pct_correct"]) for r in grp if r.get("mean_pct_correct") is not None]
                            if vals:
                                merged["mean_pct_correct"] = float(np.mean(vals))
                            agg_rows.append(merged)
                        return agg_rows, meta_flags
                    return raw_rows, meta_flags
    if tsv_rel in attested_files:
        with _resolve_contained_vault_path(sealed_vault_dir, tsv_rel).open("r", encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh, delimiter="\t")], meta_flags
    raise Stage5AGovernanceViolationError(f"Requested blind vault screen {stem!r} is not attested in sealed_files_sha256.")


def _first_field(row: Mapping[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    for k in keys:
        if k in row and row[k] is not None and str(row[k]).strip() != "":
            return row[k]
    return default


def _parse_float_opt(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _parse_int_opt(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fv = float(val)
        return int(fv) if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _is_control_row(row: Mapping[str, Any]) -> bool:
    for key in ("is_control", "is_non_targeting", "control"):
        if key in row and row[key] is not None:
            if (parsed := _parse_strict_bool(row[key])) is not None:
                return parsed
    role = str(_first_field(row, ("role", "oligo_type", "category", "condition_type", "class"), ""))
    if {tok for tok in _TOKEN_SPLIT_RE.split(role.lower()) if tok} & _CONTROL_ROLE_TOKENS:
        return True
    oid = str(_first_field(row, ("oligo_id", "aso_id", "name", "id"), ""))
    return bool({tok for tok in _TOKEN_SPLIT_RE.split(oid.lower()) if tok} & _CONTROL_ID_TOKENS)


def _parse_hit_flag(raw_hit: Any, eff: float) -> bool:
    if raw_hit is None:
        return eff > 0.0
    if isinstance(raw_hit, str):
        s = raw_hit.strip().lower()
        if s in {"hit", "active"}:
            return True
        if s in {"inactive", "non_hit", "nonhit"}:
            return False
    parsed = _parse_strict_bool(raw_hit)
    return eff > 0.0 if parsed is None else parsed


def _oligo_row_to_candidate_record(
    *, row: Mapping[str, Any], idx: int, gene_symbol: str, chrom: str, cell_context: str, screener: MultiTissueSafetyScreener,
) -> tuple[StericCandidateRecord, CandidateSafetyReport, int, int, float, bool]:
    oid = str(_first_field(row, ("oligo_id", "aso_id", "aso_name", "id", "name"), f"{gene_symbol}_oligo_{idx}")).strip()
    seq_raw = str(_first_field(row, ("sequence_5to3", "base_seq", "sequence", "aso_sequence", "oligo_seq", "seq"), "")).strip().upper()
    seq_clean = "".join(ch for ch in seq_raw.replace("U", "T") if ch in {"A", "C", "G", "T"})
    if len(seq_clean) < 10:
        raise ValueError(f"Blind vault row {oid!r} has missing or invalid oligo sequence ({seq_raw!r}).")
    start_1 = _parse_int_opt(_first_field(row, ("grch38_start_1based", "grch38_start", "start_1based", "start", "genomic_start", "pos_start")))
    end_1 = _parse_int_opt(_first_field(row, ("grch38_end_1based", "grch38_end", "end_1based", "end", "genomic_end", "pos_end")))
    if start_1 is None or end_1 is None or end_1 < start_1:
        raise ValueError(f"Blind vault row {oid!r} has missing or invalid genomic coordinates: ({start_1!r}, {end_1!r}).")
    eff = _parse_float_opt(_first_field(row, _EFFICACY_FIELDS))
    if eff is None:
        raise ValueError(f"Blind vault row {oid!r} has missing or non-finite efficacy metric.")
    is_hit = _parse_hit_flag(_first_field(row, ("is_hit", "active", "is_active", "hit")), eff)

    feats, srep = extract_steric_oligo_features(oid, gene_symbol, seq_clean), screener.screen_candidate(oid, gene_symbol, seq_clean)
    dg_sig = float(np.clip((-feats.duplex_dg_kcal / max(len(seq_clean) - 1, 1) - 1.1) / 1.2, -2.0, 2.0))
    steric_logit = 0.65 * dg_sig + 0.35 * float(np.clip(2.0 * (feats.local_accessibility - 0.5), -1.0, 1.0))
    p_ctrl, u = np.array([0.45, 0.55], dtype=np.float64), np.array([1.0, 0.0], dtype=np.float64)
    z0, de = np.log(p_ctrl), np.array([steric_logit, -steric_logit], dtype=np.float64)
    p_zfb, p_sc, p_dyn = (np.exp(z0 + s * de) / float(np.sum(np.exp(z0 + s * de))) for s in (0.5, 0.75, 1.0))

    rec = StericCandidateRecord(
        oid, gene_symbol, chrom, f"ASO_{gene_symbol}", "TARDBP" if gene_symbol == "UNC13A" else "PTBP1", cell_context,
        u, p_ctrl, p_zfb, p_sc, p_dyn, z0, de, np.array([0.0, 0.8]), np.array([0.0, 0.0]), np.array([1.0, 0.0]),
        np.array([0.0, 1.0]), 1.0, -1.0, 1.0, False, 1.0, 0.5, 1.0, srep.safety_penalty, srep.safety_eligible, feats, (), None, eff,
    )
    return rec, srep, start_1, end_1, eff, is_hit


def _collect_blind_panel_group(
    panel_specs: Sequence[tuple[str, str, str, str]], sealed_vault_dir: Path, attested_files: frozenset[str],
    screener: MultiTissueSafetyScreener, *, is_keuss: bool,
) -> tuple[list[StericCandidateRecord], list[CandidateSafetyReport], list[int], list[float], list[bool], list[int], list[float], bool | None, list[str]]:
    all_recs, all_sreps, all_starts, all_effs, all_hits = [], [], [], [], []
    max_pack_global, nt_effs, tdp43_flags, sample_ids = [], [], [], []
    for stem, gene_symbol, chrom, cell_ctx in panel_specs:
        rows, meta_flags = _load_screen_rows(sealed_vault_dir, stem, attested_files)
        if is_keuss:
            tdp43_flags.extend(meta_flags)
        p_starts, p_ends, offset = [], [], len(all_recs)
        for idx, row in enumerate(rows):
            if is_keuss and (row_flag := _extract_tdp43_flag(row)) is not None:
                tdp43_flags.append(row_flag)
            if _is_control_row(row):
                if (c_eff := _parse_float_opt(_first_field(row, _EFFICACY_FIELDS))) is not None:
                    nt_effs.append(c_eff)
                continue
            rec, srep, s1, e1, eff, is_hit = _oligo_row_to_candidate_record(
                row=row, idx=idx, gene_symbol=gene_symbol, chrom=chrom, cell_context=cell_ctx, screener=screener
            )
            all_recs.append(rec)
            all_sreps.append(srep)
            all_starts.append(s1)
            all_effs.append(eff)
            all_hits.append(is_hit)
            p_starts.append(s1)
            p_ends.append(e1)
            sample_ids.append(rec.candidate_id)
        max_pack_global.extend(offset + li for li in deduplicate_tiling_max_packing(p_starts, p_ends))
    return all_recs, all_sreps, all_starts, all_effs, all_hits, max_pack_global, nt_effs, (all(tdp43_flags) if tdp43_flags else None), sample_ids


def _compute_dedup_fisher_and_holm(sc_dyn: np.ndarray, hits_arr: np.ndarray, pack_idx: np.ndarray) -> tuple[float | None, float | None]:
    if (n_pack := int(pack_idx.size)) < 2:
        return None, None
    pack_scores, pack_hits = sc_dyn[pack_idx], hits_arr[pack_idx]
    top_mask = np.zeros(n_pack, dtype=bool)
    top_mask[np.argsort(-pack_scores, kind="mergesort")[: max(1, int(math.floor(0.25 * n_pack)))]] = True
    table = [
        [int(np.sum(top_mask & pack_hits)), int(np.sum(top_mask & (~pack_hits)))],
        [int(np.sum((~top_mask) & pack_hits)), int(np.sum((~top_mask) & (~pack_hits)))],
    ]
    one_sided_p = float(fisher_exact(table, alternative="greater").pvalue)
    return one_sided_p, float(compute_holm_adjusted_pvalues((one_sided_p,))[0])


def _evaluate_blind_cohort_group(
    *, cohort_name: str, panel_specs: Sequence[tuple[str, str, str, str]], sealed_vault_dir: Path, attested_files: frozenset[str],
    planner: StericASOPlanner, gate: CandidateReliabilityGate, screener: MultiTissueSafetyScreener, cfg: Mapping[str, Any], is_keuss: bool,
) -> tuple[BlindCohortEvalMetrics, list[CandidateSafetyReport], list[str], set[str]]:
    gc, seed = cfg["gate_gs5a"], int(cfg["gate_gs5a"]["seed"])
    all_recs, all_sreps, all_starts, all_effs, all_hits, max_pack_global, nt_effs, tdp43_ctrl_ok, sample_ids = (
        _collect_blind_panel_group(panel_specs, sealed_vault_dir, attested_files, screener, is_keuss=is_keuss)
    )
    if not all_recs:
        raise ValueError(f"No targeting oligos loaded for blind cohort {cohort_name!r}.")
    y_arr, hits_arr = np.asarray(all_effs, dtype=np.float64), np.asarray(all_hits, dtype=bool)
    if int(np.sum(hits_arr)) in (0, len(all_hits)):
        hits_arr = y_arr >= float(np.quantile(y_arr, 0.75))

    bundle = planner.predict_with_ablations(all_recs, seed=seed)
    sc_dyn, sc_sc, sc_zfb, sc_shuf, sc_rand = (
        np.asarray([o.score for o in seq], dtype=np.float64)
        for seq in (bundle.dynamic, bundle.static_comp, bundle.zero_feedback, bundle.feedback_sign_shuffled, bundle.random_tiling)
    )
    rel_in = _outputs_to_reliability_inputs(bundle.dynamic, all_recs)
    decisions, rel_summary = gate.decide(rel_in)
    rel_metrics = evaluate_reliability_gate(
        cohort_name, decisions, y_arr.tolist(), [bool(h) for h in hits_arr],
        summary=rel_summary, permutation_max_abs_diff=audit_reliability_permutation_invariance(gate, rel_in, seed=seed),
    )

    pack_idx = np.asarray(max_pack_global, dtype=np.int64)
    one_sided_p, holm_p = (None, None) if is_keuss else _compute_dedup_fisher_and_holm(sc_dyn, hits_arr, pack_idx)
    spatial_p: float | None = None
    nt_delta: float | None = None
    if is_keuss:
        spatial_p = _spatial_block_permutation_p(
            sc_dyn, y_arr, all_starts, block_size_nt=18, n_permutations=int(gc["n_spatial_permutations"]), seed=seed
        )
        if nt_effs:
            k_top = max(1, int(math.floor(0.25 * len(y_arr))))
            nt_delta = float(np.mean(y_arr[np.argsort(-sc_dyn, kind="mergesort")[:k_top]])) - float(np.mean(nt_effs))

    cohort_metrics = BlindCohortEvalMetrics(
        cohort_name, len(all_recs), int(pack_idx.size), one_sided_p, holm_p,
        _safe_spearman(sc_dyn, y_arr), _safe_spearman(sc_sc, y_arr), _safe_spearman(sc_zfb, y_arr),
        _safe_spearman(sc_shuf, y_arr), _safe_spearman(sc_rand, y_arr),
        _precision_at_frac(sc_dyn, hits_arr.astype(np.float64), 0.25), _precision_at_frac(sc_rand, hits_arr.astype(np.float64), 0.25),
        spatial_p, nt_delta, tdp43_ctrl_ok, rel_metrics,
    )
    return cohort_metrics, all_sreps, sample_ids, {d.candidate_id for d in decisions if not d.abstain}


def _run_unblind_vault_eval(
    *, manifest_path: Path, sealed_dir: Path, expected_seal_sha: str, planner: StericASOPlanner,
    gate: CandidateReliabilityGate, screener: MultiTissueSafetyScreener, cfg: Mapping[str, Any],
    dev_safety_reports: Sequence[CandidateSafetyReport], dev_retained_ids: frozenset[str],
) -> tuple[str, dict[str, BlindCohortEvalMetrics], MultiTissueSafetySummary, SingleTouchTestReceipt]:
    vault_seal_verified, manifest_sha, attested_files = _verify_sealed_vault_integrity(manifest_path, sealed_dir, expected_seal_sha)
    lim_metrics, lim_sreps, lim_sids, lim_retained = _evaluate_blind_cohort_group(
        cohort_name="Lim2020_TANGO_3gene_MOE18_pooled",
        panel_specs=(
            ("lim2020_pcca_moe18_walk_screen", "PCCA", "chr13", "HEK293"),
            ("lim2020_cd274_moe18_walk_screen", "CD274", "chr9", "HEK293"),
            ("lim2020_syngap1_moe18_walk_screen", "SYNGAP1", "chr6", "HEK293"),
        ),
        sealed_vault_dir=sealed_dir, attested_files=attested_files, planner=planner, gate=gate, screener=screener, cfg=cfg, is_keuss=False,
    )
    keuss_metrics, keuss_sreps, keuss_sids, keuss_retained = _evaluate_blind_cohort_group(
        cohort_name="Keuss2026_UNC13A_MOE18_walk",
        panel_specs=(("keuss2026_unc13a_moe18_walk_screen", "UNC13A", "chr19", "SH-SY5Y"),),
        sealed_vault_dir=sealed_dir, attested_files=attested_files, planner=planner, gate=gate, screener=screener, cfg=cfg, is_keuss=True,
    )
    blind_cohorts = {"Lim2020_TANGO_3gene_MOE18_pooled": lim_metrics, "Keuss2026_UNC13A_MOE18_walk": keuss_metrics}
    safety_summary = screener.summarize_screening(
        (*dev_safety_reports, *lim_sreps, *keuss_sreps),
        retained_candidate_ids=frozenset(dev_retained_ids | lim_retained | keuss_retained),
    )
    utc_now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    eval_sample_ids = tuple(sorted(set(lim_sids + keuss_sids)))
    receipt_body: dict[str, object] = {
        "schema_version": 1, "evaluated_utc": utc_now, "checkpoint_path": str(sealed_dir),
        "checkpoint_sha256": vault_seal_verified, "manifest_sha256": manifest_sha,
        "test_sample_ids": list(eval_sample_ids), "test_gene_count": 4, "confirmation_locked_touched": False,
    }
    receipt = SingleTouchTestReceipt(
        1, utc_now, str(sealed_dir), vault_seal_verified, manifest_sha, eval_sample_ids, 4, False, _canonical_json_sha256(receipt_body)
    )
    return vault_seal_verified, blind_cohorts, safety_summary, receipt


def _write_receipt_no_overwrite(receipt: SingleTouchTestReceipt, receipt_path: Path) -> Path:
    if receipt_path.exists():
        raise Stage5ASingleTouchGuardError(f"Stage5ASingleTouchGuardError: refusing to overwrite existing receipt at {receipt_path}")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(_to_json_clean(receipt), indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(dir=str(receipt_path.parent), prefix=f".{receipt_path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(encoded)
            fh.flush()
            os.fsync(fh.fileno())
        try:
            os.link(tmp_path, receipt_path)
        except FileExistsError as exc:
            raise Stage5ASingleTouchGuardError(f"Stage5ASingleTouchGuardError: refusing to overwrite existing receipt at {receipt_path}") from exc
        tmp_path.unlink(missing_ok=True)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return receipt_path


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="M18A Stage 5A Gate G-S5A Evaluator (--dev-only / --unblind-vault).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M18A Stage 5A TOML config.")
    mode_grp = ap.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--dev-only", action="store_true", help="Run anti-Goodhart dev-holdout preflight (0 vault reads).")
    mode_grp.add_argument("--unblind-vault", action="store_true", help="Run single-touch blind steric vault evaluation.")
    ap.add_argument("--output-json", "--output", dest="output_json", type=Path, default=None, help="Optional report JSON path.")
    ap.add_argument("--data-root", type=Path, default=None, help="Optional fallback root directory for data assets.")
    ap.add_argument("--dev-cache-dir", type=Path, default=None, help="Optional override directory for m18a_dev_cache.{json,npz}.")
    return ap.parse_args(argv)


def _load_and_validate_config(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], EvalModeGS5A, Path, Path, dict[str, Path | None]]:
    with _resolve_path(args.config, args.data_root).open("rb") as fh:
        cfg = tomllib.load(fh)
    gov_c, out_c = cfg["governance"], cfg["outputs"]
    eval_mode: EvalModeGS5A = "dev_only" if args.dev_only else "single_touch_unblind"
    gov_ok = (
        gov_c.get("allow_training_on_eval_only_outputs") is False
        and gov_c.get("forbid_gse245324_local") is True
        and gov_c.get("forbid_k562_treated_in_fit") is True
    )
    if not gov_ok:
        raise Stage5AGovernanceViolationError("Governance config invariant violated in TOML.")

    out_key = "dev_preflight_report_path" if eval_mode == "dev_only" else "unblind_report_path"
    if args.output_json is not None:
        out_path = args.output_json if args.output_json.is_absolute() else _REPO_ROOT / args.output_json
    else:
        out_path = _REPO_ROOT / str(out_c[out_key])
    receipt_path = _REPO_ROOT / str(out_c["unblind_receipt_path"])
    if eval_mode == "single_touch_unblind" and (out_path.exists() or receipt_path.exists()):
        raise Stage5ASingleTouchGuardError(f"Refusing to overwrite existing single-touch output/receipt: {out_path} / {receipt_path}")

    paths: dict[str, Path | None] = {
        str(k): (None if k == "public_safety_profiles_json" and not str(raw_v).strip() else _resolve_path(str(raw_v).strip(), args.data_root))
        for k, raw_v in cfg["paths"].items()
    }
    if args.dev_cache_dir is not None:
        cache_dir = args.dev_cache_dir if args.dev_cache_dir.is_absolute() else (_REPO_ROOT / args.dev_cache_dir)
        paths["dev_cache_json"], paths["dev_cache_npz"] = cache_dir / "m18a_dev_cache.json", cache_dir / "m18a_dev_cache.npz"
    return cfg, eval_mode, out_path, receipt_path, paths


def _build_gate_config(cfg: Mapping[str, Any]) -> GateGS5AConfig:
    gc = cfg["gate_gs5a"]
    return GateGS5AConfig(
        float(gc["max_rel_l2"]), float(gc["max_swap_err"]), float(gc["max_flux_err"]), float(gc["max_null_diff"]),
        float(gc["min_dev_holdout_coverage"]), float(gc["min_blind_coverage"]), float(gc["d045_high_conf_precision_target"]),
        float(gc["max_lim2020_holm_fisher_p"]), int(gc["min_lim2020_n_max_pack"]),
        int(gc["n_bootstrap"]), int(gc["n_spatial_permutations"]), int(gc["seed"]),
    )


def _build_governance_audit(
    *, gov_c: Mapping[str, Any], ast_audit: Any, planner: StericASOPlanner, d037_shortlist_in_fit: int,
    paths: Mapping[str, Path | None], vault_seal_verified: str, expected_seal_sha: str,
) -> Stage5AGovernanceAudit:
    actual_bench, expected_bench = benchmark.source_hash(), str(gov_c["expected_benchmark_source_hash"]).strip()
    gse24_touched = any(tok in str(p).lower() for p in paths.values() if p is not None for tok in _GSE245324_TOKENS)
    total_d037 = int(planner.d037_chrom_rows_in_fit) + int(d037_shortlist_in_fit)
    passed = all((
        ast_audit.passed, not bool(gov_c["allow_training_on_eval_only_outputs"]), total_d037 == 0, not gse24_touched,
        planner.k562_treated_rows_in_fit == 0, bool(gov_c["lim2020_cd274_chr9_blind_eval_only"]),
        actual_bench == expected_bench, vault_seal_verified == expected_seal_sha,
    ))
    return Stage5AGovernanceAudit(
        ast_audit, bool(gov_c["allow_training_on_eval_only_outputs"]), total_d037, gse24_touched,
        int(planner.k562_treated_rows_in_fit), bool(gov_c["lim2020_cd274_chr9_blind_eval_only"]),
        actual_bench, expected_bench, vault_seal_verified, expected_seal_sha, passed,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg, eval_mode, out_path, receipt_path, paths = _load_and_validate_config(args)
    gov_c = cfg["governance"]

    manifest_path = paths["vault_manifest_json"]
    assert manifest_path is not None
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Outcome-blind vault manifest not found: {manifest_path}")
    manifest_seal_sha = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("vault_seal_sha256", "")).strip()
    expected_seal_sha = str(gov_c["expected_vault_seal_sha256"]).strip()

    ast_audit = audit_zero_leakage_ast(
        [_resolve_path(p) for p in gov_c["audited_stage5_modules"]],
        banned_tokens=tuple(str(t) for t in gov_c["eval_only_blocked_models"]),
    )
    cis_audit = _run_cis_adapter_audit(cfg)
    screener, safety_sources = _build_safety_screener(cfg, paths)

    dev_json_p, dev_npz_p, m2_shortlist_p = paths["dev_cache_json"], paths["dev_cache_npz"], paths["m2_shortlist_tsv"]
    assert dev_json_p is not None and dev_npz_p is not None and m2_shortlist_p is not None
    d037_shortlist = frozenset(strip_ensembl_version(g) for g in load_d037_reporting_genes(m2_shortlist_p))
    train_recs, h6_recs, k562_recs, dev_safety_reports = _load_dev_cache_splits(
        dev_json_p, dev_npz_p,
        train_chroms=frozenset(str(c) for c in cfg["planner"]["dev_train_chroms"]),
        h6_chroms=frozenset(str(c) for c in cfg["planner"]["holdout_6_chroms"]),
        screener=screener,
    )
    d037_shortlist_in_fit = sum(1 for r in train_recs if strip_ensembl_version(r.gene_id) in d037_shortlist)

    planner, gate = _fit_planner_and_reliability(cfg, train_recs)
    dev_preflight, dev_decisions = _run_dev_holdout_preflight(cfg=cfg, planner=planner, gate=gate, h6_recs=h6_recs, k562_recs=k562_recs)
    dev_retained_ids = frozenset(d.candidate_id for d in dev_decisions if not d.abstain)

    if eval_mode == "dev_only":
        vault_seal_verified, blind_cohorts, test_receipt = manifest_seal_sha, {}, None
        safety_summary = screener.summarize_screening(dev_safety_reports, retained_candidate_ids=dev_retained_ids)
    else:
        sealed_dir = paths["sealed_vault_dir"]
        assert sealed_dir is not None
        vault_seal_verified, blind_cohorts, safety_summary, test_receipt = _run_unblind_vault_eval(
            manifest_path=manifest_path, sealed_dir=sealed_dir, expected_seal_sha=expected_seal_sha, planner=planner,
            gate=gate, screener=screener, cfg=cfg, dev_safety_reports=dev_safety_reports, dev_retained_ids=dev_retained_ids,
        )

    gov_audit = _build_governance_audit(
        gov_c=gov_c, ast_audit=ast_audit, planner=planner, d037_shortlist_in_fit=d037_shortlist_in_fit,
        paths=paths, vault_seal_verified=vault_seal_verified, expected_seal_sha=expected_seal_sha,
    )
    report = evaluate_gate_gs5a(
        eval_mode=eval_mode, cis_adapter_audit=cis_audit, dev_holdout_preflight=dev_preflight, blind_cohorts=blind_cohorts,
        safety_summary=safety_summary, governance_audit=gov_audit,
        alphagenome_posthoc=AlphaGenomePostHocComparison(
            "EVAL_ONLY_NEVER_TRAIN", "NOT_RUN", 0,
            ("Post-hoc eval-only AlphaGenome Atlas AVI audit deferred (zero usage inside planner/search).",),
        ),
        test_receipt=test_receipt, cfg=_build_gate_config(cfg),
        notes=(
            f"config_path={args.config}", f"eval_mode={eval_mode}", f"n_train_records={planner.n_train_records}",
            f"dev_vault_reads_count={dev_preflight.vault_reads_count}", f"data_sources_used={','.join(safety_sources)}",
            f"d037_shortlist_genes_checked={len(d037_shortlist)}",
        ),
    )

    written_report = write_single_touch_gs5a_report(report, out_path)
    written_receipt = _write_receipt_no_overwrite(test_receipt, receipt_path) if (eval_mode == "single_touch_unblind" and test_receipt is not None) else None
    print(
        json.dumps(
            {
                "eval_mode": report.eval_mode, "overall_status": report.overall_status,
                "subgate_statuses": dict(report.subgate_statuses), "output_path": str(written_report),
                "receipt_path": str(written_receipt) if written_receipt is not None else None,
                "receipt_sha256": report.test_receipt.receipt_sha256 if report.test_receipt else None,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
