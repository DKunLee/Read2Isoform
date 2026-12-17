#!/usr/bin/env python3
"""M14.6 Stage 2-D Aligned Corpus, Diagonal Identifiability, KD Efficacy & K562 Transport Builder (`M14.6-T3`).

Rebuilds the Stage 2-D aligned perturbation corpus strictly from cached local files (ZERO downloads):
  1. Loads cached M14.5 `train`/`val`/`test` compact `.tsv.gz` tables from `inputs.m145_corpus_dir`.
  2. Builds `train_dataset` with `build_aligned_stage2_dataset(..., restore_diagonal_identifiability=True)`
     and extracts the single canonical `train`-defined transcript vocabulary (`extract_train_transcript_vocab`).
  3. Rebuilds `val_dataset`, `test_dataset`, and held-out `K562` overlapping-RBP `transport_dataset`
     (from cached `experiments_index.json` + local `quant_tsvs`, zero downloads) strictly aligned
     to `fixed_vocab` (`0` scrambled genes verified via `verify_transcript_vocab_alignment`).
  4. Restores native diagonal-RSEM identifiability (`> 200` identifiable `test` genes) while leaving
     ambiguous/long-read `ker G` / `kappa_design` exclusions untouched.
  5. Extracts leak-free empirical RBP knockdown efficacy (`kd_efficacy.json`) and assay-split
     `Delta J` supervision summaries.
  6. Enforces `0` `D037` leaks, `0` `K562` samples in `train`/`val`, and passes
     `audit_multi_axis_disjointness`, emitting `aligned_vocab.json`, `kd_efficacy.json`,
     `{train,val,test,transport}.tsv.gz`, and `corpus_manifest.json` under `data/m146_stage2d/corpus/`.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from m14_prepare_features import (  # noqa: E402
    atomic_write_json,
    canonical_json_sha256,
    filter_dataset_d037_chromosomes,
    load_d037_locked_chrom_base_genes,
    load_toml_config,
    resolve_cli_path,
)
from m145_build_perturb_corpus import (  # noqa: E402
    _parse_corpus_tsv_by_cohort,
    assert_control_bound_anchors,
    build_encode_corpus_config,
    build_multi_axis_policy,
    save_corpus_split_tsv_gz,
    verify_m145_governance,
)

from read2iso.stage1r.bench import SplitRole  # noqa: E402
from read2iso.stage1r.capture_v2 import strip_ensembl_version  # noqa: E402
from read2iso.stage1r.observation_v2 import PlatformType  # noqa: E402
from read2iso.stage1r.store import compute_file_sha256  # noqa: E402
from read2iso.stage2 import OpenWeightLicenseRegistry, SplitGuardMode, Stage2Dataset, Stage2SplitGuard  # noqa: E402
from read2iso.stage2.encode_perturb import (  # noqa: E402
    EncodeCorpusBuildConfig,
    EncodeExperimentRecord,
    EncodeQuantFileSpec,
    audit_multi_axis_disjointness,
    infer_rbp_moa_family,
    normalize_rbp_symbol,
)
from read2iso.stage2.features import merge_stage2_datasets  # noqa: E402
from read2iso.stage2.rebuild_corpus import (  # noqa: E402
    REBUILD_CORPUS_SCHEMA_VERSION,
    IdentifiabilityRepairSummary,
    KdEfficacyRecord,
    TranscriptVocabMap,
    TransportSplitSummary,
    _parse_gene_expression_tsv,
    build_aligned_stage2_dataset,
    classify_sample_assay_supervision,
    extract_empirical_kd_efficacy,
    extract_train_transcript_vocab,
    partition_k562_transport_experiments,
    verify_transcript_vocab_alignment,
)

DEFAULT_CONFIG_PATH = Path("configs/m146_stage2d.toml")
_ENCSR_REP_RE = re.compile(r"(ENCSR[0-9A-Za-z]+)_rep([0-9]+)")
_GTF_GENE_ID_RE = re.compile(r'gene_id "([^"]+)"')
_GTF_GENE_NAME_RE = re.compile(r'gene_name "([^"]+)"')
_KD_PSEUDOCOUNT_TPM: float = 1.0


# ---------------------------------------------------------------------------
# Reusable Stage 2-D Governance, Vocab, KD Efficacy & Aligned Corpus Loaders
# ---------------------------------------------------------------------------


def verify_m146_governance(
    cfg: Mapping[str, Any],
    manifest_path: Path,
    *,
    allow_test_role: bool = False,
) -> tuple[OpenWeightLicenseRegistry, Stage2SplitGuard, dict[str, Any]]:
    """Verify `D037`/`D038` open-weight licensing and `Stage2SplitGuard` for Stage 2-D."""
    gov = cfg["governance"]
    if str(gov.get("alphagenome_usage_policy", "")) != "EVAL_ONLY_NEVER_TRAIN":
        raise ValueError("governance.alphagenome_usage_policy must be 'EVAL_ONLY_NEVER_TRAIN'")
    return verify_m145_governance(cfg, manifest_path, allow_test_role=allow_test_role)


def save_aligned_vocab(vocab: TranscriptVocabMap, output_path: Path) -> str:
    """Atomically write `aligned_vocab.json` and return file SHA-256."""
    payload = {
        "schema_version": vocab.schema_version,
        "n_genes": vocab.n_genes,
        "vocab_sha256": vocab.vocab_sha256,
        "transcripts_by_gene": {gid: list(txs) for gid, txs in sorted(vocab.transcripts_by_gene.items())},
    }
    atomic_write_json(output_path, payload)
    return compute_file_sha256(output_path)


def load_aligned_vocab(vocab_path: Path) -> TranscriptVocabMap:
    """Reload `aligned_vocab.json` into a verified `TranscriptVocabMap`."""
    if not vocab_path.is_file():
        raise FileNotFoundError(f"Aligned vocabulary file not found: {vocab_path}")
    raw = json.loads(vocab_path.read_text(encoding="utf-8"))
    tx_map = {str(gid): tuple(str(tx) for tx in txs) for gid, txs in raw["transcripts_by_gene"].items()}
    return TranscriptVocabMap(
        schema_version=int(raw["schema_version"]),
        transcripts_by_gene=tx_map,
        n_genes=int(raw["n_genes"]),
        vocab_sha256=str(raw["vocab_sha256"]),
    )


def save_kd_efficacy_json(records_by_split: Mapping[str, Mapping[str, KdEfficacyRecord]], output_path: Path) -> str:
    """Atomically write `kd_efficacy.json` with per-split and merged `KdEfficacyRecord`s."""
    merged: dict[str, dict[str, Any]] = {}
    by_split_summary: dict[str, dict[str, Any]] = {}
    for split_name, rec_map in sorted(records_by_split.items()):
        n_total = len(rec_map)
        n_ctrl = sum(1 for r in rec_map.values() if r.is_control)
        n_emp = sum(1 for r in rec_map.values() if (not r.is_control) and r.is_empirical)
        n_treated = n_total - n_ctrl
        scores = [r.kd_efficacy_score for r in rec_map.values() if not r.is_control]
        by_split_summary[split_name] = {
            "n_samples": n_total,
            "n_controls": n_ctrl,
            "n_treated": n_treated,
            "n_treated_empirical": n_emp,
            "mean_treated_kd_efficacy": float(np.mean(scores)) if scores else 0.0,
        }
        for sid, rec in sorted(rec_map.items()):
            merged[sid] = asdict(rec)

    payload = {
        "schema_version": REBUILD_CORPUS_SCHEMA_VERSION,
        "summary_by_split": by_split_summary,
        "n_total_records": len(merged),
        "records": merged,
    }
    atomic_write_json(output_path, payload)
    return compute_file_sha256(output_path)


def load_kd_efficacy_records(kd_path: Path) -> dict[str, KdEfficacyRecord]:
    """Reload `kd_efficacy.json` into `sample_id -> KdEfficacyRecord`."""
    if not kd_path.is_file():
        raise FileNotFoundError(f"KD efficacy JSON not found: {kd_path}")
    raw = json.loads(kd_path.read_text(encoding="utf-8"))
    out: dict[str, KdEfficacyRecord] = {}
    for sid, rec in raw.get("records", {}).items():
        out[str(sid)] = KdEfficacyRecord(
            sample_id=str(rec["sample_id"]),
            perturbation_id=str(rec["perturbation_id"]),
            cell_context=str(rec["cell_context"]),
            is_control=bool(rec["is_control"]),
            target_gene_id=None if rec.get("target_gene_id") is None else str(rec["target_gene_id"]),
            treated_tpm=None if rec.get("treated_tpm") is None else float(rec["treated_tpm"]),
            basal_ctrl_tpm=float(rec["basal_ctrl_tpm"]),
            kd_log2fc=float(rec["kd_log2fc"]),
            kd_efficacy_score=float(rec["kd_efficacy_score"]),
            is_empirical=bool(rec["is_empirical"]),
        )
    return out


def _merge_repair_summaries(summaries: Sequence[IdentifiabilityRepairSummary]) -> IdentifiabilityRepairSummary:
    return IdentifiabilityRepairSummary(
        n_total_samples=sum(s.n_total_samples for s in summaries),
        n_previously_identifiable=sum(s.n_previously_identifiable for s in summaries),
        n_restored_diagonal=sum(s.n_restored_diagonal for s in summaries),
        n_remaining_ambiguous_unidentifiable=sum(s.n_remaining_ambiguous_unidentifiable for s in summaries),
        n_identifiable_genes_before=max((s.n_identifiable_genes_before for s in summaries), default=0),
        n_identifiable_genes_after=max((s.n_identifiable_genes_after for s in summaries), default=0),
    )


def _fast_parse_rsem_file_worker(
    task: tuple[str, frozenset[str], frozenset[str]],
) -> tuple[str, dict[str, dict[str, float]], dict[str, float]]:
    """Fast single-pass filtered RSEM parser returning `(path_str, tx_counts, gene_expr)`."""
    path_str, wanted_tx_genes, wanted_expr_genes = task
    path = Path(path_str)
    opener = gzip.open if path.suffix == ".gz" else Path.open
    tx_counts: dict[str, dict[str, float]] = {}
    gene_expr: dict[str, float] = {}
    with opener(path, mode="rt", encoding="utf-8") as fh:
        header_line = ""
        for raw in fh:
            s = raw.strip()
            if s and not s.startswith("#"):
                header_line = s
                break
        if not header_line:
            raise ValueError(f"Empty RSEM quantification TSV: {path}")
        cols = [c.strip().strip('"').lower() for c in header_line.split("\t")]
        idx_tx = cols.index("transcript_id") if "transcript_id" in cols else 0
        idx_gene = cols.index("gene_id") if "gene_id" in cols else 1
        idx_count = cols.index("expected_count") if "expected_count" in cols else (4 if len(cols) > 4 else -1)
        idx_expr = -1
        for cand in ("tpm", "fpkm", "expected_count", "est_counts", "count"):
            if cand in cols:
                idx_expr = cols.index(cand)
                break
        min_cols = max(idx_tx, idx_gene, idx_count, idx_expr) + 1
        for line_no, raw in enumerate(fh, start=2):
            if not raw or raw[0] == "#" or raw[0] == "\n":
                continue
            parts = raw.rstrip("\r\n").split("\t")
            if len(parts) < min_cols:
                raise ValueError(f"Malformed row at line {line_no} in {path}: expected >= {min_cols} cols")
            raw_gid = parts[idx_gene].strip().strip('"')
            base_gid = raw_gid.split(".", 1)[0] if raw_gid.startswith("ENS") and "." in raw_gid else raw_gid
            want_tx = base_gid in wanted_tx_genes
            want_ex = base_gid in wanted_expr_genes
            if not want_tx and not want_ex:
                continue
            if want_tx and idx_count >= 0:
                cnt = float(parts[idx_count])
                if cnt >= 1e-9:
                    raw_tx = parts[idx_tx].strip().strip('"')
                    base_tx = raw_tx.split(".", 1)[0] if raw_tx.startswith("ENS") and "." in raw_tx else raw_tx
                    gmap = tx_counts.get(base_gid)
                    if gmap is None:
                        tx_counts[base_gid] = {base_tx: cnt}
                    else:
                        gmap[base_tx] = gmap.get(base_tx, 0.0) + cnt
            if want_ex and idx_expr >= 0:
                val = float(parts[idx_expr])
                gene_expr[base_gid] = gene_expr.get(base_gid, 0.0) + val
    return path_str, tx_counts, gene_expr


def _parallel_parse_rsem_files(
    paths: Sequence[Path],
    *,
    wanted_tx_genes: frozenset[str],
    wanted_expr_genes: frozenset[str],
) -> tuple[dict[Path, dict[str, dict[str, float]]], dict[Path, dict[str, float]]]:
    """Parse unique RSEM TSV files in parallel, returning per-path `(tx_counts, gene_expr)`."""
    unique_paths = sorted({p for p in paths if p.is_file()}, key=lambda p: str(p))
    if not unique_paths:
        return {}, {}
    tasks = [(str(p), wanted_tx_genes, wanted_expr_genes) for p in unique_paths]
    tx_out: dict[Path, dict[str, dict[str, float]]] = {}
    ex_out: dict[Path, dict[str, float]] = {}
    n_workers = min(8, os.cpu_count() or 4, len(tasks))
    if n_workers <= 1 or len(tasks) < 4:
        for t in tasks:
            p_str, tx_c, g_ex = _fast_parse_rsem_file_worker(t)
            tx_out[Path(p_str)] = tx_c
            ex_out[Path(p_str)] = g_ex
        return tx_out, ex_out
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for p_str, tx_c, g_ex in pool.map(_fast_parse_rsem_file_worker, tasks, chunksize=8):
            tx_out[Path(p_str)] = tx_c
            ex_out[Path(p_str)] = g_ex
    return tx_out, ex_out


def _build_exp_rep_to_quant_path(
    experiments: Sequence[EncodeExperimentRecord],
    local_quants: Mapping[str, Path],
    *,
    max_replicates: int,
) -> dict[tuple[str, int], Path]:
    return {
        (exp.experiment_accession, int(spec.biological_replicate)): local_quants[spec.accession]
        for exp in experiments
        for spec in _select_cached_rep_specs(exp, local_quants, max_replicates=max_replicates)
    }


def _rehydrate_encode_cohort_counts(
    cohort_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
    *,
    fixed_vocab: TranscriptVocabMap,
    exp_rep_to_path: Mapping[tuple[str, int], Path],
) -> dict[str, dict[str, dict[str, float]]]:
    """Re-extract exact un-truncated RSEM counts for `fixed_vocab` genes from local ENCODE quant TSVs."""
    sid_to_path: dict[str, Path] = {}
    for sid in cohort_counts:
        m = _ENCSR_REP_RE.search(str(sid))
        if m is not None:
            qpath = exp_rep_to_path.get((m.group(1), int(m.group(2))))
            if qpath is not None and qpath.is_file():
                sid_to_path[str(sid)] = qpath
    if not sid_to_path:
        return _canonicalize_cohort_tx_ids(cohort_counts)
    wanted_genes = frozenset(strip_ensembl_version(g) for g in fixed_vocab.transcripts_by_gene)
    parsed_tx, _ = _parallel_parse_rsem_files(
        list(sid_to_path.values()),
        wanted_tx_genes=wanted_genes,
        wanted_expr_genes=frozenset(),
    )
    out = _canonicalize_cohort_tx_ids(cohort_counts)
    for sid, qpath in sid_to_path.items():
        fresh = parsed_tx.get(qpath)
        if fresh:
            merged_genes = dict(out[sid])
            for gid, tx_map in fresh.items():
                if gid in fixed_vocab.transcripts_by_gene:
                    merged_genes[gid] = tx_map
            out[sid] = merged_genes
    return out


def _canonicalize_cohort_tx_ids(
    cohort_counts: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    """Canonicalize Ensembl `.version` suffixes on transcript IDs across cohorts (summing duplicates)."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for sid, gene_map in cohort_counts.items():
        g_out: dict[str, dict[str, float]] = {}
        for gid, tx_map in gene_map.items():
            t_out: dict[str, float] = {}
            for tx_id, count in tx_map.items():
                base_tx = strip_ensembl_version(str(tx_id))
                t_out[base_tx] = t_out.get(base_tx, 0.0) + float(count)
            g_out[str(gid)] = t_out
        out[str(sid)] = g_out
    return out


def load_aligned_corpus_split_tsv_gz(
    tsv_gz_path: Path,
    *,
    role: SplitRole,
    mode: SplitGuardMode,
    split_guard: Stage2SplitGuard,
    build_cfg: EncodeCorpusBuildConfig,
    fixed_vocab: TranscriptVocabMap | None = None,
    gtf_path: Path | None = None,
    restore_diagonal_identifiability: bool = True,
    exp_rep_to_path: Mapping[tuple[str, int], Path] | None = None,
) -> tuple[Stage2Dataset, IdentifiabilityRepairSummary]:
    """Load a persisted compact `.tsv.gz` split strictly aligned to `fixed_vocab` with diagonal repair."""
    if not tsv_gz_path.is_file():
        raise FileNotFoundError(f"Corpus split table not found: {tsv_gz_path}")
    split_guard.assert_roles_allowed(frozenset({role}), mode=mode)

    counts_by_cohort, meta_by_cohort, genes_by_cohort, plat_by_cohort = _parse_corpus_tsv_by_cohort(tsv_gz_path, role=role)
    datasets: list[Stage2Dataset] = []
    summaries: list[IdentifiabilityRepairSummary] = []
    active_vocab: TranscriptVocabMap | None = fixed_vocab
    accumulated_tx_by_gene: dict[str, tuple[str, ...]] = (
        dict(fixed_vocab.transcripts_by_gene) if fixed_vocab is not None else {}
    )

    for cohort_id in sorted(counts_by_cohort.keys()):
        selected_genes = sorted(genes_by_cohort[cohort_id])
        if fixed_vocab is not None:
            vocab_set = set(fixed_vocab.transcripts_by_gene.keys())
            selected_genes = [g for g in selected_genes if g in vocab_set] or selected_genes
        if fixed_vocab is not None and exp_rep_to_path:
            canonical_counts = _rehydrate_encode_cohort_counts(
                counts_by_cohort[cohort_id],
                fixed_vocab=fixed_vocab,
                exp_rep_to_path=exp_rep_to_path,
            )
            # Include all vocab genes present after rehydration
            rehydrated_genes = {g for gmap in canonical_counts.values() for g in gmap if g in fixed_vocab.transcripts_by_gene}
            if rehydrated_genes:
                selected_genes = sorted(rehydrated_genes)
        else:
            canonical_counts = _canonicalize_cohort_tx_ids(counts_by_cohort[cohort_id])
        ds, repair = build_aligned_stage2_dataset(
            canonical_counts,
            meta_by_cohort[cohort_id],
            selected_gene_ids=selected_genes,
            split_guard=split_guard,
            allowed_roles=frozenset({role}),
            mode=mode,
            fixed_vocab=active_vocab,
            cohort_id=cohort_id,
            platform=plat_by_cohort[cohort_id],
            config=build_cfg,
            restore_diagonal_identifiability=restore_diagonal_identifiability,
        )
        if len(ds) > 0:
            datasets.append(ds)
            summaries.append(repair)
            if fixed_vocab is None:
                cohort_vocab = extract_train_transcript_vocab(ds)
                for gid, tx_tuple in cohort_vocab.transcripts_by_gene.items():
                    accumulated_tx_by_gene.setdefault(gid, tx_tuple)
                ordered_tx = {gid: accumulated_tx_by_gene[gid] for gid in sorted(accumulated_tx_by_gene)}
                active_vocab = TranscriptVocabMap(
                    schema_version=REBUILD_CORPUS_SCHEMA_VERSION,
                    transcripts_by_gene=ordered_tx,
                    n_genes=len(ordered_tx),
                    vocab_sha256=canonical_json_sha256({gid: list(txs) for gid, txs in ordered_tx.items()}),
                )

    if not datasets:
        raise RuntimeError(f"Reloading {tsv_gz_path} produced zero valid Stage 2 samples.")
    merged = merge_stage2_datasets(datasets, split_guard=split_guard) if len(datasets) > 1 else datasets[0]
    if gtf_path is not None and gtf_path.is_file():
        merged, _ = filter_dataset_d037_chromosomes(merged, gtf_path, split_guard)
    if build_cfg.bind_control_anchors:
        assert_control_bound_anchors(merged, split_label=role)
    if fixed_vocab is not None:
        ok, bad_genes = verify_transcript_vocab_alignment(merged, fixed_vocab)
        if not ok:
            raise ValueError(f"Scrambled genes detected in {tsv_gz_path}: {bad_genes[:10]}")
    return merged, _merge_repair_summaries(summaries)


# ---------------------------------------------------------------------------
# Local Cached ENCODE Index, Transport Builder & Empirical KD Efficacy Helpers
# ---------------------------------------------------------------------------


def _load_cached_encode_experiments(index_path: Path) -> tuple[EncodeExperimentRecord, ...]:
    if not index_path.is_file():
        raise FileNotFoundError(f"Cached ENCODE experiments_index.json not found: {index_path}")
    raw = json.loads(index_path.read_text(encoding="utf-8"))
    records: list[EncodeExperimentRecord] = []
    for item in raw.get("records", ()):
        qfiles = tuple(
            EncodeQuantFileSpec(
                accession=str(q["accession"]),
                experiment_accession=str(q["experiment_accession"]),
                href=str(q["href"]),
                biological_replicate=int(q["biological_replicate"]),
                output_type=str(q["output_type"]),
                assembly=str(q["assembly"]),
                md5sum=None if q.get("md5sum") is None else str(q["md5sum"]),
            )
            for q in item.get("quant_files", ())
        )
        records.append(
            EncodeExperimentRecord(
                experiment_accession=str(item["experiment_accession"]),
                biosample=str(item["biosample"]),
                assay_title=str(item["assay_title"]),
                target_rbp=str(item["target_rbp"]),
                is_control=bool(item["is_control"]),
                control_experiment_accessions=tuple(str(c) for c in item.get("control_experiment_accessions", ())),
                lab=str(item.get("lab", "ENCODE")),
                quant_files=qfiles,
            )
        )
    return tuple(records)


def _index_local_quant_files(quant_dir: Path) -> dict[str, Path]:
    if not quant_dir.is_dir():
        return {}
    out: dict[str, Path] = {}
    for entry in sorted(quant_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_file():
            continue
        name = entry.name
        if name.endswith(".tsv.gz"):
            out[name[:-7]] = entry
        elif name.endswith(".tsv"):
            out[name[:-4]] = entry
    return out


def _select_cached_rep_specs(
    exp: EncodeExperimentRecord,
    local_quants: Mapping[str, Path],
    *,
    max_replicates: int,
) -> list[EncodeQuantFileSpec]:
    by_rep: dict[int, list[EncodeQuantFileSpec]] = defaultdict(list)
    for spec in exp.quant_files:
        if spec.accession in local_quants:
            by_rep[int(spec.biological_replicate)].append(spec)
    return [sorted(by_rep[rep], key=lambda s: s.accession)[0] for rep in sorted(by_rep.keys())[: max(1, max_replicates)]]


def _collect_transport_counts_and_meta(
    *,
    transport_exps: Sequence[EncodeExperimentRecord],
    controls_by_acc: Mapping[str, EncodeExperimentRecord],
    fallback_ctrls: Sequence[EncodeExperimentRecord],
    local_quants: Mapping[str, Path],
    allowed_genes: set[str],
    locked_base_genes: frozenset[str],
    max_replicates: int,
    cohort_id: str,
    platform: PlatformType,
) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, dict[str, object]]]:
    sample_counts: dict[str, dict[str, dict[str, float]]] = {}
    sample_meta: dict[str, dict[str, object]] = {}
    needed_ctrls: dict[str, EncodeExperimentRecord] = {}
    active_exps: list[tuple[EncodeExperimentRecord, list[EncodeQuantFileSpec], EncodeExperimentRecord]] = []
    needed_paths: list[Path] = []

    for exp in transport_exps:
        rep_specs = _select_cached_rep_specs(exp, local_quants, max_replicates=max_replicates)
        matched_ctrl = next((controls_by_acc[c] for c in exp.control_experiment_accessions if c in controls_by_acc), None)
        if matched_ctrl is None and fallback_ctrls:
            matched_ctrl = fallback_ctrls[0]
        if not rep_specs or matched_ctrl is None:
            continue
        active_exps.append((exp, rep_specs, matched_ctrl))
        needed_ctrls[matched_ctrl.experiment_accession] = matched_ctrl
        for spec in rep_specs:
            if spec.accession in local_quants:
                needed_paths.append(local_quants[spec.accession])

    for ctrl in needed_ctrls.values():
        for spec in _select_cached_rep_specs(ctrl, local_quants, max_replicates=max_replicates):
            if spec.accession in local_quants:
                needed_paths.append(local_quants[spec.accession])

    wanted_genes = frozenset(g for g in allowed_genes if strip_ensembl_version(g) not in locked_base_genes)
    parsed_tx_by_path, _ = _parallel_parse_rsem_files(
        needed_paths,
        wanted_tx_genes=wanted_genes,
        wanted_expr_genes=frozenset(),
    )

    for exp, rep_specs, matched_ctrl in active_exps:
        norm_rbp = normalize_rbp_symbol(exp.target_rbp)
        batch_id = f"encode_ctrl:{matched_ctrl.experiment_accession}"
        for spec in rep_specs:
            qpath = local_quants.get(spec.accession)
            gene_map = parsed_tx_by_path.get(qpath) if qpath is not None else None
            if not gene_map:
                continue
            sid = f"encode_transport_{exp.experiment_accession}_rep{spec.biological_replicate}"
            sample_counts[sid] = gene_map
            sample_meta[sid] = {
                "role": "test",
                "cohort_id": cohort_id,
                "cell_context": exp.biosample,
                "perturbation_id": f"{norm_rbp}_KD",
                "moa_family": infer_rbp_moa_family(norm_rbp, is_control=False),
                "platform": platform,
                "batch_id": batch_id,
                "is_control": False,
            }

    for ctrl_acc, ctrl in sorted(needed_ctrls.items()):
        for spec in _select_cached_rep_specs(ctrl, local_quants, max_replicates=max_replicates):
            qpath = local_quants.get(spec.accession)
            gene_map = parsed_tx_by_path.get(qpath) if qpath is not None else None
            if not gene_map:
                continue
            sid = f"encode_transport_{ctrl_acc}_rep{spec.biological_replicate}"
            sample_counts[sid] = gene_map
            sample_meta[sid] = {
                "role": "test",
                "cohort_id": cohort_id,
                "cell_context": ctrl.biosample,
                "perturbation_id": "non_targeting_control",
                "moa_family": "control",
                "platform": platform,
                "batch_id": f"encode_ctrl:{ctrl_acc}",
                "is_control": True,
            }
    return sample_counts, sample_meta


def _build_cached_k562_transport_dataset(
    *,
    experiments: Sequence[EncodeExperimentRecord],
    local_quants: Mapping[str, Path],
    train_rbps: frozenset[str],
    val_rbps: frozenset[str],
    disjoint_test_rbps: frozenset[str],
    policy: Any,
    vocab: TranscriptVocabMap,
    split_guard: Stage2SplitGuard,
    build_cfg: EncodeCorpusBuildConfig,
    gtf_path: Path | None,
    transport_cell_line: str,
    max_replicates: int,
    cohort_id: str,
    platform: PlatformType,
) -> tuple[Stage2Dataset | None, TransportSplitSummary, IdentifiabilityRepairSummary | None]:
    transport_exps, summary = partition_k562_transport_experiments(
        experiments,
        train_rbps=train_rbps,
        val_rbps=val_rbps,
        disjoint_test_rbps=disjoint_test_rbps,
        policy=policy,
        transport_cell_line=transport_cell_line,
    )
    if not transport_exps or not local_quants:
        return None, summary, None

    controls_by_acc: dict[str, EncodeExperimentRecord] = {}
    controls_by_bio: dict[str, list[EncodeExperimentRecord]] = defaultdict(list)
    for rec in experiments:
        if rec.is_control and _select_cached_rep_specs(rec, local_quants, max_replicates=max_replicates):
            controls_by_acc[rec.experiment_accession] = rec
            controls_by_bio[rec.biosample.strip().lower()].append(rec)

    allowed_genes = set(vocab.transcripts_by_gene.keys())
    locked_base_genes = (
        load_d037_locked_chrom_base_genes(gtf_path, split_guard)
        if (gtf_path is not None and gtf_path.is_file())
        else frozenset()
    )
    sample_counts, sample_meta = _collect_transport_counts_and_meta(
        transport_exps=transport_exps,
        controls_by_acc=controls_by_acc,
        fallback_ctrls=controls_by_bio.get(transport_cell_line.strip().lower(), []),
        local_quants=local_quants,
        allowed_genes=allowed_genes,
        locked_base_genes=locked_base_genes,
        max_replicates=max_replicates,
        cohort_id=cohort_id,
        platform=platform,
    )
    if not sample_counts:
        return None, summary, None

    transport_ds, repair = build_aligned_stage2_dataset(
        sample_counts,
        sample_meta,
        selected_gene_ids=sorted(allowed_genes),
        split_guard=split_guard,
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        fixed_vocab=vocab,
        cohort_id=cohort_id,
        platform=platform,
        config=build_cfg,
        restore_diagonal_identifiability=True,
    )
    if len(transport_ds) == 0:
        return None, summary, repair
    if gtf_path is not None and gtf_path.is_file():
        transport_ds, _ = filter_dataset_d037_chromosomes(transport_ds, gtf_path, split_guard)
    assert_control_bound_anchors(transport_ds, split_label="transport")
    return transport_ds, summary, repair


def _parse_gtf_symbol_to_gene_id(gtf_path: Path | None) -> dict[str, str]:
    if gtf_path is None or not gtf_path.is_file():
        return {}
    mapping: dict[str, str] = {}
    opener = gzip.open if gtf_path.suffix == ".gz" else Path.open
    with opener(gtf_path, mode="rt", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] != "gene":
                continue
            attrs = parts[8]
            m_gid = _GTF_GENE_ID_RE.search(attrs)
            m_sym = _GTF_GENE_NAME_RE.search(attrs)
            if m_gid is not None and m_sym is not None:
                gid = strip_ensembl_version(m_gid.group(1).strip())
                sym = m_sym.group(1).strip().upper()
                mapping.setdefault(sym, gid)
    return mapping


def _lookup_expr_gene(expr: Mapping[str, float], gene_id: str) -> float | None:
    if gene_id in expr:
        return float(expr[gene_id])
    base = strip_ensembl_version(gene_id)
    return float(expr[base]) if base in expr else None


def _compute_single_enriched_kd(
    sid: str,
    rec: KdEfficacyRecord,
    meta: tuple[str, str, str, bool],
    *,
    get_expr: Any,
    ctrl_by_batch: Mapping[str, list[str]],
    ctrl_by_ctx: Mapping[str, list[str]],
    symbol_to_gene_id: Mapping[str, str],
) -> KdEfficacyRecord:
    expr = get_expr(sid)
    if expr is None:
        return rec
    ctx, pert, batch_id, _ = meta
    tgt_gid = symbol_to_gene_id.get(normalize_rbp_symbol(pert)) or rec.target_gene_id
    if tgt_gid is None:
        return rec
    tr_tpm = _lookup_expr_gene(expr, tgt_gid)
    if tr_tpm is None:
        return rec
    ctrl_sids = ctrl_by_batch.get(batch_id) or ctrl_by_ctx.get(ctx) or []
    ctrl_vals = [
        val
        for csid in ctrl_sids
        if (cexpr := get_expr(csid)) is not None and (val := _lookup_expr_gene(cexpr, tgt_gid)) is not None
    ]
    if not ctrl_vals:
        return rec
    basal_tpm = float(np.mean(ctrl_vals))
    l2fc = float(math.log2((tr_tpm + _KD_PSEUDOCOUNT_TPM) / (basal_tpm + _KD_PSEUDOCOUNT_TPM)))
    eff = 0.0 if l2fc >= 0.0 else float(min(max(1.0 - (2.0**l2fc), 0.0), 1.0))
    return KdEfficacyRecord(
        sample_id=sid,
        perturbation_id=pert,
        cell_context=ctx,
        is_control=False,
        target_gene_id=tgt_gid,
        treated_tpm=tr_tpm,
        basal_ctrl_tpm=basal_tpm,
        kd_log2fc=l2fc,
        kd_efficacy_score=eff,
        is_empirical=True,
    )


def _enrich_encode_kd_efficacy(
    dataset: Stage2Dataset,
    base_records: Mapping[str, KdEfficacyRecord],
    *,
    experiments: Sequence[EncodeExperimentRecord],
    local_quants: Mapping[str, Path],
    symbol_to_gene_id: Mapping[str, str],
    max_replicates: int,
    shared_expr_cache: Mapping[Path, Mapping[str, float]] | None = None,
) -> dict[str, KdEfficacyRecord]:
    """Resolve `encode_<split>_<ENCSR>_rep<k>` sample IDs to cached `ENCFF*.tsv` for empirical KD log2FC."""
    exp_rep_to_path = _build_exp_rep_to_quant_path(experiments, local_quants, max_replicates=max_replicates)
    parsed_expr: dict[Path, Mapping[str, float]] = dict(shared_expr_cache) if shared_expr_cache is not None else {}

    def _get_expr(sid: str) -> Mapping[str, float] | None:
        m = _ENCSR_REP_RE.search(sid)
        if m is None:
            return None
        qpath = exp_rep_to_path.get((m.group(1), int(m.group(2))))
        if qpath is None:
            return None
        if qpath not in parsed_expr:
            parsed_expr[qpath] = _parse_gene_expression_tsv(qpath)
        return parsed_expr[qpath]

    ctrl_by_batch: dict[str, list[str]] = defaultdict(list)
    ctrl_by_ctx: dict[str, list[str]] = defaultdict(list)
    meta_by_sid: dict[str, tuple[str, str, str, bool]] = {}
    for s in dataset.samples:
        if s.sample_id not in meta_by_sid:
            meta_by_sid[s.sample_id] = (s.cell_context, s.perturbation_id, s.batch_id, s.is_control)
            if s.is_control:
                ctrl_by_batch[s.batch_id].append(s.sample_id)
                ctrl_by_ctx[s.cell_context].append(s.sample_id)

    return {
        sid: (
            rec
            if (rec.is_control or rec.is_empirical)
            else _compute_single_enriched_kd(
                sid,
                rec,
                meta_by_sid[sid],
                get_expr=_get_expr,
                ctrl_by_batch=ctrl_by_batch,
                ctrl_by_ctx=ctrl_by_ctx,
                symbol_to_gene_id=symbol_to_gene_id,
            )
        )
        for sid, rec in base_records.items()
    }


def _summarize_assay_supervision(dataset: Stage2Dataset, ec_cfg: Mapping[str, Any]) -> dict[str, Any]:
    sr_w = float(ec_cfg.get("short_read_delta_j_weight", 0.25))
    lr_w = float(ec_cfg.get("long_read_delta_j_weight", 1.0))
    min_p = float(ec_cfg.get("min_corner_prob", 0.01))
    n_lr = n_sr = n_active = 0
    for sample in dataset.samples:
        tag = classify_sample_assay_supervision(
            sample,
            short_read_delta_j_weight=sr_w,
            long_read_delta_j_weight=lr_w,
            min_corner_prob=min_p,
        )
        if tag.assay_mode == "long_read_phased":
            n_lr += 1
        else:
            n_sr += 1
        if tag.delta_j_supervision_weight > 0.0:
            n_active += 1
    return {
        "n_long_read_phased": n_lr,
        "n_short_read_diagonal": n_sr,
        "n_active_delta_j_samples": n_active,
    }


def _count_full_rank_identifiable_genes(dataset: Stage2Dataset) -> int:
    if dataset.contrast_pairs:
        return len(
            {
                p.gene_id
                for p in dataset.contrast_pairs
                if float(p.treated.identifiability_weight) > 0.0
                and int(p.treated.identifiability.nullspace_dim) == 0
                and float(p.control.identifiability_weight) > 0.0
                and int(p.control.identifiability.nullspace_dim) == 0
            }
        )
    return len(
        {
            s.gene_id
            for s in dataset.samples
            if float(s.identifiability_weight) > 0.0 and int(s.identifiability.nullspace_dim) == 0
        }
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M14.6 Stage 2-D Aligned Corpus & Transport Builder (local cache only).")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to configs/m146_stage2d.toml.")
    parser.add_argument("--m145-corpus-dir", type=Path, default=None, help="Override cached M14.5 corpus directory.")
    parser.add_argument("--encode-raw-dir", type=Path, default=None, help="Override cached M14.5 encode_raw directory.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Override output directory for M14.6 aligned corpus.")
    parser.add_argument("--manifest-path", type=Path, default=None, help="Override IsoPerturbBench v1 manifest path.")
    parser.add_argument("--gtf-path", type=Path, default=None, help="Override GENCODE v44 GTF path.")
    parser.add_argument("--skip-transport", action="store_true", help="Skip building held-out K562 Transport split.")
    parser.add_argument("--allow-low-power", action="store_true", help="Allow < min_identifiable_test_genes for smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Verify cached inputs & governance without writing files.")
    return parser.parse_args(argv)


def _extract_kd_all_splits(
    datasets: Mapping[str, Stage2Dataset | None],
    *,
    quant_tsvs_dir: Path,
    experiments: Sequence[EncodeExperimentRecord],
    local_quants: Mapping[str, Path],
    gtf_path: Path,
    ec_cfg: Mapping[str, Any],
) -> dict[str, dict[str, KdEfficacyRecord]]:
    symbol_to_gene_id = _parse_gtf_symbol_to_gene_id(gtf_path)
    nominal_l2fc = float(ec_cfg.get("nominal_kd_log2fc", -2.0))
    max_reps = int(ec_cfg.get("max_replicates_per_experiment", 2))
    shared_expr_cache: dict[Path, dict[str, float]] = {}
    if experiments and local_quants:
        exp_rep_to_path = _build_exp_rep_to_quant_path(experiments, local_quants, max_replicates=max_reps)
        wanted_target_genes: set[str] = set()
        needed_paths: list[Path] = []
        for ds in datasets.values():
            if ds is None:
                continue
            for s in ds.samples:
                m = _ENCSR_REP_RE.search(s.sample_id)
                if m is not None:
                    qpath = exp_rep_to_path.get((m.group(1), int(m.group(2))))
                    if qpath is not None:
                        needed_paths.append(qpath)
                if not s.is_control:
                    gid = symbol_to_gene_id.get(normalize_rbp_symbol(s.perturbation_id))
                    if gid is not None:
                        wanted_target_genes.add(strip_ensembl_version(gid))
        if needed_paths and wanted_target_genes:
            _, shared_expr_cache = _parallel_parse_rsem_files(
                needed_paths,
                wanted_tx_genes=frozenset(),
                wanted_expr_genes=frozenset(wanted_target_genes),
            )

    kd_by_split: dict[str, dict[str, KdEfficacyRecord]] = {}
    for label, ds in datasets.items():
        if ds is None:
            continue
        base_kd = extract_empirical_kd_efficacy(
            ds,
            quant_dir=quant_tsvs_dir if quant_tsvs_dir.is_dir() else None,
            symbol_to_gene_id=symbol_to_gene_id,
            nominal_kd_log2fc=nominal_l2fc,
        )
        kd_by_split[label] = (
            _enrich_encode_kd_efficacy(
                ds,
                base_kd,
                experiments=experiments,
                local_quants=local_quants,
                symbol_to_gene_id=symbol_to_gene_id,
                max_replicates=max_reps,
                shared_expr_cache=shared_expr_cache,
            )
            if experiments and local_quants
            else base_kd
        )
    return kd_by_split


def _persist_aligned_corpus_outputs(
    *,
    output_dir: Path,
    config_path: Path,
    gov_summary: Mapping[str, Any],
    vocab: TranscriptVocabMap,
    split_specs: Sequence[tuple[str, SplitRole, Stage2Dataset | None, IdentifiabilityRepairSummary | None]],
    scrambled_by_split: Mapping[str, list[str]],
    kd_by_split: Mapping[str, Mapping[str, KdEfficacyRecord]],
    transport_summary: TransportSplitSummary | None,
    split_audit: Any,
    identifiable_test_genes: int,
    min_test_genes: int,
    k562_train_val: Sequence[str],
    ec_cfg: Mapping[str, Any],
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_files: dict[str, dict[str, Any]] = {}
    for label, role, ds, repair in split_specs:
        if ds is None:
            split_files[label] = {"present": False, "n_samples": 0, "n_contrasts": 0, "n_genes": 0}
            continue
        out_tsv = output_dir / f"{label}.tsv.gz"
        sha = save_corpus_split_tsv_gz(ds, out_tsv, role=role)
        split_files[label] = {
            "present": True,
            "path": str(out_tsv),
            "sha256": sha,
            "n_samples": len(ds),
            "n_contrasts": len(ds.contrast_pairs),
            "n_genes": len(ds.gene_ids()),
            "n_identifiable_genes": _count_full_rank_identifiable_genes(ds),
            "scrambled_genes": len(scrambled_by_split[label]),
            "identifiability_repair": asdict(repair) if repair is not None else None,
            "assay_supervision": _summarize_assay_supervision(ds, ec_cfg),
        }

    vocab_path = output_dir / "aligned_vocab.json"
    vocab_file_sha = save_aligned_vocab(vocab, vocab_path)
    kd_path = output_dir / "kd_efficacy.json"
    kd_file_sha = save_kd_efficacy_json(kd_by_split, kd_path)

    manifest_body: dict[str, Any] = {
        "schema_version": REBUILD_CORPUS_SCHEMA_VERSION,
        "built_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "config_path": str(config_path),
        "zero_downloads": True,
        "governance": dict(gov_summary),
        "vocab": {"path": str(vocab_path), "file_sha256": vocab_file_sha, "vocab_sha256": vocab.vocab_sha256, "n_genes": vocab.n_genes},
        "kd_efficacy": {"path": str(kd_path), "file_sha256": kd_file_sha},
        "splits": split_files,
        "transport_summary": asdict(transport_summary) if transport_summary is not None else None,
        "multi_axis_split_audit": asdict(split_audit),
        "hygiene_checks": {
            "total_scrambled_genes": sum(len(v) for v in scrambled_by_split.values()),
            "identifiable_test_genes": identifiable_test_genes,
            "min_identifiable_test_genes": min_test_genes,
            "k562_in_train_or_val_count": len(k562_train_val),
            "d037_leaked_genes": list(split_audit.d037_leaked_genes),
        },
    }
    manifest_payload = {**manifest_body, "manifest_sha256": canonical_json_sha256(manifest_body)}
    manifest_out = output_dir / "corpus_manifest.json"
    atomic_write_json(manifest_out, manifest_payload)
    return {
        "status": "OK",
        "output_dir": str(output_dir),
        "vocab_sha256": vocab.vocab_sha256,
        "vocab_n_genes": vocab.n_genes,
        "total_scrambled_genes": manifest_body["hygiene_checks"]["total_scrambled_genes"],
        "identifiable_test_genes": identifiable_test_genes,
        "k562_in_train_or_val": len(k562_train_val),
        "transport_n_contrasts": split_files["transport"]["n_contrasts"],
        "manifest_path": str(manifest_out),
        "manifest_sha256": manifest_payload["manifest_sha256"],
    }


def _verify_all_splits_alignment(
    datasets_by_name: Mapping[str, Stage2Dataset | None],
    vocab: TranscriptVocabMap,
) -> dict[str, list[str]]:
    scrambled_by_split: dict[str, list[str]] = {}
    for label, ds in datasets_by_name.items():
        if ds is None:
            scrambled_by_split[label] = []
            continue
        ok, bad = verify_transcript_vocab_alignment(ds, vocab)
        scrambled_by_split[label] = list(bad)
        if not ok:
            raise AssertionError(f"Scrambled genes detected on {label}: {bad[:10]}")
    return scrambled_by_split


def _maybe_build_transport(
    *,
    skip_transport: bool,
    experiments: Sequence[EncodeExperimentRecord],
    local_quants: Mapping[str, Path],
    train_ds: Stage2Dataset,
    val_ds: Stage2Dataset,
    test_ds: Stage2Dataset,
    policy: Any,
    vocab: TranscriptVocabMap,
    split_guard: Stage2SplitGuard,
    build_cfg: EncodeCorpusBuildConfig,
    gtf_path: Path,
    ec_cfg: Mapping[str, Any],
) -> tuple[Stage2Dataset | None, TransportSplitSummary | None, IdentifiabilityRepairSummary | None]:
    if skip_transport or not experiments:
        return None, None, None
    return _build_cached_k562_transport_dataset(
        experiments=experiments,
        local_quants=local_quants,
        train_rbps=frozenset(normalize_rbp_symbol(s.perturbation_id) for s in train_ds.samples if not s.is_control),
        val_rbps=frozenset(normalize_rbp_symbol(s.perturbation_id) for s in val_ds.samples if not s.is_control),
        disjoint_test_rbps=frozenset(normalize_rbp_symbol(s.perturbation_id) for s in test_ds.samples if not s.is_control),
        policy=policy,
        vocab=vocab,
        split_guard=split_guard,
        build_cfg=build_cfg,
        gtf_path=gtf_path,
        transport_cell_line=str(ec_cfg.get("transport_cell_line", "K562")),
        max_replicates=int(ec_cfg.get("max_replicates_per_experiment", 2)),
        cohort_id=str(ec_cfg.get("encode_cohort_id", "encode_rbp_kd")),
        platform=str(ec_cfg.get("encode_platform", "ILLUMINA_SR")),  # type: ignore[arg-type]
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = load_toml_config(args.config)
    gov_cfg, inp_cfg, out_cfg, ec_cfg = cfg["governance"], cfg["inputs"], cfg["outputs"], cfg["encode_corpus"]

    manifest_path = resolve_cli_path(args.manifest_path, gov_cfg, "manifest_path", require_exists_if_override=True)
    gtf_path = resolve_cli_path(args.gtf_path, gov_cfg, "gtf_path", require_exists_if_override=True)
    m145_corpus_dir = resolve_cli_path(args.m145_corpus_dir, inp_cfg, "m145_corpus_dir", require_exists_if_override=True, expect_dir=True)
    encode_raw_dir = resolve_cli_path(args.encode_raw_dir, inp_cfg, "m145_encode_raw_dir", require_exists_if_override=True, expect_dir=True)
    output_dir = resolve_cli_path(args.output_dir, out_cfg, "corpus_dir")

    _, split_guard, gov_summary = verify_m146_governance(cfg, manifest_path, allow_test_role=True)
    policy = build_multi_axis_policy(cfg, min_train_rbps=1, min_val_rbps=1)
    build_cfg = build_encode_corpus_config(cfg)
    experiments_index_path = encode_raw_dir / "experiments_index.json"
    quant_tsvs_dir = encode_raw_dir / "quant_tsvs"

    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "m145_corpus_dir": str(m145_corpus_dir),
                    "m145_splits_present": {s: (m145_corpus_dir / f"{s}.tsv.gz").is_file() for s in ("train", "val", "test")},
                    "experiments_index_exists": experiments_index_path.is_file(),
                    "quant_tsvs_dir_exists": quant_tsvs_dir.is_dir(),
                    "output_dir": str(output_dir),
                    "governance": gov_summary,
                },
                sort_keys=True,
            )
        )
        return 0

    experiments = _load_cached_encode_experiments(experiments_index_path) if experiments_index_path.is_file() else ()
    local_quants = _index_local_quant_files(quant_tsvs_dir)
    exp_rep_to_path = (
        _build_exp_rep_to_quant_path(
            experiments,
            local_quants,
            max_replicates=int(ec_cfg.get("max_replicates_per_experiment", 2)),
        )
        if experiments and local_quants
        else None
    )

    restore_diag = bool(ec_cfg.get("restore_diagonal_identifiability", True))
    train_ds, train_repair = load_aligned_corpus_split_tsv_gz(
        m145_corpus_dir / "train.tsv.gz", role="train", mode="train", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=None, gtf_path=gtf_path, restore_diagonal_identifiability=restore_diag,
    )
    vocab = extract_train_transcript_vocab(train_ds)
    val_ds, val_repair = load_aligned_corpus_split_tsv_gz(
        m145_corpus_dir / "val.tsv.gz", role="val", mode="val", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=restore_diag,
        exp_rep_to_path=exp_rep_to_path,
    )
    test_ds, test_repair = load_aligned_corpus_split_tsv_gz(
        m145_corpus_dir / "test.tsv.gz", role="test", mode="eval_test", split_guard=split_guard,
        build_cfg=build_cfg, fixed_vocab=vocab, gtf_path=gtf_path, restore_diagonal_identifiability=restore_diag,
        exp_rep_to_path=exp_rep_to_path,
    )

    split_audit = audit_multi_axis_disjointness(train_ds, val_ds, test_ds, split_guard=split_guard, policy=policy)
    if not split_audit.passed:
        raise RuntimeError(f"Multi-axis disjointness audit FAILED: {list(split_audit.reasons)}")

    k562_train_val = sorted({s.sample_id for ds in (train_ds, val_ds) for s in ds.samples if s.cell_context.strip().upper() == "K562"})
    if k562_train_val:
        raise RuntimeError(f"K562 leak detected in train/val: {k562_train_val[:10]}")

    transport_ds, transport_summary, transport_repair = _maybe_build_transport(
        skip_transport=bool(args.skip_transport), experiments=experiments, local_quants=local_quants,
        train_ds=train_ds, val_ds=val_ds, test_ds=test_ds, policy=policy, vocab=vocab,
        split_guard=split_guard, build_cfg=build_cfg, gtf_path=gtf_path, ec_cfg=ec_cfg,
    )
    datasets_by_name: dict[str, Stage2Dataset | None] = {"train": train_ds, "val": val_ds, "test": test_ds, "transport": transport_ds}
    scrambled_by_split = _verify_all_splits_alignment(datasets_by_name, vocab)

    identifiable_test_genes = _count_full_rank_identifiable_genes(test_ds)
    min_test_genes = int(ec_cfg.get("min_identifiable_test_genes", 200))
    if not args.allow_low_power and identifiable_test_genes < min_test_genes:
        raise RuntimeError(f"Identifiable test gene count ({identifiable_test_genes}) < required minimum ({min_test_genes})")

    kd_by_split = _extract_kd_all_splits(
        datasets_by_name, quant_tsvs_dir=quant_tsvs_dir, experiments=experiments, local_quants=local_quants, gtf_path=gtf_path, ec_cfg=ec_cfg
    )
    summary = _persist_aligned_corpus_outputs(
        output_dir=output_dir, config_path=args.config, gov_summary=gov_summary, vocab=vocab,
        split_specs=(
            ("train", "train", train_ds, train_repair),
            ("val", "val", val_ds, val_repair),
            ("test", "test", test_ds, test_repair),
            ("transport", "test", transport_ds, transport_repair),
        ),
        scrambled_by_split=scrambled_by_split, kd_by_split=kd_by_split, transport_summary=transport_summary,
        split_audit=split_audit, identifiable_test_genes=identifiable_test_genes, min_test_genes=min_test_genes,
        k562_train_val=k562_train_val, ec_cfg=ec_cfg,
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
