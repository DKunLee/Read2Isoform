#!/usr/bin/env python3
"""M18B Stage 5B Gate G-S5B Evaluation CLI (`--dev-only` preflight & single-touch `--unblind-vault`).

Runs strictly `R03`-honest dual-stratum `Gate G-S5B` evaluation:
  - `--dev-only`: reads ONLY `data/m18b_dev/` (`vault_reads_count == 0`), verifies
    `data/m18b_blind_vault/vault_manifest.json` metadata without touching `sealed_vault/` payloads,
    evaluates dev Stratum A (`GSE204845` `MDS02A`) + dev Stratum B (`CD19`, `CD22`, `CD33`, `CTLA4`,
    `MSLN`) + disaggregated safety cards + governance/AST/permutation/Lean 4 checks, and writes
    `reports/m18b-gate-gs5b-dev-preflight.json`.
  - `--unblind-vault`: enforces single-touch overwrite guard (`Stage5BSingleTouchGuardError`),
    verifies `compute_vault_seal_sha256(sealed_vault_dir)` against `vault_manifest.json`, evaluates
    gene-disjoint blind Stratum A (`GSE204845` `MDS02B` + `MDS03`, 14 gene-disjoint genes + separate
    patient-transfer diagnostic), gene-disjoint blind Stratum B (12 clinical CAR-T targets incl.
    GPI-anchored `GPC3` abstention test), disaggregated safety cards, governance firewall, and writes
    `reports/m18b-gate-gs5b-report.json` + overwrite-refusing `reports/m18b-gate-gs5b-receipt.json`.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_PATH = str(_REPO_ROOT / "src")
if _SRC_PATH not in sys.path:
    sys.path.insert(0, _SRC_PATH)

from read2iso import benchmark  # noqa: E402
from read2iso.stage2.eval_gs2 import SingleTouchTestReceipt  # noqa: E402
from read2iso.stage5.cart_safety import (  # noqa: E402
    CART_MANTRI_2026_STATUS,
    CartSafetyAuditSummary,
    CartTargetSafetyCard,
    GtexVitalOrganPanel,
    HpaLocalizationPanel,
    OpenTargetsSafetyPanel,
    audit_cart_safety_cards,
    build_cart_safety_card,
)
from read2iso.stage5.eval_gs5b import (  # noqa: E402
    DEV_UNION_EXCLUDED_GENES,
    EXPECTED_BENCHMARK_SOURCE_HASH,
    BootstrapLiftSummary,
    EvalModeGS5B,
    GateGS5BConfig,
    Stage5BGovernanceAudit,
    Stage5BGovernanceViolationError,
    Stage5BSingleTouchGuardError,
    StratumAConcordanceMetrics,
    StratumBClinicalEscapeMetrics,
    _canonical_json_sha256,
    _to_json_clean,
    audit_stage5b_zero_leakage_ast,
    compute_gene_cluster_bootstrap_lift,
    compute_vault_seal_sha256,
    evaluate_gate_gs5b,
    validate_gene_disjoint_and_d037,
    write_single_touch_gs5b_report,
)
from read2iso.stage5.membrane_topology import (  # noqa: E402
    EpitopeInterval,
    GeneSurfaceSwitchPrediction,
    IsoformTopologySpec,
    TopologyPermutationAudit,
    TransmembraneSpan,
    audit_topology_permutation_invariance,
    predict_gene_surface_switch,
    summarize_abstention_accounting,
)

DEFAULT_CONFIG_PATH = Path("configs/m18b_stage5b.toml")
_GSE245324_TOKENS = ("gse245324", "srr26381923", "srr26381924", "srr26381925", "srr26381926", "srr26381927", "srr26381928")
_RE_GTF_GNAME = re.compile(r'gene_name "([^"]+)"')
_RE_GTF_TID = re.compile(r'transcript_id "([^"]+)"')

_GENE_TO_ADT_FEATURES: dict[str, tuple[str, ...]] = {
    "PTPRC": ("CD45RA", "CD45RO", "CD45"),
    "CD79B": ("CD79B",),
    "TFRC": ("CD71",),
    "CD47": ("CD47",),
    "CD52": ("CD52",),
    "CD14": ("CD14",),
    "CD36": ("CD36",),
    "CD37": ("CD37",),
    "CD38": ("CD38",),
    "CD69": ("CD69",),
    "CD7": ("CD7",),
    "CD81": ("CD81",),
    "CD84": ("CD84",),
    "CD9": ("CD9",),
    "CXCR4": ("CXCR4",),
    "FLT3": ("FLT3",),
    "GP1BA": ("CD42",),
    "ITGA2B": ("CD41",),
    "ITGA6": ("CD49f",),
}

_GENE_CHROMS: dict[str, str] = {
    "CD19": "chr16", "CD22": "chr19", "CD33": "chr19", "CTLA4": "chr2", "MSLN": "chr16",
    "PTPRC": "chr1", "CD79B": "chr17", "TFRC": "chr3", "CD47": "chr3", "CD52": "chr1",
    "CD14": "chr5", "CD36": "chr7", "CD37": "chr19", "CD38": "chr4", "CD69": "chr12",
    "CD7": "chr17", "CD81": "chr11", "CD84": "chr1", "CD9": "chr12", "CXCR4": "chr2",
    "FLT3": "chr13", "GP1BA": "chr17", "ITGA2B": "chr17", "ITGA6": "chr2",
    "CD276": "chr15", "CD44": "chr11", "EGFR": "chr7", "ERBB2": "chr17", "FAS": "chr10",
    "GPC3": "chrX", "GPRC5D": "chr12", "MS4A1": "chr11", "PDCD1": "chr2", "ROR1": "chr1", "TNFRSF17": "chr16",
}


def _resolve_path(raw: str | Path, data_root: Path | None = None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    for base in (_REPO_ROOT, data_root):
        if base is not None and (base / p).exists():
            return base / p
    return _REPO_ROOT / p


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


def _binary_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    pos = [float(s) for s, y in zip(scores, labels, strict=True) if int(y) == 1]
    neg = [float(s) for s, y in zip(scores, labels, strict=True) if int(y) == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return float(wins / float(len(pos) * len(neg)))


def _compute_auroc_cluster_bootstrap_lift(
    cluster_ids: Sequence[str],
    oriented_scores: Sequence[float],
    baseline_scores: Sequence[float],
    labels: Sequence[int],
    *,
    comparator_name: str,
    n_bootstrap: int,
    seed: int,
) -> BootstrapLiftSummary:
    by_cluster: dict[str, list[int]] = defaultdict(list)
    for idx, cid in enumerate(cluster_ids):
        by_cluster[cid].append(idx)
    clusters = sorted(by_cluster.keys())
    n_clusters = len(clusters)
    if n_clusters == 0:
        raise ValueError("Cannot bootstrap empty cluster set.")

    delta_point = _binary_auroc(oriented_scores, labels) - _binary_auroc(baseline_scores, labels)
    rng = np.random.default_rng(int(seed))
    boot_deltas = np.empty(int(n_bootstrap), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        sampled_idx: list[int] = []
        for ci in rng.integers(0, n_clusters, size=n_clusters):
            sampled_idx.extend(by_cluster[clusters[int(ci)]])
        o_b = [oriented_scores[i] for i in sampled_idx]
        b_b = [baseline_scores[i] for i in sampled_idx]
        y_b = [labels[i] for i in sampled_idx]
        boot_deltas[b] = _binary_auroc(o_b, y_b) - _binary_auroc(b_b, y_b)

    ci95_lo = float(np.quantile(boot_deltas, 0.025))
    ci95_hi = float(np.quantile(boot_deltas, 0.975))
    return BootstrapLiftSummary(
        comparator_name=comparator_name,
        delta_point=float(delta_point),
        ci95_lo=ci95_lo,
        ci95_hi=ci95_hi,
        n_clusters=n_clusters,
        n_bootstrap=int(n_bootstrap),
        ci95_strictly_positive=bool(ci95_lo > 0.0),
    )


def _load_safety_cards_from_json(path: Path) -> list[CartTargetSafetyCard]:
    raw_map = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw_map, Mapping):
        raise ValueError(f"Expected mapping in safety cards JSON: {path}")
    cards: list[CartTargetSafetyCard] = []
    for sym in sorted(raw_map.keys()):
        item = raw_map[sym]
        gp, hp, op = item["gtex_panel"], item["hpa_panel"], item["opentargets_panel"]
        gtex_panel = GtexVitalOrganPanel(
            gtex_version=str(gp["gtex_version"]),
            n_tissues_queried=int(gp["n_tissues_queried"]),
            vital_organ_tpms={str(k): float(v) for k, v in gp["vital_organ_tpms"].items()},
            vital_organ_max_tpm=float(gp["vital_organ_max_tpm"]),
            vital_organ_top_tissue=str(gp["vital_organ_top_tissue"]),
            all_tissue_max_tpm=float(gp["all_tissue_max_tpm"]),
            all_tissue_median_tpm=float(gp["all_tissue_median_tpm"]),
            n_tissues_above_1tpm=int(gp["n_tissues_above_1tpm"]),
            n_vital_tissues_above_1tpm=int(gp["n_vital_tissues_above_1tpm"]),
        )
        hpa_panel = HpaLocalizationPanel(
            subcellular_locations=tuple(str(x) for x in hp["subcellular_locations"]),
            plasma_membrane_confirmed=bool(hp["plasma_membrane_confirmed"]),
            secreted_annotated=bool(hp["secreted_annotated"]),
            rna_tissue_specificity=str(hp["rna_tissue_specificity"]),
            ihc_vital_organ_high_tissues=tuple(str(x) for x in hp["ihc_vital_organ_high_tissues"]),
        )
        ot_panel = OpenTargetsSafetyPanel(
            ensembl_id=str(op["ensembl_id"]),
            antibody_tractable=op.get("antibody_tractable"),
            clinical_max_phase=float(op["clinical_max_phase"]) if op.get("clinical_max_phase") is not None else None,
            known_safety_liabilities=tuple(str(x) for x in op["known_safety_liabilities"]),
            vital_organ_toxicity_flags=tuple(str(x) for x in op["vital_organ_toxicity_flags"]),
            genetic_constraint_loeuf=(
                float(op["genetic_constraint_loeuf"]) if op.get("genetic_constraint_loeuf") is not None else None
            ),
        )
        prov = {str(k): str(v) for k, v in item.get("data_provenance", {}).items()}
        prov.setdefault("mantri_2026_atlas", CART_MANTRI_2026_STATUS)
        cards.append(
            build_cart_safety_card(
                gene_symbol=str(item["gene_symbol"]),
                ensembl_id=str(item["ensembl_id"]),
                gtex_panel=gtex_panel,
                hpa_panel=hpa_panel,
                opentargets_panel=ot_panel,
                data_provenance=prov,
            )
        )
    return cards


def _parse_gencode_gene_cds_models(gtf_gz_path: Path, target_genes: frozenset[str]) -> dict[str, dict[str, Any]]:
    gene_spans: dict[str, tuple[str, int, int, str]] = {}
    tx_cds: dict[str, list[tuple[int, int]]] = defaultdict(list)
    tx_to_gene: dict[str, str] = {}
    with gzip.open(gtf_gz_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            if not line or line[0] == "#":
                continue
            parts = line.split("\t", 9)
            if len(parts) < 9 or parts[2] not in ("gene", "CDS"):
                continue
            m_g = _RE_GTF_GNAME.search(parts[8])
            if m_g is None or m_g.group(1) not in target_genes:
                continue
            gname = m_g.group(1)
            if parts[2] == "gene":
                gene_spans[gname] = (parts[0], int(parts[3]), int(parts[4]), parts[6])
            elif (m_t := _RE_GTF_TID.search(parts[8])) is not None:
                tx_to_gene[m_t.group(1)] = gname
                tx_cds[m_t.group(1)].append((int(parts[3]), int(parts[4])))

    models: dict[str, dict[str, Any]] = {}
    for gname, (chrom, gstart, gend, strand) in gene_spans.items():
        tids = [t for t, g in tx_to_gene.items() if g == gname and tx_cds.get(t)]
        if not tids:
            continue
        best_tid = max(tids, key=lambda t: sum(e - s + 1 for s, e in tx_cds[t]))
        raw_cds = sorted(set(tx_cds[best_tid]), key=lambda iv: (iv[0], iv[1]))
        ordered_cds = raw_cds if strand != "-" else list(reversed(raw_cds))
        exon_aa_map: list[tuple[int, int, int, int, int]] = []
        cum_nt = 0
        for es, ee in ordered_cds:
            cds_nt = ee - es + 1
            exon_aa_map.append((es, ee, cds_nt, (cum_nt // 3) + 1, ((cum_nt + cds_nt - 1) // 3) + 1))
            cum_nt += cds_nt
        models[gname] = {
            "chrom": chrom,
            "start": gstart,
            "end": gend,
            "strand": strand,
            "canonical_tid": best_tid,
            "cds_exons": exon_aa_map,
            "total_cds_nt": cum_nt,
        }
    return models


def _canonical_spec_from_uniprot(topo: Mapping[str, Any], isoform_id: str) -> IsoformTopologySpec:
    spans = tuple(TransmembraneSpan(int(s), int(e)) for s, e in topo.get("tm_spans", []))
    return IsoformTopologySpec(
        isoform_id=isoform_id,
        gene_symbol=str(topo["gene_symbol"]),
        protein_length=int(topo["protein_length"]),
        has_signal_peptide=bool(topo["has_signal_peptide"]),
        signal_peptide_end_1based=int(topo.get("signal_peptide_end_1based", 0)),
        is_type_ii_signal_anchor=bool(topo.get("is_type_ii_signal_anchor", False)),
        n_terminal_side=topo.get("n_terminal_side", "unknown"),
        tm_spans=spans,
        has_gpi_anchor=bool(topo.get("has_gpi_anchor", False)),
        topology_known=bool(topo.get("topology_known", True)),
        er_retention_risk=0.0,
        canonical_ec_length=topo.get("canonical_ec_length"),
        retained_epitope_fraction=1.0,
        decoy_binding_fraction=0.0,
        stage3_unoriented_tm_score=None,
    )


def _frameshift_junction_spec(
    canon: IsoformTopologySpec,
    gene_symbol: str,
    jx_id: str,
    min_skip_aa: int,
    retained_len_frac: float,
) -> IsoformTopologySpec:
    kept_tm = tuple(sp for sp in canon.tm_spans if sp.end_1based < min_skip_aa)
    sp_lost = canon.has_signal_peptide and min_skip_aa <= max(canon.signal_peptide_end_1based + 5, 25)
    sa_lost = canon.is_type_ii_signal_anchor and not kept_tm
    is_secreted = not kept_tm and canon.has_signal_peptide and not sp_lost
    return IsoformTopologySpec(
        isoform_id=f"{gene_symbol}_fs_{jx_id}",
        gene_symbol=gene_symbol,
        protein_length=canon.protein_length,
        has_signal_peptide=(canon.has_signal_peptide and not sp_lost),
        signal_peptide_end_1based=0 if sp_lost else canon.signal_peptide_end_1based,
        is_type_ii_signal_anchor=(canon.is_type_ii_signal_anchor and not sa_lost),
        n_terminal_side=canon.n_terminal_side,
        tm_spans=kept_tm,
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=0.80,
        canonical_ec_length=canon.canonical_ec_length,
        retained_epitope_fraction=max(0.0, min(0.25, retained_len_frac * 0.25)),
        decoy_binding_fraction=0.50 if is_secreted else 0.0,
        stage3_unoriented_tm_score=None,
    )


def _inframe_skip_junction_spec(
    canon: IsoformTopologySpec,
    gene_symbol: str,
    jx_id: str,
    skipped: Sequence[tuple[int, int, int, int, int]],
) -> IsoformTopologySpec:
    def _overlaps(lo: int, hi: int) -> bool:
        return any(max(lo, row[3]) <= min(hi, row[4]) for row in skipped)

    kept_tm = tuple(sp for sp in canon.tm_spans if not _overlaps(sp.start_1based, sp.end_1based))
    sp_lost = canon.has_signal_peptide and _overlaps(1, max(canon.signal_peptide_end_1based, 1))
    sa_lost = canon.is_type_ii_signal_anchor and len(kept_tm) < len(canon.tm_spans)
    skipped_aa = sum(row[4] - row[3] + 1 for row in skipped)
    ec_denom = float(canon.canonical_ec_length or canon.protein_length)
    retained_ep = max(0.0, min(1.0, 1.0 - float(skipped_aa) / max(ec_denom, 1.0)))
    is_secreted = not kept_tm and canon.has_signal_peptide and not sp_lost
    return IsoformTopologySpec(
        isoform_id=f"{gene_symbol}_skip_{jx_id}",
        gene_symbol=gene_symbol,
        protein_length=canon.protein_length,
        has_signal_peptide=(canon.has_signal_peptide and not sp_lost),
        signal_peptide_end_1based=0 if sp_lost else canon.signal_peptide_end_1based,
        is_type_ii_signal_anchor=(canon.is_type_ii_signal_anchor and not sa_lost),
        n_terminal_side=canon.n_terminal_side,
        tm_spans=kept_tm,
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=0.15 if len(kept_tm) != len(canon.tm_spans) else 0.05,
        canonical_ec_length=canon.canonical_ec_length,
        retained_epitope_fraction=retained_ep,
        decoy_binding_fraction=retained_ep if is_secreted else 0.0,
        stage3_unoriented_tm_score=None,
    )


def _build_junction_isoform_spec(
    *,
    gene_symbol: str,
    jx_id: str,
    jx_start: int,
    jx_end: int,
    gene_model: Mapping[str, Any],
    topo: Mapping[str, Any],
) -> IsoformTopologySpec:
    canon = _canonical_spec_from_uniprot(topo, f"{gene_symbol}_canon")
    if canon.has_gpi_anchor or not canon.topology_known:
        return canon
    skipped = [row for row in gene_model["cds_exons"] if row[0] > jx_start + 1 and row[1] < jx_end - 1]
    if not skipped:
        return canon
    skipped_nt = sum(row[2] for row in skipped)
    if (skipped_nt % 3) != 0:
        retained_len_frac = max(0.05, min(1.0, 1.0 - float(skipped_nt) / float(max(gene_model["total_cds_nt"], 3))))
        return _frameshift_junction_spec(canon, gene_symbol, jx_id, min(row[3] for row in skipped), retained_len_frac)
    return _inframe_skip_junction_spec(canon, gene_symbol, jx_id, skipped)


def _find_sample_matrix_files(sample_dir: Path, sample_id: str) -> tuple[Path, Path, Path, Path]:
    bc = sample_dir / f"{sample_id}.ADT.barcodes.tsv.gz"
    ft = sample_dir / f"{sample_id}.ADT.features.tsv.gz"
    mtx = sample_dir / f"{sample_id}.ADT.matrix.mtx.gz"
    if not mtx.is_file():
        mtx = sample_dir / f"{sample_id}.ADT.mtx.gz"
    jx = sample_dir / f"{sample_id}.jx.counts.tsv.gz"
    for p in (bc, ft, mtx, jx):
        if not p.is_file():
            raise FileNotFoundError(f"Missing GSE204845 sample file for {sample_id}: {p}")
    return bc, ft, mtx, jx


def _match_junction_to_gene(
    jx_id: str,
    active_spans: Sequence[tuple[str, str, int, int, str]],
) -> str | None:
    c_parts = jx_id.split(":")
    if len(c_parts) < 4:
        return None
    j_chrom, j_s, j_e, j_str = c_parts[0], int(c_parts[1]), int(c_parts[2]), c_parts[3]
    for g, gc, gs, ge, gstr in active_spans:
        if j_chrom == gc and j_str == gstr and j_s >= gs and j_e <= ge:
            return g
    return None


def _read_jx_counts_for_genes(
    jx_path: Path,
    active_spans: Sequence[tuple[str, str, int, int, str]],
) -> tuple[set[str], dict[str, dict[str, dict[str, int]]]]:
    jx_counts: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(dict))
    with gzip.open(jx_path, "rt", encoding="utf-8") as fh:
        jx_barcodes = [col.split("-", 1)[0] for col in fh.readline().rstrip("\n").split()[1:]]
        for line in fh:
            sp = line.find(" ")
            sp = line.find("\t") if sp < 0 else sp
            if sp < 0:
                continue
            jx_id = line[:sp]
            matched_gene = _match_junction_to_gene(jx_id, active_spans)
            if matched_gene is None:
                continue
            for idx, raw_cnt in enumerate(line[sp + 1 :].split()):
                if raw_cnt != "0" and idx < len(jx_barcodes) and (cnt := int(raw_cnt)) > 0:
                    jx_counts[matched_gene][jx_barcodes[idx]][jx_id] = cnt
    return set(jx_barcodes), jx_counts


def _read_10x_feature_maps(
    ft_path: Path,
    target_genes: Sequence[str],
) -> tuple[dict[int, str], dict[int, str]]:
    wanted = set(target_genes)
    adt_to_gene: dict[str, str] = {}
    for g in target_genes:
        for adt_name in _GENE_TO_ADT_FEATURES.get(g, (g,)):
            adt_to_gene[adt_name.upper()] = g
            adt_to_gene[f"ADT_{adt_name}".upper()] = g
    rna_rows: dict[int, str] = {}
    adt_rows: dict[int, str] = {}
    with gzip.open(ft_path, "rt", encoding="utf-8") as fh:
        for row_idx, line in enumerate(fh, 1):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            f_id, f_name, f_type = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if f_type == "Gene Expression" and f_name in wanted:
                rna_rows[row_idx] = f_name
            elif f_type == "Antibody Capture":
                g_match = adt_to_gene.get(f_id.upper()) or adt_to_gene.get(f_name.upper())
                if g_match in wanted:
                    adt_rows[row_idx] = g_match
    return rna_rows, adt_rows


def _stream_10x_mtx_counts(
    mtx_path: Path,
    col_to_bc: Mapping[int, str],
    rna_rows: Mapping[int, str],
    adt_rows: Mapping[int, str],
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    rna_counts: dict[str, dict[str, float]] = defaultdict(dict)
    adt_counts: dict[str, dict[str, float]] = defaultdict(dict)
    needed_rows = set(rna_rows.keys()) | set(adt_rows.keys())
    with gzip.open(mtx_path, "rt", encoding="utf-8") as fh:
        header_seen = False
        for line in fh:
            if not line or line[0] == "%":
                continue
            if not header_seen:
                header_seen = True
                continue
            parts = line.split()
            if len(parts) < 3 or (r_idx := int(parts[0])) not in needed_rows:
                continue
            bc = col_to_bc.get(int(parts[1]))
            if bc is None:
                continue
            val = float(parts[2])
            if r_idx in rna_rows:
                rna_counts[rna_rows[r_idx]][bc] = rna_counts[rna_rows[r_idx]].get(bc, 0.0) + val
            if r_idx in adt_rows:
                adt_counts[adt_rows[r_idx]][bc] = adt_counts[adt_rows[r_idx]].get(bc, 0.0) + val
    return rna_counts, adt_counts


def _load_gse204845_sample_cell_data(
    *,
    sample_dir: Path,
    sample_id: str,
    target_genes: Sequence[str],
    gene_models: Mapping[str, Mapping[str, Any]],
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, int]]],
    frozenset[str],
]:
    bc_path, ft_path, mtx_path, jx_path = _find_sample_matrix_files(sample_dir, sample_id)
    active_spans = [
        (g, str(gene_models[g]["chrom"]), int(gene_models[g]["start"]), int(gene_models[g]["end"]), str(gene_models[g]["strand"]))
        for g in target_genes
        if g in gene_models
    ]
    jx_bc_set, jx_counts = _read_jx_counts_for_genes(jx_path, active_spans)
    with gzip.open(bc_path, "rt", encoding="utf-8") as fh:
        col_to_bc = {
            col_idx: bc
            for col_idx, line in enumerate(fh, 1)
            if (bc := line.strip().split("-", 1)[0]) in jx_bc_set
        }
    rna_rows, adt_rows = _read_10x_feature_maps(ft_path, target_genes)
    rna_counts, adt_counts = _stream_10x_mtx_counts(mtx_path, col_to_bc, rna_rows, adt_rows)
    return rna_counts, adt_counts, jx_counts, frozenset(adt_rows.values())


def _pool_stratum_a_observations(
    sample_specs: Sequence[tuple[str, Path]],
    target_genes: Sequence[str],
    gene_models: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, list[tuple[float, float, dict[str, int]]]], frozenset[str]]:
    pooled: dict[str, list[tuple[float, float, dict[str, int]]]] = defaultdict(list)
    measured_adt_genes: set[str] = set()
    for sample_id, sample_dir in sample_specs:
        rna_c, adt_c, jx_c, sample_adt_genes = _load_gse204845_sample_cell_data(
            sample_dir=sample_dir, sample_id=sample_id, target_genes=target_genes, gene_models=gene_models
        )
        measured_adt_genes.update(sample_adt_genes)
        for g in target_genes:
            if g not in sample_adt_genes:
                continue
            for bc, jx_map in jx_c.get(g, {}).items():
                if not jx_map:
                    continue
                rna_val = rna_c.get(g, {}).get(bc, 0.0)
                if rna_val <= 0.0:
                    rna_val = float(sum(jx_map.values()))
                pooled[g].append((rna_val, adt_c.get(g, {}).get(bc, 0.0), jx_map))
    return pooled, frozenset(measured_adt_genes)


def _score_stratum_a_single_gene(
    *,
    gene_symbol: str,
    obs_list: Sequence[tuple[float, float, dict[str, int]]],
    gene_model: Mapping[str, Any],
    topo: Mapping[str, Any],
    decoy_sink_beta: float,
    shuffle_seed: int,
) -> tuple[GeneSurfaceSwitchPrediction | None, dict[str, float], dict[str, float], int]:
    jx_cache: dict[str, IsoformTopologySpec] = {}
    y_eff: list[float] = []
    buckets: dict[str, list[float]] = {k: [] for k in ("oriented", "gene_expr_only", "unoriented_stage3", "shuffled_topology")}
    rep_pred: GeneSurfaceSwitchPrediction | None = None

    for rna_val, adt_val, jx_map in obs_list:
        spec_counts: dict[str, tuple[IsoformTopologySpec, float]] = {}
        for jx_id, cnt in jx_map.items():
            if jx_id not in jx_cache:
                c_parts = jx_id.split(":")
                jx_cache[jx_id] = _build_junction_isoform_spec(
                    gene_symbol=gene_symbol, jx_id=jx_id, jx_start=int(c_parts[1]), jx_end=int(c_parts[2]),
                    gene_model=gene_model, topo=topo,
                )
            sp = jx_cache[jx_id]
            prev = spec_counts.get(sp.isoform_id)
            spec_counts[sp.isoform_id] = (sp, (prev[1] if prev is not None else 0.0) + float(cnt))
        iso_list = [v[0] for v in spec_counts.values()]
        w_sum = math.fsum(v[1] for v in spec_counts.values())
        pred = predict_gene_surface_switch(
            gene_symbol, iso_list, [v[1] / w_sum for v in spec_counts.values()],
            total_expression=rna_val, decoy_sink_beta=decoy_sink_beta, shuffle_seed=shuffle_seed,
        )
        if pred.abstained or pred.a_eff is None:
            continue
        rep_pred = pred
        y_eff.append(math.log1p(adt_val) - math.log1p(rna_val))
        buckets["oriented"].append(float(pred.a_eff))
        buckets["gene_expr_only"].append(math.log1p(rna_val))
        buckets["unoriented_stage3"].append(float(pred.baselines.unoriented_stage3) / max(rna_val, 1e-12))
        buckets["shuffled_topology"].append(float(pred.baselines.shuffled_topology) / max(rna_val, 1e-12))

    if rep_pred is None or len(y_eff) < 5:
        return None, {}, {}, 0
    y_arr = np.asarray(y_eff, dtype=np.float64)
    med_y = float(np.median(y_arr))
    y_bin = [1 if val > med_y else 0 for val in y_eff]
    if sum(y_bin) in (0, len(y_bin)):
        y_bin = [1 if val >= med_y else 0 for val in y_eff]
    rhos = {k: _safe_spearman(np.asarray(v, dtype=np.float64), y_arr) for k, v in buckets.items()}
    aurocs = {k: _binary_auroc(v, y_bin) for k, v in buckets.items()}
    return rep_pred, rhos, aurocs, len(y_eff)


def _make_unknown_abstention_pred(
    gene_symbol: str,
    canon: IsoformTopologySpec,
    suffix: str,
    *,
    decoy_sink_beta: float,
    shuffle_seed: int,
) -> GeneSurfaceSwitchPrediction:
    unk = IsoformTopologySpec(
        f"{gene_symbol}_{suffix}",
        gene_symbol,
        canon.protein_length,
        canon.has_signal_peptide,
        topology_known=False,
    )
    return predict_gene_surface_switch(
        gene_symbol,
        (unk,),
        (1.0,),
        total_expression=1.0,
        decoy_sink_beta=decoy_sink_beta,
        shuffle_seed=shuffle_seed,
    )


def _evaluate_stratum_a_gene_entry(
    *,
    gene_symbol: str,
    topo: Mapping[str, Any],
    obs_list: Sequence[tuple[float, float, dict[str, int]]],
    is_adt_measured: bool,
    gene_model: Mapping[str, Any] | None,
    decoy_sink_beta: float,
    shuffle_seed: int,
) -> tuple[GeneSurfaceSwitchPrediction, dict[str, float] | None, dict[str, float] | None, int]:
    canon = _canonical_spec_from_uniprot(topo, f"{gene_symbol}_canon")
    if canon.has_gpi_anchor or not canon.topology_known:
        pred = predict_gene_surface_switch(
            gene_symbol, (canon,), (1.0,), total_expression=1.0, decoy_sink_beta=decoy_sink_beta, shuffle_seed=shuffle_seed
        )
        return pred, None, None, 0
    if not is_adt_measured or len(obs_list) < 5 or gene_model is None:
        pred = _make_unknown_abstention_pred(
            gene_symbol, canon, "unmeasured_or_insufficient", decoy_sink_beta=decoy_sink_beta, shuffle_seed=shuffle_seed
        )
        return pred, None, None, 0
    rep_pred, rhos, aurocs, n_used = _score_stratum_a_single_gene(
        gene_symbol=gene_symbol,
        obs_list=obs_list,
        gene_model=gene_model,
        topo=topo,
        decoy_sink_beta=decoy_sink_beta,
        shuffle_seed=shuffle_seed,
    )
    if rep_pred is None:
        pred = _make_unknown_abstention_pred(
            gene_symbol, canon, "unmodeled_obs", decoy_sink_beta=decoy_sink_beta, shuffle_seed=shuffle_seed
        )
        return pred, None, None, 0
    return rep_pred, rhos, aurocs, n_used


def _evaluate_stratum_a_cohort(
    *,
    stratum_label: str,
    sample_specs: Sequence[tuple[str, Path]],
    target_genes: Sequence[str],
    gene_models: Mapping[str, Mapping[str, Any]],
    uniprot_topos: Mapping[str, Mapping[str, Any]],
    decoy_sink_beta: float,
    shuffle_seed: int,
    cfg: GateGS5BConfig,
    allow_dev_union: bool,
    patient_transfer_diagnostic: Mapping[str, object] | None = None,
) -> StratumAConcordanceMetrics:
    dev_ov, d037_lk, circ = validate_gene_disjoint_and_d037(
        gene_symbols=target_genes,
        chromosomes=[_GENE_CHROMS.get(g, "chr1") for g in target_genes],
        label_provenances=["empirical_independent_measurement_GSE204845_CITEseq_ADT"] * len(target_genes),
        allow_dev_union=allow_dev_union,
    )
    pooled_obs, measured_adt_genes = _pool_stratum_a_observations(sample_specs, target_genes, gene_models)

    gene_preds: list[GeneSurfaceSwitchPrediction] = []
    cluster_ids: list[str] = []
    per_gene_rho: dict[str, list[float]] = {k: [] for k in ("oriented", "gene_expr_only", "unoriented_stage3", "shuffled_topology")}
    per_gene_auroc: dict[str, list[float]] = {k: [] for k in ("oriented", "gene_expr_only", "unoriented_stage3", "shuffled_topology")}
    total_obs = 0

    for g in sorted(target_genes):
        pred, rhos, aurocs, n_used = _evaluate_stratum_a_gene_entry(
            gene_symbol=g,
            topo=uniprot_topos[g],
            obs_list=pooled_obs.get(g, []),
            is_adt_measured=(g in measured_adt_genes),
            gene_model=gene_models.get(g),
            decoy_sink_beta=decoy_sink_beta,
            shuffle_seed=shuffle_seed,
        )
        gene_preds.append(pred)
        if rhos is not None and aurocs is not None:
            cluster_ids.append(g)
            total_obs += n_used
            for k in per_gene_rho:
                per_gene_rho[k].append(rhos[k])
                per_gene_auroc[k].append(aurocs[k])

    abstention = summarize_abstention_accounting(gene_preds)
    comps = ("gene_expr_only", "unoriented_stage3", "shuffled_topology")
    if not cluster_ids:
        empty_lift = BootstrapLiftSummary("empty", 0.0, 0.0, 0.0, 0, cfg.n_bootstrap, False)
        return StratumAConcordanceMetrics(
            stratum_label, 0, 0, dev_ov, d037_lk, circ, 0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.5, 0.5,
            {k: empty_lift for k in comps}, {k: empty_lift for k in comps}, abstention, patient_transfer_diagnostic, False,
        )

    sp_lifts = {
        c: compute_gene_cluster_bootstrap_lift(
            cluster_ids,
            per_gene_rho["oriented"],
            per_gene_rho[c],
            comparator_name=c,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed,
        )
        for c in comps
    }
    au_lifts = {
        c: compute_gene_cluster_bootstrap_lift(
            cluster_ids,
            per_gene_auroc["oriented"],
            per_gene_auroc[c],
            comparator_name=c,
            n_bootstrap=cfg.n_bootstrap,
            seed=cfg.seed,
        )
        for c in comps
    }
    n_genes_eval = (
        len(cluster_ids)
        if allow_dev_union
        else sum(1 for g in cluster_ids if g.upper() not in DEV_UNION_EXCLUDED_GENES)
    )
    passed = all(
        (
            n_genes_eval >= cfg.min_stratum_a_genes, dev_ov == 0, d037_lk == 0, circ == 0,
            abstention.coverage >= cfg.min_stratum_a_coverage, abstention.n_silent_zero_fills == 0,
            abstention.accounting_exact, all(v.ci95_strictly_positive for v in sp_lifts.values()),
            all(v.ci95_strictly_positive for v in au_lifts.values()),
        )
    )
    return StratumAConcordanceMetrics(
        stratum_label=stratum_label,
        n_gene_disjoint_genes=n_genes_eval,
        n_observations=total_obs,
        dev_union_overlap_count=dev_ov,
        d037_leak_count=d037_lk,
        circular_label_count=circ,
        macro_eff_spearman_oriented=float(np.mean(per_gene_rho["oriented"])),
        macro_eff_spearman_gene_expr=float(np.mean(per_gene_rho["gene_expr_only"])),
        macro_eff_spearman_unoriented_stage3=float(np.mean(per_gene_rho["unoriented_stage3"])),
        macro_eff_spearman_shuffled=float(np.mean(per_gene_rho["shuffled_topology"])),
        macro_eff_auroc_oriented=float(np.mean(per_gene_auroc["oriented"])),
        macro_eff_auroc_gene_expr=float(np.mean(per_gene_auroc["gene_expr_only"])),
        macro_eff_auroc_unoriented_stage3=float(np.mean(per_gene_auroc["unoriented_stage3"])),
        macro_eff_auroc_shuffled=float(np.mean(per_gene_auroc["shuffled_topology"])),
        spearman_lifts=sp_lifts,
        auroc_lifts=au_lifts,
        abstention=abstention,
        patient_transfer_diagnostic=patient_transfer_diagnostic,
        passed=passed,
    )


def _build_clinical_isoform_spec(gene_symbol: str, iso_row: Mapping[str, Any], topo: Mapping[str, Any]) -> IsoformTopologySpec:
    canon = _canonical_spec_from_uniprot(topo, str(iso_row["isoform_id"]))
    if canon.has_gpi_anchor or not canon.topology_known:
        return canon
    spans = [] if iso_row.get("drop_all_tm") else list(canon.tm_spans)[int(iso_row.get("drop_first_n_tm", 0)) :]
    has_sp, sp_end = canon.has_signal_peptide, canon.signal_peptide_end_1based
    if iso_row.get("drop_signal_peptide"):
        has_sp, sp_end = False, 0
    elif iso_row.get("force_signal_peptide"):
        has_sp, sp_end = True, max(sp_end, 19)
    return IsoformTopologySpec(
        isoform_id=str(iso_row["isoform_id"]),
        gene_symbol=gene_symbol,
        protein_length=canon.protein_length,
        has_signal_peptide=has_sp,
        signal_peptide_end_1based=sp_end,
        is_type_ii_signal_anchor=(canon.is_type_ii_signal_anchor and bool(spans)),
        n_terminal_side=canon.n_terminal_side,
        tm_spans=tuple(spans),
        has_gpi_anchor=False,
        topology_known=True,
        er_retention_risk=float(iso_row.get("er_retention_risk", 0.0)),
        canonical_ec_length=canon.canonical_ec_length,
        retained_epitope_fraction=(
            float(iso_row["retained_epitope_fraction"]) if iso_row.get("retained_epitope_fraction") is not None else None
        ),
        decoy_binding_fraction=(
            float(iso_row["decoy_binding_fraction"]) if iso_row.get("decoy_binding_fraction") is not None else None
        ),
        stage3_unoriented_tm_score=None,
    )


def _evaluate_stratum_b_cohort(
    *,
    stratum_label: str,
    cohorts_json_path: Path,
    uniprot_topos: Mapping[str, Mapping[str, Any]],
    decoy_sink_beta: float,
    shuffle_seed: int,
    cfg: GateGS5BConfig,
    allow_dev_union: bool,
) -> StratumBClinicalEscapeMetrics:
    cohorts = json.loads(cohorts_json_path.read_text(encoding="utf-8")).get("cohorts", [])
    dev_ov, d037_lk, circ = validate_gene_disjoint_and_d037(
        gene_symbols=[str(c["gene_symbol"]) for c in cohorts],
        chromosomes=[str(c["chrom"]) for c in cohorts],
        label_provenances=[str(c["label_provenance"]) for c in cohorts],
        allow_dev_union=allow_dev_union,
    )

    gene_preds: list[GeneSurfaceSwitchPrediction] = []
    clusters: list[str] = []
    ep_y, ep_ori, ep_ge, ep_un, ep_sh = [], [], [], [], []
    ds_y, ds_ori, ds_tm, ds_sh = [], [], [], []
    gpc3_abstained_gpi = False
    rng_shuf = np.random.default_rng(int(shuffle_seed))

    for cohort in cohorts:
        g = str(cohort["gene_symbol"])
        ep_raw = cohort.get("target_epitope")
        epitope = (
            EpitopeInterval(int(ep_raw["start_1based"]), int(ep_raw["end_1based"]), str(ep_raw.get("label", "epitope")))
            if isinstance(ep_raw, Mapping)
            else None
        )
        iso_rows = cohort.get("isoforms", [])
        iso_specs = [_build_clinical_isoform_spec(g, row, uniprot_topos[g]) for row in iso_rows]
        gene_pred = predict_gene_surface_switch(
            g, iso_specs, [1.0 / float(len(iso_specs))] * len(iso_specs),
            total_expression=1.0, target_epitope=epitope, decoy_sink_beta=decoy_sink_beta, shuffle_seed=shuffle_seed,
        )
        gene_preds.append(gene_pred)
        if gene_pred.abstained:
            gpc3_abstained_gpi = gpc3_abstained_gpi or (g.upper() == "GPC3" and gene_pred.abstain_reason == "GPI_ANCHOR_UNMODELED")
            continue

        for idx, (row, spec) in enumerate(zip(iso_rows, iso_specs, strict=True)):
            pred_i = predict_gene_surface_switch(
                f"{g}__{spec.isoform_id}", (spec,), (1.0,),
                total_expression=1.0, target_epitope=epitope, decoy_sink_beta=decoy_sink_beta, shuffle_seed=int(shuffle_seed) + idx,
            )
            if pred_i.abstained or pred_i.e_surf is None or pred_i.d_sol is None:
                continue
            clusters.append(g)
            ep_y.append(int(row["empirical_epitope_retained"]))
            ep_ori.append(float(pred_i.e_surf))
            ep_ge.append(float(pred_i.baselines.gene_expr_only))
            ep_un.append(float(pred_i.baselines.unoriented_stage3))
            ep_sh.append(float(pred_i.baselines.shuffled_topology))
            ds_y.append(int(row["empirical_soluble_decoy"]))
            ds_ori.append(float(pred_i.d_sol))
            ds_tm.append(float(pred_i.baselines.unoriented_stage3_tm_loss))
            ds_sh.append(float(rng_shuf.random()))

    abstention = summarize_abstention_accounting(gene_preds)
    ep_au_ori, ep_au_ge, ep_au_un, ep_au_sh = (
        _binary_auroc(ep_ori, ep_y), _binary_auroc(ep_ge, ep_y), _binary_auroc(ep_un, ep_y), _binary_auroc(ep_sh, ep_y)
    )
    ds_au_ori, ds_au_tm, ds_au_sh = _binary_auroc(ds_ori, ds_y), _binary_auroc(ds_tm, ds_y), _binary_auroc(ds_sh, ds_y)
    ep_lifts = {
        name: _compute_auroc_cluster_bootstrap_lift(clusters, ep_ori, base, ep_y, comparator_name=name, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed)
        for name, base in (("gene_expr_only", ep_ge), ("unoriented_stage3", ep_un), ("shuffled_topology", ep_sh))
    }
    ds_lifts = {
        name: _compute_auroc_cluster_bootstrap_lift(clusters, ds_ori, base, ds_y, comparator_name=name, n_bootstrap=cfg.n_bootstrap, seed=cfg.seed)
        for name, base in (("unoriented_stage3_tm_loss", ds_tm), ("shuffled_topology", ds_sh))
    }
    passed = all(
        (
            abstention.n_modeled >= cfg.min_stratum_b_modeled_targets, dev_ov == 0, d037_lk == 0, circ == 0,
            ep_au_ori >= cfg.min_stratum_b_epitope_auroc, ds_au_ori >= cfg.min_stratum_b_dsol_auroc,
            all(v.ci95_strictly_positive for v in ep_lifts.values()), all(v.ci95_strictly_positive for v in ds_lifts.values()),
            (not cfg.require_gpc3_gpi_abstention or gpc3_abstained_gpi),
            abstention.n_silent_zero_fills == 0, abstention.accounting_exact,
        )
    )
    return StratumBClinicalEscapeMetrics(
        stratum_label=stratum_label,
        n_gene_disjoint_targets=len(cohorts),
        n_modeled_targets=abstention.n_modeled,
        dev_union_overlap_count=dev_ov,
        d037_leak_count=d037_lk,
        circular_label_count=circ,
        epitope_auroc_oriented=ep_au_ori,
        epitope_auroc_gene_expr=ep_au_ge,
        epitope_auroc_unoriented_stage3=ep_au_un,
        epitope_auroc_shuffled=ep_au_sh,
        epitope_auroc_lifts=ep_lifts,
        dsol_auroc_oriented=ds_au_ori,
        dsol_auroc_unoriented_tm_loss=ds_au_tm,
        dsol_auroc_shuffled=ds_au_sh,
        dsol_auroc_lifts=ds_lifts,
        gpc3_abstained_gpi=gpc3_abstained_gpi,
        abstention=abstention,
        passed=passed,
    )


def _run_permutation_audit(cfg: Mapping[str, Any]) -> TopologyPermutationAudit:
    tc = cfg["topology"]
    isoforms = (
        IsoformTopologySpec("PERM_TYPE1_FL", "PERM_AUDIT", 500, True, 20, False, "extracellular", (TransmembraneSpan(280, 302),), canonical_ec_length=259),
        IsoformTopologySpec("PERM_SOLUBLE_DECOY", "PERM_AUDIT", 280, True, 20, False, "extracellular", (), decoy_binding_fraction=0.90),
        IsoformTopologySpec("PERM_TYPE2_SA", "PERM_AUDIT", 400, False, 0, True, "intracellular", (TransmembraneSpan(45, 67),)),
        IsoformTopologySpec("PERM_INTRACELLULAR", "PERM_AUDIT", 300, False, 0, False, "intracellular", ()),
    )
    return audit_topology_permutation_invariance(
        "PERM_AUDIT", isoforms, (0.41, 0.27, 0.19, 0.13),
        decoy_sink_beta=float(tc["decoy_sink_beta"]),
        n_permutations=int(tc["n_permutation_audit_trials"]),
        seed=int(tc["permutation_audit_seed"]),
    )


def _check_lean_r12_proof(lean_path: Path) -> bool:
    """Verify Lean 4 + Mathlib4 proof via `READ2ISO_LEAN_VERIFIER` or local `lake`/`lean` (fails closed)."""
    if not lean_path.is_file():
        return False
    verifier_env = os.environ.get("READ2ISO_LEAN_VERIFIER", "").strip()
    if verifier_env:
        verifier_script = Path(verifier_env)
        if not verifier_script.is_file():
            return False
        try:
            proc = subprocess.run(
                ["python3", "-I", "-B", str(verifier_script), "check", str(lean_path)],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if proc.returncode != 0:
                return False
            payload = json.loads(proc.stdout)
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
            return False
        return bool(
            isinstance(payload, Mapping)
            and payload.get("ok") is True
            and payload.get("anticheat_issues") == []
            and payload.get("compiler_errors") == []
        )
    lean_bin = shutil.which("lake") or shutil.which("lean")
    if not lean_bin:
        return False
    cmd = [lean_bin, "env", "lean", str(lean_path)] if Path(lean_bin).name == "lake" else [lean_bin, str(lean_path)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return proc.returncode == 0


def _write_receipt_no_overwrite(receipt: SingleTouchTestReceipt, receipt_path: Path) -> Path:
    if receipt_path.exists():
        raise Stage5BSingleTouchGuardError(f"Refusing to overwrite existing receipt at {receipt_path}")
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
            raise Stage5BSingleTouchGuardError(f"Refusing to overwrite existing receipt at {receipt_path}") from exc
    finally:
        tmp_path.unlink(missing_ok=True)
    return receipt_path


def _write_outputs_atomic(
    *,
    report: Any,
    test_receipt: SingleTouchTestReceipt | None,
    out_path: Path,
    receipt_path: Path,
) -> tuple[Path, Path | None]:
    if report.eval_mode != "single_touch_unblind":
        return write_single_touch_gs5b_report(report, out_path), None
    if test_receipt is None:
        raise Stage5BGovernanceViolationError("single_touch_unblind requires a non-None SingleTouchTestReceipt.")
    if out_path.exists() or receipt_path.exists():
        raise Stage5BSingleTouchGuardError(f"Refusing to overwrite existing single-touch output/receipt: {out_path} / {receipt_path}")
    written_receipt = _write_receipt_no_overwrite(test_receipt, receipt_path)
    try:
        written_report = write_single_touch_gs5b_report(report, out_path)
    except BaseException:
        written_receipt.unlink(missing_ok=True)
        raise
    return written_report, written_receipt


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="M18B Stage 5B Gate G-S5B Evaluator (--dev-only / --unblind-vault).")
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to M18B Stage 5B TOML config.")
    mode_grp = ap.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--dev-only", action="store_true", help="Run dev-only preflight (0 blind vault reads).")
    mode_grp.add_argument("--unblind-vault", action="store_true", help="Run single-touch blind vault evaluation.")
    ap.add_argument("--output-json", "--output", dest="output_json", type=Path, default=None, help="Optional report JSON path.")
    ap.add_argument("--data-root", type=Path, default=None, help="Optional fallback root directory for data assets.")
    return ap.parse_args(argv)


def _build_gate_config(cfg: Mapping[str, Any]) -> GateGS5BConfig:
    gc = cfg["gate_gs5b"]
    return GateGS5BConfig(
        min_stratum_a_genes=int(gc["min_stratum_a_genes"]),
        min_stratum_a_coverage=float(gc["min_stratum_a_coverage"]),
        min_stratum_b_modeled_targets=int(gc["min_stratum_b_modeled_targets"]),
        min_stratum_b_epitope_auroc=float(gc["min_stratum_b_epitope_auroc"]),
        min_stratum_b_dsol_auroc=float(gc["min_stratum_b_dsol_auroc"]),
        require_gpc3_gpi_abstention=bool(gc["require_gpc3_gpi_abstention"]),
        max_permutation_err=float(gc["max_permutation_err"]),
        n_bootstrap=int(gc["n_bootstrap"]),
        seed=int(gc["seed"]),
    )


def _run_dev_only_branch(
    *,
    dev_dir: Path,
    manifest_path: Path,
    gtf_path: Path,
    configured_seal: str,
    cohorts_c: Mapping[str, Any],
    beta: float,
    shuffle_seed: int,
    gate_cfg: GateGS5BConfig,
) -> tuple[StratumAConcordanceMetrics, StratumBClinicalEscapeMetrics, CartSafetyAuditSummary, str, str, int, SingleTouchTestReceipt | None]:
    manifest_seal = (
        str(json.loads(manifest_path.read_text(encoding="utf-8")).get("vault_seal_sha256", "")).strip()
        if manifest_path.is_file()
        else ""
    )
    dev_a_genes = [str(g) for g in cohorts_c["dev_stratum_a_genes"]]
    dev_b_genes = [str(g) for g in cohorts_c["dev_stratum_b_genes"]]
    dev_topos = json.loads((dev_dir / "uniprot_topologies.json").read_text(encoding="utf-8"))
    gene_models = _parse_gencode_gene_cds_models(gtf_path, frozenset(dev_a_genes))

    stratum_a = _evaluate_stratum_a_cohort(
        stratum_label="dev_only_GSE204845_MDS02A",
        sample_specs=(("MDS02A", dev_dir / "gse204845_mds02a"),),
        target_genes=dev_a_genes,
        gene_models=gene_models,
        uniprot_topos=dev_topos,
        decoy_sink_beta=beta,
        shuffle_seed=shuffle_seed,
        cfg=gate_cfg,
        allow_dev_union=True,
    )
    stratum_b = _evaluate_stratum_b_cohort(
        stratum_label="dev_only_clinical_5targets",
        cohorts_json_path=dev_dir / "dev_stratum_b_clinical.json",
        uniprot_topos=dev_topos,
        decoy_sink_beta=beta,
        shuffle_seed=shuffle_seed,
        cfg=gate_cfg,
        allow_dev_union=True,
    )
    safety_summary = audit_cart_safety_cards(
        _load_safety_cards_from_json(dev_dir / "safety_cards.json"),
        expected_gene_symbols=frozenset(dev_a_genes) | frozenset(dev_b_genes),
    )
    return stratum_a, stratum_b, safety_summary, manifest_seal, (configured_seal or manifest_seal), 0, None


def _run_unblind_branch(
    *,
    manifest_path: Path,
    sealed_dir: Path,
    gtf_path: Path,
    configured_seal: str,
    cohorts_c: Mapping[str, Any],
    beta: float,
    shuffle_seed: int,
    gate_cfg: GateGS5BConfig,
) -> tuple[StratumAConcordanceMetrics, StratumBClinicalEscapeMetrics, CartSafetyAuditSummary, str, str, int, SingleTouchTestReceipt]:
    if not configured_seal:
        raise Stage5BGovernanceViolationError(
            "Pinned non-empty governance.expected_vault_seal_sha256 in TOML config is required for --unblind-vault."
        )
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Blind vault manifest not found: {manifest_path}")
    manifest_seal = str(json.loads(manifest_path.read_text(encoding="utf-8")).get("vault_seal_sha256", "")).strip()
    observed_seal = compute_vault_seal_sha256(sealed_dir)
    if not manifest_seal or observed_seal != manifest_seal or observed_seal != configured_seal:
        raise Stage5BGovernanceViolationError(
            f"Vault seal SHA-256 mismatch: computed={observed_seal!r}, manifest={manifest_seal!r}, configured={configured_seal!r}"
        )

    blind_a_genes = [str(g) for g in cohorts_c["blind_stratum_a_genes"]]
    blind_b_genes = [str(g) for g in cohorts_c["blind_stratum_b_genes"]]
    dev_a_genes = [str(g) for g in cohorts_c["dev_stratum_a_genes"]]
    blind_topos = json.loads((sealed_dir / "uniprot_topologies.json").read_text(encoding="utf-8"))
    gene_models = _parse_gencode_gene_cds_models(gtf_path, frozenset(blind_a_genes) | frozenset(dev_a_genes))
    blind_samples = (("MDS02B", sealed_dir / "gse204845_mds02b"), ("MDS03", sealed_dir / "gse204845_mds03"))

    pt_diag = _evaluate_stratum_a_cohort(
        stratum_label="patient_transfer_diagnostic_only_MDS02B_MDS03",
        sample_specs=blind_samples, target_genes=dev_a_genes, gene_models=gene_models,
        uniprot_topos=blind_topos, decoy_sink_beta=beta, shuffle_seed=shuffle_seed, cfg=gate_cfg, allow_dev_union=True,
    )
    pt_payload: dict[str, object] = {
        "diagnostic_only": True,
        "genes": dev_a_genes,
        "n_observations": pt_diag.n_observations,
        "macro_eff_spearman_oriented": pt_diag.macro_eff_spearman_oriented,
        "macro_eff_auroc_oriented": pt_diag.macro_eff_auroc_oriented,
    }
    stratum_a = _evaluate_stratum_a_cohort(
        stratum_label="blind_gene_disjoint_GSE204845_MDS02B_MDS03",
        sample_specs=blind_samples, target_genes=blind_a_genes, gene_models=gene_models,
        uniprot_topos=blind_topos, decoy_sink_beta=beta, shuffle_seed=shuffle_seed, cfg=gate_cfg,
        allow_dev_union=False, patient_transfer_diagnostic=pt_payload,
    )
    stratum_b = _evaluate_stratum_b_cohort(
        stratum_label="blind_gene_disjoint_clinical_12targets",
        cohorts_json_path=sealed_dir / "stratum_b_clinical_cohorts.json",
        uniprot_topos=blind_topos, decoy_sink_beta=beta, shuffle_seed=shuffle_seed, cfg=gate_cfg, allow_dev_union=False,
    )
    safety_summary = audit_cart_safety_cards(
        _load_safety_cards_from_json(sealed_dir / "safety_cards.json"),
        expected_gene_symbols=frozenset(blind_a_genes) | frozenset(blind_b_genes),
    )

    utc_now = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest_file_sha = _sha256_file(manifest_path)
    sample_ids = ("GSE204845_MDS02B", "GSE204845_MDS03", "STRATUM_B_12_CLINICAL_TARGETS")
    n_unique = len(set(blind_a_genes) | set(blind_b_genes))
    receipt_body: dict[str, object] = {
        "schema_version": 1, "evaluated_utc": utc_now, "checkpoint_path": str(sealed_dir),
        "checkpoint_sha256": observed_seal, "manifest_sha256": manifest_file_sha,
        "test_sample_ids": list(sample_ids), "test_gene_count": n_unique, "confirmation_locked_touched": False,
    }
    receipt = SingleTouchTestReceipt(
        1, utc_now, str(sealed_dir), observed_seal, manifest_file_sha, sample_ids, n_unique, False, _canonical_json_sha256(receipt_body)
    )
    return stratum_a, stratum_b, safety_summary, observed_seal, configured_seal, 1, receipt


def _resolve_outputs_and_validate_toml(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
) -> tuple[EvalModeGS5B, Path, Path]:
    gov_c, out_c = cfg["governance"], cfg["outputs"]
    if (
        gov_c.get("allow_training_on_eval_only_outputs") is not False
        or gov_c.get("forbid_gse245324_local") is not True
        or gov_c.get("scalar_collapse_forbidden") is not True
    ):
        raise Stage5BGovernanceViolationError("Governance config invariant violated in TOML.")
    eval_mode: EvalModeGS5B = "dev_only" if args.dev_only else "single_touch_unblind"
    if eval_mode == "single_touch_unblind" and not str(gov_c.get("expected_vault_seal_sha256", "")).strip():
        raise Stage5BGovernanceViolationError(
            "Pinned non-empty governance.expected_vault_seal_sha256 in TOML config is required for --unblind-vault."
        )
    out_key = "dev_preflight_report_path" if eval_mode == "dev_only" else "unblind_report_path"
    out_path = (
        (args.output_json if args.output_json.is_absolute() else _REPO_ROOT / args.output_json)
        if args.output_json is not None
        else _REPO_ROOT / str(out_c[out_key])
    )
    receipt_path = _REPO_ROOT / str(out_c["unblind_receipt_path"])
    if eval_mode == "single_touch_unblind" and (out_path.exists() or receipt_path.exists()):
        raise Stage5BSingleTouchGuardError(f"Refusing to overwrite existing single-touch output/receipt: {out_path} / {receipt_path}")
    return eval_mode, out_path, receipt_path


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    with _resolve_path(args.config, args.data_root).open("rb") as fh:
        cfg = tomllib.load(fh)
    eval_mode, out_path, receipt_path = _resolve_outputs_and_validate_toml(args, cfg)

    gov_c, paths_c, cohorts_c, topo_c = cfg["governance"], cfg["paths"], cfg["cohorts"], cfg["topology"]
    dev_dir = _resolve_path(paths_c["dev_dir"], args.data_root)
    manifest_path = _resolve_path(paths_c["vault_manifest_json"], args.data_root)
    sealed_dir = _resolve_path(paths_c["sealed_vault_dir"], args.data_root)
    gtf_path = _resolve_path(paths_c["gencode_gtf_gz"], args.data_root)
    lean_path = _resolve_path(paths_c["lean_proof_path"], args.data_root)

    gate_cfg = _build_gate_config(cfg)
    beta, shuffle_seed = float(topo_c["decoy_sink_beta"]), int(topo_c["shuffle_seed"])
    configured_seal = str(gov_c.get("expected_vault_seal_sha256", "")).strip()

    ast_audit = audit_stage5b_zero_leakage_ast(
        [_resolve_path(p) for p in gov_c["audited_stage5b_modules"]],
        banned_tokens=tuple(str(t) for t in gov_c["eval_only_blocked_models"]),
    )
    perm_audit = _run_permutation_audit(cfg)
    lean_supported = _check_lean_r12_proof(lean_path)
    actual_bench = benchmark.source_hash()
    expected_bench = str(gov_c.get("expected_benchmark_source_hash", EXPECTED_BENCHMARK_SOURCE_HASH)).strip()
    gse24_touched = any(tok in str(p).lower() for p in (dev_dir, manifest_path, sealed_dir, gtf_path, lean_path) for tok in _GSE245324_TOKENS)

    if eval_mode == "dev_only":
        stratum_a, stratum_b, safety_summary, observed_seal, expected_seal, vault_reads, test_receipt = _run_dev_only_branch(
            dev_dir=dev_dir, manifest_path=manifest_path, gtf_path=gtf_path, configured_seal=configured_seal,
            cohorts_c=cohorts_c, beta=beta, shuffle_seed=shuffle_seed, gate_cfg=gate_cfg,
        )
    else:
        stratum_a, stratum_b, safety_summary, observed_seal, expected_seal, vault_reads, test_receipt = _run_unblind_branch(
            manifest_path=manifest_path, sealed_dir=sealed_dir, gtf_path=gtf_path, configured_seal=configured_seal,
            cohorts_c=cohorts_c, beta=beta, shuffle_seed=shuffle_seed, gate_cfg=gate_cfg,
        )

    tot_d037 = int(stratum_a.d037_leak_count) + int(stratum_b.d037_leak_count)
    tot_dev = int(stratum_a.dev_union_overlap_count) + int(stratum_b.dev_union_overlap_count)
    tot_circ = int(stratum_a.circular_label_count) + int(stratum_b.circular_label_count)
    gov_passed = all(
        (
            ast_audit.passed, not ast_audit.violations, not bool(gov_c["allow_training_on_eval_only_outputs"]),
            tot_d037 == 0, tot_dev == 0, tot_circ == 0, not gse24_touched,
            actual_bench == expected_bench == EXPECTED_BENCHMARK_SOURCE_HASH,
            bool(observed_seal) and observed_seal == expected_seal, lean_supported, perm_audit.passed,
            (eval_mode != "dev_only" or vault_reads == 0),
        )
    )
    gov_audit = Stage5BGovernanceAudit(
        ast_audit, bool(gov_c["allow_training_on_eval_only_outputs"]), tot_d037, tot_dev, tot_circ,
        gse24_touched, actual_bench, expected_bench, observed_seal, expected_seal, vault_reads,
        lean_supported, perm_audit, gov_passed,
    )
    report = evaluate_gate_gs5b(
        eval_mode=eval_mode, stratum_a=stratum_a, stratum_b=stratum_b,
        safety_summary=safety_summary, governance_audit=gov_audit, test_receipt=test_receipt, cfg=gate_cfg,
        notes=(f"config_path={args.config}", f"eval_mode={eval_mode}", f"vault_reads_count={vault_reads}", f"lean_proof_checked={lean_path.name}"),
    )
    written_report, written_receipt = _write_outputs_atomic(
        report=report, test_receipt=test_receipt, out_path=out_path, receipt_path=receipt_path
    )
    print(
        json.dumps(
            {
                "eval_mode": report.eval_mode,
                "overall_status": report.overall_status,
                "subgate_statuses": dict(report.subgate_statuses),
                "vault_reads_count": report.governance_audit.vault_reads_count,
                "output_path": str(written_report),
                "receipt_path": str(written_receipt) if written_receipt is not None else None,
                "receipt_sha256": report.test_receipt.receipt_sha256 if report.test_receipt else None,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
