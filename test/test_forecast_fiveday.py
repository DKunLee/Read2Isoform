"""Independent, implementation-blind contract test suite for `read2iso.forecast.fiveday` (`M09-T02b`).

Derived strictly from `docs/m09-fiveday-and-layerb/interface-contract-fiveday.md` (`v1.1`),
`docs/m09-fiveday-and-layerb/interface-contract-tier0b-lean-freeze.md` (`v1.1`),
`docs/m08-contractive-cellstate-ode/interface-contract-{cellstate,model}.md` (`v1.1`),
and mathematical first principles (`R11`, `R16`) without inspecting `src/`, `scripts/`, or `configs/`.

Covers:
- Public surface, `GSE245323_URL`, `GSE245323_SAMPLES` (24-sample manifest), frozen dataclasses,
  lazy `read2iso.forecast` package export, and frozen `M01-M07` `benchmark.source_hash()`.
- `strip_ensembl_version` and `audit_and_load_gse245323_rsem` (`.tar` with `.isoforms.results.gz`
  and directory layouts, exact gene-sum aggregation, `float64` non-negativity, and error guards).
- Oracle 1 (`M9-S1`, duplicate-`ENST`, `Q3`, count conservation): base-ID confirmation detection
  across GENCODE v28/v32 versions, `NaN` masking on `t > 0` in `token_counts` & `token_tpm`,
  `assert_fiveday_confirmation_masked`, static catalog `has_unk`, duplicate-`ENST` rejection,
  exact gene-count conservation (`< 1e-10`), feature re-centering, and `Q3` `dev_gene_counts_by_min_sample_count`.
- Oracle 2 (`M9-S3`, `M9-D3`): exact `project_heldout_samples_onto_pca` reproduction to `< 1e-13`
  under random gene-order permutation, `R16` zero-library-size & gene-set error guards, exact `0.0`
  Day-2 leakage invariance on Test 1 parameters/`c_ode(2)`/`pi_pred(2)`, and strict exclusion of
  version-bumped confirmation & `LAYER_B_CASE_STUDY_GENES` from PCA.
- `SeqDirectFourDay` (`M9-D1` anchor, `< 1e-15` swap invariance, interpolation): uneven replicate
  schedules (`(5, 5, 5, 4, 5)`, `(5, 5, 4, 5)`, and short `S = 4`), `< 1e-15` `0 <-> 1` swap
  invariance on `"tier0b_lean"` & `"full"`, exact linear & natural cubic spline interpolation at
  `query_time=2.0`, and error boundaries.
- Oracle 3 (Synthetic 5-day delayed-ODE validation): end-to-end `run_m09_fiveday_validation` on
  `Days 0, 1, 2, 3, 5` with curved 2D trajectory and finite lag `kappa* = 0.6`, verifying `Gate G3`
  pass, finite `day2_c_interpolation_errors`, finite bootstrap CIs, finite `tpm_sensitivity_summary`,
  and `SeqCoordODE` beating `B0` and `B1` on held-out `Day 2`.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import io
import math
import tarfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from scipy.interpolate import CubicSpline
from torch import nn

import read2iso.benchmark as benchmark_mod
import read2iso.forecast as forecast_pkg
import read2iso.forecast.fiveday as fiveday_mod
from read2iso.forecast.baselines import BaselineFitConfig
from read2iso.forecast.cellstate import CellStateNODE, CellStatePCAResult, fit_training_fold_cellstate_pca
from read2iso.forecast.features import GeneFeatureBundle, IndexedFasta, build_gene_feature_bundle
from read2iso.forecast.fiveday import (
    GSE245323_SAMPLES,
    GSE245323_URL,
    FiveDayCohort,
    FiveDayGeneRecord,
    FiveDayMappingAudit,
    M09FiveDayReport,
    MultiHorizonBootstrapComparison,
    MultiHorizonMetrics,
    RSEMDataset,
    SeqDirectFourDay,
    assert_fiveday_confirmation_masked,
    audit_and_load_gse245323_rsem,
    build_fiveday_cohort,
    project_heldout_samples_onto_pca,
    run_m09_fiveday_validation,
    strip_ensembl_version,
)
from read2iso.forecast.model import GateG3Report, SeqCoordODE, SeqCoordODEConfig
from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    HNRNPD_GENE_ID,
    SAMPLE_COLUMNS_GSE245324,
    SAMPLE_REPLICATES_GSE245324,
    SAMPLE_TIMES_GSE245324,
    GeneCohortRecord,
    GeneTokenization,
    LayerACohort,
    SplicingTokenizer,
    TranscriptStructure,
    compute_active_sites_and_pairs,
)

EXPECTED_BENCHMARK_SOURCE_HASH = "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"
EXPECTED_GSE245323_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245323/suppl/GSE245323_RAW.tar"
EXPECTED_GSE245323_SAMPLES: tuple[tuple[str, float, int], ...] = (
    ("GSM7840858", 0.0, 1),
    ("GSM7840859", 0.0, 2),
    ("GSM7840860", 0.0, 3),
    ("GSM7840861", 0.0, 4),
    ("GSM7840862", 0.0, 5),
    ("GSM7840863", 1.0, 1),
    ("GSM7840864", 1.0, 2),
    ("GSM7840865", 1.0, 3),
    ("GSM7840866", 1.0, 4),
    ("GSM7840867", 1.0, 5),
    ("GSM7840868", 2.0, 1),
    ("GSM7840869", 2.0, 2),
    ("GSM7840870", 2.0, 3),
    ("GSM7840871", 2.0, 4),
    ("GSM7840872", 2.0, 5),
    ("GSM7840873", 3.0, 1),
    ("GSM7840874", 3.0, 2),
    ("GSM7840875", 3.0, 3),
    ("GSM7840876", 3.0, 5),
    ("GSM7840877", 5.0, 1),
    ("GSM7840878", 5.0, 2),
    ("GSM7840879", 5.0, 4),
    ("GSM7840880", 5.0, 5),
    ("GSM7840881", 5.0, 6),
)
FIVE_DAY_TIMES_24 = np.asarray([row[1] for row in EXPECTED_GSE245323_SAMPLES], dtype=np.float64)
FIVE_DAY_TIMES_19 = np.asarray([t for t in FIVE_DAY_TIMES_24 if t != 2.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# Independent synthetic fixture helpers (100% implementation-blind)
# ---------------------------------------------------------------------------


def _base_ensembl_id(identifier: str) -> str:
    """Fixture-local base Ensembl ID helper (keeps synthetic fixtures independent of stubs)."""
    if identifier.startswith(("ENSG", "ENST")) and "." in identifier:
        return identifier.split(".", 1)[0]
    return identifier


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=-1, keepdims=True)


def _make_synthetic_dna(length: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    return "".join(bases[rng.integers(0, 4, size=length)].tolist())


def _plant_splice_signals(seq_list: list[str], exons: tuple[tuple[int, int], ...]) -> None:
    """Plant canonical '+'-strand GT donor and AG acceptor dinucleotides at internal introns."""
    for idx in range(len(exons) - 1):
        don_start = exons[idx][1]
        acc_end = exons[idx + 1][0]
        if don_start + 2 <= len(seq_list):
            seq_list[don_start : don_start + 2] = ["G", "T"]
        if acc_end >= 2:
            seq_list[acc_end - 2 : acc_end] = ["A", "G"]


def _sqanti_feature_row(
    isoform_id: str,
    length: int,
    n_exons: int,
    *,
    coding: bool = True,
    cat: str = "full-splice_match",
    nmd: bool = False,
    cage: bool = True,
) -> dict[str, str]:
    return {
        "isoform": isoform_id,
        "length": str(length),
        "exons": str(n_exons),
        "structural_category": cat,
        "coding": "coding" if coding else "non_coding",
        "CDS_length": str(max(90, length // 2)) if coding else "NA",
        "CDS_start": "30" if coding else "NA",
        "CDS_end": str(max(120, 30 + length // 2)) if coding else "NA",
        "predicted_NMD": "TRUE" if nmd else "FALSE",
        "within_CAGE_peak": "TRUE" if cage else "FALSE",
        "within_polyA_site": "TRUE",
        "polyA_motif_found": "TRUE",
        "filter_result": "Isoform",
    }


def _build_1site_gene(
    gene_id: str,
    *,
    chrom: str = "chr1",
    signal_sign: float = 1.0,
    has_unk: bool = True,
    split: Literal["development", "confirmation"] = "development",
    m2_split: Literal["none", "tuning", "reporting"] = "none",
    is_encoder_train_excluded: bool = False,
    targets_masked: bool = False,
    seed: int = 11,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build an M_g = 1, K_g = 2 cassette-exon gene with planted RBFOX vs PTBP1 contrast."""
    e1 = (300, 500)
    c1 = (900, 1080) if signal_sign > 0 else (900, 1020)
    e2 = (1450, 1750)
    iso_ids = (f"TCONS_{gene_id}_0", f"TCONS_{gene_id}_1")
    structures = [
        TranscriptStructure(iso_ids[0], gene_id, chrom, "+", (e1, e2)),
        TranscriptStructure(iso_ids[1], gene_id, chrom, "+", (e1, c1, e2)),
    ]

    seq_list = list(_make_synthetic_dna(2400, seed=seed))
    _plant_splice_signals(seq_list, (e1, e2))
    _plant_splice_signals(seq_list, (e1, c1, e2))
    if signal_sign > 0:
        for pos in (c1[1] + 10, c1[1] + 30, c1[1] + 50, c1[1] + 70):
            seq_list[pos : pos + 6] = list("TGCATG")
    else:
        for pos in (c1[0] - 75, c1[0] - 55, c1[0] - 35):
            seq_list[pos : pos + 7] = list("TCTCTCT")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})

    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 1

    struct_by_id = {s.transcript_id: s for s in structures}
    ordered = [struct_by_id[tid] for tid in tok.isoform_ids]
    sqanti_rows = {
        ordered[0].transcript_id: _sqanti_feature_row(
            ordered[0].transcript_id,
            ordered[0].spliced_length,
            len(ordered[0].exons),
            nmd=(signal_sign < 0),
            cage=(signal_sign > 0),
        ),
        ordered[1].transcript_id: _sqanti_feature_row(
            ordered[1].transcript_id,
            ordered[1].spliced_length,
            len(ordered[1].exons),
            nmd=(signal_sign > 0),
            cage=(signal_sign < 0),
        ),
    }

    rng = np.random.default_rng(seed + 100)
    p0 = np.array([0.45, 0.45, 0.10], dtype=np.float64) if has_unk else np.array([0.50, 0.50], dtype=np.float64)
    p3 = (
        np.array([0.45 - 0.16 * signal_sign, 0.45 + 0.16 * signal_sign, 0.10], dtype=np.float64)
        if has_unk
        else np.array([0.50 - 0.16 * signal_sign, 0.50 + 0.16 * signal_sign], dtype=np.float64)
    )
    p5 = (
        np.array([0.44 - 0.28 * signal_sign, 0.44 + 0.28 * signal_sign, 0.12], dtype=np.float64)
        if has_unk
        else np.array([0.50 - 0.28 * signal_sign, 0.50 + 0.28 * signal_sign], dtype=np.float64)
    )
    counts = np.vstack([rng.multinomial(240, p).astype(np.float64) for p in (p0, p0, p0, p3, p3, p3, p5, p5, p5)])
    unk_art = np.round(0.7 * counts[:, -1], 6) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = counts[:3].sum(axis=0).astype(np.float64)
    day0_unk_art = float(unk_art[:3].sum())
    day0_unk_iso = float(unk_iso[:3].sum())
    if targets_masked:
        counts[3:, :] = np.nan
        unk_art[3:] = np.nan
        unk_iso[3:] = np.nan

    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split=split,
        m2_split=m2_split,
        is_encoder_train_excluded=is_encoder_train_excluded or (split == "confirmation"),
        isoform_ids=tok.isoform_ids,
        has_unk=has_unk,
        token_names=(*tok.isoform_ids, "UNK") if has_unk else tok.isoform_ids,
        u_transcript_ids=(f"TCONS_{gene_id}_U0",) if has_unk else (),
        token_counts=counts,
        unk_artifact_counts=unk_art,
        unk_isoform_counts=unk_iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=day0_unk_art,
        day0_unk_isoform_count=day0_unk_iso,
        day0_oov_observed_tx_count=1 if has_unk else 0,
        targets_masked=targets_masked,
    )
    feat = build_gene_feature_bundle(rec, tok, ordered, sqanti_rows, fasta)
    return rec, tok, feat


def _build_2x2_gene(
    gene_id: str,
    *,
    chrom: str = "chr2",
    signal_sign: float = 1.0,
    has_unk: bool = True,
    split: Literal["development", "confirmation"] = "development",
    m2_split: Literal["none", "tuning", "reporting"] = "none",
    is_encoder_train_excluded: bool = False,
    targets_masked: bool = False,
    seed: int = 23,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a complete 2x2 (K_g=4, M_g=2) gene with active pair (0, 1) and planted motifs."""
    intervening_nt = 540
    e1 = (200, 400)
    c1 = (700, 790)
    mid = (1100, 1100 + intervening_nt)
    c2 = (1100 + intervening_nt + 320, 1100 + intervening_nt + 420)
    e_end = (1100 + intervening_nt + 750, 1100 + intervening_nt + 1000)

    patterns = ((0, 0), (1, 0), (0, 1), (1, 1))
    iso_ids = tuple(f"TCONS_{gene_id}_{i}" for i in range(4))
    seq_list = list(_make_synthetic_dna(e_end[1] + 500, seed=seed))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}
    for idx, (b1, b2) in enumerate(patterns):
        exons = [e1]
        if b1:
            exons.append(c1)
        exons.append(mid)
        if b2:
            exons.append(c2)
        exons.append(e_end)
        ex_tuple = tuple(exons)
        _plant_splice_signals(seq_list, ex_tuple)
        ts = TranscriptStructure(iso_ids[idx], gene_id, chrom, "+", ex_tuple)
        structures.append(ts)
        sqanti_rows[iso_ids[idx]] = _sqanti_feature_row(
            iso_ids[idx],
            ts.spliced_length,
            len(ex_tuple),
            coding=(idx != 0),
            nmd=(idx == 3),
            cage=(idx % 2 == 0),
        )

    if signal_sign > 0:
        for pos in (c1[1] + 15, c1[1] + 35, c1[1] + 55):
            seq_list[pos : pos + 6] = list("TGCATG")
        for pos in (c2[1] + 20, c2[1] + 45):
            seq_list[pos : pos + 8] = list("TCATTCAT")
    else:
        for pos in (c1[0] - 80, c1[0] - 60, c1[0] - 40):
            seq_list[pos : pos + 7] = list("TCTCTCT")
        for pos in (c2[0] - 80, c2[0] - 60, c2[0] - 40):
            seq_list[pos : pos + 7] = list("TCTCTCT")

    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})
    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 2
    assert tok.active_pairs == ((0, 1),)

    rng = np.random.default_rng(seed + 200)
    c_g = 5 if has_unk else 4
    p0 = np.array([0.23, 0.23, 0.23, 0.23, 0.08], dtype=np.float64)[:c_g]
    p3 = np.array(
        [0.23 - 0.07 * signal_sign, 0.23 + 0.02 * signal_sign, 0.23 - 0.02 * signal_sign, 0.23 + 0.07 * signal_sign, 0.08],
        dtype=np.float64,
    )[:c_g]
    p5 = np.array(
        [0.23 - 0.12 * signal_sign, 0.23 + 0.04 * signal_sign, 0.23 - 0.04 * signal_sign, 0.23 + 0.12 * signal_sign, 0.08],
        dtype=np.float64,
    )[:c_g]
    counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = {0.0: p0, 3.0: p3, 5.0: p5}[t]
        p = p / p.sum()
        counts[s] = rng.multinomial(240, p).astype(np.float64)

    unk_art = np.round(0.7 * counts[:, -1], 6) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = counts[:3].sum(axis=0).astype(np.float64)
    day0_unk_art = float(unk_art[:3].sum())
    day0_unk_iso = float(unk_iso[:3].sum())
    if targets_masked:
        counts[3:, :] = np.nan
        unk_art[3:] = np.nan
        unk_iso[3:] = np.nan

    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split=split,
        m2_split=m2_split,
        is_encoder_train_excluded=is_encoder_train_excluded or (split == "confirmation"),
        isoform_ids=tok.isoform_ids,
        has_unk=has_unk,
        token_names=(*tok.isoform_ids, "UNK") if has_unk else tok.isoform_ids,
        u_transcript_ids=(f"TCONS_{gene_id}_U0",) if has_unk else (),
        token_counts=counts,
        unk_artifact_counts=unk_art,
        unk_isoform_counts=unk_iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=day0_unk_art,
        day0_unk_isoform_count=day0_unk_iso,
        day0_oov_observed_tx_count=1 if has_unk else 0,
        targets_masked=targets_masked,
    )
    feat = build_gene_feature_bundle(rec, tok, structures, sqanti_rows, fasta)
    return rec, tok, feat


def _build_isoform_level_gene(
    gene_id: str,
    *,
    chrom: str = "chr3",
    has_unk: bool = True,
    n_isoforms: int = 3,
    seed: int = 31,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build an M_g = 0 isoform_level gene with `n_isoforms` alternative-TSS isoforms."""
    exons_list = tuple(((200 + 40 * i, 480), (900, 1250)) for i in range(n_isoforms))
    iso_ids = tuple(f"TCONS_{gene_id}_{i}" for i in range(n_isoforms))
    seq_list = list(_make_synthetic_dna(1800, seed=seed))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}
    for idx, ex_tuple in enumerate(exons_list):
        _plant_splice_signals(seq_list, ex_tuple)
        ts = TranscriptStructure(iso_ids[idx], gene_id, chrom, "+", ex_tuple)
        structures.append(ts)
        sqanti_rows[iso_ids[idx]] = _sqanti_feature_row(
            iso_ids[idx],
            ts.spliced_length,
            len(ex_tuple),
            nmd=(idx == n_isoforms - 1),
            cage=(idx == 0),
        )

    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})
    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "isoform_level"

    rng = np.random.default_rng(seed + 400)
    c_g = n_isoforms + (1 if has_unk else 0)
    base_p = np.linspace(1.2, 0.7, c_g, dtype=np.float64)
    base_p /= base_p.sum()
    counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = np.clip(base_p + np.linspace(-0.04, 0.04, c_g) * (t / 5.0), 0.02, None)
        p /= p.sum()
        counts[s] = rng.multinomial(200, p).astype(np.float64)

    unk_art = np.round(0.75 * counts[:, -1], 6) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = counts[:3].sum(axis=0).astype(np.float64)
    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=tok.isoform_ids,
        has_unk=has_unk,
        token_names=(*tok.isoform_ids, "UNK") if has_unk else tok.isoform_ids,
        u_transcript_ids=(f"TCONS_{gene_id}_U0",) if has_unk else (),
        token_counts=counts,
        unk_artifact_counts=unk_art,
        unk_isoform_counts=unk_iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=float(unk_art[:3].sum()),
        day0_unk_isoform_count=float(unk_iso[:3].sum()),
        day0_oov_observed_tx_count=1 if has_unk else 0,
        targets_masked=False,
    )
    feat = build_gene_feature_bundle(rec, tok, structures, sqanti_rows, fasta)
    return rec, tok, feat


def _swap_site_bundle(
    tok: GeneTokenization,
    feat: GeneFeatureBundle,
    site_index: int,
) -> tuple[GeneTokenization, GeneFeatureBundle]:
    """Perform a physically consistent `0 <-> 1` label swap at `site_index`."""
    tok_sw = SplicingTokenizer().swap_site_label(tok, site_index)
    swapped_windows = list(feat.site_windows)
    swapped_windows[site_index] = swapped_windows[site_index].swapped()
    swapped_delta = feat.site_motif_delta.copy()
    swapped_delta[site_index] = -swapped_delta[site_index]
    feat_sw = dataclasses.replace(
        feat,
        site_windows=tuple(swapped_windows),
        site_motif_delta=swapped_delta,
    )
    return tok_sw, feat_sw


def _format_rsem_isoforms_tsv(
    rows: Sequence[tuple[str, str, float, float]],
    *,
    drop_column: str | None = None,
) -> str:
    """Format an RSEM `.isoforms.results` TSV string from `(tx_id, gene_id, expected_count, tpm)`."""
    columns = ["transcript_id", "gene_id", "length", "effective_length", "expected_count", "TPM", "FPKM", "IsoPct"]
    if drop_column is not None:
        columns = [col for col in columns if col != drop_column]
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    for tx_id, gene_id, exp_count, tpm in rows:
        full_row = {
            "transcript_id": tx_id,
            "gene_id": gene_id,
            "length": "1500",
            "effective_length": "1350.0",
            "expected_count": f"{exp_count:.6f}" if math.isfinite(exp_count) else str(exp_count),
            "TPM": f"{tpm:.6f}" if math.isfinite(tpm) else str(tpm),
            "FPKM": "10.00",
            "IsoPct": "50.00",
        }
        writer.writerow([full_row[col] for col in columns])
    return buf.getvalue()


def _format_rsem_genes_tsv(gene_rows: Sequence[tuple[str, str, float, float]]) -> str:
    """Format an optional RSEM `.genes.results` TSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(["gene_id", "transcript_id(s)", "length", "effective_length", "expected_count", "TPM", "FPKM"])
    for gene_id, tx_csv, exp_count, tpm in gene_rows:
        writer.writerow([gene_id, tx_csv, "1500.0", "1350.0", f"{exp_count:.6f}", f"{tpm:.6f}", "10.00"])
    return buf.getvalue()


def _write_rsem_tar_and_dir(
    root: Path,
    samples: Sequence[tuple[str, float, int]],
    tx_gene_pairs: Sequence[tuple[str, str]],
    counts_matrix: np.ndarray,
    tpm_matrix: np.ndarray,
    *,
    include_genes_results: bool = True,
    gzip_dir_files: bool = True,
    drop_column_for_first: str | None = None,
) -> tuple[Path, Path]:
    """Write identical synthetic RSEM matrices as both a `.tar` archive and an extracted directory."""
    tar_path = root / "GSE245323_SYN_RAW.tar"
    dir_path = root / "rsem_extracted"
    dir_path.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "w") as tf:
        for s_idx, (gsm_id, day, rep) in enumerate(samples):
            rows = [
                (tx_id, gene_id, float(counts_matrix[t_idx, s_idx]), float(tpm_matrix[t_idx, s_idx]))
                for t_idx, (tx_id, gene_id) in enumerate(tx_gene_pairs)
            ]
            tsv_text = _format_rsem_isoforms_tsv(
                rows,
                drop_column=drop_column_for_first if s_idx == 0 else None,
            )
            gz_bytes = gzip.compress(tsv_text.encode("utf-8"))
            member_name = f"{gsm_id}_day{int(day)}_rep{rep}.isoforms.results.gz"
            info = tarfile.TarInfo(name=member_name)
            info.size = len(gz_bytes)
            tf.addfile(info, io.BytesIO(gz_bytes))

            if gzip_dir_files:
                (dir_path / member_name).write_bytes(gz_bytes)
            else:
                plain_name = f"{gsm_id}_day{int(day)}_rep{rep}.isoforms.results"
                (dir_path / plain_name).write_text(tsv_text, encoding="utf-8")

            if include_genes_results:
                gene_to_tx: dict[str, list[str]] = {}
                gene_counts: dict[str, float] = {}
                gene_tpms: dict[str, float] = {}
                for tx_id, gene_id, cnt, tpm in rows:
                    gene_to_tx.setdefault(gene_id, []).append(tx_id)
                    gene_counts[gene_id] = gene_counts.get(gene_id, 0.0) + cnt
                    gene_tpms[gene_id] = gene_tpms.get(gene_id, 0.0) + tpm
                g_rows = [(gid, ",".join(gene_to_tx[gid]), gene_counts[gid], gene_tpms[gid]) for gid in sorted(gene_to_tx)]
                g_gz = gzip.compress(_format_rsem_genes_tsv(g_rows).encode("utf-8"))
                g_name = f"{gsm_id}_day{int(day)}_rep{rep}.genes.results.gz"
                g_info = tarfile.TarInfo(name=g_name)
                g_info.size = len(g_gz)
                tf.addfile(g_info, io.BytesIO(g_gz))
                (dir_path / g_name).write_bytes(g_gz)

    return tar_path, dir_path


def _make_rsem_dataset_from_entries(
    samples: Sequence[tuple[str, float, int]],
    tx_entries: Sequence[tuple[str, str, np.ndarray, np.ndarray]],
) -> RSEMDataset:
    """Construct an in-memory `RSEMDataset` from `(tx_id, gene_id, counts_(S,), tpm_(S,))` tuples."""
    n_s = len(samples)
    n_tx = len(tx_entries)
    iso_ids = tuple(e[0] for e in tx_entries)
    iso_gids = tuple(e[1] for e in tx_entries)
    iso_counts = np.vstack([np.asarray(e[2], dtype=np.float64) for e in tx_entries])
    iso_tpm = np.vstack([np.asarray(e[3], dtype=np.float64) for e in tx_entries])
    assert iso_counts.shape == (n_tx, n_s)

    gene_ids = tuple(sorted(set(iso_gids)))
    gid_to_idx = {gid: i for i, gid in enumerate(gene_ids)}
    gene_counts = np.zeros((len(gene_ids), n_s), dtype=np.float64)
    for t_idx, gid in enumerate(iso_gids):
        gene_counts[gid_to_idx[gid]] += iso_counts[t_idx]

    return RSEMDataset(
        sample_ids=tuple(row[0] for row in samples),
        sample_times=np.asarray([row[1] for row in samples], dtype=np.float64),
        sample_replicates=tuple(row[2] for row in samples),
        isoform_ids=iso_ids,
        isoform_gene_ids=iso_gids,
        isoform_expected_counts=iso_counts,
        isoform_tpm=iso_tpm,
        gene_ids=gene_ids,
        gene_expected_counts=gene_counts,
        source_files=tuple(f"{row[0]}.isoforms.results.gz" for row in samples),
    )


def _solve_lagged_ode_scalar(
    times_query: np.ndarray,
    kappa: float,
    forcing_fn,
    *,
    dt: float = 0.002,
) -> np.ndarray:
    """High-accuracy RK4 integration of `du/dt = -kappa * (u - forcing_fn(t))` from `u(0) = 0`."""
    t_max = float(np.max(times_query))
    n_steps = max(1, int(math.ceil(t_max / dt)))
    step = t_max / n_steps
    ts = np.linspace(0.0, t_max, n_steps + 1, dtype=np.float64)
    us = np.zeros(n_steps + 1, dtype=np.float64)
    u = 0.0
    for i in range(n_steps):
        t = float(ts[i])
        k1 = -kappa * (u - forcing_fn(t))
        k2 = -kappa * ((u + 0.5 * step * k1) - forcing_fn(t + 0.5 * step))
        k3 = -kappa * ((u + 0.5 * step * k2) - forcing_fn(t + 0.5 * step))
        k4 = -kappa * ((u + step * k3) - forcing_fn(t + step))
        u = u + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        us[i + 1] = u
    return np.interp(times_query, ts, us)


def _build_synthetic_fiveday_validation_fixture(
    *,
    kappa_true: float = 0.6,
    n_genes_per_chrom: int = 3,
    reads_per_sample: int = 400,
    seed: int = 2026,
) -> tuple[FiveDayCohort, dict[str, GeneTokenization], dict[str, GeneFeatureBundle], RSEMDataset]:
    """Build a deterministic 5-chromosome 5-day cohort (`Days 0, 1, 2, 3, 5`, `(5,5,5,4,5)` reps).

    Includes:
    - True curved 2D differentiation trajectory `c*(t)` recovered by 24 background RSEM genes.
    - `5 * n_genes_per_chrom` development genes (mix of 1-site & 2x2 site-level genes across
      `chr1..chr5`) driven by feature-aligned delayed ODE shifts with `kappa* = 0.6`.
    - 1 masked confirmation gene on `chr8` (`ENSG00000107372.13` in cohort, `.12` in RSEM).
    - Version-bumped `LAYER_B_CASE_STUDY_GENES` (`ENSG00000138668.18`, `ENSG00000130402.11`)
      in `rsem_dataset.gene_ids` to verify `M9-D3` base-ID PCA exclusion.
    """
    rng = np.random.default_rng(seed)
    samples = EXPECTED_GSE245323_SAMPLES
    times = FIVE_DAY_TIMES_24
    n_s = len(samples)

    # Smooth curved 2D latent trajectory c*(t), c*(0) = (0, 0), ||c*(5)|| = 1
    def _c_star(t: float) -> tuple[float, float]:
        frac = t / 5.0
        raw1 = math.sin(0.5 * math.pi * frac)
        raw2 = frac * frac
        norm5 = math.hypot(1.0, 1.0)
        return raw1 / norm5, raw2 / norm5

    unique_days = np.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=np.float64)
    u_lag_by_day = {
        float(d): float(val)
        for d, val in zip(
            unique_days,
            _solve_lagged_ode_scalar(
                unique_days,
                kappa=kappa_true,
                forcing_fn=lambda t: 2.2 * _c_star(t)[0] + 1.8 * _c_star(t)[1],
            ),
            strict=True,
        )
    }

    dev_chroms = ("chr1", "chr2", "chr3", "chr4", "chr5")
    records: list[FiveDayGeneRecord] = []
    tokenizations: dict[str, GeneTokenization] = {}
    features: dict[str, GeneFeatureBundle] = {}
    rsem_tx_entries: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    gene_counter = 0
    for chrom in dev_chroms:
        for j in range(n_genes_per_chrom):
            gene_counter += 1
            gid = f"ENSG0000090{gene_counter:04d}.10"
            base_gid = _base_ensembl_id(gid)
            rsem_gid = f"{base_gid}.9"
            signal_sign = 1.0 if (j % 2 == 0) else -1.0

            if j % 2 == 0:
                base_rec, tok, feat = _build_1site_gene(
                    gid,
                    chrom=chrom,
                    signal_sign=signal_sign,
                    has_unk=True,
                    seed=seed + 17 * gene_counter,
                )
                direction = np.array([-0.55 * signal_sign, 0.55 * signal_sign, 0.0], dtype=np.float64)
                base_logits = np.log(np.array([0.45, 0.45, 0.10], dtype=np.float64))
            else:
                base_rec, tok, feat = _build_2x2_gene(
                    gid,
                    chrom=chrom,
                    signal_sign=signal_sign,
                    has_unk=True,
                    seed=seed + 17 * gene_counter,
                )
                direction = np.array(
                    [-0.45 * signal_sign, 0.10 * signal_sign, -0.10 * signal_sign, 0.45 * signal_sign, 0.0],
                    dtype=np.float64,
                )
                base_logits = np.log(np.array([0.23, 0.23, 0.23, 0.23, 0.08], dtype=np.float64))

            c_g = len(base_rec.token_names)
            token_counts = np.zeros((n_s, c_g), dtype=np.float64)
            token_tpm = np.zeros((n_s, c_g), dtype=np.float64)
            # Effective-length scaling factors so TPM (molecule share theta) differs realistically from read share pi
            eff_len_weights = np.linspace(1.15, 0.85, c_g, dtype=np.float64)
            profile_kind = (gene_counter - 1) % 5
            for s, t in enumerate(times):
                c1, c2 = _c_star(float(t))
                if profile_kind == 0:
                    mod = 0.85 * c1
                elif profile_kind == 1:
                    mod = 0.85 * c2
                elif profile_kind == 2:
                    mod = -0.45 * (c1 + c2)
                elif profile_kind == 3:
                    mod = 0.75 * c1 - 0.35 * c2
                else:
                    mod = -0.35 * c1 + 0.75 * c2
                depth_t = max(
                    100,
                    int(round(reads_per_sample * (1.0 + mod))),
                )
                u_val = u_lag_by_day[float(t)]
                logits = base_logits + u_val * direction
                probs = _softmax_np(logits)
                cnt = rng.multinomial(depth_t, probs).astype(np.float64)
                cnt = np.maximum(cnt, 0.25)  # keep strictly finite and non-degenerate fractional RSEM-like counts
                token_counts[s] = cnt
                token_tpm[s] = cnt * eff_len_weights

            day0_mask = np.isclose(times, 0.0)
            day0_pooled = token_counts[day0_mask].sum(axis=0).astype(np.float64)
            mapped_ensts = tuple(f"ENST0000090{gene_counter:04d}{k}.5" for k in range(len(base_rec.isoform_ids)))
            match_modes: tuple[Literal["exact", "base_id"], ...] = tuple("exact" for _ in mapped_ensts)

            for k, enst in enumerate(mapped_ensts):
                rsem_tx_entries.append((enst, rsem_gid, token_counts[:, k].copy(), token_tpm[:, k].copy()))
            rsem_tx_entries.append((f"ENST0000090{gene_counter:04d}9.5", rsem_gid, token_counts[:, -1].copy(), token_tpm[:, -1].copy()))

            rec_5d = FiveDayGeneRecord(
                gene_id=gid,
                base_gene_id=base_gid,
                chrom=chrom,
                strand="+",
                split="development",
                m2_split="none",
                is_encoder_train_excluded=False,
                isoform_ids=base_rec.isoform_ids,
                mapped_enst_ids=mapped_ensts,
                mapping_match_modes=match_modes,
                has_unk=True,
                token_names=base_rec.token_names,
                token_counts=token_counts,
                token_tpm=token_tpm,
                day0_pooled_counts=day0_pooled,
                day0_oov_observed_tx_count=1,
                targets_masked=False,
            )
            records.append(rec_5d)
            tokenizations[gid] = tok
            features[gid] = feat

    # Add 1 masked confirmation gene on chr8 with bumped version in RSEM (.13 -> .12)
    conf_gid = "ENSG00000107372.13"
    conf_base = _base_ensembl_id(conf_gid)
    conf_rsem_gid = f"{conf_base}.12"
    conf_base_rec, conf_tok, conf_feat = _build_1site_gene(
        conf_gid,
        chrom="chr8",
        signal_sign=1.0,
        has_unk=True,
        split="confirmation",
        m2_split="reporting",
        is_encoder_train_excluded=True,
        targets_masked=True,
        seed=seed + 999,
    )
    conf_counts = np.full((n_s, 3), np.nan, dtype=np.float64)
    conf_tpm = np.full((n_s, 3), np.nan, dtype=np.float64)
    day0_mask = np.isclose(times, 0.0)
    conf_counts[day0_mask] = np.array([120.0, 110.0, 20.0], dtype=np.float64)
    conf_tpm[day0_mask] = np.array([48.0, 44.0, 8.0], dtype=np.float64)
    conf_rsem_counts = np.tile(np.array([120.0, 110.0, 20.0], dtype=np.float64), (n_s, 1))
    conf_rsem_tpm = np.tile(np.array([48.0, 44.0, 8.0], dtype=np.float64), (n_s, 1))
    conf_ensts = ("ENST000001073721.4", "ENST000001073722.4")
    for k, enst in enumerate(conf_ensts):
        rsem_tx_entries.append((enst, conf_rsem_gid, conf_rsem_counts[:, k], conf_rsem_tpm[:, k]))
    rsem_tx_entries.append(("ENST000001073729.4", conf_rsem_gid, conf_rsem_counts[:, 2], conf_rsem_tpm[:, 2]))

    records.append(
        FiveDayGeneRecord(
            gene_id=conf_gid,
            base_gene_id=conf_base,
            chrom="chr8",
            strand="+",
            split="confirmation",
            m2_split="reporting",
            is_encoder_train_excluded=True,
            isoform_ids=conf_base_rec.isoform_ids,
            mapped_enst_ids=conf_ensts,
            mapping_match_modes=("base_id", "base_id"),
            has_unk=True,
            token_names=conf_base_rec.token_names,
            token_counts=conf_counts,
            token_tpm=conf_tpm,
            day0_pooled_counts=conf_counts[day0_mask].sum(axis=0).astype(np.float64),
            day0_oov_observed_tx_count=1,
            targets_masked=True,
        )
    )
    tokenizations[conf_gid] = conf_tok
    features[conf_gid] = conf_feat

    # Add 24 clean curved-trajectory background PCA genes + version-bumped HNRNPD & ACTN4 to RSEMDataset
    for b_idx in range(24):
        bg_gid = f"ENSG0000080{b_idx:04d}.7"
        bg_tx = f"ENST0000080{b_idx:04d}.7"
        counts_vec = np.zeros(n_s, dtype=np.float64)
        for s, t in enumerate(times):
            c1, c2 = _c_star(float(t))
            if b_idx < 6:
                val = 200.0 + 1100.0 * c1
            elif b_idx < 12:
                val = 1300.0 - 1100.0 * c1
            elif b_idx < 18:
                val = 200.0 + 1100.0 * c2
            else:
                val = 1300.0 - 1100.0 * c2
            counts_vec[s] = max(10.0, val + float(rng.normal(0.0, 8.0)))
        rsem_tx_entries.append((bg_tx, bg_gid, counts_vec, counts_vec / 10.0))

    # Version-bumped LAYER_B_CASE_STUDY_GENES (HNRNPD .18 vs .19, ACTN4 .11 vs .12) in RSEMDataset
    for case_gid_v32, bumped_ver in ((HNRNPD_GENE_ID, "18"), (ACTN4_GENE_ID, "11")):
        base_case = _base_ensembl_id(case_gid_v32)
        case_rsem_gid = f"{base_case}.{bumped_ver}"
        case_vals = np.linspace(150.0, 500.0, n_s, dtype=np.float64)
        rsem_tx_entries.append((f"ENST{base_case[4:]}.1", case_rsem_gid, case_vals, case_vals / 5.0))

    rsem_dataset = _make_rsem_dataset_from_entries(samples, rsem_tx_entries)

    n_dev = len(records) - 1
    audit = FiveDayMappingAudit(
        total_gse245324_usable_genes=len(records),
        n_mapped_usable_genes=len(records),
        n_dev_genes=n_dev,
        n_conf_genes_masked=1,
        n_site_level_dev=n_dev,
        n_isoform_level_dev=0,
        exact_version_tx_matches=sum(m == "exact" for r in records for m in r.mapping_match_modes),
        base_id_tx_matches=sum(m == "base_id" for r in records for m in r.mapping_match_modes),
        excluded_no_fsm_genes=0,
        excluded_duplicate_enst_genes=0,
        excluded_missing_in_rsem_genes=0,
        excluded_low_count_genes=0,
        excluded_single_token_genes=0,
        dev_gene_counts_by_min_sample_count={"10.0": n_dev, "15.0": n_dev, "20.0": n_dev},
        per_gene_rows=tuple({"gene_id": r.gene_id, "status": "mapped"} for r in records),
    )
    cohort = FiveDayCohort(
        genes=tuple(records),
        sample_ids=rsem_dataset.sample_ids,
        sample_times=rsem_dataset.sample_times.copy(),
        sample_replicates=rsem_dataset.sample_replicates,
        confirmation_targets_masked=True,
        audit=audit,
    )
    return cohort, tokenizations, features, rsem_dataset


# ---------------------------------------------------------------------------
# 1. Public Surface, Constants, Dataclasses, & Frozen Benchmark Hash
# ---------------------------------------------------------------------------


def test_forecast_package_exports_fiveday_and_frozen_benchmark_hash() -> None:
    assert "fiveday" in forecast_pkg.__all__
    assert forecast_pkg.fiveday is fiveday_mod
    assert benchmark_mod.source_hash() == EXPECTED_BENCHMARK_SOURCE_HASH


def test_gse245323_constants_and_sample_manifest_contract() -> None:
    assert GSE245323_URL == EXPECTED_GSE245323_URL
    assert GSE245323_SAMPLES == EXPECTED_GSE245323_SAMPLES
    assert len(GSE245323_SAMPLES) == 24
    # Replicate counts across Days 0, 1, 2, 3, 5 must be (5, 5, 5, 4, 5)
    counts_by_day: dict[float, int] = {}
    for _gsm, day, _rep in GSE245323_SAMPLES:
        counts_by_day[day] = counts_by_day.get(day, 0) + 1
    assert counts_by_day == {0.0: 5, 1.0: 5, 2.0: 5, 3.0: 4, 5.0: 5}


def test_fiveday_frozen_dataclasses_and_field_schemas() -> None:
    expected_fields: dict[type, tuple[str, ...]] = {
        RSEMDataset: (
            "sample_ids",
            "sample_times",
            "sample_replicates",
            "isoform_ids",
            "isoform_gene_ids",
            "isoform_expected_counts",
            "isoform_tpm",
            "gene_ids",
            "gene_expected_counts",
            "source_files",
        ),
        FiveDayMappingAudit: (
            "total_gse245324_usable_genes",
            "n_mapped_usable_genes",
            "n_dev_genes",
            "n_conf_genes_masked",
            "n_site_level_dev",
            "n_isoform_level_dev",
            "exact_version_tx_matches",
            "base_id_tx_matches",
            "excluded_no_fsm_genes",
            "excluded_duplicate_enst_genes",
            "excluded_missing_in_rsem_genes",
            "excluded_low_count_genes",
            "excluded_single_token_genes",
            "dev_gene_counts_by_min_sample_count",
            "per_gene_rows",
        ),
        FiveDayGeneRecord: (
            "gene_id",
            "base_gene_id",
            "chrom",
            "strand",
            "split",
            "m2_split",
            "is_encoder_train_excluded",
            "isoform_ids",
            "mapped_enst_ids",
            "mapping_match_modes",
            "has_unk",
            "token_names",
            "token_counts",
            "token_tpm",
            "day0_pooled_counts",
            "day0_oov_observed_tx_count",
            "targets_masked",
        ),
        FiveDayCohort: (
            "genes",
            "sample_ids",
            "sample_times",
            "sample_replicates",
            "confirmation_targets_masked",
            "audit",
        ),
        MultiHorizonMetrics: (
            "horizon",
            "eval_time",
            "n_genes",
            "n_changing_genes",
            "total_reads",
            "multinomial_ll_per_read",
            "ceiling_ll_per_read",
            "dm_ll_per_read",
            "gap_closed",
            "mean_ae_all",
            "mean_ae_changing",
            "mean_jsd_all",
            "direction_accuracy",
            "n_direction_tokens",
            "boundary_estimate_rate",
        ),
        MultiHorizonBootstrapComparison: (
            "candidate",
            "reference",
            "horizon",
            "delta_multinomial_ll_per_read",
            "ci95_multinomial_ll_per_read",
            "delta_dm_ll_per_read",
            "ci95_dm_ll_per_read",
            "delta_gap_closed",
            "ci95_gap_closed",
            "delta_mean_ae_all",
            "ci95_mean_ae_all",
            "passes_strictly_positive_ll",
        ),
        M09FiveDayReport: (
            "mapping_audit",
            "cellstate_full_fold_summaries",
            "cellstate_day2_holdout_summaries",
            "day2_c_interpolation_errors",
            "day2_metrics_by_model",
            "day2_comparisons",
            "fourday_metrics_by_model",
            "fourday_comparisons",
            "learned_kappa_summaries",
            "tpm_sensitivity_summary",
            "gate_g3_fiveday",
            "dm_concentration_day2_cv",
            "dm_concentration_fourday_cv",
        ),
    }
    for cls, fields in expected_fields.items():
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
        assert tuple(f.name for f in dataclasses.fields(cls)) == fields
    assert issubclass(SeqDirectFourDay, nn.Module)


# ---------------------------------------------------------------------------
# 2. `strip_ensembl_version` & `audit_and_load_gse245323_rsem`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw_id", "expected"),
    [
        ("ENSG00000107372.13", "ENSG00000107372"),
        ("ENSG00000107372.12", "ENSG00000107372"),
        ("ENST00000376104.7", "ENST00000376104"),
        ("ENSG00000138668.19", "ENSG00000138668"),
        ("ENSG00000130402", "ENSG00000130402"),
        ("ENST00000376104", "ENST00000376104"),
        ("TCONS_00001.1", "TCONS_00001.1"),
        ("UNK", "UNK"),
        ("PB.12.3", "PB.12.3"),
        ("novel", "novel"),
    ],
)
def test_strip_ensembl_version_ensembl_and_non_ensembl_ids(raw_id: str, expected: str) -> None:
    assert strip_ensembl_version(raw_id) == expected


def test_audit_and_load_gse245323_rsem_tar_and_dir_parity_24_samples(tmp_path: Path) -> None:
    rng = np.random.default_rng(701)
    tx_gene_pairs = [
        ("ENST00000100001.4", "ENSG00000100001.8"),
        ("ENST00000100002.2", "ENSG00000100001.8"),
        ("ENST00000200001.5", "ENSG00000200001.3"),
        ("ENST00000050001.1", "ENSG00000050001.9"),
        ("ENST00000050002.6", "ENSG00000050001.9"),
    ]
    counts_mat = np.round(rng.uniform(0.0, 250.0, size=(len(tx_gene_pairs), 24)), 4)
    counts_mat[2, 0] = 0.0  # explicit valid zero observation (R16)
    counts_mat[0, 3] = 42.375  # explicit fractional RSEM posterior count
    tpm_mat = np.round(rng.uniform(0.0, 500.0, size=(len(tx_gene_pairs), 24)), 4)
    tpm_mat[2, 0] = 0.0

    tar_path, dir_path = _write_rsem_tar_and_dir(
        tmp_path,
        GSE245323_SAMPLES,
        tx_gene_pairs,
        counts_mat,
        tpm_mat,
        include_genes_results=True,
        gzip_dir_files=True,
    )

    ds_tar = audit_and_load_gse245323_rsem(tar_path)
    ds_dir = audit_and_load_gse245323_rsem(dir_path)

    for ds in (ds_tar, ds_dir):
        assert isinstance(ds, RSEMDataset)
        assert ds.sample_ids == tuple(row[0] for row in GSE245323_SAMPLES)
        assert ds.sample_times.dtype == np.float64
        assert np.array_equal(ds.sample_times, FIVE_DAY_TIMES_24)
        assert ds.sample_replicates == tuple(row[2] for row in GSE245323_SAMPLES)
        assert len(ds.source_files) == 24
        assert ds.isoform_expected_counts.shape == (len(tx_gene_pairs), 24)
        assert ds.isoform_expected_counts.dtype == np.float64
        assert ds.isoform_tpm.shape == (len(tx_gene_pairs), 24)
        assert ds.isoform_tpm.dtype == np.float64
        assert np.all(np.isfinite(ds.isoform_expected_counts))
        assert np.all(ds.isoform_expected_counts >= 0.0)
        assert np.all(np.isfinite(ds.isoform_tpm))
        assert np.all(ds.isoform_tpm >= 0.0)
        assert ds.gene_ids == tuple(sorted({gid for _, gid in tx_gene_pairs}))
        assert ds.gene_expected_counts.shape == (len(ds.gene_ids), 24)
        assert ds.gene_expected_counts.dtype == np.float64

        # Verify exact transcript-level values and exact gene-sum aggregation
        tx_to_idx = {tid: idx for idx, tid in enumerate(ds.isoform_ids)}
        for orig_idx, (tid, gid) in enumerate(tx_gene_pairs):
            row_i = tx_to_idx[tid]
            assert ds.isoform_gene_ids[row_i] == gid
            assert np.allclose(ds.isoform_expected_counts[row_i], counts_mat[orig_idx], atol=1e-10, rtol=0.0)
            assert np.allclose(ds.isoform_tpm[row_i], tpm_mat[orig_idx], atol=1e-10, rtol=0.0)

        for g_idx, gid in enumerate(ds.gene_ids):
            expected_sum = np.sum(
                [counts_mat[i] for i, (_, g) in enumerate(tx_gene_pairs) if g == gid],
                axis=0,
            )
            assert np.allclose(ds.gene_expected_counts[g_idx], expected_sum, atol=1e-10, rtol=0.0)

    # Exact tar <-> dir parity
    assert ds_tar.isoform_ids == ds_dir.isoform_ids
    assert ds_tar.gene_ids == ds_dir.gene_ids
    assert np.allclose(ds_tar.isoform_expected_counts, ds_dir.isoform_expected_counts, atol=0.0, rtol=0.0)
    assert np.allclose(ds_tar.isoform_tpm, ds_dir.isoform_tpm, atol=0.0, rtol=0.0)
    assert np.allclose(ds_tar.gene_expected_counts, ds_dir.gene_expected_counts, atol=0.0, rtol=0.0)


def test_audit_and_load_gse245323_rsem_plain_uncompressed_dir(tmp_path: Path) -> None:
    samples = (("GSM9000001", 0.0, 1), ("GSM9000002", 1.0, 1), ("GSM9000003", 5.0, 1))
    tx_gene_pairs = [("ENST00000000001.1", "ENSG00000000001.1"), ("ENST00000000002.1", "ENSG00000000001.1")]
    counts_mat = np.array([[10.5, 20.25, 30.75], [5.5, 15.75, 25.25]], dtype=np.float64)
    tpm_mat = np.array([[100.0, 200.0, 300.0], [50.0, 150.0, 250.0]], dtype=np.float64)
    _, dir_path = _write_rsem_tar_and_dir(
        tmp_path,
        samples,
        tx_gene_pairs,
        counts_mat,
        tpm_mat,
        include_genes_results=False,
        gzip_dir_files=False,
    )
    ds = audit_and_load_gse245323_rsem(dir_path, expected_samples=samples)
    assert ds.sample_ids == ("GSM9000001", "GSM9000002", "GSM9000003")
    assert np.allclose(ds.gene_expected_counts[0], np.array([16.0, 36.0, 56.0]), atol=1e-12, rtol=0.0)


def test_audit_and_load_gse245323_rsem_rejects_missing_gsm(tmp_path: Path) -> None:
    present = (("GSM9000001", 0.0, 1), ("GSM9000002", 1.0, 1))
    expected = (*present, ("GSM9000003", 5.0, 1))
    tx_gene_pairs = [("ENST00000000001.1", "ENSG00000000001.1")]
    counts_mat = np.array([[10.0, 20.0]], dtype=np.float64)
    tpm_mat = np.array([[50.0, 60.0]], dtype=np.float64)
    tar_path, dir_path = _write_rsem_tar_and_dir(tmp_path, present, tx_gene_pairs, counts_mat, tpm_mat)

    with pytest.raises(ValueError):
        audit_and_load_gse245323_rsem(tar_path, expected_samples=expected)
    with pytest.raises(ValueError):
        audit_and_load_gse245323_rsem(dir_path, expected_samples=expected)


@pytest.mark.parametrize("missing_col", ["transcript_id", "gene_id", "expected_count", "TPM"])
def test_audit_and_load_gse245323_rsem_rejects_missing_required_columns(tmp_path: Path, missing_col: str) -> None:
    samples = (("GSM9000001", 0.0, 1), ("GSM9000002", 1.0, 1))
    tx_gene_pairs = [("ENST00000000001.1", "ENSG00000000001.1")]
    counts_mat = np.array([[10.0, 20.0]], dtype=np.float64)
    tpm_mat = np.array([[50.0, 60.0]], dtype=np.float64)
    tar_path, _ = _write_rsem_tar_and_dir(
        tmp_path,
        samples,
        tx_gene_pairs,
        counts_mat,
        tpm_mat,
        drop_column_for_first=missing_col,
    )
    with pytest.raises(ValueError):
        audit_and_load_gse245323_rsem(tar_path, expected_samples=samples)


@pytest.mark.parametrize(
    ("bad_count", "bad_tpm"),
    [
        (-0.5, 10.0),
        (10.0, -1.0),
        (float("nan"), 10.0),
        (10.0, float("nan")),
        (float("inf"), 10.0),
        (10.0, float("-inf")),
    ],
)
def test_audit_and_load_gse245323_rsem_rejects_negative_and_nonfinite_values(
    tmp_path: Path,
    bad_count: float,
    bad_tpm: float,
) -> None:
    samples = (("GSM9000001", 0.0, 1), ("GSM9000002", 1.0, 1))
    tx_gene_pairs = [("ENST00000000001.1", "ENSG00000000001.1")]
    counts_mat = np.array([[bad_count, 20.0]], dtype=np.float64)
    tpm_mat = np.array([[bad_tpm, 60.0]], dtype=np.float64)
    tar_path, _ = _write_rsem_tar_and_dir(tmp_path, samples, tx_gene_pairs, counts_mat, tpm_mat)
    with pytest.raises(ValueError):
        audit_and_load_gse245323_rsem(tar_path, expected_samples=samples)


# ---------------------------------------------------------------------------
# 3. Oracle 1 — M9-S1 Base-ID Masking, Duplicate-ENST Rejection, Q3, Conservation
# ---------------------------------------------------------------------------


def test_oracle1_build_fiveday_cohort_base_id_masking_dup_enst_q3_and_conservation(tmp_path: Path) -> None:
    samples = EXPECTED_GSE245323_SAMPLES
    n_s = len(samples)
    times = FIVE_DAY_TIMES_24

    gse245324_records: list[GeneCohortRecord] = []
    gse245324_toks: dict[str, GeneTokenization] = {}
    gse245324_feats: dict[str, GeneFeatureBundle] = {}
    sqanti_rows: list[tuple[str, str, str, str, str, str]] = []  # isoform, chrom, strand, cat, assoc_gene, assoc_tx
    rsem_entries: list[tuple[str, str, np.ndarray, np.ndarray]] = []

    def _register_gene(
        rec: GeneCohortRecord,
        tok: GeneTokenization,
        feat: GeneFeatureBundle,
    ) -> None:
        gse245324_records.append(rec)
        gse245324_toks[rec.gene_id] = tok
        gse245324_feats[rec.gene_id] = feat

    # (1) Valid dev 2x2 gene with exact ENST matches + 1 unmapped RSEM transcript -> has_unk=True
    g_exact = "ENSG00000100001.13"
    r1, t1, f1 = _build_2x2_gene(g_exact, chrom="chr1", has_unk=True, seed=101)
    _register_gene(r1, t1, f1)
    g1_rsem_gid = "ENSG00000100001.12"  # GENCODE v28 bumped gene version
    for idx, tcons in enumerate(r1.isoform_ids):
        enst = f"ENST0000010000{idx + 1}.5"
        sqanti_rows.append((tcons, "chr1", "+", "full-splice_match", g_exact, enst))
        cnt = np.full(n_s, 30.25 + 3.5 * idx, dtype=np.float64)
        rsem_entries.append((enst, g1_rsem_gid, cnt, cnt * 2.0))
    # Unmapped RSEM transcript pooled into UNK
    rsem_entries.append(("ENST00000100099.1", g1_rsem_gid, np.full(n_s, 11.75, dtype=np.float64), np.full(n_s, 23.5, dtype=np.float64)))

    # (2) Valid dev 1-site gene with base-ID ENST matches (.9 vs .8) and ZERO unmapped RSEM tx -> has_unk=False
    g_base = "ENSG00000100002.10"
    r2, t2, f2 = _build_1site_gene(g_base, chrom="chr2", has_unk=False, seed=102)
    _register_gene(r2, t2, f2)
    g2_rsem_gid = "ENSG00000100002.9"
    for idx, tcons in enumerate(r2.isoform_ids):
        sqanti_rows.append((tcons, "chr2", "+", "full-splice_match", g_base, f"ENST0000010002{idx}.9"))
        cnt = np.full(n_s, 25.0 + 10.0 * idx, dtype=np.float64)
        rsem_entries.append((f"ENST0000010002{idx}.8", g2_rsem_gid, cnt, cnt * 1.5))

    # (3) Valid dev 3-isoform isoform_level gene where 2 are FSM and 1 is NIC -> subsetting + feature re-centering!
    g_subset = "ENSG00000100003.7"
    r3, t3, f3 = _build_isoform_level_gene(g_subset, chrom="chr3", has_unk=True, n_isoforms=3, seed=103)
    _register_gene(r3, t3, f3)
    sqanti_rows.append((r3.isoform_ids[0], "chr3", "+", "full-splice_match", g_subset, "ENST00000100030.3"))
    sqanti_rows.append((r3.isoform_ids[1], "chr3", "+", "full-splice_match", g_subset, "ENST00000100031.4"))
    sqanti_rows.append((r3.isoform_ids[2], "chr3", "+", "novel_in_catalog", g_subset, "novel"))
    rsem_entries.append(("ENST00000100030.3", g_subset, np.full(n_s, 40.0, dtype=np.float64), np.full(n_s, 80.0, dtype=np.float64)))
    rsem_entries.append(("ENST00000100031.3", g_subset, np.full(n_s, 35.0, dtype=np.float64), np.full(n_s, 70.0, dtype=np.float64)))
    rsem_entries.append(("ENST00000100039.2", g_subset, np.full(n_s, 15.0, dtype=np.float64), np.full(n_s, 30.0, dtype=np.float64)))

    # (3b) Valid dev 2x2 gene where 3 of 4 isoforms are FSM and 1 is NIC -> active_pairs drops ((0, 1),) -> ()
    g_2x2_sub = "ENSG00000100013.7"
    r3b, t3b, f3b = _build_2x2_gene(g_2x2_sub, chrom="chr6", has_unk=True, seed=113)
    _register_gene(r3b, t3b, f3b)
    for idx in range(3):
        enst = f"ENST0000010013{idx}.2"
        sqanti_rows.append((r3b.isoform_ids[idx], "chr6", "+", "full-splice_match", g_2x2_sub, enst))
        cnt = np.full(n_s, 25.0 + 5.0 * idx, dtype=np.float64)
        rsem_entries.append((enst, g_2x2_sub, cnt, cnt * 2.0))
    sqanti_rows.append((r3b.isoform_ids[3], "chr6", "+", "novel_in_catalog", g_2x2_sub, "novel"))
    rsem_entries.append(("ENST00000100139.2", g_2x2_sub, np.full(n_s, 10.0, dtype=np.float64), np.full(n_s, 20.0, dtype=np.float64)))

    # (4) Q3 low-count dev gene passing 10.0 (min sample count = 12.0), failing 15.0 & 20.0
    g_low12 = "ENSG00000100004.5"
    r4, t4, f4 = _build_1site_gene(g_low12, chrom="chr4", has_unk=False, seed=104)
    _register_gene(r4, t4, f4)
    for idx, tcons in enumerate(r4.isoform_ids):
        enst = f"ENST0000010004{idx}.1"
        sqanti_rows.append((tcons, "chr4", "+", "full-splice_match", g_low12, enst))
        cnt = np.full(n_s, 15.0, dtype=np.float64)
        cnt[10] = 6.0  # sample 10 total = 12.0
        rsem_entries.append((enst, g_low12, cnt, cnt * 2.0))

    # (5) Q3 low-count dev gene passing 10.0 & 15.0 (min sample count = 17.0), failing 20.0
    g_low17 = "ENSG00000100005.5"
    r5, t5, f5 = _build_1site_gene(g_low17, chrom="chr5", has_unk=False, seed=105)
    _register_gene(r5, t5, f5)
    for idx, tcons in enumerate(r5.isoform_ids):
        enst = f"ENST0000010005{idx}.1"
        sqanti_rows.append((tcons, "chr5", "+", "full-splice_match", g_low17, enst))
        cnt = np.full(n_s, 15.0, dtype=np.float64)
        cnt[12] = 8.5  # sample 12 total = 17.0
        rsem_entries.append((enst, g_low17, cnt, cnt * 2.0))

    # (6a) Duplicate-ENST collision (exact same ENST for 2 distinct TCONS FSMs) -> excluded_duplicate_enst_genes
    g_dup_exact = "ENSG00000100006.4"
    r6, t6, f6 = _build_1site_gene(g_dup_exact, chrom="chr1", has_unk=False, seed=106)
    _register_gene(r6, t6, f6)
    for tcons in r6.isoform_ids:
        sqanti_rows.append((tcons, "chr1", "+", "full-splice_match", g_dup_exact, "ENST00000100060.2"))
    rsem_entries.append(("ENST00000100060.2", g_dup_exact, np.full(n_s, 50.0, dtype=np.float64), np.full(n_s, 100.0, dtype=np.float64)))
    rsem_entries.append(("ENST00000100061.2", g_dup_exact, np.full(n_s, 20.0, dtype=np.float64), np.full(n_s, 40.0, dtype=np.float64)))

    # (6b) Duplicate-ENST collision via base ID (.5 vs .6 of same ENST) -> excluded_duplicate_enst_genes
    g_dup_base = "ENSG00000100007.4"
    r7, t7, f7 = _build_1site_gene(g_dup_base, chrom="chr2", has_unk=False, seed=107)
    _register_gene(r7, t7, f7)
    sqanti_rows.append((r7.isoform_ids[0], "chr2", "+", "full-splice_match", g_dup_base, "ENST00000100070.5"))
    sqanti_rows.append((r7.isoform_ids[1], "chr2", "+", "full-splice_match", g_dup_base, "ENST00000100070.6"))
    rsem_entries.append(("ENST00000100070.4", g_dup_base, np.full(n_s, 60.0, dtype=np.float64), np.full(n_s, 120.0, dtype=np.float64)))
    rsem_entries.append(("ENST00000100071.4", g_dup_base, np.full(n_s, 20.0, dtype=np.float64), np.full(n_s, 40.0, dtype=np.float64)))

    # (7) No-FSM gene -> excluded_no_fsm_genes
    g_nofsm = "ENSG00000100008.3"
    r8, t8, f8 = _build_1site_gene(g_nofsm, chrom="chr3", has_unk=False, seed=108)
    _register_gene(r8, t8, f8)
    for tcons in r8.isoform_ids:
        sqanti_rows.append((tcons, "chr3", "+", "novel_in_catalog", g_nofsm, "novel"))
    rsem_entries.append(("ENST00000100080.1", g_nofsm, np.full(n_s, 50.0, dtype=np.float64), np.full(n_s, 100.0, dtype=np.float64)))

    # (8) Missing-in-RSEM gene -> excluded_missing_in_rsem_genes
    g_missing = "ENSG00000100009.3"
    r9, t9, f9 = _build_1site_gene(g_missing, chrom="chr4", has_unk=False, seed=109)
    _register_gene(r9, t9, f9)
    for idx, tcons in enumerate(r9.isoform_ids):
        sqanti_rows.append((tcons, "chr4", "+", "full-splice_match", g_missing, f"ENST0000010009{idx}.1"))

    # (9) Single-token gene (1 mapped FSM, 0 unmapped RSEM transcripts -> C_g == 1) -> excluded_single_token_genes
    g_single = "ENSG00000100010.3"
    r10, t10, f10 = _build_1site_gene(g_single, chrom="chr5", has_unk=False, seed=110)
    _register_gene(r10, t10, f10)
    sqanti_rows.append((r10.isoform_ids[0], "chr5", "+", "full-splice_match", g_single, "ENST00000100100.1"))
    sqanti_rows.append((r10.isoform_ids[1], "chr5", "+", "novel_in_catalog", g_single, "novel"))
    rsem_entries.append(("ENST00000100100.1", g_single, np.full(n_s, 60.0, dtype=np.float64), np.full(n_s, 120.0, dtype=np.float64)))

    # (10) Confirmation gene on chr8 with bumped GENCODE version (.13 in GSE245324 vs .12 in RSEM)
    #      AND unmapped RSEM transcript with 0 Day-0 count and positive Day-5 count (tests static catalog has_unk!)
    g_conf_chr8 = "ENSG00000107372.13"
    rc1, tc1, fc1 = _build_1site_gene(
        g_conf_chr8,
        chrom="chr8",
        has_unk=True,
        split="confirmation",
        m2_split="none",
        is_encoder_train_excluded=True,
        targets_masked=True,
        seed=111,
    )
    _register_gene(rc1, tc1, fc1)
    g_conf_chr8_rsem = "ENSG00000107372.12"
    for idx, tcons in enumerate(rc1.isoform_ids):
        sqanti_rows.append((tcons, "chr8", "+", "full-splice_match", g_conf_chr8, f"ENST0000010737{idx}.13"))
        cnt = np.full(n_s, 45.0 + 10.0 * idx, dtype=np.float64)
        rsem_entries.append((f"ENST0000010737{idx}.12", g_conf_chr8_rsem, cnt, cnt * 3.0))
    unk_cnt = np.where(times == 0.0, 0.0, 12.0).astype(np.float64)
    rsem_entries.append(("ENST00000107379.12", g_conf_chr8_rsem, unk_cnt, unk_cnt * 2.0))

    # (11) Off-chr8/9/18 M02 reporting confirmation gene on chr1 with bumped version (.13 vs .12) & 0 unmapped tx -> has_unk=False
    g_conf_rep = "ENSG00000111111.13"
    rc2, tc2, fc2 = _build_1site_gene(
        g_conf_rep,
        chrom="chr1",
        has_unk=False,
        split="confirmation",
        m2_split="reporting",
        is_encoder_train_excluded=True,
        targets_masked=True,
        seed=112,
    )
    _register_gene(rc2, tc2, fc2)
    g_conf_rep_rsem = "ENSG00000111111.12"
    for idx, tcons in enumerate(rc2.isoform_ids):
        sqanti_rows.append((tcons, "chr1", "+", "full-splice_match", g_conf_rep, f"ENST0000011111{idx}.5"))
        cnt = np.full(n_s, 30.0 + 5.0 * idx, dtype=np.float64)
        rsem_entries.append((f"ENST0000011111{idx}.4", g_conf_rep_rsem, cnt, cnt * 2.0))

    # Write synthetic SQANTI3 classification TSV (.txt.gz)
    sqanti_path = tmp_path / "sqanti_classification.txt.gz"
    with gzip.open(sqanti_path, "wt", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, delimiter="\t")
        writer.writerow(["isoform", "chrom", "strand", "length", "exons", "structural_category", "associated_gene", "associated_transcript", "filter_result"])
        for iso, chrom, strand, cat, agene, atx in sqanti_rows:
            writer.writerow([iso, chrom, strand, "1500", "3", cat, agene, atx, "Isoform"])

    gse245324_cohort = LayerACohort(
        sample_ids=SAMPLE_COLUMNS_GSE245324,
        sample_times=np.asarray(SAMPLE_TIMES_GSE245324, dtype=np.float64),
        sample_replicates=np.asarray(SAMPLE_REPLICATES_GSE245324, dtype=np.int64),
        genes=tuple(sorted(gse245324_records, key=lambda r: r.gene_id)),
        confirmation_targets_masked=True,
        min_sample_reads=20,
        min_day0_isoform_share=0.05,
    )
    rsem_ds = _make_rsem_dataset_from_entries(samples, rsem_entries)

    cohort_5d, toks_5d, feats_5d = build_fiveday_cohort(
        gse245324_cohort,
        gse245324_toks,
        gse245324_feats,
        sqanti_path,
        rsem_ds,
        min_sample_count=20.0,
        min_day0_share=0.05,
    )

    assert isinstance(cohort_5d, FiveDayCohort)
    assert cohort_5d.confirmation_targets_masked is True
    assert_fiveday_confirmation_masked(cohort_5d)

    rec_by_gid = {r.gene_id: r for r in cohort_5d.genes}
    expected_surviving = {g_exact, g_base, g_subset, g_2x2_sub, g_conf_chr8, g_conf_rep}
    assert set(rec_by_gid.keys()) == expected_surviving

    # Duplicate-ENST genes strictly excluded (zero double counting)
    assert g_dup_exact not in rec_by_gid
    assert g_dup_base not in rec_by_gid
    assert cohort_5d.audit.excluded_duplicate_enst_genes == 2
    assert cohort_5d.audit.excluded_no_fsm_genes >= 1
    assert cohort_5d.audit.excluded_missing_in_rsem_genes >= 1
    assert cohort_5d.audit.excluded_low_count_genes >= 2
    assert cohort_5d.audit.excluded_single_token_genes >= 1

    # Audit consistency and exact vs base-ID match counts
    audit = cohort_5d.audit
    assert audit.total_gse245324_usable_genes == len(gse245324_records)
    assert audit.n_mapped_usable_genes == 6
    assert audit.n_dev_genes == 4
    assert audit.n_conf_genes_masked == 2
    assert audit.n_site_level_dev + audit.n_isoform_level_dev == audit.n_dev_genes
    assert audit.n_site_level_dev == 3
    assert audit.n_isoform_level_dev == 1
    assert audit.exact_version_tx_matches == sum(m == "exact" for r in cohort_5d.genes for m in r.mapping_match_modes)
    assert audit.base_id_tx_matches == sum(m == "base_id" for r in cohort_5d.genes for m in r.mapping_match_modes)
    assert audit.exact_version_tx_matches == 8  # 4 from g_exact + 1 from g_subset + 3 from g_2x2_sub
    assert audit.base_id_tx_matches == 7  # 2 from g_base + 1 from g_subset + 2 from g_conf_chr8 + 2 from g_conf_rep

    # Q3 read-only diagnostic survival counts at {"10.0", "15.0", "20.0"}
    q3_counts = audit.dev_gene_counts_by_min_sample_count
    assert set(q3_counts.keys()) == {"10.0", "15.0", "20.0"}
    assert q3_counts["10.0"] >= q3_counts["15.0"] >= q3_counts["20.0"]
    assert q3_counts["20.0"] == 4
    assert q3_counts["15.0"] == 5  # adds g_low17 (min=17.0)
    assert q3_counts["10.0"] == 6  # adds g_low12 (min=12.0)

    # M9-S1 Base-ID confirmation masking and confirmation-safe static `has_unk`
    for conf_gid, expected_unk in ((g_conf_chr8, True), (g_conf_rep, False)):
        crec = rec_by_gid[conf_gid]
        assert crec.split == "confirmation"
        assert crec.base_gene_id == strip_ensembl_version(conf_gid)
        assert crec.targets_masked is True
        assert crec.is_encoder_train_excluded is True
        assert crec.has_unk is expected_unk
        assert np.all(np.isfinite(crec.token_counts[times == 0.0]))
        assert np.all(np.isfinite(crec.token_tpm[times == 0.0]))
        assert np.all(np.isnan(crec.token_counts[times > 0.0]))
        assert np.all(np.isnan(crec.token_tpm[times > 0.0]))
        assert np.allclose(crec.day0_pooled_counts, crec.token_counts[times == 0.0].sum(axis=0), atol=1e-10, rtol=0.0)

    # Exact gene-count conservation (< 1e-10) on every unmasked development gene
    rsem_gene_by_base = {strip_ensembl_version(gid): rsem_ds.gene_expected_counts[i] for i, gid in enumerate(rsem_ds.gene_ids)}
    for dev_gid in (g_exact, g_base, g_subset, g_2x2_sub):
        drec = rec_by_gid[dev_gid]
        assert drec.split == "development"
        assert drec.targets_masked is False
        assert np.all(np.isfinite(drec.token_counts))
        assert np.all(np.isfinite(drec.token_tpm))
        expected_total = rsem_gene_by_base[drec.base_gene_id]
        assert np.allclose(drec.token_counts.sum(axis=1), expected_total, atol=1e-10, rtol=0.0)
        assert np.allclose(drec.day0_pooled_counts, drec.token_counts[times == 0.0].sum(axis=0), atol=1e-10, rtol=0.0)

    # Verify subsetted genes recomputed active sites/pairs (`compute_active_sites_and_pairs`) & re-centered features
    assert toks_5d[g_exact].active_pairs == ((0, 1),)
    sub2x2_tok = toks_5d[g_2x2_sub]
    sub2x2_feat = feats_5d[g_2x2_sub]
    assert len(rec_by_gid[g_2x2_sub].isoform_ids) == 3
    assert sub2x2_tok.active_pairs == ()  # incomplete 2x2 after dropping 1 NIC isoform
    assert np.allclose(sub2x2_feat.tier0a_centered.mean(axis=0), 0.0, atol=1e-12, rtol=0.0)
    assert np.allclose(sub2x2_feat.tier0b_iso_centered.mean(axis=0), 0.0, atol=1e-12, rtol=0.0)

    sub_rec = rec_by_gid[g_subset]
    sub_tok = toks_5d[g_subset]
    sub_feat = feats_5d[g_subset]
    assert len(sub_rec.isoform_ids) == 2
    assert sub_rec.has_unk is True
    assert sub_rec.token_names == (*sub_rec.isoform_ids, "UNK")
    assert sub_tok.isoform_ids == sub_rec.isoform_ids
    active_sites, active_pairs, _, design_rank = compute_active_sites_and_pairs(sub_tok.b_binary)
    assert sub_tok.active_site_indices == active_sites
    assert sub_tok.active_pairs == active_pairs
    assert sub_tok.design_rank == design_rank
    assert sub_feat.tier0a_centered.shape[0] == 2
    assert sub_feat.tier0b_iso_centered.shape[0] == 2
    assert np.allclose(sub_feat.tier0a_centered.mean(axis=0), 0.0, atol=1e-12, rtol=0.0)
    assert np.allclose(sub_feat.tier0b_iso_centered.mean(axis=0), 0.0, atol=1e-12, rtol=0.0)


def test_assert_fiveday_confirmation_masked_rejects_leaks() -> None:
    cohort, _, _, _ = _build_synthetic_fiveday_validation_fixture(n_genes_per_chrom=1, seed=303)
    assert_fiveday_confirmation_masked(cohort)

    # (a) cohort.confirmation_targets_masked = False
    with pytest.raises(ValueError):
        assert_fiveday_confirmation_masked(dataclasses.replace(cohort, confirmation_targets_masked=False))

    conf_idx = next(i for i, r in enumerate(cohort.genes) if r.split == "confirmation")
    conf_rec = cohort.genes[conf_idx]

    # (b) confirmation record with targets_masked=False
    bad_genes = list(cohort.genes)
    bad_genes[conf_idx] = dataclasses.replace(conf_rec, targets_masked=False)
    with pytest.raises(ValueError):
        assert_fiveday_confirmation_masked(dataclasses.replace(cohort, genes=tuple(bad_genes)))

    # (c) single finite t > 0 entry in token_counts
    leaked_counts = conf_rec.token_counts.copy()
    first_pos_idx = int(np.flatnonzero(cohort.sample_times > 0.0)[0])
    leaked_counts[first_pos_idx, 0] = 1.0
    bad_genes = list(cohort.genes)
    bad_genes[conf_idx] = dataclasses.replace(conf_rec, token_counts=leaked_counts)
    with pytest.raises(ValueError):
        assert_fiveday_confirmation_masked(dataclasses.replace(cohort, genes=tuple(bad_genes)))

    # (d) single finite t > 0 entry in token_tpm
    leaked_tpm = conf_rec.token_tpm.copy()
    leaked_tpm[first_pos_idx, 0] = 0.0
    bad_genes = list(cohort.genes)
    bad_genes[conf_idx] = dataclasses.replace(conf_rec, token_tpm=leaked_tpm)
    with pytest.raises(ValueError):
        assert_fiveday_confirmation_masked(dataclasses.replace(cohort, genes=tuple(bad_genes)))

    # (e) chr8 gene mislabeled as development with finite t > 0 counts
    dev_idx = next(i for i, r in enumerate(cohort.genes) if r.split == "development")
    bad_genes = list(cohort.genes)
    bad_genes[dev_idx] = dataclasses.replace(cohort.genes[dev_idx], chrom="chr8")
    with pytest.raises(ValueError):
        assert_fiveday_confirmation_masked(dataclasses.replace(cohort, genes=tuple(bad_genes)))


# ---------------------------------------------------------------------------
# 4. Oracle 2 — M9-S3 & M9-D3 PCA Projection, Gene Alignment, & Zero Day-2 Leak
# ---------------------------------------------------------------------------


def test_oracle2_project_heldout_samples_onto_pca_exact_and_permuted_gene_order() -> None:
    rng = np.random.default_rng(404)
    n_genes = 28
    # Intentionally unsorted gene IDs + non-leading Day-0 columns in sample_times
    gene_ids = [f"ENSG_PCA_{i:02d}.3" for i in range(n_genes)]
    train_times = np.array([1.0, 0.0, 3.0, 0.0, 5.0, 1.0, 3.0, 5.0], dtype=np.float64)
    train_sids = tuple(f"TR_{i}" for i in range(len(train_times)))
    heldout_counts = np.zeros((n_genes, 5), dtype=np.float64)
    train_counts = np.zeros((n_genes, len(train_times)), dtype=np.float64)

    for s, t in enumerate(train_times):
        frac = t / 5.0
        train_counts[:14, s] = 150.0 + 400.0 * math.sin(0.5 * math.pi * frac) + rng.uniform(1.0, 20.0, size=14)
        train_counts[14:, s] = 150.0 + 400.0 * (frac**2) + rng.uniform(1.0, 20.0, size=14)
    for s in range(5):
        frac = 2.0 / 5.0
        heldout_counts[:14, s] = 150.0 + 400.0 * math.sin(0.5 * math.pi * frac) + rng.uniform(1.0, 20.0, size=14)
        heldout_counts[14:, s] = 150.0 + 400.0 * (frac**2) + rng.uniform(1.0, 20.0, size=14)

    pca_res = fit_training_fold_cellstate_pca(
        train_counts,
        train_times,
        gene_ids=gene_ids,
        sample_ids=train_sids,
    )

    # Exact reproduction on training samples in canonical order
    proj_train = project_heldout_samples_onto_pca(
        pca_res,
        train_counts,
        train_counts,
        gene_ids=gene_ids,
    )
    assert proj_train.shape == pca_res.c_hat.shape
    assert proj_train.dtype == np.float64
    assert float(np.max(np.abs(proj_train - pca_res.c_hat))) < 1e-13

    # Exact reproduction under random gene-row permutation (M9-D3)
    perm = rng.permutation(n_genes)
    perm_gene_ids = [gene_ids[i] for i in perm]
    proj_train_perm = project_heldout_samples_onto_pca(
        pca_res,
        train_counts[perm],
        train_counts[perm],
        gene_ids=perm_gene_ids,
    )
    assert float(np.max(np.abs(proj_train_perm - pca_res.c_hat))) < 1e-13

    # Held-out Day-2 projection matches independent analytical formula and is invariant to permutation & library scaling
    proj_heldout = project_heldout_samples_onto_pca(
        pca_res,
        train_counts,
        heldout_counts,
        gene_ids=gene_ids,
    )
    proj_heldout_perm = project_heldout_samples_onto_pca(
        pca_res,
        train_counts[perm],
        heldout_counts[perm],
        gene_ids=perm_gene_ids,
    )
    assert float(np.max(np.abs(proj_heldout_perm - proj_heldout))) < 1e-13

    # Independent analytical oracle directly from Section 3.3 of interface-contract-fiveday.md
    idx_map = {gid: i for i, gid in enumerate(gene_ids)}
    order = [idx_map[gid] for gid in pca_res.gene_ids]
    tr_aligned = train_counts[order, :]
    ho_aligned = heldout_counts[order, :]
    x_tr = np.log2(1.0 + 1e6 * (tr_aligned / tr_aligned.sum(axis=0, keepdims=True))).T  # (S_tr, G)
    x_ho = np.log2(1.0 + 1e6 * (ho_aligned / ho_aligned.sum(axis=0, keepdims=True))).T  # (S_ho, G)
    mean_tr = x_tr.mean(axis=0, keepdims=True)
    u_tr = (x_tr - mean_tr) @ pca_res.components.T
    u_ho = (x_ho - mean_tr) @ pca_res.components.T
    day0_mask = np.isclose(pca_res.sample_times, 0.0)
    u0_mean = u_tr[day0_mask].mean(axis=0, keepdims=True)
    expected_ho = (u_ho - u0_mean) / pca_res.span_scale
    assert float(np.max(np.abs(proj_heldout - expected_ho))) < 1e-13

    # Library-size scaling invariance (CPM)
    proj_heldout_scaled = project_heldout_samples_onto_pca(
        pca_res,
        train_counts,
        heldout_counts * 5.0,
        gene_ids=gene_ids,
    )
    assert float(np.max(np.abs(proj_heldout_scaled - proj_heldout))) < 1e-13


def test_project_heldout_samples_onto_pca_error_boundaries() -> None:
    rng = np.random.default_rng(405)
    gene_ids = [f"G_{i:02d}" for i in range(10)]
    train_times = np.array([0.0, 0.0, 3.0, 5.0], dtype=np.float64)
    train_counts = rng.uniform(50.0, 500.0, size=(10, 4))
    train_counts[:5, 2:] += 300.0
    heldout_counts = rng.uniform(50.0, 500.0, size=(10, 2))
    pca_res = fit_training_fold_cellstate_pca(
        train_counts,
        train_times,
        gene_ids=gene_ids,
        sample_ids=("S0", "S1", "S2", "S3"),
    )

    # Duplicate gene_ids
    with pytest.raises(ValueError):
        project_heldout_samples_onto_pca(pca_res, train_counts, heldout_counts, gene_ids=[gene_ids[0], *gene_ids[:-1]])

    # Missing / extra gene_id
    with pytest.raises(ValueError):
        project_heldout_samples_onto_pca(pca_res, train_counts[:-1], heldout_counts[:-1], gene_ids=gene_ids[:-1])
    with pytest.raises(ValueError):
        project_heldout_samples_onto_pca(pca_res, train_counts, heldout_counts, gene_ids=[*gene_ids[:-1], "EXTRA_G"])

    # Zero-sum held-out library size (R16 zero-denominator guard)
    zero_ho = heldout_counts.copy()
    zero_ho[:, 1] = 0.0
    with pytest.raises(ValueError):
        project_heldout_samples_onto_pca(pca_res, train_counts, zero_ho, gene_ids=gene_ids)

    # Zero-sum training library size (R16)
    zero_tr = train_counts.copy()
    zero_tr[:, 0] = 0.0
    with pytest.raises(ValueError):
        project_heldout_samples_onto_pca(pca_res, zero_tr, heldout_counts, gene_ids=gene_ids)

    # Negative, NaN, and Inf held-out counts
    for bad_val in (-1.0, float("nan"), float("inf")):
        bad_ho = heldout_counts.copy()
        bad_ho[0, 0] = bad_val
        with pytest.raises(ValueError):
            project_heldout_samples_onto_pca(pca_res, train_counts, bad_ho, gene_ids=gene_ids)


def test_oracle2_zero_day2_leakage_and_versioned_forbidden_pca_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    cohort, toks, feats, rsem_ds = _build_synthetic_fiveday_validation_fixture(
        kappa_true=0.6,
        n_genes_per_chrom=1,
        reads_per_sample=250,
        seed=512,
    )
    probe_rec = next(r for r in cohort.genes if r.split == "development")
    probe_tok = toks[probe_rec.gene_id]
    probe_feat = feats[probe_rec.gene_id]

    fast_model_cfg = SeqCoordODEConfig(variant="tier0b_lean", max_epochs=1, patience=1, batch_genes=32, seed=77)
    fast_base_cfg = BaselineFitConfig(max_epochs=2, patience=1, n_bootstrap=5, seed=77)

    # Capture Test 1 fitted state_dicts, c_ode(2), pi_pred(2), and every PCA gene_ids set
    orig_fit_ode = SeqCoordODE.fit_fold_multiday
    orig_fit_direct = SeqDirectFourDay.fit_fold
    orig_fit_standalone = CellStateNODE.fit_standalone
    orig_fit_pca = getattr(fiveday_mod, "fit_training_fold_cellstate_pca", fit_training_fold_cellstate_pca)

    def _run_with_capture(
        run_cohort: FiveDayCohort,
        run_rsem: RSEMDataset,
    ) -> tuple[M09FiveDayReport, list[dict[str, np.ndarray]], list[np.ndarray], list[np.ndarray], list[tuple[str, ...]]]:
        t1_states: list[dict[str, np.ndarray]] = []
        t1_c2: list[np.ndarray] = []
        t1_pi2: list[np.ndarray] = []
        pca_gene_lists: list[tuple[str, ...]] = []

        def _spy_fit_ode(self: SeqCoordODE, *args, **kwargs):
            out = orig_fit_ode(self, *args, **kwargs)
            stimes = np.asarray(kwargs["sample_times"], dtype=np.float64)
            if not np.any(np.isclose(stimes, 2.0)):
                t1_states.append({k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()})
                cell_nodes = [m for m in self.modules() if isinstance(m, CellStateNODE)]
                if cell_nodes:
                    with torch.no_grad():
                        c_traj = cell_nodes[0].integrate([0.0, 2.0]).c[-1].detach().cpu().numpy().copy()
                    t1_c2.append(c_traj)
                t1_pi2.append(self.predict_gene_times(probe_rec, probe_tok, probe_feat, [2.0]).copy())
            return out

        def _spy_fit_standalone(self: CellStateNODE, pca_result: CellStatePCAResult, *args, **kwargs):
            out = orig_fit_standalone(self, pca_result, *args, **kwargs)
            if not np.any(np.isclose(pca_result.sample_times, 2.0)):
                t1_states.append({k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()})
                with torch.no_grad():
                    c_traj = self.integrate([0.0, 2.0]).c[-1].detach().cpu().numpy().copy()
                t1_c2.append(c_traj)
            return out

        def _spy_fit_direct(self: SeqDirectFourDay, *args, **kwargs):
            out = orig_fit_direct(self, *args, **kwargs)
            stimes = np.asarray(kwargs["sample_times"], dtype=np.float64)
            if not np.any(np.isclose(stimes, 2.0)):
                t1_states.append({k: v.detach().cpu().numpy().copy() for k, v in self.state_dict().items()})
                t1_pi2.append(self.predict_interpolated_time(probe_rec, probe_tok, probe_feat, 2.0, interp_mode="linear").copy())
            return out

        def _spy_fit_pca(*args, **kwargs) -> CellStatePCAResult:
            res = orig_fit_pca(*args, **kwargs)
            pca_gene_lists.append(res.gene_ids)
            return res

        monkeypatch.setattr(SeqCoordODE, "fit_fold_multiday", _spy_fit_ode)
        monkeypatch.setattr(CellStateNODE, "fit_standalone", _spy_fit_standalone)
        monkeypatch.setattr(SeqDirectFourDay, "fit_fold", _spy_fit_direct)
        if hasattr(fiveday_mod, "fit_training_fold_cellstate_pca"):
            monkeypatch.setattr(fiveday_mod, "fit_training_fold_cellstate_pca", _spy_fit_pca)

        rep = run_m09_fiveday_validation(
            run_cohort,
            toks,
            feats,
            run_rsem,
            model_cfg=fast_model_cfg,
            baseline_cfg=fast_base_cfg,
        )
        return rep, t1_states, t1_c2, t1_pi2, pca_gene_lists

    rep_orig, states_orig, c2_orig, pi2_orig, pca_genes_orig = _run_with_capture(cohort, rsem_ds)
    assert len(t1_c2 := c2_orig) > 0
    assert len(pi2_orig) > 0
    assert len(states_orig) > 0

    # (A) M9-D3: version-bumped confirmation gene & LAYER_B_CASE_STUDY_GENES strictly excluded from PCA
    forbidden_rsem_ids = {"ENSG00000107372.12", "ENSG00000138668.18", "ENSG00000130402.11"}
    assert forbidden_rsem_ids.issubset(set(rsem_ds.gene_ids))
    assert len(pca_genes_orig) > 0
    for g_tuple in pca_genes_orig:
        assert forbidden_rsem_ids.isdisjoint(set(g_tuple))

    # (B) Simultaneous M9-D3 + M9-S3 perturbation:
    #     - Mutate the 3 forbidden version-bumped RSEM genes x1000 across ALL 24 samples
    #     - Mutate Day 2 RSEM counts with strictly distinct per-gene multipliers (10x, 20x, ...) and Day 2 token_counts x100
    #     -> Test 1 fitted parameters, c_ode(2), pi_pred(2), dm_concentration_day2_cv, & training PCA basis must change by EXACT 0.0!
    day2_mask = np.isclose(cohort.sample_times, 2.0)
    mut_rsem_gene = rsem_ds.gene_expected_counts.copy()
    mut_rsem_iso = rsem_ds.isoform_expected_counts.copy()
    scale_by_gid: dict[str, float] = {}
    dev_rank = 0
    for i, gid in enumerate(rsem_ds.gene_ids):
        if gid in forbidden_rsem_ids:
            mut_rsem_gene[i, :] *= 1000.0
            scale_by_gid[gid] = -1.0  # sentinel: all-samples x1000
        else:
            dev_rank += 1
            mult = 10.0 * float(dev_rank)
            mut_rsem_gene[i, day2_mask] *= mult
            scale_by_gid[gid] = mult
    for i, gid in enumerate(rsem_ds.isoform_gene_ids):
        mult = scale_by_gid[gid]
        if mult < 0.0:
            mut_rsem_iso[i, :] *= 1000.0
        else:
            mut_rsem_iso[i, day2_mask] *= mult
    rsem_mut = dataclasses.replace(rsem_ds, gene_expected_counts=mut_rsem_gene, isoform_expected_counts=mut_rsem_iso)

    mut_genes: list[FiveDayGeneRecord] = []
    for rec in cohort.genes:
        if rec.split == "development":
            tc = rec.token_counts.copy()
            tc[day2_mask, 0] *= 100.0
            mut_genes.append(dataclasses.replace(rec, token_counts=tc))
        else:
            mut_genes.append(rec)
    cohort_mut = dataclasses.replace(cohort, genes=tuple(mut_genes))

    rep_day2, states_day2, c2_day2, pi2_day2, _ = _run_with_capture(cohort_mut, rsem_mut)

    assert len(states_day2) == len(states_orig)
    for st_a, st_b in zip(states_orig, states_day2, strict=True):
        assert st_a.keys() == st_b.keys()
        for key in st_a:
            assert float(np.max(np.abs(st_a[key] - st_b[key]))) == 0.0
    for ca, cb in zip(t1_c2, c2_day2, strict=True):
        assert float(np.max(np.abs(ca - cb))) == 0.0
    for pa, pb in zip(pi2_orig, pi2_day2, strict=True):
        assert float(np.max(np.abs(pa - pb))) == 0.0
    # Every training-fold PCA basis field must be bit-identical while projected held-out `c_hat_day2_mean` reflects the non-uniform mutation
    for s_orig, s_mut in zip(rep_orig.cellstate_day2_holdout_summaries, rep_day2.cellstate_day2_holdout_summaries, strict=True):
        orig_basis = {k: v for k, v in s_orig.items() if k != "c_hat_day2_mean"}
        mut_basis = {k: v for k, v in s_mut.items() if k != "c_hat_day2_mean"}
        assert mut_basis == orig_basis
        if "c_hat_day2_mean" in s_orig and "c_hat_day2_mean" in s_mut:
            assert s_mut["c_hat_day2_mean"] != s_orig["c_hat_day2_mean"]
    assert rep_day2.dm_concentration_day2_cv == rep_orig.dm_concentration_day2_cv


# ---------------------------------------------------------------------------
# 5. `SeqDirectFourDay` — M9-D1 Uneven Replicates, < 1e-15 Swap, Interpolation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["tier0a_only", "tier0b_lean", "full"])
@pytest.mark.parametrize(
    ("schedule", "target_times"),
    [
        (FIVE_DAY_TIMES_24, (1.0, 2.0, 3.0, 5.0)),
        (FIVE_DAY_TIMES_19, (1.0, 3.0, 5.0)),
        (np.array([0.0, 0.0, 1.0, 3.0], dtype=np.float64), (1.0, 3.0)),  # S=4 < 9: proves no baselines.py:659 [3:9] slice
    ],
)
def test_seq_direct_fourday_uneven_schedules_and_m9_d1_anchor_guard(
    variant: Literal["tier0a_only", "tier0b_lean", "full"],
    schedule: np.ndarray,
    target_times: tuple[float, ...],
) -> None:
    cohort, toks, feats, _ = _build_synthetic_fiveday_validation_fixture(n_genes_per_chrom=1, seed=601)
    dev_recs = [r for r in cohort.genes if r.split == "development"]

    # Slice or adapt records to match the target schedule
    if len(schedule) == 24:
        adapted = dev_recs
    elif len(schedule) == 19:
        mask19 = ~np.isclose(cohort.sample_times, 2.0)
        adapted = [
            dataclasses.replace(
                r,
                token_counts=r.token_counts[mask19].copy(),
                token_tpm=r.token_tpm[mask19].copy(),
                day0_pooled_counts=r.token_counts[mask19][np.isclose(schedule, 0.0)].sum(axis=0),
            )
            for r in dev_recs
        ]
    else:
        idx4 = [0, 1, 5, 15]
        adapted = [
            dataclasses.replace(
                r,
                token_counts=r.token_counts[idx4].copy(),
                token_tpm=r.token_tpm[idx4].copy(),
                day0_pooled_counts=r.token_counts[idx4][:2].sum(axis=0),
            )
            for r in dev_recs
        ]

    model = SeqDirectFourDay(target_times, variant=variant)
    summary = model.fit_fold(
        adapted[:3],
        adapted[3:],
        toks,
        feats,
        sample_times=schedule,
        dm_concentration=50.0,
        cfg=BaselineFitConfig(max_epochs=8, patience=4, seed=13),
    )
    assert isinstance(summary, dict)

    for rec in adapted[3:]:
        preds = model.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id])
        assert preds.shape == (len(target_times), len(rec.token_names))
        assert preds.dtype == np.float64
        assert np.all(np.isfinite(preds))
        assert np.all(preds >= 0.0)
        assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("variant", ["tier0b_lean", "full"])
def test_seq_direct_fourday_exact_label_swap_invariance(
    variant: Literal["tier0b_lean", "full"],
) -> None:
    cohort, toks, feats, _ = _build_synthetic_fiveday_validation_fixture(n_genes_per_chrom=2, seed=612)
    dev_recs = [r for r in cohort.genes if r.split == "development"]
    mask19 = ~np.isclose(cohort.sample_times, 2.0)
    recs19 = [
        dataclasses.replace(
            r,
            token_counts=r.token_counts[mask19].copy(),
            token_tpm=r.token_tpm[mask19].copy(),
            day0_pooled_counts=r.token_counts[mask19][np.isclose(FIVE_DAY_TIMES_19, 0.0)].sum(axis=0),
        )
        for r in dev_recs
    ]

    model = SeqDirectFourDay((1.0, 3.0, 5.0), variant=variant)
    model.fit_fold(
        recs19[:6],
        recs19[6:],
        toks,
        feats,
        sample_times=FIVE_DAY_TIMES_19,
        dm_concentration=60.0,
        cfg=BaselineFitConfig(max_epochs=15, patience=6, seed=19),
    )

    # Test swap invariance on both 1-site and 2x2 genes (flipping each site independently)
    site1_rec = next(r for r in recs19 if len(toks[r.gene_id].sites) == 1)
    site2_rec = next(r for r in recs19 if len(toks[r.gene_id].sites) == 2)
    for rec in (site1_rec, site2_rec):
        tok = toks[rec.gene_id]
        feat = feats[rec.gene_id]
        pi_orig = model.predict_gene_times(rec, tok, feat)
        pi_lin_orig = model.predict_interpolated_time(rec, tok, feat, 2.0, interp_mode="linear")
        pi_spl_orig = model.predict_interpolated_time(rec, tok, feat, 2.0, interp_mode="spline")

        for site_idx in range(len(tok.sites)):
            tok_sw, feat_sw = _swap_site_bundle(tok, feat, site_idx)
            pi_sw = model.predict_gene_times(rec, tok_sw, feat_sw)
            pi_lin_sw = model.predict_interpolated_time(rec, tok_sw, feat_sw, 2.0, interp_mode="linear")
            pi_spl_sw = model.predict_interpolated_time(rec, tok_sw, feat_sw, 2.0, interp_mode="spline")

            assert float(np.max(np.abs(pi_sw - pi_orig))) < 1e-15
            assert float(np.max(np.abs(pi_lin_sw - pi_lin_orig))) < 1e-15
            assert float(np.max(np.abs(pi_spl_sw - pi_spl_orig))) < 1e-15


def test_seq_direct_fourday_linear_and_cubic_spline_interpolation_oracles() -> None:
    cohort, toks, feats, _ = _build_synthetic_fiveday_validation_fixture(n_genes_per_chrom=2, seed=623)
    dev_recs = [r for r in cohort.genes if r.split == "development"]
    mask19 = ~np.isclose(cohort.sample_times, 2.0)
    recs19 = [
        dataclasses.replace(
            r,
            token_counts=r.token_counts[mask19].copy(),
            token_tpm=r.token_tpm[mask19].copy(),
            day0_pooled_counts=r.token_counts[mask19][np.isclose(FIVE_DAY_TIMES_19, 0.0)].sum(axis=0),
        )
        for r in dev_recs
    ]

    model = SeqDirectFourDay((1.0, 3.0, 5.0), variant="tier0b_lean")
    model.fit_fold(
        recs19[:6],
        recs19[6:],
        toks,
        feats,
        sample_times=FIVE_DAY_TIMES_19,
        dm_concentration=60.0,
        cfg=BaselineFitConfig(max_epochs=20, patience=8, seed=29),
    )

    rec = recs19[6]
    tok = toks[rec.gene_id]
    feat = feats[rec.gene_id]

    pi_targets = model.predict_gene_times(rec, tok, feat)  # shape (3, C_g) for t = (1.0, 3.0, 5.0)
    pi_0 = model.predict_interpolated_time(rec, tok, feat, 0.0, interp_mode="linear")
    pi_0_spl = model.predict_interpolated_time(rec, tok, feat, 0.0, interp_mode="spline")
    assert np.allclose(pi_0, pi_0_spl, atol=1e-12, rtol=0.0)
    assert np.allclose(pi_0.sum(), 1.0, atol=1e-12, rtol=0.0)

    # Exact knot recovery at t in {1.0, 3.0, 5.0}
    for k, t_knot in enumerate((1.0, 3.0, 5.0)):
        assert np.allclose(model.predict_interpolated_time(rec, tok, feat, t_knot, interp_mode="linear"), pi_targets[k], atol=1e-12, rtol=0.0)
        assert np.allclose(model.predict_interpolated_time(rec, tok, feat, t_knot, interp_mode="spline"), pi_targets[k], atol=1e-12, rtol=0.0)

    # Independent linear interpolation oracle at t = 2.0: softmax(0.5 * (eta(1) + eta(3)))
    eta_knots = np.log(np.vstack([pi_0[None, :], pi_targets]))  # (4, C_g) at t = (0, 1, 3, 5)
    expected_lin_2 = _softmax_np(0.5 * (eta_knots[1] + eta_knots[2]))
    actual_lin_2 = model.predict_interpolated_time(rec, tok, feat, 2.0, interp_mode="linear")
    assert actual_lin_2.shape == (len(rec.token_names),)
    assert actual_lin_2.dtype == np.float64
    assert float(np.max(np.abs(actual_lin_2 - expected_lin_2))) < 1e-12

    # Independent linear interpolation oracle at t = 0.5: softmax(0.5 * (eta(0) + eta(1)))
    expected_lin_half = _softmax_np(0.5 * (eta_knots[0] + eta_knots[1]))
    actual_lin_half = model.predict_interpolated_time(rec, tok, feat, 0.5, interp_mode="linear")
    assert float(np.max(np.abs(actual_lin_half - expected_lin_half))) < 1e-12

    # Independent natural cubic spline oracle at t = 2.0 (additive logit constants cancel in softmax)
    cs = CubicSpline(np.array([0.0, 1.0, 3.0, 5.0], dtype=np.float64), eta_knots, axis=0, bc_type="natural")
    expected_spl_2 = _softmax_np(cs(2.0))
    actual_spl_2 = model.predict_interpolated_time(rec, tok, feat, 2.0, interp_mode="spline")
    assert actual_spl_2.shape == (len(rec.token_names),)
    assert actual_spl_2.dtype == np.float64
    assert float(np.max(np.abs(actual_spl_2 - expected_spl_2))) < 1e-12


def test_seq_direct_fourday_error_boundaries() -> None:
    cohort, toks, feats, _ = _build_synthetic_fiveday_validation_fixture(n_genes_per_chrom=1, seed=634)
    dev_recs = [r for r in cohort.genes if r.split == "development"]
    conf_rec = next(r for r in cohort.genes if r.split == "confirmation")

    with pytest.raises(ValueError):
        SeqDirectFourDay((1.0, 3.0, 5.0), variant="unknown_variant")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SeqDirectFourDay(())
    with pytest.raises(ValueError):
        SeqDirectFourDay((0.0, 1.0, 3.0))
    with pytest.raises(ValueError):
        SeqDirectFourDay((3.0, 1.0))
    with pytest.raises(ValueError):
        SeqDirectFourDay((1.0, 3.0), lean_site_weight_decay=-0.1)

    model = SeqDirectFourDay((1.0, 3.0, 5.0), variant="tier0b_lean")
    rec0 = dev_recs[0]
    tok0 = toks[rec0.gene_id]
    feat0 = feats[rec0.gene_id]

    # query_time outside [0.0, max(target_times)] or non-finite or invalid interp_mode
    for bad_q in (-0.01, 5.01, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            model.predict_interpolated_time(rec0, tok0, feat0, bad_q, interp_mode="linear")
    with pytest.raises(ValueError):
        model.predict_interpolated_time(rec0, tok0, feat0, 2.0, interp_mode="quadratic")  # type: ignore[arg-type]

    # Confirmation gene entering fit_fold must raise ValueError
    with pytest.raises(ValueError):
        model.fit_fold(
            [conf_rec, *dev_recs[:2]],
            dev_recs[2:4],
            toks,
            feats,
            sample_times=FIVE_DAY_TIMES_24,
            dm_concentration=50.0,
            cfg=BaselineFitConfig(max_epochs=2),
        )


# ---------------------------------------------------------------------------
# 6. Oracle 3 — End-to-End Synthetic 5-Day Delayed-ODE Validation
# ---------------------------------------------------------------------------


def test_oracle3_synthetic_fiveday_delayed_ode_validation_end_to_end() -> None:
    cohort, toks, feats, rsem_ds = _build_synthetic_fiveday_validation_fixture(
        kappa_true=0.6,
        n_genes_per_chrom=2,
        reads_per_sample=450,
        seed=808,
    )
    model_cfg = SeqCoordODEConfig(
        variant="tier0b_lean",
        lr=2.5e-2,
        max_epochs=15,
        patience=6,
        batch_genes=64,
        vocab_dropout_prob=0.0,
        seed=42,
    )
    baseline_cfg = BaselineFitConfig(
        lr=2.5e-2,
        max_epochs=15,
        patience=6,
        n_bootstrap=30,
        seed=42,
    )

    report = run_m09_fiveday_validation(
        cohort,
        toks,
        feats,
        rsem_ds,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
    )

    assert isinstance(report, M09FiveDayReport)
    assert_fiveday_confirmation_masked(cohort)

    # Gate G3 passes on 5-day grid (0.0, 1.0, 2.0, 3.0, 5.0)
    g3 = report.gate_g3_fiveday
    assert isinstance(g3, GateG3Report)
    assert g3.passed is True
    assert g3.contraction_verified is True
    assert math.isfinite(g3.max_share_drift_vs_tight) and g3.max_share_drift_vs_tight <= 1e-3
    assert math.isfinite(g3.max_label_swap_discrepancy) and g3.max_label_swap_discrepancy < 1e-15

    # Cell-state fold summaries & Day-2 cell-state interpolation errors
    assert len(report.cellstate_full_fold_summaries) == 5
    assert len(report.cellstate_day2_holdout_summaries) == 5
    assert {"ode", "linear_chord", "cubic_spline", "day1_persist"}.issubset(set(report.day2_c_interpolation_errors.keys()))
    for method_name, stats in report.day2_c_interpolation_errors.items():
        assert len(stats) > 0, f"Empty day2_c_interpolation_errors entry for {method_name}"
        for val in stats.values():
            assert math.isfinite(float(val)) and float(val) >= 0.0

    # Test 1 Day-2 metrics: B0, B1, B2 interpolators, and SeqCoordODE present; SeqCoordODE beats B0 and B1
    day2_models = report.day2_metrics_by_model
    assert "B0" in day2_models
    assert "B1" in day2_models
    assert any("B2" in k and "linear" in k for k in day2_models)
    assert any("B2" in k and "spline" in k for k in day2_models)
    finite_ode_keys = [k for k in day2_models if k.startswith("SeqCoordODE") and "instantaneous" not in k]
    assert len(finite_ode_keys) >= 1

    n_dev = sum(r.split == "development" for r in cohort.genes)
    for _mname, metrics in day2_models.items():
        assert isinstance(metrics, MultiHorizonMetrics)
        assert metrics.n_genes == n_dev
        assert metrics.eval_time == pytest.approx(2.0, abs=1e-12)
        assert math.isfinite(metrics.multinomial_ll_per_read)
        assert math.isfinite(metrics.dm_ll_per_read)
        assert math.isfinite(metrics.gap_closed)
        assert math.isfinite(metrics.mean_ae_all) and metrics.mean_ae_all >= 0.0
        assert math.isfinite(metrics.mean_jsd_all) and metrics.mean_jsd_all >= 0.0

    b0_ll = day2_models["B0"].multinomial_ll_per_read
    b1_ll = day2_models["B1"].multinomial_ll_per_read
    best_ode_day2 = max((day2_models[k] for k in finite_ode_keys), key=lambda m: m.multinomial_ll_per_read)
    assert best_ode_day2.multinomial_ll_per_read > b0_ll
    assert best_ode_day2.multinomial_ll_per_read > b1_ll
    assert best_ode_day2.gap_closed > 0.0

    # Test 2 4-horizon CV metrics
    assert len(report.fourday_metrics_by_model) > 0
    assert any(k.startswith("SeqCoordODE") for k in report.fourday_metrics_by_model)
    assert any("B2" in k for k in report.fourday_metrics_by_model)
    expected_horizons = {"day1", "day2", "day3", "day5", "combined"}
    for _mname, hmap in report.fourday_metrics_by_model.items():
        assert expected_horizons.issubset(set(hmap.keys()))
        for _hname, metrics in hmap.items():
            assert isinstance(metrics, MultiHorizonMetrics)
            assert math.isfinite(metrics.multinomial_ll_per_read)
            assert math.isfinite(metrics.dm_ll_per_read)
            assert math.isfinite(metrics.mean_ae_all)

    # Paired bootstrap CIs finite and properly ordered in both Test 1 and Test 2
    assert len(report.day2_comparisons) > 0
    assert len(report.fourday_comparisons) > 0
    for comp_map in (report.day2_comparisons, report.fourday_comparisons):
        for _cname, comp in comp_map.items():
            assert isinstance(comp, MultiHorizonBootstrapComparison)
            for delta, (lo, hi) in (
                (comp.delta_multinomial_ll_per_read, comp.ci95_multinomial_ll_per_read),
                (comp.delta_dm_ll_per_read, comp.ci95_dm_ll_per_read),
                (comp.delta_gap_closed, comp.ci95_gap_closed),
                (comp.delta_mean_ae_all, comp.ci95_mean_ae_all),
            ):
                assert math.isfinite(delta)
                assert math.isfinite(lo) and math.isfinite(hi)
                assert lo <= hi

    # Learned kappa summaries (R16-aware: subgroups with count == 0 legitimately report NaN; active groups finite in [kappa_min, kappa_max])
    assert len(report.learned_kappa_summaries) > 0
    for kname, kstats in report.learned_kappa_summaries.items():
        assert len(kstats) > 0
        for stat_key, val in kstats.items():
            fval = float(val)
            prefix = stat_key.split("_", 1)[0]
            group_count = float(kstats.get(f"{prefix}_count", 1.0))
            if stat_key.endswith("_count"):
                assert math.isfinite(fval) and fval >= 0.0
            elif group_count > 0.0:
                assert math.isfinite(fval), f"Expected finite {kname}.{stat_key} when {prefix}_count={group_count}"
                assert model_cfg.kappa_min - 1e-9 <= fval <= model_cfg.kappa_max + 1e-9
            else:
                assert math.isnan(fval), f"Expected NaN for empty group {kname}.{stat_key} (R16)"
        if "tier0b_lean" in kname or "full" in kname:
            for req_prefix in ("all", "iso", "site", "pair", "unk"):
                assert float(kstats[f"{req_prefix}_count"]) > 0.0
    assert len(report.tpm_sensitivity_summary) > 0
    for _tname, tstats in report.tpm_sensitivity_summary.items():
        assert len(tstats) > 0
        for val in tstats.values():
            assert math.isfinite(float(val))

    assert math.isfinite(report.dm_concentration_day2_cv) and report.dm_concentration_day2_cv > 0.0
    assert math.isfinite(report.dm_concentration_fourday_cv) and report.dm_concentration_fourday_cv > 0.0
    assert isinstance(report.mapping_audit, dict) and len(report.mapping_audit) > 0
