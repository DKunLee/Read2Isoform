"""Independent, implementation-blind contract verification suite for `M09` Option B (`M09-T01b`).

Derived strictly from `docs/m09-fiveday-and-layerb/interface-contract-tier0b-lean-freeze.md` (`v1.1`),
`docs/m08-contractive-cellstate-ode/interface-contract-{cellstate,model,evaluate}.md` (`v1.1`),
and mathematical first principles (`R11`, `R16`). Covers:
- Built-In Safeguard `M9-S2` & Director Safeguard `M9-D2` (Oracle 1): `tier0b_lean` &
  `A2_shuffled_lean` 152-param site+pair budget, `_motif_delta_rms` registered float64 buffer with
  zero mean subtraction, window-only `0 <-> 1` label-swap invariance (`< 1e-15`) across
  `M_g = 1, 2, 3`, exact site-pair order symmetry, epoch-0 `B1` equivalence (`< 1e-15`), and
  non-saddle step-1 gradients on fresh init and after `fit_fold` / `fit_fold_multiday`.
- Director Safeguard `M9-D1` (Oracle 3): `fit_shrunk_persistence_multiday` 3-day parity with
  `ShrunkPersistenceBaseline.fit_fold` and non-9-sample schedules (`S = 4, 19, 24`), plus
  `SeqCoordODE.fit_fold_multiday` convergence on uneven-replicate 5-day schedules and error guards.
- Built-In Safeguard `M9-S5` (Oracle 2): pickle-free `weights_only=True` checkpoint round-trip
  (`0.0` drift) across `tier0a_only`, `tier0b_lean`, `full`, and `A1_no_features`, plus manifest
  verification and tamper / schema / missing-file error boundaries.
- Director Safeguard `M9-D4` (Oracle 3): `SpanTruncationModel.fit(..., split_seed=...)` filtering
  for default `0`, non-zero `7`, `None`, and `bool` rejection.
- `M09-C4` (Oracle 3): `run_m09_tier0b_lean_ablation_cv` mini-cohort verification and deterministic
  `freeze_m10_model_manifest` selection, `0.10 pp` tie-breaker, gate rejection, empty-pool
  escalation (`selected_model=None`), and manifest provenance checks.
"""

from __future__ import annotations

import csv
import dataclasses
import hashlib
import inspect
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch

import read2iso.benchmark as benchmark_mod
import read2iso.forecast as forecast_pkg
from read2iso.forecast.baselines import (
    BaselineFitConfig,
    GeneForecastPrediction,
    HorizonMetrics,
    PairedBootstrapComparison,
    ShrunkPersistenceBaseline,
    dirichlet_multinomial_loglik,
    evaluate_oof_predictions,
    paired_gene_bootstrap,
)
from read2iso.forecast.cellstate import CellStatePCAResult, fit_training_fold_cellstate_pca
from read2iso.forecast.evaluate import (
    GateG4Result,
    M09LeanAblationReport,
    SpanTruncationModel,
    freeze_m10_model_manifest,
    run_m09_tier0b_lean_ablation_cv,
)
from read2iso.forecast.features import (
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
)
from read2iso.forecast.model import (
    CHECKPOINT_SCHEMA_VERSION,
    SWAP_INVARIANCE_TOL,
    CheckpointManifest,
    GateG3Report,
    MultiDayGeneRecordProtocol,
    SeqCoordODE,
    SeqCoordODEConfig,
    fit_shrunk_persistence_multiday,
    load_seq_coord_ode_checkpoint,
    save_seq_coord_ode_checkpoint,
    verify_gate_g3,
)
from read2iso.observation import Alignment, KeptRead, is_withheld
from read2iso.tokenizer import (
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
D_MOTIF = 24
FIVE_DAY_TIMES_24 = tuple([0.0] * 5 + [1.0] * 5 + [2.0] * 5 + [3.0] * 4 + [5.0] * 5)
FIVE_DAY_TIMES_19 = tuple([0.0] * 5 + [1.0] * 5 + [3.0] * 4 + [5.0] * 5)


# ---------------------------------------------------------------------------
# Independent synthetic fixture builders (implementation-blind)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _DuckMultiDayRecord:
    """Minimal duck-typed record implementing `MultiDayGeneRecordProtocol`."""

    gene_id: str
    chrom: str
    split: str
    targets_masked: bool
    is_encoder_train_excluded: bool
    isoform_ids: tuple[str, ...]
    has_unk: bool
    token_names: tuple[str, ...]
    token_counts: np.ndarray
    day0_pooled_counts: np.ndarray
    day0_oov_observed_tx_count: int


@dataclass(frozen=True)
class _ReadWithWithheldAttr:
    """Duck-typed read carrying an explicit `.withheld` boolean attribute (`M9-D4`)."""

    name: str
    alignments: tuple[Alignment, ...]
    withheld: bool


def _make_synthetic_dna(length: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    return "".join(bases[rng.integers(0, 4, size=length)].tolist())


def _plant_splice_signals(seq_list: list[str], exons: tuple[tuple[int, int], ...]) -> None:
    """Plant canonical '+'-strand GT donor and AG acceptor dinucleotides at every internal intron."""
    for idx in range(len(exons) - 1):
        don_start = exons[idx][1]
        acc_end = exons[idx + 1][0]
        if don_start + 2 <= len(seq_list):
            seq_list[don_start : don_start + 2] = ["G", "T"]
        if acc_end >= 2:
            seq_list[acc_end - 2 : acc_end] = ["A", "G"]


def _sqanti_row(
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


def _make_cellstate_pca(
    sample_times: tuple[float, ...] = tuple(SAMPLE_TIMES_GSE245324),
    *,
    seed: int = 101,
) -> CellStatePCAResult:
    """Build a curved 2D CellStatePCAResult for arbitrary sorted non-negative sample times."""
    rng = np.random.default_rng(seed)
    n_genes = 30
    times = np.asarray(sample_times, dtype=np.float64)
    t_max = float(np.max(times))
    counts = np.zeros((n_genes, len(times)), dtype=np.float64)
    for s, t in enumerate(times):
        frac = t / t_max
        early = 100.0 + 360.0 * math.sin(0.5 * math.pi * frac)
        late = 100.0 + 380.0 * (frac**2)
        counts[:15, s] = early
        counts[15:, s] = late
    counts += rng.uniform(1.0, 15.0, size=counts.shape)
    gene_ids = [f"PCA_G_{i:02d}" for i in range(n_genes)]
    sample_ids = tuple(f"S_{i:02d}_t{int(t)}" for i, t in enumerate(times))
    return fit_training_fold_cellstate_pca(
        counts,
        times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
    )


def _build_1site_gene(
    gene_id: str = "SYN_1SITE_G1",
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
    """Build an M_g = 1, K_g = 2 cassette-exon gene with planted RBFOX motif contrast."""
    e1 = (300, 500)
    c1 = (900, 1050)
    e2 = (1450, 1750)
    iso_ids = (f"{gene_id}_TX0", f"{gene_id}_TX1")
    structures = [
        TranscriptStructure(iso_ids[0], gene_id, chrom, "+", (e1, e2)),
        TranscriptStructure(iso_ids[1], gene_id, chrom, "+", (e1, c1, e2)),
    ]

    seq_list = list(_make_synthetic_dna(2400, seed=seed))
    _plant_splice_signals(seq_list, (e1, e2))
    _plant_splice_signals(seq_list, (e1, c1, e2))
    if signal_sign > 0:
        for pos in (1060, 1080, 1100, 1120):
            seq_list[pos : pos + 6] = list("TGCATG")
    else:
        for pos in (830, 850, 870):
            seq_list[pos : pos + 7] = list("TCTCTCT")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})

    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 1

    struct_by_id = {s.transcript_id: s for s in structures}
    ordered = [struct_by_id[tid] for tid in tok.isoform_ids]
    sqanti_rows = {
        ordered[0].transcript_id: _sqanti_row(
            ordered[0].transcript_id,
            ordered[0].spliced_length,
            len(ordered[0].exons),
            nmd=(signal_sign > 0),
            cage=(signal_sign <= 0),
        ),
        ordered[1].transcript_id: _sqanti_row(
            ordered[1].transcript_id,
            ordered[1].spliced_length,
            len(ordered[1].exons),
            cat="novel_in_catalog" if signal_sign > 0 else "full-splice_match",
            nmd=(signal_sign <= 0),
            cage=(signal_sign > 0),
        ),
    }

    rng = np.random.default_rng(seed + 100)
    if has_unk:
        p0 = np.array([0.45, 0.45, 0.10], dtype=np.float64)
        p3 = np.array([0.45 - 0.18 * signal_sign, 0.45 + 0.18 * signal_sign, 0.10], dtype=np.float64)
        p5 = np.array([0.44 - 0.30 * signal_sign, 0.44 + 0.30 * signal_sign, 0.12], dtype=np.float64)
    else:
        p0 = np.array([0.50, 0.50], dtype=np.float64)
        p3 = np.array([0.50 - 0.18 * signal_sign, 0.50 + 0.18 * signal_sign], dtype=np.float64)
        p5 = np.array([0.50 - 0.30 * signal_sign, 0.50 + 0.30 * signal_sign], dtype=np.float64)

    counts = np.vstack([rng.multinomial(220, p).astype(np.float64) for p in (p0, p0, p0, p3, p3, p3, p5, p5, p5)])
    unk_art = np.round(0.75 * counts[:, -1], 6) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = counts[:3].sum(axis=0).astype(np.float64)
    day0_unk_art = float(unk_art[:3].sum())
    day0_unk_iso = float(unk_iso[:3].sum())
    day0_oov = 1 if has_unk else 0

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
        u_transcript_ids=(f"{gene_id}_U0",) if has_unk else (),
        token_counts=counts,
        unk_artifact_counts=unk_art,
        unk_isoform_counts=unk_iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=day0_unk_art,
        day0_unk_isoform_count=day0_unk_iso,
        day0_oov_observed_tx_count=day0_oov,
        targets_masked=targets_masked,
    )
    feat = build_gene_feature_bundle(rec, tok, ordered, sqanti_rows, fasta)
    return rec, tok, feat


def _build_2x2_gene(
    gene_id: str = "SYN_2X2_G1",
    *,
    chrom: str = "chr1",
    has_unk: bool = True,
    intervening_nt: int = 563,
    split: Literal["development", "confirmation"] = "development",
    m2_split: Literal["none", "tuning", "reporting"] = "none",
    is_encoder_train_excluded: bool = False,
    targets_masked: bool = False,
    distinct_site_motifs: bool = True,
    strong_j_shift: bool = False,
    seed: int = 7,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a complete 2x2 (K_g=4, M_g=2) gene with active pair (0, 1) and distinct motifs."""
    e1 = (200, 400)
    c1 = (700, 780)
    mid = (1100, 1100 + intervening_nt)
    c2 = (1100 + intervening_nt + 320, 1100 + intervening_nt + 420)
    e_end = (1100 + intervening_nt + 750, 1100 + intervening_nt + 1000)

    patterns = ((0, 0), (1, 0), (0, 1), (1, 1))
    iso_ids = tuple(f"{gene_id}_TX{i}" for i in range(4))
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
        sqanti_rows[iso_ids[idx]] = _sqanti_row(
            iso_ids[idx],
            ts.spliced_length,
            len(ex_tuple),
            coding=(idx != 0),
            nmd=(idx == 3),
            cage=(idx % 2 == 0),
        )

    # Plant rich distinct motifs at site 0 (RBFOX) vs site 1 (PTBP1 + NOVA) so Delta r != 0 and site0 != site1
    for pos in (c1[1] + 15, c1[1] + 35, c1[1] + 55):
        seq_list[pos : pos + 6] = list("TGCATG")
    if distinct_site_motifs:
        for pos in (c2[0] - 80, c2[0] - 60, c2[0] - 40):
            seq_list[pos : pos + 7] = list("TCTCTCT")
        for pos in (c2[1] + 20, c2[1] + 45):
            seq_list[pos : pos + 8] = list("TCATTCAT")
    else:
        for pos in (c2[1] + 15, c2[1] + 35, c2[1] + 55):
            seq_list[pos : pos + 6] = list("TGCATG")

    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})
    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 2
    assert tok.active_pairs == ((0, 1),)

    rng = np.random.default_rng(seed + 200)
    c_g = 5 if has_unk else 4
    if strong_j_shift:
        # Strong positive interaction J(t) shift toward concordant (00, 11) isoforms
        p_by_day = {
            0.0: np.array([0.23, 0.23, 0.23, 0.23, 0.08])[:c_g],
            3.0: np.array([0.33, 0.13, 0.13, 0.33, 0.08])[:c_g],
            5.0: np.array([0.39, 0.07, 0.07, 0.39, 0.08])[:c_g],
        }
    else:
        p_by_day = {
            0.0: np.array([0.28, 0.22, 0.20, 0.20, 0.10])[:c_g],
            3.0: np.array([0.16, 0.26, 0.18, 0.28, 0.12])[:c_g],
            5.0: np.array([0.10, 0.28, 0.14, 0.34, 0.14])[:c_g],
        }
    counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = p_by_day[t] / p_by_day[t].sum()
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
        u_transcript_ids=(f"{gene_id}_U0",) if has_unk else (),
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


def _build_3site_gene(
    gene_id: str = "SYN_3SITE_G1",
    *,
    chrom: str = "chr2",
    has_unk: bool = True,
    seed: int = 19,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build an M_g = 3, K_g = 8 complete binary cassette-exon gene (`intervening_exonic_nt is None`)."""
    anchors = ((200, 380), (1000, 1200), (1900, 2100), (2800, 3050))
    cassettes = ((620, 720), (1450, 1560), (2350, 2470))
    patterns = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
    iso_ids = tuple(f"{gene_id}_TX{i}" for i in range(8))
    seq_list = list(_make_synthetic_dna(anchors[-1][1] + 500, seed=seed))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}

    for idx, (b0, b1, b2) in enumerate(patterns):
        exons = [anchors[0]]
        if b0:
            exons.append(cassettes[0])
        exons.append(anchors[1])
        if b1:
            exons.append(cassettes[1])
        exons.append(anchors[2])
        if b2:
            exons.append(cassettes[2])
        exons.append(anchors[3])
        ex_tuple = tuple(exons)
        _plant_splice_signals(seq_list, ex_tuple)
        ts = TranscriptStructure(iso_ids[idx], gene_id, chrom, "+", ex_tuple)
        structures.append(ts)
        sqanti_rows[iso_ids[idx]] = _sqanti_row(iso_ids[idx], ts.spliced_length, len(ex_tuple), coding=(idx % 2 == 0))

    seq_list[cassettes[0][1] + 15 : cassettes[0][1] + 21] = list("TGCATG")
    seq_list[cassettes[1][0] - 40 : cassettes[1][0] - 33] = list("TCTCTCT")
    seq_list[cassettes[2][1] + 20 : cassettes[2][1] + 28] = list("TCATTCAT")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})

    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 3
    assert tok.intervening_exonic_nt is None
    assert len(tok.active_pairs) == 3

    rng = np.random.default_rng(seed + 300)
    c_g = 9 if has_unk else 8
    base_p = np.linspace(0.08, 0.16, c_g)
    base_p /= base_p.sum()
    counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = np.clip(base_p + np.linspace(-0.025, 0.025, c_g) * (t / 5.0), 0.01, None)
        p /= p.sum()
        counts[s] = rng.multinomial(240, p).astype(np.float64)

    unk_art = np.round(0.6 * counts[:, -1], 6) if has_unk else np.zeros(9, dtype=np.float64)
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
        u_transcript_ids=(f"{gene_id}_U0",) if has_unk else (),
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


def _build_isoform_level_gene(
    gene_id: str = "SYN_ISO_G1",
    *,
    chrom: str = "chr3",
    has_unk: bool = True,
    seed: int = 31,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build an M_g = 0, K_g = 3 isoform_level gene."""
    exons_list = (
        ((200, 450), (900, 1200)),
        ((260, 450), (900, 1200)),
        ((310, 450), (900, 1200)),
    )
    iso_ids = tuple(f"{gene_id}_TX{i}" for i in range(3))
    seq_list = list(_make_synthetic_dna(1700, seed=seed))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}
    for idx, ex_tuple in enumerate(exons_list):
        _plant_splice_signals(seq_list, ex_tuple)
        ts = TranscriptStructure(iso_ids[idx], gene_id, chrom, "+", ex_tuple)
        structures.append(ts)
        sqanti_rows[iso_ids[idx]] = _sqanti_row(iso_ids[idx], ts.spliced_length, len(ex_tuple), nmd=(idx == 2))

    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})
    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "isoform_level"
    assert len(tok.sites) == 0

    rng = np.random.default_rng(seed + 400)
    c_g = 4 if has_unk else 3
    counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = np.array([0.45 - 0.04 * t, 0.30 + 0.025 * t, 0.15 + 0.01 * t, 0.10 + 0.005 * t])[:c_g]
        p = np.clip(p, 0.02, None)
        p /= p.sum()
        counts[s] = rng.multinomial(200, p).astype(np.float64)

    unk_art = np.round(0.8 * counts[:, -1], 6) if has_unk else np.zeros(9, dtype=np.float64)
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
        u_transcript_ids=(f"{gene_id}_U0",) if has_unk else (),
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


def _make_multiday_duck_record(
    base_rec: GeneCohortRecord,
    sample_times: tuple[float, ...],
    *,
    drift_strength: float = 0.28,
    seed: int = 500,
    split: str | None = None,
    targets_masked: bool | None = None,
    is_encoder_train_excluded: bool | None = None,
) -> _DuckMultiDayRecord:
    """Create a synthetic duck-typed MultiDayGeneRecordProtocol with smooth trajectory counts."""
    rng = np.random.default_rng(seed)
    c_g = len(base_rec.token_names)
    times = np.asarray(sample_times, dtype=np.float64)
    t_max = max(float(np.max(times)), 1.0)
    base_p = np.linspace(1.2, 0.8, c_g, dtype=np.float64)
    base_p /= base_p.sum()
    direction = np.linspace(-1.0, 1.0, c_g, dtype=np.float64)
    direction -= direction.mean()

    counts = np.zeros((len(times), c_g), dtype=np.float64)
    for s, t in enumerate(times):
        frac = t / t_max
        logits = np.log(base_p) + drift_strength * (3.0 * frac) * direction
        logits -= np.max(logits)
        p = np.exp(logits)
        p /= p.sum()
        counts[s] = rng.multinomial(240, p).astype(np.float64)

    day0_mask = np.isclose(times, 0.0, atol=1e-12)
    day0_pooled = counts[day0_mask].sum(axis=0).astype(np.float64) if np.any(day0_mask) else counts[0].copy()
    return _DuckMultiDayRecord(
        gene_id=base_rec.gene_id,
        chrom=base_rec.chrom,
        split=base_rec.split if split is None else split,
        targets_masked=base_rec.targets_masked if targets_masked is None else targets_masked,
        is_encoder_train_excluded=(
            base_rec.is_encoder_train_excluded if is_encoder_train_excluded is None else is_encoder_train_excluded
        ),
        isoform_ids=base_rec.isoform_ids,
        has_unk=base_rec.has_unk,
        token_names=base_rec.token_names,
        token_counts=counts,
        day0_pooled_counts=day0_pooled,
        day0_oov_observed_tx_count=base_rec.day0_oov_observed_tx_count,
    )


def _swap_site_windows_only(
    tok: GeneTokenization,
    feat: GeneFeatureBundle,
    site_index: int,
    *,
    corrupt_precomputed_delta: bool = False,
) -> tuple[GeneTokenization, GeneFeatureBundle]:
    """Flip `b_tilde[:, site_index]` & `site_windows[site_index]` WITHOUT updating `site_motif_delta` (`M9-D2`)."""
    tok_sw = SplicingTokenizer().swap_site_label(tok, site_index)
    swapped_windows = list(feat.site_windows)
    swapped_windows[site_index] = swapped_windows[site_index].swapped()
    # Intentionally leave `site_motif_delta` UNCHANGED (or corrupted) to prove window-direct extraction
    delta = feat.site_motif_delta.copy()
    if corrupt_precomputed_delta:
        delta[:] = 999.0
    feat_sw = dataclasses.replace(feat, site_windows=tuple(swapped_windows), site_motif_delta=delta)
    return tok_sw, feat_sw


def _permute_site_order(
    tok: GeneTokenization,
    feat: GeneFeatureBundle,
    perm: tuple[int, ...],
) -> tuple[GeneTokenization, GeneFeatureBundle]:
    """Permute site indices `(m, m') -> (m', m)` while preserving each isoform's physical site states."""
    perm_list = list(perm)
    b_binary_p = tok.b_binary[:, perm_list].copy()
    b_tilde_p = tok.b_tilde[:, perm_list].copy()
    active_sites, active_pairs, p_tilde, design_rank = compute_active_sites_and_pairs(b_binary_p)
    b_tilde_active_p = b_tilde_p[:, list(active_sites)] if active_sites else np.zeros((b_tilde_p.shape[0], 0), dtype=np.float64)
    tok_p = dataclasses.replace(
        tok,
        sites=tuple(tok.sites[i] for i in perm_list),
        active_site_indices=active_sites,
        b_binary=b_binary_p,
        b_tilde=b_tilde_p,
        b_tilde_active=b_tilde_active_p,
        active_pairs=active_pairs,
        p_tilde=p_tilde,
        design_rank=design_rank,
    )
    feat_p = dataclasses.replace(
        feat,
        site_windows=tuple(feat.site_windows[i] for i in perm_list),
        site_motif_delta=feat.site_motif_delta[perm_list].copy(),
        site_motif_mean=feat.site_motif_mean[perm_list].copy(),
    )
    return tok_p, feat_p


def _dm_ll_field_name() -> str:
    """Resolve the DM-LL/read attribute name on `HorizonMetrics` dynamically."""
    names = [f.name for f in dataclasses.fields(HorizonMetrics)]
    for candidate in ("dm_ll_per_read", "dirichlet_multinomial_ll_per_read", "dm_loglik_per_read"):
        if candidate in names:
            return candidate
    for name in names:
        if "dm" in name and "ll" in name:
            return name
    raise AssertionError(f"Could not locate DM-LL/read field on HorizonMetrics: {names}")


def _build_base_metrics_and_bootstrap() -> tuple[HorizonMetrics, PairedBootstrapComparison]:
    """Generate schema-valid prototype `HorizonMetrics` and `PairedBootstrapComparison` via public APIs."""
    r1, _, _ = _build_1site_gene("PROTO_G1", chrom="chr1", signal_sign=1.0, seed=901)
    r2, _, _ = _build_1site_gene("PROTO_G2", chrom="chr2", signal_sign=-1.0, seed=902)
    b0_preds = {
        r1.gene_id: GeneForecastPrediction(r1.gene_id, 0, np.array([0.45, 0.45, 0.10]), np.array([0.45, 0.45, 0.10])),
        r2.gene_id: GeneForecastPrediction(r2.gene_id, 1, np.array([0.45, 0.45, 0.10]), np.array([0.45, 0.45, 0.10])),
    }
    cand_preds = {
        r1.gene_id: GeneForecastPrediction(r1.gene_id, 0, np.array([0.27, 0.63, 0.10]), np.array([0.14, 0.74, 0.12])),
        r2.gene_id: GeneForecastPrediction(r2.gene_id, 1, np.array([0.63, 0.27, 0.10]), np.array([0.74, 0.14, 0.12])),
    }
    cfg = BaselineFitConfig(n_bootstrap=50, seed=123)
    hm = evaluate_oof_predictions([r1, r2], cand_preds, b0_predictions=b0_preds, dm_concentration=40.0, cfg=cfg)["combined"]
    cmp = paired_gene_bootstrap(
        [r1, r2],
        cand_preds,
        b0_preds,
        b0_preds=b0_preds,
        candidate_name="SeqCoordODE_tier0b_lean",
        reference_name="B1",
        dm_concentration=40.0,
        cfg=cfg,
    )["combined"]
    return hm, cmp


def _make_hm(
    proto: HorizonMetrics,
    *,
    gap_closed: float,
    multinomial_ll_per_read: float,
    dm_ll_per_read: float,
) -> HorizonMetrics:
    dm_field = _dm_ll_field_name()
    return dataclasses.replace(
        proto,
        gap_closed=float(gap_closed),
        multinomial_ll_per_read=float(multinomial_ll_per_read),
        **{dm_field: float(dm_ll_per_read)},
    )


def _make_cmp(
    proto: PairedBootstrapComparison,
    *,
    candidate_name: str,
    reference_name: str,
    delta_ll: float,
    passes: bool,
) -> PairedBootstrapComparison:
    ci = (max(1e-4, delta_ll - 0.005), delta_ll + 0.005) if passes else (delta_ll - 0.01, max(-1e-4, delta_ll + 0.002))
    if not passes and ci[0] > 0.0:
        ci = (-0.005, 0.005)
    field_names = {f.name for f in dataclasses.fields(PairedBootstrapComparison)}
    updates: dict[str, object] = {
        "delta_multinomial_ll_per_read": float(delta_ll),
        "ci95_multinomial_ll_per_read": ci,
        "passes_strictly_positive_ll": bool(passes),
    }
    for cand_key in ("candidate_name", "candidate", "model_name"):
        if cand_key in field_names:
            updates[cand_key] = candidate_name
            break
    for ref_key in ("reference_name", "reference", "baseline_name"):
        if ref_key in field_names:
            updates[ref_key] = reference_name
            break
    return dataclasses.replace(proto, **updates)  # type: ignore[arg-type]


def _make_gate_g3(passed: bool) -> GateG3Report:
    return GateG3Report(
        passed=passed,
        max_share_drift_vs_tight=1e-5 if passed else 5e-3,
        max_label_swap_discrepancy=1e-16 if passed else 1e-4,
        contraction_verified=passed,
        max_contraction_ratio_excess=0.0 if passed else 1e-2,
        site2_only_grad_j_abs=0.0 if passed else 1e-3,
        nfe_standard=32,
        nfe_tight=56,
    )


def _make_gate_g4(passed: bool) -> GateG4Result:
    delta = -0.015 if passed else 0.005
    ci = (-0.025, -0.005) if passed else (-0.002, 0.012)
    return GateG4Result(
        passed=passed,
        unk_mae_beats_day0=passed,
        s3_hidden_recovery_beats_persistence=passed,
        model_unk_mae_all=0.030 if passed else 0.050,
        day0_unk_mae_all=0.045,
        delta_unk_mae=delta,
        delta_unk_mae_ci95=ci,
        s3_n_eval_genes=50,
        s3_model_unk_mae=0.060 if passed else 0.095,
        s3_persistence_unk_mae=0.090,
        s3_delta_mae=-0.030 if passed else 0.005,
        s3_delta_mae_ci95=(-0.045, -0.015) if passed else (-0.004, 0.014),
        s3_pearson_r=0.72 if passed else 0.10,
        unk_decomposition_by_horizon={
            "day3": {"observed_unk_mean_share": 0.10},
            "day5": {"observed_unk_mean_share": 0.12},
            "combined": {"observed_unk_mean_share": 0.11},
        },
    )


def _save_dummy_fold_checkpoints(
    tmp_path: Path,
    model_variants: dict[str, Literal["tier0a_only", "tier0b_lean", "full"]],
    *,
    dm_concentration: float = 40.0,
) -> dict[str, tuple[str, ...]]:
    """Persist 5 valid pickle-free `.pt` + `.pt.json` fold checkpoints per candidate model."""
    out: dict[str, tuple[str, ...]] = {}
    for model_name, variant in model_variants.items():
        paths: list[str] = []
        model = SeqCoordODE(SeqCoordODEConfig(variant=variant, seed=10))
        for fold in range(5):
            pt_path = tmp_path / "checkpoints" / model_name / f"fold{fold}.pt"
            save_seq_coord_ode_checkpoint(
                model,
                pt_path,
                dm_concentration=dm_concentration,
                fold=fold,
                excluded_confirmation_gene_count=325,
            )
            paths.append(str(pt_path))
        out[model_name] = tuple(paths)
    return out


def _collect_strings_from_json_obj(obj: object) -> list[str]:
    """Recursively collect all string values from a JSON-serializable nested structure."""
    found: list[str] = []
    if isinstance(obj, str):
        found.append(obj)
    elif isinstance(obj, dict):
        for val in obj.values():
            found.extend(_collect_strings_from_json_obj(val))
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            found.extend(_collect_strings_from_json_obj(item))
    return found


# ---------------------------------------------------------------------------
# 0. Public Surface & Frozen Hash Guard
# ---------------------------------------------------------------------------


def test_public_surface_exports_and_frozen_benchmark_hash() -> None:
    """Contract §1.1 & §5: public exports, config defaults, frozen dataclasses, and unchanged M01-M07 source hash."""
    assert list(forecast_pkg.__all__) == [
        "baselines",
        "cellstate",
        "evaluate",
        "features",
        "fiveday",
        "layerb",
        "model",
    ]
    assert CHECKPOINT_SCHEMA_VERSION == 1
    assert benchmark_mod.source_hash() == EXPECTED_BENCHMARK_SOURCE_HASH

    cfg = SeqCoordODEConfig()
    assert cfg.lean_pair_rank == 2
    assert cfg.lean_site_weight_decay == pytest.approx(1e-1, abs=0.0)
    assert dataclasses.is_dataclass(SeqCoordODEConfig)
    assert SeqCoordODEConfig.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert dataclasses.is_dataclass(CheckpointManifest)
    assert CheckpointManifest.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert dataclasses.is_dataclass(M09LeanAblationReport)
    assert M09LeanAblationReport.__dataclass_params__.frozen is True  # type: ignore[attr-defined]

    assert MultiDayGeneRecordProtocol is not None
    assert callable(fit_shrunk_persistence_multiday)
    assert callable(save_seq_coord_ode_checkpoint)
    assert callable(load_seq_coord_ode_checkpoint)
    assert callable(run_m09_tier0b_lean_ablation_cv)
    assert callable(freeze_m10_model_manifest)
    assert hasattr(SeqCoordODE, "fit_fold_multiday")

    fit_sig = inspect.signature(SpanTruncationModel.fit)
    assert "split_seed" in fit_sig.parameters
    assert fit_sig.parameters["split_seed"].default == 0


# ---------------------------------------------------------------------------
# 1. Oracle 1 — `tier0b_lean` & `A2_shuffled_lean` Architecture, RMS Buffer,
#    Window-Only Label-Swap Invariance, Pair Order Symmetry, & Non-Saddle Grad
# ---------------------------------------------------------------------------


def test_oracle1_tier0b_lean_parameter_budget_scaling_and_config_validation() -> None:
    """Contract §1, §2, §4, Oracle 1: exact 152 lean site+pair params at R=2, 202 at R=3, & config ValueErrors."""
    for variant in ("tier0b_lean", "A2_shuffled_lean"):
        model_r2 = SeqCoordODE(SeqCoordODEConfig(variant=variant, lean_pair_rank=2))
        lean_params_r2 = {n: p for n, p in model_r2.named_parameters() if p.requires_grad and "lean_" in n}
        assert sum(p.numel() for p in lean_params_r2.values()) == 152

        # Must also verify exact 50-param scaling per rank increment (2*24 + 2 = 50)
        model_r3 = SeqCoordODE(SeqCoordODEConfig(variant=variant, lean_pair_rank=3))
        lean_params_r3 = {n: p for n, p in model_r3.named_parameters() if p.requires_grad and "lean_" in n}
        assert sum(p.numel() for p in lean_params_r3.values()) == 202
        total_r2 = sum(p.numel() for p in model_r2.parameters() if p.requires_grad)
        total_r3 = sum(p.numel() for p in model_r3.parameters() if p.requires_grad)
        assert total_r3 - total_r2 == 50

        # Ensure `anchor.use_feature_prior` is active and zero nonlinear MotifScannerEncoder/site_head/pair_head params
        assert model_r2.anchor.use_feature_prior is True
        for forbidden_prefix in ("motif_encoder", "site_head", "site_kappa_head", "pair_head", "pair_kappa_head"):
            matching = [n for n, _ in model_r2.named_parameters() if forbidden_prefix in n]
            assert matching == [], f"Unexpected nonlinear site/pair parameters in {variant}: {matching}"

    # Zero weight decay is a valid boundary (R16: 0.0 is valid, < 0 is invalid)
    model_wd0 = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", lean_site_weight_decay=0.0))
    assert model_wd0.cfg.lean_site_weight_decay == 0.0

    # Invalid lean_pair_rank -> ValueError
    for bad_rank in (0, -1, -5, True, False):
        with pytest.raises(ValueError):
            SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", lean_pair_rank=bad_rank))  # type: ignore[arg-type]

    # Invalid lean_site_weight_decay -> ValueError
    for bad_wd in (-1e-4, -1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", lean_site_weight_decay=bad_wd))


def test_m9_d2_motif_delta_rms_buffer_state_dict_and_zero_mean_subtraction() -> None:
    """Safeguard M9-D2 & M9-S5: `_motif_delta_rms` registered as float64 (24,), starts ones, updates with zero mean subtraction."""
    model = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=4, patience=3, seed=17))
    sd_init = model.state_dict()
    assert "_motif_delta_rms" in sd_init
    rms_init = sd_init["_motif_delta_rms"]
    assert rms_init.dtype == torch.float64
    assert rms_init.shape == (D_MOTIF,)
    assert torch.equal(rms_init, torch.ones((D_MOTIF,), dtype=torch.float64))

    # Build 3 identical-sequence 2x2 training genes so site Delta r has NON-ZERO mean and ZERO variance across genes.
    # If mean-subtraction (std) were used mistakenly, scale would collapse to 1e-6; zero-mean RMS preserves |Delta r|.
    train_recs: list[GeneCohortRecord] = []
    toks: dict[str, GeneTokenization] = {}
    feats: dict[str, GeneFeatureBundle] = {}
    base_rec, base_tok, base_feat = _build_2x2_gene("RMS_TR_0", chrom="chr1", distinct_site_motifs=False, seed=41)
    for i in range(3):
        gid = f"RMS_TR_{i}"
        rec_i = dataclasses.replace(base_rec, gene_id=gid)
        tok_i = dataclasses.replace(base_tok, gene_id=gid)
        feat_i = dataclasses.replace(base_feat, gene_id=gid)
        train_recs.append(rec_i)
        toks[gid] = tok_i
        feats[gid] = feat_i
    val_rec, val_tok, val_feat = _build_2x2_gene("RMS_VAL_0", chrom="chr2", seed=42)
    toks[val_rec.gene_id] = val_tok
    feats[val_rec.gene_id] = val_feat

    pca = _make_cellstate_pca(seed=102)
    model.fit_fold(train_recs, [val_rec], toks, feats, pca, dm_concentration=40.0, seed=17)

    rms_fitted = model.state_dict()["_motif_delta_rms"].detach().cpu().numpy()
    assert rms_fitted.shape == (D_MOTIF,)
    assert rms_fitted.dtype == np.float64
    assert np.all(np.isfinite(rms_fitted))
    assert np.all(rms_fitted >= 1e-6)

    # Exact zero-mean RMS oracle across active training sites (all 3 genes share base_feat.site_motif_delta)
    all_deltas = np.vstack([feats[r.gene_id].site_motif_delta[list(toks[r.gene_id].active_site_indices)] for r in train_recs])
    expected_rms = np.maximum(np.sqrt(np.mean(all_deltas**2, axis=0)), 1e-6)
    # Confirm non-trivial nonzero entries exist where std == 0 (mean-subtraction detector)
    assert np.any(expected_rms > 1e-2)
    assert np.max(np.abs(rms_fitted - expected_rms)) < 1e-12

    # Boundary: training fold with ONLY isoform_level genes (no site_level sites) leaves _motif_delta_rms as all ones
    iso_recs = []
    iso_toks: dict[str, GeneTokenization] = {}
    iso_feats: dict[str, GeneFeatureBundle] = {}
    for i in range(4):
        r, t, f = _build_isoform_level_gene(f"ISO_ONLY_{i}", chrom=f"chr{(i % 2) + 1}", seed=70 + i)
        iso_recs.append(r)
        iso_toks[r.gene_id] = t
        iso_feats[r.gene_id] = f
    model_iso = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=3, patience=2, seed=19))
    model_iso.fit_fold(iso_recs[:3], iso_recs[3:], iso_toks, iso_feats, pca, dm_concentration=40.0, seed=19)
    assert torch.equal(model_iso.state_dict()["_motif_delta_rms"], torch.ones((D_MOTIF,), dtype=torch.float64))


def test_oracle1_window_only_label_swap_invariance_m1_m2_m3_fresh_and_trained() -> None:
    """Oracle 1 & M9-D2: `< 1e-15` swap invariance across M_g = 1, 2, 3 flipping site_windows ONLY (site_motif_delta untouched/corrupted)."""
    rec1, tok1, feat1 = _build_1site_gene("SWAP_M1", chrom="chr1", signal_sign=1.0, seed=21)
    rec2, tok2, feat2 = _build_2x2_gene("SWAP_M2", chrom="chr1", distinct_site_motifs=True, seed=22)
    rec3, tok3, feat3 = _build_3site_gene("SWAP_M3", chrom="chr2", seed=23)
    eval_times = [0.0, 1.5, 3.0, 5.0]
    fixtures = ((rec1, tok1, feat1), (rec2, tok2, feat2), (rec3, tok3, feat3))

    # (a) Fresh models with randomized nonzero weights + non-unit _motif_delta_rms across both dynamics modes
    for dyn_mode in ("finite_kappa", "instantaneous"):
        model_rand = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", dynamics_mode=dyn_mode, seed=31))
        gen = torch.Generator().manual_seed(909)
        with torch.no_grad():
            for param in model_rand.parameters():
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float64) * 0.3)
            model_rand.state_dict()["_motif_delta_rms"].copy_(
                torch.linspace(0.5, 3.5, D_MOTIF, dtype=torch.float64)
            )

        for rec, tok, feat in fixtures:
            traj_orig = model_rand.forward_gene_trajectory(rec, tok, feat, eval_times)
            assert traj_orig.shape == (len(eval_times), len(rec.token_names))
            assert torch.allclose(traj_orig.sum(dim=-1), torch.ones(len(eval_times), dtype=torch.float64), atol=1e-14)
            for m in range(len(tok.sites)):
                # Flip site_windows ONLY without modifying (and even corrupting) precomputed site_motif_delta
                tok_sw, feat_sw = _swap_site_windows_only(tok, feat, m, corrupt_precomputed_delta=True)
                traj_sw = model_rand.forward_gene_trajectory(rec, tok_sw, feat_sw, eval_times)
                disc = float(torch.max(torch.abs(traj_orig - traj_sw)).item())
                assert disc < SWAP_INVARIANCE_TOL, f"Swap drift {disc} >= 1e-15 for {rec.gene_id} site {m} ({dyn_mode})"

    # (b) Trained `tier0b_lean` and `A2_shuffled_lean` models across the full dopri5 path
    rec_iso, tok_iso, feat_iso = _build_isoform_level_gene("SWAP_ISO", chrom="chr3", seed=24)
    all_recs = [rec1, rec2, rec3, rec_iso]
    all_toks = {r.gene_id: t for r, t in ((rec1, tok1), (rec2, tok2), (rec3, tok3), (rec_iso, tok_iso))}
    all_feats = {r.gene_id: f for r, f in ((rec1, feat1), (rec2, feat2), (rec3, feat3), (rec_iso, feat_iso))}
    pca = _make_cellstate_pca(seed=103)

    for variant in ("tier0b_lean", "A2_shuffled_lean"):
        model_tr = SeqCoordODE(SeqCoordODEConfig(variant=variant, dynamics_mode="finite_kappa", max_epochs=5, patience=3, seed=37))
        model_tr.fit_fold(all_recs[:3], all_recs[3:], all_toks, all_feats, pca, dm_concentration=40.0, seed=37)

        for rec, tok, feat in fixtures:
            traj_orig = model_tr.forward_gene_trajectory(rec, tok, feat, eval_times)
            for m in range(len(tok.sites)):
                tok_sw, feat_sw = _swap_site_windows_only(tok, feat, m, corrupt_precomputed_delta=False)
                traj_sw = model_tr.forward_gene_trajectory(rec, tok_sw, feat_sw, eval_times)
                disc = float(torch.max(torch.abs(traj_orig - traj_sw)).item())
                assert disc < SWAP_INVARIANCE_TOL

        # Gate G3 audit must pass on trained lean model
        g3 = verify_gate_g3(model_tr, all_recs, all_toks, all_feats, eval_times=(0.0, 3.0, 5.0))
        assert isinstance(g3, GateG3Report)
        assert g3.passed is True
        assert g3.max_label_swap_discrepancy < SWAP_INVARIANCE_TOL


def test_oracle1_exact_site_pair_order_symmetry() -> None:
    """Contract §6.2: swapping site pair ordering `(m, m') <-> (m', m)` yields `< 1e-15` identical trajectories."""
    rec2, tok2, feat2 = _build_2x2_gene("PAIR_SYM_2", chrom="chr1", distinct_site_motifs=True, seed=51)
    rec3, tok3, feat3 = _build_3site_gene("PAIR_SYM_3", chrom="chr2", seed=52)
    # Confirm sites genuinely differ in motif content so symmetry is non-vacuous
    assert np.max(np.abs(feat2.site_motif_delta[0] - feat2.site_motif_delta[1])) > 0.5

    model = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", dynamics_mode="finite_kappa", lean_pair_rank=2, seed=53))
    gen = torch.Generator().manual_seed(555)
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float64) * 0.35)

    eval_times = [0.0, 1.5, 3.0, 5.0]

    # 2-site permutation (0, 1) -> (1, 0)
    tok2_p, feat2_p = _permute_site_order(tok2, feat2, (1, 0))
    traj2 = model.forward_gene_trajectory(rec2, tok2, feat2, eval_times)
    traj2_p = model.forward_gene_trajectory(rec2, tok2_p, feat2_p, eval_times)
    assert float(torch.max(torch.abs(traj2 - traj2_p)).item()) < SWAP_INVARIANCE_TOL

    # 3-site permutations (2, 0, 1) and (1, 2, 0)
    traj3 = model.forward_gene_trajectory(rec3, tok3, feat3, eval_times)
    for perm in ((1, 0, 2), (2, 1, 0), (2, 0, 1)):
        tok3_p, feat3_p = _permute_site_order(tok3, feat3, perm)
        traj3_p = model.forward_gene_trajectory(rec3, tok3_p, feat3_p, eval_times)
        assert float(torch.max(torch.abs(traj3 - traj3_p)).item()) < SWAP_INVARIANCE_TOL


def test_oracle1_epoch0_b1_identity_and_m9_d2_non_saddle_gradient_fresh_and_after_fit() -> None:
    """Oracle 1 & M9-D2: `< 1e-15` epoch-0 B1 identity and nonzero step-1 grads on fresh init & after `fit_fold`/`fit_fold_multiday`."""
    rec2, tok2, feat2 = _build_2x2_gene("GRAD_2X2", chrom="chr1", distinct_site_motifs=True, strong_j_shift=True, seed=61)
    rec2_b, tok2_b, feat2_b = _build_2x2_gene("GRAD_2X2_B", chrom="chr2", distinct_site_motifs=True, strong_j_shift=True, seed=62)
    rec_val, tok_val, feat_val = _build_2x2_gene("GRAD_2X2_V", chrom="chr3", distinct_site_motifs=True, strong_j_shift=True, seed=63)
    toks = {r.gene_id: t for r, t in ((rec2, tok2), (rec2_b, tok2_b), (rec_val, tok_val))}
    feats = {r.gene_id: f for r, f in ((rec2, feat2), (rec2_b, feat2_b), (rec_val, feat_val))}

    def _assert_nonzero_site_and_pair_grads(m: SeqCoordODE, record: GeneCohortRecord) -> None:
        m.zero_grad(set_to_none=True)
        # Verify lean_pair_u is strictly nonzero
        assert hasattr(m, "lean_pair_u")
        assert float(torch.linalg.norm(m.lean_pair_u.detach()).item()) > 0.0
        traj = m.forward_gene_trajectory(record, tok2, feat2, [0.0, 3.0, 5.0])
        target_d3 = torch.tensor(record.token_counts[3:6], dtype=torch.float64)
        target_d5 = torch.tensor(record.token_counts[6:9], dtype=torch.float64)
        loss = -(
            dirichlet_multinomial_loglik(target_d3, traj[1], 40.0).sum()
            + dirichlet_multinomial_loglik(target_d5, traj[2], 40.0).sum()
        )
        loss.backward()
        assert m.lean_pair_s.grad is not None
        assert m.lean_site_linear.weight.grad is not None
        pair_s_grad_norm = float(torch.linalg.norm(m.lean_pair_s.grad).item())
        site_w_grad_norm = float(torch.linalg.norm(m.lean_site_linear.weight.grad).item())
        assert math.isfinite(pair_s_grad_norm) and pair_s_grad_norm > 0.0
        assert math.isfinite(site_w_grad_norm) and site_w_grad_norm > 0.0

    # 1. Fresh model: exact epoch-0 B1 identity (< 1e-15) and nonzero step-1 gradients
    model = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", dynamics_mode="finite_kappa", max_epochs=5, patience=3, seed=64))
    traj_ep0 = model.forward_gene_trajectory(rec2, tok2, feat2, [0.0, 3.0, 5.0]).detach().numpy()
    b1_pred = model.anchor.predict_gene(rec2, feat2, fold=0)
    assert np.max(np.abs(traj_ep0[0] - b1_pred.pi_day3)) < SWAP_INVARIANCE_TOL
    assert np.max(np.abs(traj_ep0[1] - b1_pred.pi_day3)) < SWAP_INVARIANCE_TOL
    assert np.max(np.abs(traj_ep0[2] - b1_pred.pi_day5)) < SWAP_INVARIANCE_TOL
    _assert_nonzero_site_and_pair_grads(model, rec2)

    # 2. After fit_fold (and after refitting a second time): lean_pair_u stays nonzero, lean_pair_s escapes 0, grads > 0
    pca_3day = _make_cellstate_pca(seed=104)
    model.fit_fold([rec2, rec2_b], [rec_val], toks, feats, pca_3day, dm_concentration=40.0, seed=64)
    assert float(torch.linalg.norm(model.lean_pair_u.detach()).item()) > 0.0
    assert float(torch.linalg.norm(model.lean_pair_s.detach()).item()) > 0.0
    _assert_nonzero_site_and_pair_grads(model, rec2)

    # Refit the same instance to test M9-D2 re-initialization directly
    model.fit_fold([rec2, rec2_b], [rec_val], toks, feats, pca_3day, dm_concentration=40.0, seed=65)
    assert float(torch.linalg.norm(model.lean_pair_u.detach()).item()) > 0.0
    assert float(torch.linalg.norm(model.lean_pair_s.detach()).item()) > 0.0
    _assert_nonzero_site_and_pair_grads(model, rec2)

    # 3. After fit_fold_multiday: lean_pair_u stays nonzero and gradients remain nonzero
    md_train = [
        _make_multiday_duck_record(rec2, FIVE_DAY_TIMES_24, seed=701),
        _make_multiday_duck_record(rec2_b, FIVE_DAY_TIMES_24, seed=702),
    ]
    md_val = [_make_multiday_duck_record(rec_val, FIVE_DAY_TIMES_24, seed=703)]
    pca_5day = _make_cellstate_pca(FIVE_DAY_TIMES_24, seed=105)
    model_md = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=5, patience=3, seed=66))
    model_md.fit_fold_multiday(
        md_train,
        md_val,
        toks,
        feats,
        pca_5day,
        sample_times=FIVE_DAY_TIMES_24,
        dm_concentration=40.0,
        seed=66,
    )
    assert float(torch.linalg.norm(model_md.lean_pair_u.detach()).item()) > 0.0
    assert float(torch.linalg.norm(model_md.lean_pair_s.detach()).item()) > 0.0
    _assert_nonzero_site_and_pair_grads(model_md, rec2)


# ---------------------------------------------------------------------------
# 2. Oracle 3a — `fit_shrunk_persistence_multiday` & `SeqCoordODE.fit_fold_multiday` (`M9-D1`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_feature_prior", [True, False])
def test_m9_d1_fit_shrunk_persistence_multiday_matches_m08_fit_fold_on_3day(use_feature_prior: bool) -> None:
    """Safeguard M9-D1 & Oracle 3: `fit_shrunk_persistence_multiday` matches `ShrunkPersistenceBaseline.fit_fold` to `< 1e-6` on 9-sample 3-day schedule."""
    records: list[GeneCohortRecord] = []
    feats: dict[str, GeneFeatureBundle] = {}
    for i in range(6):
        r, _, f = _build_1site_gene(
            f"ANC_G{i}",
            chrom=f"chr{(i % 3) + 1}",
            signal_sign=1.0 if i % 2 == 0 else -1.0,
            has_unk=(i % 3 != 0),
            seed=200 + i,
        )
        records.append(r)
        feats[r.gene_id] = f

    cfg = BaselineFitConfig(max_epochs=35, patience=15, lr=5e-3, seed=77)
    anchor_m08 = ShrunkPersistenceBaseline(use_feature_prior=use_feature_prior, iso_feature_dim=14)
    anchor_m08.fit_fold(records, feats, cfg)
    dm_conc = float(anchor_m08.dm_concentration_)

    anchor_m09 = ShrunkPersistenceBaseline(use_feature_prior=use_feature_prior, iso_feature_dim=14)
    returned = fit_shrunk_persistence_multiday(
        anchor_m09,
        records,
        feats,
        sample_times=SAMPLE_TIMES_GSE245324,
        dm_concentration=dm_conc,
        cfg=cfg,
    )
    assert returned is anchor_m09
    assert anchor_m09.dm_concentration_ == pytest.approx(dm_conc, rel=1e-12, abs=1e-12)

    max_diff = 0.0
    for rec in records:
        p08 = anchor_m08.predict_gene(rec, feats[rec.gene_id], fold=0)
        p09 = anchor_m09.predict_gene(rec, feats[rec.gene_id], fold=0)
        max_diff = max(
            max_diff,
            float(np.max(np.abs(p09.pi_day3 - p08.pi_day3))),
            float(np.max(np.abs(p09.pi_day5 - p08.pi_day5))),
        )
    assert max_diff < 1e-6


@pytest.mark.parametrize(
    "sample_times",
    [
        (0.0, 0.0, 2.0, 5.0),  # S = 4 (< 9; would crash hardcoded [3:9] slice)
        FIVE_DAY_TIMES_19,  # S = 19 (held-out Day-2 schedule)
        FIVE_DAY_TIMES_24,  # S = 24 (5, 5, 5, 4, 5 uneven replicates)
    ],
)
def test_m9_d1_fit_shrunk_persistence_multiday_non_9_sample_schedules(sample_times: tuple[float, ...]) -> None:
    """Safeguard M9-D1: `fit_shrunk_persistence_multiday` handles S = 4, 19, 24 uneven-replicate schedules cleanly."""
    base_recs: list[GeneCohortRecord] = []
    feats: dict[str, GeneFeatureBundle] = {}
    for i in range(4):
        r, _, f = _build_1site_gene(f"MD_ANC_{i}", chrom="chr1", signal_sign=1.0 if i % 2 == 0 else -1.0, seed=250 + i)
        base_recs.append(r)
        feats[r.gene_id] = f

    md_recs = [_make_multiday_duck_record(r, sample_times, seed=300 + i) for i, r in enumerate(base_recs)]
    cfg = BaselineFitConfig(max_epochs=20, patience=8, seed=88)
    anchor = ShrunkPersistenceBaseline(use_feature_prior=True, iso_feature_dim=14)
    fit_shrunk_persistence_multiday(anchor, md_recs, feats, sample_times=sample_times, dm_concentration=35.0, cfg=cfg)
    assert anchor.dm_concentration_ == pytest.approx(35.0, abs=1e-12)

    for rec in md_recs:
        pred = anchor.predict_gene(rec, feats[rec.gene_id], fold=0)
        assert pred.pi_day3.shape == (len(rec.token_names),)
        assert np.all(np.isfinite(pred.pi_day3)) and np.all(pred.pi_day3 > 0.0)
        assert abs(float(pred.pi_day3.sum()) - 1.0) < 1e-12


def test_oracle3_fit_fold_multiday_uneven_5day_convergence_and_day2_interpolation() -> None:
    """Oracle 3 & Contract §3.3/§6.5: `fit_fold_multiday` converges on uneven `(5,5,5,4,5)` 5-day data and supports `S=19` interpolation."""
    base_tuples = [
        _build_2x2_gene("MD5_2X2_A", chrom="chr1", strong_j_shift=True, seed=310),
        _build_2x2_gene("MD5_2X2_B", chrom="chr1", distinct_site_motifs=True, seed=311),
        _build_1site_gene("MD5_1S_A", chrom="chr2", signal_sign=1.0, seed=312),
        _build_1site_gene("MD5_1S_B", chrom="chr2", signal_sign=-1.0, seed=313),
        _build_isoform_level_gene("MD5_ISO_A", chrom="chr3", has_unk=True, seed=314),
        _build_isoform_level_gene("MD5_ISO_B", chrom="chr3", has_unk=False, seed=315),
    ]
    toks = {r.gene_id: t for r, t, _ in base_tuples}
    feats = {r.gene_id: f for r, _, f in base_tuples}

    md_24 = [_make_multiday_duck_record(r, FIVE_DAY_TIMES_24, drift_strength=0.45, seed=400 + i) for i, (r, _, _) in enumerate(base_tuples)]
    pca_24 = _make_cellstate_pca(FIVE_DAY_TIMES_24, seed=106)

    def _eval_multiday_nll(model: SeqCoordODE, recs: list[_DuckMultiDayRecord], sample_times: tuple[float, ...]) -> float:
        times_arr = np.asarray(sample_times, dtype=np.float64)
        unique_t = sorted({float(t) for t in times_arr})
        t_to_idx = {t: i for i, t in enumerate(unique_t)}
        total_nll = 0.0
        for rec in recs:
            pi_t = model.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id], unique_t)
            for s, t in enumerate(times_arr):
                if t > 0.0:
                    total_nll -= float(dirichlet_multinomial_loglik(rec.token_counts[s], pi_t[t_to_idx[float(t)]], 40.0))
        return total_nll

    model_unfit = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=12, patience=6, lr=1e-2, seed=91))
    # Fit anchor alone for a fair epoch-0 NLL reference
    fit_shrunk_persistence_multiday(
        model_unfit.anchor,
        md_24[:4],
        feats,
        sample_times=FIVE_DAY_TIMES_24,
        dm_concentration=40.0,
    )
    nll_before = _eval_multiday_nll(model_unfit, md_24[:4], FIVE_DAY_TIMES_24)

    model_24 = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=15, patience=8, lr=1e-2, seed=91))
    history = model_24.fit_fold_multiday(
        md_24[:4],
        md_24[4:],
        toks,
        feats,
        pca_24,
        sample_times=FIVE_DAY_TIMES_24,
        dm_concentration=40.0,
        seed=91,
    )
    assert isinstance(history, dict)
    nll_after = _eval_multiday_nll(model_24, md_24[:4], FIVE_DAY_TIMES_24)
    assert math.isfinite(nll_after) and nll_after < nll_before

    eval_grid = [0.0, 1.0, 2.0, 3.0, 5.0]
    for rec in md_24:
        preds = model_24.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id], eval_grid)
        assert preds.shape == (len(eval_grid), len(rec.token_names))
        assert preds.dtype == np.float64
        assert np.all(np.isfinite(preds)) and np.all(preds > 0.0)
        assert np.allclose(preds.sum(axis=1), 1.0, atol=1e-12)

    # Held-out Day-2 schedule (S = 19) trains cleanly and predicts unseen t = 2.0 on the simplex
    md_19 = [_make_multiday_duck_record(r, FIVE_DAY_TIMES_19, drift_strength=0.4, seed=450 + i) for i, (r, _, _) in enumerate(base_tuples)]
    pca_19 = _make_cellstate_pca(FIVE_DAY_TIMES_19, seed=107)
    model_19 = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=6, patience=4, seed=92))
    model_19.fit_fold_multiday(
        md_19[:4],
        md_19[4:],
        toks,
        feats,
        pca_19,
        sample_times=FIVE_DAY_TIMES_19,
        dm_concentration=40.0,
        seed=92,
    )
    interp = model_19.predict_gene_times(md_19[0], toks[md_19[0].gene_id], feats[md_19[0].gene_id], [0.0, 2.0, 5.0])
    assert interp.shape == (3, len(md_19[0].token_names))
    assert np.all(np.isfinite(interp)) and np.all(interp > 0.0)
    assert np.allclose(interp.sum(axis=1), 1.0, atol=1e-12)

    # 3-day parity (`§6.5`): fit_fold_multiday on (0,0,0, 3,3,3, 5,5,5) matches fit_fold with matched dm_concentration & dropout=0.0
    recs_3d = [r for r, _, _ in base_tuples]
    pca_3d = _make_cellstate_pca(seed=108)
    ref_anchor = ShrunkPersistenceBaseline(use_feature_prior=True, iso_feature_dim=14)
    ref_anchor.fit_fold(recs_3d[:4], feats, BaselineFitConfig(seed=93))
    dm_conc_3d = float(ref_anchor.dm_concentration_)
    m_3d_std = SeqCoordODE(
        SeqCoordODEConfig(variant="tier0b_lean", max_epochs=5, patience=4, vocab_dropout_prob=0.0, seed=93)
    )
    m_3d_std.fit_fold(recs_3d[:4], recs_3d[4:], toks, feats, pca_3d, dm_concentration=dm_conc_3d, seed=93)
    m_3d_md = SeqCoordODE(
        SeqCoordODEConfig(variant="tier0b_lean", max_epochs=5, patience=4, vocab_dropout_prob=0.0, seed=93)
    )
    m_3d_md.fit_fold_multiday(
        recs_3d[:4],
        recs_3d[4:],
        toks,
        feats,
        pca_3d,
        sample_times=SAMPLE_TIMES_GSE245324,
        dm_concentration=dm_conc_3d,
        seed=93,
    )
    for rec in recs_3d:
        p_std = m_3d_std.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id], [0.0, 3.0, 5.0])
        p_md = m_3d_md.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id], [0.0, 3.0, 5.0])
        assert np.all(np.isfinite(p_md)) and np.allclose(p_md.sum(axis=1), 1.0, atol=1e-12)
        assert np.max(np.abs(p_md - p_std)) < 1e-4


def test_fit_fold_multiday_and_anchor_error_boundaries() -> None:
    """Contract §4: `fit_fold_multiday` raises `ValueError` on leakage flags, NaN targets, invalid/mismatched `sample_times`."""
    r1, t1, f1 = _build_2x2_gene("ERR_MD_1", chrom="chr1", seed=350)
    r2, t2, f2 = _build_1site_gene("ERR_MD_2", chrom="chr2", seed=351)
    toks = {r1.gene_id: t1, r2.gene_id: t2}
    feats = {r1.gene_id: f1, r2.gene_id: f2}
    times_ok = (0.0, 0.0, 2.0, 5.0)
    md1 = _make_multiday_duck_record(r1, times_ok, seed=360)
    md2 = _make_multiday_duck_record(r2, times_ok, seed=361)
    pca = _make_cellstate_pca(times_ok, seed=109)
    model = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", max_epochs=2, patience=2, seed=1))

    # 1. Confirmation split
    conf_rec = dataclasses.replace(md1, split="confirmation")
    with pytest.raises(ValueError):
        model.fit_fold_multiday([conf_rec], [md2], toks, feats, pca, sample_times=times_ok, dm_concentration=40.0)
    with pytest.raises(ValueError):
        model.fit_fold_multiday([md1], [conf_rec], toks, feats, pca, sample_times=times_ok, dm_concentration=40.0)

    # 2. targets_masked=True
    masked_rec = dataclasses.replace(md1, targets_masked=True)
    with pytest.raises(ValueError):
        model.fit_fold_multiday([masked_rec], [md2], toks, feats, pca, sample_times=times_ok, dm_concentration=40.0)

    # 3. is_encoder_train_excluded=True
    excl_rec = dataclasses.replace(md1, is_encoder_train_excluded=True)
    with pytest.raises(ValueError):
        model.fit_fold_multiday([excl_rec], [md2], toks, feats, pca, sample_times=times_ok, dm_concentration=40.0)

    # 4. NaN target rows
    nan_counts = md1.token_counts.copy()
    nan_counts[2, 0] = np.nan
    nan_rec = dataclasses.replace(md1, token_counts=nan_counts)
    with pytest.raises(ValueError):
        model.fit_fold_multiday([nan_rec], [md2], toks, feats, pca, sample_times=times_ok, dm_concentration=40.0)
    with pytest.raises(ValueError):
        model.fit_fold_multiday([md1], [nan_rec], toks, feats, pca, sample_times=times_ok, dm_concentration=40.0)

    # 5. Invalid sample_times: missing 0.0, no t > 0, negative, NaN, Inf, wrong length
    bad_times_cases = [
        (1.0, 2.0, 3.0, 5.0),  # missing t = 0.0
        (0.0, 0.0, 0.0, 0.0),  # no t > 0
        (-1.0, 0.0, 2.0, 5.0),  # negative
        (0.0, float("nan"), 2.0, 5.0),  # NaN
        (0.0, 0.0, float("inf"), 5.0),  # Inf
        (0.0, 2.0, 5.0),  # length mismatch (3 != 4)
        (0.0,),  # S < 2
    ]
    for bad_times in bad_times_cases:
        with pytest.raises(ValueError):
            model.fit_fold_multiday([md1], [md2], toks, feats, pca, sample_times=bad_times, dm_concentration=40.0)
        anchor = ShrunkPersistenceBaseline(use_feature_prior=True)
        with pytest.raises(ValueError):
            fit_shrunk_persistence_multiday(anchor, [md1], feats, sample_times=bad_times, dm_concentration=40.0)

    # 6. Non-positive or non-finite dm_concentration
    for bad_dm in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            model.fit_fold_multiday([md1], [md2], toks, feats, pca, sample_times=times_ok, dm_concentration=bad_dm)


# ---------------------------------------------------------------------------
# 3. Oracle 2 — Pickle-Free Checkpoints (`M9-S5`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["tier0a_only", "tier0b_lean", "full", "A1_no_features"])
def test_oracle2_checkpoint_roundtrip_bit_exact_weights_only_and_manifest(
    tmp_path: Path,
    variant: Literal["tier0a_only", "tier0b_lean", "full", "A1_no_features"],
) -> None:
    """Oracle 2 & M9-S5: weights_only=True `.pt` round-trip has exact `0.0` drift & verified manifest across all 4 variants."""
    r2, t2, f2 = _build_2x2_gene("CKPT_2X2", chrom="chr1", distinct_site_motifs=True, seed=410)
    r3, t3, f3 = _build_3site_gene("CKPT_3S", chrom="chr2", seed=411)
    ri, ti, fi = _build_isoform_level_gene("CKPT_ISO", chrom="chr3", seed=412)
    recs = [r2, r3, ri]
    toks = {r2.gene_id: t2, r3.gene_id: t3, ri.gene_id: ti}
    feats = {r2.gene_id: f2, r3.gene_id: f3, ri.gene_id: fi}
    pca = _make_cellstate_pca(seed=110)

    model = SeqCoordODE(SeqCoordODEConfig(variant=variant, max_epochs=4, patience=3, seed=123))
    model.fit_fold(recs[:2], recs[2:], toks, feats, pca, dm_concentration=47.25, seed=123)

    if variant == "tier0b_lean":
        # Verify _motif_delta_rms is genuinely non-unit before saving
        rms_before = model.state_dict()["_motif_delta_rms"]
        assert not torch.equal(rms_before, torch.ones((D_MOTIF,), dtype=torch.float64))

    pt_path = tmp_path / f"{variant}_fold2.pt"
    saved_manifest = save_seq_coord_ode_checkpoint(
        model,
        pt_path,
        dm_concentration=47.25,
        fold=2,
        excluded_confirmation_gene_count=325,
        metadata={"variant_note": variant, "split": "dev_cv"},
    )
    assert pt_path.exists()
    sidecar_path = Path(f"{pt_path}.json")
    assert sidecar_path.exists()

    # Must load strictly with weights_only=True (pickle-free)
    raw_tensors = torch.load(pt_path, map_location="cpu", weights_only=True)
    assert isinstance(raw_tensors, dict)
    assert len(raw_tensors) > 0
    assert all(isinstance(k, str) and isinstance(v, torch.Tensor) for k, v in raw_tensors.items())

    loaded_model, loaded_manifest = load_seq_coord_ode_checkpoint(pt_path, verify_sha256=True)
    assert isinstance(saved_manifest, CheckpointManifest)
    assert isinstance(loaded_manifest, CheckpointManifest)
    assert loaded_manifest.schema_version == CHECKPOINT_SCHEMA_VERSION == 1
    assert loaded_manifest.model_class == "SeqCoordODE"
    assert loaded_manifest.benchmark_source_hash == EXPECTED_BENCHMARK_SOURCE_HASH
    assert loaded_manifest.dm_concentration == pytest.approx(47.25, abs=0.0)
    assert loaded_manifest.fold == 2
    assert loaded_manifest.excluded_confirmation_gene_count == 325
    assert loaded_manifest.state_sha256 == hashlib.sha256(pt_path.read_bytes()).hexdigest()
    assert loaded_manifest.state_sha256 == saved_manifest.state_sha256
    assert loaded_manifest.config["variant"] == variant
    assert loaded_manifest.metadata["variant_note"] == variant

    if variant == "tier0b_lean":
        assert torch.equal(loaded_model.state_dict()["_motif_delta_rms"], model.state_dict()["_motif_delta_rms"])

    eval_times = [0.0, 1.5, 3.0, 5.0]
    for rec in recs:
        pi_orig = model.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id], eval_times)
        pi_loaded = loaded_model.predict_gene_times(rec, toks[rec.gene_id], feats[rec.gene_id], eval_times)
        assert float(np.max(np.abs(pi_loaded - pi_orig))) == 0.0


def test_oracle2_checkpoint_error_semantics_missing_tamper_and_schema(tmp_path: Path) -> None:
    """Oracle 2 & Contract §4: FileNotFoundError on missing files; ValueError on tamper, bad schema_version, bad model_class, & state mismatch."""
    # 1. Missing .pt -> FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_seq_coord_ode_checkpoint(tmp_path / "does_not_exist.pt")

    model = SeqCoordODE(SeqCoordODEConfig(variant="tier0b_lean", seed=55))
    pt_path = tmp_path / "fold0.pt"
    save_seq_coord_ode_checkpoint(model, pt_path, dm_concentration=30.0, fold=0)
    sidecar_path = Path(f"{pt_path}.json")
    orig_pt_bytes = pt_path.read_bytes()
    orig_sidecar_text = sidecar_path.read_text(encoding="utf-8")

    # 2. Missing .pt.json sidecar -> FileNotFoundError
    sidecar_path.unlink()
    with pytest.raises(FileNotFoundError):
        load_seq_coord_ode_checkpoint(pt_path)
    sidecar_path.write_text(orig_sidecar_text, encoding="utf-8")

    # 3. 1-byte tamper in .pt -> ValueError when verify_sha256=True
    tampered = bytearray(orig_pt_bytes)
    tampered[-1] ^= 0x01
    pt_path.write_bytes(bytes(tampered))
    with pytest.raises(ValueError):
        load_seq_coord_ode_checkpoint(pt_path, verify_sha256=True)
    pt_path.write_bytes(orig_pt_bytes)

    # 4. Unsupported schema_version != 1 -> ValueError
    bad_schema = json.loads(orig_sidecar_text)
    bad_schema["schema_version"] = 2
    sidecar_path.write_text(json.dumps(bad_schema), encoding="utf-8")
    with pytest.raises(ValueError):
        load_seq_coord_ode_checkpoint(pt_path, verify_sha256=True)

    # 5. Wrong model_class -> ValueError
    bad_cls = json.loads(orig_sidecar_text)
    bad_cls["model_class"] = "WrongModelClass"
    sidecar_path.write_text(json.dumps(bad_cls), encoding="utf-8")
    with pytest.raises(ValueError):
        load_seq_coord_ode_checkpoint(pt_path, verify_sha256=True)

    # 6. State-dict key/shape mismatch (with matching SHA-256) -> ValueError
    corrupted_state = torch.load(pt_path, map_location="cpu", weights_only=True)
    corrupted_state["lean_pair_s"] = torch.zeros((99, 99), dtype=torch.float64)
    torch.save(corrupted_state, pt_path)
    updated_meta = json.loads(orig_sidecar_text)
    updated_meta["state_sha256"] = hashlib.sha256(pt_path.read_bytes()).hexdigest()
    sidecar_path.write_text(json.dumps(updated_meta), encoding="utf-8")
    with pytest.raises(ValueError):
        load_seq_coord_ode_checkpoint(pt_path, verify_sha256=True)


# ---------------------------------------------------------------------------
# 4. Safeguard M9-D4 — `SpanTruncationModel.fit(..., split_seed=...)`
# ---------------------------------------------------------------------------


def test_m9_d4_span_truncation_model_fit_split_seed_filtering_and_validation() -> None:
    """Safeguard M9-D4 & Oracle 3: `split_seed=0` default, `split_seed=7`, `split_seed=None`, and bool rejection."""
    rng = np.random.default_rng(202609)
    L = 2000
    lengths = np.array([L], dtype=np.int64)
    true_eta = 0.05
    true_rho = 1.0 / 400.0

    # Partition read names into 3 disjoint groups:
    # - kept_both: NOT withheld under seed=0 and NOT withheld under seed=7 (clean generative spans)
    # - withheld_seed7_only: withheld under seed=7, NOT withheld under seed=0 (extreme corrupt spans)
    # - withheld_seed0_only: withheld under seed=0, NOT withheld under seed=7 (extreme corrupt spans)
    kept_both: list[KeptRead] = []
    withheld_seed7_only: list[KeptRead] = []
    withheld_seed0_only: list[KeptRead] = []

    idx = 0
    while len(kept_both) < 400 or len(withheld_seed7_only) < 120 or len(withheld_seed0_only) < 120:
        name = f"m9d4_read_{idx}"
        idx += 1
        w0 = is_withheld(name, split_seed=0)
        w7 = is_withheld(name, split_seed=7)
        if not w0 and not w7 and len(kept_both) < 400:
            gap = int(rng.geometric(true_eta) - 1)
            e = max(60, L - min(gap, L - 60))
            trunc = int(rng.geometric(true_rho))
            b = max(0, e - trunc)
            kept_both.append(KeptRead(name, (Alignment(transcript=0, start=b, end=e, weight=1.0),)))
        elif w7 and not w0 and len(withheld_seed7_only) < 120:
            withheld_seed7_only.append(KeptRead(name, (Alignment(transcript=0, start=0, end=40, weight=1.0),)))
        elif w0 and not w7 and len(withheld_seed0_only) < 120:
            withheld_seed0_only.append(KeptRead(name, (Alignment(transcript=0, start=0, end=40, weight=1.0),)))

    # 1. Default split_seed=0 matches explicit split_seed=0 identically and excludes withheld_seed0_only
    fit_default = SpanTruncationModel.fit([*kept_both, *withheld_seed0_only], lengths)
    fit_seed0 = SpanTruncationModel.fit([*kept_both, *withheld_seed0_only], lengths, split_seed=0)
    fit_clean0 = SpanTruncationModel.fit(kept_both, lengths, split_seed=0)
    assert fit_default.end_gap_decay == pytest.approx(fit_seed0.end_gap_decay, abs=1e-15)
    assert fit_default.truncation_mean == pytest.approx(fit_seed0.truncation_mean, abs=1e-15)
    assert fit_seed0.end_gap_decay == pytest.approx(fit_clean0.end_gap_decay, abs=1e-15)
    assert fit_seed0.truncation_mean == pytest.approx(fit_clean0.truncation_mean, abs=1e-15)

    # 2. Non-zero split_seed=7 excludes withheld_seed7_only strictly, while KEEPING withheld_seed0_only
    fit_clean7 = SpanTruncationModel.fit(kept_both, lengths, split_seed=7)
    fit_with_w7 = SpanTruncationModel.fit([*kept_both, *withheld_seed7_only], lengths, split_seed=7)
    fit_with_w0_under_seed7 = SpanTruncationModel.fit([*kept_both, *withheld_seed0_only], lengths, split_seed=7)

    assert fit_with_w7.end_gap_decay == pytest.approx(fit_clean7.end_gap_decay, abs=1e-15)
    assert fit_with_w7.truncation_mean == pytest.approx(fit_clean7.truncation_mean, abs=1e-15)
    # Because withheld_seed0_only is NOT withheld under seed=7, those corrupt reads MUST alter the fit
    assert (
        abs(fit_with_w0_under_seed7.end_gap_decay - fit_clean7.end_gap_decay) > 1e-4
        or abs(fit_with_w0_under_seed7.truncation_mean - fit_clean7.truncation_mean) > 1.0
    )

    # 3. split_seed=None skips name-hash filtering and respects ONLY getattr(read, "withheld", False)
    fit_none_clean = SpanTruncationModel.fit(kept_both, lengths, split_seed=None)
    # Plain KeptRead from withheld_seed0_only has no `.withheld=True` -> MUST be included under split_seed=None
    fit_none_with_hash_withheld = SpanTruncationModel.fit([*kept_both, *withheld_seed0_only], lengths, split_seed=None)
    assert (
        abs(fit_none_with_hash_withheld.end_gap_decay - fit_none_clean.end_gap_decay) > 1e-4
        or abs(fit_none_with_hash_withheld.truncation_mean - fit_none_clean.truncation_mean) > 1.0
    )
    # Explicit `.withheld = True` reads MUST be excluded under split_seed=None even if hash-kept under seed=0
    explicit_withheld = [
        _ReadWithWithheldAttr(
            name=r.name,
            alignments=(Alignment(transcript=0, start=0, end=40, weight=1.0),),
            withheld=True,
        )
        for r in kept_both[:100]
    ]
    fit_none_with_attr_withheld = SpanTruncationModel.fit(
        [*kept_both, *explicit_withheld],  # type: ignore[list-item]
        lengths,
        split_seed=None,
    )
    assert fit_none_with_attr_withheld.end_gap_decay == pytest.approx(fit_none_clean.end_gap_decay, abs=1e-15)
    assert fit_none_with_attr_withheld.truncation_mean == pytest.approx(fit_none_clean.truncation_mean, abs=1e-15)

    # 4. bool split_seed raises ValueError
    for bad_seed in (True, False):
        with pytest.raises(ValueError):
            SpanTruncationModel.fit(kept_both, lengths, split_seed=bad_seed)


# ---------------------------------------------------------------------------
# 5. Oracle 3b — `run_m09_tier0b_lean_ablation_cv` & `freeze_m10_model_manifest` (`M09-C4`)
# ---------------------------------------------------------------------------


def test_m09_tier0b_lean_ablation_cv_mini_cohort_subgroups_and_checkpoints(tmp_path: Path) -> None:
    """Contract §1.1 & §3.4: mini-cohort CV verifies `A2_shuffled_lean`, `site_level`/`isoform_level` subgroups, checkpoints, & confirmation guard."""
    records: list[GeneCohortRecord] = []
    toks: dict[str, GeneTokenization] = {}
    feats: dict[str, GeneFeatureBundle] = {}

    dev_chroms = ("chr1", "chr2", "chr3", "chr4", "chr5")
    # 15 development genes (3 per chrom: 1x 2x2 site_level, 1x 1-site site_level, 1x isoform_level)
    for c_idx, chrom in enumerate(dev_chroms):
        r2, t2, f2 = _build_2x2_gene(f"CV_2X2_{c_idx}", chrom=chrom, distinct_site_motifs=True, seed=1100 + c_idx)
        r1, t1, f1 = _build_1site_gene(
            f"CV_1S_{c_idx}",
            chrom=chrom,
            signal_sign=1.0 if c_idx % 2 == 0 else -1.0,
            seed=1200 + c_idx,
        )
        ri, ti, fi = _build_isoform_level_gene(f"CV_ISO_{c_idx}", chrom=chrom, seed=1300 + c_idx)
        for r, t, f in ((r2, t2, f2), (r1, t1, f1), (ri, ti, fi)):
            records.append(r)
            toks[r.gene_id] = t
            feats[r.gene_id] = f

    # Add HNRNPD encoder-train-excluded case study
    r_hnr, t_hnr, f_hnr = _build_2x2_gene(
        HNRNPD_GENE_ID,
        chrom="chr4",
        split="development",
        m2_split="tuning",
        is_encoder_train_excluded=True,
        targets_masked=False,
        seed=1400,
    )
    records.append(r_hnr)
    toks[r_hnr.gene_id] = t_hnr
    feats[r_hnr.gene_id] = f_hnr

    # Add 3 NaN-masked confirmation genes (chr8, chr9, and off-chr8,9,18 reporting gene on chr1)
    for gid, chrom, m2s, sd in (
        ("CV_CONF_CHR8", "chr8", "none", 1501),
        ("CV_CONF_CHR9", "chr9", "none", 1502),
        ("CV_CONF_REP_CHR1", "chr1", "reporting", 1503),
    ):
        rc, tc, fc = _build_1site_gene(
            gid,
            chrom=chrom,
            split="confirmation",
            m2_split=m2s,  # type: ignore[arg-type]
            is_encoder_train_excluded=True,
            targets_masked=True,
            seed=sd,
        )
        records.append(rc)
        toks[gid] = tc
        feats[gid] = fc

    records_sorted = tuple(sorted(records, key=lambda r: r.gene_id))
    cohort = LayerACohort(
        sample_ids=SAMPLE_COLUMNS_GSE245324,
        sample_times=np.asarray(SAMPLE_TIMES_GSE245324, dtype=np.float64),
        sample_replicates=np.asarray(SAMPLE_REPLICATES_GSE245324, dtype=np.int64),
        genes=records_sorted,
        confirmation_targets_masked=True,
        min_sample_reads=20,
        min_day0_isoform_share=0.05,
    )

    counts_csv = tmp_path / "counts.csv"
    tx2gene_tsv = tmp_path / "tx2gene.tsv"
    rng = np.random.default_rng(777)
    with counts_csv.open("w", newline="") as cf, tx2gene_tsv.open("w", newline="") as tf:
        writer = csv.writer(cf)
        writer.writerow(["transcript_id", *SAMPLE_COLUMNS_GSE245324])
        tf.write("transcript_id\tgene_id\n")
        for idx, rec in enumerate(records_sorted):
            tx_id = rec.isoform_ids[0]
            tf.write(f"{tx_id}\t{rec.gene_id}\n")
            if rec.split == "confirmation" or rec.is_encoder_train_excluded:
                writer.writerow([tx_id, "100", "105", "95", "CORRUPT", "CORRUPT", "CORRUPT", "CORRUPT", "CORRUPT", "CORRUPT"])
            else:
                means = (
                    [50.0, 50.0, 50.0, 220.0, 220.0, 220.0, 230.0, 230.0, 230.0]
                    if idx % 2 == 0
                    else [60.0, 60.0, 60.0, 75.0, 75.0, 75.0, 260.0, 260.0, 260.0]
                )
                vals = [f"{max(1.0, m + rng.normal(0.0, 4.0)):.2f}" for m in means]
                writer.writerow([tx_id, *vals])

    ckpt_dir = tmp_path / "ckpts"
    model_cfg = SeqCoordODEConfig(variant="tier0b_lean", max_epochs=5, patience=3, batch_genes=32, seed=42)
    baseline_cfg = BaselineFitConfig(max_epochs=10, patience=4, n_bootstrap=50, seed=42)

    report = run_m09_tier0b_lean_ablation_cv(
        cohort,
        toks,
        feats,
        counts_csv_path=counts_csv,
        tx2gene_path=tx2gene_tsv,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
        checkpoint_dir=ckpt_dir,
    )
    assert isinstance(report, M09LeanAblationReport)

    expected_models = {
        "B0",
        "B1",
        "B2_tier0a",
        "B2",
        "A1_no_features",
        "A2_shuffled",
        "A2_shuffled_lean",
        "SeqCoordODE_tier0a",
        "SeqCoordODE_tier0b_lean",
        "SeqCoordODE_instantaneous",
        "SeqCoordODE_full",
    }
    assert expected_models.issubset(set(report.metrics_by_model.keys()))
    for model_name in ("SeqCoordODE_tier0b_lean", "A2_shuffled_lean", "SeqCoordODE_tier0a", "SeqCoordODE_full"):
        assert set(report.metrics_by_model[model_name].keys()) == {"day3", "day5", "combined"}
        assert set(report.subgroup_metrics_by_model[model_name].keys()) == {"site_level", "isoform_level"}
        for sg in ("site_level", "isoform_level"):
            sg_vals = report.subgroup_metrics_by_model[model_name][sg]
            assert len(sg_vals) > 0
            assert all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in sg_vals.values())

    assert report.gate_g3_lean.passed is True
    assert report.gate_g3_tier0a.passed is True
    assert isinstance(report.gate_g4_lean, GateG4Result)
    assert isinstance(report.gate_g4_tier0a, GateG4Result)
    assert report.dm_concentration > 0.0
    assert len(report.fold_summaries) == 5

    # Verify persisted fold checkpoints exist and reload pickle-free with SHA-256 verification
    for ckpt_model in ("SeqCoordODE_tier0b_lean", "SeqCoordODE_tier0a", "SeqCoordODE_full"):
        assert ckpt_model in report.checkpoint_paths_by_model
        fold_paths = report.checkpoint_paths_by_model[ckpt_model]
        assert len(fold_paths) == 5
        for fp in fold_paths:
            p = Path(fp)
            assert p.exists()
            assert Path(f"{p}.json").exists()
            loaded_m, loaded_mf = load_seq_coord_ode_checkpoint(p, verify_sha256=True)
            assert isinstance(loaded_m, SeqCoordODE)
            assert loaded_mf.schema_version == CHECKPOINT_SCHEMA_VERSION

    # Unmasked confirmation cohort must raise ValueError immediately
    unmasked = dataclasses.replace(cohort, confirmation_targets_masked=False)
    with pytest.raises(ValueError):
        run_m09_tier0b_lean_ablation_cv(
            unmasked,
            toks,
            feats,
            counts_csv_path=counts_csv,
            tx2gene_path=tx2gene_tsv,
            model_cfg=model_cfg,
            baseline_cfg=baseline_cfg,
        )


def _make_synthetic_ablation_report(
    tmp_path: Path,
    *,
    lean_gap: float = 0.34,
    lean_dm_ll: float = -1.15,
    lean_ll: float = -0.80,
    tier0a_gap: float = 0.28,
    tier0a_dm_ll: float = -1.18,
    tier0a_ll: float = -0.83,
    full_gap: float = 0.22,
    full_dm_ll: float = -1.25,
    full_ll: float = -0.88,
    b1_ll: float = -0.90,
    a2_ll: float = -0.87,
    a2_lean_ll: float = -0.87,
    g3_lean_pass: bool = True,
    g3_tier0a_pass: bool = True,
    g4_lean_pass: bool = True,
    g4_tier0a_pass: bool = True,
    lean_beats_b1: bool = True,
    lean_beats_a2: bool = True,
) -> tuple[M09LeanAblationReport, dict[str, tuple[str, ...]]]:
    """Construct a deterministic synthetic `M09LeanAblationReport` with genuine `.pt` checkpoints on disk."""
    hm_proto, cmp_proto = _build_base_metrics_and_bootstrap()
    ckpt_paths = _save_dummy_fold_checkpoints(
        tmp_path,
        {
            "SeqCoordODE_tier0a": "tier0a_only",
            "SeqCoordODE_tier0b_lean": "tier0b_lean",
            "SeqCoordODE_full": "full",
        },
        dm_concentration=40.0,
    )

    def _horizons(gap: float, ll: float, dm_ll: float) -> dict[str, HorizonMetrics]:
        return {
            "day3": _make_hm(hm_proto, gap_closed=gap * 0.95, multinomial_ll_per_read=ll + 0.01, dm_ll_per_read=dm_ll + 0.01),
            "day5": _make_hm(hm_proto, gap_closed=gap * 1.05, multinomial_ll_per_read=ll - 0.01, dm_ll_per_read=dm_ll - 0.01),
            "combined": _make_hm(hm_proto, gap_closed=gap, multinomial_ll_per_read=ll, dm_ll_per_read=dm_ll),
        }

    eff_lean_ll = lean_ll if lean_beats_b1 else (b1_ll - 0.02)
    if not lean_beats_a2:
        eff_lean_ll = min(eff_lean_ll, a2_lean_ll - 0.02)

    metrics_by_model: dict[str, dict[str, HorizonMetrics]] = {
        "B0": _horizons(0.0, b1_ll - 0.05, -1.40),
        "B1": _horizons(0.15, b1_ll, -1.30),
        "B2_tier0a": _horizons(0.24, b1_ll + 0.04, -1.22),
        "B2": _horizons(0.26, b1_ll + 0.05, -1.21),
        "A1_no_features": _horizons(0.16, b1_ll + 0.005, -1.29),
        "A2_shuffled": _horizons(0.20, a2_ll, -1.26),
        "A2_shuffled_lean": _horizons(0.20, a2_lean_ll, -1.26),
        "SeqCoordODE_instantaneous": _horizons(0.21, b1_ll + 0.02, -1.25),
        "SeqCoordODE_tier0a": _horizons(tier0a_gap, tier0a_ll, tier0a_dm_ll),
        "SeqCoordODE_tier0b_lean": _horizons(lean_gap, eff_lean_ll, lean_dm_ll),
        "SeqCoordODE_full": _horizons(full_gap, full_ll, full_dm_ll),
    }

    subgroup_metrics = {
        m: {
            "site_level": {"gap_closed": float(h["combined"].gap_closed)},
            "isoform_level": {"gap_closed": float(h["combined"].gap_closed)},
        }
        for m, h in metrics_by_model.items()
    }

    report = M09LeanAblationReport(
        metrics_by_model=metrics_by_model,
        subgroup_metrics_by_model=subgroup_metrics,
        lean_vs_b1_combined=_make_cmp(
            cmp_proto,
            candidate_name="SeqCoordODE_tier0b_lean",
            reference_name="B1",
            delta_ll=eff_lean_ll - b1_ll,
            passes=lean_beats_b1,
        ),
        lean_vs_b2_combined=_make_cmp(
            cmp_proto,
            candidate_name="SeqCoordODE_tier0b_lean",
            reference_name="B2",
            delta_ll=eff_lean_ll - (b1_ll + 0.05),
            passes=eff_lean_ll > (b1_ll + 0.05),
        ),
        lean_vs_b2_tier0a_combined=_make_cmp(
            cmp_proto,
            candidate_name="SeqCoordODE_tier0b_lean",
            reference_name="B2_tier0a",
            delta_ll=eff_lean_ll - (b1_ll + 0.04),
            passes=eff_lean_ll > (b1_ll + 0.04),
        ),
        lean_vs_tier0a_combined=_make_cmp(
            cmp_proto,
            candidate_name="SeqCoordODE_tier0b_lean",
            reference_name="SeqCoordODE_tier0a",
            delta_ll=eff_lean_ll - tier0a_ll,
            passes=eff_lean_ll > tier0a_ll,
        ),
        lean_vs_full_combined=_make_cmp(
            cmp_proto,
            candidate_name="SeqCoordODE_tier0b_lean",
            reference_name="SeqCoordODE_full",
            delta_ll=eff_lean_ll - full_ll,
            passes=eff_lean_ll > full_ll,
        ),
        lean_vs_a2_lean_combined=_make_cmp(
            cmp_proto,
            candidate_name="SeqCoordODE_tier0b_lean",
            reference_name="A2_shuffled_lean",
            delta_ll=eff_lean_ll - a2_lean_ll,
            passes=lean_beats_a2,
        ),
        gate_g3_lean=_make_gate_g3(g3_lean_pass),
        gate_g3_tier0a=_make_gate_g3(g3_tier0a_pass),
        gate_g4_lean=_make_gate_g4(g4_lean_pass),
        gate_g4_tier0a=_make_gate_g4(g4_tier0a_pass),
        dm_concentration=40.0,
        checkpoint_paths_by_model=ckpt_paths,
        fold_summaries=tuple({"fold": f} for f in range(5)),
    )
    return report, ckpt_paths


def test_oracle3_freeze_m10_manifest_highest_gap_closed_and_provenance(tmp_path: Path) -> None:
    """M09-C4 (a) & (e): highest Combined Gap Closed among eligible candidates wins & records 5 checkpoints, SHA-256s, source hash, & ensemble rule."""
    # Case 1: tier0b_lean beats tier0a clearly on Combined Gap Closed
    report_lean, ckpt_paths = _make_synthetic_ablation_report(
        tmp_path / "case_lean",
        lean_gap=0.35,
        tier0a_gap=0.28,
        full_gap=0.20,
    )
    out_path = tmp_path / "case_lean" / "m10_frozen_manifest.json"
    manifest = freeze_m10_model_manifest(
        report_lean,
        output_manifest_path=out_path,
        fiveday_summary_ref={"summary_path": "results/m9/fiveday/summary.json"},
    )
    assert out_path.exists()
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert manifest["selected_model"] == "SeqCoordODE_tier0b_lean"
    assert persisted["selected_model"] == "SeqCoordODE_tier0b_lean"
    assert manifest["benchmark_source_hash"] == EXPECTED_BENCHMARK_SOURCE_HASH
    assert persisted["benchmark_source_hash"] == EXPECTED_BENCHMARK_SOURCE_HASH
    assert manifest["primary_inference_rule"] == "5fold_ensemble_mean_renormalized"
    assert persisted["primary_inference_rule"] == "5fold_ensemble_mean_renormalized"

    # Verify all 5 fold checkpoint paths AND all 5 exact SHA-256 digests are recorded in the frozen manifest
    all_strs = set(_collect_strings_from_json_obj(persisted))
    expected_paths = ckpt_paths["SeqCoordODE_tier0b_lean"]
    assert len(expected_paths) == 5
    for p_str in expected_paths:
        assert p_str in all_strs, f"Missing checkpoint path {p_str} in frozen manifest"
        expected_sha = hashlib.sha256(Path(p_str).read_bytes()).hexdigest()
        assert expected_sha in all_strs, f"Missing SHA-256 {expected_sha} for {p_str} in frozen manifest"

    # Case 2: tier0a beats tier0b_lean clearly on Combined Gap Closed
    report_t0a, ckpt_paths_t0a = _make_synthetic_ablation_report(
        tmp_path / "case_t0a",
        lean_gap=0.27,
        tier0a_gap=0.34,
        full_gap=0.20,
    )
    out_path_t0a = tmp_path / "case_t0a" / "m10_frozen_manifest.json"
    manifest_t0a = freeze_m10_model_manifest(report_t0a, output_manifest_path=out_path_t0a)
    assert manifest_t0a["selected_model"] == "SeqCoordODE_tier0a"
    all_strs_t0a = set(_collect_strings_from_json_obj(json.loads(out_path_t0a.read_text(encoding="utf-8"))))
    for p_str in ckpt_paths_t0a["SeqCoordODE_tier0a"]:
        assert p_str in all_strs_t0a
        assert hashlib.sha256(Path(p_str).read_bytes()).hexdigest() in all_strs_t0a


def test_oracle3_freeze_m10_manifest_0p10pp_tie_breaker_uses_dm_ll(tmp_path: Path) -> None:
    """M09-C4 (b): when eligible candidates are within `0.10 pp` (`0.001`) Combined Gap Closed, higher Combined DM-LL/read wins."""
    # tier0b_lean has slightly higher gap_closed (0.3005 vs 0.3000 -> 0.05 pp < 0.10 pp),
    # but tier0a has strictly higher Combined DM-LL/read (-1.10 vs -1.20) -> tier0a MUST win!
    report_a, _ = _make_synthetic_ablation_report(
        tmp_path / "tie_t0a_wins",
        lean_gap=0.3005,
        lean_dm_ll=-1.20,
        tier0a_gap=0.3000,
        tier0a_dm_ll=-1.10,
        full_gap=0.18,
    )
    res_a = freeze_m10_model_manifest(report_a, output_manifest_path=tmp_path / "tie_t0a_wins" / "manifest.json")
    assert res_a["selected_model"] == "SeqCoordODE_tier0a"

    # Reverse: tier0a has slightly higher gap_closed (0.3006 vs 0.3000 -> 0.06 pp < 0.10 pp),
    # but tier0b_lean has strictly higher Combined DM-LL/read (-1.05 vs -1.18) -> tier0b_lean MUST win!
    report_b, _ = _make_synthetic_ablation_report(
        tmp_path / "tie_lean_wins",
        lean_gap=0.3000,
        lean_dm_ll=-1.05,
        tier0a_gap=0.3006,
        tier0a_dm_ll=-1.18,
        full_gap=0.18,
    )
    res_b = freeze_m10_model_manifest(report_b, output_manifest_path=tmp_path / "tie_lean_wins" / "manifest.json")
    assert res_b["selected_model"] == "SeqCoordODE_tier0b_lean"

    # Outside the 0.10 pp band (0.3020 vs 0.3000 -> 0.20 pp > 0.10 pp): higher gap_closed wins even with lower DM-LL/read
    report_c, _ = _make_synthetic_ablation_report(
        tmp_path / "above_tie_band",
        lean_gap=0.3020,
        lean_dm_ll=-1.20,
        tier0a_gap=0.3000,
        tier0a_dm_ll=-1.05,
        full_gap=0.18,
    )
    res_c = freeze_m10_model_manifest(report_c, output_manifest_path=tmp_path / "above_tie_band" / "manifest.json")
    assert res_c["selected_model"] == "SeqCoordODE_tier0b_lean"


@pytest.mark.parametrize("failure_mode", ["gate_g3", "gate_g4", "beats_b1", "beats_a2"])
def test_oracle3_freeze_m10_manifest_rejects_higher_gap_ineligible_candidate(
    tmp_path: Path,
    failure_mode: Literal["gate_g3", "gate_g4", "beats_b1", "beats_a2"],
) -> None:
    """M09-C4 (c): higher Combined Gap Closed candidate failing Gate G3, Gate G4, beats_b1, or beats_a2 is rejected."""
    kwargs: dict[str, object] = {
        "lean_gap": 0.42,  # Clearly highest raw gap_closed
        "tier0a_gap": 0.30,  # Eligible runner-up
        "full_gap": 0.18,
    }
    if failure_mode == "gate_g3":
        kwargs["g3_lean_pass"] = False
    elif failure_mode == "gate_g4":
        kwargs["g4_lean_pass"] = False
    elif failure_mode == "beats_b1":
        kwargs["lean_beats_b1"] = False
    elif failure_mode == "beats_a2":
        kwargs["lean_beats_a2"] = False

    report, _ = _make_synthetic_ablation_report(tmp_path / failure_mode, **kwargs)  # type: ignore[arg-type]
    out_path = tmp_path / failure_mode / "manifest.json"
    manifest = freeze_m10_model_manifest(report, output_manifest_path=out_path)
    assert manifest["selected_model"] == "SeqCoordODE_tier0a"
    assert json.loads(out_path.read_text(encoding="utf-8"))["selected_model"] == "SeqCoordODE_tier0a"


def test_oracle3_freeze_m10_manifest_zero_eligible_writes_none(tmp_path: Path) -> None:
    """M09-C4 (d): when zero candidates meet eligibility criteria, manifest explicitly records `selected_model: None`."""
    report, _ = _make_synthetic_ablation_report(
        tmp_path / "zero_eligible",
        lean_gap=0.38,
        tier0a_gap=0.31,
        full_gap=0.25,
        full_ll=-0.95,  # Below B1 (-0.90) and A2 (-0.87)
        tier0a_ll=-0.95,  # Below B1 and A2
        g3_lean_pass=False,
        g3_tier0a_pass=False,
        g4_lean_pass=False,
        g4_tier0a_pass=False,
        lean_beats_b1=False,
        lean_beats_a2=False,
    )
    out_path = tmp_path / "zero_eligible" / "m10_frozen_manifest.json"
    manifest = freeze_m10_model_manifest(report, output_manifest_path=out_path)
    assert manifest["selected_model"] is None
    persisted = json.loads(out_path.read_text(encoding="utf-8"))
    assert persisted["selected_model"] is None
    assert persisted["benchmark_source_hash"] == EXPECTED_BENCHMARK_SOURCE_HASH
