"""Independent implementation-blind contract tests for `read2iso.forecast.model`.

Derived strictly from `docs/m08-contractive-cellstate-ode/interface-contract-model.md` (v1.1),
`interface-contract-cellstate.md` (v1.1), `M07` interface contracts, and mathematical first
principles (`R11`, `R12`). Covers:
- Safeguard M8-S5: Analytical piecewise-linear damping vs. `dopri5` (`< 1e-8`), `kappa = +inf`,
  and zero-parameter `fit_centered_joint` guard.
- Safeguard M8-S2: `A1_no_features` zero-feature-leak invariance, `tier0a_only` isolation,
  `compute_pair_distance_nt` (`M_g == 2` and `M_g >= 3`), and `< 1e-15` `0 <-> 1` label-swap
  equivariance across full `dopri5` trajectories.
- `CenteredJointObjective` shared-J preservation (`u_s = L_tilde @ delta_phi_s`),
  `layer_b_read_mixture_loglik`, and `site2_only_centered_score`.
- `verify_gate_g3` and all contract §4 error boundaries.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Literal

import numpy as np
import pytest
import torch
from scipy import sparse

from read2iso.forecast.baselines import GeneForecastPrediction
from read2iso.forecast.cellstate import (
    DEFAULT_ODE_ATOL,
    DEFAULT_ODE_RTOL,
    CellStatePCAResult,
    fit_training_fold_cellstate_pca,
)
from read2iso.forecast.features import (
    D_ISO0B,
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
)
from read2iso.forecast.model import (
    H_MAX_DEFAULT,
    J_MAX_DEFAULT,
    KAPPA_MAX_DEFAULT,
    KAPPA_MIN_DEFAULT,
    SWAP_INVARIANCE_TOL,
    CenteredJointObjective,
    CenteredJointResult,
    GateG3Report,
    SeqCoordODE,
    SeqCoordODEConfig,
    SingleGeneCoordModel,
    compute_pair_distance_nt,
    fit_centered_joint,
    layer_b_read_mixture_loglik,
    site2_only_centered_score,
    verify_gate_g3,
)
from read2iso.joint import PackedGene, pack_gene
from read2iso.likelihoods import ReadLikelihoods
from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    HNRNPD_GENE_ID,
    SAMPLE_COLUMNS_GSE245324,
    SAMPLE_TIMES_GSE245324,
    GeneCohortRecord,
    GeneTokenization,
    SplicingTokenizer,
    TranscriptStructure,
    centered_adapter_2x2,
    compute_active_sites_and_pairs,
    phi_to_reference_logits_2x2,
)

# ---------------------------------------------------------------------------
# Synthetic independent fixture builders (no src/ inspection)
# ---------------------------------------------------------------------------


def _make_synthetic_dna(length: int, seed: int) -> str:
    rng = np.random.default_rng(seed)
    bases = np.array(["A", "C", "G", "T"])
    seq = list(bases[rng.integers(0, 4, size=length)])
    return "".join(seq)


def _plant_splice_signals(seq_list: list[str], exons: tuple[tuple[int, int], ...]) -> None:
    """Plant canonical '+'-strand GT/AG donor and acceptor dinucleotides around internal introns."""
    for i in range(len(exons) - 1):
        don_start = exons[i][1]
        acc_end = exons[i + 1][0]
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
        "within_CAGE_peak": "TRUE",
        "within_polyA_site": "TRUE",
        "polyA_motif_found": "TRUE",
        "filter_result": "Isoform",
    }


def _make_cellstate_pca(seed: int = 101) -> CellStatePCAResult:
    """Create a valid 9-sample (t in {0, 3, 5}) CellStatePCAResult on synthetic training genes."""
    rng = np.random.default_rng(seed)
    n_genes = 30
    times = np.asarray(SAMPLE_TIMES_GSE245324, dtype=np.float64)
    counts = np.full((n_genes, 9), 100.0, dtype=np.float64)
    for s, t in enumerate(times):
        if t == 3.0:
            counts[:15, s] = 450.0
            counts[15:, s] = 120.0
        elif t == 5.0:
            counts[:15, s] = 470.0
            counts[15:, s] = 520.0
    counts += rng.uniform(0.0, 20.0, size=counts.shape)
    gene_ids = [f"PCA_GENE_{i:02d}" for i in range(n_genes)]
    return fit_training_fold_cellstate_pca(
        counts,
        times,
        gene_ids=gene_ids,
        sample_ids=SAMPLE_COLUMNS_GSE245324,
    )


def _build_site_level_2x2_gene(
    gene_id: str = "SYN_2X2_G1",
    *,
    chrom: str = "chr1",
    split: Literal["development", "confirmation"] = "development",
    is_encoder_train_excluded: bool = False,
    has_unk: bool = True,
    intervening_nt: int = 563,
    seed: int = 7,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a canonical 2x2 (K_g=4, M_g=2) cassette-exon gene with exact intervening_exonic_nt."""
    e1 = (200, 400)
    c1 = (700, 780)
    mid = (1100, 1100 + intervening_nt)
    c2 = (1100 + intervening_nt + 320, 1100 + intervening_nt + 420)
    e_end = (1100 + intervening_nt + 750, 1100 + intervening_nt + 1000)

    patterns = ((0, 0), (1, 0), (0, 1), (1, 1))
    isoform_ids = tuple(f"{gene_id}_TX{i}" for i in range(4))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}
    seq_list = list(_make_synthetic_dna(e_end[1] + 500, seed=seed))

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
        ts = TranscriptStructure(
            transcript_id=isoform_ids[idx],
            gene_id=gene_id,
            chrom=chrom,
            strand="+",
            exons=ex_tuple,
        )
        structures.append(ts)
        sqanti_rows[isoform_ids[idx]] = _sqanti_row(
            isoform_ids[idx],
            ts.spliced_length,
            len(ex_tuple),
            coding=(idx != 0),
            nmd=(idx == 3),
        )

    # Plant RBFOX motif TGCATG in site 0 and site 1 downstream introns for non-trivial motif signal
    seq_list[c1[1] + 20 : c1[1] + 26] = list("TGCATG")
    seq_list[c2[1] + 25 : c2[1] + 31] = list("TGCATG")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})

    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 2
    assert tok.intervening_exonic_nt == intervening_nt
    assert tok.active_pairs == ((0, 1),)

    rng = np.random.default_rng(seed + 100)
    c_g = 5 if has_unk else 4
    probs_by_day = {
        0.0: np.array([0.28, 0.22, 0.20, 0.20, 0.10])[:c_g],
        3.0: np.array([0.18, 0.24, 0.22, 0.24, 0.12])[:c_g],
        5.0: np.array([0.12, 0.26, 0.20, 0.27, 0.15])[:c_g],
    }
    token_counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = probs_by_day[t]
        p = p / p.sum()
        token_counts[s] = rng.multinomial(200, p).astype(np.float64)

    unk_art = np.round(0.7 * token_counts[:, -1]) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (token_counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = token_counts[:3].sum(axis=0)
    targets_masked = split == "confirmation"
    if targets_masked:
        token_counts[3:, :] = np.nan
        unk_art[3:] = np.nan
        unk_iso[3:] = np.nan

    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split=split,
        m2_split="none",
        is_encoder_train_excluded=is_encoder_train_excluded or (split == "confirmation"),
        isoform_ids=isoform_ids,
        has_unk=has_unk,
        token_names=isoform_ids + (("UNK",) if has_unk else ()),
        u_transcript_ids=(f"{gene_id}_OOV0",) if has_unk else (),
        token_counts=token_counts,
        unk_artifact_counts=unk_art,
        unk_isoform_counts=unk_iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=float(unk_art[:3].sum()),
        day0_unk_isoform_count=float(unk_iso[:3].sum()),
        day0_oov_observed_tx_count=1 if has_unk else 0,
        targets_masked=targets_masked,
    )
    feat = build_gene_feature_bundle(rec, tok, structures, sqanti_rows, fasta)
    return rec, tok, feat


def _build_site_level_3site_gene(
    gene_id: str = "SYN_3SITE_G1",
    *,
    chrom: str = "chr2",
    has_unk: bool = True,
    seed: int = 19,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build an M_g = 3, K_g = 8 complete binary cassette-exon gene (intervening_exonic_nt is None)."""
    anchors = ((200, 380), (1000, 1200), (1900, 2100), (2800, 3050))
    cassettes = ((620, 720), (1450, 1560), (2350, 2470))

    patterns = [(b0, b1, b2) for b0 in (0, 1) for b1 in (0, 1) for b2 in (0, 1)]
    isoform_ids = tuple(f"{gene_id}_TX{i}" for i in range(8))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}
    seq_list = list(_make_synthetic_dna(anchors[-1][1] + 500, seed=seed))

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
        ts = TranscriptStructure(
            transcript_id=isoform_ids[idx],
            gene_id=gene_id,
            chrom=chrom,
            strand="+",
            exons=ex_tuple,
        )
        structures.append(ts)
        sqanti_rows[isoform_ids[idx]] = _sqanti_row(
            isoform_ids[idx],
            ts.spliced_length,
            len(ex_tuple),
            coding=(idx % 2 == 0),
        )

    for c_ex in cassettes:
        seq_list[c_ex[1] + 15 : c_ex[1] + 21] = list("TGCATG")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})

    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "site_level"
    assert len(tok.sites) == 3
    assert tok.intervening_exonic_nt is None
    assert len(tok.active_pairs) > 0

    rng = np.random.default_rng(seed + 200)
    c_g = 9 if has_unk else 8
    base_p = np.linspace(0.08, 0.16, c_g)
    base_p /= base_p.sum()
    token_counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        shift = np.linspace(-0.02, 0.02, c_g) * (t / 5.0)
        p = np.clip(base_p + shift, 0.01, None)
        p /= p.sum()
        token_counts[s] = rng.multinomial(240, p).astype(np.float64)

    unk_art = np.round(0.6 * token_counts[:, -1]) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (token_counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = token_counts[:3].sum(axis=0)
    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=isoform_ids,
        has_unk=has_unk,
        token_names=isoform_ids + (("UNK",) if has_unk else ()),
        u_transcript_ids=(f"{gene_id}_OOV0",) if has_unk else (),
        token_counts=token_counts,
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
    """Build an M_g = 0, K_g = 3 isoform_level gene (terminal 5'-UTR variation only)."""
    exons_list = (
        ((200, 450), (900, 1200)),
        ((260, 450), (900, 1200)),
        ((310, 450), (900, 1200)),
    )
    isoform_ids = tuple(f"{gene_id}_TX{i}" for i in range(3))
    seq_list = list(_make_synthetic_dna(1700, seed=seed))
    structures: list[TranscriptStructure] = []
    sqanti_rows: dict[str, dict[str, str]] = {}
    for idx, ex_tuple in enumerate(exons_list):
        _plant_splice_signals(seq_list, ex_tuple)
        ts = TranscriptStructure(
            transcript_id=isoform_ids[idx],
            gene_id=gene_id,
            chrom=chrom,
            strand="+",
            exons=ex_tuple,
        )
        structures.append(ts)
        sqanti_rows[isoform_ids[idx]] = _sqanti_row(isoform_ids[idx], ts.spliced_length, len(ex_tuple))

    fasta = IndexedFasta.from_dict({chrom: "".join(seq_list)})
    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=False)
    assert tok.representation_mode == "isoform_level"
    assert len(tok.sites) == 0

    rng = np.random.default_rng(seed + 300)
    c_g = 4 if has_unk else 3
    token_counts = np.zeros((9, c_g), dtype=np.float64)
    for s, t in enumerate(SAMPLE_TIMES_GSE245324):
        p = np.array([0.45 - 0.04 * t, 0.30 + 0.02 * t, 0.15 + 0.01 * t, 0.10 + 0.01 * t])[:c_g]
        p = np.clip(p, 0.02, None)
        p /= p.sum()
        token_counts[s] = rng.multinomial(180, p).astype(np.float64)

    unk_art = np.round(0.8 * token_counts[:, -1]) if has_unk else np.zeros(9, dtype=np.float64)
    unk_iso = (token_counts[:, -1] - unk_art) if has_unk else np.zeros(9, dtype=np.float64)
    day0_pooled = token_counts[:3].sum(axis=0)
    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=isoform_ids,
        has_unk=has_unk,
        token_names=isoform_ids + (("UNK",) if has_unk else ()),
        u_transcript_ids=(f"{gene_id}_OOV0",) if has_unk else (),
        token_counts=token_counts,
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
    """Perform exact 0 <-> 1 label swap at `site_index` on both tokenization and features."""
    tok_swapped = SplicingTokenizer().swap_site_label(tok, site_index)
    # Cross-check active sites/pairs via compute_active_sites_and_pairs
    active_sites, active_pairs, p_tilde, design_rank = compute_active_sites_and_pairs(tok_swapped.b_binary)
    assert tok_swapped.active_site_indices == active_sites
    assert tok_swapped.active_pairs == active_pairs
    assert np.array_equal(tok_swapped.p_tilde, p_tilde)
    assert tok_swapped.design_rank == design_rank

    swapped_windows = list(feat.site_windows)
    swapped_windows[site_index] = swapped_windows[site_index].swapped()
    swapped_delta = feat.site_motif_delta.copy()
    swapped_delta[site_index] = -swapped_delta[site_index]
    feat_swapped = dataclasses.replace(
        feat,
        site_windows=tuple(swapped_windows),
        site_motif_delta=swapped_delta,
    )
    return tok_swapped, feat_swapped


def _make_synthetic_cohort(
    n_site2: int = 3,
    n_site3: int = 2,
    n_iso: int = 3,
) -> tuple[list[GeneCohortRecord], dict[str, GeneTokenization], dict[str, GeneFeatureBundle]]:
    records: list[GeneCohortRecord] = []
    toks: dict[str, GeneTokenization] = {}
    feats: dict[str, GeneFeatureBundle] = {}

    for i in range(n_site2):
        rec, tok, feat = _build_site_level_2x2_gene(
            f"DEV_2X2_{i}",
            chrom=f"chr{(i % 5) + 1}",
            has_unk=(i % 2 == 0),
            intervening_nt=563 + 50 * i,
            seed=10 + i,
        )
        records.append(rec)
        toks[rec.gene_id] = tok
        feats[rec.gene_id] = feat

    for i in range(n_site3):
        rec, tok, feat = _build_site_level_3site_gene(
            f"DEV_3S_{i}",
            chrom=f"chr{(i % 5) + 1}",
            has_unk=(i % 2 == 0),
            seed=40 + i,
        )
        records.append(rec)
        toks[rec.gene_id] = tok
        feats[rec.gene_id] = feat

    for i in range(n_iso):
        rec, tok, feat = _build_isoform_level_gene(
            f"DEV_ISO_{i}",
            chrom=f"chr{(i % 5) + 1}",
            has_unk=(i % 2 == 0),
            seed=70 + i,
        )
        records.append(rec)
        toks[rec.gene_id] = tok
        feats[rec.gene_id] = feat

    return records, toks, feats


def _phi_to_pi_2x2(phi: np.ndarray) -> np.ndarray:
    z = np.asarray(phi_to_reference_logits_2x2(np.asarray(phi, dtype=np.float64)), dtype=np.float64)
    logits = np.concatenate([z, np.zeros(z.shape[:-1] + (1,), dtype=np.float64)], axis=-1)
    logits -= logits.max(axis=-1, keepdims=True)
    probs = np.exp(logits)
    return probs / probs.sum(axis=-1, keepdims=True)


def _simulate_2x2_packed_gene(
    *,
    times: tuple[float, ...] = (0.0, 3.0, 5.0),
    replicates: int = 2,
    phi_by_sample: np.ndarray | None = None,
    reads_per_sample: int = 120,
    seed: int = 123,
    include_zero_read_sample: bool = False,
) -> tuple[PackedGene, list[ReadLikelihoods]]:
    """Simulate a canonical K=4 (00, 10, 01, 11) PackedGene with unique and partial reads."""
    rng = np.random.default_rng(seed)
    n_samples = len(times) * replicates
    if phi_by_sample is None:
        phi_by_sample = np.zeros((n_samples, 3), dtype=np.float64)
        for s in range(n_samples):
            t = times[s // replicates]
            phi_by_sample[s] = np.array([-0.5 + 0.3 * t, 0.4 - 0.2 * t, 0.0], dtype=np.float64)
    pi_true = _phi_to_pi_2x2(phi_by_sample)

    read_patterns = (
        np.array([1.0, 0.0, 0.0, 0.0]),  # unique 00
        np.array([0.0, 1.0, 0.0, 0.0]),  # unique 10
        np.array([0.0, 0.0, 1.0, 0.0]),  # unique 01
        np.array([0.0, 0.0, 0.0, 1.0]),  # unique 11
        np.array([1.0, 0.0, 1.0, 0.0]),  # site-1 == 0
        np.array([0.0, 1.0, 0.0, 1.0]),  # site-1 == 1
        np.array([1.0, 1.0, 0.0, 0.0]),  # site-2 == 0
        np.array([0.0, 0.0, 1.0, 1.0]),  # site-2 == 1
    )

    records: list[ReadLikelihoods] = []
    for s in range(n_samples):
        if include_zero_read_sample and s == n_samples - 1:
            a = sparse.csr_array((0, 4), dtype=np.float64)
        else:
            rows = np.zeros((reads_per_sample, 4), dtype=np.float64)
            isos = rng.choice(4, size=reads_per_sample, p=pi_true[s])
            for r, iso in enumerate(isos):
                if rng.random() < 0.65:
                    rows[r] = read_patterns[iso] * rng.uniform(0.5, 1.0)
                else:
                    # Compatible partial read
                    compat = [pat for pat in read_patterns[4:] if pat[iso] > 0.0]
                    rows[r] = compat[int(rng.integers(len(compat)))] * rng.uniform(0.5, 1.0)
            a = sparse.csr_array(rows)
        records.append(
            ReadLikelihoods(
                gene_id="SYN_PACKED_2X2",
                sample_id=f"s{s}",
                time=times[s // replicates],
                replicate=(s % replicates) + 1,
                a=a,
            )
        )
    return pack_gene(records), records


def _analytic_piecewise_linear_damping(
    times: np.ndarray,
    y_knots: np.ndarray,
    kappa: float,
) -> np.ndarray:
    """Independent first-principles formula from interface-contract-model.md §3.3 (M8-S5)."""
    t = np.asarray(times, dtype=np.float64)
    y = np.asarray(y_knots, dtype=np.float64)
    if math.isinf(kappa):
        return y.copy()
    out = np.empty_like(y)
    out[0] = y[0]
    for i in range(len(t) - 1):
        dt = t[i + 1] - t[i]
        z = kappa * dt
        e_i = math.exp(-z)
        phi1 = -math.expm1(-z) / z
        out[i + 1] = y[i + 1] + e_i * (out[i] - y[i]) - phi1 * (y[i + 1] - y[i])
    return out


# ---------------------------------------------------------------------------
# 1. Public Constants & Config Defaults
# ---------------------------------------------------------------------------


def test_public_constants_and_config_defaults() -> None:
    assert H_MAX_DEFAULT == 6.0
    assert J_MAX_DEFAULT == 6.0
    assert KAPPA_MIN_DEFAULT == 0.1
    assert KAPPA_MAX_DEFAULT == 5.0
    assert SWAP_INVARIANCE_TOL == 1e-15

    cfg = SeqCoordODEConfig()
    assert cfg.variant == "full"
    assert cfg.dynamics_mode == "finite_kappa"
    assert cfg.tier0a_dim == 14
    assert cfg.tier0b_iso_dim == D_ISO0B
    assert cfg.gene_context_dim == 4
    assert cfg.h_max == H_MAX_DEFAULT
    assert cfg.j_max == J_MAX_DEFAULT
    assert cfg.kappa_min == KAPPA_MIN_DEFAULT
    assert cfg.kappa_max == KAPPA_MAX_DEFAULT
    assert cfg.site_weight_decay == 1e-2
    assert cfg.vocab_dropout_prob == 0.20
    assert cfg.rtol == DEFAULT_ODE_RTOL
    assert cfg.atol == DEFAULT_ODE_ATOL


# ---------------------------------------------------------------------------
# 2. Oracle 1 — Safeguard M8-S5 Analytical Fast Path vs. dopri5 & Zero-Param Guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["coord_3d", "constant_marginal_1d", "independent_choice", "constant_association"])
@pytest.mark.parametrize("times", [(0.0, 3.0, 5.0), (0.0, 1.0, 2.0, 3.0, 5.0)])
@pytest.mark.parametrize("kappa", [0.1, 1.0, 5.0])
def test_oracle1_single_gene_analytical_matches_dopri5_and_mode_constraints(
    mode: Literal["coord_3d", "constant_marginal_1d", "independent_choice", "constant_association"],
    times: tuple[float, ...],
    kappa: float,
) -> None:
    model = SingleGeneCoordModel(times, mode=mode, kappa=kappa)
    gen = torch.Generator().manual_seed(2026 + len(times) + int(round(kappa * 10)))
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float64) * 1.1)

    phi_ana = model.phi_trajectory()
    phi_num = model.phi_trajectory_dopri5(rtol=1e-9, atol=1e-11)
    assert phi_ana.shape == (len(times), 3)
    assert phi_ana.dtype == torch.float64
    assert torch.isfinite(phi_ana).all()
    assert torch.isfinite(phi_num).all()

    max_diff = torch.max(torch.abs(phi_ana - phi_num)).item()
    assert max_diff < 1e-8

    # forward() equals phi_to_reference_logits_2x2(phi_trajectory())
    z = model.forward()
    z_expected = phi_to_reference_logits_2x2(phi_ana)
    assert z.shape == (len(times), 3)
    assert torch.max(torch.abs(z - z_expected)).item() < 1e-14

    # Bounds
    assert torch.max(torch.abs(phi_ana[:, :2])).item() <= H_MAX_DEFAULT + 1e-12
    assert torch.max(torch.abs(phi_ana[:, 2])).item() <= J_MAX_DEFAULT + 1e-12

    # Algebraic mode constraints
    if mode == "constant_marginal_1d":
        assert torch.max(torch.abs(phi_ana[:, :2])).item() < 1e-15
    elif mode == "independent_choice":
        assert torch.max(torch.abs(phi_ana[:, 2])).item() < 1e-15
    elif mode == "constant_association":
        assert torch.max(torch.abs(phi_ana[:, 2] - phi_ana[0, 2])).item() < 1e-14


def test_oracle1_single_gene_infinite_kappa_and_closed_form_exactness() -> None:
    times = np.array([0.0, 1.0, 2.0, 3.0, 5.0], dtype=np.float64)
    prior = np.array(
        [
            [-1.0, 0.5, 2.0],
            [-0.4, 0.2, 1.0],
            [0.2, -0.1, 0.0],
            [0.8, -0.4, -1.2],
            [1.4, -0.9, -2.1],
        ],
        dtype=np.float64,
    )
    model_inf = SingleGeneCoordModel(
        times,
        mode="coord_3d",
        kappa=float("inf"),
        prior_phi_star=prior,
        freeze_trajectory=True,
    )
    phi_inf = model_inf.phi_trajectory()
    assert torch.max(torch.abs(phi_inf - torch.from_numpy(prior))).item() < 1e-15

    # Finite kappa closed-form exactness against independent first-principles formula
    kappa = 1.7
    model_fin = SingleGeneCoordModel(
        times,
        mode="coord_3d",
        kappa=kappa,
        prior_phi_star=prior,
        freeze_trajectory=True,
    )
    expected = _analytic_piecewise_linear_damping(times, prior, kappa)
    phi_fin = model_fin.phi_trajectory().detach().numpy()
    assert np.max(np.abs(phi_fin - expected)) < 1e-14


def test_oracle1_fit_centered_joint_zero_param_guard_m8_s5() -> None:
    packed, _ = _simulate_2x2_packed_gene(times=(0.0, 3.0, 5.0), replicates=2, seed=42)
    prior = np.array(
        [
            [0.0, 0.0, 1.8],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, -1.8],
        ],
        dtype=np.float64,
    )
    model = SingleGeneCoordModel(
        packed.times,
        mode="constant_marginal_1d",
        kappa=float("inf"),
        prior_phi_star=prior,
        freeze_trajectory=True,
    )
    obj = CenteredJointObjective(packed, model, deviation_mode="constant_marginal_r1a")
    assert len(list(obj.parameters())) == 0

    res = fit_centered_joint(packed, model, deviation_mode="constant_marginal_r1a")
    assert isinstance(res, CenteredJointResult)
    assert res.converged is True
    assert res.finite is True
    assert res.nonfinite_seen is False
    assert res.n_iter == 0
    assert res.n_evals == 1
    assert res.grad_max == 0.0
    assert np.max(np.abs(res.phi_traj - prior)) < 1e-15
    assert np.max(np.abs(res.delta_phi_sample)) == 0.0
    assert np.max(np.abs(res.u)) == 0.0
    assert np.allclose(res.pi.sum(axis=1), 1.0, atol=1e-14)


# ---------------------------------------------------------------------------
# 3. Oracle 2 — compute_pair_distance_nt, Variant Isolation (M8-S2), & Label-Swap
# ---------------------------------------------------------------------------


def test_oracle2_compute_pair_distance_nt_m2_m3_overlap_and_errors() -> None:
    _, tok2, _ = _build_site_level_2x2_gene(intervening_nt=563, seed=11)
    assert compute_pair_distance_nt(tok2, 0, 1) == 563.0
    assert compute_pair_distance_nt(tok2, 1, 0) == 563.0

    # Fallback when intervening_exonic_nt is None on M_g == 2
    tok2_no_ex = dataclasses.replace(tok2, intervening_exonic_nt=None)
    s0, s1 = tok2_no_ex.sites[0].intron_span
    t0, t1 = tok2_no_ex.sites[1].intron_span
    expected_gap_2 = float(max(0, max(s0, t0) - min(s1, t1)))
    assert compute_pair_distance_nt(tok2_no_ex, 0, 1) == expected_gap_2

    # M_g == 3 non-overlapping intron_span pairs
    _, tok3, _ = _build_site_level_3site_gene(seed=21)
    assert tok3.intervening_exonic_nt is None
    for m, mp in ((0, 1), (1, 2), (0, 2), (2, 0)):
        sm0, sm1 = tok3.sites[m].intron_span
        sp0, sp1 = tok3.sites[mp].intron_span
        expected_gap = float(max(0, max(sm0, sp0) - min(sm1, sp1)))
        assert compute_pair_distance_nt(tok3, m, mp) == expected_gap
        assert expected_gap > 0.0

    # Overlapping intron_span pair -> clamped to 0.0
    overlap_site_1 = dataclasses.replace(tok3.sites[1], intron_span=(tok3.sites[0].intron_span[0] + 10, tok3.sites[0].intron_span[1] + 50))
    tok3_overlap = dataclasses.replace(tok3, sites=(tok3.sites[0], overlap_site_1, tok3.sites[2]))
    assert compute_pair_distance_nt(tok3_overlap, 0, 1) == 0.0

    # Error boundaries: same site -> ValueError; out-of-range or bool -> IndexError
    with pytest.raises(ValueError):
        compute_pair_distance_nt(tok2, 0, 0)
    with pytest.raises(IndexError):
        compute_pair_distance_nt(tok2, -1, 1)
    with pytest.raises(IndexError):
        compute_pair_distance_nt(tok2, 0, 2)
    with pytest.raises(IndexError):
        compute_pair_distance_nt(tok2, True, 0)
    with pytest.raises(IndexError):
        compute_pair_distance_nt(tok2, 0, False)


def test_oracle2_variant_a1_no_features_exact_zero_feature_leak() -> None:
    records, toks, feats = _make_synthetic_cohort(n_site2=2, n_site3=1, n_iso=2)
    pca = _make_cellstate_pca(seed=102)

    cfg = SeqCoordODEConfig(variant="A1_no_features", dynamics_mode="finite_kappa", max_epochs=5, patience=3, seed=7)
    model = SeqCoordODE(cfg)
    history = model.fit_fold(records[:-1], records[-1:], toks, feats, pca, dm_concentration=50.0, seed=7)
    assert isinstance(history, dict)

    rng = np.random.default_rng(999)
    for rec in records:
        tok = toks[rec.gene_id]
        orig_feat = feats[rec.gene_id]
        k_g = len(rec.isoform_ids)
        rand_t0a_raw = rng.normal(0.0, 5.0, size=(k_g, 14))
        rand_t0a_cen = rand_t0a_raw - rand_t0a_raw.mean(axis=0, keepdims=True)
        rand_t0b_raw = rng.normal(0.0, 5.0, size=(k_g, D_ISO0B))
        rand_t0b_cen = rand_t0b_raw - rand_t0b_raw.mean(axis=0, keepdims=True)
        rand_windows = []
        for spw in orig_feat.site_windows:
            c0 = dataclasses.replace(
                spw.choice_0,
                upstream_5ss=rng.uniform(0.0, 1.0, size=spw.choice_0.upstream_5ss.shape),
                internal_3ss=rng.uniform(0.0, 1.0, size=spw.choice_0.internal_3ss.shape),
                internal_5ss=rng.uniform(0.0, 1.0, size=spw.choice_0.internal_5ss.shape),
                downstream_3ss=rng.uniform(0.0, 1.0, size=spw.choice_0.downstream_3ss.shape),
                scalar_struct=rng.uniform(0.0, 5.0, size=spw.choice_0.scalar_struct.shape),
            )
            c1 = dataclasses.replace(
                spw.choice_1,
                upstream_5ss=rng.uniform(0.0, 1.0, size=spw.choice_1.upstream_5ss.shape),
                internal_3ss=rng.uniform(0.0, 1.0, size=spw.choice_1.internal_3ss.shape),
                internal_5ss=rng.uniform(0.0, 1.0, size=spw.choice_1.internal_5ss.shape),
                downstream_3ss=rng.uniform(0.0, 1.0, size=spw.choice_1.downstream_3ss.shape),
                scalar_struct=rng.uniform(0.0, 5.0, size=spw.choice_1.scalar_struct.shape),
            )
            rand_windows.append(dataclasses.replace(spw, choice_0=c0, choice_1=c1))
        mutated_feat = dataclasses.replace(
            orig_feat,
            tier0a_raw=rand_t0a_raw,
            tier0a_centered=rand_t0a_cen,
            tier0b_iso_raw=rand_t0b_raw,
            tier0b_iso_centered=rand_t0b_cen,
            site_windows=tuple(rand_windows),
            site_motif_delta=rng.normal(0.0, 3.0, size=orig_feat.site_motif_delta.shape),
            site_motif_mean=rng.normal(0.0, 3.0, size=orig_feat.site_motif_mean.shape),
        )

        traj_orig = model.forward_gene_trajectory(rec, tok, orig_feat, [0.0, 3.0, 5.0]).detach().numpy()
        traj_mut = model.forward_gene_trajectory(rec, tok, mutated_feat, [0.0, 3.0, 5.0]).detach().numpy()
        assert np.max(np.abs(traj_orig - traj_mut)) == 0.0

        pred_orig = model.predict_gene(rec, tok, orig_feat, fold=1)
        pred_mut = model.predict_gene(rec, tok, mutated_feat, fold=1)
        assert isinstance(pred_orig, GeneForecastPrediction)
        assert np.max(np.abs(pred_orig.pi_day3 - pred_mut.pi_day3)) == 0.0
        assert np.max(np.abs(pred_orig.pi_day5 - pred_mut.pi_day5)) == 0.0


def test_oracle2_variant_tier0a_only_exact_zero_tier0b_leak() -> None:
    records, toks, feats = _make_synthetic_cohort(n_site2=2, n_site3=1, n_iso=1)
    pca = _make_cellstate_pca(seed=103)

    cfg = SeqCoordODEConfig(variant="tier0a_only", dynamics_mode="finite_kappa", max_epochs=5, patience=3, seed=9)
    model = SeqCoordODE(cfg)
    model.fit_fold(records[:-1], records[-1:], toks, feats, pca, dm_concentration=50.0, seed=9)

    rng = np.random.default_rng(1001)
    for rec in records:
        tok = toks[rec.gene_id]
        orig_feat = feats[rec.gene_id]
        k_g = len(rec.isoform_ids)
        rand_t0b_raw = rng.normal(0.0, 5.0, size=(k_g, D_ISO0B))
        rand_t0b_cen = rand_t0b_raw - rand_t0b_raw.mean(axis=0, keepdims=True)
        rand_windows = tuple(
            dataclasses.replace(
                spw,
                choice_0=dataclasses.replace(spw.choice_0, upstream_5ss=rng.uniform(0.0, 1.0, size=spw.choice_0.upstream_5ss.shape)),
                choice_1=dataclasses.replace(spw.choice_1, upstream_5ss=rng.uniform(0.0, 1.0, size=spw.choice_1.upstream_5ss.shape)),
            )
            for spw in orig_feat.site_windows
        )
        mutated_feat = dataclasses.replace(
            orig_feat,
            tier0b_iso_raw=rand_t0b_raw,
            tier0b_iso_centered=rand_t0b_cen,
            site_windows=rand_windows,
            site_motif_delta=rng.normal(0.0, 3.0, size=orig_feat.site_motif_delta.shape),
            site_motif_mean=rng.normal(0.0, 3.0, size=orig_feat.site_motif_mean.shape),
        )
        traj_orig = model.forward_gene_trajectory(rec, tok, orig_feat, [0.0, 3.0, 5.0]).detach().numpy()
        traj_mut = model.forward_gene_trajectory(rec, tok, mutated_feat, [0.0, 3.0, 5.0]).detach().numpy()
        assert np.max(np.abs(traj_orig - traj_mut)) == 0.0


def test_oracle2_label_swap_equivariance_untrained_randomized_and_trained() -> None:
    rec2, tok2, feat2 = _build_site_level_2x2_gene("SWAP_2X2", intervening_nt=563, seed=13)
    rec3, tok3, feat3 = _build_site_level_3site_gene("SWAP_3S", seed=23)
    eval_times = [0.0, 1.5, 3.0, 5.0]

    # (a) Untrained model with randomized non-zero readout weights (both finite_kappa & instantaneous)
    for dyn_mode in ("finite_kappa", "instantaneous"):
        model_rand = SeqCoordODE(SeqCoordODEConfig(variant="full", dynamics_mode=dyn_mode, seed=17))
        gen = torch.Generator().manual_seed(777)
        with torch.no_grad():
            for param in model_rand.parameters():
                param.copy_(torch.randn(param.shape, generator=gen, dtype=torch.float64) * 0.25)

        for rec, tok, feat in ((rec2, tok2, feat2), (rec3, tok3, feat3)):
            traj_orig = model_rand.forward_gene_trajectory(rec, tok, feat, eval_times)
            assert traj_orig.shape == (len(eval_times), len(rec.token_names))
            assert torch.allclose(traj_orig.sum(dim=-1), torch.ones(len(eval_times), dtype=torch.float64), atol=1e-14)
            for m in range(len(tok.sites)):
                tok_sw, feat_sw = _swap_site_bundle(tok, feat, m)
                traj_sw = model_rand.forward_gene_trajectory(rec, tok_sw, feat_sw, eval_times)
                disc = torch.max(torch.abs(traj_orig - traj_sw)).item()
                assert disc < SWAP_INVARIANCE_TOL

    # (b) fit_fold-trained SeqCoordODE(variant="full", dynamics_mode="finite_kappa")
    records, toks, feats = _make_synthetic_cohort(n_site2=2, n_site3=1, n_iso=2)
    pca = _make_cellstate_pca(seed=104)
    model_tr = SeqCoordODE(SeqCoordODEConfig(variant="full", dynamics_mode="finite_kappa", max_epochs=5, patience=3, seed=29))
    model_tr.fit_fold(records[:-1], records[-1:], toks, feats, pca, dm_concentration=50.0, seed=29)

    for rec, tok, feat in ((rec2, tok2, feat2), (rec3, tok3, feat3)):
        traj_orig = model_tr.forward_gene_trajectory(rec, tok, feat, eval_times)
        for m in range(len(tok.sites)):
            tok_sw, feat_sw = _swap_site_bundle(tok, feat, m)
            traj_sw = model_tr.forward_gene_trajectory(rec, tok_sw, feat_sw, eval_times)
            disc = torch.max(torch.abs(traj_orig - traj_sw)).item()
            assert disc < SWAP_INVARIANCE_TOL

        # Also verify consistency across forward_gene, predict_gene, and predict_gene_times
        p3, p5 = model_tr.forward_gene(rec, tok, feat)
        pred = model_tr.predict_gene(rec, tok, feat, fold=2)
        arr_times = model_tr.predict_gene_times(rec, tok, feat, [0.0, 3.0, 5.0])
        assert pred.fold == 2
        assert np.max(np.abs(pred.pi_day3 - p3.detach().numpy())) < 1e-14
        assert np.max(np.abs(pred.pi_day5 - p5.detach().numpy())) < 1e-14
        assert np.max(np.abs(arr_times[1] - pred.pi_day3)) < 1e-14
        assert np.max(np.abs(arr_times[2] - pred.pi_day5)) < 1e-14


def test_epoch0_zero_displacement_anchor_equals_constant_day0_share() -> None:
    rec, tok, feat = _build_site_level_2x2_gene("ANCHOR_G1", seed=33)
    for variant in ("full", "tier0a_only", "A1_no_features"):
        model = SeqCoordODE(SeqCoordODEConfig(variant=variant, dynamics_mode="finite_kappa"))
        traj = model.forward_gene_trajectory(rec, tok, feat, [0.0, 3.0, 5.0]).detach().numpy()
        assert np.max(np.abs(traj[1] - traj[0])) < 1e-14
        assert np.max(np.abs(traj[2] - traj[0])) < 1e-14


# ---------------------------------------------------------------------------
# 4. Oracle 3 — CenteredJointObjective, layer_b_read_mixture_loglik, & site2_only_centered_score
# ---------------------------------------------------------------------------


def test_oracle3_layer_b_read_mixture_loglik_matches_direct_sum() -> None:
    packed, records = _simulate_2x2_packed_gene(
        times=(0.0, 3.0, 5.0),
        replicates=2,
        reads_per_sample=40,
        seed=55,
        include_zero_read_sample=True,
    )
    rng = np.random.default_rng(56)
    n_samples = len(packed.sample_ids)
    logits = rng.normal(0.0, 0.8, size=(n_samples, 4))
    log_pi_np = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
    log_pi = torch.tensor(log_pi_np, dtype=torch.float64, requires_grad=True)

    ll_restored = layer_b_read_mixture_loglik(packed, log_pi, restore_offset=True)
    ll_unrestored = layer_b_read_mixture_loglik(packed, log_pi, restore_offset=False)
    assert ll_restored.shape == (n_samples,)
    assert ll_restored.dtype == torch.float64

    pi_np = np.exp(log_pi_np)
    expected = np.zeros(n_samples, dtype=np.float64)
    for s, rec in enumerate(records):
        if rec.n_reads > 0:
            probs_r = rec.a.toarray() @ pi_np[s]
            expected[s] = float(np.sum(np.log(probs_r)))

    assert np.max(np.abs(ll_restored.detach().numpy() - expected)) < 1e-12

    # Gradients of restored vs. unrestored must match identically
    g_rest = torch.autograd.grad(ll_restored.sum(), log_pi, retain_graph=True)[0]
    g_unrest = torch.autograd.grad(ll_unrestored.sum(), log_pi)[0]
    assert torch.max(torch.abs(g_rest - g_unrest)).item() < 1e-13


def test_oracle3_site2_only_centered_score_zero_on_axis_and_autograd_match() -> None:
    # Exact zero d ell / d J on h_tilde_1 = h_tilde_2 = 0 for all J
    for b2_choice in (0, 1):
        for j_val in (-3.0, 0.0, 2.5):
            phi_np = np.array([0.0, 0.0, j_val], dtype=np.float64)
            score_np = site2_only_centered_score(phi_np, b2_choice=b2_choice)
            assert isinstance(score_np, np.ndarray)
            assert score_np.shape == (3,)
            assert abs(float(score_np[2])) < 1e-15
            concordance = 1.0 / (1.0 + math.exp(-0.5 * j_val))
            expected_dh1 = (concordance - 0.5) if b2_choice == 1 else (0.5 - concordance)
            assert abs(float(score_np[0]) - expected_dh1) < 1e-15
            expected_dh2 = 0.5 if b2_choice == 1 else -0.5
            assert abs(float(score_np[1]) - expected_dh2) < 1e-15

    # Match torch.autograd.grad on arbitrary phi = (h_tilde_1, h_tilde_2, J)
    for b2_choice in (0, 1):
        for phi_vals in ([0.7, -0.4, 1.3], [-1.2, 0.8, -0.9], [1.5, 0.2, 2.1]):
            phi_t = torch.tensor(phi_vals, dtype=torch.float64, requires_grad=True)
            z = phi_to_reference_logits_2x2(phi_t)
            logits = torch.cat([z, torch.zeros(1, dtype=torch.float64)])
            pi = torch.softmax(logits, dim=-1)
            p_obs = (pi[2] + pi[3]) if b2_choice == 1 else (pi[0] + pi[1])
            grad_auto = torch.autograd.grad(torch.log(p_obs), phi_t)[0]

            score_t = site2_only_centered_score(phi_t.detach(), b2_choice=b2_choice)
            assert isinstance(score_t, torch.Tensor)
            assert torch.max(torch.abs(score_t - grad_auto)).item() < 1e-13

    # Non-zero d ell / d J when h_tilde_1 != 0 and J != 0
    score_off = site2_only_centered_score(np.array([1.2, 0.3, 1.5], dtype=np.float64), b2_choice=1)
    assert abs(float(score_off[2])) > 1e-3


def test_oracle3_centered_joint_shared_j_preserves_regime_r2_and_all_deviation_modes() -> None:
    times = (0.0, 3.0, 5.0)
    replicates = 2
    rng = np.random.default_rng(2026)
    base_h = {0.0: (-0.8, 0.6), 3.0: (0.1, -0.2), 5.0: (0.9, -0.7)}
    phi_by_sample = np.zeros((len(times) * replicates, 3), dtype=np.float64)
    for s in range(len(times) * replicates):
        t = times[s // replicates]
        dh = rng.normal(0.0, 0.4, size=2)
        phi_by_sample[s] = np.array([base_h[t][0] + dh[0], base_h[t][1] + dh[1], 0.0], dtype=np.float64)

    packed, _ = _simulate_2x2_packed_gene(
        times=times,
        replicates=replicates,
        phi_by_sample=phi_by_sample,
        reads_per_sample=160,
        seed=2027,
    )
    l_tilde, _ = centered_adapter_2x2()

    # 1. shared_J under Regime R2 (mode="independent_choice")
    model_r2 = SingleGeneCoordModel(packed.times, mode="independent_choice", kappa=1.0)
    res_r2 = fit_centered_joint(packed, model_r2, deviation_mode="shared_J")
    assert res_r2.converged is True
    assert res_r2.finite is True
    assert np.max(np.abs(res_r2.u - (res_r2.delta_phi_sample @ l_tilde.T))) < 1e-14
    assert np.max(np.abs(res_r2.delta_phi_sample[:, 2])) < 1e-15
    # Every sample's log-odds ratio log((pi_00 * pi_11) / (pi_10 * pi_01)) == 0 to < 1e-13
    lor = np.log((res_r2.pi[:, 0] * res_r2.pi[:, 3]) / (res_r2.pi[:, 1] * res_r2.pi[:, 2]))
    assert np.max(np.abs(lor)) < 1e-13

    # 2. constant_marginal_r1a and constant_marginal_r1b (Psi_1 == Psi_2 == 0.5 in every sample)
    for dev_mode in ("constant_marginal_r1a", "constant_marginal_r1b"):
        model_r1 = SingleGeneCoordModel(packed.times, mode="constant_marginal_1d", kappa=1.0)
        res_r1 = fit_centered_joint(packed, model_r1, deviation_mode=dev_mode)
        assert res_r1.converged is True
        assert res_r1.finite is True
        assert np.max(np.abs(res_r1.u - (res_r1.delta_phi_sample @ l_tilde.T))) < 1e-14
        psi_1 = res_r1.pi[:, 1] + res_r1.pi[:, 3]
        psi_2 = res_r1.pi[:, 2] + res_r1.pi[:, 3]
        assert np.max(np.abs(psi_1 - 0.5)) < 1e-14
        assert np.max(np.abs(psi_2 - 0.5)) < 1e-14
        if dev_mode == "constant_marginal_r1a":
            assert np.max(np.abs(res_r1.delta_phi_sample)) < 1e-15
        else:
            assert np.max(np.abs(res_r1.delta_phi_sample[:, :2])) < 1e-15

    # 3. heterogeneous_r4 and full_contrast
    for dev_mode in ("heterogeneous_r4", "full_contrast"):
        model_3d = SingleGeneCoordModel(packed.times, mode="coord_3d", kappa=1.0)
        obj = CenteredJointObjective(packed, model_3d, deviation_mode=dev_mode)
        comps = obj.components()
        assert isinstance(comps, dict)
        assert torch.isfinite(obj.forward()).all()
        res_3d = fit_centered_joint(packed, model_3d, deviation_mode=dev_mode)
        assert res_3d.converged is True
        assert res_3d.finite is True
        assert np.max(np.abs(res_3d.u - (res_3d.delta_phi_sample @ l_tilde.T))) < 1e-14
        assert np.allclose(res_3d.pi.sum(axis=1), 1.0, atol=1e-14)


# ---------------------------------------------------------------------------
# 5. Gate G3 Verifier & Error Boundaries (Contract §4)
# ---------------------------------------------------------------------------


def test_verify_gate_g3_report_passes_on_trained_model() -> None:
    records, toks, feats = _make_synthetic_cohort(n_site2=2, n_site3=1, n_iso=1)
    pca = _make_cellstate_pca(seed=105)
    model = SeqCoordODE(SeqCoordODEConfig(variant="full", dynamics_mode="finite_kappa", max_epochs=5, patience=3, seed=41))
    model.fit_fold(records[:-1], records[-1:], toks, feats, pca, dm_concentration=50.0, seed=41)

    report = verify_gate_g3(model, records, toks, feats, eval_times=(0.0, 3.0, 5.0))
    assert isinstance(report, GateG3Report)
    assert report.passed is True
    assert report.max_share_drift_vs_tight <= 1e-3
    assert report.max_label_swap_discrepancy < 1e-15
    assert report.contraction_verified is True
    assert report.max_contraction_ratio_excess <= 1e-12
    assert report.site2_only_grad_j_abs < 1e-15
    assert report.nfe_standard > 0
    assert report.nfe_tight > 0


def test_error_boundaries_config_and_single_gene_model() -> None:
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(variant="not_a_variant"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(dynamics_mode="rk4"))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(kappa_min=0.0))
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(kappa_min=2.0, kappa_max=2.0))
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(h_max=0.0))
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(j_max=-1.0))
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(vocab_dropout_prob=-0.1))
    with pytest.raises(ValueError):
        SeqCoordODE(SeqCoordODEConfig(vocab_dropout_prob=1.0))

    with pytest.raises(ValueError):
        SingleGeneCoordModel((0.0, 3.0, 5.0), mode="bad_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SingleGeneCoordModel((0.0, 3.0, 5.0), kappa=0.0)
    with pytest.raises(ValueError):
        SingleGeneCoordModel((0.0, 3.0, 5.0), kappa=-0.5)
    with pytest.raises(ValueError):
        SingleGeneCoordModel((0.0, 3.0, 5.0), kappa=float("nan"))
    with pytest.raises(ValueError):
        SingleGeneCoordModel((0.0, 3.0, 5.0), h_max=0.0)
    with pytest.raises(ValueError):
        SingleGeneCoordModel((0.0, 3.0, 5.0), j_max=-2.0)


def test_error_boundaries_fit_fold_confirmation_and_case_study_guards() -> None:
    records, toks, feats = _make_synthetic_cohort(n_site2=2, n_site3=0, n_iso=1)
    pca = _make_cellstate_pca(seed=106)
    model = SeqCoordODE(SeqCoordODEConfig(variant="full", max_epochs=2, patience=2, seed=5))

    # Confirmation gene in train_records or val_records -> ValueError
    conf_rec, conf_tok, conf_feat = _build_site_level_2x2_gene("CONF_G1", chrom="chr8", split="confirmation", seed=61)
    toks_with_conf = {**toks, conf_rec.gene_id: conf_tok}
    feats_with_conf = {**feats, conf_rec.gene_id: conf_feat}
    with pytest.raises(ValueError):
        model.fit_fold([*records[:2], conf_rec], records[2:], toks_with_conf, feats_with_conf, pca, dm_concentration=50.0)
    with pytest.raises(ValueError):
        model.fit_fold(records[:2], [conf_rec], toks_with_conf, feats_with_conf, pca, dm_concentration=50.0)

    # is_encoder_train_excluded == True (HNRNPD / ACTN4) -> ValueError
    for case_gid in (HNRNPD_GENE_ID, ACTN4_GENE_ID):
        excl_rec, excl_tok, excl_feat = _build_site_level_2x2_gene(
            case_gid,
            chrom="chr4",
            split="development",
            is_encoder_train_excluded=True,
            seed=62,
        )
        toks_ex = {**toks, case_gid: excl_tok}
        feats_ex = {**feats, case_gid: excl_feat}
        with pytest.raises(ValueError):
            model.fit_fold([*records[:2], excl_rec], records[2:], toks_ex, feats_ex, pca, dm_concentration=50.0)


def test_error_boundaries_centered_joint_objective_and_fit_centered_joint() -> None:
    packed_k4, _ = _simulate_2x2_packed_gene(times=(0.0, 3.0, 5.0), replicates=2, reads_per_sample=30, seed=81)
    model_ok = SingleGeneCoordModel(packed_k4.times, mode="coord_3d", kappa=1.0)

    # packed.n_isoforms != 4 -> ValueError
    recs_k3 = [
        ReadLikelihoods(
            gene_id="SYN_K3",
            sample_id=f"s{s}",
            time=(0.0, 3.0, 5.0)[s],
            replicate=1,
            a=sparse.csr_array(np.eye(3, dtype=np.float64)),
        )
        for s in range(3)
    ]
    packed_k3 = pack_gene(recs_k3)
    with pytest.raises(ValueError):
        CenteredJointObjective(packed_k3, model_ok)

    # Invalid deviation_mode or negative/non-finite lam_marg / lam_j -> ValueError
    with pytest.raises(ValueError):
        CenteredJointObjective(packed_k4, model_ok, deviation_mode="bad_dev")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        CenteredJointObjective(packed_k4, model_ok, lam_marg=-1.0)
    with pytest.raises(ValueError):
        CenteredJointObjective(packed_k4, model_ok, lam_j=-0.01)
    with pytest.raises(ValueError):
        CenteredJointObjective(packed_k4, model_ok, lam_marg=float("nan"))
    with pytest.raises(ValueError):
        CenteredJointObjective(packed_k4, model_ok, lam_j=float("inf"))

    # Unknown lbfgs kwarg -> ValueError
    with pytest.raises(ValueError):
        fit_centered_joint(packed_k4, model_ok, deviation_mode="shared_J", not_a_valid_lbfgs_option=123)
