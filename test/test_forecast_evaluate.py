"""Independent, implementation-blind contract verification suite for `read2iso.forecast.evaluate` (`M08-T03b`).

All expected values, mathematical oracles, tolerances, and synthetic fixtures are derived strictly
from `docs/m08-contractive-cellstate-ode/interface-contract-evaluate.md` (`v1.1`), upstream M06-M08
interface contracts, and first principles (`R11`, `R12`, `Safeguards M8-S1, M8-S3, M8-S4, M8-S5`).
"""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from read2iso.forecast import evaluate as eval_mod
from read2iso.forecast.baselines import BaselineFitConfig, HorizonMetrics
from read2iso.forecast.evaluate import (
    GateG2Result,
    GateG4Result,
    GaussNewtonJDiagnostics,
    M08LayerACVReport,
    SpanTruncationModel,
    apply_vocabulary_dropout_eval,
    build_testbed_a_gene_family,
    compute_gauss_newton_j_diagnostics,
    make_zero_bridge_likelihoods,
    permute_features_stratified,
    run_m08_layer_a_cv,
    run_simulations_s1_s3,
    run_step3_truncation_sensitivity,
    run_testbed_a_coordination_benchmark,
)
from read2iso.forecast.features import (
    D_ISO0B,
    GeneFeatureBundle,
    IndexedFasta,
    build_gene_feature_bundle,
    compute_day0_gene_context,
)
from read2iso.forecast.model import SeqCoordODEConfig
from read2iso.observation import Alignment, KeptRead, gene_likelihoods, is_withheld
from read2iso.readsim import Isoform, ReadModel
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
    phi_to_reference_logits_2x2,
)

# ---------------------------------------------------------------------------
# Independent first-principles mathematical & synthetic fixture helpers
# ---------------------------------------------------------------------------


def _pi_from_phi_2x2(phi: np.ndarray) -> np.ndarray:
    """Compute canonical (00, 10, 01, 11) simplex probabilities from centered phi = (h1, h2, J)."""
    z = np.asarray(phi_to_reference_logits_2x2(np.asarray(phi, dtype=np.float64)), dtype=np.float64)
    logits = np.array([z[0], z[1], z[2], 0.0], dtype=np.float64)
    logits = logits - np.max(logits)
    ex = np.exp(logits)
    return ex / np.sum(ex)


def _read_mixture_loglik_2x2(a_dense: np.ndarray, phi: np.ndarray) -> float:
    """Compute exact read-mixture log-likelihood sum_r log(a_r . pi(phi))."""
    pi = _pi_from_phi_2x2(phi)
    mix = a_dense @ pi
    return float(np.sum(np.log(mix)))


def _numerical_neg_hessian_2x2(a_dense: np.ndarray, phi: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Compute raw observed negative Hessian -nabla^2 ell(phi) by central finite differences."""
    phi = np.asarray(phi, dtype=np.float64)
    hess = np.zeros((3, 3), dtype=np.float64)
    f0 = _read_mixture_loglik_2x2(a_dense, phi)
    for i in range(3):
        ei = np.zeros(3, dtype=np.float64)
        ei[i] = eps
        fp = _read_mixture_loglik_2x2(a_dense, phi + ei)
        fm = _read_mixture_loglik_2x2(a_dense, phi - ei)
        hess[i, i] = -(fp - 2.0 * f0 + fm) / (eps * eps)
        for j in range(i + 1, 3):
            ej = np.zeros(3, dtype=np.float64)
            ej[j] = eps
            fpp = _read_mixture_loglik_2x2(a_dense, phi + ei + ej)
            fpm = _read_mixture_loglik_2x2(a_dense, phi + ei - ej)
            fmp = _read_mixture_loglik_2x2(a_dense, phi - ei + ej)
            fmm = _read_mixture_loglik_2x2(a_dense, phi - ei - ej)
            val = -(fpp - fpm - fmp + fmm) / (4.0 * eps * eps)
            hess[i, j] = val
            hess[j, i] = val
    return hess


def _make_synthetic_chrom_seq(length: int = 8000, *, seed: int = 17, inject_rbfox_at: tuple[int, ...] = ()) -> str:
    """Generate a deterministic synthetic DNA sequence with canonical GT/AG junctions and optional RBFOX motifs."""
    rng = np.random.default_rng(seed)
    bases = np.array(list("ACGT"))
    chars = list(rng.choice(bases, size=length))
    for pos in inject_rbfox_at:
        motif = "TGCATG"
        if 0 <= pos <= length - len(motif):
            chars[pos : pos + len(motif)] = list(motif)
    return "".join(chars)


def _install_canonical_junctions(seq_chars: list[str], exons: tuple[tuple[int, int], ...]) -> None:
    """Plant canonical '+' strand GT donor and AG acceptor dinucleotides for every intron."""
    for i in range(len(exons) - 1):
        don_start = exons[i][1]
        acc_end = exons[i + 1][0]
        if don_start + 2 <= len(seq_chars):
            seq_chars[don_start : don_start + 2] = ["G", "T"]
        if acc_end - 2 >= 0:
            seq_chars[acc_end - 2 : acc_end] = ["A", "G"]


def _build_complete_2x2_gene_fixture(
    gene_id: str = "ENSG_TEST_2X2_0001",
    chrom: str = "chr1",
    *,
    split: str = "development",
    m2_split: str = "none",
    is_encoder_train_excluded: bool = False,
    has_unk: bool = True,
    targets_masked: bool = False,
    token_counts: np.ndarray | None = None,
    unk_artifact_counts: np.ndarray | None = None,
    unk_isoform_counts: np.ndarray | None = None,
    plant_rbfox_site0: bool = False,
    seed: int = 101,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Construct an authentic complete 2x2 (K_g=4, M_g=2) gene record, tokenization, and feature bundle."""
    # Exons on '+' strand: constitutive E1, cassette C1, constitutive E2, cassette C2, constitutive E3
    e1 = (300, 500)
    c1 = (900, 1020)
    e2 = (1400, 1700)
    c2 = (2100, 2240)
    e3 = (2600, 2900)

    iso_exons = [
        (e1, e2, e3),          # (0, 0)
        (e1, c1, e2, e3),      # (1, 0)
        (e1, e2, c2, e3),      # (0, 1)
        (e1, c1, e2, c2, e3),  # (1, 1)
    ]
    iso_ids = tuple(f"{gene_id}_TX{i}" for i in range(4))
    structures = [
        TranscriptStructure(
            transcript_id=iso_ids[i],
            gene_id=gene_id,
            chrom=chrom,
            strand="+",
            exons=iso_exons[i],
        )
        for i in range(4)
    ]

    seq_chars = list(_make_synthetic_chrom_seq(4000, seed=seed))
    for exs in iso_exons:
        _install_canonical_junctions(seq_chars, exs)
    if plant_rbfox_site0:
        # Plant multiple RBFOX motifs in C1 downstream proximal intron (1025..1160)
        for pos in (1030, 1050, 1070, 1090, 1110):
            seq_chars[pos : pos + 6] = list("TGCATG")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_chars)})

    tok = SplicingTokenizer().tokenize_gene(structures, reorder_complete_2x2=True)
    # Align structures to tokenized isoform order
    struct_by_id = {s.transcript_id: s for s in structures}
    ordered_structures = [struct_by_id[tid] for tid in tok.isoform_ids]

    sqanti_rows: dict[str, dict[str, str]] = {}
    for idx, s in enumerate(ordered_structures):
        spliced_len = s.spliced_length
        sqanti_rows[s.transcript_id] = {
            "isoform": s.transcript_id,
            "length": str(spliced_len),
            "exons": str(len(s.exons)),
            "structural_category": "full-splice_match" if idx % 2 == 0 else "novel_in_catalog",
            "coding": "coding",
            "CDS_length": str(max(100, spliced_len - 120)),
            "CDS_start": "40",
            "CDS_end": str(max(140, spliced_len - 80)),
            "predicted_NMD": "FALSE" if idx < 3 else "TRUE",
            "within_CAGE_peak": "TRUE" if idx % 2 == 0 else "FALSE",
            "within_polyA_site": "TRUE",
            "polyA_motif_found": "TRUE",
            "filter_result": "Isoform",
        }

    u_ids = (f"{gene_id}_U_ART", f"{gene_id}_U_ISO") if has_unk else ()
    token_names = (*tok.isoform_ids, "UNK") if has_unk else tok.isoform_ids
    n_cols = len(token_names)

    if token_counts is None:
        if has_unk:
            base = np.array(
                [
                    [40.0, 30.0, 25.0, 35.0, 20.0],
                    [42.0, 28.0, 26.0, 34.0, 22.0],
                    [38.0, 32.0, 24.0, 36.0, 18.0],
                    [35.0, 35.0, 20.0, 40.0, 25.0],
                    [33.0, 37.0, 21.0, 39.0, 24.0],
                    [36.0, 34.0, 19.0, 41.0, 26.0],
                    [28.0, 42.0, 18.0, 45.0, 30.0],
                    [30.0, 40.0, 17.0, 47.0, 28.0],
                    [29.0, 41.0, 19.0, 44.0, 32.0],
                ],
                dtype=np.float64,
            )
        else:
            base = np.array(
                [
                    [40.0, 30.0, 25.0, 35.0],
                    [42.0, 28.0, 26.0, 34.0],
                    [38.0, 32.0, 24.0, 36.0],
                    [35.0, 35.0, 20.0, 40.0],
                    [33.0, 37.0, 21.0, 39.0],
                    [36.0, 34.0, 19.0, 41.0],
                    [28.0, 42.0, 18.0, 45.0],
                    [30.0, 40.0, 17.0, 47.0],
                    [29.0, 41.0, 19.0, 44.0],
                ],
                dtype=np.float64,
            )
        token_counts = base
    else:
        token_counts = np.asarray(token_counts, dtype=np.float64).copy()
        assert token_counts.shape == (9, n_cols)

    if unk_artifact_counts is None:
        if has_unk:
            unk_artifact_counts = np.round(token_counts[:, -1] * 0.7, 6)
        else:
            unk_artifact_counts = np.zeros(9, dtype=np.float64)
    else:
        unk_artifact_counts = np.asarray(unk_artifact_counts, dtype=np.float64).copy()

    if unk_isoform_counts is None:
        if has_unk:
            unk_isoform_counts = token_counts[:, -1] - unk_artifact_counts
        else:
            unk_isoform_counts = np.zeros(9, dtype=np.float64)
    else:
        unk_isoform_counts = np.asarray(unk_isoform_counts, dtype=np.float64).copy()

    day0_pooled = token_counts[0:3].sum(axis=0).astype(np.float64)
    day0_unk_art = float(unk_artifact_counts[0:3].sum())
    day0_unk_iso = float(unk_isoform_counts[0:3].sum())
    day0_oov_obs = 2 if (has_unk and day0_pooled[-1] > 0.0) else 0

    if targets_masked:
        token_counts[3:9, :] = np.nan
        unk_artifact_counts[3:9] = np.nan
        unk_isoform_counts[3:9] = np.nan

    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split=split,  # type: ignore[arg-type]
        m2_split=m2_split,  # type: ignore[arg-type]
        is_encoder_train_excluded=is_encoder_train_excluded,
        isoform_ids=tok.isoform_ids,
        has_unk=has_unk,
        token_names=token_names,
        u_transcript_ids=u_ids,
        token_counts=token_counts,
        unk_artifact_counts=unk_artifact_counts,
        unk_isoform_counts=unk_isoform_counts,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=day0_unk_art,
        day0_unk_isoform_count=day0_unk_iso,
        day0_oov_observed_tx_count=day0_oov_obs,
        targets_masked=targets_masked,
    )
    feat = build_gene_feature_bundle(rec, tok, ordered_structures, sqanti_rows, fasta)
    return rec, tok, feat


def _build_k2_site_gene_fixture(
    gene_id: str,
    chrom: str,
    *,
    signal_sign: float,
    has_unk: bool = True,
    split: str = "development",
    m2_split: str = "none",
    is_encoder_train_excluded: bool = False,
    targets_masked: bool = False,
    seed: int = 0,
) -> tuple[GeneCohortRecord, GeneTokenization, GeneFeatureBundle]:
    """Build a synthetic 2-isoform cassette-exon gene with planted feature-driven Day-3/Day-5 shifts."""
    rng = np.random.default_rng(seed)
    e1 = (300, 500)
    c1 = (900, 1050)
    e2 = (1450, 1750)
    iso_ids = (f"{gene_id}_TX0", f"{gene_id}_TX1")
    structures = [
        TranscriptStructure(iso_ids[0], gene_id, chrom, "+", (e1, e2)),
        TranscriptStructure(iso_ids[1], gene_id, chrom, "+", (e1, c1, e2)),
    ]

    seq_chars = list(_make_synthetic_chrom_seq(2500, seed=seed + 500))
    _install_canonical_junctions(seq_chars, (e1, e2))
    _install_canonical_junctions(seq_chars, (e1, c1, e2))
    if signal_sign > 0:
        for pos in (1060, 1080, 1100, 1120, 1140):
            seq_chars[pos : pos + 6] = list("TGCATG")
    fasta = IndexedFasta.from_dict({chrom: "".join(seq_chars)})

    tok = SplicingTokenizer().tokenize_gene(structures)
    struct_by_id = {s.transcript_id: s for s in structures}
    ordered_structures = [struct_by_id[tid] for tid in tok.isoform_ids]

    # Plant strong Tier 0a + Tier 0b contrast correlated with signal_sign
    sqanti_rows = {
        tok.isoform_ids[0]: {
            "isoform": tok.isoform_ids[0],
            "length": str(ordered_structures[0].spliced_length),
            "exons": "2",
            "structural_category": "full-splice_match",
            "coding": "coding",
            "CDS_length": "400",
            "CDS_start": "40",
            "CDS_end": "440",
            "predicted_NMD": "TRUE" if signal_sign > 0 else "FALSE",
            "within_CAGE_peak": "FALSE" if signal_sign > 0 else "TRUE",
            "within_polyA_site": "TRUE",
            "polyA_motif_found": "TRUE",
            "filter_result": "Isoform",
        },
        tok.isoform_ids[1]: {
            "isoform": tok.isoform_ids[1],
            "length": str(ordered_structures[1].spliced_length),
            "exons": "3",
            "structural_category": "novel_in_catalog" if signal_sign > 0 else "full-splice_match",
            "coding": "coding",
            "CDS_length": "520",
            "CDS_start": "40",
            "CDS_end": "560",
            "predicted_NMD": "FALSE" if signal_sign > 0 else "TRUE",
            "within_CAGE_peak": "TRUE" if signal_sign > 0 else "FALSE",
            "within_polyA_site": "TRUE",
            "polyA_motif_found": "TRUE",
            "filter_result": "Isoform",
        },
    }

    # Planted probabilities: Day 0 near [0.45, 0.45, 0.10], shifting strongly toward TX1 if signal_sign > 0 else TX0
    u_ids = (f"{gene_id}_U0",) if has_unk else ()
    token_names = (*tok.isoform_ids, "UNK") if has_unk else tok.isoform_ids
    if has_unk:
        p0 = np.array([0.45, 0.45, 0.10], dtype=np.float64)
        shift3 = 0.22 * signal_sign
        shift5 = 0.34 * signal_sign
        p3 = np.array([0.45 - shift3, 0.45 + shift3, 0.10], dtype=np.float64)
        p5 = np.array([0.44 - shift5, 0.44 + shift5, 0.12], dtype=np.float64)
    else:
        p0 = np.array([0.50, 0.50], dtype=np.float64)
        shift3 = 0.22 * signal_sign
        shift5 = 0.34 * signal_sign
        p3 = np.array([0.50 - shift3, 0.50 + shift3], dtype=np.float64)
        p5 = np.array([0.50 - shift5, 0.50 + shift5], dtype=np.float64)

    rows = []
    for p_day in (p0, p0, p0, p3, p3, p3, p5, p5, p5):
        rows.append(rng.multinomial(240, p_day).astype(np.float64))
    counts = np.vstack(rows)
    if has_unk:
        unk_art = np.round(counts[:, -1] * 0.75, 6)
        unk_iso = counts[:, -1] - unk_art
    else:
        unk_art = np.zeros(9, dtype=np.float64)
        unk_iso = np.zeros(9, dtype=np.float64)

    day0_pooled = counts[0:3].sum(axis=0).astype(np.float64)
    day0_unk_art = float(unk_art[0:3].sum())
    day0_unk_iso = float(unk_iso[0:3].sum())
    day0_oov_obs = 1 if (has_unk and day0_pooled[-1] > 0.0) else 0

    if targets_masked:
        counts[3:9, :] = np.nan
        unk_art[3:9] = np.nan
        unk_iso[3:9] = np.nan

    rec = GeneCohortRecord(
        gene_id=gene_id,
        chrom=chrom,
        strand="+",
        split=split,  # type: ignore[arg-type]
        m2_split=m2_split,  # type: ignore[arg-type]
        is_encoder_train_excluded=is_encoder_train_excluded,
        isoform_ids=tok.isoform_ids,
        has_unk=has_unk,
        token_names=token_names,
        u_transcript_ids=u_ids,
        token_counts=counts,
        unk_artifact_counts=unk_art,
        unk_isoform_counts=unk_iso,
        day0_pooled_counts=day0_pooled,
        day0_unk_artifact_count=day0_unk_art,
        day0_unk_isoform_count=day0_unk_iso,
        day0_oov_observed_tx_count=day0_oov_obs,
        targets_masked=targets_masked,
    )
    feat = build_gene_feature_bundle(rec, tok, ordered_structures, sqanti_rows, fasta)
    return rec, tok, feat


# ---------------------------------------------------------------------------
# Public surface smoke check
# ---------------------------------------------------------------------------


def test_public_surface_symbols_and_frozen_dataclasses() -> None:
    """Verify every public symbol in `interface-contract-evaluate.md` v1.1 is exported."""
    expected_callables = (
        permute_features_stratified,
        apply_vocabulary_dropout_eval,
        compute_gauss_newton_j_diagnostics,
        make_zero_bridge_likelihoods,
        run_m08_layer_a_cv,
        run_simulations_s1_s3,
        build_testbed_a_gene_family,
        run_testbed_a_coordination_benchmark,
        run_step3_truncation_sensitivity,
    )
    for fn in expected_callables:
        assert callable(fn)
    for cls in (GateG2Result, GateG4Result, M08LayerACVReport, GaussNewtonJDiagnostics):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.frozen is True  # type: ignore[attr-defined]
    assert hasattr(eval_mod, "SpanTruncationModel")


# ---------------------------------------------------------------------------
# Oracle 1: Zero-Bridge Exact Nullspace Theorem (ker G vs. Raw Hessian) & Delta ell_prof
# ---------------------------------------------------------------------------


def test_oracle1_zero_bridge_nullspace_vs_raw_hessian() -> None:
    """Oracle 1a: On zero-bridge reads, ker G has a J-component and Delta ell_prof < 1e-10 while raw -Hessian is full-rank."""
    # Construct (R, 4) matrix with bridging reads (unambiguous + partial + mixed)
    rows = []
    rows.extend([[1.0, 0.0, 0.0, 0.0]] * 8)
    rows.extend([[0.0, 1.0, 0.0, 0.0]] * 4)
    rows.extend([[0.0, 0.0, 1.0, 0.0]] * 4)
    rows.extend([[0.0, 0.0, 0.0, 1.0]] * 9)
    rows.extend([[0.8, 0.2, 0.3, 0.9]] * 10)
    rows.extend([[0.6, 0.6, 0.0, 0.0]] * 12)
    rows.extend([[0.0, 0.0, 0.5, 0.5]] * 13)
    a_orig = np.asarray(rows, dtype=np.float64)

    a_zero = make_zero_bridge_likelihoods(a_orig)
    assert isinstance(a_zero, sp.csr_array)
    assert a_zero.shape == a_orig.shape
    assert a_zero.dtype == np.float64

    a_zero_dense = a_zero.toarray()
    det = a_zero_dense[:, 0] * a_zero_dense[:, 3] - a_zero_dense[:, 1] * a_zero_dense[:, 2]
    assert np.max(np.abs(det)) < 1e-14

    phi_interior = np.array([0.3, -0.2, 1.1], dtype=np.float64)
    diag = compute_gauss_newton_j_diagnostics(a_zero, phi_interior)
    assert isinstance(diag, GaussNewtonJDiagnostics)
    assert diag.n_reads == a_orig.shape[0]
    assert diag.n_bridging_reads == 0
    assert diag.bridging_fraction == 0.0
    assert diag.singular_values.shape == (3,)
    assert diag.singular_values.dtype == np.float64
    assert diag.singular_values[0] >= diag.singular_values[1] >= diag.singular_values[2] >= 0.0
    assert diag.ker_g_dim >= 1
    assert diag.ker_g_has_j_component is True
    assert diag.max_null_j_loading > 1e-6
    assert diag.delta_ell_prof < 1e-10
    assert diag.weak_evidence_flag is True
    assert 0.0 <= diag.concordance_hat <= 1.0
    assert diag.profile_support_interval_1p92[0] <= diag.profile_support_interval_1p92[1]

    # Independent check: raw observed negative Hessian away from MLE is full-rank (non-singular)
    # Use purely marginal reads with non-trivial marginals evaluated away from MLE
    a_marg = np.vstack(
        [
            np.tile([1.0, 0.0, 1.0, 0.0], (15, 1)),
            np.tile([0.0, 1.0, 0.0, 1.0], (10, 1)),
            np.tile([1.0, 1.0, 0.0, 0.0], (14, 1)),
            np.tile([0.0, 0.0, 1.0, 1.0], (11, 1)),
        ]
    )
    diag_marg = compute_gauss_newton_j_diagnostics(a_marg, phi_interior)
    assert diag_marg.n_bridging_reads == 0
    assert diag_marg.ker_g_has_j_component is True
    assert diag_marg.delta_ell_prof < 1e-10
    assert diag_marg.weak_evidence_flag is True

    raw_neg_hess = _numerical_neg_hessian_2x2(a_marg, phi_interior)
    raw_sv = np.linalg.svd(raw_neg_hess, compute_uv=False)
    assert raw_sv[-1] > 1e-4, f"Expected full-rank raw negative Hessian away from MLE, got sv={raw_sv}"


def test_oracle1_full_span_reads_resolve_j_and_match_empirical_log_or() -> None:
    """Oracle 1b: Adding 25 full-span unambiguous reads yields ker_g_dim==0 and j_profile_maximizer matching log((n00*n11)/(n10*n01))."""
    # Exact counts: n00=8, n10=4, n01=4, n11=9 (total 25 reads)
    # Marginals: B1=0 has 12, B1=1 has 13; B2=0 has 12, B2=1 has 13
    n00, n10, n01, n11 = 8, 4, 4, 9
    expected_j = math.log((n00 * n11) / (n10 * n01))

    # Zero-bridge marginal reads with matching marginals (12/25 vs 13/25) so joint MLE for J is unchanged
    a_marg = np.vstack(
        [
            np.tile([1.0, 0.0, 1.0, 0.0], (12, 1)),
            np.tile([0.0, 1.0, 0.0, 1.0], (13, 1)),
            np.tile([1.0, 1.0, 0.0, 0.0], (12, 1)),
            np.tile([0.0, 0.0, 1.0, 1.0], (13, 1)),
        ]
    )
    a_full = np.vstack(
        [
            np.tile([1.0, 0.0, 0.0, 0.0], (n00, 1)),
            np.tile([0.0, 1.0, 0.0, 0.0], (n10, 1)),
            np.tile([0.0, 0.0, 1.0, 0.0], (n01, 1)),
            np.tile([0.0, 0.0, 0.0, 1.0], (n11, 1)),
        ]
    )
    a_combined = np.vstack([a_marg, a_full])

    phi_eval = np.array([0.1, -0.1, 0.5], dtype=np.float64)
    j_bounds = (-4.0, 4.0)
    n_grid = 161
    grid_step = (j_bounds[1] - j_bounds[0]) / (n_grid - 1)

    diag_dense = compute_gauss_newton_j_diagnostics(a_combined, phi_eval, j_grid_bounds=j_bounds, n_grid=n_grid)
    diag_csr_arr = compute_gauss_newton_j_diagnostics(sp.csr_array(a_combined), phi_eval, j_grid_bounds=j_bounds, n_grid=n_grid)
    diag_csr_mat = compute_gauss_newton_j_diagnostics(sp.csr_matrix(a_combined), phi_eval, j_grid_bounds=j_bounds, n_grid=n_grid)

    for diag in (diag_dense, diag_csr_arr, diag_csr_mat):
        assert diag.n_reads == a_combined.shape[0]
        assert diag.n_bridging_reads == 25
        assert diag.bridging_fraction == pytest.approx(25.0 / a_combined.shape[0], abs=1e-12)
        assert diag.ker_g_dim == 0
        assert diag.ker_g_has_j_component is False
        assert diag.weak_evidence_flag is False
        assert diag.delta_ell_prof >= 0.5
        assert abs(diag.j_profile_maximizer - expected_j) <= grid_step + 1e-9
        assert diag.profile_support_interval_1p92[0] <= diag.j_profile_maximizer <= diag.profile_support_interval_1p92[1]
        assert diag.boundary_flag is False


def test_oracle1_empty_matrix_and_error_boundaries() -> None:
    """Oracle 1c: R==0 empty (0, 4) matrix boundary and ValueError on wrong columns or all-zero rows."""
    phi = np.array([0.3, -0.2, 1.1], dtype=np.float64)
    empty_dense = np.zeros((0, 4), dtype=np.float64)
    empty_csr = sp.csr_array((0, 4), dtype=np.float64)

    for empty in (empty_dense, empty_csr):
        diag = compute_gauss_newton_j_diagnostics(empty, phi)
        assert diag.n_reads == 0
        assert diag.n_bridging_reads == 0
        assert diag.bridging_fraction == 0.0
        assert diag.ker_g_dim == 3
        assert diag.ker_g_has_j_component is True
        assert diag.delta_ell_prof == 0.0
        assert diag.weak_evidence_flag is True

    with pytest.raises(ValueError):
        compute_gauss_newton_j_diagnostics(np.ones((4, 3), dtype=np.float64), phi)
    with pytest.raises(ValueError):
        compute_gauss_newton_j_diagnostics(np.ones((4, 5), dtype=np.float64), phi)
    with pytest.raises(ValueError):
        compute_gauss_newton_j_diagnostics(np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]), phi)
    with pytest.raises(ValueError):
        make_zero_bridge_likelihoods(np.ones((3, 3), dtype=np.float64))


# ---------------------------------------------------------------------------
# Oracle 2: Safeguard M8-S4 `apply_vocabulary_dropout_eval`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("initial_has_unk", [True, False])
def test_oracle2_vocabulary_dropout_re_tokenization_and_re_centering(initial_has_unk: bool) -> None:
    """Oracle 2a: Dropping isoform 2 on a 2x2 complete gene updates tok', feat', unk_isoform_counts, and (2,) true_unk_shares."""
    rec, tok, feat = _build_complete_2x2_gene_fixture(has_unk=initial_has_unk)
    assert len(rec.isoform_ids) == 4
    assert tok.active_pairs == ((0, 1),)
    assert tok.design_rank == 4

    dropped_idx = 2
    rec_p, tok_p, feat_p, true_unk_shares = apply_vocabulary_dropout_eval(
        rec,
        tok,
        feat,
        dropped_isoform_idx=dropped_idx,
    )

    # Record structural and count invariants
    expected_iso_ids = tuple(rec.isoform_ids[i] for i in (0, 1, 3))
    assert rec_p.isoform_ids == expected_iso_ids
    assert rec_p.has_unk is True
    assert rec_p.token_names == (*expected_iso_ids, "UNK")
    assert rec_p.u_transcript_ids == (*rec.u_transcript_ids, rec.isoform_ids[dropped_idx])
    assert rec_p.token_counts.shape == (9, 4)

    # Total sample counts preserved to < 1e-12
    assert np.max(np.abs(rec_p.token_counts.sum(axis=1) - rec.token_counts.sum(axis=1))) < 1e-12

    # Artifact UNK counts bit-identical; Isoform UNK counts increased by exact dropped column
    assert np.array_equal(rec_p.unk_artifact_counts, rec.unk_artifact_counts)
    expected_unk_iso = rec.unk_isoform_counts + rec.token_counts[:, dropped_idx]
    assert np.max(np.abs(rec_p.unk_isoform_counts - expected_unk_iso)) < 1e-12
    assert np.max(np.abs((rec_p.unk_artifact_counts + rec_p.unk_isoform_counts) - rec_p.token_counts[:, -1])) < 1e-12

    # Day-0 summary fields recomputed accurately
    assert np.max(np.abs(rec_p.day0_pooled_counts - rec_p.token_counts[0:3].sum(axis=0))) < 1e-12
    assert rec_p.day0_unk_artifact_count == pytest.approx(float(rec_p.unk_artifact_counts[0:3].sum()), abs=1e-12)
    assert rec_p.day0_unk_isoform_count == pytest.approx(float(rec_p.unk_isoform_counts[0:3].sum()), abs=1e-12)
    dropped_day0_pos = 1 if float(rec.token_counts[0:3, dropped_idx].sum()) > 0.0 else 0
    assert rec_p.day0_oov_observed_tx_count == rec.day0_oov_observed_tx_count + dropped_day0_pos

    # Re-tokenization rank & active_pairs invariants
    assert tok_p.isoform_ids == expected_iso_ids
    assert tok_p.active_pairs == ()
    assert tok_p.p_tilde.shape == (3, 0)
    assert 1 + len(tok_p.active_site_indices) + len(tok_p.active_pairs) == tok_p.design_rank == 3
    assert tok_p.design_rank <= 3
    assert tok_p.representation_mode == "site_level"

    # Feature re-centering and Day-0 gene_context recomputation
    assert feat_p.tier0a_raw.shape == (3, 14)
    assert feat_p.tier0a_centered.shape == (3, 14)
    assert feat_p.tier0b_iso_raw.shape == (3, D_ISO0B)
    assert feat_p.tier0b_iso_centered.shape == (3, D_ISO0B)
    assert np.max(np.abs(feat_p.tier0a_centered.mean(axis=0))) < 1e-15
    assert np.max(np.abs(feat_p.tier0b_iso_centered.mean(axis=0))) < 1e-15
    assert feat_p.gene_context[1] == pytest.approx(math.log(3.0), rel=0.0, abs=1e-15)
    assert np.max(np.abs(feat_p.gene_context - compute_day0_gene_context(rec_p))) < 1e-15
    assert len(feat_p.site_windows) == len(tok_p.sites)

    # Exact (2,) true_unk_shares for pooled Day-3 [3:6] and Day-5 [6:9]
    assert true_unk_shares.shape == (2,)
    assert true_unk_shares.dtype == np.float64
    expected_d3 = float(rec_p.token_counts[3:6, -1].sum() / rec_p.token_counts[3:6, :].sum())
    expected_d5 = float(rec_p.token_counts[6:9, -1].sum() / rec_p.token_counts[6:9, :].sum())
    assert abs(true_unk_shares[0] - expected_d3) < 1e-15
    assert abs(true_unk_shares[1] - expected_d5) < 1e-15


def test_oracle2_vocabulary_dropout_error_paths() -> None:
    """Oracle 2b: ValueError on confirmation split, K_g < 2, out-of-range idx, or bool idx."""
    rec_conf, tok_conf, feat_conf = _build_complete_2x2_gene_fixture(
        gene_id="ENSG_CONF_TEST",
        chrom="chr8",
        split="confirmation",
        is_encoder_train_excluded=True,
        targets_masked=True,
    )
    with pytest.raises(ValueError):
        apply_vocabulary_dropout_eval(rec_conf, tok_conf, feat_conf, dropped_isoform_idx=0)

    rec, tok, feat = _build_complete_2x2_gene_fixture()
    for bad_idx in (-1, 4, True, False):
        with pytest.raises(ValueError):
            apply_vocabulary_dropout_eval(rec, tok, feat, dropped_isoform_idx=bad_idx)  # type: ignore[arg-type]

    # Construct K_g == 1 development gene (1 known isoform + UNK)
    rec_k1 = GeneCohortRecord(
        gene_id="ENSG_K1",
        chrom="chr1",
        strand="+",
        split="development",
        m2_split="none",
        is_encoder_train_excluded=False,
        isoform_ids=(rec.isoform_ids[0],),
        has_unk=True,
        token_names=(rec.isoform_ids[0], "UNK"),
        u_transcript_ids=rec.u_transcript_ids,
        token_counts=rec.token_counts[:, [0, -1]],
        unk_artifact_counts=rec.unk_artifact_counts,
        unk_isoform_counts=rec.unk_isoform_counts,
        day0_pooled_counts=rec.token_counts[0:3, [0, -1]].sum(axis=0),
        day0_unk_artifact_count=rec.day0_unk_artifact_count,
        day0_unk_isoform_count=rec.day0_unk_isoform_count,
        day0_oov_observed_tx_count=rec.day0_oov_observed_tx_count,
        targets_masked=False,
    )
    tok_k1 = GeneTokenization(
        gene_id="ENSG_K1",
        chrom="chr1",
        strand="+",
        isoform_ids=(rec.isoform_ids[0],),
        sites=(),
        active_site_indices=(),
        b_binary=np.zeros((1, 0), dtype=np.int64),
        b_tilde=np.zeros((1, 0), dtype=np.float64),
        b_tilde_active=np.zeros((1, 0), dtype=np.float64),
        active_pairs=(),
        p_tilde=np.zeros((1, 0), dtype=np.float64),
        design_rank=1,
        representation_mode="isoform_level",
        nonbinary_events=(),
        intervening_exonic_nt=None,
    )
    feat_k1 = GeneFeatureBundle(
        gene_id="ENSG_K1",
        tier0a_raw=feat.tier0a_raw[:1],
        tier0a_centered=np.zeros((1, 14), dtype=np.float64),
        tier0b_iso_raw=feat.tier0b_iso_raw[:1],
        tier0b_iso_centered=np.zeros((1, D_ISO0B), dtype=np.float64),
        gene_context=compute_day0_gene_context(rec_k1),
        site_windows=(),
        site_motif_delta=np.zeros((0, 24), dtype=np.float64),
        site_motif_mean=np.zeros((0, 24), dtype=np.float64),
    )
    with pytest.raises(ValueError):
        apply_vocabulary_dropout_eval(rec_k1, tok_k1, feat_k1, dropped_isoform_idx=0)


# ---------------------------------------------------------------------------
# Oracle 3: Safeguard M8-S1 `SpanTruncationModel`
# ---------------------------------------------------------------------------


def test_oracle3_span_truncation_model_exact_readmodel_match_and_short_e_safety() -> None:
    """Oracle 3a: Exact match to ReadModel.span_likelihood when uncapped_end_gap_tail=False, and safe short-e / clamping."""
    rm = ReadModel(
        end_gap_decay=0.08,
        end_gap_max=80,
        truncation_mean=450.0,
        five_prime_fuzz=25,
        polya_min=20,
        polya_max=60,
        rc_fraction=0.5,
        sub_rate=0.01,
        ins_rate=0.005,
        del_rate=0.005,
    )
    lengths = np.array([1000, 20, 1500], dtype=np.int64)
    model = SpanTruncationModel(lengths, rm, uncapped_end_gap_tail=False)

    # Exact match to ReadModel.span_likelihood across valid spans on transcript 0 (L=1000)
    L0 = int(lengths[0])
    for gap in (0, 1, 10, 40, 80):
        e = L0 - gap
        for b in (0, 1, 10, 25, 26, 200, e - 1):
            got = model.value(0, b, e)
            want = rm.span_likelihood(b, e, L0)
            assert abs(got - want) < 1e-15, f"Mismatch at (b={b}, e={e}, L={L0}): got={got}, want={want}"

    # Gap > end_gap_max returns 0.0 when uncapped_end_gap_tail=False
    assert model.value(0, 100, L0 - 81) == 0.0

    # Short spans 1 <= e < five_prime_fuzz + 1 on short transcript 1 (L=20): finite > 0, never ValueError, sum_b t(b|e) == 1
    L1 = int(lengths[1])
    eta = rm.end_gap_decay
    denom = sum((1.0 - eta) ** g for g in range(rm.end_gap_max + 1))
    for e in (1, 5, 12, 20):
        gap = L1 - e
        q_val = ((1.0 - eta) ** gap) / denom
        vals = [model.value(1, b, e) for b in range(e)]
        assert all(math.isfinite(v) and v > 0.0 for v in vals)
        t_sum = sum(vals) / q_val
        assert abs(t_sum - 1.0) < 1e-14

    # Clamped / degenerate spans never raise ValueError
    assert model.value(0, -15, L0) == pytest.approx(model.value(0, 0, L0), rel=0.0, abs=1e-15)
    assert model.value(0, 100, L0 + 50) == pytest.approx(model.value(0, 100, L0), rel=0.0, abs=1e-15)
    assert model.value(0, 500, 500) == 0.0
    assert model.value(0, 600, 500) == 0.0
    assert model.value(0, -5, 0) == 0.0
    assert model.value(0, -10, -2) == 0.0

    # IndexError raised ONLY on out-of-range or bool transcript
    for bad_t in (-1, 3, True, False):
        with pytest.raises(IndexError):
            model.value(bad_t, 0, 10)  # type: ignore[arg-type]
        with pytest.raises(IndexError):
            model.has_support(bad_t)  # type: ignore[arg-type]


def test_oracle3_uncapped_end_gap_tail_and_gene_likelihoods_integration() -> None:
    """Oracle 3b: uncapped_end_gap_tail=True gives strictly positive tail and integrates cleanly with gene_likelihoods."""
    rm = ReadModel(
        end_gap_decay=0.05,
        end_gap_max=80,
        truncation_mean=500.0,
        five_prime_fuzz=25,
        polya_min=20,
        polya_max=60,
        rc_fraction=0.5,
        sub_rate=0.01,
        ins_rate=0.005,
        del_rate=0.005,
    )
    lengths = np.array([1000, 1000], dtype=np.int64)
    model_uncapped = SpanTruncationModel(
        lengths,
        rm,
        supported_mask=np.array([True, False], dtype=bool),
        uncapped_end_gap_tail=True,
    )

    assert model_uncapped.has_support(0) is True
    assert model_uncapped.has_support(1) is False
    assert model_uncapped.value(1, 0, 990) == 0.0

    # Alignment with gap = 150 > end_gap_max (80)
    b, e, L = 200, 850, 1000
    gap = L - e
    rho = 1.0 / rm.truncation_mean
    expected_t = rho * ((1.0 - rho) ** (e - b - 1))
    expected_q = max(rm.end_gap_decay * ((1.0 - rm.end_gap_decay) ** gap), 1e-300)
    got = model_uncapped.value(0, b, e)
    assert got > 0.0
    assert abs(got - expected_q * expected_t) < 1e-15

    # Integrate with read2iso.observation.gene_likelihoods (Protocol P1 fallback + zero_coverage == 0)
    reads = [
        KeptRead("r_long_gap", (Alignment(transcript=0, start=200, end=850, weight=1.0),)),
        KeptRead("r_short_e", (Alignment(transcript=0, start=2, end=10, weight=1.0),)),
        KeptRead(
            "r_needs_fallback",
            (
                Alignment(transcript=0, start=100, end=980, weight=1.0),
                Alignment(transcript=1, start=100, end=980, weight=0.6),
            ),
        ),
    ]
    res = gene_likelihoods(
        reads,
        gene_isoforms={"G1": [0, 1]},
        transcript_gene=["G1", "G1"],
        sample_id="s0",
        time=0.0,
        replicate=1,
        coverage=model_uncapped,  # type: ignore[arg-type]
        stage1_fallback=True,
    )
    assert res.leaks["G1"]["zero_coverage"] == 0
    assert res.leaks["G1"]["reads"] == 3
    assert res.fallback_reads["G1"] == 1
    assert res.records[0].a.shape == (3, 2)
    # Fallback row (row 2) must equal exact Stage-1 weights [1.0, 0.6]
    row2 = res.records[0].a.toarray()[2]
    assert np.allclose(row2, np.array([1.0, 0.6]), atol=1e-15, rtol=0.0)


def test_oracle3_span_truncation_model_fit_ignores_withheld_reads() -> None:
    """Oracle 3c: SpanTruncationModel.fit recovers (end_gap_decay, truncation_mean) and ignores withheld=True reads."""
    rng = np.random.default_rng(2026)
    true_eta = 0.05
    true_trunc_mean = 400.0
    true_rho = 1.0 / true_trunc_mean
    L = 2000
    lengths = np.array([L], dtype=np.int64)

    train_reads: list[KeptRead] = []
    withheld_corrupt: list[KeptRead] = []
    idx = 0
    while len(train_reads) < 1500 or len(withheld_corrupt) < 150:
        name = f"read_{idx}"
        idx += 1
        if is_withheld(name):
            if len(withheld_corrupt) < 150:
                # Extreme corrupt span on withheld read
                withheld_corrupt.append(KeptRead(name, (Alignment(transcript=0, start=0, end=50, weight=1.0),)))
        else:
            if len(train_reads) < 1500:
                gap = int(rng.geometric(true_eta) - 1)
                e = max(50, L - min(gap, L - 50))
                trunc = int(rng.geometric(true_rho))
                b = max(0, e - trunc)
                train_reads.append(KeptRead(name, (Alignment(transcript=0, start=b, end=e, weight=1.0),)))

    fit_clean = SpanTruncationModel.fit(train_reads, lengths)
    fit_with_withheld = SpanTruncationModel.fit([*train_reads, *withheld_corrupt], lengths)

    # Exact invariance to withheld reads
    assert fit_clean.end_gap_decay == pytest.approx(fit_with_withheld.end_gap_decay, rel=0.0, abs=1e-15)
    assert fit_clean.truncation_mean == pytest.approx(fit_with_withheld.truncation_mean, rel=0.0, abs=1e-15)
    assert fit_clean.uncapped_end_gap_tail is True
    assert fit_clean.has_support(0) is True

    # Reasonable accuracy against generative parameters
    assert abs(fit_clean.end_gap_decay - true_eta) / true_eta < 0.25
    assert abs(fit_clean.truncation_mean - true_trunc_mean) / true_trunc_mean < 0.25


# ---------------------------------------------------------------------------
# Safeguard M8-S3: permute_features_stratified, run_m08_layer_a_cv, GateG2/G4, & Testbed A family
# ---------------------------------------------------------------------------


def test_permute_features_stratified_invariants() -> None:
    """Verify permute_features_stratified preserves keys/shapes/centering, does not mutate inputs, and is seed-deterministic."""
    records: list[GeneCohortRecord] = []
    toks: dict[str, GeneTokenization] = {}
    feats: dict[str, GeneFeatureBundle] = {}
    for i in range(8):
        rec, tok, feat = _build_k2_site_gene_fixture(
            f"ENSG_PERM_{i:02d}",
            f"chr{(i % 4) + 1}",
            signal_sign=1.0 if i % 2 == 0 else -1.0,
            seed=200 + i,
        )
        records.append(rec)
        toks[rec.gene_id] = tok
        feats[rec.gene_id] = feat

    orig_t0a = {gid: f.tier0a_centered.copy() for gid, f in feats.items()}
    perm1 = permute_features_stratified(records, toks, feats, seed=1234)
    perm2 = permute_features_stratified(records, toks, feats, seed=1234)
    perm3 = permute_features_stratified(records, toks, feats, seed=5678)

    assert set(perm1.keys()) == set(feats.keys())
    for gid, f_orig in feats.items():
        # Input not mutated
        assert np.array_equal(f_orig.tier0a_centered, orig_t0a[gid])
        # Deterministic for identical seed
        assert np.array_equal(perm1[gid].tier0a_centered, perm2[gid].tier0a_centered)
        assert np.array_equal(perm1[gid].tier0b_iso_centered, perm2[gid].tier0b_iso_centered)
        # Shapes and zero-mean centering preserved
        assert perm1[gid].tier0a_centered.shape == f_orig.tier0a_centered.shape
        assert perm1[gid].tier0b_iso_centered.shape == f_orig.tier0b_iso_centered.shape
        assert len(perm1[gid].site_windows) == len(f_orig.site_windows)
        assert np.max(np.abs(perm1[gid].tier0a_centered.mean(axis=0))) < 1e-12

    # Different seeds produce at least one difference across 8 genes
    any_diff = any(not np.array_equal(perm1[gid].tier0a_centered, perm3[gid].tier0a_centered) for gid in feats)
    assert any_diff is True


def test_m8_s3_run_m08_layer_a_cv_mini_cohort_pca_guard_and_gate_identities(tmp_path: Path) -> None:
    """Safeguard M8-S3: Full mini-cohort CV verifies 9 models, CORRUPT confirmation PCA guard, GateG2/G4 formulas, GateG3, and unmasked error."""
    records: list[GeneCohortRecord] = []
    toks: dict[str, GeneTokenization] = {}
    feats: dict[str, GeneFeatureBundle] = {}

    dev_chroms = ("chr1", "chr2", "chr3", "chr4", "chr5")
    # 25 development genes (5 per chromosome) with planted feature-driven shifts
    for i in range(25):
        chrom = dev_chroms[i % len(dev_chroms)]
        gid = f"ENSG_DEV_{i:03d}"
        rec, tok, feat = _build_k2_site_gene_fixture(
            gid,
            chrom,
            signal_sign=1.0 if i % 2 == 0 else -1.0,
            has_unk=True,
            split="development",
            seed=1000 + i,
        )
        records.append(rec)
        toks[gid] = tok
        feats[gid] = feat

    # Add HNRNPD (development, encoder-train-excluded)
    rec_hnr, tok_hnr, feat_hnr = _build_complete_2x2_gene_fixture(
        gene_id=HNRNPD_GENE_ID,
        chrom="chr4",
        split="development",
        m2_split="tuning",
        is_encoder_train_excluded=True,
        has_unk=True,
        targets_masked=False,
        seed=1500,
    )
    records.append(rec_hnr)
    toks[rec_hnr.gene_id] = tok_hnr
    feats[rec_hnr.gene_id] = feat_hnr

    # Add 3 NaN-masked confirmation genes: chr8, chr9, and off-chr8,9,18 m2_split="reporting" on chr1!
    conf_specs = [
        ("ENSG_CONF_CHR8", "chr8", "none", 2001),
        ("ENSG_CONF_CHR9", "chr9", "none", 2002),
        ("ENSG_CONF_REP_CHR1", "chr1", "reporting", 2003),
    ]
    for gid, chrom, m2s, sd in conf_specs:
        rec_c, tok_c, feat_c = _build_k2_site_gene_fixture(
            gid,
            chrom,
            signal_sign=1.0,
            has_unk=True,
            split="confirmation",
            m2_split=m2s,
            is_encoder_train_excluded=True,
            targets_masked=True,
            seed=sd,
        )
        records.append(rec_c)
        toks[gid] = tok_c
        feats[gid] = feat_c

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

    # Write temporary counts.csv & tx2gene.tsv with curved Day 0->3->5 expression for dev genes
    # and literal "CORRUPT" strings in Day-3/Day-5 cells for all 3 confirmation genes + HNRNPD!
    counts_csv = tmp_path / "counts.csv"
    tx2gene_tsv = tmp_path / "tx2gene.tsv"
    rng = np.random.default_rng(777)

    with counts_csv.open("w", newline="") as cf, tx2gene_tsv.open("w", newline="") as tf:
        c_writer = csv.writer(cf)
        c_writer.writerow(["transcript_id", *SAMPLE_COLUMNS_GSE245324])
        tf.write("transcript_id\tgene_id\n")
        for idx, rec in enumerate(records_sorted):
            tx_id = rec.isoform_ids[0]
            tf.write(f"{tx_id}\t{rec.gene_id}\n")
            if rec.split == "confirmation" or rec.is_encoder_train_excluded:
                # Day-0 numeric, Day-3/5 literally "CORRUPT" to prove 325-gene + case-study PCA guard immunity
                c_writer.writerow([tx_id, "100", "105", "95", "CORRUPT", "CORRUPT", "CORRUPT", "CORRUPT", "CORRUPT", "CORRUPT"])
            else:
                # Early-rising vs late-rising expression genes create a clean curved 2D cell-state trajectory
                if idx % 2 == 0:
                    means = [50.0, 50.0, 50.0, 220.0, 220.0, 220.0, 230.0, 230.0, 230.0]
                else:
                    means = [60.0, 60.0, 60.0, 75.0, 75.0, 75.0, 260.0, 260.0, 260.0]
                vals = [f"{max(1.0, m + rng.normal(0.0, 4.0)):.2f}" for m in means]
                c_writer.writerow([tx_id, *vals])

    model_cfg = SeqCoordODEConfig(max_epochs=25, patience=10, batch_genes=32, seed=42)
    baseline_cfg = BaselineFitConfig(max_epochs=30, patience=10, n_bootstrap=100, seed=42)

    report = run_m08_layer_a_cv(
        cohort,
        toks,
        feats,
        counts_csv_path=counts_csv,
        tx2gene_path=tx2gene_tsv,
        model_cfg=model_cfg,
        baseline_cfg=baseline_cfg,
    )
    assert isinstance(report, M08LayerACVReport)

    # All 9 required model keys
    expected_models = {
        "B0",
        "B1",
        "B2_tier0a",
        "B2",
        "A1_no_features",
        "A2_shuffled",
        "SeqCoordODE_tier0a",
        "SeqCoordODE_instantaneous",
        "SeqCoordODE_full",
    }
    assert set(report.metrics_by_model.keys()) == expected_models
    for m_name in expected_models:
        assert set(report.metrics_by_model[m_name].keys()) == {"day3", "day5", "combined"}
        for h_key in ("day3", "day5", "combined"):
            assert isinstance(report.metrics_by_model[m_name][h_key], HorizonMetrics)

    # Exact GateG2Result boolean identities (`Safeguard M8-S3`)
    g2 = report.gate_g2
    assert isinstance(g2, GateG2Result)
    assert g2.beats_b1 == (g2.full_vs_b1_combined.passes_strictly_positive_ll and g2.full_vs_b1_day5.passes_strictly_positive_ll)
    assert g2.beats_a2_shuffled == g2.full_vs_a2_combined.passes_strictly_positive_ll
    assert g2.matches_or_beats_b2_gap == (
        report.metrics_by_model["SeqCoordODE_full"]["combined"].gap_closed >= report.metrics_by_model["B2"]["combined"].gap_closed
    )
    assert g2.passed == (g2.beats_b1 and g2.matches_or_beats_b2_gap and g2.beats_a2_shuffled)

    # Exact GateG4Result sign & boolean identities (`Safeguard M8-S3`)
    g4 = report.gate_g4
    assert isinstance(g4, GateG4Result)
    assert g4.delta_unk_mae == pytest.approx(g4.model_unk_mae_all - g4.day0_unk_mae_all, abs=1e-12)
    assert g4.unk_mae_beats_day0 == ((g4.delta_unk_mae < 0.0) and (g4.delta_unk_mae_ci95[1] < 0.0))
    assert g4.s3_delta_mae == pytest.approx(g4.s3_model_unk_mae - g4.s3_persistence_unk_mae, abs=1e-12)
    assert g4.s3_hidden_recovery_beats_persistence == ((g4.s3_delta_mae < 0.0) and (g4.s3_delta_mae_ci95[1] < 0.0))
    assert g4.passed == (g4.unk_mae_beats_day0 and g4.s3_hidden_recovery_beats_persistence)
    assert g4.s3_n_eval_genes > 0
    assert set(g4.unk_decomposition_by_horizon.keys()) >= {"day3", "day5", "combined"}

    # Gate G3 numerical & symmetry audit passed
    assert report.gate_g3.passed is True
    assert report.dm_concentration > 0.0
    assert len(report.cellstate_fold_summaries) == 5
    assert len(report.fold_summaries) == 5

    # Unmasked confirmation cohort must raise ValueError immediately
    unmasked_cohort = dataclasses.replace(cohort, confirmation_targets_masked=False)
    with pytest.raises(ValueError):
        run_m08_layer_a_cv(
            unmasked_cohort,
            toks,
            feats,
            counts_csv_path=counts_csv,
            tx2gene_path=tx2gene_tsv,
            model_cfg=model_cfg,
            baseline_cfg=baseline_cfg,
        )

    # Single finite Day-3 value on a confirmation gene must also raise ValueError
    tampered_genes = list(records_sorted)
    for idx, g in enumerate(tampered_genes):
        if g.split == "confirmation":
            bad_counts = g.token_counts.copy()
            bad_counts[3, 0] = 5.0
            tampered_genes[idx] = dataclasses.replace(g, token_counts=bad_counts)
            break
    tampered_cohort = dataclasses.replace(cohort, genes=tuple(tampered_genes))
    with pytest.raises(ValueError):
        run_m08_layer_a_cv(
            tampered_cohort,
            toks,
            feats,
            counts_csv_path=counts_csv,
            tx2gene_path=tx2gene_tsv,
            model_cfg=model_cfg,
            baseline_cfg=baseline_cfg,
        )


def _extract_testbed_gene_lengths_and_gap(gene_entry: dict[str, object]) -> tuple[list[int], int | None]:
    """Extract 4-isoform lengths and intervening_exonic_nt from a `build_testbed_a_gene_family` dict."""
    lengths: list[int] | None = None
    if "isoforms" in gene_entry and isinstance(gene_entry["isoforms"], (list, tuple)):
        isos = gene_entry["isoforms"]
        if len(isos) == 4 and all(isinstance(iso, Isoform) for iso in isos):
            lengths = [len(iso.sequence) for iso in isos]
    if lengths is None and "structures" in gene_entry and isinstance(gene_entry["structures"], (list, tuple)):
        structs = gene_entry["structures"]
        if len(structs) == 4 and all(isinstance(s, TranscriptStructure) for s in structs):
            lengths = [s.spliced_length for s in structs]
    if lengths is None and "lengths" in gene_entry:
        arr = np.asarray(gene_entry["lengths"], dtype=np.int64)
        lengths = [int(x) for x in arr.tolist()]

    gap: int | None = None
    if "intervening_exonic_nt" in gene_entry and gene_entry["intervening_exonic_nt"] is not None:
        gap = int(gene_entry["intervening_exonic_nt"])  # type: ignore[arg-type]
    elif "tokenization" in gene_entry and isinstance(gene_entry["tokenization"], GeneTokenization):
        gap = gene_entry["tokenization"].intervening_exonic_nt

    assert lengths is not None, f"Could not find 4 isoform lengths in keys={sorted(gene_entry.keys())}"
    return lengths, gap


@pytest.mark.parametrize("intervening_nt", [563, 1518])
@pytest.mark.parametrize("grammar_mode", ["planted_motif", "no_signal_control", "misspecified_higher_order"])
def test_build_testbed_a_gene_family_endpoint_matched_and_gap_invariant(
    intervening_nt: int,
    grammar_mode: str,
) -> None:
    """Verify build_testbed_a_gene_family produces endpoint-matched 4-isoform genes with l00*l11 == l10*l01 across all 3 grammar modes."""
    family = build_testbed_a_gene_family(
        4,
        intervening_exonic_nt=intervening_nt,  # type: ignore[arg-type]
        grammar_mode=grammar_mode,  # type: ignore[arg-type]
        seed=19,
    )
    assert isinstance(family, list)
    assert len(family) == 4

    for entry in family:
        assert isinstance(entry, dict)
        lengths, gap = _extract_testbed_gene_lengths_and_gap(entry)
        assert len(lengths) == 4
        assert all(length > 0 for length in lengths)
        # Zero capture-bias product invariant: l_00 * l_11 == l_10 * l_01
        assert lengths[0] * lengths[3] == lengths[1] * lengths[2]
        assert gap == intervening_nt
        if "tokenization" in entry and isinstance(entry["tokenization"], GeneTokenization):
            tok = entry["tokenization"]
            assert tok.design_rank == 4
            assert tok.active_pairs == ((0, 1),)
            assert tok.b_binary.tolist() == [[0, 0], [1, 0], [0, 1], [1, 1]]


def test_build_testbed_a_gene_family_error_paths() -> None:
    """Verify build_testbed_a_gene_family rejects invalid n_genes, grammar_mode, and intervening_exonic_nt."""
    with pytest.raises(ValueError):
        build_testbed_a_gene_family(0)
    with pytest.raises(ValueError):
        build_testbed_a_gene_family(2, grammar_mode="invalid_mode")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_testbed_a_gene_family(2, intervening_exonic_nt=999)  # type: ignore[arg-type]
