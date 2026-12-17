"""Blind unit and invariant tests for `read2iso.stage4.synthesis_decay` (`M16-T3`).

Authored strictly from `docs/milestones/M16-stage4a-kinetics.md` and
`src/read2iso/stage4/synthesis_decay.pyi` without reading any `src/*.py` bodies.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from read2iso.stage4.kinetics_data import (
    CHRONOS_PENTA_SEQ_LEN,
    CHRONOS_TRIA_SEQ_LEN,
    GSE268768_PROVENANCE_LABEL,
    NANONASC_CONDITION_NAMES,
    NANONASC_PULSE_HOURS,
    ChronosDataset,
    NanoNascDataset,
    NanoNascIsoformPairRecord,
    NanoNascTranscriptRecord,
    extract_kmer_motif_features,
)
from read2iso.stage4.synthesis_decay import (
    ChronosCnnConfig,
    ChronosEvalSummary,
    ChronosPositionalCNN,
    Eq3AnalyticalParams,
    KineticEvalSummary,
    NmdExosomeConfig,
    NmdExosomeDecayHead,
    PlausiblePathAuditReport,
    ResidualKineticConfig,
    ResidualKineticMLP,
    Stage4KineticModel,
    audit_plausible_intermediate_paths,
    encode_utr_one_hot_positional,
    eq3_trajectory,
    fit_eval_chronos_utr_models,
    fit_eval_nanonasc_kinetics,
    fit_predict_nmd_exosome_direction,
    invert_4su_ntr_steady_state,
)

# ---------------------------------------------------------------------------
# Eq. 3 closed-form trajectory
# ---------------------------------------------------------------------------


def test_eq3_trajectory_exact_closed_form_and_monotonicity() -> None:
    params = Eq3AnalyticalParams(u0=2.0, synth_rate=6.0, decay_rate=0.5)
    u_inf = params.synth_rate / params.decay_rate  # 12.0
    t_half = math.log(2.0) / params.decay_rate
    times = np.array([0.0, 0.5, t_half, 5.0, 200.0], dtype=np.float64)

    traj = eq3_trajectory(params.u0, params.synth_rate, params.decay_rate, times)
    expected = u_inf + (params.u0 - u_inf) * np.exp(-params.decay_rate * times)

    np.testing.assert_allclose(traj, expected, rtol=1e-12, atol=1e-12)
    # Boundary and midpoint checks
    assert math.isclose(float(traj[0]), params.u0, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(traj[2]), 0.5 * (params.u0 + u_inf), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(float(traj[-1]), u_inf, rel_tol=1e-12, abs_tol=1e-12)
    # Growth regime (u0 < u_inf): strictly increasing and bounded in [u0, u_inf]
    assert np.all(np.diff(traj) > 0.0)
    assert float(traj.min()) >= params.u0 - 1e-12
    assert float(traj.max()) <= u_inf + 1e-12

    # Decay regime (u0 > u_inf): strictly decreasing and bounded in [u_inf, u0]
    decay_traj = eq3_trajectory(20.0, 2.0, 0.5, times)  # u_inf = 4.0
    assert np.all(np.diff(decay_traj) < 0.0)
    assert math.isclose(float(decay_traj[0]), 20.0, rel_tol=1e-12)
    assert math.isclose(float(decay_traj[-1]), 4.0, rel_tol=1e-12)
    assert math.isclose(float(decay_traj[2]), 0.5 * (20.0 + 4.0), rel_tol=1e-12)

    # Equilibrium regime (u0 == u_inf): identically constant
    eq_traj = eq3_trajectory(5.0, 2.5, 0.5, times)
    np.testing.assert_allclose(eq_traj, np.full_like(times, 5.0), rtol=1e-12, atol=1e-12)

    # Batch vector inputs
    u0_vec = np.array([1.0, 10.0, 4.0], dtype=np.float64)
    synth_vec = np.array([5.0, 2.0, 2.0], dtype=np.float64)
    decay_vec = np.array([0.5, 1.0, 0.5], dtype=np.float64)
    batch = eq3_trajectory(u0_vec, synth_vec, decay_vec, times)
    assert batch.shape == (3, len(times))
    u_inf_vec = synth_vec / decay_vec
    expected_batch = u_inf_vec[:, None] + (u0_vec - u_inf_vec)[:, None] * np.exp(-decay_vec[:, None] * times[None, :])
    np.testing.assert_allclose(batch, expected_batch, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("u0", "synth", "decay", "times"),
    [
        (1.0, 2.0, 0.0, [0.0, 1.0]),
        (1.0, 2.0, -0.2, [0.0, 1.0]),
        (-0.5, 2.0, 0.5, [0.0, 1.0]),
        (1.0, 2.0, 0.5, [-0.1, 1.0]),
        (np.array([1.0, -1.0]), np.array([2.0, 2.0]), np.array([0.5, 0.5]), [0.0, 1.0]),
        (np.array([1.0, 1.0]), np.array([2.0, 2.0]), np.array([0.5, 0.0]), [0.0, 1.0]),
    ],
)
def test_eq3_trajectory_rejects_invalid_domain_inputs(
    u0: np.ndarray | float,
    synth: np.ndarray | float,
    decay: np.ndarray | float,
    times: list[float],
) -> None:
    with pytest.raises(ValueError):
        eq3_trajectory(u0, synth, decay, times)


# ---------------------------------------------------------------------------
# 4sU steady-state NTR inversion
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pulse_hours", [0.25, 0.5, 1.0, 2.0, 3.0])
def test_invert_4su_ntr_steady_state_exact_roundtrip(pulse_hours: float) -> None:
    delta_true = np.array([0.05, 0.25, 0.70, 1.50], dtype=np.float64)
    u_inf = np.array([10.0, 50.0, 120.0, 400.0], dtype=np.float64)
    ntr = 1.0 - np.exp(-delta_true * pulse_hours)

    delta_hat, synth_hat = invert_4su_ntr_steady_state(ntr, u_inf, pulse_hours)
    np.testing.assert_allclose(delta_hat, delta_true, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(synth_hat, delta_true * u_inf, rtol=1e-9, atol=1e-12)

    # Scalar round-trip
    d_scalar, s_scalar = invert_4su_ntr_steady_state(float(ntr[1]), float(u_inf[1]), pulse_hours)
    np.testing.assert_allclose(d_scalar, delta_true[1], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(s_scalar, delta_true[1] * u_inf[1], rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize(
    ("ntr", "total", "pulse_hours"),
    [
        (0.3, 10.0, 0.0),
        (0.3, 10.0, -2.0),
        (-0.2, 10.0, 1.0),
        (1.2, 10.0, 1.0),
        (np.array([0.3, -0.5]), np.array([10.0, 10.0]), 1.0),
        (np.array([0.3, 1.5]), np.array([10.0, 10.0]), 1.0),
    ],
)
def test_invert_4su_ntr_steady_state_rejects_invalid_inputs(
    ntr: np.ndarray | float,
    total: np.ndarray | float,
    pulse_hours: float,
) -> None:
    with pytest.raises(ValueError):
        invert_4su_ntr_steady_state(ntr, total, pulse_hours)


# ---------------------------------------------------------------------------
# Plausible intermediate-path audit
# ---------------------------------------------------------------------------


def test_audit_plausible_intermediate_paths_passes_all_regimes() -> None:
    # Growth (u0 < u_inf), decay (u0 > u_inf), equilibrium (u0 == u_inf), zero-start growth
    u0 = np.array([1.0, 25.0, 6.0, 0.0], dtype=np.float64)
    synth = np.array([12.0, 2.0, 3.0, 4.0], dtype=np.float64)
    decay = np.array([0.6, 0.5, 0.5, 0.8], dtype=np.float64)
    times = np.linspace(0.0, 24.0, 49, dtype=np.float64)

    report = audit_plausible_intermediate_paths(u0, synth, decay, times, tol=1e-9)
    assert isinstance(report, PlausiblePathAuditReport)
    assert report.n_trajectories == 4
    assert report.n_timepoints == 49
    assert report.violation_count == 0
    assert report.max_bound_violation <= 1e-9
    assert report.min_predicted_abundance >= 0.0
    assert report.passed is True


# ---------------------------------------------------------------------------
# encode_utr_one_hot_positional
# ---------------------------------------------------------------------------


def test_encode_utr_one_hot_positional_contract() -> None:
    dna = "ACGTACGT"
    rna = "ACGUacgu"
    enc_dna = encode_utr_one_hot_positional([dna], seq_len=8, align_right=False)
    enc_rna = encode_utr_one_hot_positional([rna], seq_len=8, align_right=False)

    assert enc_dna.shape == (1, 5, 8)
    assert enc_dna.dtype == np.float32
    np.testing.assert_allclose(enc_rna, enc_dna, rtol=0.0, atol=1e-7)

    # One-hot base channels sum to 1 on valid bases and use 4 orthogonal basis vectors for A/C/G/T.
    base_sums = enc_dna[0, :4, :].sum(axis=0)
    np.testing.assert_allclose(base_sums, np.ones(8, dtype=np.float32), atol=1e-6)
    basis_matrix = enc_dna[0, :4, :4]
    np.testing.assert_allclose(basis_matrix.T @ basis_matrix, np.eye(4, dtype=np.float32), atol=1e-6)

    # Positional ramp channel in [0, 1], monotonically non-decreasing from 0 to 1.
    pos_ramp = enc_dna[0, 4, :]
    assert float(pos_ramp.min()) >= -1e-6
    assert float(pos_ramp.max()) <= 1.0 + 1e-6
    assert math.isclose(float(pos_ramp[0]), 0.0, abs_tol=1e-6)
    assert math.isclose(float(pos_ramp[-1]), 1.0, abs_tol=1e-6)
    assert np.all(np.diff(pos_ramp) >= -1e-7)

    # align_right=False vs align_right=True for short sequence padding
    left = encode_utr_one_hot_positional(["ACGT"], seq_len=10, align_right=False)
    right = encode_utr_one_hot_positional(["ACGT"], seq_len=10, align_right=True)
    assert left.shape == (1, 5, 10)
    assert right.shape == (1, 5, 10)
    np.testing.assert_allclose(left[0, :4, :4].sum(axis=0), np.ones(4, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(left[0, :4, 4:].sum(axis=0), np.zeros(6, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(right[0, :4, :6].sum(axis=0), np.zeros(6, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(right[0, :4, 6:].sum(axis=0), np.ones(4, dtype=np.float32), atol=1e-6)
    np.testing.assert_allclose(left[0, :4, :4], right[0, :4, 6:], atol=1e-6)

    # Unknown base 'N' encodes to zero vector in base channels.
    enc_n = encode_utr_one_hot_positional(["ANCT"], seq_len=4, align_right=False)
    np.testing.assert_allclose(enc_n[0, :4, 1], np.zeros(4, dtype=np.float32), atol=1e-6)
    assert math.isclose(float(enc_n[0, :4, 0].sum()), 1.0, abs_tol=1e-6)

    # Truncation: align_right=False keeps 5' prefix; align_right=True keeps 3' suffix.
    trunc_left = encode_utr_one_hot_positional(["AAAACCCC"], seq_len=4, align_right=False)
    trunc_right = encode_utr_one_hot_positional(["AAAACCCC"], seq_len=4, align_right=True)
    ref_a = encode_utr_one_hot_positional(["AAAA"], seq_len=4, align_right=False)
    ref_c = encode_utr_one_hot_positional(["CCCC"], seq_len=4, align_right=False)
    np.testing.assert_allclose(trunc_left[0, :4, :], ref_a[0, :4, :], atol=1e-6)
    np.testing.assert_allclose(trunc_right[0, :4, :], ref_c[0, :4, :], atol=1e-6)


# ---------------------------------------------------------------------------
# Neural building blocks: ChronosPositionalCNN & ResidualKineticMLP
# ---------------------------------------------------------------------------


def test_chronos_positional_cnn_and_residual_kinetic_mlp_shapes_and_grads() -> None:
    torch.manual_seed(0)
    cnn = ChronosPositionalCNN(
        seq_len=50,
        kmer_dim=92,
        out_dim=2,
        channels=8,
        kernel_sizes=(5, 7, 9),
        hidden_dim=16,
        dropout=0.1,
    )
    x_seq_oh = torch.randn(4, 5, 50)
    x_kmer = torch.randn(4, 92)
    feats = cnn.forward_features(x_seq_oh, x_kmer)
    out = cnn(x_seq_oh, x_kmer)

    assert feats.shape == (4, 16)
    assert out.shape == (4, 2)
    assert torch.isfinite(feats).all()
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in cnn.parameters())

    mlp = ResidualKineticMLP(in_dim=48, hidden_dim=24, out_dim=2, depth=2, dropout=0.1)
    x = torch.randn(6, 48)
    mlp_feats = mlp.forward_features(x)
    mlp_out = mlp(x)

    assert mlp_feats.shape == (6, 24)
    assert mlp_out.shape == (6, 2)
    assert torch.isfinite(mlp_feats).all()
    assert torch.isfinite(mlp_out).all()
    mlp_out.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in mlp.parameters())


# ---------------------------------------------------------------------------
# End-to-end synthetic Chronos + NanoNASC + Stage4KineticModel (fast CPU)
# ---------------------------------------------------------------------------


def _make_synthetic_chronos_and_nanonasc() -> tuple[ChronosDataset, NanoNascDataset]:
    rng = np.random.default_rng(123)
    bases = np.array(["A", "C", "G", "T"])

    # Synthetic ChronosDataset (32 Tria + 32 Penta)
    n_tria = 32
    tria_seqs = tuple("".join(rng.choice(bases, size=CHRONOS_TRIA_SEQ_LEN).tolist()) for _ in range(n_tria))
    tria_x_kmer = np.vstack([extract_kmer_motif_features(s) for s in tria_seqs])
    gc_tria = np.array([(s.count("G") + s.count("C")) / len(s) for s in tria_seqs], dtype=np.float64)
    tria_y_hepg2 = 0.05 + 0.4 * gc_tria + rng.normal(0.0, 0.02, size=n_tria)
    tria_y_mean = 0.06 + 0.35 * gc_tria + rng.normal(0.0, 0.02, size=n_tria)
    tria_is_val = np.zeros(n_tria, dtype=np.bool_)
    tria_is_val[-8:] = True
    dpcr_times = (0.0, 2.0, 4.0, 6.0, 12.0, 24.0)
    dpcr_counts = np.zeros((n_tria, len(dpcr_times)), dtype=np.float64)
    for i in range(n_tria):
        rate = max(0.02, float(tria_y_hepg2[i]))
        dpcr_counts[i] = 10.0 * np.exp(-rate * np.array(dpcr_times))

    n_penta = 32
    penta_seqs = tuple("".join(rng.choice(bases, size=CHRONOS_PENTA_SEQ_LEN).tolist()) for _ in range(n_penta))
    penta_x_kmer = np.vstack([extract_kmer_motif_features(s) for s in penta_seqs])
    gc_penta = np.array([(s.count("G") + s.count("C")) / len(s) for s in penta_seqs], dtype=np.float64)
    penta_y_mean = 0.2 + 0.5 * gc_penta + rng.normal(0.0, 0.02, size=n_penta)
    penta_y_hepg2 = np.clip(0.15 + 0.45 * gc_penta + rng.normal(0.0, 0.02, size=n_penta), 0.05, None)
    # Include a couple of zeros so nonzero_fraction < 1.0 and expressed subset is exercised
    penta_y_hepg2[0] = 0.0
    penta_y_hepg2[-1] = 0.0
    penta_is_val = np.zeros(n_penta, dtype=np.bool_)
    penta_is_val[-8:] = True

    chronos = ChronosDataset(
        tria_sequences=tria_seqs,
        tria_x_kmer=tria_x_kmer,
        tria_y_hepg2=tria_y_hepg2,
        tria_y_mean=tria_y_mean,
        tria_is_val=tria_is_val,
        tria_context_names=("A549", "HepG2_C3A", "RKO"),
        tria_dpcr_times_hours=dpcr_times,
        tria_dpcr_hepg2_counts=dpcr_counts,
        penta_sequences=penta_seqs,
        penta_x_kmer=penta_x_kmer,
        penta_y_hepg2=penta_y_hepg2,
        penta_y_mean=penta_y_mean,
        penta_is_val=penta_is_val,
    )

    # Synthetic NanoNascDataset (48 transcripts, all D037-clean, 16 on val_chrom)
    conds = tuple(NANONASC_CONDITION_NAMES)
    n_tx = 48
    n_cond = len(conds)
    utr3_seqs = ["".join(rng.choice(bases, size=CHRONOS_TRIA_SEQ_LEN).tolist()) for _ in range(n_tx)]
    x_seq = np.vstack([extract_kmer_motif_features(s) for s in utr3_seqs])
    base_delta = np.exp(rng.uniform(-2.0, -0.2, size=n_tx))
    base_total = np.exp(rng.uniform(3.0, 6.0, size=n_tx))

    delta = np.zeros((n_tx, n_cond), dtype=np.float64)
    synth = np.zeros((n_tx, n_cond), dtype=np.float64)
    ntr = np.zeros((n_tx, n_cond), dtype=np.float64)
    total = np.zeros((n_tx, n_cond), dtype=np.float64)
    new = np.zeros((n_tx, n_cond), dtype=np.float64)
    tpm = np.zeros((n_tx, n_cond), dtype=np.float64)
    for j, cond in enumerate(conds):
        tp = float(NANONASC_PULSE_HOURS[cond])
        delta[:, j] = base_delta * rng.uniform(0.9, 1.1, size=n_tx)
        total[:, j] = base_total * rng.uniform(0.9, 1.1, size=n_tx)
        ntr[:, j] = np.clip(1.0 - np.exp(-delta[:, j] * tp), 1e-4, 1.0 - 1e-4)
        new[:, j] = total[:, j] * ntr[:, j]
        tpm[:, j] = total[:, j] * 0.25
        synth[:, j] = delta[:, j] * total[:, j]

    is_val_chrom = np.array([i < 16 for i in range(n_tx)], dtype=np.bool_)
    is_ptc_nmd = np.array([i % 6 == 0 for i in range(n_tx)], dtype=np.bool_)
    actd_delta = np.where(np.arange(n_tx) < 36, base_delta * rng.uniform(0.85, 1.15, size=n_tx), np.nan)
    actd_r2 = np.where(np.arange(n_tx) < 36, 0.85, np.nan)

    records = tuple(
        NanoNascTranscriptRecord(
            transcript_id=f"ENST00000700{i:03d}",
            gene_id=f"ENSG00000700{i // 2:03d}",
            chrom=("chr1" if i % 3 == 0 else "chr2" if i % 3 == 1 else "chr3") if is_val_chrom[i] else "chr4",
            length=1200.0 + 40.0 * i,
            is_canonical=(i % 2 == 0),
            is_val_chrom=bool(is_val_chrom[i]),
            is_ptc_nmd=bool(is_ptc_nmd[i]),
            actd_delta=float(actd_delta[i]) if np.isfinite(actd_delta[i]) else None,
            actd_r2=float(actd_r2[i]) if np.isfinite(actd_r2[i]) else None,
            utr3_seq=utr3_seqs[i],
        )
        for i in range(n_tx)
    )

    pair_cond = conds[0]
    pairs = tuple(
        NanoNascIsoformPairRecord(
            gene_id=records[2 * k].gene_id,
            gene_name=f"SYNG{k}",
            chrom=records[2 * k].chrom,
            pair_kind="mRNA_RI" if k % 2 == 0 else "mRNA_mRNA",
            condition=pair_cond,
            transcript_id_1=records[2 * k].transcript_id,
            transcript_id_2=records[2 * k + 1].transcript_id,
            transcript_type_1="protein_coding",
            transcript_type_2="retained_intron" if k % 2 == 0 else "protein_coding",
            total_1=float(total[2 * k, 0]),
            total_2=float(total[2 * k + 1, 0]),
            ntr_1=float(ntr[2 * k, 0]),
            ntr_2=float(ntr[2 * k + 1, 0]),
            halflife_1=float(math.log(2.0) / delta[2 * k, 0]),
            halflife_2=float(math.log(2.0) / delta[2 * k + 1, 0]),
            ntr_diff=float(ntr[2 * k + 1, 0] - ntr[2 * k, 0]),
            pvalue=0.01,
            fdr=0.05,
        )
        for k in range(12)
    )

    nanonasc = NanoNascDataset(
        records=records,
        condition_names=conds,
        x_seq=x_seq,
        delta=delta,
        synth=synth,
        ntr=ntr,
        total=total,
        new=new,
        tpm=tpm,
        actd_delta=actd_delta,
        actd_r2=actd_r2,
        is_val_chrom=is_val_chrom,
        is_ptc_nmd=is_ptc_nmd,
        pairwise_contrasts=pairs,
        d037_excluded_count=10,
        gse268768_provenance=GSE268768_PROVENANCE_LABEL,
    )
    return chronos, nanonasc


def test_fit_eval_chronos_nanonasc_and_stage4_kinetic_model_end_to_end() -> None:
    chronos, nanonasc = _make_synthetic_chronos_and_nanonasc()

    tria_cfg = ChronosCnnConfig(
        seq_len=CHRONOS_TRIA_SEQ_LEN,
        kmer_dim=92,
        channels=8,
        kernel_sizes=(5, 7),
        hidden_dim=16,
        dropout=0.0,
        epochs=2,
        batch_size=16,
        lr=1e-2,
        weight_decay=1e-4,
        n_seeds=1,
        seed=42,
        prefer_mps=False,
    )
    penta_cfg = ChronosCnnConfig(
        seq_len=CHRONOS_PENTA_SEQ_LEN,
        kmer_dim=92,
        channels=8,
        kernel_sizes=(5, 7),
        hidden_dim=16,
        dropout=0.0,
        epochs=2,
        batch_size=16,
        lr=1e-2,
        weight_decay=1e-4,
        n_seeds=1,
        seed=42,
        prefer_mps=False,
    )
    kin_cfg = ResidualKineticConfig(
        hidden_dim=16,
        depth=1,
        dropout=0.0,
        epochs=2,
        batch_size=16,
        lr=1e-2,
        weight_decay=1e-4,
        n_seeds=1,
        seed=42,
    )

    chronos_summary, tria_models, kmer_mu, kmer_sd = fit_eval_chronos_utr_models(
        chronos,
        tria_cfg=tria_cfg,
        penta_cfg=penta_cfg,
    )
    assert isinstance(chronos_summary, ChronosEvalSummary)
    assert chronos_summary.tria_n_train == 24
    assert chronos_summary.tria_n_val == 8
    assert chronos_summary.penta_n_train == 24
    assert chronos_summary.penta_n_val == 8
    assert math.isfinite(chronos_summary.tria_val_spearman_hepg2)
    assert math.isfinite(chronos_summary.tria_val_spearman_mean47)
    assert math.isfinite(chronos_summary.penta_val_spearman_mean47)
    assert chronos_summary.tria_dpcr_monotonicity_audit.passed is True
    assert chronos_summary.tria_dpcr_monotonicity_audit.violation_count == 0
    assert len(tria_models) == 1
    assert isinstance(tria_models[0], ChronosPositionalCNN)
    assert kmer_mu.shape == (92,)
    assert kmer_sd.shape == (92,)

    kinetic_summary, preds = fit_eval_nanonasc_kinetics(nanonasc, cfg=kin_cfg)
    assert isinstance(kinetic_summary, KineticEvalSummary)
    assert kinetic_summary.n_transcripts == 48
    assert kinetic_summary.n_val_chrom == 16
    assert kinetic_summary.n_actd_evaluated > 0
    assert kinetic_summary.n_pairwise_evaluated > 0
    assert kinetic_summary.plausible_path_audit.passed is True
    assert kinetic_summary.plausible_path_audit.violation_count == 0
    assert math.isfinite(kinetic_summary.r_delta_3h)
    assert math.isfinite(kinetic_summary.r_synth_3h)
    assert math.isfinite(kinetic_summary.r_delta_g2m)
    assert math.isfinite(kinetic_summary.r_synth_g2m)
    assert math.isfinite(kinetic_summary.r_delta_denovo_val_chrom)
    assert isinstance(preds, dict)
    assert len(preds) > 0

    # Unified Stage4KineticModel coupling Chronos -> NanoNASC
    model = Stage4KineticModel(tria_cfg=tria_cfg, penta_cfg=penta_cfg, kinetic_cfg=kin_cfg)
    c_sum, k_sum, combined_preds = model.fit_and_evaluate(nanonasc, chronos)
    assert isinstance(c_sum, ChronosEvalSummary)
    assert isinstance(k_sum, KineticEvalSummary)
    assert c_sum.tria_dpcr_monotonicity_audit.passed is True
    assert k_sum.plausible_path_audit.passed is True
    assert isinstance(combined_preds, dict)
    assert len(combined_preds) > 0


# ---------------------------------------------------------------------------
# NmdExosomeDecayHead & fit_predict_nmd_exosome_direction
# ---------------------------------------------------------------------------


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x)
    e = np.exp(z)
    return e / np.sum(e)


def test_nmd_exosome_decay_head_and_fit_predict_direction() -> None:
    torch.manual_seed(0)
    head = NmdExosomeDecayHead(in_dim=8, hidden_dim=16, dropout=0.0)
    x_batched = torch.randn(4, 3, 8)
    out_batched = head(x_batched)
    assert out_batched.shape == (4, 3)
    assert torch.isfinite(out_batched).all()
    out_batched.sum().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters())

    rng = np.random.default_rng(19)

    def _make_record(idx: int, pert: str, is_core_nmd: bool) -> dict[str, object]:
        k = 3 if idx % 2 == 0 else 2
        anchor = rng.normal(0.0, 0.5, size=k)
        delta_eta = rng.normal(0.0, 0.4, size=k)
        is_ptc = np.zeros(k, dtype=np.float64)
        is_ptc[-1] = 1.0
        # Under NMD knockdown, PTC isoform is stabilized (positive shift on PTC isoform)
        true_shift = delta_eta + (0.4 * is_ptc if is_core_nmd else -0.2 * is_ptc)
        return {
            "sample_id": f"S_{idx:03d}",
            "gene_id": f"ENSG00000800{idx:03d}",
            "perturbation_id": pert,
            "cell_context": "HepG2",
            "anchor_logits": anchor,
            "delta_eta": delta_eta,
            "p_ctrl": _softmax(anchor),
            "p_trt": _softmax(anchor + true_shift),
            "ident_weight": 1.0,
            "is_ptc_nmd": is_ptc,
            "log_delta": rng.normal(-1.0, 0.3, size=k),
            "log_synth": rng.normal(2.0, 0.3, size=k),
            "is_core_nmd": is_core_nmd,
            "is_core_exosome": not is_core_nmd,
        }

    train_records = [_make_record(i, "UPF1" if i % 2 == 0 else "EXOSC5", i % 2 == 0) for i in range(12)]
    eval_records = [_make_record(100 + i, "SMG6" if i % 2 == 0 else "DIS3", i % 2 == 0) for i in range(4)]

    cfg = NmdExosomeConfig(hidden_dim=16, dropout=0.0, epochs=3, lr=1e-2, weight_decay=1e-4, seed=42)
    refined = fit_predict_nmd_exosome_direction(train_records, eval_records, cfg=cfg)

    assert isinstance(refined, dict)
    expected_keys = {(str(r["sample_id"]), str(r["gene_id"])) for r in eval_records}
    assert set(refined.keys()) == expected_keys
    for rec in eval_records:
        key = (str(rec["sample_id"]), str(rec["gene_id"]))
        arr = refined[key]
        raw_delta = np.asarray(rec["delta_eta"], dtype=np.float64)
        assert isinstance(arr, np.ndarray)
        assert arr.shape == raw_delta.shape
        assert np.all(np.isfinite(arr))
