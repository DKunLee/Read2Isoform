"""Independent blind contract tests for ``read2iso.forecast.cellstate``.

Derived strictly from ``docs/m08-contractive-cellstate-ode/interface-contract-cellstate.md``
(v1.1, Safeguard M8-S3) and mathematical first principles without inspecting ``src/``.
"""

from __future__ import annotations

import csv
import dataclasses
import gzip
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import read2iso.forecast as forecast_pkg
from read2iso.forecast import cellstate
from read2iso.forecast.cellstate import (
    DEFAULT_ODE_ATOL,
    DEFAULT_ODE_RTOL,
    GATE_G3_SHARE_TOL,
    TIGHT_ODE_ATOL,
    TIGHT_ODE_RTOL,
    CellStateConfig,
    CellStateNODE,
    CellStatePCAResult,
    CellStateTrajectory,
    SolverToleranceAudit,
    fit_training_fold_cellstate_pca,
    load_training_fold_gene_counts,
)
from read2iso.tokenizer import (
    ACTN4_GENE_ID,
    CONFIRMATION_CHROMS,
    HNRNPD_GENE_ID,
    LAYER_B_CASE_STUDY_GENES,
    SAMPLE_COLUMNS_GSE245324,
    SAMPLE_TIMES_GSE245324,
)


def _make_curved_90deg_counts(
    *,
    seed: int = 42,
    noise_sd: float = 8.0,
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray, np.ndarray]:
    """Build synthetic 50-gene x 9-sample counts with an orthogonal 90-degree Day 0->3->5 path.

    The 25 early genes change strictly between Day 0 and Day 3 and plateau on Day 3->5
    (12 up, 12 down, 1 constant so total library size is preserved). The 25 late genes
    stay flat on Day 0->3 and change strictly on Day 3->5 (12 up, 12 down, 1 constant).
    """
    rng = np.random.default_rng(seed)
    n_genes = 50
    gene_ids = tuple(f"ENSG_SYN_{idx:03d}" for idx in range(n_genes))
    sample_ids = SAMPLE_COLUMNS_GSE245324
    sample_times = np.asarray(SAMPLE_TIMES_GSE245324, dtype=np.float64)

    counts = np.empty((n_genes, len(sample_ids)), dtype=np.float64)
    for g in range(n_genes):
        if g < 12:
            day_levels = (200.0, 1200.0, 1200.0)
        elif g < 24:
            day_levels = (1200.0, 200.0, 200.0)
        elif g == 24:
            day_levels = (700.0, 700.0, 700.0)
        elif g < 37:
            day_levels = (200.0, 200.0, 1200.0)
        elif g < 49:
            day_levels = (1200.0, 1200.0, 200.0)
        else:
            day_levels = (700.0, 700.0, 700.0)

        row = np.repeat(np.asarray(day_levels, dtype=np.float64), 3)
        if noise_sd > 0.0:
            row = np.maximum(1.0, row + rng.normal(0.0, noise_sd, size=row.shape))
        counts[g, :] = row

    return gene_ids, sample_ids, sample_times, counts


def _first_nonzero_entry(vec: np.ndarray, tol: float = 1e-12) -> float:
    """Return the first entry of ``vec`` with magnitude strictly greater than ``tol``."""
    for value in vec:
        if abs(float(value)) > tol:
            return float(value)
    raise AssertionError(f"Vector has no entry with |v| > {tol}")


def _set_constant_vector_field(node: CellStateNODE, v0: tuple[float, float]) -> None:
    """Zero all linear weights/hidden biases and set the final layer bias to ``v0``."""
    linear_layers = [module for module in node.modules() if isinstance(module, nn.Linear)]
    assert len(linear_layers) >= 2, "Expected at least two nn.Linear layers in CellStateNODE"
    with torch.no_grad():
        for layer in linear_layers:
            layer.weight.zero_()
            if layer.bias is not None:
                layer.bias.zero_()
        assert linear_layers[-1].bias is not None
        linear_layers[-1].bias.copy_(torch.tensor(v0, dtype=torch.float64))


# ---------------------------------------------------------------------------
# 1. Public Surface & Lazy Package Export Checks
# ---------------------------------------------------------------------------


def test_forecast_package_lazy_exports_include_m08_submodules() -> None:
    expected = {"baselines", "cellstate", "evaluate", "features", "model"}
    assert expected.issubset(set(forecast_pkg.__all__))
    assert forecast_pkg.cellstate is cellstate


def test_public_constants_and_frozen_dataclasses() -> None:
    assert DEFAULT_ODE_RTOL == pytest.approx(1e-6, rel=0.0, abs=0.0)
    assert DEFAULT_ODE_ATOL == pytest.approx(1e-8, rel=0.0, abs=0.0)
    assert TIGHT_ODE_RTOL == pytest.approx(1e-9, rel=0.0, abs=0.0)
    assert TIGHT_ODE_ATOL == pytest.approx(1e-11, rel=0.0, abs=0.0)
    assert GATE_G3_SHARE_TOL == pytest.approx(1e-3, rel=0.0, abs=0.0)

    for cls in (CellStatePCAResult, CellStateConfig, CellStateTrajectory, SolverToleranceAudit):
        assert dataclasses.is_dataclass(cls)

    cfg = CellStateConfig()
    assert cfg.state_dim == 2
    assert cfg.hidden_dim == 16
    assert cfg.alpha_align == pytest.approx(1.0)
    assert cfg.beta_path == pytest.approx(1e-2)
    assert cfg.rtol == DEFAULT_ODE_RTOL
    assert cfg.atol == DEFAULT_ODE_ATOL
    assert cfg.max_num_steps == 2000

    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.hidden_dim = 32  # type: ignore[misc]

    node = CellStateNODE(cfg, seed=0)
    assert isinstance(node, nn.Module)
    params = list(node.parameters())
    assert len(params) > 0
    assert all(p.dtype == torch.float64 for p in params)

    # Deterministic seeding and nonzero initial velocity at origin
    node_same = CellStateNODE(cfg, seed=0)
    for p1, p2 in zip(node.parameters(), node_same.parameters(), strict=True):
        assert torch.equal(p1, p2)

    v_init = node.vector_field(torch.zeros(2, dtype=torch.float64))
    assert v_init.dtype == torch.float64
    assert v_init.shape == (2,)
    assert float(torch.linalg.vector_norm(v_init).item()) > 0.0


# ---------------------------------------------------------------------------
# 2. Oracle 1 — Curved 90-Degree Path, Day-0 Origin, Unit Span, & Sign Pinning
# ---------------------------------------------------------------------------


def test_oracle1_curved_90deg_pca_geometry_and_sign_pinning() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=42, noise_sd=8.0)
    res = fit_training_fold_cellstate_pca(
        counts,
        sample_times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
    )

    assert isinstance(res, CellStatePCAResult)
    assert res.sample_ids == sample_ids
    assert res.gene_ids == tuple(sorted(gene_ids))
    assert res.sample_times.dtype == np.float64
    assert res.c_hat.shape == (9, 2)
    assert res.c_hat.dtype == np.float64
    assert res.c0.shape == (2,)
    assert res.c0.dtype == np.float64
    assert np.linalg.norm(res.c0) <= 1e-12

    day0_mean = res.c_hat[sample_times == 0.0].mean(axis=0)
    assert np.linalg.norm(day0_mean) <= 1e-12
    assert list(res.day_means.keys()) == [0.0, 3.0, 5.0]
    assert np.linalg.norm(res.day_means[0.0]) <= 1e-12
    assert abs(float(np.linalg.norm(res.day_means[5.0])) - 1.0) <= 1e-12

    # Orthonormal components V_2^T V_2 == I_2
    assert res.components.shape == (2, 50)
    assert res.components.dtype == np.float64
    gram = res.components @ res.components.T
    assert np.allclose(gram, np.eye(2, dtype=np.float64), atol=1e-12, rtol=0.0)

    # Variance share, bend angle, within-day RMS, and span scale
    assert res.explained_variance_ratio.shape == (2,)
    assert np.all(res.explained_variance_ratio >= 0.0)
    assert np.all(res.explained_variance_ratio <= 1.0 + 1e-12)
    assert 0.90 < res.between_day_variance_share <= 1.0 + 1e-12
    assert res.bend_angle_deg is not None
    assert 70.0 <= res.bend_angle_deg <= 110.0
    assert res.within_day_rms >= 0.0
    assert res.span_scale > 0.0

    # Deterministic sign pinning for M >= 3
    if abs(float(res.day_means[5.0][0])) > 1e-12:
        assert float(res.day_means[5.0][0]) > 0.0
    else:
        assert _first_nonzero_entry(res.components[0, :]) > 0.0

    if abs(float(res.day_means[3.0][1])) > 1e-12:
        assert float(res.day_means[3.0][1]) > 0.0
    else:
        assert _first_nonzero_entry(res.components[1, :]) > 0.0


def test_oracle1_row_permutation_and_library_depth_invariance() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=17, noise_sd=6.0)
    base = fit_training_fold_cellstate_pca(
        counts,
        sample_times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
    )

    # Row permutation invariance (output gene_ids must be sorted)
    rng = np.random.default_rng(123)
    perm = rng.permutation(len(gene_ids))
    perm_gene_ids = [gene_ids[int(i)] for i in perm]
    perm_counts = counts[perm, :]
    res_perm = fit_training_fold_cellstate_pca(
        perm_counts,
        sample_times,
        gene_ids=perm_gene_ids,
        sample_ids=sample_ids,
    )
    assert res_perm.gene_ids == base.gene_ids
    assert np.allclose(res_perm.c_hat, base.c_hat, atol=1e-12, rtol=0.0)
    assert np.allclose(res_perm.components, base.components, atol=1e-12, rtol=0.0)
    assert math.isclose(res_perm.span_scale, base.span_scale, abs_tol=1e-12, rel_tol=1e-12)

    # Library-depth scaling invariance (2x scaling on sample columns)
    depth_scales = np.asarray([1.0, 2.0, 0.5, 2.0, 3.0, 1.5, 2.0, 4.0, 0.25], dtype=np.float64)
    scaled_counts = counts * depth_scales[None, :]
    res_scaled = fit_training_fold_cellstate_pca(
        scaled_counts,
        sample_times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
    )
    assert np.allclose(res_scaled.c_hat, base.c_hat, atol=1e-12, rtol=0.0)
    assert np.allclose(res_scaled.components, base.components, atol=1e-12, rtol=0.0)
    assert math.isclose(res_scaled.span_scale, base.span_scale, abs_tol=1e-12, rel_tol=1e-12)


def test_oracle1_m2_two_timepoint_sign_pinning_m8_s3() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=99, noise_sd=10.0)
    mask = (sample_times == 0.0) | (sample_times == 5.0)
    sub_counts = counts[:, mask]
    sub_times = sample_times[mask]
    sub_samples = tuple(s for s, keep in zip(sample_ids, mask, strict=True) if keep)

    res = fit_training_fold_cellstate_pca(
        sub_counts,
        sub_times,
        gene_ids=gene_ids,
        sample_ids=sub_samples,
    )

    assert res.bend_angle_deg is None
    assert list(res.day_means.keys()) == [0.0, 5.0]
    assert np.linalg.norm(res.c0) <= 1e-12
    assert abs(float(np.linalg.norm(res.day_means[5.0])) - 1.0) <= 1e-12
    # Safeguard M8-S3: Axis 1 first entry with |v| > 1e-12 must be strictly > 0.0
    assert _first_nonzero_entry(res.components[1, :], tol=1e-12) > 0.0

    # Permutation determinism on M == 2
    perm = np.arange(len(gene_ids))[::-1]
    res_rev = fit_training_fold_cellstate_pca(
        sub_counts[perm, :],
        sub_times,
        gene_ids=[gene_ids[int(i)] for i in perm],
        sample_ids=sub_samples,
    )
    assert np.allclose(res_rev.components, res.components, atol=1e-12, rtol=0.0)
    assert np.allclose(res_rev.c_hat, res.c_hat, atol=1e-12, rtol=0.0)


def test_oracle1_standalone_node_fit_and_gate_g3_audit() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=42, noise_sd=8.0)
    pca_res = fit_training_fold_cellstate_pca(
        counts,
        sample_times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
    )
    node = CellStateNODE(CellStateConfig(), seed=0)
    loss_before, _ = node.regularization_loss(pca_res.sample_times, pca_res.c_hat)
    audit = node.fit_standalone(pca_res, lr=1e-2, max_epochs=200, seed=0)
    loss_after, _ = node.regularization_loss(pca_res.sample_times, pca_res.c_hat)

    assert isinstance(audit, SolverToleranceAudit)
    assert audit.passed is True
    assert math.isfinite(audit.max_c_abs_diff)
    assert math.isfinite(audit.max_energy_abs_diff)
    assert audit.max_c_abs_diff <= GATE_G3_SHARE_TOL
    assert audit.nfe_standard > 0
    assert audit.nfe_tight > 0
    assert float(loss_after.item()) < float(loss_before.item())


# ---------------------------------------------------------------------------
# 3. Oracle 2 — Leak-Guarded Streaming Count Aggregation & 325-Gene Blocklist
# ---------------------------------------------------------------------------


def _write_synthetic_count_fixture(
    tmp_path: Path,
    *,
    corrupt_excluded: bool,
    gzipped: bool,
) -> tuple[Path, Path, frozenset[str], dict[str, np.ndarray]]:
    """Write temporary tx2gene.tsv and counts .csv/.csv.gz with allowed and excluded rows."""
    tx2gene_path = tmp_path / "tx2gene.tsv"
    counts_path = tmp_path / ("counts.csv.gz" if gzipped else "counts.csv")

    allowed_genes = frozenset({"ENSG_TRAIN_A", "ENSG_TRAIN_B", "ENSG_TRAIN_C"})
    tx_to_gene_rows = [
        ("T_TRAIN_A1", "ENSG_TRAIN_A"),
        ("T_TRAIN_A2", "ENSG_TRAIN_A"),
        ("T_TRAIN_B1", "ENSG_TRAIN_B"),
        ("T_TRAIN_C1", "ENSG_TRAIN_C"),
        ("T_CONF_CHR8", "ENSG_CONF_CHR8"),
        ("T_M02_REPORT", "ENSG_M02_REPORT_CHR1"),
        ("T_HNRNPD", HNRNPD_GENE_ID),
        ("T_ACTN4", ACTN4_GENE_ID),
    ]
    with tx2gene_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["transcript_id", "gene_id"])
        writer.writerows(tx_to_gene_rows)

    a1 = np.array([10.0, 12.0, 14.0, 20.0, 22.0, 24.0, 30.0, 32.0, 34.0], dtype=np.float64)
    a2 = np.array([5.5, 6.5, 7.5, 8.5, 9.5, 10.5, 11.5, 12.5, 13.5], dtype=np.float64)
    b1 = np.array([50.0, 52.0, 54.0, 40.0, 42.0, 44.0, 30.0, 32.0, 34.0], dtype=np.float64)
    c1 = np.array([100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0, 108.0], dtype=np.float64)

    if corrupt_excluded:
        bad_row_1 = ["10", "11", "12", "NaN", "CORRUPT", "1e12", "NaN", "CORRUPT", "1e12"]
        bad_row_2 = ["20", "21", "22", "CORRUPT", "1e12", "NaN", "1e12", "NaN", "CORRUPT"]
        bad_row_3 = ["30", "31", "32", "1e12", "NaN", "CORRUPT", "CORRUPT", "1e12", "NaN"]
    else:
        bad_row_1 = ["10", "11", "12", "13", "14", "15", "16", "17", "18"]
        bad_row_2 = ["20", "21", "22", "23", "24", "25", "26", "27", "28"]
        bad_row_3 = ["30", "31", "32", "33", "34", "35", "36", "37", "38"]

    count_rows = [
        ["T_TRAIN_C1", *(str(x) for x in c1)],
        ["T_CONF_CHR8", *bad_row_1],
        ["T_TRAIN_A2", *(str(x) for x in a2)],
        ["T_M02_REPORT", *bad_row_2],
        ["T_HNRNPD", *bad_row_3],
        ["T_ACTN4", *bad_row_1],
        ["T_UNMAPPED_TX", *bad_row_2],
        ["T_TRAIN_B1", *(str(x) for x in b1)],
        ["T_TRAIN_A1", *(str(x) for x in a1)],
    ]

    opener = gzip.open if gzipped else open
    with opener(counts_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["transcript_id", *SAMPLE_COLUMNS_GSE245324])
        writer.writerows(count_rows)

    expected = {
        "ENSG_TRAIN_A": a1 + a2,
        "ENSG_TRAIN_B": b1,
        "ENSG_TRAIN_C": c1,
    }
    return counts_path, tx2gene_path, allowed_genes, expected


@pytest.mark.parametrize("gzipped", [False, True])
def test_oracle2_leak_guarded_streaming_count_loader_bit_identical(tmp_path: Path, gzipped: bool) -> None:
    clean_dir = tmp_path / "clean"
    corrupt_dir = tmp_path / "corrupt"
    clean_dir.mkdir()
    corrupt_dir.mkdir()

    clean_counts_path, clean_tx2gene, allowed, expected = _write_synthetic_count_fixture(
        clean_dir,
        corrupt_excluded=False,
        gzipped=gzipped,
    )
    corrupt_counts_path, corrupt_tx2gene, _, _ = _write_synthetic_count_fixture(
        corrupt_dir,
        corrupt_excluded=True,
        gzipped=gzipped,
    )

    gene_ids_clean, mat_clean = load_training_fold_gene_counts(clean_counts_path, clean_tx2gene, allowed)
    gene_ids_corrupt, mat_corrupt = load_training_fold_gene_counts(corrupt_counts_path, corrupt_tx2gene, allowed)

    assert gene_ids_clean == ("ENSG_TRAIN_A", "ENSG_TRAIN_B", "ENSG_TRAIN_C")
    assert gene_ids_corrupt == gene_ids_clean
    assert mat_clean.dtype == np.float64
    assert mat_corrupt.dtype == np.float64
    assert mat_clean.shape == (3, 9)
    assert np.array_equal(mat_clean, mat_corrupt)

    for idx, gid in enumerate(gene_ids_clean):
        assert np.allclose(mat_clean[idx], expected[gid], atol=1e-12, rtol=0.0)


def test_oracle2_loader_rejects_empty_allowed_genes(tmp_path: Path) -> None:
    counts_path, tx2gene_path, _, _ = _write_synthetic_count_fixture(
        tmp_path,
        corrupt_excluded=False,
        gzipped=False,
    )
    with pytest.raises(ValueError):
        load_training_fold_gene_counts(counts_path, tx2gene_path, frozenset())


def test_oracle2_pca_rejects_forbidden_gene_ids_and_layer_b_case_studies() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=5, noise_sd=5.0)

    # Explicit forbidden_gene_ids blocklist (e.g., 325-gene confirmation + held-out fold union)
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(
            counts,
            sample_times,
            gene_ids=gene_ids,
            sample_ids=sample_ids,
            forbidden_gene_ids=frozenset({gene_ids[0]}),
        )

    # Mandatory rejection of LAYER_B_CASE_STUDY_GENES (*HNRNPD*, *ACTN4*) even with empty forbidden_gene_ids
    for case_study_gid in sorted(LAYER_B_CASE_STUDY_GENES):
        leaked_ids = (case_study_gid, *gene_ids[1:])
        with pytest.raises(ValueError):
            fit_training_fold_cellstate_pca(
                counts,
                sample_times,
                gene_ids=leaked_ids,
                sample_ids=sample_ids,
            )


@pytest.mark.parametrize("conf_chrom", sorted(CONFIRMATION_CHROMS))
def test_oracle2_pca_rejects_confirmation_chroms(conf_chrom: str) -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=7, noise_sd=5.0)
    gene_chroms = {gid: "chr1" for gid in gene_ids}
    gene_chroms[gene_ids[3]] = conf_chrom

    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(
            counts,
            sample_times,
            gene_ids=gene_ids,
            sample_ids=sample_ids,
            gene_chroms=gene_chroms,
        )


def test_oracle2_pca_accepts_non_confirmation_chroms() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=7, noise_sd=5.0)
    gene_chroms = {gid: "chr1" if idx % 2 == 0 else "chr19" for idx, gid in enumerate(gene_ids)}

    res = fit_training_fold_cellstate_pca(
        counts,
        sample_times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
        gene_chroms=gene_chroms,
    )
    assert res.c_hat.shape == (9, 2)


# ---------------------------------------------------------------------------
# 4. Oracle 3 — Constant-Field Analytical Identity, T==1, Autograd vs FD, G3
# ---------------------------------------------------------------------------


def test_oracle3_constant_vector_field_exact_solution_and_t1_boundary() -> None:
    node = CellStateNODE(CellStateConfig(), seed=0)
    v0 = (0.3, -0.15)
    _set_constant_vector_field(node, v0)
    v0_tensor = torch.tensor(v0, dtype=torch.float64)

    # Zero initial state
    times = [0.0, 1.5, 5.0]
    traj = node.integrate(times)
    assert isinstance(traj, CellStateTrajectory)
    assert traj.times.dtype == torch.float64
    assert traj.c.dtype == torch.float64
    assert traj.delta_c.dtype == torch.float64
    assert traj.path_energy.dtype == torch.float64
    assert traj.times.shape == (3,)
    assert traj.c.shape == (3, 2)
    assert traj.delta_c.shape == (3, 2)
    assert traj.path_energy.shape == ()
    assert traj.nfe > 0

    expected_c = torch.tensor(times, dtype=torch.float64)[:, None] * v0_tensor[None, :]
    expected_energy = 5.0 * (v0[0] ** 2 + v0[1] ** 2)
    assert torch.allclose(traj.c, expected_c, atol=1e-12, rtol=0.0)
    assert torch.allclose(traj.delta_c, traj.c - traj.c[0:1], atol=1e-15, rtol=0.0)
    assert abs(float(traj.path_energy.item()) - expected_energy) < 1e-12

    # Nonzero initial state
    c0 = torch.tensor([0.4, -0.2], dtype=torch.float64)
    traj_shifted = node.integrate(times, c0=c0)
    assert torch.allclose(traj_shifted.c, c0[None, :] + expected_c, atol=1e-12, rtol=0.0)
    assert torch.allclose(traj_shifted.delta_c, expected_c, atol=1e-12, rtol=0.0)
    assert abs(float(traj_shifted.path_energy.item()) - expected_energy) < 1e-12

    # T == 1 boundary: times == [0.0]
    traj_t1 = node.integrate([0.0], c0=c0)
    assert traj_t1.c.shape == (1, 2)
    assert traj_t1.delta_c.shape == (1, 2)
    assert torch.allclose(traj_t1.c, c0[None, :], atol=1e-15, rtol=0.0)
    assert torch.allclose(traj_t1.delta_c, torch.zeros((1, 2), dtype=torch.float64), atol=0.0)
    assert traj_t1.path_energy.shape == ()
    assert float(traj_t1.path_energy.item()) == 0.0
    assert traj_t1.nfe == 0


def test_oracle3_autograd_matches_central_finite_differences() -> None:
    cfg = CellStateConfig(hidden_dim=8, alpha_align=1.25, beta_path=0.05)
    node = CellStateNODE(cfg, seed=11)
    sample_times = np.array([0.0, 0.0, 3.0, 3.0, 5.0, 5.0], dtype=np.float64)
    c_hat = np.array(
        [
            [0.02, -0.01],
            [-0.02, 0.01],
            [0.45, 0.35],
            [0.50, 0.30],
            [0.95, 0.15],
            [1.02, 0.12],
        ],
        dtype=np.float64,
    )

    # Use tight solver tolerances so adaptive dopri5 step-size differences do not
    # dominate when dividing by 2 * eps = 2e-6 in central finite differences.
    fd_rtol = 1e-11
    fd_atol = 1e-13
    loss, traj = node.regularization_loss(sample_times, c_hat, rtol=fd_rtol, atol=fd_atol)
    assert isinstance(traj, CellStateTrajectory)
    assert loss.dtype == torch.float64
    assert loss.shape == ()
    assert torch.isfinite(loss)

    params = tuple(node.parameters())
    autograd_grads = torch.autograd.grad(loss, params)

    eps = 1e-6
    max_abs_err = 0.0
    for param, ag_grad in zip(params, autograd_grads, strict=True):
        flat_param = param.detach().view(-1)
        flat_ag = ag_grad.detach().view(-1)
        for idx in range(flat_param.numel()):
            orig_val = float(flat_param[idx].item())
            with torch.no_grad():
                flat_param[idx] = orig_val + eps
                loss_plus, _ = node.regularization_loss(sample_times, c_hat, rtol=fd_rtol, atol=fd_atol)
                flat_param[idx] = orig_val - eps
                loss_minus, _ = node.regularization_loss(sample_times, c_hat, rtol=fd_rtol, atol=fd_atol)
                flat_param[idx] = orig_val
            fd_grad = (float(loss_plus.item()) - float(loss_minus.item())) / (2.0 * eps)
            err = abs(float(flat_ag[idx].item()) - fd_grad)
            if err > max_abs_err:
                max_abs_err = err

    assert max_abs_err < 1e-7


def test_oracle3_audit_solver_tolerance_fields_and_predicate() -> None:
    node = CellStateNODE(CellStateConfig(), seed=3)
    audit = node.audit_solver_tolerance([0.0, 1.5, 3.0, 5.0])
    assert isinstance(audit, SolverToleranceAudit)
    assert isinstance(audit.max_c_abs_diff, float)
    assert isinstance(audit.max_energy_abs_diff, float)
    assert isinstance(audit.nfe_standard, int)
    assert isinstance(audit.nfe_tight, int)
    assert isinstance(audit.passed, bool)
    assert audit.max_c_abs_diff >= 0.0
    assert audit.max_energy_abs_diff >= 0.0
    assert audit.nfe_standard > 0
    assert audit.nfe_tight > 0
    expected_passed = (
        math.isfinite(audit.max_c_abs_diff)
        and math.isfinite(audit.max_energy_abs_diff)
        and audit.max_c_abs_diff <= GATE_G3_SHARE_TOL
    )
    assert audit.passed is expected_passed
    assert audit.passed is True


# ---------------------------------------------------------------------------
# 5. Error & Boundary Coverage (Section 4, R16)
# ---------------------------------------------------------------------------


def test_pca_handles_zero_variance_gene_safely() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=21, noise_sd=5.0)
    # Set gene 0 to an exact constant positive count across all samples (zero variance after constant lib size)
    counts = counts.copy()
    counts[0, :] = 0.0  # Exact zero across all samples -> zero CPM -> zero variance in log2(1 + CPM)
    res = fit_training_fold_cellstate_pca(
        counts,
        sample_times,
        gene_ids=gene_ids,
        sample_ids=sample_ids,
    )
    assert np.all(np.isfinite(res.c_hat))
    assert np.all(np.isfinite(res.explained_variance_ratio))
    assert math.isfinite(res.between_day_variance_share)


def test_pca_error_conditions_counts_shapes_and_times() -> None:
    gene_ids, sample_ids, sample_times, counts = _make_curved_90deg_counts(seed=31, noise_sd=5.0)

    # NaN count
    bad_nan = counts.copy()
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(bad_nan, sample_times, gene_ids=gene_ids, sample_ids=sample_ids)

    # Inf count
    bad_inf = counts.copy()
    bad_inf[1, 2] = np.inf
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(bad_inf, sample_times, gene_ids=gene_ids, sample_ids=sample_ids)

    # Negative count
    bad_neg = counts.copy()
    bad_neg[2, 1] = -1.0
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(bad_neg, sample_times, gene_ids=gene_ids, sample_ids=sample_ids)

    # Zero sample column sum (0 denominator guard per R16)
    bad_zero_col = counts.copy()
    bad_zero_col[:, 4] = 0.0
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(bad_zero_col, sample_times, gene_ids=gene_ids, sample_ids=sample_ids)

    # G_train < 3
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts[:2, :], sample_times, gene_ids=gene_ids[:2], sample_ids=sample_ids)

    # S < 2
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts[:, :1], sample_times[:1], gene_ids=gene_ids, sample_ids=sample_ids[:1])

    # Mismatched gene_ids / sample_ids / sample_times lengths
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, sample_times, gene_ids=gene_ids[:-1], sample_ids=sample_ids)
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, sample_times, gene_ids=gene_ids, sample_ids=sample_ids[:-1])
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, sample_times[:-1], gene_ids=gene_ids, sample_ids=sample_ids)

    # Duplicate gene_ids and duplicate sample_ids
    dup_genes = (gene_ids[0], gene_ids[0], *gene_ids[2:])
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, sample_times, gene_ids=dup_genes, sample_ids=sample_ids)

    dup_samples = (sample_ids[0], sample_ids[0], *sample_ids[2:])
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, sample_times, gene_ids=gene_ids, sample_ids=dup_samples)

    # Missing 0.0 in sample_times
    no_zero_times = np.array([1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0], dtype=np.float64)
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, no_zero_times, gene_ids=gene_ids, sample_ids=sample_ids)

    # < 2 unique sample times
    single_time = np.zeros(9, dtype=np.float64)
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, single_time, gene_ids=gene_ids, sample_ids=sample_ids)

    # Negative / non-finite sample_times
    neg_times = np.array([-1.0, 0.0, 0.0, 3.0, 3.0, 3.0, 5.0, 5.0, 5.0], dtype=np.float64)
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(counts, neg_times, gene_ids=gene_ids, sample_ids=sample_ids)

    # Degenerate span_scale <= 1e-12 (constant counts across days)
    const_counts = np.full((10, 9), 100.0, dtype=np.float64)
    with pytest.raises(ValueError):
        fit_training_fold_cellstate_pca(const_counts, sample_times, gene_ids=gene_ids[:10], sample_ids=sample_ids)


@pytest.mark.parametrize(
    "bad_times",
    [
        [],
        [[0.0, 1.0]],
        [0.0, float("nan")],
        [0.0, float("inf")],
        [1.0, 3.0],
        [-0.5, 0.0, 3.0],
        [0.0, 3.0, 3.0],
        [0.0, 5.0, 3.0],
    ],
)
def test_integrate_rejects_invalid_times(bad_times: list[object]) -> None:
    node = CellStateNODE(CellStateConfig(), seed=0)
    with pytest.raises(ValueError):
        node.integrate(bad_times)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"state_dim": 1},
        {"state_dim": 3},
        {"hidden_dim": 0},
        {"hidden_dim": -4},
        {"alpha_align": -0.1},
        {"beta_path": -1e-3},
        {"rtol": 0.0},
        {"rtol": -1e-6},
        {"atol": 0.0},
        {"atol": -1e-8},
        {"max_num_steps": 0},
        {"max_num_steps": -5},
    ],
)
def test_cellstate_config_rejects_invalid_fields(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        CellStateNODE(CellStateConfig(**kwargs))  # type: ignore[arg-type]


def test_cellstate_config_allows_zero_regularization_weights() -> None:
    cfg = CellStateConfig(alpha_align=0.0, beta_path=0.0)
    node = CellStateNODE(cfg, seed=0)
    assert isinstance(node, CellStateNODE)
