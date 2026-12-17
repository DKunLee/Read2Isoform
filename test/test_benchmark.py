"""Smoke test for the M5 validation benchmark unit (task 11): every method runs on a tiny dataset, every sample
with reads gets one row per method, and fit rows follow the unit rules (EM per sample, joint per gene)."""

import json
import math

import pytest
import torch

from read2iso.benchmark import METHODS, BenchmarkSettings, fit_unit_checkpointed, run_unit, unit_stem
from read2iso.simulate import SimConfig

SIM = SimConfig(
    n_genes=3, isoform_counts=(2, 3), times=(0.0, 1.0, 2.0, 4.0), replicates=2, delta_sim=0.1,
    depth=60.0, ambiguity=0.5, all_compatible_share=0.5, replicate_sd=0.3, outlier_fraction=0.0,
    outlier_sd_scale=1.0, unidentifiable_fraction=0.0, borderline_fraction=0.0,
    families={"constant": 1.0, "rapid": 1.0}, generators={"A": 1.0, "B": 1.0},
)
SETTINGS = BenchmarkSettings(lam=5.5555555556, spline_n_basis=4, gp_lengthscale=2.0, hidden=4, gamma=1e-3,
                             step_size=0.5, max_eval=30)


@pytest.fixture(scope="module")
def unit():
    return run_unit(SIM, "smoke", 0, SETTINGS)


def test_every_sample_gets_one_row_per_method(unit):
    sample_rows, _ = unit
    samples = {(r["gene"], r["sample"]) for r in sample_rows}
    assert len(sample_rows) == len(samples) * len(METHODS)
    for method in METHODS:
        assert sum(r["method"] == method for r in sample_rows) == len(samples)


def test_statuses_and_errors_are_consistent(unit):
    sample_rows, _ = unit
    assert {r["status"] for r in sample_rows} <= {"converged", "nonconverged", "nonfinite", "zero_read"}
    for r in sample_rows:
        if r["status"] in ("converged", "nonconverged"):
            assert math.isfinite(r["ae"]) and r["ae"] >= 0
            assert r["n_reads"] > 0
        else:
            assert r["ae"] is None


def test_fit_rows_are_per_sample_for_em_and_per_gene_for_joint(unit):
    sample_rows, fit_rows = unit
    em_fits = [f for f in fit_rows if f["method"] == "em"]
    joint_fits = [f for f in fit_rows if f["method"] != "em"]
    with_reads = {(r["gene"], r["sample"]) for r in sample_rows if r["method"] == "em" and r["status"] != "zero_read"}
    assert len(em_fits) == len(with_reads)
    genes = {f["gene"] for f in joint_fits}
    assert len(joint_fits) == len(genes) * (len(METHODS) - 1)
    assert {f["method"] for f in joint_fits} == set(METHODS) - {"em"}


def test_unit_runs_on_the_validation_metadata(unit):
    sample_rows, _ = unit
    assert {r["cell"] for r in sample_rows} == {"smoke"}
    assert {r["seed"] for r in sample_rows} == {0}


CELL = {"name": "smoke", "depth": 60.0, "ambiguity": 0.5, "replicate_sd": 0.3}
FAST = ("em", "replicate_sharing")


def without_seconds(fit_rows: list[dict]) -> list[dict]:
    """Fit timings differ between runs; every other column must match."""
    return [{k: v for k, v in row.items() if k != "seconds"} for row in fit_rows]


def test_checkpointed_unit_matches_run_unit(tmp_path):
    fit_unit_checkpointed(SIM, CELL, 0, SETTINGS, FAST, {}, tmp_path)
    unit = json.loads((tmp_path / f"{unit_stem('smoke', 0, FAST)}.json").read_text())
    sample_rows, fit_rows = run_unit(SIM, "smoke", 0, SETTINGS, FAST)
    assert unit["sample_rows"] == sample_rows
    assert without_seconds(unit["fit_rows"]) == without_seconds(fit_rows)


def test_resume_refits_only_the_missing_gene(tmp_path):
    fit_unit_checkpointed(SIM, CELL, 0, SETTINGS, FAST, {}, tmp_path)
    stem = unit_stem("smoke", 0, FAST)
    genes = sorted((tmp_path / f"{stem}.genes").glob("*.json"))
    assert len(genes) == SIM.n_genes
    untouched = {p: p.stat().st_mtime_ns for p in genes[1:]}
    first = json.loads((tmp_path / f"{stem}.json").read_text())

    genes[0].unlink()
    fit_unit_checkpointed(SIM, CELL, 0, SETTINGS, FAST, {}, tmp_path)

    assert genes[0].exists()
    assert {p: p.stat().st_mtime_ns for p in untouched} == untouched
    again = json.loads((tmp_path / f"{stem}.json").read_text())
    assert again["sample_rows"] == first["sample_rows"]
    assert without_seconds(again["fit_rows"]) == without_seconds(first["fit_rows"])


NEURAL = ("em", "neural_ode", "two_stage")


def rows_of(method: str, rows: list[dict]) -> list[dict]:
    return [r for r in rows if r["method"] == method]


def test_neural_fits_do_not_depend_on_run_history():
    """The neural init is seeded per gene, so a rerun, a resume or a one-method run gives the same fits."""
    state = torch.random.get_rng_state()
    first_samples, first_fits = run_unit(SIM, "smoke", 0, SETTINGS, NEURAL)
    assert torch.equal(torch.random.get_rng_state(), state)

    torch.manual_seed(123)
    torch.rand(10)
    again_samples, again_fits = run_unit(SIM, "smoke", 0, SETTINGS, NEURAL)
    assert again_samples == first_samples
    assert without_seconds(again_fits) == without_seconds(first_fits)

    alone_samples, alone_fits = run_unit(SIM, "smoke", 0, SETTINGS, ("em", "two_stage"))
    assert rows_of("two_stage", alone_samples) == rows_of("two_stage", first_samples)
    assert without_seconds(rows_of("two_stage", alone_fits)) == without_seconds(rows_of("two_stage", first_fits))
