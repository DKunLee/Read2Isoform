"""M5 validation benchmark: one (cell, seed) unit fits every method to every gene and scores it (task 11).

Methods: per-sample EM (`em`, baseline cap), joint fits with spline, replicate-sharing, GP or neural ODE
temporal models (`fit_joint`, one start, the zero start), and the two-stage baselines (`fit_two_stage`):
`two_stage` on the neural ODE model and `two_stage_replicate_sharing` on the replicate-sharing model
(`TWO_STAGE_BASE`). All settings come from `BenchmarkSettings` and are fixed (one config per cell; the
settings were accepted on 2026-11-02, not tuned on validation data).

Error unit as in M1 and M4: AE = mean_k |π̂_k − π_s,k| per (gene, sample) with reads, against the per-sample
truth π_s (G7). Samples without reads have no estimate and are counted, not filled in.

Fit rows, schema v2 (task 13; v1 rows of the 2026-11-03 HPC run have one `converged` field instead):
`stationary` is the method's own verdict (EM residual, or max|∇| ≤ τ·max(1, N) for the joint fits),
`budget_exhausted` means the iteration or evaluation cap was reached, and the displayed result is
`converged_within_budget = finite AND stationary AND NOT budget_exhausted AND NOT nonfinite_seen` (G10 amendment,
D-P4; a non-finite evaluation during the fit blocks it, D-P8; EM does not track it, so its `nonfinite_seen` is
null and does not apply). Sample status uses that flag. `grad_max` is max|∇| of a joint fit; `em_residual` is the
EM optimality residual; each is null where it does not apply. `integration_check` is "not_performed" for the ODE-based methods (solver accuracy is checked
separately, task 14) and null where no ODE is solved.

Each gene leaves `<gene>.json` (rows, run identity, provenance) and `<gene>.pt` (initial and terminal states of
every fit; load with `torch.load(path, weights_only=True)`). A resume refuses files of a different run identity.
"""

import dataclasses
import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy
import torch
import torchdiffeq

from read2iso.baseline import BASELINE_MAX_ITER
from read2iso.em import fit_em
from read2iso.joint import budget_exhausted, fit_joint, pack_gene
from read2iso.likelihoods import ReadLikelihoods
from read2iso.simulate import SimConfig, simulate
from read2iso.temporal import GPTemporal, NeuralODETemporal, ReplicateSharing, SplineTemporal, TemporalModel
from read2iso.twostage import fit_two_stage

METHODS = ("em", "spline", "replicate_sharing", "gp", "two_stage", "neural_ode", "two_stage_replicate_sharing")
NEURAL_METHODS = ("two_stage", "neural_ode")
# Two-stage baselines (G16; amended 2026-11-05): each fits its base joint model to the EM estimates. `two_stage`
# keeps its name and meaning (neural ODE); `two_stage_replicate_sharing` is the H2 comparator of the method under
# test (G24 amendment) and uses the replicate-sharing budget (not neural, so the L-BFGS defaults).
TWO_STAGE_BASE = {"two_stage": "neural_ode", "two_stage_replicate_sharing": "replicate_sharing"}
SCHEMA_VERSION = 2
INIT_SCHEME = ("neural hidden layers from torch.manual_seed(gene_init_seed(seed, gene_index)) inside fork_rng; "
               "zero output layer; z0 = 0; u = 0; other temporal models start at zero")
# τ was calibrated on spline and replicate-sharing fits (M4 task 07); for the other joint fits it is provisional.
TAU_CALIBRATED = ("spline", "replicate_sharing")


@dataclass(frozen=True)
class BenchmarkSettings:
    """Fixed settings for one benchmark run (accepted 2026-11-02; not tuned on validation data)."""

    lam: float
    spline_n_basis: int
    gp_lengthscale: float
    hidden: int
    gamma: float
    step_size: float
    max_eval: int


def neural_model(packed, s: BenchmarkSettings, init_seed: int) -> TemporalModel:
    """Neural ODE model whose hidden-layer weights come from `init_seed`; the global torch RNG is left unchanged."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed)
        return NeuralODETemporal(packed.times, packed.n_isoforms, hidden=s.hidden, gamma=s.gamma,
                                 solver="rk4", step_size=s.step_size)


def gene_init_seed(seed: int, gene_index: int) -> int:
    """Init seed of one gene's neural models, from the dataset seed and the gene's index in the dataset."""
    return int(np.random.SeedSequence([seed, gene_index]).generate_state(1)[0])


def joint_model(method: str, packed, s: BenchmarkSettings, init_seed: int) -> TemporalModel:
    if method == "replicate_sharing":
        return ReplicateSharing(packed.times, packed.n_isoforms)
    if method == "spline":
        return SplineTemporal(packed.times, packed.n_isoforms, n_basis=s.spline_n_basis)
    if method == "gp":
        return GPTemporal(packed.times, packed.n_isoforms, lengthscale=s.gp_lengthscale)
    if method == "neural_ode":
        return neural_model(packed, s, init_seed)
    raise ValueError(f"unknown joint method {method!r}")


def lbfgs_budget(method: str, s: BenchmarkSettings) -> dict:
    """The neural methods get the evaluation budget from the settings; the others use the defaults."""
    if method in NEURAL_METHODS:
        return {"max_iter": s.max_eval, "max_eval": s.max_eval}
    return {}


def status_of(n_reads: int, pi_hat, converged: bool) -> str:
    if n_reads == 0:
        return "zero_read"
    if pi_hat is None or not np.all(np.isfinite(pi_hat)):
        return "nonfinite"
    return "converged" if converged else "nonconverged"


def verdict_flags(finite: bool, stationary: bool, exhausted: bool, nonfinite_seen: bool | None) -> dict:
    """The schema-v2 flags; `converged_within_budget` is the displayed result (D-P4, D-P8).

    `nonfinite_seen` is None where the fitter does not track it (EM); then it does not enter the verdict.
    """
    return {"finite": finite, "stationary": stationary, "budget_exhausted": exhausted, "nonfinite_seen": nonfinite_seen,
            "converged_within_budget": finite and stationary and not exhausted and nonfinite_seen is not True}


def input_hash(records: list[ReadLikelihoods]) -> str:
    """SHA-256 of a gene's inputs: ids, times, replicates and the exact CSR likelihood arrays, in sample order."""
    h = hashlib.sha256()
    for rec in records:
        h.update(f"{rec.gene_id}|{rec.sample_id}|{rec.time!r}|{rec.replicate}|{rec.a.shape}".encode())
        for arr in (rec.a.indptr, rec.a.indices, rec.a.data):
            h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


def _state_dict_copy(model: torch.nn.Module) -> dict:
    return {name: t.detach().clone() for name, t in model.state_dict().items()}


def fit_gene(records: list[ReadLikelihoods], pi_true: np.ndarray, meta: dict, s: BenchmarkSettings,
             methods: tuple[str, ...], init_seed: int) -> tuple[list[dict], list[dict], dict]:
    """Fit every requested method to one gene and score each sample with reads.

    Args:
        records: The gene's records in sample order.
        pi_true: π_s for each record, shape (S, K).
        meta: Gene-level columns (cell, seed, gene, family, n_isoforms, identifiable).
        s: Settings.
        methods: Methods to run (a subset of METHODS).
        init_seed: Seed of the neural hidden-layer weights; neural ODE and two-stage start from the same weights.

    Returns:
        One row per (sample, method), one fit row per fit (EM: per sample; joint: per gene, or a `stop =
        "no_reads"` row when no sample has reads; schema v2), and the gene's states for `<gene>.pt`: the inputs
        ("gene"), the settings, EM π̂ ("em": NaN rows for zero-read samples, plus the two-stage input) and, per
        joint method, the initial and terminal model state, u, z, π̂, the L-BFGS state and settings.
    """
    k = pi_true.shape[1]
    n_samples = len(records)
    n_reads = np.array([rec.n_reads for rec in records], dtype=np.int64)
    estimates = {m: [None] * n_samples for m in METHODS}
    statuses = {m: ["zero_read"] * n_samples for m in METHODS}
    fit_rows: list[dict] = []
    common = {"schema_version": SCHEMA_VERSION}
    states: dict = {"gene": {"sample_ids": [rec.sample_id for rec in records],
                             "times": torch.tensor([rec.time for rec in records], dtype=torch.float64),
                             "n_reads": torch.from_numpy(n_reads), "input_sha256": input_hash(records),
                             "init_seed": init_seed},
                    "settings": dataclasses.asdict(s)}

    # Stage 1 (per-sample EM) is always run: it is a method of its own and the input to two_stage.
    em_pi = np.full((n_samples, k), 1.0 / k)
    em_saved = np.full((n_samples, k), np.nan)
    for j, rec in enumerate(records):
        if rec.n_reads == 0:
            continue
        start = time.perf_counter()
        fit = fit_em(rec.a, max_iter=BASELINE_MAX_ITER, keep_trace=False)
        seconds = time.perf_counter() - start
        em_pi[j] = em_saved[j] = fit.pi
        flags = verdict_flags(bool(np.all(np.isfinite(fit.pi))), fit.converged, fit.n_iter >= BASELINE_MAX_ITER, None)
        estimates["em"][j] = fit.pi
        statuses["em"][j] = status_of(rec.n_reads, fit.pi, flags["converged_within_budget"])
        fit_rows.append({**meta, "sample": rec.sample_id, "method": "em", **common, **flags,
                         "stationarity_rule": "em_residual", "stop": None,
                         "n_iter": fit.n_iter, "n_evals": None, "grad_max": None, "em_residual": fit.residual,
                         "objective_kind": None, "objective": None, "objective_components": None,
                         "integration_check": None, "seconds": seconds})
    # `pi`: EM estimates, NaN where a sample has no reads; `pi_two_stage_input`: the matrix two_stage fitted to
    # (zero-read rows 1/K, which get weight N_s = 0).
    states["em"] = {"pi": torch.from_numpy(em_saved), "pi_two_stage_input": torch.from_numpy(em_pi.copy())}

    if n_reads.sum() == 0:
        # No reads in any sample: no joint fit is possible. Say so in a row instead of leaving the method absent.
        for method in methods:
            if method != "em":
                fit_rows.append({**meta, "sample": "", "method": method, **common, "finite": None,
                                 "stationary": None, "budget_exhausted": None, "converged_within_budget": False,
                                 "stationarity_rule": None, "nonfinite_seen": None, "stop": "no_reads",
                                 "n_iter": None, "n_evals": None, "grad_max": None, "em_residual": None,
                                 "objective_kind": None, "objective": None, "objective_components": None,
                                 "integration_check": None, "seconds": 0.0})
    else:
        packed = pack_gene(records)
        for method in methods:
            if method == "em":
                continue
            model = joint_model(TWO_STAGE_BASE.get(method, method), packed, s, init_seed)
            initial = _state_dict_copy(model)
            start = time.perf_counter()
            if method in TWO_STAGE_BASE:
                res = fit_two_stage(model, em_pi, n_reads, packed.time_index, s.lam, **lbfgs_budget(method, s))
                objective_kind, objective = "two_stage_F2", res.objective
            else:
                res = fit_joint(packed, model, s.lam, **lbfgs_budget(method, s))
                objective_kind, objective = "joint_F_norm", res.objective_normalized
            seconds = time.perf_counter() - start
            flags = verdict_flags(res.finite, res.converged, budget_exhausted(res.n_iter, res.n_evals, res.settings),
                                  res.nonfinite_seen)
            is_ode = isinstance(model, NeuralODETemporal)
            fit_rows.append({**meta, "sample": "", "method": method, **common, **flags,
                             "stationarity_rule": "tau_calibrated" if method in TAU_CALIBRATED else "tau_provisional",
                             "stop": res.inferred_stop_reason,
                             "n_iter": res.n_iter, "n_evals": res.n_evals, "grad_max": res.grad_max,
                             "em_residual": None, "objective_kind": objective_kind, "objective": objective,
                             "objective_components": res.objective_components,
                             "integration_check": "not_performed" if is_ode else None, "seconds": seconds})
            states[method] = {"initial_model": initial, "initial_u": torch.zeros(n_samples, k - 1, dtype=torch.float64),
                              "model": _state_dict_copy(model), "u": torch.from_numpy(res.u),
                              "z": torch.from_numpy(res.z), "pi": torch.from_numpy(res.pi),
                              "optimizer": res.optimizer_state, "lbfgs": res.settings,
                              "solver": model.solver_args if is_ode else None}
            for j, rec in enumerate(records):
                if rec.n_reads == 0:
                    continue
                estimates[method][j] = res.pi[j]
                statuses[method][j] = status_of(rec.n_reads, res.pi[j], flags["converged_within_budget"])

    sample_rows = []
    for j, rec in enumerate(records):
        for method in methods:
            pi_hat, status = estimates[method][j], statuses[method][j]
            ae = float(np.mean(np.abs(pi_hat - pi_true[j]))) if status in ("converged", "nonconverged") else None
            sample_rows.append({**meta, "sample": rec.sample_id, "method": method, "n_reads": rec.n_reads,
                                "status": status, "ae": ae})
    return sample_rows, fit_rows, states


@dataclass(frozen=True)
class GeneJob:
    """One gene of a (cell, seed) unit: its read records, true π_s, gene-level columns and neural init seed."""

    gene_id: str
    records: list[ReadLikelihoods]
    pi_true: np.ndarray
    meta: dict
    init_seed: int


def gene_jobs(sim: SimConfig, cell: str, seed: int) -> list[GeneJob]:
    """Simulate one (cell, seed) dataset and split it into one job per gene, in gene order."""
    records, _, truth = simulate(sim, seed)
    gene_index = {str(g): i for i, g in enumerate(truth["gene_id"])}
    sample_index = {str(x): i for i, x in enumerate(truth["sample_id"])}
    by_gene: dict[str, list[ReadLikelihoods]] = defaultdict(list)
    for rec in records:
        by_gene[rec.gene_id].append(rec)
    jobs = []
    for gene_id, group in by_gene.items():
        g = gene_index[gene_id]
        k = int(truth["n_isoforms"][g])
        pi_true = np.array([truth["pi_sample"][g, sample_index[rec.sample_id], :k] for rec in group])
        meta = {"cell": cell, "seed": seed, "gene": gene_id, "family": str(truth["family"][g]),
                "n_isoforms": k, "identifiable": not bool(truth["unidentifiable"][g])}
        jobs.append(GeneJob(gene_id, group, pi_true, meta, gene_init_seed(seed, g)))
    return jobs


def run_unit(sim: SimConfig, cell: str, seed: int, s: BenchmarkSettings,
             methods: tuple[str, ...] = METHODS) -> tuple[list[dict], list[dict]]:
    """Simulate one (cell, seed) dataset and fit every gene with every method."""
    sample_rows, fit_rows = [], []
    for job in gene_jobs(sim, cell, seed):
        rows, fits, _ = fit_gene(job.records, job.pi_true, job.meta, s, methods, job.init_seed)
        sample_rows += rows
        fit_rows += fits
    return sample_rows, fit_rows


def unit_stem(cell: str, seed: int, methods: tuple[str, ...]) -> str:
    return f"cell-{cell}_seed{seed}_{'-'.join(methods)}"


def _json_scalar(o):
    """numpy scalars become Python scalars; any other unknown type is an error, not a string."""
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def write_json(path: Path, obj: dict) -> None:
    """Write JSON through a temporary file, so an interrupted write leaves no partial file.

    Raises:
        TypeError: `obj` holds a value that is neither JSON nor a numpy scalar.
    """
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, default=_json_scalar))
    tmp.replace(path)


def write_states(path: Path, states: dict) -> None:
    """Write a gene's states with `torch.save` through a temporary file (no partial file on interruption)."""
    tmp = path.with_suffix(".pt.tmp")
    torch.save(states, tmp)
    tmp.replace(path)


def source_hash() -> str:
    """SHA-256 over the names and contents of the package's `.py` files (works without git, e.g. on the HPC)."""
    h = hashlib.sha256()
    for path in sorted(Path(__file__).parent.glob("*.py")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def run_identity(sim: SimConfig, cell: dict, seed: int, s: BenchmarkSettings, methods: tuple[str, ...]) -> dict:
    """Everything that decides a unit's fits: simulation, cell, seed, settings, methods, init scheme, source code
    and numerical library versions. Machine details are provenance, not identity. JSON-normalized, so it compares
    equal to a copy read back from a file."""
    identity = {"schema_version": SCHEMA_VERSION, "simulation": sim.to_dict(), "cell": dict(cell), "seed": seed,
                "settings": dataclasses.asdict(s), "methods": list(methods), "init_scheme": INIT_SCHEME,
                "source_sha256": source_hash(),
                "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
                             "torchdiffeq": torchdiffeq.__version__}}
    return json.loads(json.dumps(identity, sort_keys=True))


class RunIdentityError(ValueError):
    """A saved file belongs to a different run, or its run cannot be identified."""


def check_identity(found: dict | None, expected: dict, where: str) -> None:
    """Raise `RunIdentityError` unless `found` equals `expected`; the message names the differing parts.

    Raises:
        RunIdentityError: `found` is missing (a schema-v1 or foreign file) or differs from `expected`.
    """
    if found == expected:
        return
    if found is None:
        raise RunIdentityError(f"{where}: no run identity (schema v1 or foreign file); use a new output directory")
    differing = []
    for part in sorted(found.keys() | expected.keys()):
        a, b = found.get(part), expected.get(part)
        if a == b:
            continue
        if isinstance(a, dict) and isinstance(b, dict):
            differing += [f"{part}.{key}" for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)]
        else:
            differing.append(part)
    raise RunIdentityError(f"{where}: run identity differs in {differing}; use a new output directory")


def check_output_dir(out: Path) -> None:
    """Refuse an output folder that holds a unit file without a run identity (a schema-v1 run).

    Raises:
        RunIdentityError: a top-level `*.json` in `out` has no `identity`.
    """
    for path in sorted(out.glob("*.json")):
        if "identity" not in json.loads(path.read_text()):
            raise RunIdentityError(f"{path}: unit file without run identity (schema v1); use a new output directory")


def check_saved_unit(path: Path, identity: dict) -> None:
    """Check a finished unit before skipping it: same run identity, and every gene's state file present.

    Raises:
        RunIdentityError: another identity, or a missing `<stem>.genes/<gene>.pt`.
    """
    unit = json.loads(path.read_text())
    check_identity(unit.get("identity"), identity, str(path))
    genes_dir = path.with_suffix(".genes")
    missing = [gene for gene in unit["gene_provenance"] if not (genes_dir / f"{gene}.pt").exists()]
    if missing:
        raise RunIdentityError(f"{path}: state files missing for {len(missing)} genes (first: {missing[0]}) in "
                               f"{genes_dir}; rerun into a new output directory")


def fit_unit_checkpointed(sim: SimConfig, cell: dict, seed: int, s: BenchmarkSettings, methods: tuple[str, ...],
                          provenance: dict, out: Path) -> None:
    """Fit one (cell, seed) unit gene by gene and write the unit file once every gene is saved.

    Each gene goes to `<stem>.genes/<gene>.pt` (states) and then `<gene>.json` (rows, run identity, provenance)
    when it finishes. A rerun fits only the missing genes. A saved gene of another run identity, or one without
    its state file, stops the run. Each gene keeps the provenance of the run that fitted it.
    `seconds_total` is the sum of the gene fit times, so a resumed unit counts only the fits that ran.
    `cell` is the cell table from the config (its name, depth, ambiguity and replicate_sd).

    Raises:
        RunIdentityError: a saved unit or gene file does not match this run.
    """
    stem = unit_stem(cell["name"], seed, methods)
    identity = run_identity(sim, cell, seed, s, methods)
    unit_path = out / f"{stem}.json"
    if unit_path.exists():
        check_identity(json.loads(unit_path.read_text()).get("identity"), identity, str(unit_path))
    genes_dir = out / f"{stem}.genes"
    genes_dir.mkdir(exist_ok=True)
    jobs = gene_jobs(sim, cell["name"], seed)
    for n, job in enumerate(jobs, start=1):
        path = genes_dir / f"{job.gene_id}.json"
        state_path = genes_dir / f"{job.gene_id}.pt"
        if path.exists():
            check_identity(json.loads(path.read_text()).get("identity"), identity, str(path))
            if not state_path.exists():
                raise RunIdentityError(f"{state_path}: state file missing for a saved gene; use a new output directory")
            continue
        start = time.perf_counter()
        sample_rows, fit_rows, states = fit_gene(job.records, job.pi_true, job.meta, s, methods, job.init_seed)
        seconds = time.perf_counter() - start
        write_states(state_path, states)
        write_json(path, {"identity": identity, "provenance": provenance, "sample_rows": sample_rows,
                          "fit_rows": fit_rows, "seconds": seconds})
        print(f"{stem}: gene {n}/{len(jobs)} {job.gene_id} saved", flush=True)

    sample_rows, fit_rows, gene_provenance, seconds = [], [], {}, 0.0
    for job in jobs:
        gene = json.loads((genes_dir / f"{job.gene_id}.json").read_text())
        sample_rows += gene["sample_rows"]
        fit_rows += gene["fit_rows"]
        gene_provenance[job.gene_id] = gene["provenance"]
        seconds += gene["seconds"]
    unit = {"schema_version": SCHEMA_VERSION, "identity": identity, "cell": cell["name"], "seed": seed,
            "methods": list(methods), "seconds_total": seconds, "cell_settings": cell, "settings": dataclasses.asdict(s),
            "provenance": provenance, "gene_provenance": gene_provenance, "sample_rows": sample_rows,
            "fit_rows": fit_rows}
    write_json(unit_path, unit)
    print(f"wrote {unit_path.name}: {len(fit_rows)} fits, {seconds:.1f} s", flush=True)
