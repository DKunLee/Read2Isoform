"""Joint fit of one gene's samples: a temporal model plus sample deviations (M4; PROPOSAL.md §4.3).

Model: π_s = softmax([z(t_s) + u_s, 0]) with z from a `TemporalModel` and u_s ∈ R^{K−1}.
Objective, minimized by L-BFGS in float64:

    F = −Σ_s Σ_r log Σ_k π_sk a_rk + λ Σ_s u_sᵀ M u_s + model.penalty(),  M = I_{K−1} − 11ᵀ/K.

u_sᵀ M u_s = Σ_k (w_k − w̄)² with w = [u_s, 0], so the penalty does not depend on which isoform
is the reference. λ is a tuned strength; λ = 1/(2σ²) matches the simulator's prior for ordinary
samples (replicate SD σ) up to a constant. The likelihood is evaluated as
logsumexp_k(log a_rk + log π_sk) with log 0 = −inf, so zero likelihoods stay impossible and no
epsilon is added.

Per-read constants are removed before optimizing. With c_r = max_k log a_rk and
C_s = Σ_{r∈s} c_r, the optimizer sees only the normalized objective F_norm (log a_rk − c_r in
place of log a_rk), which has the same dependence on the parameters. Reported values are in the
original units: ℓ_s = ℓ_s,norm + C_s and F = F_norm − Σ_s C_s.

Convergence is judged after the optimizer returns, from F and ∇F recomputed at the final
parameters: `converged` means both are finite and max|∇F| ≤ GRAD_PER_READ_TOL·max(1, N), N the
gene's total reads. It is numerical stationarity, not a global optimum, and it does not depend on
likelihood constants. Why L-BFGS returned is reported separately and is inferred (see
`fit_joint`).
"""

import copy
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from read2iso.likelihoods import ReadLikelihoods
from read2iso.temporal import TemporalModel

# τ = 1e-7: 13× above every verified-good interior fit (max 7.6e-9 per read) and 44× below every
# deliberately truncated fit (min 4.4e-6) (.harness/plans/roadmap/evidence/07-tau-calibration.txt).
GRAD_PER_READ_TOL = 1e-7
# tolerance_grad is L-BFGS's own stop and is kept tiny so it runs until F stops changing in
# float64; the converged verdict uses GRAD_PER_READ_TOL. A loose internal stop ended fits early
# (λ = 0 gap to EM up to 4.5e-5 at depth 1000).
DEFAULT_LBFGS = {
    "lr": 1.0,
    "max_iter": 5000,
    "max_eval": 6250,
    "tolerance_grad": 1e-9,
    "tolerance_change": 1e-14,
    "history_size": 20,
    "line_search_fn": "strong_wolfe",
}


@dataclass(frozen=True)
class PackedGene:
    """One gene's reads in dense form, ready for the joint objective.

    Attributes:
        gene_id: Gene identifier.
        sample_ids: Sample ids, in input order.
        times: Unique sample times, increasing, shape (T,).
        time_index: Index into `times` for each sample, shape (S,).
        n_reads: Reads per sample, shape (S,).
        n_isoforms: K.
        log_a: Normalized log-likelihoods log a_rk − c_r (−inf where a_rk = 0; each row's
            maximum is 0), shape (N, K), float64.
        log_a_max: c_r = max_k log a_rk for every read, shape (N,), float64.
        read_sample: Sample index of every read, shape (N,).
    """

    gene_id: str
    sample_ids: tuple[str, ...]
    times: np.ndarray
    time_index: np.ndarray
    n_reads: np.ndarray
    n_isoforms: int
    log_a: torch.Tensor
    log_a_max: torch.Tensor
    read_sample: torch.Tensor


def pack_gene(records: Sequence[ReadLikelihoods]) -> PackedGene:
    """Stack one gene's records into dense log-likelihoods with a read → sample index.

    Raises:
        ValueError: no records, more than one gene, differing K, K < 2, duplicate sample ids,
            or no reads in any sample.
    """
    if not records:
        raise ValueError("no records")
    gene_ids = {rec.gene_id for rec in records}
    if len(gene_ids) != 1:
        raise ValueError(f"records from more than one gene: {sorted(gene_ids)}")
    ks = {rec.n_isoforms for rec in records}
    if len(ks) != 1:
        raise ValueError(f"records disagree on K: {sorted(ks)}")
    if min(ks) < 2:
        raise ValueError("need at least 2 isoforms: with K = 1 there is nothing to estimate")
    sample_ids = tuple(rec.sample_id for rec in records)
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("duplicate sample ids")
    n_reads = np.array([rec.n_reads for rec in records], dtype=np.int64)
    if n_reads.sum() == 0:
        raise ValueError("no reads in any sample: the gene has no estimate")

    sample_times = np.array([rec.time for rec in records], dtype=np.float64)
    times = np.unique(sample_times)
    with np.errstate(divide="ignore"):
        log_a = np.log(np.concatenate([rec.a.toarray() for rec in records], axis=0))
    log_a_max = log_a.max(axis=1)  # finite: every read has a positive entry
    return PackedGene(
        gene_id=records[0].gene_id,
        sample_ids=sample_ids,
        times=times,
        time_index=np.searchsorted(times, sample_times),
        n_reads=n_reads,
        n_isoforms=ks.pop(),
        log_a=torch.from_numpy(log_a - log_a_max[:, None]),
        log_a_max=torch.from_numpy(log_a_max),
        read_sample=torch.from_numpy(np.repeat(np.arange(len(records)), n_reads)),
    )


class JointObjective(nn.Module):
    """F_norm for one gene as a module whose parameters are the temporal model's and u.

    Holding everything in one module lets callers treat all free parameters together (the
    optimizer here; `torch.func.functional_call` for gradient checks). `forward()` and
    `loglik_per_sample()` are in normalized units; `loglik_offset` (C_s per sample) and
    `objective_offset` (−Σ_s C_s) convert them: ℓ_s = ℓ_s,norm + C_s, F = F_norm + objective_offset.
    """

    def __init__(self, packed: PackedGene, model: TemporalModel, lam: float) -> None:
        super().__init__()
        if not np.isfinite(lam) or lam < 0:
            raise ValueError(f"λ must be finite and ≥ 0, got {lam}")
        if not np.array_equal(model.times, packed.times):
            raise ValueError("the temporal model's times differ from the gene's unique sample times")
        if model.n_isoforms != packed.n_isoforms:
            raise ValueError(f"the temporal model has K = {model.n_isoforms}, the gene has K = {packed.n_isoforms}")
        if any(p.dtype != torch.float64 for p in model.parameters()):
            raise ValueError("temporal model parameters must be float64")
        self.model = model
        self.lam = float(lam)
        n_samples = len(packed.sample_ids)
        self.u = nn.Parameter(torch.zeros(n_samples, packed.n_isoforms - 1, dtype=torch.float64))
        self.register_buffer("log_a", packed.log_a)
        self.register_buffer("read_sample", packed.read_sample)
        self.register_buffer("time_index", torch.from_numpy(packed.time_index))
        loglik_offset = torch.zeros(n_samples, dtype=torch.float64).index_add(0, packed.read_sample, packed.log_a_max)
        self.register_buffer("loglik_offset", loglik_offset)
        self.objective_offset = -float(loglik_offset.sum())

    def log_pi(self) -> torch.Tensor:
        """log π_s for every sample, shape (S, K)."""
        eta = self.model()[self.time_index] + self.u
        logits = torch.cat([eta, torch.zeros(eta.shape[0], 1, dtype=eta.dtype)], dim=1)
        return torch.log_softmax(logits, dim=1)

    def loglik_per_sample(self) -> torch.Tensor:
        """ℓ_s,norm = Σ_{r∈R_s} log Σ_k π_sk a_rk e^{−c_r}, shape (S,); 0 for a sample without reads."""
        per_read = torch.logsumexp(self.log_a + self.log_pi()[self.read_sample], dim=1)
        return torch.zeros(self.u.shape[0], dtype=per_read.dtype).index_add(0, self.read_sample, per_read)

    def deviation_penalty(self) -> torch.Tensor:
        """λ Σ_s u_sᵀ M u_s, computed as λ Σ_s Σ_k (w_sk − w̄_s)² with w_s = [u_s, 0]."""
        w = torch.cat([self.u, torch.zeros(self.u.shape[0], 1, dtype=self.u.dtype)], dim=1)
        return self.lam * ((w - w.mean(dim=1, keepdim=True)) ** 2).sum()

    def components(self) -> dict[str, torch.Tensor]:
        """The terms of F_norm: −Σ_s ℓ_s,norm, the deviation penalty and the model penalty."""
        return {"neg_loglik_norm": -self.loglik_per_sample().sum(), "deviation_penalty": self.deviation_penalty(),
                "model_penalty": self.model.penalty()}

    def forward(self) -> torch.Tensor:
        """F_norm; the objective the optimizer sees."""
        c = self.components()
        return c["neg_loglik_norm"] + c["deviation_penalty"] + c["model_penalty"]


@dataclass(frozen=True)
class JointResult:
    """Outcome of one joint fit.

    Attributes:
        gene_id: Gene identifier.
        sample_ids: Sample ids, in input order.
        pi: π_s per sample, shape (S, K).
        u: Sample deviations, shape (S, K−1).
        z: Temporal logits at the unique times, shape (T, K−1).
        loglik_per_sample: ℓ_s at `pi`, original units, shape (S,).
        objective: F at the final parameters, original units (F_norm + objective_offset).
        objective_normalized: F_norm at the final parameters (what the optimizer minimized).
        grad_max: max|∇F| recomputed at the final parameters (the same for F and F_norm).
        n_reads_total: N, the gene's total reads.
        converged: `finite` and `grad_max` ≤ GRAD_PER_READ_TOL·max(1, N). Stationarity of the final
            point only; not a global optimum.
        inferred_stop_reason: why L-BFGS returned, inferred because torch reports no reason. First
            match in this order: "not_started" (F or ∇F not finite at the start; L-BFGS not run),
            "iter_budget" (n_iter ≥ max_iter), "eval_budget" (n_evals ≥ max_eval),
            "gradient_tol" (final grad_max ≤ L-BFGS's tolerance_grad), "small_change" (any other
            stop: loss change, step size or directional derivative below tolerance_change).
            When several conditions hold at once this need not be the branch L-BFGS took.
        finite: F and ∇F are finite at the final parameters.
        nonfinite_seen: some objective or gradient evaluation during the fit (including the start)
            was not finite, even if the final point is finite.
        n_iter: L-BFGS iterations.
        n_evals: Objective evaluations.
        zero_read: True for samples without reads; their u_s stays 0, so π_s = softmax([z(t_s), 0]).
        settings: The L-BFGS settings used, plus `grad_per_read_tol`.
        objective_components: The terms of F_norm at the final parameters (`JointObjective.components`).
        optimizer_state: The L-BFGS `state_dict()` after the run (empty when L-BFGS was not run).
    """

    gene_id: str
    sample_ids: tuple[str, ...]
    pi: np.ndarray
    u: np.ndarray
    z: np.ndarray
    loglik_per_sample: np.ndarray
    objective: float
    objective_normalized: float
    grad_max: float
    n_reads_total: int
    converged: bool
    inferred_stop_reason: str
    finite: bool
    nonfinite_seen: bool
    n_iter: int
    n_evals: int
    zero_read: np.ndarray
    settings: dict
    objective_components: dict
    optimizer_state: dict


def budget_exhausted(n_iter: int, n_evals: int, settings: dict) -> bool:
    """L-BFGS used its iteration or evaluation budget (`settings` holds `max_iter` and `max_eval`)."""
    return n_iter >= settings["max_iter"] or n_evals >= settings["max_eval"]


def inferred_stop_reason(started: bool, grad_max: float, n_iter: int, n_evals: int, settings: dict) -> str:
    if not started:
        return "not_started"
    if n_iter >= settings["max_iter"]:
        return "iter_budget"
    if n_evals >= settings["max_eval"]:
        return "eval_budget"
    if grad_max <= settings["tolerance_grad"]:
        return "gradient_tol"
    return "small_change"


def value_and_grad_max(objective: nn.Module, params: list[nn.Parameter]) -> tuple[float, float]:
    """The objective and max|∇| over all parameters at their current values (NaN propagates)."""
    value = objective()
    grads = torch.autograd.grad(value, params, allow_unused=True)
    grads = [torch.zeros_like(p) if g is None else g for p, g in zip(params, grads, strict=True)]
    return float(value.detach()), float(torch.cat([g.reshape(-1) for g in grads]).abs().max())


@dataclass(frozen=True)
class LbfgsRun:
    """One L-BFGS run on an objective module, reported the same way for the joint and two-stage fits.

    Attributes:
        started: The objective and its gradient were finite at the start, so L-BFGS ran.
        nonfinite_seen: Some evaluation, including the start, was not finite.
        n_iter: L-BFGS iterations.
        n_evals: Objective evaluations.
        value: The objective at the final parameters.
        grad_max: max|∇| at the final parameters, recomputed (NaN propagates).
        finite: `value` and `grad_max` are finite.
        settings: The L-BFGS settings used.
        optimizer_state: The L-BFGS `state_dict()` after the run (empty when not started).
    """

    started: bool
    nonfinite_seen: bool
    n_iter: int
    n_evals: int
    value: float
    grad_max: float
    finite: bool
    settings: dict
    optimizer_state: dict


def run_lbfgs(objective: nn.Module, **lbfgs) -> LbfgsRun:
    """Minimize `objective()` over its parameters in place with L-BFGS; skip the run if the start is not finite.

    Raises:
        ValueError: an unknown L-BFGS setting.
    """
    unknown = set(lbfgs) - set(DEFAULT_LBFGS)
    if unknown:
        raise ValueError(f"unknown L-BFGS settings: {sorted(unknown)}")
    params = list(objective.parameters())
    settings = {**DEFAULT_LBFGS, **lbfgs}

    start_value, start_grad_max = value_and_grad_max(objective, params)
    started = bool(np.isfinite(start_value) and np.isfinite(start_grad_max))
    nonfinite_seen = not started
    n_iter = n_evals = 0
    optimizer_state: dict = {}
    if started:
        optimizer = torch.optim.LBFGS(params, **settings)

        def closure():
            nonlocal nonfinite_seen
            optimizer.zero_grad()
            value = objective()
            value.backward()
            grads_finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in params)
            if not (bool(torch.isfinite(value)) and grads_finite):
                nonfinite_seen = True
            return value

        optimizer.step(closure)
        state = optimizer.state[params[0]]
        n_iter, n_evals = int(state.get("n_iter", 0)), int(state.get("func_evals", 0))
        optimizer_state = copy.deepcopy(optimizer.state_dict())

    value, grad_max = value_and_grad_max(objective, params)
    return LbfgsRun(started=started, nonfinite_seen=nonfinite_seen, n_iter=n_iter, n_evals=n_evals, value=value,
                    grad_max=grad_max, finite=bool(np.isfinite(value) and np.isfinite(grad_max)), settings=settings,
                    optimizer_state=optimizer_state)


def fit_joint(packed: PackedGene, model: TemporalModel, lam: float, **lbfgs) -> JointResult:
    """Fit the temporal model and the deviations u jointly, starting from u = 0.

    The model is fitted in place, starting from its current parameters (zero at construction
    for both M4 models, so z = 0).

    Args:
        packed: The gene, from `pack_gene`.
        model: Temporal model built on `packed.times` and `packed.n_isoforms`, float64.
        lam: Deviation penalty strength λ ≥ 0.
        **lbfgs: Overrides of `DEFAULT_LBFGS` (e.g. `max_iter`, `max_eval`). These change how
            L-BFGS runs, never the converged verdict, which always uses `GRAD_PER_READ_TOL`.

    Returns:
        The fit. `converged` is False when the final point is not finite or max|∇F| >
        GRAD_PER_READ_TOL·max(1, N), whatever the reason L-BFGS stopped. L-BFGS is not run when
        F or ∇F is not finite at the start.

    Raises:
        ValueError: invalid λ, an unknown L-BFGS setting, or a model that does not match the gene.
    """
    joint = JointObjective(packed, model, lam)
    run = run_lbfgs(joint, **lbfgs)
    n_reads_total = int(packed.n_reads.sum())
    converged = run.finite and run.grad_max <= GRAD_PER_READ_TOL * max(1, n_reads_total)
    settings = {**run.settings, "grad_per_read_tol": GRAD_PER_READ_TOL}
    with torch.no_grad():
        pi = joint.log_pi().exp().numpy()
        loglik = (joint.loglik_per_sample() + joint.loglik_offset).numpy()
        z = model().numpy()
        components = {name: float(term) for name, term in joint.components().items()}
    return JointResult(
        gene_id=packed.gene_id,
        sample_ids=packed.sample_ids,
        pi=pi,
        u=joint.u.detach().numpy().copy(),
        z=z.copy(),
        loglik_per_sample=loglik,
        objective=run.value + joint.objective_offset,
        objective_normalized=run.value,
        grad_max=run.grad_max,
        n_reads_total=n_reads_total,
        converged=converged,
        inferred_stop_reason=inferred_stop_reason(run.started, run.grad_max, run.n_iter, run.n_evals, settings),
        finite=run.finite,
        nonfinite_seen=run.nonfinite_seen,
        n_iter=run.n_iter,
        n_evals=run.n_evals,
        zero_read=packed.n_reads == 0,
        settings=settings,
        objective_components=components,
        optimizer_state=run.optimizer_state,
    )
