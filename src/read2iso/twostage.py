"""Two-stage baseline (M5; ROADMAP D11, G16): fit the temporal model to the per-sample EM estimates.

Stage 1 is per-sample EM (`em.py`), giving π̂ᴱᴹ_s for each sample with reads. Stage 2 fits the same model
class as the joint method (same λ, same penalties, same budget) by maximizing

    Σ_s Σ_k N_s · π̂ᴱᴹ_sk · log π_sk,   with π_s = softmax([z(t_s) + u_s, 0]),

which is minimized as F₂ = −Σ_s N_s Σ_k π̂ᴱᴹ_sk log π_sk + λ Σ_s u_sᵀ M u_s + model.penalty(). Samples without
reads have weight N_s = 0 and do not enter the objective. The verdict uses the same per-read τ as the joint
fit (`joint.GRAD_PER_READ_TOL`), with N = Σ_s N_s.
"""

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from read2iso.joint import GRAD_PER_READ_TOL, inferred_stop_reason, run_lbfgs
from read2iso.temporal import TemporalModel


class TwoStageObjective(nn.Module):
    """F₂ for one gene: the temporal model's parameters and the sample deviations u."""

    def __init__(self, model: TemporalModel, em_pi: np.ndarray, n_reads: np.ndarray,
                 time_index: np.ndarray, lam: float) -> None:
        super().__init__()
        if not np.isfinite(lam) or lam < 0:
            raise ValueError(f"λ must be finite and ≥ 0, got {lam}")
        if em_pi.shape[0] != n_reads.size or time_index.size != n_reads.size:
            raise ValueError("em_pi, n_reads and time_index must have one row per sample")
        if np.any(n_reads < 0) or np.any(~np.isfinite(em_pi)):
            raise ValueError("n_reads must be ≥ 0 and em_pi finite")
        if np.any(time_index < 0) or np.any(time_index >= len(model.times)):
            raise ValueError(f"time_index must index the model's {len(model.times)} times")
        if em_pi.shape[1] != model.n_isoforms:
            raise ValueError(f"em_pi has K = {em_pi.shape[1]}, the model has K = {model.n_isoforms}")
        if any(p.dtype != torch.float64 for p in model.parameters()):
            raise ValueError("temporal model parameters must be float64")
        self.model = model
        self.lam = float(lam)
        n_samples = n_reads.size
        self.u = nn.Parameter(torch.zeros(n_samples, model.n_isoforms - 1, dtype=torch.float64))
        self.register_buffer("em_pi", torch.from_numpy(np.asarray(em_pi, dtype=np.float64)))
        self.register_buffer("weights", torch.from_numpy(np.asarray(n_reads, dtype=np.float64)))
        self.register_buffer("time_index", torch.from_numpy(np.asarray(time_index, dtype=np.int64)))

    def log_pi(self) -> torch.Tensor:
        eta = self.model()[self.time_index] + self.u
        logits = torch.cat([eta, torch.zeros(eta.shape[0], 1, dtype=eta.dtype)], dim=1)
        return torch.log_softmax(logits, dim=1)

    def components(self) -> dict[str, torch.Tensor]:
        """The terms of F₂: the weighted cross-entropy, the deviation penalty and the model penalty."""
        cross_entropy = -(self.weights[:, None] * self.em_pi * self.log_pi()).sum()
        w = torch.cat([self.u, torch.zeros(self.u.shape[0], 1, dtype=self.u.dtype)], dim=1)
        penalty = self.lam * ((w - w.mean(dim=1, keepdim=True)) ** 2).sum()
        return {"cross_entropy": cross_entropy, "deviation_penalty": penalty, "model_penalty": self.model.penalty()}

    def forward(self) -> torch.Tensor:
        c = self.components()
        return c["cross_entropy"] + c["deviation_penalty"] + c["model_penalty"]


@dataclass(frozen=True)
class TwoStageResult:
    """Outcome of one two-stage fit.

    Attributes:
        pi: π_s per sample, shape (S, K).
        u: Sample deviations, shape (S, K−1).
        z: Temporal logits at the unique times, shape (T, K−1).
        objective: F₂ at the final parameters.
        grad_max: max|∇F₂| over all parameters at the final parameters (NaN propagates).
        n_reads_total: N = Σ_s N_s.
        converged: finite and grad_max ≤ GRAD_PER_READ_TOL·max(1, N).
        finite: F₂ and ∇F₂ are finite at the final parameters.
        nonfinite_seen: some evaluation during the fit (including the start) was not finite.
        inferred_stop_reason: as in `joint.JointResult` ("not_started" when F₂ or ∇F₂ is not finite at
            the start; L-BFGS is then not run).
        n_iter: L-BFGS iterations.
        n_evals: Objective evaluations.
        settings: The L-BFGS settings used, plus `grad_per_read_tol`.
        objective_components: The terms of F₂ at the final parameters (`TwoStageObjective.components`).
        optimizer_state: The L-BFGS `state_dict()` after the run (empty when L-BFGS was not run).
    """

    pi: np.ndarray
    u: np.ndarray
    z: np.ndarray
    objective: float
    grad_max: float
    n_reads_total: int
    converged: bool
    finite: bool
    nonfinite_seen: bool
    inferred_stop_reason: str
    n_iter: int
    n_evals: int
    settings: dict
    objective_components: dict
    optimizer_state: dict


def fit_two_stage(model: TemporalModel, em_pi: np.ndarray, n_reads: np.ndarray, time_index: np.ndarray,
                  lam: float, **lbfgs) -> TwoStageResult:
    """Fit the model and u by minimizing F₂ with L-BFGS, starting from u = 0 and the model's state.

    Args:
        model: Temporal model, float64, with times equal to the gene's unique sample times.
        em_pi: Per-sample EM estimates, shape (S, K). Rows of zero-read samples are ignored.
        n_reads: Reads per sample, shape (S,).
        time_index: Index into `model.times` for each sample, shape (S,).
        lam: Deviation penalty strength λ ≥ 0.
        **lbfgs: Overrides of `joint.DEFAULT_LBFGS`.

    Returns:
        The fit, with the same diagnostics as `joint.fit_joint` (shared `joint.run_lbfgs`). L-BFGS is not run
        when F₂ or ∇F₂ is not finite at the start.

    Raises:
        ValueError: invalid inputs or unknown L-BFGS settings.
    """
    objective = TwoStageObjective(model, em_pi, n_reads, time_index, lam)
    run = run_lbfgs(objective, **lbfgs)
    n_total = int(np.sum(n_reads))
    settings = {**run.settings, "grad_per_read_tol": GRAD_PER_READ_TOL}
    with torch.no_grad():
        pi = objective.log_pi().exp().numpy()
        z = model().numpy()
        components = {name: float(term) for name, term in objective.components().items()}
    return TwoStageResult(
        pi=pi,
        u=objective.u.detach().numpy().copy(),
        z=z.copy(),
        objective=run.value,
        grad_max=run.grad_max,
        n_reads_total=n_total,
        converged=run.finite and run.grad_max <= GRAD_PER_READ_TOL * max(1, n_total),
        finite=run.finite,
        nonfinite_seen=run.nonfinite_seen,
        inferred_stop_reason=inferred_stop_reason(run.started, run.grad_max, run.n_iter, run.n_evals, settings),
        n_iter=run.n_iter,
        n_evals=run.n_evals,
        settings=settings,
        objective_components=components,
        optimizer_state=run.optimizer_state,
    )
