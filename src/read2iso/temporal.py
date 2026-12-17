"""Temporal models for the joint fit (M4; ROADMAP D11).

A temporal model gives one gene's logits z(t) ∈ R^{K−1} at that gene's unique sample times,
fixed when the model is built. The joint fit (`joint.py`) adds a deviation u_s per sample and
takes π_s = softmax([z(t_s) + u_s, 0]) (PROPOSAL.md §4.2). Parameters are float64.
"""

import numpy as np
import torch
from scipy.interpolate import BSpline
from torch import nn
from torchdiffeq import odeint

FIXED_STEP_METHODS = ("rk4", "euler", "midpoint")


class TemporalModel(nn.Module):
    """Interface for temporal models.

    Subclasses set `times` (unique, increasing) and `n_isoforms`, and implement `forward()`,
    which returns z with shape (len(times), n_isoforms − 1). `penalty()` is the model's own
    regularizer, added to the joint objective; it is 0 unless overridden.
    """

    times: np.ndarray
    n_isoforms: int

    def forward(self) -> torch.Tensor:
        raise NotImplementedError

    def penalty(self) -> torch.Tensor:
        return torch.zeros((), dtype=torch.float64)

    def set_logits(self, z) -> None:
        """Set the parameters so that `forward()` equals `z`, or its least-squares projection.

        Used for multi-start initial points (restarts.py). `z` has shape (len(times), K − 1).
        """
        raise NotImplementedError(f"{type(self).__name__} does not support starts from given logits")


def _check_logits(z, n_times: int, n_logits: int) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    if z.shape != (n_times, n_logits):
        raise ValueError(f"logits must have shape {(n_times, n_logits)}, got {z.shape}")
    if not np.all(np.isfinite(z)):
        raise ValueError("logits must be finite")
    return z


def _check_times(times) -> np.ndarray:
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size == 0:
        raise ValueError(f"times must be a non-empty 1-D array, got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("times must be finite")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")
    return t


def _check_isoforms(n_isoforms: int) -> int:
    if int(n_isoforms) != n_isoforms:
        raise ValueError(f"n_isoforms must be an integer, got {n_isoforms}")
    if n_isoforms < 2:
        raise ValueError(f"need at least 2 isoforms, got {n_isoforms}")
    return int(n_isoforms)


def spline_degree(n_times: int) -> int:
    """Degree min(3, T − 1) (G27). Raises for T < 2, where no spline is defined."""
    if n_times < 2:
        raise ValueError(f"a spline needs at least 2 time points, got {n_times}")
    return min(3, n_times - 1)


def bspline_basis(times, n_basis: int) -> np.ndarray:
    """B-spline design matrix B (T × n_basis) at the given times.

    Degree d = min(3, T − 1), clamped knots at the first and last time, and n_basis − d − 1
    interior knots at evenly spaced quantiles of the times. n_basis must lie in [d + 1, T];
    n_basis = T can represent any values at the times, smaller n_basis restricts them.

    Raises:
        ValueError: invalid times, n_basis out of range, or B not of full column rank.
    """
    t = _check_times(times)
    d = spline_degree(t.size)
    if not d + 1 <= n_basis <= t.size:
        raise ValueError(f"n_basis must be in [{d + 1}, {t.size}] for {t.size} times, got {n_basis}")
    n_interior = n_basis - d - 1
    interior = np.quantile(t, np.linspace(0.0, 1.0, n_interior + 2)[1:-1])
    knots = np.concatenate([np.full(d + 1, t[0]), interior, np.full(d + 1, t[-1])])
    basis = BSpline.design_matrix(t, knots, d).toarray()
    rank = np.linalg.matrix_rank(basis)
    if rank != n_basis:
        raise ValueError(f"B-spline design matrix has rank {rank} < n_basis = {n_basis}")
    return basis


class SplineTemporal(TemporalModel):
    """Regression B-spline z(t) = B(t) C, C ∈ R^{n_basis × (K−1)}, no coefficient penalty (D11).

    `n_basis` sets flexibility: T − n_basis linear restrictions per logit coordinate at the
    observed times. It does not guarantee smoothness between them or prevent overshoot.
    """

    def __init__(self, times, n_isoforms: int, n_basis: int) -> None:
        super().__init__()
        self.times = _check_times(times)
        self.n_isoforms = _check_isoforms(n_isoforms)
        self.degree = spline_degree(self.times.size)
        self.register_buffer("basis", torch.from_numpy(bspline_basis(self.times, n_basis)))
        self.coef = nn.Parameter(torch.zeros(n_basis, self.n_isoforms - 1, dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        return self.basis @ self.coef

    def set_logits(self, z) -> None:
        """Least-squares projection of `z` onto the spline basis (exact when n_basis = T)."""
        target = _check_logits(z, self.times.size, self.n_isoforms - 1)
        coef = np.linalg.lstsq(self.basis.numpy(), target, rcond=None)[0]
        with torch.no_grad():
            self.coef.copy_(torch.from_numpy(coef))


class ReplicateSharing(TemporalModel):
    """One free z per time point, no temporal coupling (D11, G29)."""

    def __init__(self, times, n_isoforms: int) -> None:
        super().__init__()
        self.times = _check_times(times)
        self.n_isoforms = _check_isoforms(n_isoforms)
        self.z = nn.Parameter(torch.zeros(self.times.size, self.n_isoforms - 1, dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        return self.z

    def set_logits(self, z) -> None:
        target = _check_logits(z, self.times.size, self.n_isoforms - 1)
        with torch.no_grad():
            self.z.copy_(torch.from_numpy(target))


class VectorField(nn.Module):
    """f(t, z) = MLP([z, t]) for the neural ODE. The last layer starts at zero (f = 0 at start)."""

    def __init__(self, n_logits: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_logits + 1, hidden, dtype=torch.float64), nn.Tanh(),
            nn.Linear(hidden, hidden, dtype=torch.float64), nn.Tanh(),
            nn.Linear(hidden, n_logits, dtype=torch.float64),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([z, t.reshape(1)]))


class NeuralODETemporal(TemporalModel):
    """Neural ODE: dz/dt = f(t, z) with z(t_0) = z0 free, solved with torchdiffeq (D4 base model).

    The penalty is γ‖φ‖² over the vector field's parameters φ (D11, D4). `solver` is "dopri5" (adaptive,
    uses rtol and atol) or a fixed-step method ("rk4", "euler", "midpoint", uses `step_size`).

    `set_logits` sets z0 to the target at the first time only. The vector field stays at its start
    (f = 0), so the start is a constant trajectory. Later times are not matched; the optimizer moves them.
    """

    def __init__(self, times, n_isoforms: int, hidden: int, gamma: float, solver: str = "dopri5",
                 rtol: float = 1e-6, atol: float = 1e-8, step_size: float | None = None) -> None:
        super().__init__()
        self.times = _check_times(times)
        self.n_isoforms = _check_isoforms(n_isoforms)
        if not (np.isfinite(gamma) and gamma >= 0):
            raise ValueError(f"γ must be finite and ≥ 0, got {gamma}")
        if solver in FIXED_STEP_METHODS:
            if step_size is None or step_size <= 0:
                raise ValueError(f"fixed-step solver {solver!r} needs step_size > 0")
            self.solver_args = {"method": solver, "options": {"step_size": step_size}}
        elif solver == "dopri5":
            self.solver_args = {"method": solver, "rtol": rtol, "atol": atol}
        else:
            raise ValueError(f"unknown solver {solver!r}")
        self.gamma = float(gamma)
        self.field = VectorField(self.n_isoforms - 1, hidden)
        self.z0 = nn.Parameter(torch.zeros(self.n_isoforms - 1, dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        t = torch.as_tensor(self.times, dtype=torch.float64)
        return odeint(self.field, self.z0, t, **self.solver_args)

    def penalty(self) -> torch.Tensor:
        return self.gamma * sum((p**2).sum() for p in self.field.parameters())

    def set_logits(self, z) -> None:
        target = _check_logits(z, self.times.size, self.n_isoforms - 1)
        with torch.no_grad():
            self.z0.copy_(torch.from_numpy(target[0].copy()))


class GPTemporal(TemporalModel):
    """GP MAP: each logit coordinate has a GP prior with squared-exponential kernel (D11, G28).

    Prior: z_k ~ GP(0, σ_f² exp(−(t − t')²/(2ℓ²))) on the sample times, independently for each k. The
    penalty is the negative log prior up to a constant, ½ zᵀ K⁻¹ z per coordinate. Lengthscale ℓ is
    fixed per tuning config (D10); it has no default.
    """

    def __init__(self, times, n_isoforms: int, lengthscale: float, sigma_f: float = 1.0,
                 jitter: float = 1e-8) -> None:
        super().__init__()
        self.times = _check_times(times)
        self.n_isoforms = _check_isoforms(n_isoforms)
        if not (np.isfinite(lengthscale) and lengthscale > 0):
            raise ValueError(f"lengthscale must be finite and > 0, got {lengthscale}")
        if not (np.isfinite(sigma_f) and sigma_f > 0):
            raise ValueError(f"sigma_f must be finite and > 0, got {sigma_f}")
        d = self.times[:, None] - self.times[None, :]
        cov = sigma_f**2 * np.exp(-0.5 * (d / lengthscale) ** 2) + jitter * np.eye(self.times.size)
        self.register_buffer("cov_inv_half", torch.from_numpy(np.linalg.inv(np.linalg.cholesky(cov))))
        self.z = nn.Parameter(torch.zeros(self.times.size, self.n_isoforms - 1, dtype=torch.float64))

    def forward(self) -> torch.Tensor:
        return self.z

    def penalty(self) -> torch.Tensor:
        whitened = self.cov_inv_half @ self.z  # L⁻¹ z, so ‖L⁻¹ z‖² = zᵀ K⁻¹ z for each coordinate
        return 0.5 * (whitened**2).sum()

    def set_logits(self, z) -> None:
        target = _check_logits(z, self.times.size, self.n_isoforms - 1)
        with torch.no_grad():
            self.z.copy_(torch.from_numpy(target))
