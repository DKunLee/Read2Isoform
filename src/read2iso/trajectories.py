"""Noise-free isoform-proportion trajectories for the M1 simulator (ROADMAP D2, M1; G6, G15).

Five families (constant, gradual, rapid, transient, gradual-crossing) from two generators, neither a
neural ODE. gradual-crossing is a clear crossing with a changed isoform ranking whose transition
covers a larger part of one sampling interval than rapid's:
- Generator A, logit space: z(t) = z0 + dz·s(t), π = softmax(z), with s a logistic step
  σ((t − center)/width) or a Gaussian bump exp(−(t − center)²/(2·width²)).
- Generator B, proportion space: π(t) = (1 − u(t))·p0 + u(t)·p1 with Dirichlet endpoints and u a
  cosine ramp or cosine bump over [center − width/2, center + width/2].

Main-set genes are accepted by rejection on π at the sampled times: every pairwise gap ≥ δ_sim,
plus a per-family template (`accepts_main`). Borderline genes are crossings accepted only when
some sign change has a gap below δ_sim on at least one side (`is_borderline`).
"""

from dataclasses import dataclass

import numpy as np

from read2iso.switches import count_switches, min_pairwise_gap, sign_changes, switch_labels

FAMILIES = ("constant", "gradual", "rapid", "transient", "gradual-crossing")
GENERATORS = ("A", "B")
DEFAULT_MAX_ATTEMPTS = 100_000


@dataclass(frozen=True)
class Trajectory:
    """One gene's noise-free trajectory.

    Attributes:
        family: One of FAMILIES. For borderline genes, the shape used ("gradual" or "rapid").
        generator: "A" (logit space) or "B" (proportion space).
        shape: "none", "step" or "bump".
        start: z0 (A) or p0 (B), shape (K,).
        end: dz (A) or p1 (B), shape (K,).
        center: Center of the step/bump in time units.
        width: Logistic scale or Gaussian SD (A); full ramp/bump span (B).
        borderline: True for the borderline stress set.
    """

    family: str
    generator: str
    shape: str
    start: np.ndarray
    end: np.ndarray
    center: float
    width: float
    borderline: bool = False

    @property
    def n_isoforms(self) -> int:
        return self.start.shape[0]

    def at(self, times) -> np.ndarray:
        """π at the given times, shape (T, K)."""
        t = np.asarray(times, dtype=np.float64)
        if self.generator == "A":
            z = (
                self.start[None, :]
                +
                _logit_weight(self.shape, t, self.center, self.width)[:, None]
                *
                self.end[None, :]
            )
            z -= z.max(axis=1, keepdims=True)
            e = np.exp(z)
            return e / e.sum(axis=1, keepdims=True)
        u = _cosine_weight(self.shape, t, self.center, self.width)[:, None]
        return (1.0 - u) * self.start[None, :] + u * self.end[None, :]


def _logit_weight(shape: str, t: np.ndarray, center: float, width: float) -> np.ndarray:
    if shape == "none":
        return np.zeros_like(t)
    x = (t - center) / width
    if shape == "step":
        return 0.5 * (1.0 + np.tanh(0.5 * x))  # logistic σ(x), stable for large |x|
    if shape == "bump":
        return np.exp(-0.5 * x**2)
    raise ValueError(f"unknown shape {shape!r}")


def _cosine_weight(shape: str, t: np.ndarray, center: float, width: float) -> np.ndarray:
    if shape == "none":
        return np.zeros_like(t)
    x = np.clip((t - (center - 0.5 * width)) / width, 0.0, 1.0)
    if shape == "step":
        return 0.5 * (1.0 - np.cos(np.pi * x))
    if shape == "bump":
        return 0.5 * (1.0 - np.cos(2.0 * np.pi * x))
    raise ValueError(f"unknown shape {shape!r}")


def _check_times(times) -> np.ndarray:
    t = np.asarray(times, dtype=np.float64)
    if t.ndim != 1 or t.size < 3 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("times must be ≥ 3 finite, strictly increasing values")
    return t


def _propose(rng: np.random.Generator, t: np.ndarray, k: int, shape_family: str,
             generator: str, separation: float | None = None) -> Trajectory:
    """Draw one candidate with the shape of `shape_family`; acceptance is decided elsewhere.

    With `separation` (main sets), each endpoint is drawn with all its own gaps ≥ separation;
    gradual endpoints share one isoform ranking, while rapid and gradual-crossing endpoints differ
    in ranking. Without
    it (borderline set), the two endpoints are independent draws.
    """
    t_min, t_max = t[0], t[-1]
    span = t_max - t_min
    if shape_family == "constant":
        shape, center, width = "none", 0.0, 1.0
    elif shape_family == "gradual":
        shape = "step"
        if generator == "A":
            center = rng.uniform(t_min + 0.3 * span, t_max - 0.3 * span)
            width = span * rng.uniform(0.15, 0.3)
        else:
            a = t_min + rng.uniform(0.0, 0.2) * span
            b = t_max - rng.uniform(0.0, 0.2) * span
            center, width = 0.5 * (a + b), b - a
    elif shape_family == "rapid":
        shape = "step"
        i = rng.integers(t.size - 1)
        gap = t[i + 1] - t[i]
        center = t[i] + rng.uniform(0.4, 0.6) * gap
        width = 0.05 * gap if generator == "A" else rng.uniform(0.2, 0.5) * gap
    elif shape_family == "gradual-crossing":
        # Clear crossing whose transition covers a larger part of one sampling interval than
        # rapid. A transition spanning several intervals would leave a neighbouring sample
        # within δ of the crossing, so the family would be rejected almost always.
        shape = "step"
        i = rng.integers(t.size - 1)
        gap = t[i + 1] - t[i]
        center = t[i] + rng.uniform(0.4, 0.6) * gap
        width = rng.uniform(0.3, 0.6) * gap if generator == "A" else rng.uniform(0.5, 1.0) * gap
    elif shape_family == "transient":
        shape = "bump"
        j = rng.integers(1, t.size - 1)
        local = min(t[j] - t[j - 1], t[j + 1] - t[j])
        center = t[j]
        width = rng.uniform(0.3, 0.5) * local if generator == "A" else (
            2.0 * rng.uniform(0.6, 1.0) * local
        )
    else:
        raise ValueError(f"unknown family {shape_family!r}")

    if generator not in GENERATORS:
        raise ValueError(f"unknown generator {generator!r}")
    if separation is None:
        start, end = _draw_endpoint(rng, k, generator), _draw_endpoint(rng, k, generator)
    else:
        start = _separated_endpoint(rng, k, generator, separation)
        end = _separated_endpoint(rng, k, generator, separation)
        if shape_family == "gradual":  # same isoform ranking at both ends
            end = np.sort(end)[np.argsort(np.argsort(start))]
        elif shape_family in ("rapid", "gradual-crossing"):  # ranking must change somewhere
            while np.array_equal(np.argsort(end), np.argsort(start)):
                end = _separated_endpoint(rng, k, generator, separation)
    if generator == "A":
        end = end - start  # stored as dz
    return Trajectory(shape_family, generator, shape, start, end, float(center), float(width))


def _draw_endpoint(rng: np.random.Generator, k: int, generator: str) -> np.ndarray:
    """z ~ N(0, 1.5²) for A (logits), p ~ Dirichlet(1) for B."""
    return rng.normal(0.0, 1.5, size=k) if generator == "A" else rng.dirichlet(np.ones(k))


def _endpoint_pi(x: np.ndarray, generator: str) -> np.ndarray:
    if generator == "B":
        return x
    e = np.exp(x - x.max())
    return e / e.sum()


def _separated_endpoint(rng: np.random.Generator, k: int, generator: str, separation: float,
                        max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> np.ndarray:
    """An endpoint whose own pairwise proportion gaps are all ≥ `separation`."""
    for _ in range(max_attempts):
        x = _draw_endpoint(rng, k, generator)
        if min_pairwise_gap(_endpoint_pi(x, generator)[None, :]) >= separation:
            return x
    raise RuntimeError(f"no endpoint with K={k} and gaps ≥ {separation} in {max_attempts}")


def accepts_main(traj: Trajectory, times, delta_sim: float) -> bool:
    """Main-set rule (M1 §Decisions) plus the family template, on π at the sampled times."""
    pi = traj.at(times)
    if min_pairwise_gap(pi) < delta_sim:
        return False
    n_switch = count_switches(pi, delta_sim)
    if traj.family == "constant":
        return n_switch == 0
    if traj.family == "gradual":
        return n_switch == 0 and np.max(np.abs(pi[-1] - pi[0])) >= delta_sim
    if traj.family in ("rapid", "gradual-crossing"):
        return n_switch >= 1
    if traj.family == "transient":
        return np.max(np.abs(pi - pi[0])) >= delta_sim
    raise ValueError(f"unknown family {traj.family!r}")


def is_borderline(traj: Trajectory, times, delta_sim: float) -> bool:
    """G15: some sign change has a gap below δ_sim on at least one side."""
    pi = traj.at(times)
    return bool(np.any(sign_changes(pi) & ~switch_labels(pi, delta_sim)))


def generate_main(rng: np.random.Generator, times, k: int, family: str, generator: str,
                  delta_sim: float, max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> Trajectory:
    """Draw candidates until one passes `accepts_main`.

    Raises:
        RuntimeError: No candidate was accepted within `max_attempts`.
    """
    t = _check_times(times)
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    for _ in range(max_attempts):
        traj = _propose(rng, t, k, family, generator, separation=delta_sim)
        if accepts_main(traj, t, delta_sim):
            return traj
    raise RuntimeError(
        f"no {family}/{generator} trajectory with K={k} accepted in {max_attempts} attempts"
    )


def generate_borderline(rng: np.random.Generator, times, k: int, generator: str,
                        delta_sim: float,
                        max_attempts: int = DEFAULT_MAX_ATTEMPTS) -> Trajectory:
    """Draw slow (gradual-shaped) or shallow (rapid-shaped) crossings until `is_borderline`.

    Raises:
        RuntimeError: No candidate was accepted within `max_attempts`.
    """
    t = _check_times(times)
    for _ in range(max_attempts):
        shape_family = "gradual" if rng.random() < 0.5 else "rapid"
        traj = _propose(rng, t, k, shape_family, generator)
        if is_borderline(traj, t, delta_sim):
            return Trajectory(traj.family, traj.generator, traj.shape, traj.start, traj.end,
                              traj.center, traj.width, borderline=True)
    raise RuntimeError(f"no borderline {generator} trajectory with K={k} in {max_attempts}")
