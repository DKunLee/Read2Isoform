"""Likelihood-level simulator for M1 (ROADMAP M1; D2, D6; G6, G7, G15, G21).

For each gene: a noise-free trajectory π(t) (`trajectories.py`), per-sample truth
π_s = softmax(log π(t_s) + u_s) with u_s ~ N(0, σ_rep² I) (σ inflated in outlier samples, which
show sample composition deviating from the shared trajectory), a
read-class matrix P[c, k] = p(c | k), and reads drawn as k ~ π_s, c ~ P[:, k], with
a_rk = P[c_r, k]. All proportions are read-generation proportions (D6).

Read classes per gene with ambiguity α and all-compatible share w:
- one class unique to each isoform k, with p = 1 − α;
- one all-compatible class with p = α·w for every k (exactly uninformative);
- SHARED_CLASSES_PER_SUBSET classes for every isoform subset of size ≥ 2, splitting the
  remaining α(1 − w) of each isoform by its own Dirichlet(1) weights (unequal across k).
Classes with zero probability under every isoform are dropped. Genes drawn by
`unidentifiable_fraction` get one injected pair of identical columns (G21). A gene is flagged
unidentifiable when its final P has any identical column pair, injected or not (C9; e.g.
α = w = 1 makes every column identical).

Randomness: one seeded stream per (seed, gene, purpose), so changing depth or ambiguity leaves
trajectories and replicate noise unchanged.
"""

import itertools
import json
import subprocess
import tomllib
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods, save_dataset
from read2iso.switches import count_switches, min_pairwise_gap, switch_labels
from read2iso.trajectories import FAMILIES, GENERATORS, generate_borderline, generate_main

SHARED_CLASSES_PER_SUBSET = 2
_STREAM_GLOBAL, _STREAM_GENE = 0, 1
_TRAJECTORY, _CLASSES, _NOISE, _READS = 0, 1, 2, 3


@dataclass(frozen=True)
class SimConfig:
    """Simulator settings, read from the `[simulation]` table of a TOML file."""

    n_genes: int
    isoform_counts: tuple[int, ...]
    times: tuple[float, ...]
    replicates: int
    delta_sim: float
    depth: float
    ambiguity: float
    all_compatible_share: float
    replicate_sd: float
    outlier_fraction: float
    outlier_sd_scale: float
    unidentifiable_fraction: float
    borderline_fraction: float
    families: dict[str, float]
    generators: dict[str, float]

    def __post_init__(self) -> None:
        t = np.asarray(self.times, dtype=np.float64)
        checks = [
            (self.n_genes >= 1, "n_genes ≥ 1"),
            (len(self.isoform_counts) > 0 and all(k >= 2 for k in self.isoform_counts), "isoform_counts non-empty, each ≥ 2"),
            (t.size >= 3 and np.all(np.isfinite(t)) and np.all(np.diff(t) > 0), "times: ≥ 3 strictly increasing values"),
            (self.replicates >= 1, "replicates ≥ 1"),
            (0 < self.delta_sim < 1, "0 < delta_sim < 1"),
            (self.depth > 0, "depth > 0"),
            (0 <= self.ambiguity <= 1, "0 ≤ ambiguity ≤ 1"),
            (0 <= self.all_compatible_share <= 1, "0 ≤ all_compatible_share ≤ 1"),
            (self.replicate_sd >= 0, "replicate_sd ≥ 0"),
            (0 <= self.outlier_fraction <= 1, "0 ≤ outlier_fraction ≤ 1"),
            (self.outlier_sd_scale >= 1, "outlier_sd_scale ≥ 1"),
            (0 <= self.unidentifiable_fraction <= 1, "0 ≤ unidentifiable_fraction ≤ 1"),
            (0 <= self.borderline_fraction <= 1, "0 ≤ borderline_fraction ≤ 1"),
            (set(self.families) <= set(FAMILIES) and _valid_weights(self.families), f"families: non-negative weights over {FAMILIES}, positive sum"),
            (set(self.generators) <= set(GENERATORS) and _valid_weights(self.generators), f"generators: non-negative weights over {GENERATORS}, positive sum"),
        ]
        failed = [msg for ok, msg in checks if not ok]
        if failed:
            raise ValueError("invalid simulation config: " + "; ".join(failed))

    @classmethod
    def from_dict(cls, d: dict) -> "SimConfig":
        d = dict(d)
        d["isoform_counts"] = tuple(int(k) for k in d["isoform_counts"])
        d["times"] = tuple(float(t) for t in d["times"])
        d["families"] = {str(k): float(v) for k, v in d["families"].items()}
        d["generators"] = {str(k): float(v) for k, v in d["generators"].items()}
        return cls(**d)

    @classmethod
    def from_toml(cls, path: str | Path) -> "SimConfig":
        with open(path, "rb") as f:
            return cls.from_dict(tomllib.load(f)["simulation"])

    def to_dict(self) -> dict:
        d = asdict(self)
        d["isoform_counts"] = list(self.isoform_counts)
        d["times"] = list(self.times)
        return d


def _valid_weights(w: dict[str, float]) -> bool:
    return bool(w) and all(v >= 0 for v in w.values()) and sum(w.values()) > 0


def allocate(weights: dict[str, float], n: int, order: tuple[str, ...]) -> dict[str, int]:
    """Split n into integer counts proportional to weights (largest remainder; ties by order)."""
    keys = [k for k in order if weights.get(k, 0) > 0]
    total = sum(weights[k] for k in keys)
    exact = {k: n * weights[k] / total for k in keys}
    counts = {k: int(np.floor(exact[k])) for k in keys}
    by_remainder = sorted(keys, key=lambda k: (-(exact[k] - counts[k]), keys.index(k)))
    for k in by_remainder[: n - sum(counts.values())]:
        counts[k] += 1
    return {k: counts.get(k, 0) for k in order}


def _rng(seed: int, *path: int) -> np.random.Generator:
    return np.random.default_rng([seed, *path])


def _gene_roles(cfg: SimConfig, seed: int) -> list[tuple[str, str, bool]]:
    """(family, generator, borderline) per gene, counts fixed by the config, order shuffled."""
    n_border = int(round(cfg.borderline_fraction * cfg.n_genes))
    roles = []
    for gen, n in allocate(cfg.generators, n_border, GENERATORS).items():
        roles += [("borderline", gen, True)] * n
    for fam, n_fam in allocate(cfg.families, cfg.n_genes - n_border, FAMILIES).items():
        for gen, n in allocate(cfg.generators, n_fam, GENERATORS).items():
            roles += [(fam, gen, False)] * n
    order = _rng(seed, _STREAM_GLOBAL, 0).permutation(len(roles))
    return [roles[i] for i in order]


def class_matrix(rng: np.random.Generator, k: int, ambiguity: float,
                 all_compatible_share: float) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    """Read-class matrix P (C×K, columns sum to 1) and each class's isoform subset."""
    subsets = [(j,) for j in range(k)] + [tuple(range(k))]
    shared = [s for size in range(2, k + 1) for s in itertools.combinations(range(k), size)]
    subsets += [s for s in shared for _ in range(SHARED_CLASSES_PER_SUBSET)]
    p = np.zeros((len(subsets), k))
    for j in range(k):
        p[j, j] = 1.0 - ambiguity
        p[k, j] = ambiguity * all_compatible_share
        rows = [i for i in range(k + 1, len(subsets)) if j in subsets[i]]
        p[rows, j] = ambiguity * (1.0 - all_compatible_share) * rng.dirichlet(np.ones(len(rows)))
    return p, subsets


def _drop_empty_classes(p, subsets):
    keep = p.sum(axis=1) > 0
    return p[keep], [s for s, kept in zip(subsets, keep, strict=True) if kept]


def identical_column_pairs(p: np.ndarray) -> list[tuple[int, int]]:
    """All pairs (k, l), k < l, whose columns in P are exactly equal."""
    k = p.shape[1]
    return [(i, j) for i, j in itertools.combinations(range(k), 2) if np.array_equal(p[:, i], p[:, j])]


def per_sample_truth(pi_t: np.ndarray, u: np.ndarray) -> np.ndarray:
    """π_s = softmax(log π(t_s) + u_s), rows of pi_t already aligned to samples."""
    if np.any(pi_t <= 0):
        raise ValueError("trajectory has a zero proportion; log π is undefined")
    z = np.log(pi_t) + u
    z -= z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def _draw_reads(rng: np.random.Generator, pi_s: np.ndarray, p: np.ndarray,
                n_reads: int) -> sparse.csr_array:
    """k ~ π_s, c ~ P[:, k]; returns a with a_r = P[c_r, :] in random read order."""
    by_isoform = rng.multinomial(n_reads, pi_s)
    classes = []
    for j, n_j in enumerate(by_isoform):
        counts = rng.multinomial(n_j, p[:, j])
        classes.append(np.repeat(np.arange(p.shape[0]), counts))
    classes = rng.permutation(np.concatenate(classes))
    return sparse.csr_array(p[classes])


def _git_provenance() -> dict:
    repo = Path(__file__).resolve().parents[2]
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True)
    if head.returncode != 0:
        return {"git_commit": None, "git_commit_unavailable": head.stderr.strip().splitlines()[0]}
    status = subprocess.run(["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True)
    return {"git_commit": head.stdout.strip(), "git_dirty": bool(status.stdout.strip())}


def simulate(cfg: SimConfig, seed: int) -> tuple[list[ReadLikelihoods], dict, dict]:
    """Run the simulator.

    Returns:
        Likelihood records (gene-major, then sample order), the gene → K map, and the truth
        arrays (see `write_dataset` for their meaning).
    """
    times = np.asarray(cfg.times)
    n_t, n_rep, n_g = times.size, cfg.replicates, cfg.n_genes
    sample_time_index = np.repeat(np.arange(n_t), n_rep)
    sample_replicate = np.tile(np.arange(n_rep), n_t)
    sample_ids = [f"t{i}_r{r}" for i, r in zip(sample_time_index, sample_replicate, strict=True)]
    n_s = len(sample_ids)

    global_rng = _rng(seed, _STREAM_GLOBAL, 1)
    n_out = int(round(cfg.outlier_fraction * n_s))
    is_outlier = np.zeros(n_s, dtype=bool)
    is_outlier[global_rng.choice(n_s, size=n_out, replace=False)] = True
    n_injected = int(round(cfg.unidentifiable_fraction * n_g))
    injected_duplicate = np.zeros(n_g, dtype=bool)
    injected_duplicate[global_rng.choice(n_g, size=n_injected, replace=False)] = True

    roles = _gene_roles(cfg, seed)
    k_max = max(cfg.isoform_counts)
    n_classes_max = k_max + 1 + SHARED_CLASSES_PER_SUBSET * (2**k_max - k_max - 1)
    truth = {
        "times": times,
        "sample_id": np.array(sample_ids),
        "sample_time_index": sample_time_index,
        "sample_replicate": sample_replicate,
        "sample_is_outlier": is_outlier,
        "gene_id": np.array([f"g{g:04d}" for g in range(n_g)]),
        "n_isoforms": np.zeros(n_g, dtype=np.int64),
        "family": np.array([r[0] for r in roles]),
        "generator": np.array([r[1] for r in roles]),
        "borderline": np.array([r[2] for r in roles]),
        "shape_family": np.empty(n_g, dtype=f"<U{max(map(len, FAMILIES))}"),
        "unidentifiable": np.zeros(n_g, dtype=bool),
        "injected_duplicate": injected_duplicate,
        "identical_pair": np.full((n_g, 2), -1, dtype=np.int64),
        "traj_shape": np.empty(n_g, dtype="<U4"),
        "traj_start": np.full((n_g, k_max), np.nan),
        "traj_end": np.full((n_g, k_max), np.nan),
        "traj_center": np.zeros(n_g),
        "traj_width": np.zeros(n_g),
        "pi_traj": np.full((n_g, n_t, k_max), np.nan),
        "pi_sample": np.full((n_g, n_s, k_max), np.nan),
        "noise_u": np.full((n_g, n_s, k_max), np.nan),
        "switch_labels": np.zeros((n_g, n_t - 1, k_max, k_max), dtype=bool),
        "n_switches": np.zeros(n_g, dtype=np.int64),
        "switch_labels_oracle": np.zeros((n_g, n_t - 1, k_max, k_max), dtype=bool),
        "n_switches_oracle": np.zeros(n_g, dtype=np.int64),
        "min_gap": np.zeros(n_g),
        "class_matrix": np.full((n_g, n_classes_max, k_max), np.nan),
        "n_classes": np.zeros(n_g, dtype=np.int64),
        "n_reads": np.zeros((n_g, n_s), dtype=np.int64),
    }
    records, n_isoforms = [], {}
    noise_sd = np.where(is_outlier, cfg.replicate_sd * cfg.outlier_sd_scale, cfg.replicate_sd)

    for g, (family, generator, borderline) in enumerate(roles):
        k = cfg.isoform_counts[g % len(cfg.isoform_counts)]
        gene = str(truth["gene_id"][g])
        n_isoforms[gene] = k
        truth["n_isoforms"][g] = k

        traj_rng = _rng(seed, _STREAM_GENE, g, _TRAJECTORY)
        if borderline:
            traj = generate_borderline(traj_rng, times, k, generator, cfg.delta_sim)
        else:
            traj = generate_main(traj_rng, times, k, family, generator, cfg.delta_sim)
        pi_t = traj.at(times)
        truth["shape_family"][g] = traj.family
        truth["traj_shape"][g] = traj.shape
        truth["traj_start"][g, :k] = traj.start
        truth["traj_end"][g, :k] = traj.end
        truth["traj_center"][g] = traj.center
        truth["traj_width"][g] = traj.width
        truth["pi_traj"][g, :, :k] = pi_t
        truth["switch_labels"][g, :, :k, :k] = switch_labels(pi_t, cfg.delta_sim)
        truth["n_switches"][g] = count_switches(pi_t, cfg.delta_sim)
        truth["min_gap"][g] = min_pairwise_gap(pi_t)

        class_rng = _rng(seed, _STREAM_GENE, g, _CLASSES)
        p, subsets = class_matrix(class_rng, k, cfg.ambiguity, cfg.all_compatible_share)
        if injected_duplicate[g]:
            k1, k2 = sorted(class_rng.choice(k, size=2, replace=False))
            p[:, k2] = p[:, k1]
            truth["identical_pair"][g] = (k1, k2)
        p, subsets = _drop_empty_classes(p, subsets)
        truth["unidentifiable"][g] = bool(identical_column_pairs(p))
        truth["class_matrix"][g, : p.shape[0], :k] = p
        truth["n_classes"][g] = p.shape[0]

        u = _rng(seed, _STREAM_GENE, g, _NOISE).normal(size=(n_s, k)) * noise_sd[:, None]
        pi_s = per_sample_truth(pi_t[sample_time_index], u)
        truth["noise_u"][g, :, :k] = u
        truth["pi_sample"][g, :, :k] = pi_s
        # oracle reference: labels from the true replicate-averaged π_s (samples are time-major)
        pi_oracle = pi_s.reshape(n_t, n_rep, k).mean(axis=1)
        truth["switch_labels_oracle"][g, :, :k, :k] = switch_labels(pi_oracle, cfg.delta_sim)
        truth["n_switches_oracle"][g] = count_switches(pi_oracle, cfg.delta_sim)

        read_rng = _rng(seed, _STREAM_GENE, g, _READS)
        n_reads = read_rng.poisson(cfg.depth, size=n_s)
        truth["n_reads"][g] = n_reads
        for s in range(n_s):
            a = _draw_reads(read_rng, pi_s[s], p, int(n_reads[s]))
            records.append(ReadLikelihoods(gene, sample_ids[s], float(times[sample_time_index[s]]),
                                           int(sample_replicate[s]), a))
    return records, n_isoforms, truth


def write_dataset(out: str | Path, cfg: SimConfig, seed: int) -> Path:
    """Simulate and write `likelihoods.npz`, `truth.npz`, `meta.json` into a new directory.

    truth.npz holds, per gene g (padded to K_max with NaN / −1 / False): the noise-free
    trajectory at sampled times (`pi_traj`, G×T×K), per-sample truth (`pi_sample`, G×S×K, the
    target for abundance error, G7), D2 labels at δ_sim (`switch_labels`, G×(T−1)×K×K), oracle
    D2 labels from the replicate-averaged π_s (`switch_labels_oracle`, `n_switches_oracle`),
    family/generator/borderline flags, trajectory parameters, the read-class matrix, replicate
    noise and read counts; plus the sample table. `unidentifiable` is true when the final
    read-class matrix has any pair of identical columns (C9). `injected_duplicate` marks the
    genes drawn by `unidentifiable_fraction`, and `identical_pair` is their injected pair
    (−1, −1 for every other gene, including naturally unidentifiable ones).

    Raises:
        FileExistsError: `out` exists and is not empty.
    """
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty")
    out.mkdir(parents=True, exist_ok=True)
    records, n_isoforms, truth = simulate(cfg, seed)
    save_dataset(out / "likelihoods.npz", records, n_isoforms)
    np.savez_compressed(out / "truth.npz", **truth)
    meta = {
        "package": {"name": "read2iso", "version": version("read2iso")},
        "config": cfg.to_dict(),
        "seed": seed,
        **_git_provenance(),
        "proportion_unit": "read-generation (D6)",
        "samples": [
            {"sample_id": str(truth["sample_id"][s]),
             "time": float(truth["times"][truth["sample_time_index"][s]]),
             "replicate": int(truth["sample_replicate"][s]),
             "is_outlier": bool(truth["sample_is_outlier"][s])}
            for s in range(truth["sample_id"].size)
        ],
        "counts": {
            "genes": cfg.n_genes,
            "borderline": int(truth["borderline"].sum()),
            "unidentifiable": int(truth["unidentifiable"].sum()),
            "injected_duplicate": int(truth["injected_duplicate"].sum()),
            "family_generator": {
                f"{fam}/{gen}": int(np.sum((truth["family"] == fam)
                                           & (truth["generator"] == gen)))
                for fam in (*FAMILIES, "borderline") for gen in GENERATORS
            },
        },
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    return out
