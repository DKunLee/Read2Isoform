# M4 experiment — abundance error vs depth (exploratory)

Date: 2026-10-21 · Task: `.harness/plans/roadmap/06-m4-experiment.md`, updated by task 07 (M4 review
fixes) · Code: `scripts/m4_experiment.py`, `configs/m4_experiment.toml` · Joint fit:
`src/read2iso/joint.py`, `temporal.py`

**Update after the M4 review (task 07).** The joint fit now removes per-read likelihood constants
before optimizing, judges convergence by a per-read gradient criterion (max|∇F| ≤ 1e-7 per read),
and reports the optimizer's stop reason separately. Rerunning the experiment changed no number
shown here: the largest MAE change over all 90 summary cells is 3.3e-9 (`evidence/07-pre-post-compare.txt`).
The figure and tables come from the post-fix runs.

**Status of these numbers.** Exploratory, on simulated validation data. Not a hypothesis verdict
(G23, D3): one simulated dataset per seed, two seeds, no bootstrap intervals, no ε. λ is set from
the simulator's own replicate SD (an oracle value no real fit would have), and the spline's
n_basis is untuned. Tuning and the frozen protocol are M5 (D10).

## Setup
- Simulation: the M1 base condition unchanged (100 genes, K ∈ {2, 3, 4}, times 0, 1, 2, 4, 8, 12,
  3 replicates, α = 0.5, σ_rep = 0.3, one outlier sample with SD 4σ_rep, 5% injected duplicates,
  10% borderline genes), depth swept over 10, 30, 100 mean reads per gene per sample.
- Across depths, trajectories, replicate noise, outlier samples and class matrices are fixed; read
  counts and reads are redrawn, so lower depths are not nested subsamples of higher ones.
- Methods: per-sample EM (`em.py`, cap 100,000); joint replicate-sharing (one free z per time point
  + u_s); joint spline (regression B-spline, degree 3, 4 basis functions, i.e. a cubic in time).
  Both joint fits use λ = 1/(2·0.3²) ≈ 5.56, matched to the ordinary-sample variance; the outlier
  sample's variance is deliberately unmatched.
- Error: AE = mean_k |π̂_k − π_s,k| against each sample's true π_s (G7), averaged over identifiable
  (gene, sample) pairs with reads; unidentifiable genes reported separately (G21).

## Result

![MAE vs depth, seed 0](../.harness/plans/roadmap/evidence/m4-exp-r07-seed0/mae_vs_depth.png)

Overall identifiable MAE (1710 scored gene-sample pairs per cell; from `summary.csv`):

| Depth | EM seed 0 | EM seed 1 | Replicate-sharing seed 0 | seed 1 | Spline seed 0 | seed 1 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 0.1388 | 0.1345 | 0.0887 | 0.0863 | 0.0849 | 0.0781 |
| 30 | 0.0730 | 0.0720 | 0.0552 | 0.0553 | 0.0576 | 0.0555 |
| 100 | 0.0399 | 0.0383 | 0.0348 | 0.0336 | 0.0378 | 0.0348 |

By trajectory family, seed 0 (identifiable genes):

| Family | Depth | EM | Replicate-sharing | Spline |
| --- | --- | --- | --- | --- |
| constant | 10 | 0.1415 | 0.0923 | 0.0814 |
| gradual | 10 | 0.1412 | 0.0913 | 0.0811 |
| rapid | 10 | 0.1363 | 0.0881 | 0.0847 |
| transient | 10 | 0.1417 | 0.0872 | 0.0996 |
| borderline | 10 | 0.1269 | 0.0800 | 0.0703 |
| transient | 100 | 0.0388 | 0.0337 | 0.0458 |
| rapid | 100 | 0.0407 | 0.0363 | 0.0398 |

The full table, including MAE by isoform count, is `evidence/m4-exp-r07-seed0/summary.csv`.
Unidentifiable genes (5 genes, 90 pairs), seed 0, depth 10: EM 0.1988, replicate-sharing 0.1769,
spline 0.1709.

Fits: every EM fit (5,400 per seed) and every joint fit (600 per seed) reported `converged`.
For the seed-0 joint fits, the inferred optimizer stop was `small_change` for 586,
`gradient_tol` for 12 and `eval_budget` for 2. The 2 budget-limited fits still met the per-read
criterion. No joint-fit evaluation was non-finite (`nonfinite_seen` is recorded for joint fits
only).

## What this does and does not show
- Both joint fits have lower error than per-sample EM at depths 10 and 30 in both seeds; at depth
  100 the three are close. Most of the gain appears with replicate-sharing alone, i.e. from
  sharing within a time point, not from temporal smoothness. This is the comparison M5's
  replicate-sharing baseline exists for (D11).
- The cubic spline does worse than replicate-sharing on the transient family (seed 0: 0.0996 vs
  0.0872 at depth 10; 0.0458 vs 0.0337 at depth 100). The untuned cubic may underfit localized
  transients. A cubic can rise and fall, though, and this experiment does not separate
  approximation error from shrinkage or optimization. The spline does better on constant and
  gradual genes at depth 10. n_basis is untuned here.
- Not shown: whether any difference exceeds noise (no intervals, two datasets), switch
  preservation (no switch metrics in M4), or behaviour with a tuned λ.
- `converged` means stationarity only, and some fits here are known not to be optimal.
  - At λ = 0 (task 05): at depth 10 the joint fit can stall at a non-optimal boundary point and
    still report `converged` (gaps to EM down to −0.26 nats; `evidence/m4-depth10-gaps.txt`).
  - At this experiment's λ ≈ 5.56 (Dongkun's M4 review, `reports/m4-implementation-review.md`):
    EM-informed or seeded random starts found a lower penalized objective than the zero start for
    4 of 100 replicate-sharing and 3 of 100 spline fits at depth 10, seed 0. All seven had
    reported `converged`. Two of them are identifiable genes and so enter the MAE above. For
    g0020 (transient), replicate-sharing's objective fell from 400.600 to 400.025, π changed by up
    to 0.060, and the gene's MAE fell from 0.0776 to 0.0730. For g0061 the change is small.
  - Removing likelihood constants (task 07) does not change this. It fixes how convergence is
    judged, not whether the fit found the best optimum. Rerun on the task-07 code, the same
    probe finds the same 4 + 3 fits, with the same objective gaps (g0020: 0.575)
    (`.harness/plans/roadmap/evidence/07-restart-probe-post-fix.txt`). The depth-10 joint numbers therefore
    include some fits that a better start would improve. The restart policy is decided in M5.

## Reproduce
```
python scripts/m4_experiment.py --config configs/m4_experiment.toml --seed 0 --out results/m4/seed0
```
38.1 s on the local Mac for the seed-0 run after task 07 (`evidence/m4-exp-r07-seed0/timing.json`);
31.8 s before it. Neither run was timed alone. Two seed-0 runs
on the same machine (torch 2.14.1, 1 thread) were byte-identical in every CSV, `meta.json` and
the PNG; seed 1 differs. This holds both before (`evidence/m4-repro-compare.txt`) and after
task 07 (`evidence/07-repro-compare.txt`). No claim of identity across machines or library versions.

## Evidence
`.harness/plans/roadmap/evidence/`:
- Post-fix runs: `m4-exp-r07-seed0/` (summary, joint fits, figure, meta, timing) and
  `m4-exp-r07-seed1/` (summary, figure); `07-repro-compare.txt`; `07-exp-recompute.txt` (all 90
  summary cells recomputed independently); `07-pre-post-compare.txt`.
- Pre-fix runs (task 06): `m4-exp-seed0/`, `m4-exp-seed1/`, `m4-repro-compare.txt`,
  `m4-exp-recompute.txt`, `m4-exp-vs-baseline.txt` (EM MAE equals the M1 baseline function exactly
  at all three depths; EM is unchanged by task 07), `m4-exp-mutation-checks.txt`,
  `m4-exp-timing-depth10.json`.
