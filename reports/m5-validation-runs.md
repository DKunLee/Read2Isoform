# M5 validation runs — neural methods on the HPC, and a nonconvergence check

Date: 2026-11-04 · Task: `.harness/plans/roadmap/11-m5-validation-benchmark.md` (step 3a) · Code:
`scripts/m5_benchmark.py`, `scripts/m5_benchmark.sbatch`, `configs/m5_benchmark.toml`,
`src/read2iso/benchmark.py`, `joint.py`, `twostage.py` · Evidence: `.harness/plans/roadmap/evidence/11-*`

**Status of these numbers.** Validation data only (seeds 0–4). This is not a D3 verdict: no ε, no bootstrap
intervals, no paired-difference test. The settings are the 2026-11-02 fixed settings (one config per cell,
not tuned). Results stay in `results/m5_benchmark/` (gitignored, not committed).

**Correction note (2026-11-04, after `final_review.md`).** The raw HPC artifacts are unchanged; the tables
below are the historical results with their original semantics. Four corrections to the text: (1) the
`gradient_tol` paragraph called the final gradient an initial gradient; (2) the setup omitted the outlier
and borderline settings; (3) "CPU-h" was summed task elapsed time, now called allocated core-hours; (4) the
convergence counts use the gradient-only verdict, which section "Convergence" now states. A later review
also found that RK4 step 0.25 does not solve some fitted neural ODEs accurately (h1_corner s0 g0038: AE
0.0857 at step 0.25, 0.1735 with a tight dopri5 solve of the same state). The neural rows below are
therefore results of the step-0.25 numerical approximation, not verified solutions of the continuous ODE.

## Setup
- Data: 5 cells × 5 seeds. Each (cell, seed) is one simulated dataset of 50 genes (K ∈ {2, 3, 4}),
  times 0, 1, 2, 4, 8, 12, 3 replicates, so 18 samples per gene. 48 genes are identifiable and 2 are not.
  One of the 18 samples is an outlier sample for every gene of the dataset (`outlier_fraction` 0.06,
  `simulate.py:212`), with 4× the replicate SD: 1.2 in
  the ordinary cells and 2.4 in high_noise. 10% of genes are borderline (`borderline_fraction` 0.10,
  family `borderline`). The AE tables do not split outlier samples, families or borderline genes.

  | Cell | Depth | Ambiguity α | Replicate SD |
  | --- | --- | --- | --- |
  | base | 100 | 0.5 | 0.3 |
  | low_depth | 10 | 0.5 | 0.3 |
  | high_ambiguity | 100 | 0.9 | 0.3 |
  | h1_corner | 10 | 0.9 | 0.3 |
  | high_noise | 100 | 0.5 | 0.6 |

- Methods: per-sample EM; joint fits with spline (4 basis functions), replicate-sharing, GP (lengthscale 2),
  and neural ODE (hidden 8, γ 1e-3, rk4 step 0.25); two-stage (neural ODE fitted to the EM estimates).
  λ = 5.5556 for all joint fits. One start per fit.
- Budget: the neural methods get 20,000 objective evaluations (`max_iter = max_eval = 20000`). The other
  joint fits use the default L-BFGS settings (`joint.DEFAULT_LBFGS`).
- Neural init: seeded per gene, `gene_init_seed(seed, gene_index)`. `neural_ode` and `two_stage` start from
  the same weights. The HPC copy prints the expected `gene_init_seed(0, 0) = 2968811710`.
- Converged verdict (all joint fits): `grad_max ≤ 1e-7 · max(1, N)`, N = the gene's total reads.
- Error: AE = mean_k |π̂_k − π_s,k| per (gene, sample) with reads. Identifiable genes are the scoring set;
  unidentifiable genes are shown apart (G21).

| Units | Where | Machine | Threads | torch |
| --- | --- | --- | --- | --- |
| EM, spline, replicate-sharing, GP (25 units) | Mac, 2026-11-02 | Apple M2 (macOS 26.6.2) | 1 | 2.14.1 |
| neural_ode, two_stage (50 units) | UMD HPC, array 8146665 | AMD EPYC 7313P | 1 | 2.14.1 |

## HPC run
- 50 array tasks, one per (cell, seed, method), 1 CPU and 2 GB each, QOS `default`.
- The first task started 2026-11-03 14:33 and the last task ended 2026-11-04 06:21 (15.8 h wall-clock).
- One task took 6.86–8.85 h (median 7.69 h). The sum is 385 allocated core-hours (task elapsed time × 1 CPU;
  process CPU time was not measured).
- Time per fit (10 / 50 / 90 %): `neural_ode` 241 / 632 / 653 s; `two_stage` 205 / 631 / 654 s.
- Completeness check: each unit has 50 gene files and 50 fit rows. The genes, samples and read counts match
  the EM/spline/GP unit of the same (cell, seed). The 50 logs have no traceback.

## Abundance error

Mean AE over identifiable (gene, sample) pairs with reads (864 per dataset). The value is the mean over the
5 seeds, with the SD over the 5 seed means in brackets.

| Cell | EM | Spline | Replicate-sharing | GP | Neural ODE | Two-stage |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.0386 (0.0025) | 0.0363 (0.0022) | 0.0344 (0.0020) | 0.0361 (0.0019) | 0.0343 (0.0020) | 0.0341 (0.0023) |
| low_depth | 0.1330 (0.0066) | 0.0824 (0.0028) | 0.0871 (0.0040) | 0.0853 (0.0015) | 0.0854 (0.0040) | 0.0877 (0.0029) |
| high_ambiguity | 0.0674 (0.0027) | 0.0516 (0.0024) | 0.0516 (0.0022) | 0.0544 (0.0011) | 0.0514 (0.0022) | 0.0560 (0.0029) |
| h1_corner | 0.2160 (0.0144) | 0.1261 (0.0108) | 0.1403 (0.0148) | 0.1185 (0.0069) | 0.1318 (0.0090) | 0.1372 (0.0092) |
| high_noise | 0.0374 (0.0015) | 0.0462 (0.0016) | 0.0434 (0.0016) | 0.0455 (0.0016) | 0.0436 (0.0013) | 0.0388 (0.0014) |

Unidentifiable genes (36 pairs per dataset), same layout:

| Cell | EM | Spline | Replicate-sharing | GP | Neural ODE | Two-stage |
| --- | --- | --- | --- | --- | --- | --- |
| base | 0.1447 (0.0281) | 0.1540 (0.0734) | 0.1514 (0.0741) | 0.1396 (0.0373) | 0.1921 (0.1192) | 0.1436 (0.0283) |
| low_depth | 0.1806 (0.0243) | 0.1720 (0.0667) | 0.1645 (0.0538) | 0.1548 (0.0255) | 0.1777 (0.0640) | 0.1633 (0.0221) |
| high_ambiguity | 0.1500 (0.0258) | 0.1563 (0.0702) | 0.1567 (0.0707) | 0.1422 (0.0318) | 0.2155 (0.1316) | 0.1476 (0.0253) |
| h1_corner | 0.1951 (0.0179) | 0.1748 (0.0715) | 0.1859 (0.0665) | 0.1530 (0.0275) | 0.2062 (0.0977) | 0.1707 (0.0237) |
| high_noise | 0.1588 (0.0288) | 0.1677 (0.0608) | 0.1641 (0.0626) | 0.1594 (0.0327) | 0.1770 (0.0943) | 0.1600 (0.0287) |

## Convergence

"Converged" in this section is the code's gradient-only verdict, `finite AND grad_max ≤ 1e-7 · max(1, N)`.
It does not use the budget: a fit that used all 20,000 evaluations can be counted as converged. The
threshold was calibrated on spline and replicate-sharing fits, not on neural fits.

Converged share of the joint fits (one fit per gene; 250 per method and cell):

| Cell | Spline | Replicate-sharing | GP | Neural ODE | Two-stage |
| --- | --- | --- | --- | --- | --- |
| base | 250 (100%) | 250 (100%) | 250 (100%) | 52 (21%) | 46 (18%) |
| low_depth | 250 (100%) | 250 (100%) | 250 (100%) | 15 (6%) | 11 (4%) |
| high_ambiguity | 250 (100%) | 250 (100%) | 250 (100%) | 67 (27%) | 29 (12%) |
| h1_corner | 250 (100%) | 249 (100%) | 250 (100%) | 33 (13%) | 9 (4%) |
| high_noise | 250 (100%) | 250 (100%) | 250 (100%) | 42 (17%) | 29 (12%) |

Neural fits by stop reason (all cells; stop reasons are inferred, `joint._inferred_stop_reason`):

| Method | Converged | Stop | Fits | n_iter (median) | grad_max (median) | Seconds (median) |
| --- | --- | --- | --- | --- | --- | --- |
| neural_ode | no | eval_budget | 788 | 14,984 | 0.148 | 636 |
| neural_ode | no | small_change | 253 | 6,571 | 10.9 | 294 |
| neural_ode | yes | eval_budget | 171 | 14,564 | 4.7e-5 | 638 |
| neural_ode | yes | small_change | 23 | 8,537 | 8.3e-7 | 355 |
| neural_ode | yes | gradient_tol | 15 | 2 | 6.7e-19 | 0 |
| two_stage | no | (not recorded) | 1,126 | (not recorded) | 1.12 | 631 |
| two_stage | yes | (not recorded) | 124 | (not recorded) | 6.2e-5 | 632 |

grad_max / tolerance (10 / 50 / 90 %):

| Method | Converged | Fits | Ratio |
| --- | --- | --- | --- |
| neural_ode | yes | 209 | 0.0076 / 0.29 / 0.77 |
| neural_ode | no | 1,041 | 5.8 / 9.5e3 / 4.8e6 |
| two_stage | yes | 124 | 4.4e-14 / 0.47 / 0.85 |
| two_stage | no | 1,126 | 7.9 / 1.8e4 / 1.7e7 |

Gene-mean AE of identifiable genes by convergence status, and the paired difference to EM on the same genes
(method − EM; negative = lower error than EM). The two groups contain different genes.

| Method | Cell | Converged: genes, AE, diff | Not converged: genes, AE, diff |
| --- | --- | --- | --- |
| neural_ode | base | 49, 0.0347, −0.0053 | 191, 0.0342, −0.0040 |
| neural_ode | low_depth | 12, 0.0794, −0.0557 | 228, 0.0857, −0.0472 |
| neural_ode | high_ambiguity | 64, 0.0612, −0.0201 | 176, 0.0479, −0.0145 |
| neural_ode | h1_corner | 28, 0.1337, −0.0904 | 212, 0.1315, −0.0834 |
| neural_ode | high_noise | 39, 0.0463, +0.0082 | 201, 0.0431, +0.0059 |
| two_stage | base | 42, 0.0352, −0.0048 | 198, 0.0339, −0.0045 |
| two_stage | low_depth | 8, 0.0724, −0.0333 | 232, 0.0883, −0.0457 |
| two_stage | high_ambiguity | 24, 0.0691, −0.0126 | 216, 0.0546, −0.0112 |
| two_stage | h1_corner | 6, 0.1421, −0.0683 | 234, 0.1371, −0.0790 |
| two_stage | high_noise | 24, 0.0400, +0.0035 | 216, 0.0386, +0.0012 |

The 15 `gradient_tol` fits are 3 unidentifiable K = 2 genes (seed 1 g0033, seed 2 g0024, seed 4 g0009) in
all 5 cells. Their final gradient is 6.7e-19 to 8.9e-19 (for base s1 g0033 the start gradient is 1.4e-3,
from the field penalty; `results/m5_review_20261104/checks.log`). L-BFGS stops after 2 iterations, and the
AE is equal to the EM AE.

The config comment and the G10 amendment say that fits that hit the budget are reported as nonconverged.
The code uses the gradient verdict only, so 171 `neural_ode` fits that used the full budget are marked
converged.

## Nonconvergence check: five reruns with a 5× budget

Selection (`evidence/11-diag-pick.py`): in each group, the identifiable gene whose grad_max / tolerance is
closest (in log) to the group median.

Method (`evidence/11-diag-rerun.py`): the first L-BFGS call uses the benchmark budget (20,000 evaluations).
Later calls continue the same optimizer, with its history, in chunks of 10,000 evaluations, up to 100,000.
If a call stops early, the next call starts a new optimizer from the current point. Machine: Apple M2,
1 thread, 5 reruns at the same time, 3,239–3,513 s for each rerun.

| Gene | Group | HPC at 20k: F, AE | Mac at 20k: F, AE | Mac at 100k: F, AE | Ratio at 20k → 100k (min) | Max π change after 20k |
| --- | --- | --- | --- | --- | --- | --- |
| base s0 g0032 (K=4, N=1736) | neural_ode, eval_budget | 1232.36391, 0.03669 | 1232.36371, 0.03669 | 1232.36332, 0.03669 | 62.7 → 1.41 (1.32) | 1.2e-5 |
| h1_corner s0 g0038 (K=4, N=172) | neural_ode, eval_budget | 64.06733, 0.08558 | 63.99685, 0.08570 | 63.99685, 0.08570 | 5.1e5 → 1.1e5 | 4.6e-7 |
| base s4 g0048 (K=2, N=1799) | neural_ode, small_change | 550.36302, 0.04850 | 550.35205, 0.04863 | 550.35205, 0.04863 | 1.05e3 → 3.8e3 (rises) | 2.9e-7 |
| base s3 g0040 (K=3, N=1851) | two_stage | 1564.99125, 0.03652 | 1565.02371, 0.03650 ¹ | 1565.02340, 0.03652 | 1.0e4 → 379 (254) | 3.9e-4 |
| h1_corner s4 g0029 (K=4, N=182) | two_stage | 156.45582, 0.15778 | 156.54275, 0.15856 | 156.39875, 0.15791 | 1.1e5 → 24.6 (23) | 5.2e-3 |

¹ On the Mac, the first call stopped early at 11,951 evaluations (small-change stop); the next calls used a
new optimizer.

Observations from the reruns:
- None of the five fits meets the converged verdict at 100,000 evaluations.
- Gene AE changes by at most 0.0007 (g0029) from 20,000 to 100,000 evaluations. For the other four genes it
  changes by 0.0002 or less.
- F goes down by 0.14 for g0029, by 4e-4 for g0032 and by 3e-4 for g0040. For g0038 and g0048, F changes by
  2e-7 or less.
- For g0048 the gradient ratio increases while F and π stay the same. For g0038 it goes down from 5e5 to 1e5.
- For g0032 the ratio stays between 1.3 and 1.7 after 60,000 evaluations.
- Evaluations for each iteration after 20,000: about 5 (g0048), 3.5 (g0038), 2 (g0032 after 50,000) and
  1.3–1.5 (the two `two_stage` genes).
- The same fit with the same init gives a different path on the Mac and on the HPC. At 20,000 evaluations,
  F differs by 2e-4 to 0.09. On the HPC, g0048 stopped by small_change after 2,168 iterations; on the Mac it
  used the full 20,000 evaluations. The AE at 20,000 differs by 0 to 0.0008.

## Not checked
- The converged verdict tolerance was calibrated on the M4 spline and replicate-sharing fits
  (`evidence/07-tau-calibration.txt`). It was not calibrated on neural ODE fits.
- Which parameters carry the large gradient components in the nonconverged neural fits.
- Reruns on the HPC machine type (the reruns ran on the Mac only).
- Init-seed SD (ε, M5-3) and any D3 interval.
- `two_stage` does not record a stop reason or an iteration count.

## Evidence
| File | Content |
| --- | --- |
| `11-hpc-neural-check.py` / `.txt` | Completeness, provenance and per-unit stop counts |
| `11-hpc-neural-stops.py` / `.txt` | (converged, stop) counts with n_iter, grad_max and seconds |
| `11-hpc-neural-analysis.py` / `.txt` | Converged share, grad ratio, AE tables, AE by status, gradient_tol fits |
| `11-hpc-timing-summary.py` / `.txt` | Array wall-clock, task hours, fit seconds |
| `11-diag-pick.py` / `.txt` | Rerun gene selection |
| `11-diag-rerun.py` / `.txt` | The five reruns; per-chunk rows also in `results/m5_diagnosis/*.jsonl` |
