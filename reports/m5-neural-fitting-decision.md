# M5 neural ODE fitting — decision report after P1 and P2

Date: 2026-11-04, revised 2026-11-05 (four corrections from Dongkun's review; per-method table; Sections 5–7)
· For: Dongkun · Tasks: `.harness/plans/roadmap/14-p1-numerical-diagnosis.md` (P1),
`15-p2-bounded-remedies.md` (P2) · Evidence: `.harness/plans/roadmap/evidence/14-p1-*`, `15-p2-*`

**Status of these numbers.** Validation data only. All runs are on the Mac, one start per fit, on a
hand-designed subset of 22 fits (17 new fits drawn by a fixed stratified rule, plus 5 known problem fits D1–D5).
The subset shows mechanisms. It does not estimate a failure rate for the full benchmark. Results stay in
`results/m5_p1/` and `results/m5_p2/` (gitignored). Nothing is committed.

## 1. The decision

P2 ended with the predefined negative result (D-P6): "We did not obtain a numerically reliable neural-ODE
fitting procedure within the predefined investigation budget." The joint neural ODE is the method under test
(G24), and the M5 freeze target is 2026-11-20 (D9). You now decide how M5 continues for the two neural methods
(joint neural ODE and two-stage). Section 5 lists the options. Section 6 gives my recommendation apart from the
facts. Section 7 lists the decisions I need from you.

## 2. What P1 found (the current procedure: rk4 step 0.25, γ = 1e-3, hidden 8, 20,000 evaluations)

- **The procedure does not solve some fitted ODEs accurately.** At the fitted state, rk4 0.25 differs from an
  accurate solve by more than the agreed margins (max|Δπ| ≤ 1e-3, |ΔF| ≤ 1e-3) in 9 of 22 fits: 5 of 17 new
  fits and 4 of 5 known fits. On the worst fits, max|Δπ| is 0.55–0.99.
- **The optimizer exploits the integration error in the objective.** L-BFGS minimizes F, not AE. At the same
  fitted parameters, the coarse-step objective is lower than the accurate-solve objective in all 9 failures:
  F_rk4 − F_ref ranges from −0.06 to −437 (N06 125.5 vs 202.5, N08 118.0 vs 263.9, D2 64.0 vs 155.8;
  `evidence/15-p2-report-facts.txt`).
- **Integration error also distorts the reported accuracy.** In 7 of the 9 failures, the coarse step gives a
  lower AE than the accurate solve of the same state. The gene AE under the accurate solve is higher by up to
  +0.14 (N08: 0.079 → 0.217).
- **A smaller fixed step does not fix it.** A refit at rk4 0.125 fails on 6 of 22 fits, and one of them (N10)
  passed at 0.25.
- **The failing fits have larger fields.** ‖φ‖² is 23–162 (median 54) for failing fits and 0–44 (median 13) for
  passing fits. At γ = 1e-3, the field penalty is at most 0.16 nats, so it gives almost no resistance.
- **Gradient checks.** The checks found no confirmed autograd implementation error; some checks remain
  inconclusive. Convergence within budget is rare: 2 of 22 fits.

Consequence for the HPC run already done: its neural rows are results of the rk4 0.25 approximation. They are
not verified solutions of the continuous ODE (the runs report has a dated note that says this).

## 3. What P2 tested and found

Three candidates, each with one focused change, were tested against criteria that you confirmed before any
run. All four criteria had to hold. Their denominators differ: V1 and the V2 parts "no nonfinite_seen" and
"stop recorded" apply to all 22 fits; the V2 stationarity count (≥ 8/17) applies to the 17 new fits (for C1,
the gradient count ≥ 14/22 and "reference F not above stage 1" apply to all 22); V3 applies to the 12 new fits
that passed at baseline; V4 is one aggregate over the 22 fits (`15-p2-evaluate.py`).

| Criterion | C1: dopri5 continuation | C2: γ = 1e-1 | C3: hidden 4 |
| --- | --- | --- | --- |
| What changes | rk4 fit, then up to 1,000 evals on the dopri5 (1e-8) objective; model unchanged | field penalty 100× stronger | field width 8 → 4 |
| V1 accuracy, 22/22 required | 21/22 (N17 fails) | **20/22: all 17 new pass**; D4, D5 fail | 10/22 |
| V2 optimization and stopping | fails: gradient check agrees 10/22, 14 required | passes: stationary 11/17, converged 8/17 | fails: stationary 6/17 |
| V3 AE on the 12 baseline-passing fits | passes (no change) | passes (largest +0.0053) | fails (largest +0.083) |
| V4 cost vs baseline | 1.25× (projection 480 core-h) | 0.94× (projection 362 core-h) | 1.07× (projection 410 core-h) |
| Verdict | does not qualify | does not qualify | does not qualify |

How close the two near misses are:
- **C2** fails only V1, and only on 2 of the 5 known problem fits. D5 misses the π margin by 3% (1.029e-3);
  D4 has an F gap of 1.5e-3. C2 is the only candidate that also improves convergence (8 of 17 new fits within
  budget, against 2 at baseline). Its cost is a little below the baseline.
- **C1** passes V1 on all 5 known fits but fails on N17: that continuation stopped after 59 evaluations with an
  F gap of 2.0e-3. It also fails the gradient count (10/22 agree under the P1 preset rule, relative error
  ≤ 1e-4). The checks found no confirmed autograd implementation error; some checks remain inconclusive. The
  rule was applied as frozen.

Mean gene AE under the accurate solve (all fits in the group; lower is better):

| Group | P1 baseline | C1 | C2 | C3 |
| --- | --- | --- | --- | --- |
| 17 new fits | 0.0987 | 0.0803 | 0.0784 | 0.1031 |
| 5 known fits | 0.0941 | 0.0729 | 0.0726 | 0.0749 |

Per method (V1 passes, stationary, converged within budget, mean reference AE; `evidence/15-p2-report-facts.txt`):

| Method | Group | n | P1 V1 | P1 AE | C1 V1 / stat / cwb / AE | C2 V1 / stat / cwb / AE | C3 V1 / stat / cwb / AE |
| --- | --- | --- | --- | --- | --- | --- | --- |
| neural_ode | new | 8 | 6/8 | 0.1038 | 8/8 / 4/8 / 1/8 / 0.0943 | 8/8 / 7/8 / 4/8 / 0.0895 | 4/8 / 3/8 / 1/8 / 0.1173 |
| neural_ode | known | 3 | 1/3 | 0.0863 | 3/3 / 0/3 / 0/3 / 0.0568 | 3/3 / 1/3 / 0/3 / 0.0566 | 1/3 / 0/3 / 0/3 / 0.0615 |
| two_stage | new | 9 | 6/9 | 0.0942 | 8/9 / 4/9 / 1/9 / 0.0679 | 9/9 / 4/9 / 4/9 / 0.0685 | 4/9 / 3/9 / 1/9 / 0.0905 |
| two_stage | known | 2 | 0/2 | 0.1059 | 2/2 / 0/2 / 0/2 / 0.0972 | 0/2 / 1/2 / 0/2 / 0.0965 | 1/2 / 0/2 / 0/2 / 0.0949 |

For C2, all 11 `neural_ode` fits pass V1; its two V1 failures (D4, D5) are `two_stage` fits.

The per-fit table is in the appendix.

## 4. What is not known

- **The failure rate of C2 on the full grid.** No C2 integration failures occurred among the 17 newly
  selected diagnostic fits; the full-grid failure rate remains unknown. The 22 fits leave out the high_noise
  cell.
- **The effect of γ = 1e-1 on the families and borderline genes.** C2 changes AE by −0.010 to +0.005 on the
  baseline-passing fits; nothing tests it on a larger sample.
- **Whether C2 followed by a dopri5 continuation (C1 + C2) passes on all 22 fits.** It was not run: D-P6 allows
  three candidates.
- **Initialization variability.** Every fit has one seeded start.

## 5. Decision (Dongkun, 2026-11-05)

P2 stays closed with its negative result. A bounded validation extension tests the unchanged C2 procedure for
the joint `neural_ode` only (γ = 0.1, hidden 8, rk4 step 0.25, 20,000 evaluations, one seeded start). No new
remedy candidate and no adaptive-solver continuation. `two_stage` is paused (no new `two_stage` fits). The
frozen rules are in `.harness/plans/roadmap/16-c2-joint-validation.md`.

## 6. Gates, budget and stop conclusions

| Step | What | Pass needs |
| --- | --- | --- |
| Gate 1 | The 11 saved C2 `neural_ode` states: integration, refined-step gradient, finite differences, stationarity counts | every per-fit rule passes |
| Step 3 | λ for high_noise from the cell-matched rule and the existing 5-seed cheap-method data (0 fits) | a recorded choice |
| Gate 2 | 50 fresh validation cases (10 per cell): integration, gradient, optimization, AE and switch screens | all frozen criteria, ≤ 16 Mac core-h |
| Gate 3 | 10 of the 50 cases on the HPC: fixed-state cross-machine check, HPC refit integration, cross-machine agreement | all checks within the 4 reserved core-h |

Budget: 20.0 allocated core-hours (16.0 Mac, 4.0 reserved for the HPC) and 2 working days, through
2026-11-06 23:59. A failed gate, an `undetermined` result or a reached cap ends neural-ODE development for this
M5 cycle, with the conclusion that matches the trigger: numerical reliability, optimization, validation
performance or reproducibility criterion not met, or required evidence not obtained within budget.

**Outcome (2026-11-05): Gate 1 STOP.** On the 11 saved C2 `neural_ode` states, integration (A) and finite
differences (D) pass 11/11, but the training-step (rk4 0.25) gradient differs from the fine-step gradient by
4.6× to 113× the tolerance on 6/11 states (B), and the verified stationarity counts fail (C: 4/8 stationary,
2 of 4 converged fits kept, 4 flips). Recorded conclusions: "Numerical reliability criterion not met" and
"Optimization criterion not met". Used: 0.0069 Mac core-hours. Gates 2 and 3 did not run
(`.harness/plans/roadmap/evidence/16-gate1.txt`).

## 7. What follows each outcome

- **All gates pass:** a separate P3 validation budget request (sized from the Gate 3 HPC rate), then the
  replacement validation benchmark, the initialization-variability repeats for ε, the D4 ablations and the cost
  profile, then the M5 protocol freeze (target 2026-11-20) and test data generated only after it.
- **Any stop:** the trigger-specific conclusion is recorded; M6 continues (it depends only on M1 and M2); the
  M7 and M8 scope is revised with Dongkun before they run.

## Appendix — per fit

V1 verdict ("ok" or "FAIL") and gene AE under the accurate solve, per candidate. "P1 rk4 0.25" is the P1
fixed-state verdict of the current procedure. Source: `evidence/15-p2-decision-table.txt`.

| Fit | Cell | Method | P1 rk4 0.25 | P1 AE (ref) | C1 | C1 AE | C2 | C2 AE | C3 | C3 AE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N01 | base | neural_ode | ok | 0.054 | ok | 0.054 | ok | 0.056 | ok | 0.054 |
| N02 | base | neural_ode | ok | 0.038 | ok | 0.038 | ok | 0.038 | ok | 0.038 |
| N03 | base | two_stage | ok | 0.007 | ok | 0.007 | ok | 0.007 | ok | 0.007 |
| N04 | base | two_stage | ok | 0.038 | ok | 0.038 | ok | 0.038 | FAIL | 0.077 |
| N05 | low_depth | neural_ode | ok | 0.133 | ok | 0.133 | ok | 0.123 | FAIL | 0.216 |
| N06 | low_depth | neural_ode | FAIL | 0.153 | ok | 0.077 | ok | 0.079 | FAIL | 0.136 |
| N07 | low_depth | two_stage | ok | 0.026 | ok | 0.026 | ok | 0.026 | ok | 0.026 |
| N08 | low_depth | two_stage | FAIL | 0.217 | ok | 0.080 | ok | 0.082 | FAIL | 0.085 |
| N09 | high_ambiguity | neural_ode | ok | 0.069 | ok | 0.069 | ok | 0.074 | ok | 0.069 |
| N10 | high_ambiguity | neural_ode | ok | 0.042 | ok | 0.042 | ok | 0.042 | FAIL | 0.042 |
| N11 | high_ambiguity | two_stage | ok | 0.039 | ok | 0.039 | ok | 0.038 | ok | 0.039 |
| N12 | high_ambiguity | two_stage | ok | 0.037 | ok | 0.037 | ok | 0.037 | FAIL | 0.040 |
| N13 | h1_corner | neural_ode | ok | 0.110 | ok | 0.110 | ok | 0.105 | ok | 0.110 |
| N14 | h1_corner | neural_ode | FAIL | 0.232 | ok | 0.233 | ok | 0.200 | FAIL | 0.275 |
| N15 | h1_corner | two_stage | ok | 0.139 | ok | 0.139 | ok | 0.132 | ok | 0.139 |
| N16 | h1_corner | two_stage | FAIL | 0.165 | ok | 0.130 | ok | 0.144 | FAIL | 0.158 |
| N17 | h1_corner | two_stage | FAIL | 0.181 | FAIL | 0.116 | ok | 0.112 | FAIL | 0.244 |
| D1 | base | neural_ode | ok | 0.037 | ok | 0.037 | ok | 0.037 | FAIL | 0.039 |
| D2 | h1_corner | neural_ode | FAIL | 0.174 | ok | 0.085 | ok | 0.084 | FAIL | 0.097 |
| D3 | base | neural_ode | FAIL | 0.049 | ok | 0.049 | ok | 0.049 | ok | 0.049 |
| D4 | base | two_stage | FAIL | 0.052 | ok | 0.037 | FAIL | 0.037 | ok | 0.036 |
| D5 | h1_corner | two_stage | FAIL | 0.160 | ok | 0.158 | FAIL | 0.156 | FAIL | 0.153 |

Evidence files: P1 per-fit records `14-p1-records.txt`; P2 criteria per candidate `15-p2-C1-eval.txt`,
`15-p2-C2-eval.txt`, `15-p2-C3-eval.txt`; field sizes and solve times `15-p2-scale.txt`; P2 plan with the
confirmed criteria `15-p2-bounded-remedies.md`.
