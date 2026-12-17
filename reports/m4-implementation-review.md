# M4 implementation review — 2026-10-21

Reviewed commit `4755749` and its M4 implementation, tests, frozen spec, addenda,
experiment script/config, report, and saved evidence. No implementation changes made.
Existing unrelated worktree changes (`.gitignore`, `docs/DREAM.md`) were left alone.

## Assessment

The likelihood, centered deviation penalty, regression spline, and experiment scoring
implement their stated definitions. The M4 numerical exit checks pass. The implementation
is a working M4 prototype, but its convergence criterion and initialization policy should
be revised before they become the M5 benchmark protocol. Passing the frozen tests does not
resolve these design limitations.

## Findings

### P2 — Convergence depends on arbitrary likelihood constants

Location: `src/read2iso/joint.py:194–203`, especially line 197.

The rule `grad_max <= 1e-7 * max(1, abs(F))` changes if an additive constant is added to
the objective. Multiplying all entries of a read-likelihood row by a positive constant
does not change the parameter-dependent objective or its gradient. It therefore should
not change the stationarity verdict. Absolute sequence likelihoods in M6 make this
particularly relevant: their magnitude need not indicate information about proportions.

Independent reproduction using the existing K=3 hand-built fixture, lambda=0.7,
and max_iter=10:

| Input | F | Gradient max | Verdict threshold | converged |
|---|---:|---:|---:|---|
| Original likelihoods | 1136.938229 | 0.0243214073 | 0.000113694 | false |
| All likelihoods multiplied by exp(-500) | 316136.938229 | 0.0243214072 | 0.031613694 | true |

The fitted proportions agree to numerical precision. The second run also reports
`stop_reason="gradient"` despite reaching the specified iteration budget.

Recommendation: use a stationarity scale independent of additive likelihood constants
(for example, a deliberately calibrated per-read gradient criterion), and distinguish
the final stationarity classification from optimizer termination. Consider removing
per-read log-likelihood constants during optimization and restoring them for reported
log-likelihoods. Preserve the old frozen results and document the revised criterion;
do not retroactively describe the old check as providing this guarantee.

### P2 — Alternate starts improve actual penalized experiment fits

Location: `src/read2iso/joint.py:206–210` and `scripts/m4_experiment.py:123–134`.

The experiment always constructs a fresh zero-initialized model. The known lambda=0
boundary failures alone did not establish a problem at the experiment's positive lambda.
This review tested the actual depth-10, seed-0, 100-gene setup at lambda=1/(2*0.3^2)
and spline n_basis=4, with three deterministic starts: zero, EM-informed temporal
logits, and small random temporal parameters. Deviations start at zero in all three.

EM initialization uses log(max(pi_EM, 1e-4)) contrasts, averages them across replicates
at each time, and projects onto the spline basis where applicable. The floor applies
only to initialization, not to the objective. Random parameters have SD 0.2 and a fixed
per-gene seed. Fits are compared by the same full penalized objective, not by truth MAE.

Alternate starts lower F by more than 1e-6 for 4/100 replicate-sharing genes and 3/100
spline genes. All seven original fits report converged. Reproduced original objectives
match the saved `m4-exp-seed0/joint_fits.csv` values exactly for all seven cases.

The largest spline reduction, 4.523113 on g0002, is in an unidentifiable gene, excluded
from the main MAE. All three affected spline genes and two affected replicate-sharing
genes are unidentifiable. The two affected identifiable genes are:

| Gene | Model | Family | Original F | Better F | Maximum proportion change |
|---|---|---|---:|---:|---:|
| g0020 | replicate-sharing | transient | 400.600422 | 400.025342 | 0.0599585 |
| g0061 | replicate-sharing | borderline | 302.855094 | 302.854355 | 0.0038887 |

For g0020, gene MAE changes from 0.077605 to 0.073045; for g0061, from 0.075202 to
0.074803. Thus the demonstrated effect on the main aggregate is small, but the local
optimization limitation is real. These starts do not certify global optimality, and
lower F does not universally imply lower truth error.

Recommendation for M5: use both EM-informed and seeded random starts alongside the
neutral start, choose by the finite full objective, and record objective/estimate spread
with an explicit restart budget. Validate that policy on development data before the
freeze. At lambda=0, additionally audit with the existing EM KKT residual; do not apply
the unpenalized EM optimality criterion as a gate for lambda>0.

### P3 — The transient-family explanation overstates the spline restriction

Location: `reports/m4-experiment.md:59–61`.

“Four basis functions cannot follow a bump” is false as a general statement. A cubic
polynomial can have an interior maximum; even the quadratic 4x(1-x) is in this basis
span. Its corresponding two-isoform softmax trajectory rises and falls as well.
The observed transient-family disadvantage is valid, but does not establish that
causal explanation. Say instead that the untuned cubic may underfit localized transients,
and that the experiment does not isolate approximation error from shrinkage and optimization.

## Design decisions

- Fixed penalty shape and tunable lambda: sound. The ordinary-sample Gaussian-prior
  interpretation and deliberately unmatched outlier variance are correctly documented.
- Regression B-spline and n_basis=4: sound as an untuned exploratory baseline. Here it
  is a global cubic, with no interior knots. M5 should tune basis count under the agreed
  comparison budget. With T=3 the saturated spline and replicate-sharing have the same
  fitted-value space at observed times, not necessarily the same numerical optimizer path.
- No-argument forward: adequate for a fixed observation grid and compatible with an ODE
  that stores its integration times. Add a separate evaluation API when continuous plots
  or genuinely unseen-time predictions require it; preserve training knots/time transforms.
- In-place fitting: acceptable and documented. It does NOT always restart z at zero:
  it starts from the model's current parameters; only u is reset. The experiment correctly
  creates a fresh model per fit. Reusing a fitted model is a partial warm start.
- Addenda J2b, J6b, J7e, J11+: appropriate additional checks, not relaxed pass conditions.
  In particular, independent objective-value checks close a real hole that gradcheck
  alone cannot detect. Keep their post-review provenance explicit.

## Verification and scope

- `pytest -q test/test_joint.py test/test_temporal.py test/test_m4_experiment.py`:
  89 passed in 45.43 seconds.
- `ruff check .`: passed.
- Independent convergence-rescaling reproduction and 600 penalized fits (100 genes,
  two models, three starts), followed by focused reproduction of the seven affected fits.
- Full historical test suite and full two-seed reproducibility experiment were not rerun.
- Probe scripts/results are in `results/m4_review_20261021/` (gitignored).

Reproduce from the repository root with the read2iso Python environment:

```sh
python results/m4_review_20261021/probe.py
python results/m4_review_20261021/starts.py
python results/m4_review_20261021/detail.py
```

`convergence-rescaling.jsonl`, `starts.json`, and `detail.json` preserve this review's
numeric evidence. Probes are diagnostic comparisons, not a new frozen benchmark.
