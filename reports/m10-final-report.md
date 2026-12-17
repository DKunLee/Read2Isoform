# From Reads to Isoform Dynamics: Final Project Report (`M10`)

- **Project**: `read2iso` — Isoform-Level Splicing Quantification and Continuous-Time Trajectory Modeling
- **Milestone**: `M10` — One-Shot Held-Out Confirmation, Part I Test Closeout, and Public HTML Report
- **Date**: `2026-11-20` (Hard Project Deadline: `2026-12-10`, `D001`)
- **Primary Author**: `Lead Scientist` (`milestone-owner`)
- **Independent Central-Claim Verification (`R12 §3`)**: Reconciled across two concurrent isolated `Team Manager` (`advisory-checker`) audits (`chk-m10-a` & `chk-m10-b`, `--pair-id r12-m10`; full reconciliation in [consultation-m10-report.md](../docs/m10-confirmation-and-report/consultation-m10-report.md))
- **Frozen Model & Code Provenance (`Verified`)**:
  - Frozen Part I benchmark core: `benchmark.source_hash() == "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"` (`23/23` `M01–M09` `.py` modules untouched; `0` bytes modified).
  - Locked Part II primary model: `SeqCoordODE_tier0b_lean` (`results/m9/m10_frozen_manifest.json`, `primary_inference_rule = "5fold_ensemble_mean_renormalized"`, `dm_concentration = 203.2368376507821`; `5/5` primary fold `.pt` file SHA-256 verified in `m10_frozen_manifest.json`, plus `35/35` `.pt.json` sidecar `state_sha256` digests verified on `weights_only=True` load).
  - Cryptographic single-touch receipts: [Part I receipt](../results/m10/part1_m5_test/single_touch_receipt.json) (`SHA-256 bfe4e18cf809...`, `75/75` `data/test/m5/` + `2` frozen config/protocol inputs unchanged) and [Part II receipt](../results/m10/part2_confirmation/single_touch_receipt.json) (`SHA-256 207ec2c71875...`, `37/37` real confirmation inputs unchanged).

---

## 1. Executive Summary & Scientific Conclusions

This report presents the strictly one-shot, pre-registered confirmation outcomes across both halves of the `read2iso` research program: **Part I** (synthetic multi-sample isoform quantification on frozen `data/test/m5/`) and **Part II** (real human neuronal differentiation ONT long-read `GSE245324` and 5-day short-read `GSE245323` isoform trajectory forecasting and read-space `2×2` splicing coordination). Every confirmation evaluation was executed **once** under write-once cryptographic receipts with zero post-hoc model re-selection or hyperparameter retuning (`D008`, `D036`, `D037`).

### Principal Findings (`Verified` from Primary Execution Artifacts)

| Program Component | Scope | Outcome | Headline Quantitative Evidence |
| :--- | :--- | :--- | :--- |
| **Part I: Replicate Sharing (`H1`, `H2`, `H3`, `H4`)** | `25` untouched datasets (`5` cells × `seeds 1000–1004`, `data/test/m5/`) | **`H1` Supported, `H2` Comparable, `H3` Inconclusive (`D022`), `H4` Supported** | `replicate_sharing` cuts Gene AE vs. `em` by **`-0.0481`** (`[-0.0502, -0.0459]`) in low-depth/high-ambiguity cells with `<= 1.67%` harm rate and **`+0.0213`** higher switch recall (`H4`), whereas `gp`/`spline` over-smooth switches (`h1_corner` recall drops to `0.188`/`0.387` vs. `0.551`). All `20` finite `budget_exhausted` fits occur in `h1_corner` (`6` `replicate_sharing`, `14` `spline`; excluding them shifts `H1` by `-0.00024` with identical verdicts). |
| **Part II-A: `Layer A` Held-Out Confirmation (`G1–G4`)** | `325` untouched union genes (`309` `chr8,9,18` + `20` `M02 reporting`, `4` overlap; `438,922` Day-3/5 reads) | **`G1` PASS, `G2` FAIL (Primary), `G3` PASS, `G4` PASS** | Locked primary `SeqCoordODE_tier0b_lean` closes **`31.39%`** LL gap (`-0.736670`, `86.90%` direction accuracy), outperforming `B0` (`0.0%`), `B1` (`3.02%`), `A1_no_features` (`16.74%`), and `A2_shuffled_lean` (`27.03%`, combined CI `[+0.15, +7.62] pp`, Day-5 CI crosses zero), **but does NOT beat direct spline `B2` (`32.11%`, `Δ = -0.73 pp`, failing `G2`)**. `G3` passes (`0.0` label-swap error, `2.33e-7` tight-solver drift); `G4` passes (`UNK` MAE `0.0356` vs. `0.0427`; `S3` hidden-isoform dropout `ΔMAE = -0.0110`, `r = 0.9062`; `82.07%` of `UNK` reads are `SQANTI3` `Artifact`). |
| **Part II-B: 5-Day `GSE245323` Confirmation** | `273` untouched mapped genes (`10.95M` expected counts, Days `1, 2, 3, 5`) | **Beats Persistence (`B1`); Does NOT Beat Direct 4-Day Spline (`B2-4day`) or Instantaneous Limit** | `SeqCoordODE_tier0b_lean` closes **`9.62%`** on held-out `Day 2` and **`14.66%`** across `4` horizons (beating `B1` strictly: 95% CI `[+0.0048, +0.0326]` nats/read), **while direct `B2_4day_tier0b_lean` (`17.08%`, 95% CI strictly above ODE), `B2_interp_spline` (`12.96%` Day 2), and `instantaneous` (`15.38%`) outperform finite-$\kappa$ ODE**, confirming the `M09` finding that continuous-time finite-$\kappa$ regularization does not beat unconstrained time-indexed maps on bulk 5-day RSEM time series. |
| **Part II-C: `Layer B` Panel & Untouched `2×2` *HNRNPH3*** | `36` confirmation panel genes (`20` `M02 reporting` + `16` `chr8,9,18`; `27,873` Day-3+5 emitted withheld reads) + `ENSG00000096746.17` (*HNRNPH3*) | **Strong `Oarfish` Fidelity (`r = 0.9995`), Negative Zero-Shot Transfer Reconciled by Target-Read Phase-2, Identified `2×2` Coupling in *HNRNPH3*** | `stage2_p2` matches `Oarfish stage2` at median `|Δ| = 0.00159` (`r = 0.99953`). Static Day-0 `IsoTV`-vs-`Oarfish` domain shift (`MAE 0.0854–0.0871`) causes negative zero-shot transfer (`-13.6821` vs `B0` `-13.6666`), reconciled by Phase-2 target-read EM adaptation where all `11` models converge to `-13.6093 ± 1e-5` (`B0`/`B1` slightly best). Untouched *HNRNPH3* (`5,215 / 8,598 = 60.65%` Stage-1 physical bridging reads) is structurally identified (`ker G = 0`; zero-bridge ablation loses identifiability) with strong positive `2×2` coupling $\hat{J} = +0.5234$ (`step3a_p2`, `+31.30` nats over independence, `54×` larger than $\Delta J_{\text{capture}} = +0.00971$ and `19×` larger than the anchored endpoint bulk-mixture bound `0.02753`, subject to the unconstrained Fréchet–Hoeffding bulk-mixture caveat). |

### Honest Scientific Synthesis (`R10 §3`, `R12 §4`)

Our one-shot confirmation reveals a sharp, coherent methodological takeaway across all three cohorts:
1. **Sequence & annotation features genuinely predict future isoform shifts out-of-chromosome**, cutting error substantially below persistence (`B0`/`B1`), feature-free (`A1`), and shuffled-feature (`A2_shuffled_lean`) controls on unseen `chr8, 9, 18` and `M02 reporting` genes (`31.39%` vs. `27.03%` / `16.74%` / `3.02%`), and recovering hidden-isoform `UNK` trajectories under `S3` dropout (`r = 0.9062`).
2. **However, the structured `SeqCoordODE_tier0b_lean` continuous-time ODE parameterization does NOT outperform a simpler direct spline neural map (`B2` / `B2-4day`) or instantaneous limit on bulk differentiation time courses**: on `Layer A`, `SeqCoordODE_tier0b_lean` (`31.39%`) trails `B2` (`32.11%`, `G2` failed) and `SeqCoordODE_tier0a` (`32.58%`, strictly beating `tier0b_lean` at Day 5), demonstrating classic dev-CV winner's curse from `M09`'s narrow `+0.61 pp` tie-break (`D037`); on 5-day `GSE245323`, direct `B2_4day_tier0b_lean` (`17.08%`) strictly beats finite-$\kappa$ ODE (`14.66%`).
3. **Read-level observation modeling matters critically**: cross-pipeline quantification mismatch (`IsoTV` vs. `Oarfish`, `0.085–0.087` static Day-0 MAE) overwhelms zero-shot trajectory forecasts in read space, whereas Phase-2 target-read EM re-quantification collapses all `11` models to the same read-space likelihood (`-13.6093`), and long-read physical bridging reads (`5,215 / 8,598 = 60.65%`) directly resolve structural `2×2` splicing coordination (`ker G = 0`) in *HNRNPH3* (`ENSG00000096746.17`, $\hat{J} = +0.5234$), *HNRNPD*, and *ACTN4*.

---

## 2. Part I: Frozen Post-Freeze Synthetic Benchmark (`data/test/m5/`)

### 2.1 Protocol Integrity, Optimization Convergence, & Cryptographic Single-Touch Audit (`M10-C2`, `M10-D1`, `D028`)

Part I evaluated the `5` frozen non-neural methods (`em`, `replicate_sharing`, `two_stage_replicate_sharing`, `spline`, `gp`) strictly once across `25` pre-generated datasets (`5` cells × `seeds 1000–1004`; each dataset contains `48` identifiable + `2` unidentifiable genes = `240` identifiable + `10` unidentifiable genes per 5-seed cell, totaling `1,200` identifiable and `50` unidentifiable gene-dataset evaluations per method) under frozen `12-protocol.md` (`sha256: 0aac717f...`), `configs/m5_benchmark.toml` (`sha256: e2e7454f...`), and unchanged `benchmark.source_hash() = 2ad00cd6...`. All `75/75` files under `data/test/m5/` matched their `2026-11-05` SHA-256 digests before and after execution (`all_inputs_unchanged: true`, receipt elapsed `378.5 s` / `6m 19s`, CLI wall-clock `6m 23s`).

- **Protocol `§7` / `D028` Convergence Disclosure (`Verified`)**: Zero genes had zero total reads (`n_zero_read_genes = 0`), and zero fits produced non-finite estimates (`n_nonfinite_fits = 0`). Across `base`, `low_depth`, `high_ambiguity`, and `high_noise`, `100%` of fits converged within budget (`n_budget_exhausted = 0`). In `h1_corner`, **`20` finite fits exhausted optimization budgets** (all on identifiable genes, retained per `12-protocol.md §4`, `max grad_max = 6.63e-6`):
  - `replicate_sharing`: `244 / 250` `converged_within_budget`, **`6` `budget_exhausted`** (`4` `eval_budget`, `2` `iter_budget`).
  - `spline`: `236 / 250` `converged_within_budget`, **`14` `budget_exhausted`** (`9` `eval_budget`, `5` `iter_budget`).
  - Independent sensitivity check (`chk-m10-b`): excluding all `20` budget-exhausted gene fits shifts `H1` by `-0.000235` (`-0.048076 -> -0.048310`) and `H2` by `+0.000020` (`-0.001864 -> -0.001844`), leaving every verdict completely unchanged.

### 2.2 Paired-Bootstrap Verdicts (`H1–H4`) & Empirical Bridge to Part II

| Hypothesis | Role | Verdict | Comparison (`Candidate − Reference`) | Primary Diff [95% CI] | Secondary Diff [95% CI] | Datasets (`Excluded`) |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| **`H1`** | Primary | **`supported`** | `replicate_sharing − em` (`low_depth`, `high_ambiguity`, `h1_corner`) | **`-0.0481`** `[-0.0502, -0.0459]` | `NA` | `15` (`0`) |
| **`H2`** | Primary | **`comparable`** | `replicate_sharing − two_stage_replicate_sharing` (all `5` cells) | **`-0.0019`** `[-0.0027, -0.0010]` | `NA` | `25` (`0`) |
| **`H3`** | Primary | **`inconclusive`** | `neural_ode` (excluded at M05 Task 16 Gate 1 per `D022`) | `NA` | `NA` | `NA` |
| **`H4`** | Primary | **`supported`** | `replicate_sharing − em` (Window AE & Switch Recall, all `5` cells) | **`-0.0295`** `[-0.0322, -0.0270]` | **`+0.0213`** `[+0.0077, +0.0353]` | `25` (`0`) |
| **`H4_main_only`** | Sensitivity | **`supported`** | `replicate_sharing − em` (main identifiable genes only) | **`-0.0281`** `[-0.0310, -0.0254]` | **`+0.0213`** `[+0.0077, +0.0353]` | `25` (`0`) |

- **Per-Cell Error & Harm Tradeoff (`reports/m10-part1-m5-cell-summary.tsv`, Figures 1 & 6)**:
  - In `h1_corner` (simultaneous low depth and high ambiguity), `em` Mean Gene AE reaches `0.2213`, whereas `replicate_sharing` drops it to `0.1401` (`harm_rate = 0.42%`) and increases switch recall from `0.4726` to **`0.5514`**.
  - Temporal smoothers (`spline`, `gp`) achieve lower global Gene AE in `h1_corner` (`0.1267`, `0.1163`), **but collapse switch recall to `0.3870` (`spline`) and `0.1884` (`gp`)** by oversmoothing sharp transitions. This directly motivates Part II: static smoothness priors penalize sharp developmental switches, motivating sequence-informed biological trajectory models and read-level coordination models.
  - Across `base`, `low_depth`, `high_ambiguity`, `h1_corner`, and `high_noise`, `replicate_sharing` harm rate stays strictly within **`0.42%–1.67%`**, and `two_stage_replicate_sharing` tracks joint `replicate_sharing` within `0.0019` AE (`H2` `comparable`, though joint likelihood retains a modest edge in `high_ambiguity` and `h1_corner` switch recall: `0.5514` vs. `0.4795`).
  - On the `10` structurally unidentifiable genes per cell (`50` total), all methods incur `0.199–0.260` Gene AE (expected from non-identifiability of collinear design matrices without bridging reads).

---

## 3. Part II-A: `Layer A` One-Shot Confirmation on `GSE245324` (`325` Genes)

### 3.1 Confirmation Split Integrity & `dev-prep` Parity (`M10-S3`)

Prior to unmasking `Layer A` confirmation targets, `--phase dev-prep` refitted the non-checkpointed `Layer A` baselines strictly on the `3,227` masked dev genes (`results/m7/layer_a_cohort.npz`), achieving **`0.0`** exact pointwise drift on `B0` and `B1` against `results/m9/lean_ablation/oof_predictions.npz`. For frozen `SeqDirectSpline` (`B2_tier0a`, `B2`), whose `__init__` (`src/read2iso/forecast/baselines.py:803-862`) drew initial weights from unseeded global RNG in `M09` (so frozen-code refitting produces `0.06820` max pointwise share diff on `B2_tier0a` and `0.15846` on `B2` — documented in `tm-m10-int` Finding #1 without mutating frozen `baselines.py`), runtime parity passed the configured `b2_aggregate_ll_tol = 2e-3` combined dev-OOF MN-LL gate (`Note`: `DevBaselineParityAudit` serialized `max_abs_diff_by_model` and `tolerance = 1e-10` into `layer_a_dev_prep_manifest.json` without persisting the numeric `b2_agg_ll_diff_by_model` field — flagged by `chk-m10-a`/`chk-m10-b` and logged transparently here). All `5/5` primary checkpoints matched `m10_frozen_manifest.json` file SHA-256 digests and all `35/35` `results/m9/checkpoints/*/*.pt` checkpoints verified `.pt.json` sidecar `state_sha256` on `weights_only=True` load.

### 3.2 Held-Out Confirmation Performance (`325` Genes, `438,922` Day-3/5 Reads)

| Model | Role | Dev CV Gap (%) | Conf Gap (%) | Day 5 Conf Gap (%) | Combined MN-LL | Combined DM-LL | Mean AE (All) | Mean AE (Changing, `32`) | Dir. Acc. (`313` tok) | `UNK` MAE |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Day-0 Persistence) | Comparator | `0.00%` | `0.00%` | `0.00%` | `-0.746352` | `-0.721495` | `0.05513` | `0.18122` | `6.71%` | `0.04271`* |
| `B1` (Shrunk Persistence) | Comparator | `3.37%` | `3.02%` | `3.28%` | `-0.745420` | `-0.721006` | `0.05373` | `0.17813` | `66.77%` | `0.04267` |
| `A1_no_features` | Comparator | `20.36%` | `16.74%` | `18.82%` | `-0.741187` | `-0.719293` | `0.05001` | `0.16165` | `84.98%` | `0.03659` |
| `A2_shuffled` | Diagnostic | `25.35%` | `27.07%` | `31.44%` | `-0.738000` | `-0.718326` | `0.04792` | `0.14944` | `84.03%` | `0.03561` |
| `A2_shuffled_lean` | Comparator | `25.13%` | `27.03%` | `31.84%` | `-0.738014` | `-0.718329` | `0.04781` | `0.14991` | `85.30%` | `0.03550` |
| **`SeqCoordODE_tier0b_lean`** | **Primary (Locked)** | **`28.97%`** | **`31.39%`** | **`34.40%`** | **`-0.736670`** | **`-0.717650`** | **`0.04616`** | **`0.14492`** | **`86.90%`** | **`0.03561`** |
| `B2` (`SeqDirectSpline`) | Comparator | `27.28%` | `32.11%` | `35.25%` | `-0.736445` | `-0.717603` | `0.04605` | `0.14396` | `87.86%` | `0.03563` |
| `SeqCoordODE_instantaneous` | Diagnostic | `27.65%` | `31.80%` | `34.59%` | `-0.736542` | `-0.717625` | `0.04652` | `0.14462` | `88.18%` | `0.03549` |
| `SeqCoordODE_full` | Diagnostic | `26.76%` | `32.41%` | `35.38%` | `-0.736355` | `-0.717576` | `0.04618` | `0.14514` | `87.22%` | `0.03544` |
| `SeqCoordODE_tier0a` | Diagnostic | `28.36%` | `32.58%` | `36.37%` | `-0.736301` | `-0.717483` | `0.04577` | `0.14352` | `87.86%` | `0.03570` |
| `B2_tier0a` | Diagnostic | `28.28%` | `32.77%` | `36.54%` | `-0.736241` | `-0.717478` | `0.04592` | `0.14447` | `88.50%` | `0.03610` |

*(Per `D037`, diagnostic non-primary models are reported strictly for transparency and are **never** post-hoc re-selected as primary. *`B0` `UNK` MAE `0.0427135` differs from raw Day-0 empirical `UNK` MAE `0.0427190` in §3.3 by `5.5e-6` due to `B0`'s `0.5` boundary pseudocount.)*

### 3.3 Gate `G1–G4` Outcomes & `UNK` / `S3` Analysis

- **`Gate G1` (`PASS`)**: `B2` outperforms `B1` by `+0.008975` combined MN-LL/read (`+0.012582` at Day 5), passing all three horizons.
- **`Gate G2` (`FAIL` for Primary `SeqCoordODE_tier0b_lean`)**: Primary beats `B1` (`+28.36 pp` gap closed) and beats `A2_shuffled_lean` on unmodified confirmation features (`+4.36 pp` combined, 95% CI `[+0.15, +7.62] pp`, `ΔMN-LL = +0.001344`; Day 3 `+5.79 pp`, CI `[+1.07, +8.95] pp`; **Day-5 contrast `+2.56 pp`, CI `[-1.32, +6.08] pp` crosses zero**), confirming out-of-chromosome sequence-feature generalization onto held-out chromosomes `chr8, 9, 18` (`31.10%` vs. `26.05%` `A2_shuffled_lean`). **However**, primary (`31.39%`) falls **`0.73 pp` below frozen `B2` (`32.11%`, CI `[-2.28, +0.89] pp`)** across both `site_level` (`78` genes: `37.02%` vs. `38.95%`) and `isoform_level` (`247` genes: `30.12%` vs. `30.57%`), and notably on the `20` `M02 reporting` genes (`28.86%` vs. `34.10%`). Moreover, diagnostic `SeqCoordODE_tier0a` strictly outperforms `SeqCoordODE_tier0b_lean` at Day 5 (`+1.97 pp`, CI `[+0.62, +3.53] pp`, `ΔMN-LL = +0.000776`). Comparing Dev CV to Confirmation, **the sequence-featured `B2`/`SeqCoordODE` models rose `+2.42` to `+5.65 pp`** (`26.8%–29.0%` -> `31.4%–32.8%`, Figure 2A), whereas `B1` dropped `-0.35 pp` (`3.37% -> 3.02%`) and `A1_no_features` dropped `-3.62 pp` (`20.36% -> 16.74%`), reflecting stronger sequence-predictable shifts on the confirmation chromosomes alongside winner's-curse shrinkage of `M09`'s narrow `+0.61 pp` `tier0b_lean` dev-CV tie-break.
- **`Gate G3` (`PASS`)**: Exact numerical and symmetry invariants verified on the locked 5-fold ensemble: `contraction_verified = True` (`max_contraction_ratio_excess = -0.01426 <= 0`), exact `0.0` isoform label-swap discrepancy (`< 1e-15`), `max_share_drift_vs_tight = 2.33e-7` (`13,134` vs `39,330` NFE), and `site2_only_grad_j_abs = 0.0`.
- **`Gate G4` (`PASS`) & `UNK` Decomposition (`reports/m10-part2-unk-decomposition.tsv`, Figure 3)**:
  - Observed mean `UNK` share increases monotonically from `14.95%` (Day 0) to `16.54%` (Day 3) and `18.34%` (Day 5; combined `17.44%`). `SeqCoordODE_tier0b_lean` predicts `16.48%` (Day 3; per-horizon `UNK` MAE `0.0287` vs `B0` `0.0342`) and `17.61%` (Day 5; per-horizon `UNK` MAE `0.0425` vs `B0` `0.0512`), lowering combined `UNK` MAE from `0.04272` (`Day-0 raw share`) to **`0.03561`** (`Δ = -0.00710`, 95% CI `[-0.01002, -0.00424]`, calibration slope `1.0008`).
  - `SQANTI3` decomposition (`Pardo-Palacios et al., 2024`) shows **`82.07%`** of combined Day-3/5 `UNK` reads are `Artifact` (`0.1450` mean share) vs. **`17.93%`** unmodeled biological `Isoform` (`0.0294` mean share; Day 0 `85.97%` artifact -> Day 3 `82.16%` -> Day 5 `81.92%`).
  - Under `S3` hidden-isoform dropout across all `243` `K >= 2` confirmation genes (`5`-fold ensemble for both `B1` and primary per `M10-D2(a)`), primary achieves `UNK` MAE **`0.05963`** vs. `B1` **`0.07063`** (**`Δ = -0.01099`**, 95% CI `[-0.01505, -0.00673]`, Pearson **`r = 0.9062`**).

---

## 4. Part II-B: 5-Day `GSE245323` Confirmation (`273` Genes)

Confirmation-blind `--phase dev-prep` verified **`0.0`** max abs diff across all `10` `day2` models and **`<= 2.55e-15`** across all `10` `fourday` models against `results/m9/fiveday/oof_predictions.npz` (`2,755` dev genes) prior to unmasking the `273` held-out confirmation genes (`230` isoform-level, `43` site-level; `10,948,124.45` expected counts; Figure 4, `reports/m10-part2-fiveday-confirmation.tsv`):

| Test & Horizon | `B1` | `A2_shuffled_lean` | `SeqCoordODE_tier0b_lean` (Primary) | `SeqCoordODE_tier0b_lean_instantaneous` | `B2_interp_spline` / `B2_4day_tier0b_lean` | `B2_4day_tier0a` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test 1: Held-Out Day 2 Gap Closed** | `0.11%` | `5.59%` | **`9.62%`** (`MN-LL -0.6258`) | `9.98%` | `12.96%` (`spline`) / `12.41%` (`linear`) | `NA` |
| **Test 2: 4-Horizon Combined Gap Closed** | `0.09%` | `12.88%` | **`14.66%`** (`AE 0.0797`, `Dir 73.6%`) | `15.38%` (`AE 0.0802`) | **`17.08%`** (`B2_4day_tier0b_lean`) | **`17.17%`** |
| **Test 3: Per-Day Gap Closed (`D1 / D2 / D3 / D5`)** | `0.1/0.1/0.1/0.1%` | `5.0/6.9/8.4/17.5%` | **`6.7 / 10.4 / 12.1 / 18.1%`** | `6.6 / 10.9 / 12.3 / 19.2%` | `9.7 / 14.6 / 13.1 / 20.4%` | `10.3 / 14.5 / 12.8 / 20.7%` |

- **Paired-Bootstrap Comparisons (`273` Confirmation Genes)**:
  - `SeqCoordODE_tier0b_lean` strictly outperforms `B1` on both Day 2 (`ΔMN-LL = +0.00568`, 95% CI `[+0.00067, +0.01131]`) and 4-horizon combined (`ΔMN-LL = +0.01686`, 95% CI `[+0.00478, +0.03262]`, `ΔAE = -0.00656`).
  - Point estimates beat `A1_no_features` (`+1.60 pp` 4-horizon, `+3.30 pp` Day 2) and `A2_shuffled_lean` (`+1.78 pp` 4-horizon with strictly positive 4-horizon DM-LL CI `[+2.56e-5, +2.10e-4]`; `+4.03 pp` Day 2 where Day-2 DM-LL CI `[-2.67e-5, +1.12e-4]` and both MN-LL CIs cross zero on `273` genes).
  - **Negative Dynamical Hypothesis Finding**: Direct `B2_4day_tier0b_lean` strictly outperforms `SeqCoordODE_tier0b_lean` on 4-horizon combined MN-LL (`Δ = -0.00280`, 95% CI `[-0.00535, -0.00054]`, `-2.42 pp` gap closed), and `instantaneous` edges finite-$\kappa$ on Days `2`, `3`, and `5` (`-0.72 pp` combined, CI `[-2.20 pp, +0.99 pp]`). Thus, the `M09` negative result on continuous-time finite-$\kappa$ ODE advantage over unconstrained multi-horizon maps replicates faithfully out-of-sample.
  - **`D006` Cross-Unit TPM Disclosure**: Re-evaluating the locked primary predictions against `RSEM` `TPM` proportions (which divide by effective transcript length) raises `mean_ae_tpm` to **`0.13634`** (vs. `0.07970` on expected-count shares) and shifts `direction_accuracy_tpm` to **`62.79%`** (vs. `73.63%`), confirming that count-space and molar-TPM shares are non-interchangeable (`D006`).

---

## 5. Part II-C: `Layer B` Confirmation Panel (`36` Genes) & Untouched `2×2` *HNRNPH3*

### 5.1 Panel Disjointness, Truncation Fidelity, & Zero-Shot vs. Phase-2 Adaptation (`M10-D3`)

The `Layer B` confirmation panel (`ConfirmationLayerBPanel`) contains **`36` strictly held-out confirmation genes** (`20` `M02 reporting` + `16` non-reporting `chr8, 9, 18`; `0` dev genes mixed, `164` dev genes excluded) streamed read-only from the `8` retained `panel200.bam` files (`M9-D5`) and untouched `SRR26381926.bam` (`Day 3 rep 3`). Sample-level `CoverageModel` and `SpanTruncationModel` were fit strictly on the `90%` non-withheld training reads of those `36` confirmation genes (`46,343` raw / `44,862` `step3a_p2`-emitted withheld reads across all `9` samples under SHA-256 split `seed = 0`, of which **`27,873`** are `step3a_p2`-emitted withheld reads across the `6` Day-3 and Day-5 evaluation samples).

- **EM Fidelity vs. `Oarfish 0.11.0` (`324` gene-samples, Figure 5A)**:
  - `stage2_p2` vs. `Oarfish stage2`: median `|Δ| = 0.00159`, `p95 = 0.01869`, Pearson **`r = 0.99953`**.
  - `step3a_p2` vs. `Oarfish trunc`: median `|Δ| = 0.01098`, `p95 = 0.15942`, Pearson **`r = 0.97864`** (`stage1` vs. `Oarfish trunc` `p95 = 0.2984` -> `step3a_p2` `p95 = 0.1594`, nearly halving tail error).
- **Zero-Shot `Layer A -> Layer B` Negative Transfer & Phase-2 Target-Read Reconciliation (Figure 5C)**:
  - Static Day-0 `IsoTV` (Layer A count pipeline) vs. `Oarfish` (Layer B read-space pipeline) differs by **`0.08544` (`stage2` MAE) / `0.08706` (`trunc` MAE)** on the `36` confirmation genes — an upstream quantification-domain shift larger than the entire Day-0 -> Day-5 biological isoform shift.
  - Across all `36/36` confirmation genes, evaluating frozen `Layer A` predictions zero-shot in `Layer B` read space yields negative transfer relative to `B0` under both the `(K+1)` `UNK`-augmented likelihood (`SeqCoordODE_tier0b_lean` `-13.8030` vs. `B0` `-13.7792` at `step3a_p2`) and the `K`-isoform known-only renormalized likelihood (`-13.6821` vs. `B0` `-13.6666`; zero-shot MAE vs `Oarfish stage2` `0.1280` vs `B0` `0.1120`).
  - Phase-2 read-space adaptation (`step3a_p2`, fitting directly to the `90%` training reads of Day 0, Day 3, and Day 5 under a weak forecast prior) reconciles the static domain shift: **`SeqCoordODE_tier0b_lean` rises by `+0.07283 nats/read` (`-13.6821 -> -13.6093`, cutting MAE vs `Oarfish stage2` from `0.1280` to `0.0303`), while ALL `11` models (`B0`..`SeqCoordODE_full`) converge to the same post-adaptation likelihood (`-13.60927 ± 1e-5`, with `B1`/`B0` marginally highest by `1.1e-5` nats/read)**. Thus, Phase-2 demonstrates read-space domain reconciliation via target-timepoint EM re-quantification, NOT a read-space forecasting advantage of neural models over `B0`/`B1`.

### 5.2 Untouched Complete `2×2` Confirmation Case Study: `ENSG00000096746.17` (*HNRNPH3*)

> **Gene-Symbol Provenance Erratum (`Verified` via HGNC/Ensembl & Local GFF/SQANTI)**: Ensembl `ENSG00000096746.17` (`chr10:68332065–68343191(+)`, annotated transcripts `ENST00000265866.11` & `ENST00000354695.5`) is human **`HNRNPH3`** (*Heterogeneous Nuclear Ribonucleoprotein H3*, an RNA-binding splicing factor; human `RRP12` is `ENSG00000052749`). Pre-audit `configs/m10_confirmation.toml` and raw `reports/m10-part2-layer-b-2x2.tsv` carried an initial `"RRP12"` display-string typo for `ENSG00000096746.17`; raw receipts and TSVs remain untouched to preserve cryptographic single-touch immutability, while all numbers, alignments, lengths, and identifiability proofs are exact for `ENSG00000096746.17` (*HNRNPH3*).

| Observation Stage | Stage-1 Phys. / Weighted `d_dot` Reads* (`Frac`) | $\hat{J}_{\text{3D}}$ (`coord_3d`) | `coord_3d` LL | `Indep.` (`J=0`) LL | `ΔLL` vs. Indep. | Converged | `ker G` Dim (`Has J?`) | Zero-Bridge `Has J?` | Profile Support `[lo, hi]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `stage1` | **`5,215`** (`0.6065`) | `+0.5701` | `-7,797.99` | `-7,835.00` | `+37.01` | `True` | `0` (`False`) | `True` | `[0.50, 0.60]` |
| `stage2_p1` | `8,598`* (`1.0000`*) | `+0.5408` | `-16,738.61` | `-16,771.93` | `+33.32` | `True` | `0` (`False`) | `True` | `[0.40, 0.60]` |
| `stage2_p2` | `8,598`* (`1.0000`*) | `+0.5315` | `-16,572.02` | `-16,604.29` | `+32.27` | `False` | `0` (`False`) | `True` | `[0.40, 0.60]` |
| `step3a_p1` | `8,598`* (`1.0000`*) | `+0.5243` | `-127,439.95` | `-127,471.33` | `+31.38` | `True` | `0` (`False`) | `True` | `[0.40, 0.60]` |
| **`step3a_p2`** | `8,598`* (`1.0000`*) | **`+0.5234`** | **`-128,172.54`** | **`-128,203.84`** | **`+31.30`** | **`True`** | **`0` (`False`)** | **`True`** | **`[0.40, 0.60]`** |

*\*Physical Bridging Read Disclosure (`Verified`, `chk-m10-a` `HIGH-3`): True Stage-1 physical alignment-bridging read counts are **`5,215 / 8,598` (`60.65%`)** for *HNRNPH3* (and `13,906 / 18,429 = 75.46%` for *HNRNPD*, `4,368 / 7,902 = 55.28%` for *ACTN4*). At `stage2`–`step3a`, isoform-specific coverage/truncation weights break exact cancellation in `layerb.py`'s algebraic `d_dot > 1e-12` diagnostic so `n_bridging_reads_total` reports all `8,598` reads. Structural identifiability is genuinely driven by the `5,215` physical Stage-1 bridging reads (`stage1` already achieves `ker G = 0` and `ΔLL = +37.01`, and ablating bridging reads restores `ker G` non-identifiability).*

- **Identifiability & Confounder Controls (`Verified` via `SymPy` + `float64`, `EQ-3`)**:
  - Under `read2iso`'s centered binary basis ($\tilde{b}_a = b_a - \frac{1}{2} \in \{-\frac{1}{2}, +\frac{1}{2}\}$), the exact proportional-to-length capture offset for *HNRNPH3*'s canonical `2×2` isoform lengths `(2298, 2310, 2329, 2364)` nt (`canonical_perm = (1, 2, 3, 0)`, `274 nt` intervening distance) is $\Delta J_{\text{capture}} = \log\!\left(\frac{2298 \times 2364}{2310 \times 2329}\right) = +0.009708$ (`54×` smaller than $\hat{J} = +0.5234$).
  - The anchored 2-subpopulation early/late endpoint bulk-mixture bound is $|J_{\text{bulk}}| \le 0.02753$ (`19×` smaller than $\hat{J} = +0.5234$). **Mandatory Bulk-Mixture Caveat**: Because *HNRNPH3* is measured in bulk RNA-seq, unconstrained heterogeneous cell-state subpopulations can in principle induce arbitrarily large $|J_{\text{bulk}}|$ up to the Fréchet–Hoeffding bounds whenever $0 < \Psi_1, \Psi_2 < 1$; resolving single-cell cis-coordination vs. subpopulation mixture requires single-cell long-read sequencing.
  - Note also that `stage2_p2` flagged `coord_3d_converged = False` (while primary `step3a_p2` and `3` other stages converged with `True`, all agreeing closely within `+0.5234 .. +0.5701`; dev *HNRNPD* flagged `coord_3d_converged = False` across all `5` stages alongside its truncation-driven sign reversal).

---

## 6. Scientific Validation (`R12`), Reproducibility (`M10-C4`), & Literature Provenance (`R13`)

- **`R12 §2` Seven-Step Symbolic + Numerical Equation Checks ([r12-equation-checks.json](../docs/m10-confirmation-and-report/evidence/r12-equation-checks.json))**: All `4/4` core equations achieved **`checked`** status in `SymPy 1.14.0` + `NumPy 2.5.3` (`float64`):
  - `EQ-1`: Exact `12-protocol.md §§5–6` 4-way `H1`/`H2` superiority partition and 2-part `H4` non-inferiority partition verified via SymPy `Interval`/`Union`/`Intersection` algebra across all `5` $L$-regimes and cross-checked with `0` mismatches against production `classify_superiority_verdict` (`10,008` intervals) and `classify_h4_noninferiority_verdict` (`2,000` pairs + live `H1`/`H2`/`H4` CIs).
  - `EQ-2`: 5-fold ensemble mean renormalization (`max_simplex_err = 4.44e-16`, swap equivariance `< 1.11e-16`, Jensen concavity verified).
  - `EQ-3`: Centered-basis *HNRNPH3* (`ENSG00000096746.17`) exact $\Delta J_{\text{capture}} = +0.009707763534509516$, actual anchored endpoint bulk-mixture bound `0.027531483` (`diff < 1e-12`), and unconstrained Simpson falsification.
  - `EQ-4`: Exact `Artifact + Isoform == Total UNK` conservation (`max err < 2.3e-16`; `0.0` on live `325` genes) and `0/0 -> NA` boundary.
- **`R12 §3` Two-Checker Independent Verification ([consultation-m10-report.md](../docs/m10-confirmation-and-report/consultation-m10-report.md))**: Two concurrent isolated `Team Manager` (`advisory-checker`) audits (`chk-m10-a` & `chk-m10-b`) independently verified all cryptographic single-touch receipts, frozen hashes, and raw numerical outputs (zero fabricated numbers; zero confirmation re-runs required) and uncovered `ENSG00000096746.17 = HNRNPH3`, the initial `EQ-1` script error, omitted `h1_corner` `budget_exhausted` counts, Stage-1 physical bridging-read distinction, Render Provenance hash duplication, and HTML disclosure gaps—all remediated deterministically from saved outputs.
- **Deterministic CLI Regeneration (`M10-C4`, [reproducibility-check.json](../docs/m10-confirmation-and-report/evidence/reproducibility-check.json))**: Running `scripts/m10_build_figures_and_site.py` twice (production vs. independent scratch directory) produced **`14/14` 100% byte-identical SHA-256 digests** across all `6` SVGs in `reports/figures/`, all `6` SVGs in `read2iso-report/figures/`, `index.html`, and `styles.css`. Running `--recompute-tables-only` on both Part I and Part II reproduced **`8/8` `reports/m10-*.tsv` files byte-for-byte identically to their finalized `single_touch_receipt.json` hashes**.
- **Public-Repo Safety Audit (`M10-D4`)**: `validate_static_site` passed on `read2iso-report/` with `checked_local_assets = 17`, `missing_local_assets = ()`, `unexpected_files = ()` (strict `8`-file allowlist `index.html`, `styles.css`, `figures/*.svg`, `0644` permissions), `public_safety_violations = ()`, `external_cdn_resource_hits = ()`, active `checked_numeric_anchors > 0`, and off-site manifest `results/m10/site_build_manifest.json`.
- **Live Literature Provenance (`R13`, [r13-citations.md](../docs/m10-confirmation-and-report/evidence/r13-citations.md))**: All `11` external references were verified live via `search_web` (`2026-11-20`) by both `Lead Scientist` and both independent checkers: Ulicevic et al. (2024, *Mol. Syst. Biol.*, `10.1038/s44320-024-00039-4`, `GSE245324`/`GSE245323`), Zare Jousheghani et al. (2025, *Bioinformatics*, `10.1093/bioinformatics/btaf240`), Vinyard et al. (2025, *Nat. Mach. Intell.*, `10.1038/s42256-025-01150-3`), Chen et al. (2018, *NeurIPS*, `arXiv:1806.07366`), Pardo-Palacios et al. (2024, *Nat. Methods*, `10.1038/s41592-024-02229-2`), Li & Dewey (2011, *BMC Bioinformatics*, `10.1186/1471-2105-12-323`), Huang & Sanguinetti (2016, *Bioinformatics*, `10.1093/bioinformatics/btw364`), Li et al. (2018, *Ann. Appl. Stat.*, `10.1214/17-AOAS1100`), Jones & Ruzzo (2021, *NAR Genom. Bioinform.*, `10.1093/nargab/lqab046`), Langmead et al. (2009, *Genome Biol.*, `10.1186/gb-2009-10-3-r25`), and Li (2018, *Bioinformatics*, `10.1093/bioinformatics/bty191`).

---

## 7. Scope Boundaries & Explicit Limitations (`R10 §3`, `R12 §4`)

1. **Single Differentiation System**: All real-data evaluations (`GSE245324`, `GSE245323`) come from a single human *in vitro* neurogenesis system (Ulicevic et al., 2024); cross-tissue or perturbation generalization is untested.
2. **Locked Primary `G2` Failure & Finite-$\kappa$ Null Result**: `SeqCoordODE_tier0b_lean` did not beat direct spline `B2` on `Layer A` (`31.39%` vs. `32.11%`) nor `B2-4day`/`instantaneous` on 5-day `GSE245323` (`14.66%` vs. `17.08%`/`15.38%`). Future work should test whether denser temporal sampling or single-cell trajectories separate continuous-time ODE dynamics from direct time-indexed maps.
3. **Quantification Domain Coupling (`Layer A -> Layer B`)**: Static Day-0 `IsoTV`-vs-`Oarfish` disagreement (`MAE 0.085–0.087`) prevents zero-shot cross-pipeline transfer; Phase-2 target-read EM adaptation reconciles the likelihood domain but causes all `11` models (`B0`..`SeqCoordODE`) to converge to `-13.6093`, conferring no post-adaptation forecasting edge over persistence.
4. **Bulk RNA-Seq Cell-Mixture Identifiability**: Even with `5,215` physical Stage-1 bridging reads and `ker G = 0` in *HNRNPH3* (`ENSG00000096746.17`), bulk RNA-seq cannot rule out unconstrained heterogeneous cell-state mixtures (Fréchet–Hoeffding bounds) without single-cell long-read validation.
5. **Part I `H3` Scope (`D022`)**: Sequence-blind `neural_ode` and its original `D010` neural `two_stage` comparator remained excluded per frozen `12-protocol.md` (`H3 = inconclusive`), while `two_stage_replicate_sharing` (`D021`) was evaluated as the `H2` comparator (`comparable`).
