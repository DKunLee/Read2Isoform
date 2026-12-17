# Milestone `M09` Report — `Option B` Lean `Tier 0b` Ablation, 5-Day `GSE245323` Continuous-Time Validation, Real `9`-Sample `GSE245324` `Layer B` Case Studies, and `M10` Model Freeze

-   **Milestone & Owner**: `M09` (`Research`) — `Lead Scientist` (`milestone-owner`, `gemini-4-neon-xhigh`)
-   **Governing Plan & Contracts**: [milestone-plan.md](../docs/m09-fiveday-and-layerb/milestone-plan.md) (`v1.2`), [README.md](../docs/m09-fiveday-and-layerb/README.md) (`v2.1`), [interface-contract-tier0b-lean-freeze.md](../docs/m09-fiveday-and-layerb/interface-contract-tier0b-lean-freeze.md) (`v1.1`), [interface-contract-fiveday.md](../docs/m09-fiveday-and-layerb/interface-contract-fiveday.md) (`v1.1`), [interface-contract-layerb.md](../docs/m09-fiveday-and-layerb/interface-contract-layerb.md) (`v1.2`)
-   **Authorizations**: CEO execution authorization (`2026-11-19T16:29:19-05:00`, `Q1` full `9`-sample cohort, `Q3` strict `< 200` dev-gene gate, `M9-S1`–`M9-S5`, `M9-D1`–`M9-D5`) + CEO Phase 4C transport amendment (`2026-11-19T21:09:43-05:00`, Safeguard `M9-D6` `us-east-1` AWS S3 full `.sra` + MD5 + `1,000`-read EBI parity gate)
-   **Verified Code Baseline & Data Hygiene**: Git branch `m09-fiveday-and-layerb` (`f50e968` + accepted integrated `M09` working tree); **`benchmark.source_hash() == "2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36"`** (`0` bytes changed in all `14` frozen `M01–M07` top-level `src/read2iso/*.py` modules and `src/read2iso/forecast/{features,baselines,cellstate}.py`); all `325` `D037` confirmation genes (`309` `chr8, 9, 18` + `16` off-`chr8, 9, 18` `M02` `reporting`), `data/test/m5/` (`75/75` files), `.harness/` (`906/906` files), and `data/real/m6/SRR26381926/` (`29/29` files) remain strictly untouched ([verify_m09_all_integrity.py](../docs/m09-fiveday-and-layerb/scratch/verify_m09_all_integrity.py), `exit 0`).
-   **Primary Experimental Provenance**: [m09-t04-experiments.md](../docs/m09-fiveday-and-layerb/evidence/m09-t04-experiments.md), [r12-equation-checks.json](../docs/m09-fiveday-and-layerb/evidence/r12-equation-checks.json), [r13-citations.md](../docs/m09-fiveday-and-layerb/evidence/r13-citations.md), [m09-sra-vs-ebi-parity.json](../docs/m09-fiveday-and-layerb/evidence/m09-sra-vs-ebi-parity.json).

--------------------------------------------------------------------------------

## 1. Executive Summary (`Verified` Against Primary Outputs)

Milestone `M09` executes the four development-phase investigations required before `M10`'s strictly one-shot confirmation evaluation (`D034`–`D037`, CEO `Option B` scope):

1.  **`Option B` Lean `Tier 0b` Resolves `M08`'s `site_level` Variance Crash & Wins the `M10` Freeze (`M09-C2`, `M09-C4`, `H-M09-1` Supported with Subgroup Nuance)**:
    -   Cutting `SeqCoordODE`'s site/pair pathway `115×` (`17,500 -> 152` parameters: zero-bias RMS-scaled linear `lean_site_linear` + rank-`2` symmetric bilinear `lean_pair` with `lean_site_weight_decay = 0.1`, while preserving `16D` `tier0b_iso` inside `iso_head`) lifts `713` `site_level` genes by **`+8.46 pp`** (`18.29% -> 26.75%`) and boosts `2,514` `isoform_level` genes to **`29.48%`** (`+1.65 pp` over `SeqCoordODE_tier0a`'s `27.83%`).
    -   Across all **`3,227` `GSE245324` development genes (`4,687,722` reads)**, **`SeqCoordODE_tier0b_lean`** finishes `#1` overall (**`28.97%` Combined Gap Closed**, `Day 3 = 24.18%`, `Day 5 = 34.12%`, `DM-LL = -0.692180`, `Dir Acc = 89.88%`), strictly beating its fresh retrained shuffled control **`A2_shuffled_lean`** (`+3.84 pp`, `95% CI [+2.05, +5.67 pp]`; `MN-LL [+0.000514, +0.001555]`; `DM-LL [+0.000605, +0.000967]`), `SeqCoordODE_full` (`+2.21 pp [+0.89, +3.62 pp]`, ineligible — preserves `M08` `Gate G2 = FAIL`), `B2` (`+1.69 pp [+0.14, +3.48 pp]`), and `B1` (`+25.60 pp [+22.45, +28.60 pp]`), while passing **`Gate G3`** (`swap = 0.0`, `drift = 2.15e-7`) and **`Gate G4`** (`UNK MAE = 0.03422` vs. Day-0 `0.03981`; `S3 r = 0.8861`).
    -   Under the pre-registered `M09-C4` rule (`tie_break = 0.10 pp`), **`SeqCoordODE_tier0b_lean`** is locked in `results/m9/m10_frozen_manifest.json` with all `5` pickle-free (`weights_only=True`) fold checkpoints verified to exact **`0.0`** round-trip drift (`35/35` checkpoints across `7` models). *Honest nuance*: overall `tier0b_lean - tier0a` (`+0.61 pp [-0.81, +2.16 pp]`) crosses `0`, and `SeqCoordODE_tier0a` (`28.36%` overall) still leads within `site_level` (`30.64%` vs. `26.75%`) and on 5-day `GSE245323` (`13.11%` vs. `12.36%`).
2.  **5-Day `GSE245323` Dynamical Validation (`24` Samples, `2,755` Dev Genes, `120.0M` Reads — `M09-C1`, `M09-C2`, `H-M09-2` & `H-M09-3` Partially Supported / Mixed)**:
    -   Strict 1-to-1 `GENCODE v28 <-> v32` `SQANTI3` FSM mapping clears the `Q3` `< 200` gate by **`13.8×`** (**`2,755` dev genes**: `354` `site_level`, `2,401` `isoform_level`; `273` confirmation genes `100%` `NaN`-masked post-Day-0; `0` duplicate-`ENST` collisions; `Q3` survival `{10.0: 2757, 15.0: 2756, 20.0: 2755}`).
    -   **Test 1 (Held-Out `Day 2` Interpolation)**: `CellStateNODE` $\mathbf{c}(2)$ L2 error (`mean 0.0632`, `median 0.0569`) beats `linear_chord` (`0.0852`) and `cubic_spline` (`0.0677`) in **`4/5` folds** on strongly curved differentiation (`92.7°–95.6°` 5-day bend). On $\pi_g(2)$ (`39.72M` reads), `tier0b_lean` (`5.57%`) and `tier0a` (`4.91%`) strictly beat `B1` (`0.05%`, `CI > 0`), and `tier0b_lean` numerically exceeds `B2_interp_linear` (`4.82%`), `B2_interp_spline` (`4.51%`), and `A2_shuffled_lean` (`5.03%`), **but 95% CIs vs. `B2_interp_*`/`A2` cross `0`** and `tier0a_instantaneous` (`6.41%`) outperforms finite-$\kappa$ when Day 2 is omitted.
    -   **Test 2 (4-Horizon Path Constraint)**: Both **`SeqCoordODE_tier0a` (`13.11%`)** and **`SeqCoordODE_tier0b_lean` (`12.36%`)** significantly outperform matched unconstrained 4-output `B2-4day` on `MN-LL` & `Gap Closed` (`tier0a`: `+1.45 pp [+0.22, +2.77 pp]`; `tier0b_lean`: `+1.61 pp [+0.29, +2.92 pp]`), directly supporting the shared 2D path constraint over free multi-horizon regression.
    -   **Test 3 (Finite-$\kappa$ Lag) & `D006` `TPM`**: `SeqCoordODE_tier0a` beats `instantaneous` combined (`+1.52 pp [+0.035, +3.49 pp]`, `MN-LL CI > 0`, `median kappa_unk = 1.45` vs. `kappa_iso = 3.74 day^-1`), and `SeqCoordODE_tier0b_lean` strictly beats `instantaneous` on **Day 1** (`+3.68 pp [+1.23, +6.40 pp]` on both `MN-LL` & `DM-LL`), whereas **Day 5** favors `instantaneous` (`DM-LL CI < 0`), indicating detectable lag primarily at the `24 h` horizon and in `UNK` dynamics rather than equilibrium Day 5. In `D006` `TPM` units, `B2_4day_tier0a` (`0.1326` MAE, `59.9%` dir) slightly edges `SeqCoordODE` (`0.1350–0.1354`, `57.6%–59.0%`).
3.  **Real `9`-Sample `GSE245324` `Layer B` Case Studies (`58,992,252` Reads, `164` Dev Genes — `M09-C3`, `H-M09-4` Mixed: Truncation & *ACTN4* Supported, Zero-Shot `Layer A -> B` Transfer Falsified)**:
    -   All `9` ONT runs (`8` fetched from `us-east-1` AWS S3 full `.sra` under `M9-D6` with `8/8` MD5, `8/8` exact read counts, and **`0/1,000` EBI `(QNAME, SEQ, QUAL, is_withheld)` parity mismatches**, plus untouched `data/real/m6/SRR26381926/`) were aligned and quantified (`M9-D5` `200`-gene panel BAMs `6.23 GiB` retained for `M10`; `36` confirmation genes excluded pre-EM; `unk_weights_source = "day0_mean_num_reads"`).
    -   **`SpanTruncationModel` (`step3a_p1/p2`) Real-Data Validation**: Across all `1,476` real gene-samples (`164 × 9`), `step3a_p2` moves estimates **`23.9%` closer** to `Oarfish --model-truncation` than static `stage2_p2` (`median |Δ| = 0.00777` vs. `0.01021`, `p95 = 0.2337` vs. `0.2442`, `r = 0.9535` vs. `0.9497`) while `stage2_p2` reproduces `Oarfish --model-coverage` (`median |Δ| = 0.00129`, `r = 0.98395`).
    -   **Unequal-Length *HNRNPD* (`1,494–2,984 nt`, `2.00×`, $\Delta J_{\text{capture}} = -0.6077$) vs. Near-Equal *ACTN4* (`3,850–3,884 nt`, `1.009×`, $\Delta J_{\text{capture}} = -0.0070$)**: Both genes have abundant bridging reads (`13,906` / `75.5%` on *HNRNPD*; `4,368` / `55.3%` on *ACTN4*), full-rank $\ker G = \{0\}$, and sharp profile support ($\Delta\ell_{\text{prof}} = 4,037–5,058$ and `340–347`), collapsing cleanly to `ker_g_has_j_component = True` and `[-4, +4]` under zero-bridge controls. Crucially, ***HNRNPD*'s inferred $J$ flips sign monotonically with truncation modeling** (`-0.439` `stage1` [`Oarfish s1 -0.461`] -> `+0.160` `stage2_p2` [`Oarfish s2 +0.159`] -> `+0.618` `step3a_p2` -> `+1.224` `Oarfish trunc`), proving that length-free `Stage 1` cannot establish $J$ sign on `2×`-unequal transcripts; whereas ***ACTN4* is stage-invariant and strongly negative** ($\hat{J}_{3\text{D}} \in [-0.964, -0.903]$ across all `5` models, `Oarfish` `-1.07` to `-1.93`), opposite in sign and `2.5×` larger than its endpoint-anchored bulk mixture bound (`+0.370`, unconstrained bulk caveat preserved).
    -   **Honest Negative Finding — Zero-Shot `Layer A -> Layer B` Transfer**: Frozen `Layer A`-trained forecasts underperform `B0`/`B1` on `Layer B` withheld reads (`tier0b_lean - B1 = -0.0170` to `-0.0222 nats/read`, `95% CI < 0`) due to a **`0.0968–0.1262` Day-0 static quantifier domain shift** between `GSE245324`'s published `IsoTV` counts and `minimap2/Oarfish` alignments plus `IsoTV`-specific `UNK` drift, even though `tier0b_lean` still beats `A2_shuffled_lean` zero-shot on `stage1` (`+0.01182 [+0.00093, +0.02435]`), matches `Layer B` direction on `23/32 = 71.88%` of changing isoforms (`r = 0.7425`), and **Phase-2 read-space adaptation** reduces *ACTN4* MAE **`5.1×`** (`0.1927 -> 0.0378`, `#1` of `11` models) and *HNRNPD* MAE **`2.7×`** (`0.0671 -> 0.0251`).

--------------------------------------------------------------------------------

## 2. Phase 4A: `Option B` Lean `Tier 0b` Development Ablation & `M10` Freeze (`M09-C2`, `M09-C4`)

### 2.1 Architectural Resolution of `M08`'s `site_level` Variance Crash (`M9-S2`, `M9-D2`)

`M08` diagnosed that `SeqCoordODE_full` (`26.76%` Combined Gap Closed, pre-registered `Gate G2 = FAIL`) improved `2,514` `isoform_level` genes (`27.83% -> 28.72%`) via `16D` `tier0b_iso`, while its `17,500`-parameter nonlinear `MotifScannerEncoder` + `site_head` + `512`-output `pair_head` overfitted the `713` `site_level` genes (`30.64% -> 18.29%`). `SeqCoordODE_tier0b_lean` (`src/read2iso/forecast/model.py`) replaces the nonlinear site/pair MLPs with a **`152`-parameter** strongly regularized (`lean_site_weight_decay = 0.1`) odd-symmetric linear site readout (`48` weights, `bias=False`) + rank-`2` symmetric bilinear pair readout (`104` parameters) directly on training-fold RMS-scaled `24D` motif contrasts $\tilde{\Delta\mathbf{r}}_m$ computed window-directly from `features.site_windows[m]` with persistent registered buffer `_motif_delta_rms` (`M9-D2`) and non-saddle initialization of `lean_pair_u`.

### 2.2 5-Fold Chromosome-Grouped `GSE245324` CV Results (`3,227` Dev Genes, `4,687,722` Reads — `Verified`)

Source: [reports/m9-tier0b-lean-cv.tsv](./m9-tier0b-lean-cv.tsv) and `results/m9/lean_ablation/lean_ablation_summary.json` (`wall = 2,464.53 s`, `peak RSS = 1,120.69 MiB`, `325` confirmation genes masked):

| Model | Combined MN-LL | Combined DM-LL | Combined Gap Closed | Day 3 Gap | Day 5 Gap | Mean AE (All / Chg) | Dir Acc (`n=3,220`) | `isoform_level` (`2,514`) | `site_level` (`713`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Day-0 Persistence) | `-0.716455` | `-0.695581` | `0.00%` | `0.00%` | `0.00%` | `0.05182 / 0.14724` | `6.21%` | `0.00%` | `0.00%` |
| `B1` (Shrunk Persistence) | `-0.715573` | `-0.695106` | `3.37%` | `3.27%` | `3.48%` | `0.05074 / 0.14456` | `71.46%` | `3.16%` | `4.29%` |
| `A1_no_features` | `-0.711126` | `-0.693505` | `20.36%` | `18.66%` | `22.20%` | `0.04731 / 0.12857` | `82.95%` | `19.74%` | `23.07%` |
| `A2_shuffled_lean` (retrained) | `-0.709878` | `-0.692958` | `25.13%` | `21.12%` | `29.45%` | `0.04610 / 0.11904` | `87.17%` | `25.02%` | `25.62%` |
| `A2_shuffled` (retrained) | `-0.709821` | `-0.692947` | `25.35%` | `21.67%` | `29.31%` | `0.04629 / 0.11759` | `86.24%` | `25.93%` | `22.83%` |
| `SeqCoordODE_full` *(M08 G2 FAIL)* | `-0.709454` | `-0.692381` | `26.76%` | `21.98%` | `31.89%` | `0.04473 / 0.11059` | `88.76%` | `28.72%` | `18.29%` |
| `B2` (Direct Spline) | `-0.709316` | `-0.692323` | `27.28%` | `22.81%` | `32.10%` | `0.04448 / 0.11078` | `89.13%` | `28.77%` | `20.84%` |
| `SeqCoordODE_instantaneous` | `-0.709220` | `-0.692259` | `27.65%` | `22.25%` | `33.45%` | `0.04442 / 0.11004` | `89.04%` | `29.24%` | `20.79%` |
| `B2_tier0a` | `-0.709055` | `-0.692196` | `28.28%` | `23.08%` | `33.88%` | `0.04422 / 0.11039` | `88.88%` | `28.08%` | `29.16%` |
| `SeqCoordODE_tier0a` | `-0.709035` | `-0.692190` | `28.36%` | `23.98%` | `33.07%` | `0.04402 / 0.10942` | `89.69%` | `27.83%` | **`30.64%`** |
| **`SeqCoordODE_tier0b_lean` (`M10` Frozen)** | **`-0.708874`** | **`-0.692180`** | **`28.97%`** | **`24.18%`** | **`34.12%`** | `0.04425 / 0.10965` | **`89.88%`** | **`29.48%`** | `26.75%` |

**Paired `2,000`-Draw Gene-Bootstrap 95% CIs (`SeqCoordODE_tier0b_lean` minus Reference, Combined Horizon — `Verified`)**:

| Comparison | $\Delta$ MN-LL/read `[95% CI]` | $\Delta$ DM-LL/read `[95% CI]` | $\Delta$ Gap Closed `[95% CI]` | Strictly Positive LL? |
| :--- | :---: | :---: | :---: | :---: |
| `tier0b_lean - A2_shuffled_lean` | `+0.001004 [+0.000514, +0.001555]` | `+0.000778 [+0.000605, +0.000967]` | `+3.84 pp [+2.05, +5.67 pp]` | **`True`** |
| `tier0b_lean - SeqCoordODE_full` | `+0.000579 [+0.000245, +0.000923]` | `+0.000201 [+0.000105, +0.000324]` | `+2.21 pp [+0.89, +3.62 pp]` | **`True`** |
| `tier0b_lean - B2` | `+0.000441 [+0.000035, +0.000914]` | `+0.000143 [+0.000049, +0.000247]` | `+1.69 pp [+0.14, +3.48 pp]` | **`True`** |
| `tier0b_lean - B1` | `+0.006699 [+0.005560, +0.007918]` | `+0.002926 [+0.002554, +0.003342]` | `+25.60 pp [+22.45, +28.60 pp]` | **`True`** |
| `tier0b_lean - B2_tier0a` | `+0.000180 [-0.000139, +0.000542]` | `+0.000016 [-0.000061, +0.000094]` | `+0.69 pp [-0.54, +2.08 pp]` | `False` (CI crosses `0`) |
| `tier0b_lean - SeqCoordODE_tier0a` | `+0.000160 [-0.000209, +0.000563]` | `+0.000010 [-0.000068, +0.000086]` | `+0.61 pp [-0.81, +2.16 pp]` | `False` (CI crosses `0`) |

### 2.3 `Gates G3 & G4` and Pre-Registered `M10` Single-Model Freeze (`M09-C4`, `M9-S5` — `Verified`)

-   **`Gate G3` (`SeqCoordODE_tier0b_lean`)**: **`PASS`** — `max_label_swap_discrepancy = 0.0` (`< 1e-15`), `max_share_drift_vs_tight = 2.147e-7` (`<= 1e-3`; `nfe_standard = 2,684`, `nfe_tight = 8,114`), `contraction_verified = true` (`max_contraction_ratio_excess = -0.1257`), `site2_only_grad_j_abs = 0.0`.
-   **`Gate G4` (`SeqCoordODE_tier0b_lean`)**: **`PASS`** — `model_unk_mae_all = 0.03422` vs. Day-0 `0.03981` (`delta = -0.00560 [-0.00651, -0.00466]`); `S3` hidden-isoform recovery `r = 0.8861`, `MAE = 0.05984` vs. persistence `0.06889` (`delta = -0.00905 [-0.01031, -0.00778]`); `observed_unk_artifact_read_fraction = 77.35%`.
-   **`M09-C4` Eligibility & Freeze Lock (`results/m9/m10_frozen_manifest.json`)**:
    -   `SeqCoordODE_full`: **`ineligible`** (`rejection_reasons = ["failed_beats_A2_shuffled"]`, `a2_combined_ci95 = [-0.000234, +0.000956]`, preserving `M08`'s original `Gate G2 = FAIL` per `D037`).
    -   `SeqCoordODE_tier0a`: **`eligible`** (`28.36%` Combined Gap Closed, `DM-LL = -0.692190`).
    -   **`SeqCoordODE_tier0b_lean`**: **`eligible` & SELECTED** (`28.97%` Combined Gap Closed, `+0.61 pp > 0.10 pp` tie-break margin over `tier0a`, `DM-LL = -0.692180`, `primary_inference_rule = "5fold_ensemble_mean_renormalized"`).
    -   **Persisted Checkpoints (`35/35` exact `0.0` round-trip drift; `5/5` selected folds verified via `torch.load(..., weights_only=True)` + SHA-256 + `_motif_delta_rms`)**:
        -   `fold0.pt`: `ba4dbba66d1c6fb3b2b07eadefb16a378b0199f042f299f0f7e1fbdc2c533525`
        -   `fold1.pt`: `a396000525ae20ccc6df87c7e31df7f54f4468d6217224857c6bbb23e1b3f730`
        -   `fold2.pt`: `c3c802398c99af08e09a51df33d02b42b970fa4859d7efbe88469b51c4313785`
        -   `fold3.pt`: `9db3e6d26fc8089c83495d946e978f6920b21335b6d027eeacdd8f4723af57ca`
        -   `fold4.pt`: `8f85231b06e95c0472801c649c3848be9f555f662a46bde9c435b0459156a4ec`
-   **`H-M09-1` Verdict**: **Supported with honest subgroup nuance.** Lean parameterization eliminated `M08`'s `site_level` overfitting (`+8.46 pp`) and achieved the `#1` overall `GSE245324` score (`28.97%`, strictly beating `A2_shuffled_lean` and `SeqCoordODE_full`), though `tier0a` remains stronger specifically within `site_level` (`30.64%` vs. `26.75%`), suggesting canonical 5-RBP motif densities add modest signal on `~570` training `site_level` genes while `16D` `tier0b_iso` drives the overall win on `2,514` `isoform_level` genes.

--------------------------------------------------------------------------------

## 3. Phase 4B: 5-Day `GSE245323` Continuous-Time Dynamical Validation (`M09-C1`, `M09-C2`)

### 3.1 `GENCODE v28 <-> v32` 1-to-1 FSM Crosswalk & Confirmation Masking (`M09-C1`, `Q3`, `M9-S1`, `M9-D3` — `Verified`)

Source: [reports/m9-gse245323-mapping-audit.tsv](./m9-gse245323-mapping-audit.tsv) and `results/m9/fiveday/fiveday_validation.json` (`GSE245323_RAW.tar` `122,634,240` bytes, `sha256 = 09d49079...`, `24` RSEM samples `Day 0: 5, Day 1: 5, Day 2: 5, Day 3: 4, Day 5: 5`; `wall = 3,387.73 s`, `peak RSS = 1,239.67 MiB`):

-   Out of `3,552` usable `GSE245324` genes: **`3,028` mapped cleanly** (`2,755` development: **`354` `site_level` + `2,401` `isoform_level`**; **`273` confirmation genes `100%` `NaN`-masked post-Day-0** in both `token_counts_flat` and `token_tpm_flat`).
-   Excluded (`524` genes): `330` `no_fsm`, `179` `single_token`, `10` `missing_in_rsem`, `5` `low_count`, and **`0` `duplicate_enst`** collisions.
-   Transcript ID crosswalk: `2,314` exact-version `ENST` matches + `2,086` base-ID matches across `GENCODE v28 <-> v32` (`Ulićević et al., 2024`, [1], [7]).
-   **`Q3` Survival Gate**: Passed by **`13.8×`** (`2,755 >= 200`); read-only survival counts across `min_sample_count` $\in \{10.0, 15.0, 20.0\}$ are `{10.0: 2757, 15.0: 2756, 20.0: 2755}`.
-   **5-Day `Gate G3`**: **`PASS`** (`max_label_swap_discrepancy = 0.0`, `max_share_drift_vs_tight = 3.314e-7`, `contraction_verified = true`).

### 3.2 Test 1: Held-Out `Day 2` Continuous-Time Interpolation (`M9-S3`, `H-M09-2` — `Verified`)

With all `5` `Day 2` samples strictly withheld from PCA basis estimation, `CellStateNODE` fitting, and forecasting (`0.0` Day-2 leakage verified in blind `Oracle 2`):

-   **Latent Cell-State $\mathbf{c}(2)$ Euclidean Error (5 Folds, Full 5-Day Bend `92.7°–95.6°`, Day-2-Holdout Bend `81.7°–83.1°`)**:
    -   **`CellStateNODE` (`ode`)**: **`mean = 0.06318`, `median = 0.05693`** (`fold 0–4`: `0.0569, 0.0520, 0.0517, 0.0576, 0.0976`) — beats both `cubic_spline` (`mean = 0.06770`, `median = 0.06846`) and `linear_chord` (`mean = 0.08516`, `median = 0.08467`) in **`4/5` folds** (`day1_persist = 0.17667`), with one high-error outlier in `fold 4` (`0.0976`).
-   **Held-Out `Day 2` Out-of-Chromosome Isoform Shares $\pi_g(2)$ (`2,755` Dev Genes, `39,716,035.44` RSEM Expected Reads — [m9-fiveday-day2-interp.tsv](./m9-fiveday-day2-interp.tsv))**:

| Model (`Day 2` Strictly Withheld) | `Day 2` MN-LL/read | `Day 2` DM-LL/read | `Day 2` Gap Closed | `Day 2` MAE (`All` / `Chg`) | Dir Acc (`n=1,649`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B0` | `-0.575219` | `-0.534977` | `0.00%` | `0.06935 / 0.15105` | `10.13%` |
| `B1` | `-0.575198` | `-0.534976` | `0.05%` | `0.06933 / 0.15103` | `48.33%` |
| `SeqCoordODE_full_instantaneous` | `-0.573731` | `-0.534860` | `3.86%` | `0.06459 / 0.12628` | `73.56%` |
| `SeqCoordODE_full` | `-0.573708` | `-0.534867` | `3.92%` | `0.06518 / 0.12491` | `73.20%` |
| `B2_interp_spline` | `-0.573479` | `-0.534860` | `4.51%` | `0.06458 / 0.12594` | `73.74%` |
| `B2_interp_linear` | `-0.573363` | `-0.534855` | `4.82%` | `0.06435 / 0.12679` | `73.74%` |
| `SeqCoordODE_tier0a` | `-0.573329` | `-0.534849` | `4.91%` | `0.06443` / **`0.12367`** | `74.71%` |
| `A2_shuffled_lean` | `-0.573283` | `-0.534867` | `5.03%` | `0.06478 / 0.12644` | `73.01%` |
| `SeqCoordODE_tier0b_lean` | `-0.573073` | `-0.534857` | `5.57%` | `0.06475 / 0.12557` | `74.17%` |
| `SeqCoordODE_tier0b_lean_instantaneous` | `-0.573051` | `-0.534852` | `5.63%` | `0.06406 / 0.12710` | `74.23%` |
| `A1_no_features` | `-0.572995` | `-0.534855` | `5.77%` | `0.06407 / 0.12705` | `73.20%` |
| **`SeqCoordODE_tier0a_instantaneous`** | **`-0.572751`** | **`-0.534842`** | **`6.41%`** | **`0.06362`** / `0.12746` | **`74.95%`** |

-   **`H-M09-2` Verdict**: **Partially supported / inconclusive on $\pi_g(2)$ superiority.** `CellStateNODE` beats chord/spline on $\mathbf{c}(2)$ in `4/5` folds, and `SeqCoordODE_tier0b_lean` strictly beats `B1` (`+5.52 pp [+2.53, +8.57 pp]`, `MN-LL & DM-LL CI > 0`) while numerically exceeding `B2_interp_linear` (`+0.75 pp [-1.96, +3.25 pp]`), `B2_interp_spline` (`+1.05 pp [-1.72, +3.67 pp]`), and `A2_shuffled_lean` (`+0.54 pp [-2.43, +3.52 pp]`). However, none of the `Day 2` differences vs. `B2_interp_*`, `A1`, or `A2` exclude `0`, and `tier0a_instantaneous` (`6.41%`) outperforms finite-$\kappa$ on omitted Day 2 (consistent with `Ulićević et al. (2024)` `Fig. EV1A` reporting the post-mitotic cell-cycle transition between Day 2 and Day 3 [1]).

### 3.3 Tests 2 & 3: 4-Horizon Path Constraint vs. `B2-4day`, Finite-$\kappa$ Lag, & `D006` `TPM` (`H-M09-3` — `Verified`)

Source: [reports/m9-fiveday-4horizon-cv.tsv](./m9-fiveday-4horizon-cv.tsv) and `results/m9/fiveday/fiveday_validation.json` (`120,002,648.92` RSEM expected reads across `Days 1, 2, 3, 5`):

| Model (`4`-Horizon CV, `2,755` Dev Genes) | Combined Gap | Day 1 | Day 2 | Day 3 | Day 5 | Combined MN-LL | Combined DM-LL | `D006` `TPM` MAE / Dir |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `0.00%` | `-0.592133` | `-0.537011` | `0.1642 / 39.2%` |
| `B1` | `0.06%` | `0.09%` | `0.05%` | `0.06%` | `0.05%` | `-0.592103` | `-0.537010` | `0.1642 / 39.2%` |
| `B2_4day_full` | `10.04%` | `4.21%` | `4.35%` | `7.37%` | `16.05%` | `-0.586905` | `-0.536627` | `0.1338 / 59.3%` |
| `SeqCoordODE_full_instantaneous` | `10.30%` | `3.60%` | `4.25%` | `7.64%` | `16.70%` | `-0.586769` | `-0.536616` | `0.1351 / 58.6%` |
| `B2_4day_tier0b_lean` | `10.75%` | `4.04%` | `5.63%` | `8.47%` | `16.40%` | `-0.586535` | `-0.536611` | `0.1332 / 59.6%` |
| `SeqCoordODE_full` | `10.80%` | `5.22%` | `5.32%` | `8.04%` | `16.68%` | `-0.586510` | `-0.536633` | `0.1357 / 57.7%` |
| `A2_shuffled_lean` | `11.42%` | `6.63%` | `6.34%` | `8.72%` | `16.86%` | `-0.586187` | `-0.536638` | `0.1346 / 58.3%` |
| `SeqCoordODE_tier0a_instantaneous` | `11.59%` | `4.75%` | `5.50%` | `9.43%` | `17.76%` | `-0.586098` | `-0.536592` | `0.1335 / 59.3%` |
| `SeqCoordODE_tier0b_lean_instantaneous` | `11.59%` | `2.98%` | `4.78%` | `9.27%` | `18.66%` | `-0.586096` | `-0.536603` | `0.1333 / 59.5%` |
| `B2_4day_tier0a` | `11.66%` | `6.36%` | `7.30%` | `9.34%` | `16.59%` | `-0.586062` | `-0.536591` | **`0.1326 / 59.9%`** |
| `A1_no_features` | `11.90%` | `5.63%` | `7.31%` | `9.71%` | `17.11%` | `-0.585936` | `-0.536614` | `0.1347 / 58.2%` |
| **`SeqCoordODE_tier0b_lean`** | **`12.36%`** | **`6.65%`** | `6.99%` | `9.93%` | `18.03%` | `-0.585694` | `-0.536612` | `0.1354 / 57.6%` |
| **`SeqCoordODE_tier0a`** | **`13.11%`** | `6.54%` | **`8.05%`** | **`10.70%`** | **`18.77%`** | **`-0.585307`** | **`-0.536586`** | `0.1350 / 59.0%` |

**Key Paired `2,000`-Draw Bootstrap Comparisons (`4`-Horizon CV — `Verified`)**:
-   **Test 2 (2D Path Constraint — `Supported`)**:
    -   `SeqCoordODE_tier0a - B2_4day_tier0a`: **`+1.45 pp [+0.22, +2.77 pp]`**, `MN-LL +0.000755 [+0.000116, +0.001431]`, `MAE -0.00040 [-0.00076, -0.00006]` (`DM-LL` crosses `0`).
    -   `SeqCoordODE_tier0b_lean - B2_4day_tier0b_lean`: **`+1.61 pp [+0.29, +2.92 pp]`**, `MN-LL +0.000841 [+0.000140, +0.001568]` (`Day 1 +2.61 pp [+0.60, +4.67 pp]`, `Day 5 +1.63 pp [+0.14, +3.19 pp]`; `DM-LL` crosses `0`).
    -   `SeqCoordODE_tier0b_lean - SeqCoordODE_full`: **`+1.57 pp [+0.34, +2.78 pp]`**, strictly positive on **both** `MN-LL [+0.000169, +0.001483]` and `DM-LL [+0.000007, +0.000036]`.
    -   *Honest cross-dataset comparison*: On 5-day RSEM (`87%` `isoform_level`, `2,401/2,755`), `SeqCoordODE_tier0a` outperforms `SeqCoordODE_tier0b_lean` on `DM-LL` (`-0.000025 [-0.000039, -0.000012]`; `-0.74 pp [-1.99, +0.48 pp]` gap), and `tier0b_lean - A2_shuffled_lean` is strictly positive on `DM-LL [+0.000002, +0.000052]` while crossing `0` on `MN-LL [-0.000690, +0.001735]`.
-   **Test 3 (Finite-$\kappa$ Lag — `Horizon-Specific Support`)**:
    -   `SeqCoordODE_tier0a - tier0a_instantaneous` (combined): **`+1.52 pp [+0.035, +3.49 pp]`**, `MN-LL +0.000790 [+0.000018, +0.001767]` (`DM-LL` crosses `0`). Learned rates separate slow `UNK` (`median kappa_unk = 1.45 day^-1`, IQR `[0.38, 3.46]`) from faster known isoforms (`median kappa_iso = 3.74 day^-1`).
    -   `SeqCoordODE_tier0b_lean - tier0b_lean_instantaneous`: strictly positive on **Day 1** (`+3.68 pp [+1.23, +6.40 pp]`, `MN-LL [+0.000193, +0.001045]`, `DM-LL [+0.000002, +0.000010]`), non-significant combined (`+0.77 pp [-0.68, +2.45 pp]`), and **negative on Day 5 `DM-LL`** (`[-0.000116, -0.000025]`). `learned kappa_unk` median = `1.94` vs. `kappa_iso = 3.57 day^-1` (`kappa_site = 2.57`).
-   **`D006` `TPM` Sensitivity (`Li & Dewey, 2011` [4]; `R16` Cross-Unit Note)**: Evaluated by comparing count-space read-share forecasts $\hat{\pi}_g(t)$ directly against effective-length-normalized RSEM `TPM` molecule shares $\theta_g(t)$ (`11,020` gene-horizons, `8,613` direction tokens; `pred_delta = pi_hat - theta_d0`, so even constant `B0` $\hat{\pi}_g(t) \equiv \pi_g(0)$ exhibits a static length offset $\pi_g(0) - \theta_g(0) \ne 0$, explaining `B0`'s `0.1642` `TPM` MAE and `39.2%` `TPM` direction accuracy), `B2_4day_tier0a` (`MAE = 0.1326`, `Dir = 59.9%`) slightly outperforms finite-$\kappa$ `SeqCoordODE` (`0.1350–0.1354`, `57.6%–59.0%`), while instantaneous `SeqCoordODE` (`0.1333–0.1335`, `59.3%–59.5%`) closes most of the gap.
-   **`H-M09-3` Verdict**: **Test 2 (`2D` path constraint) is supported** (`SeqCoordODE` beats matched unconstrained `B2-4day` on `MN-LL` & `Gap Closed` for both `tier0a` and `tier0b_lean`); **Test 3 (finite-$\kappa$ lag) is supported on `tier0a` combined and `tier0b_lean` Day 1 (`24 h` lag), but null/reversed at equilibrium Day 5 and in `TPM` units**.

--------------------------------------------------------------------------------

## 4. Phase 4C: Real `9`-Sample `GSE245324` `Layer B` Case Studies & Confounders (`M09-C3`)

### 4.1 Full `9`-Sample Acquisition under `M9-D5` / `M9-D6` & Panel `Oarfish` Parity (`Verified`)

All `9` `GSE245324` ONT direct-cDNA runs (`SQK-DCS109` [1], `58,992,252` total reads: `8` fetched from `us-east-1` AWS S3 full `.sra` at `50.9–77.4 MB/s` with `8/8` exact byte+MD5 checks and **`0/1,000` `(QNAME, SEQ, QUAL, is_withheld)` EBI parity mismatches** [m09-sra-vs-ebi-parity.json](../docs/m09-fiveday-and-layerb/evidence/m09-sra-vs-ebi-parity.json), plus untouched local `SRR26381926`) were processed through `minimap2 2.31-r1302`, `oarfish 0.11.0`, and `scripts/m9_layer_b_real.py --analyze` (`wall = 1,366.46 s`, `peak RSS = 5,791.27 MiB < 8 GiB`; `164` dev genes, `36` confirmation excluded pre-EM, `18` `M02` `tuning` dev genes; `unk_weights_source = "day0_mean_num_reads"`; `zero_coverage = 0` & `p1_fallback_reason = "none"` across `9/9` samples; `8` `M10`-ready `200`-gene panel BAMs = `6.23 GiB` retained).

**Panel-Wide Observation Stage Fidelity vs. `Oarfish 0.11.0` (`1,476` Gene-Samples = `164` Dev Genes × `9` Samples — `Verified`)**:

| `read2iso` Stage | vs. `Oarfish --model-coverage` (`median \|Δ\|` / `p95` / `r`) | vs. `Oarfish --model-truncation` (`median \|Δ\|` / `p95` / `r`) |
| :--- | :---: | :---: |
| `stage1` (length-free) | `0.00294 / 0.18062 / 0.95245` | `0.00760 / 0.29070 / 0.93724` |
| `stage2_p1` (`CoverageModel` P1) | `0.00153 / 0.03579 / 0.98054` | `0.01044 / 0.24301 / 0.94999` |
| **`stage2_p2`** (`CoverageModel` P2) | **`0.00129 / 0.01616 / 0.98395`** | `0.01021 / 0.24420 / 0.94971` |
| `step3a_p1` (`SpanTruncationModel` P1) | `0.00414 / 0.20748 / 0.96515` | **`0.00769` / `0.23426` / `0.95345`** |
| **`step3a_p2`** (`SpanTruncationModel` P2) | `0.00416 / 0.20573 / 0.96521` | `0.00777` / **`0.23374` / `0.95353`** |

Across `1,476` real gene-samples, `stage2_p2` closely reproduces `Oarfish --model-coverage` (`r = 0.98395`, `median |Δ| = 0.00129`), while **`SpanTruncationModel` (`step3a_p1/p2`) reduces `median |Δ|` against `Oarfish --model-truncation` by `23.9%–26.4%`** relative to static `CoverageModel` (`0.01021 -> 0.00777` P2; `0.01044 -> 0.00769` P1) and achieves the highest correlation (`r = 0.95353`) and lowest `p95` tail error (`0.23374`). Fitted per-sample `Step 3A` `truncation_mean` ranges from `961.7` to `1,523.6 nt` (`end_gap_decay` `0.00208–0.00255 nt^-1`).

### 4.2 Canonical `2×2` Real-Read Case Studies: Unequal-Length *HNRNPD* vs. Near-Equal *ACTN4* (`Verified`)

Source: [reports/m9-layer-b-hnrnpd-actn4.tsv](./m9-layer-b-hnrnpd-actn4.tsv), `results/m9/layer_b/hnrnpd_actn4_trajectories.json`, and [diagnose_phase4c_mechanism.py](../docs/m09-fiveday-and-layerb/scratch/diagnose_phase4c_mechanism.py):

| Gene (`Canonical Lengths`, `Gap`, `Reads`) | Model / Stage | $\hat{J}_{3\text{D}}$ (`Day 0 / 3 / 5`) | `conv` (`D028`) | GN Profile $\hat{J}$ `[1.92 supp]` ($\Delta\ell_{\text{prof}}$) | $\ker G$ (`real` / `zero-bridge`) | MAE vs. `Oarfish` (`cov` / `trunc`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| ***HNRNPD*** (`ENSG00000138668.19`) | `stage1` (`13,906` bridge = `75.5%`) | `-0.4394` (`-0.50 / -0.31 / -0.52`) | `False`* | `-0.40 [-0.50, -0.40]` (`4,083.0`) | `0` / **`1 (J-null)`** | `0.0273 / 0.0948` |
| `1,494 / 2,051 / 2,984 / 2,231 nt` | `stage2_p1` | `+0.1066` (`-0.05 / +0.24 / +0.14`) | `False`* | `+0.10 [+0.00, +0.10]` (`4,037.0`) | `0` / **`1 (J-null)`** | `0.0052 / 0.0958` |
| `2.00×` ratio; `563 nt` gap; `18,429` reads | `stage2_p2` | `+0.1597` (`-0.05 / +0.31 / +0.22`) | `False`* | `+0.10 [+0.10, +0.10]` (`4,093.1`) | `0` / **`1 (J-null)`** | **`0.0014`** / `0.0906` |
| $\Delta J_{\text{capture}} = \mathbf{-0.6077}$ | `step3a_p1` | `+0.5914` (`+0.40 / +0.70 / +0.67`) | `False`* | `+0.50 [+0.50, +0.60]` (`5,037.6`) | `0` / **`1 (J-null)`** | `0.0205 / 0.0752` |
| `\|J_bulk_endpoints\| = 0.0384` (`-1`) | **`step3a_p2`** | **`+0.6183`** (`+0.40 / +0.69 / +0.77`) | `False`* | `+0.50 [+0.50, +0.60]` (`5,057.9`) | `0` / **`1 (J-null)`** | `0.0218` / **`0.0742`** |
| *(External `Oarfish 0.11.0`)* | `s1 / s2 / trunc` | `-0.4608` / `+0.1587` / **`+1.2240`** | — | *(Layer A `IsoTV` mean $\hat{J} = -0.1840$)* | — | — |
| ***ACTN4*** (`ENSG00000130402.12`) | `stage1` (`4,368` bridge = `55.3%`) | `-0.9639` (`-1.10 / -0.72 / -1.07`) | `True` | `-0.60 [-0.80, -0.40]` (`347.5`) | `0` / **`1 (J-null)`** | `0.0349 / 0.0490` |
| `3,850 / 3,884 / 3,871 / 3,878 nt` | `stage2_p1` | `-0.9025` (`-1.08 / -0.69 / -0.94`) | `True` | `-0.60 [-0.80, -0.40]` (`340.3`) | `0` / **`1 (J-null)`** | `0.0100 / 0.0613` |
| `1.009×` ratio; `1,518 nt` gap; `7,902` reads | `stage2_p2` | `-0.9237` (`-1.08 / -0.80 / -0.89`) | `True` | `-0.60 [-0.80, -0.40]` (`346.8`) | `0` / **`1 (J-null)`** | **`0.0027`** / `0.0591` |
| $\Delta J_{\text{capture}} = \mathbf{-0.0070}$ | `step3a_p1` | `-0.9317` (`-1.08 / -0.66 / -1.05`) | `True` | `-0.60 [-0.80, -0.40]` (`341.5`) | `0` / **`1 (J-null)`** | `0.0347 / 0.0486` |
| `\|J_bulk_endpoints\| = 0.3695` (`+1`) | **`step3a_p2`** | **`-0.9319`** (`-1.08 / -0.66 / -1.05`) | `True` | `-0.60 [-0.80, -0.40]` (`341.6`) | `0` / **`1 (J-null)`** | `0.0348` / **`0.0486`** |
| *(External `Oarfish 0.11.0`)* | `s1 / s2 / trunc` | `-1.0709` / `-1.1068` / **`-1.9297`** | — | *(Layer A `IsoTV` mean $\hat{J} = -0.0932$)* | — | — |

*\*`D028` Honesty Note on *HNRNPD* `coord_3d_converged = False`*: At `max_iter = 120` on `18,429` reads, `CenteredJointObjective` L-BFGS did not clear the strict `1e-7 * N` gradient tolerance, whereas every per-sample `fit_em` (`tol = 1e-10`) converged and closely matches `coord_3d` (`stage1` EM day-means `-0.53 / -0.33 / -0.52`; `stage2_p2` `-0.07 / +0.32 / +0.21`; `step3a_p2` `+0.39 / +0.71 / +0.76`) alongside `heterogeneous_r4` (`+0.6195` on `step3a_p2`) and Gauss-Newton profile MLE (`+0.50 [+0.50, +0.60]`).

*`R16` Note on Companion TSV Bridging-Read Counts*: Physical dual-site bridging-read counts are the unweighted `stage1` rows (`13,906 / 18,429 = 75.5%` on *HNRNPD*; `4,368 / 7,902 = 55.3%` on *ACTN4*). In [reports/m9-layer-b-hnrnpd-actn4.tsv](./m9-layer-b-hnrnpd-actn4.tsv), `stage2_*` and `step3a_*` rows list `n_bridging_reads_total == gn_n_reads` (`gn_bridging_fraction = 1.0`) because `evaluate.py:899–902` / `layerb.py:1308–1311` test the weighted contrast $|a_{r,00} - a_{r,10} - a_{r,01} + a_{r,11}| > 10^{-12}\max(a_r)$, which becomes nonzero on single-site reads whenever per-transcript coverage/truncation weights differ across unequal-length isoforms (verified independently by `chk-m09-a` and `chk-m09-b`). Zero-bridge projection (`make_zero_bridge_likelihoods`) still cleanly collapses every stage to `ker_g_has_j_component = True` (`dEll <= 1.46e-11`, `[-4, +4]`).

**Key Confounder & Mechanism Findings (`RESEARCH_SHIFT.md §6.1–6.2`, `Verified`)**:
1.  **Unequal-Length Truncation Flips *HNRNPD*'s Sign**: Because `TCONS_00088026` (`00`, `1,494 nt`) is half the length of `TCONS_00088023` (`01`, `2,984 nt`), exact capture-length bias is **`ΔJ_capture = -0.607685`**. Real-read $\hat{J}$ moves monotonically from **`-0.439` (`stage1`) -> `+0.160` (`stage2_p2`) -> `+0.618` (`step3a_p2`) -> `+1.224` (`Oarfish --model-truncation`)**. Thus `|J_stage1| = 0.439 < |ΔJ_capture| = 0.608`, `|J_stage2| = 0.160 < 0.608`, and `|J_step3a| = 0.618 ≈ 0.608`: on *HNRNPD*, **length-free `Stage 1` gives the wrong sign relative to truncation-aware estimators, and even `Step 3A` (`+0.618`) differs from nonparametric `Oarfish --model-truncation` (`+1.224`) by `0.61` log-odds units** (`MAE 0.0742` vs. `stage2_p2` `0.0906`, `-18.1%`). Intramolecular coordination on *HNRNPD* is therefore **observation-model sensitive and NOT established invariant to capture/truncation kernel choice**.
2.  **Near-Equal-Length *ACTN4* Is Observation-Invariant & Exceeds Endpoint-Anchored Bulk Bounds**: With `3,850–3,884 nt` transcripts (`ΔJ_capture = ±0.0070`), all `5` `read2iso` stages lock onto $\hat{J}_{3\text{D}} \in [-0.964, -0.903]$ (`2·ΔLL(3D vs indep) = 33.2–37.2`, `2·ΔLL(3D vs const) = 0.76–2.15`, `Oarfish -1.07` to `-1.93`). Endpoint-anchored two-state Simpson's paradox predicts `sign_j_bulk = +1` and `max |J_bulk| = 0.3695` (`Psi_early = (0.864, 0.158) -> Psi_late = (0.966, 0.349)`), **opposite in sign and `2.5×` smaller** than observed `-0.93`. *Irreducible bulk caveat (`RESEARCH_SHIFT §6.1`)*: unconstrained arbitrary unobserved cell subpopulations can still induce arbitrarily large negative or positive $J_{\text{bulk}}$ up to Fréchet–Hoeffding bounds (`M9-E5`), so bulk ONT reads alone cannot prove intracellular cis-coupling without single-cell resolution.

### 4.3 Frozen-Encoder `Layer B` Withheld-Read Evaluation & Cross-Quantifier Domain Shift (`Verified`)

Source: [reports/m9-layer-b-panel.tsv](./m9-layer-b-panel.tsv), `results/m9/layer_b/layer_b_panel_report.json`, and [diagnose_hnrnpd_conv_and_shift.py](../docs/m09-fiveday-and-layerb/scratch/diagnose_hnrnpd_conv_and_shift.py):

> [!IMPORTANT]
> **Incommensurable Observation Densities Across Stages (`R16`)**: Raw `withheld_ll_per_read` spans `-0.41` (`stage1`, alignment-score weights), `-1.80` (`stage2`, × logistic coverage bin probability), and `-13.34` (`step3a`, × discrete `(start, end)` span probability $\sim O(10^{-6})$). Compare `withheld_ll_per_read` strictly **across forecast models within a fixed observation stage**, never across stages.

| Subset & Stage (`10%` Withheld Days `3 & 5` Reads) | `B0` | `B1` | `A1_no_feat` | `A2_shuf_lean` | `SeqCoordODE_tier0a` | **`SeqCoordODE_tier0b_lean`** | `tier0b_lean - A2_shuf_lean` `[95% CI]` | `tier0b_lean - B1` `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `all_dev` (`164`) `stage1` | **`-0.40506`** | `-0.40541` | `-0.41998` | `-0.43422` | `-0.42424` | `-0.42239` | **`+0.01182 [+0.00093, +0.02435]`** | `-0.01699 [-0.02322, -0.01033]` |
| `all_dev` (`164`) `stage2_p2` | **`-1.79501`** | `-1.79543` | `-1.80949` | `-1.82258` | `-1.81980` | `-1.81762` | `+0.00496 [-0.00653, +0.01672]` | `-0.02219 [-0.02995, -0.01486]` |
| `all_dev` (`164`) `step3a_p2` | **`-13.33616`** | `-13.33640` | `-13.34884` | `-13.35729` | `-13.35505` | `-13.35378` | `+0.00351 [-0.00416, +0.01093]` | `-0.01738 [-0.02399, -0.01083]` |
| `m2_tuning_dev` (`18`) `stage2_p2` | **`-1.20064`** | `-1.20155` | `-1.20965` | `-1.22332` | `-1.23089` | `-1.22788` | `-0.00456 [-0.01071, +0.00334]` | `-0.02632 [-0.04023, -0.01538]` |

**Root-Cause Diagnosis of Zero-Shot Failure vs. Phase-2 Adaptation Rescue (`Verified`)**:
1.  On the **exact same `163` cohort-mapped dev genes**, `SeqCoordODE_tier0b_lean` decisively beats `B0` in `Layer A` (`MAE = 0.03744` vs. `0.04803`, `-22.1%`), its predicted shift direction agrees with `Layer B` (`Oarfish-stage2`) on **`23/32 = 71.88%`** of changing exact-isoform entries (`|Δ| >= 0.1`), and `Layer A` vs. `Layer B` Day `0 -> 5` shifts correlate at **`r = 0.7425`** (`n = 205` exact isoforms).
2.  Yet **Day-0 `Layer A` (`IsoTV/Pychopper/Pinfish/minimap2 -uf` counts [7]) differs from Day-0 `Layer B` (`minimap2 --eqx -N 100` / `Oarfish`) by `MAE = 0.09683`** (`0.12615` on `80` exact-isoform genes) — **`2.0×–2.6×` larger than the entire `Day 0 -> Day 5` biological splicing shift (`0.0480–0.0604`)** — and `Layer A` learns `IsoTV`-specific rising `UNK` drift (`8.7% -> 11.0%`) that does not transfer zero-shot to `Oarfish`'s read space (even re-anchoring `tier0b_lean`'s logit deltas on `Layer B` Day 0 gives `MAE 0.0533` vs. `Layer B` `B0` `0.0490`).
3.  **Phase-2 Read-Space Adaptation (`CenteredJointObjective`, `λ_prior = 1.0`, Zero Withheld-Read Leakage)** resolves the cross-quantifier offset on both case-study genes: on ***ACTN4***, `SeqCoordODE_tier0b_lean` MAE vs. `Oarfish-stage2` drops **`5.1×` (`0.1927 -> 0.0378`, `#1` of `11` models)**, MAE vs. `Oarfish-truncation` drops **`0.1342 -> 0.0481` (`#1` of `11` models)**, and withheld LL jumps **`+0.1088 nats/read`** (`-14.7087 -> -14.5998`, beating `B0` `-14.6001` & `A2_shuffled_lean` `-14.6004`); on ***HNRNPD***, MAE vs. `Oarfish-stage2` drops **`2.7×` (`0.0671 -> 0.0251`)** and withheld LL jumps **`+0.0585 nats/read`** (`-15.0872 -> -15.0287`).
-   **`H-M09-4` Verdict**: **Mixed (partially supported, partially falsified).** `SpanTruncationModel` (`step3a`) decisively reduces truncation discrepancy against `Oarfish --model-truncation` (`-23.9%` panel-wide, `-18.1%` *HNRNPD*, `-17.8%` *ACTN4*), bridging-read/$\ker G$/zero-bridge diagnostics work cleanly on real ONT reads, and *ACTN4* vs. *HNRNPD* cleanly demonstrates unequal-length truncation confounding; **conversely, zero-shot `Layer A -> Layer B` transfer fails to beat `B0`/`B1`** because of `IsoTV`-vs-`Oarfish` cross-quantifier shift, confirming that `Layer B` read-space deployment requires Phase-2 adaptation (or native `Layer B` training).

--------------------------------------------------------------------------------

## 5. `R12` Scientific Validation Ledger & 7-Step Equation Audit (`Verified`)

### 5.1 Claim Progression Ledger (`R12 §1`)

| Claim ID | Statement | Status | Primary Evidence |
| :--- | :--- | :---: | :--- |
| `C-M09-1` | `SeqCoordODE_tier0b_lean` (`152` lean site+pair params, registered `_motif_delta_rms`, window-direct extraction, non-saddle re-init) satisfies exact `< 1e-15` swap symmetry, `Gate G3` (`2.15e-7`), `0.0` checkpoint reload drift, rescues `site_level` by `+8.46 pp`, and beats `A2_shuffled_lean`, `SeqCoordODE_full`, `B2`, and `B1` on `3,227`-gene `GSE245324` CV. | `supported` *(experiment + `SymPy`/`float64`; `tier0b_lean - tier0a` CI crosses `0`)* | [r12-equation-checks.json](../docs/m09-fiveday-and-layerb/evidence/r12-equation-checks.json) (`M9-E1`), [m9-tier0b-lean-cv.tsv](./m9-tier0b-lean-cv.tsv), `lean_ablation_summary.json` |
| `C-M09-2` | On `GSE245323` (`24` samples, `2,755` dev + `273` masked conf genes, `0` duplicate-`ENST`, `0.0` Day-2 leakage), `CellStateNODE` beats chord/spline on $\mathbf{c}(2)$ in `4/5` folds; 2D `SeqCoordODE` strictly beats matched unconstrained `B2-4day` across `4` horizons (`+1.45 pp` / `+1.61 pp`); finite-$\kappa$ beats `instantaneous` on `tier0a` combined (`+1.52 pp`) & `tier0b_lean` Day 1 (`+3.68 pp`) but not Day 2 holdout, Day 5 `DM-LL`, or `TPM` MAE. | `supported` *(qualified: Test 2 supported; Tests 1 & 3 horizon-dependent / mixed)* | [r12-equation-checks.json](../docs/m09-fiveday-and-layerb/evidence/r12-equation-checks.json) (`M9-E2`, `M9-E3`), [m9-fiveday-day2-interp.tsv](./m9-fiveday-day2-interp.tsv), [m9-fiveday-4horizon-cv.tsv](./m9-fiveday-4horizon-cv.tsv), `fiveday_validation.json` |
| `C-M09-3` | On real `9`-sample `GSE245324` `Layer B` (`164` dev / `36` conf excluded / `18` `M02` tuning), `SpanTruncationModel` cuts discrepancy vs. `Oarfish --model-truncation` `23.9%` panel-wide; unequal-length *HNRNPD* (`ΔJ_capture = -0.6077`) flips sign `-0.44 -> +0.16 -> +0.62 -> +1.22` across stages; near-equal *ACTN4* (`ΔJ_capture = -0.0070`) is invariant at `-0.90..-0.96` (`2.5×` & opposite sign to endpoint `|J_bulk| = 0.370`); zero-shot `Layer A -> B` underperforms `B0`/`B1` due to `0.097–0.126` quantifier shift, rescued `2.7×–5.1×` by Phase-2 adaptation. | `supported` *(qualified: truncation & *ACTN4* invariance supported; zero-shot `Layer A -> B` refuted)* | [r12-equation-checks.json](../docs/m09-fiveday-and-layerb/evidence/r12-equation-checks.json) (`M9-E4`, `M9-E5`), [m9-layer-b-hnrnpd-actn4.tsv](./m9-layer-b-hnrnpd-actn4.tsv), [m9-layer-b-panel.tsv](./m9-layer-b-panel.tsv), `layer_b_panel_report.json` |
| `C-M09-4` | Under pre-registered `M09-C4` (`325` confirmation genes untouched), `SeqCoordODE_tier0b_lean` is frozen in `results/m9/m10_frozen_manifest.json` with `5/5` SHA-256-verified `weights_only=True` checkpoints reproducing OOF predictions to `0.0` drift and passing `Gate G3`. | `supported` *(verified on disk)* | `results/m9/m10_frozen_manifest.json`, [verify_m09_all_integrity.py](../docs/m09-fiveday-and-layerb/scratch/verify_m09_all_integrity.py) |

### 5.2 `R12 §2` 7-Step Symbolic (`SymPy`) & `float64` Equation Verification (`Verified`)

Executed live via [r12_equation_checks.py](../docs/m09-fiveday-and-layerb/scratch/r12_equation_checks.py) -> [r12-equation-checks.json](../docs/m09-fiveday-and-layerb/evidence/r12-equation-checks.json) (`exit 0`, all `5` equation groups `status = "checked"`):

| Eq ID | Mathematical Object | Checks `1–6` (Regime, Units, Limits, Symmetries, `SymPy`, `float64`) | Check `7` Active Falsification Outcome | Status |
| :--- | :--- | :--- | :--- | :---: |
| `M9-E1` | `SeqCoordODE_tier0b_lean` odd linear + rank-`2` symmetric bilinear site/pair heads (`152` params) | `SymPy` odd, order-swap, single-flip, both-flip, & $d \to \infty$ residuals `= 0`; `float64` max symmetry errors `= 0.0`; non-saddle $\partial w_J / \partial s_1 \ne 0$ (`epoch-0 |grad_s| = 0.03941`). | Adding bias $b$ violates oddness by $2b$; zeroing `lean_pair_u` creates exact saddle (`grad_s = grad_u = 0.0`, prevented by `M9-D2`). | `checked` |
| `M9-E2` | Held-out `Day 2` frozen-basis PCA projection (`M9-S3`/`M9-D3`) & natural cubic spline | Train score recovery err `= 0.0`; random gene-row permutation err `= 0.0`; affine spline err `= 2.22e-16`. | Including `Day 2` in PCA shifts basis by `0.3159`; step function causes spline overshoot `0.1400`. | `checked` |
| `M9-E3` | Contractive damped ODE $\mathrm{d}\theta/\mathrm{d}t = \kappa(\theta^* - \theta)$ & `M9-D1` multi-day anchor | `SymPy` closed form, $\kappa \to 0 / \infty$ limits, & contraction $\Delta\theta\,e^{-\kappa t}$ exact; `9`-sample `M9-D1` vs. frozen `baselines.py` `kappa` & `prob` diff `= 0.0`; `24`-sample `DM` conc `= 50.0`. | Frozen `baselines.py:659` `[3:9]` slice silently leaks Day-0 replicates `4–5` into target loss and drops Days `2, 3, 5` on `S = 24` without raising — avoided structurally by `fit_shrunk_persistence_multiday`. | `checked` |
| `M9-E4` | Capture-length bias $\Delta J_{\text{capture}} = \log((L_{00}L_{11})/(L_{01}L_{10}))$ & `SpanTruncationModel` | Exact `float64` *HNRNPD* `-0.607685159270737` (`diff = 0.0`), *ACTN4* 50-digit `-0.006985716904436613` (`layerb.py:725` `-0.006985716904436564`, 1-ULP ratio-rounding `diff = 4.86e-17`); exact discrete span sum `1.0` (`err = 1.67e-15`). | On `1,494` vs. `2,984 nt`, log span ratio shifts `2.900` (`trunc=200`) to `5.203` (`trunc=2000`), confirming strong truncation-kernel sensitivity; unequal span weights also trigger nonzero contrast on single-site reads (see §4.2 `R16` note). | `checked` |
| `M9-E5` | Two-state bulk cell-mixture Simpson's paradox $J_{\text{bulk}}(\alpha)$ | `SymPy` $\det(P_{\text{bulk}}) = \alpha(1-\alpha)(p_1^A - p_1^B)(p_2^A - p_2^B)$; `Oracle 2` odds `289/64` -> `J(0.5) = 1.5075436047527604` (`diff = 2.22e-16`). | Unconstrained $\epsilon \to 0$ sends $J_{\text{bulk}}(0.5) \to +\infty$ (`7.804` at `(0.01, 0.01)/(0.99, 0.99)`), proving bulk-only caveat. | `checked` |

### 5.3 `R12 §3` Independent Parallel Two-Checker Audit (`Verified`)

-   **Dispatch & Isolation Audit**: Two concurrent, strictly isolated `Team Manager` (`advisory-checker`, `gemini-4-neon-xhigh`) checkers (`chk-m09-a`, `chk-m09-b`, `pair_id = r12-m09`) audited `C-M09-1`–`C-M09-4`, `M9-E1`–`M9-E5`, saved `.npz`/`.json`/`.tsv`/checkpoint files (`35/35` `weights_only=True` loads + `50` / `40` gene OOF forward replays at `0.0` drift), `benchmark.source_hash()`, `M01–M07` freeze hygiene, and live `R13` citations (`dispatch_ctl.py verify-isolation`: **`verified_isolated = true`**).
-   **Independent Agreement & Resolved Findings**: Both checkers independently verified all four central claims (`C-M09-1`–`C-M09-4`), all five equation groups (`M9-E1`–`M9-E5`), and `0.0` (`<= 1.1e-14`) metric/bootstrap agreement across Phases 4A–4C without requiring any experimental re-run. Both independently flagged two paired-row table formatting defects in §3.2–§3.3 and the `stage2`/`step3a` `100%` bridging-count diagnostic artifact in `m9-layer-b-hnrnpd-actn4.tsv`, plus minor `D006` `TPM` cross-unit, `1`-ULP, and prose-precision notes — **all resolved and verified directly against primary TSV/JSON artifacts in this final revision** (full reconciliation in [consultation-m09-report.md](../docs/m09-fiveday-and-layerb/consultation-m09-report.md), citing [chk-m09-a](../docs/m09-fiveday-and-layerb/r12-check/chk-m09-a/consultation-m09-checker-a-report.md) and [chk-m09-b](../docs/m09-fiveday-and-layerb/r12-check/chk-m09-b/consultation-m09-checker-b-report.md)).

--------------------------------------------------------------------------------

## 6. `R13` Literature & Provenance Summary (`Verified` Live `2026-11-20`)

Full 6-field verified citation ledger with `<= 15`-word verbatim quotes and explicit paywall/tool disclosures is recorded in [r13-citations.md](../docs/m09-fiveday-and-layerb/evidence/r13-citations.md) (raw retrieval: [r13_verified_sources.json](../docs/m09-fiveday-and-layerb/scratch/r13_verified_sources.json)):

-   **Full-Text Verified**: **[1]** Ulićević et al. (`2024`), *Mol. Syst. Biol.* `20(7):767–798` (`DOI: 10.1038/s44320-024-00039-4`, `PMC11219738`); **[2]** Pardo-Palacios et al. (`2024`), *Nature Methods* `21(5):793–797` (`DOI: 10.1038/s41592-024-02229-2`, `PMC11093726`); **[3]** Zare Jousheghani, Singh, & Patro (`2025`), *Bioinformatics* `41(Suppl_1):i304–i313` (`DOI: 10.1093/bioinformatics/btaf240`, `PMC12261437`) + local `oarfish 0.11.0 --help`; **[4]** Li & Dewey (`2011`), *BMC Bioinformatics* `12:323` (`DOI: 10.1186/1471-2105-12-323`, `PMC3163565`); **[5]** Langmead et al. (`2009`), *Genome Biology* `10(3):R25` (`DOI: 10.1186/gb-2009-10-3-r25`, `PMC2690996`); **[6]** Chen et al. (`2018`), *NeurIPS 2018* (`arXiv:1806.07366`, HTML `v5`); **[7]** NCBI GEO SOFT records `GSE245323` (`PRJNA1027835`) & `GSE245324` (`PRJNA1027834`).
-   **Metadata-Only Disclosures (`R13 §3`)**: **Li (`2018`)** (`minimap2`, `DOI: 10.1093/bioinformatics/bty191`, `PMC6137996`: Europe PMC metadata verified, full-text XML returned HTTP 500; operational behavior verified against local `minimap2 2.31-r1302`); **Simpson (`1951`)** (`DOI: 10.1111/j.2517-6161.1951.tb00088.x`: OpenAlex metadata verified, Wiley paywall; exact two-state mixture determinant identity proved directly via `SymPy` in `M9-E5`).

--------------------------------------------------------------------------------

## 7. Readiness for `M10` One-Shot Confirmation

1.  **Frozen Part II Model (`M09-C4`)**: `SeqCoordODE_tier0b_lean` (`results/m9/m10_frozen_manifest.json`) with `5/5` verified `weights_only=True` fold checkpoints (`5fold_ensemble_mean_renormalized`) is locked and ready for `M10`'s single-touch evaluation on the untouched `325` `D037` confirmation genes.
2.  **`M10`-Ready `Layer B` Panel BAMs (`M9-D5`)**: All `8` newly fetched `GSE245324` runs have compact `200`-gene panel BAMs (`6.23 GiB`) + `24` raw `Oarfish` `.quant` files retained on disk (alongside untouched `data/real/m6/SRR26381926/`), enabling `M10` to evaluate the `36` confirmation genes in `reports/m6-gene-set.tsv` in `Layer B` without re-downloading `55.97 GiB` of `.sra` archives.
3.  **Recommended `M10` Reporting Hygiene**: Report both primary `Layer A` confirmation (`325` genes on `GSE245324`, plus `273` confirmation genes on 5-day `GSE245323` if included in `M10` plan) and `Layer B` confirmation (`36` panel confirmation genes under both zero-shot and Phase-2 read-space adaptation, honestly disclosing the `IsoTV`-vs-`Oarfish` domain offset). *(Non-blocking config hygiene note for `M10`: `configs/m9_layer_b.toml` `[analysis]` `lam_marg`/`lam_j`/`lam_prior` match `layerb.py` defaults `5.5556 / 5.5556 / 1.0` verbatim so `M09` is unaffected, but are not forwarded by `scripts/m9_layer_b_real.py:_analyze` and should be wired if `M10` sweeps prior strengths.)*
