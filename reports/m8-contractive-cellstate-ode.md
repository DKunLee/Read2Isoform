# M08 — Shared Cell-State Neural ODE, Contractive `(h̃, J)` ODE, `Layer A` CV, `UNK` Dropout, and `Layer B` Coordination Rescue

- **Status**: **Complete (`Stage A` verified, `2026-11-19`; isolated 2-checker `R12` audit synthesized in §6.3)** — `3,227`-gene 5-fold chromosome-grouped `Layer A` cross-validation (**Gates G2, G3, G4**, ablations `A1/A2`, simulations `S1–S3`) and `Testbed A` `Layer B` splicing-coordination / Gauss–Newton nullspace / `Step 3–3A` $5'$-truncation benchmarks (`S_cal = 100 × B = 99`, `S_eval = 20`) executed and verified live on local Apple M2 CPU.
- **Milestone Contract & Plan**: [README.md](../docs/m08-contractive-cellstate-ode/README.md) (`v2.0`), [milestone-plan.md](../docs/m08-contractive-cellstate-ode/milestone-plan.md) (`v1.1`), [interface-contract-cellstate.md](../docs/m08-contractive-cellstate-ode/interface-contract-cellstate.md) (`v1.1`), [interface-contract-model.md](../docs/m08-contractive-cellstate-ode/interface-contract-model.md) (`v1.1`), [interface-contract-evaluate.md](../docs/m08-contractive-cellstate-ode/interface-contract-evaluate.md) (`v1.1`).
- **Evidence Ledger**: [m08-t04-experiments.md](../docs/m08-contractive-cellstate-ode/evidence/m08-t04-experiments.md), [m08-t04-diagnostics.json](../docs/m08-contractive-cellstate-ode/evidence/m08-t04-diagnostics.json), [r12-equation-checks.json](../docs/m08-contractive-cellstate-ode/evidence/r12-equation-checks.json), [r13-citations.md](../docs/m08-contractive-cellstate-ode/evidence/r13-citations.md), [integration-report.md](../docs/m08-contractive-cellstate-ode/tm-m08-int/integration-report.md), canonical tables [m8-layer-a-cv.tsv](m8-layer-a-cv.tsv), [m8-simulations-s1-s3.tsv](m8-simulations-s1-s3.tsv), [m8-testbed-a-coordination.tsv](m8-testbed-a-coordination.tsv), [m8-testbed-a-truncation.tsv](m8-testbed-a-truncation.tsv), and gitignored `results/m8/`.
- **Package Source Provenance (`benchmark.source_hash()`)**: `2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36` (`Verified` live on branch `m08-contractive-cellstate-ode` from `main` at `b4fed21`; **zero bytes modified** across all `14` frozen `M01–M07` top-level `src/read2iso/*.py` modules and `src/read2iso/forecast/{features,baselines}.py`).
- **Primary Units & Hygiene Gates**: Read-generation proportions $\pi$ (`D006`); untouched `data/test/m5/` (`D008`, `D036`); **strict Day-3 and Day-5 `NaN` masking on all `325` `D037` confirmation-split genes** (`chr8, 9, 18` [`309` genes] $\cup$ `20` `M02` `reporting` genes [`16` off-`chr8,9,18`]) enforced via `assert_confirmation_masked` **and** explicitly blocked from training-fold gene-expression PCA via `forbidden_gene_ids` (`Safeguard M8-S3`); *HNRNPD* and *ACTN4* excluded from all training/validation/PCA pools while scored out-of-fold (`D037`).
- **Evidentiary Labels (`R03`, `R12`, `R13`)**: `Verified` = directly supported by live command/artifact inspection in this session; `Inferred` = logically derived from `Verified` facts; `Unverified` = outside executed scope with required check named; equations and claims carry explicit `R12` progression (`checked` / `supported` / `refuted`).

---

## 1. Architecture, Contractive Dynamics, and `Layer A` / `Layer B` Formulation

```mermaid
flowchart LR
    subgraph Inputs["Read-Only Local GSE245324 & Synthetic Inputs"]
        cnt["GSE245324 ONT Raw Counts & tx2gene.tsv"]
        coh["M07 LayerACohort (3,227 Dev + 325 NaN-Masked Conf)"]
        feat["Tier 0a (14D) + Tier 0b (16D Iso, 24D Site Windows)"]
        sim["Testbed A 2x2 Synthetic Reads (readsim.py + minimap2)"]
    end

    subgraph Cell["Training-Fold Cell-State Module (cellstate.py)"]
        pca["fit_training_fold_cellstate_pca (Blocks 325 Conf + Val + Case Genes)"]
        node["CellStateNODE dc/dt = f(c) (2 -> 16 -> 2 Tanh + Path Energy)"]
    end

    subgraph Dyn["Contractive Gene & Coordination Dynamics (model.py)"]
        anc["Shrunk Day-0 Anchor eta_g(0) (use_feature_prior=False on A1)"]
        ode["SeqCoordODE du/dt = -kappa * (u - u_star(c)) (H_max=J_max=6, kappa in [0.1,5])"]
        sgm["SingleGeneCoordModel (Analytical Fast Path) & CenteredJointObjective (u_s = L_tilde * dphi_s)"]
    end

    subgraph Eval["Out-of-Fold & Layer B Evaluation (evaluate.py)"]
        cv["5-Fold Chrom CV: B0..B2, A1, Retrained A2, SeqCoordODE (Gates G2, G3, G4)"]
        sims["Simulations S1 (Planted), S2 (3/5/9-Day Lag), S3 (Vocab Dropout)"]
        lba["Testbed A: 2A Rescue, 2B Null Calib (S_cal=100x99), ker G, Step 3A SpanTruncationModel"]
    end

    cnt -->|"Inner-train genes only"| pca
    pca -->|"Target c_hat_s"| node
    coh -->|"assert_confirmation_masked"| anc
    feat -->|"Centered features + Delta e_m"| ode
    node -->|"Shared trajectory c(t)"| ode
    anc -->|"Day-0 log-probs eta_g(0)"| ode
    ode -->|"Simplex pi_g(t) (dopri5)"| cv
    ode -->|"Multi-horizon pi_g(t)"| sims
    sim -->|"Oracle / Stage 1-2 / Step 3A CSR"| sgm
    sgm -->|"Shared-J L-BFGS fits"| lba
```

*(Diagram status per `R20 §3.7`: Current-state `flowchart LR` source audited as text against all seven `R20 §3` checks — zero orphan nodes, exact declared alphanumeric IDs, informative edge labels, explicit `NaN` masking / `325`-gene `forbidden_gene_ids` / `A1` `use_feature_prior=False` paths, matches integrated `src/read2iso/forecast/{cellstate,model,evaluate}.py` code, real module boundaries, and honest text-only inspection disclosure.)*

### Mathematical Formulation (`Verified` in `cellstate.py`, `model.py`, `evaluate.py`)

1. **Leak-Guarded 2D Cell-State PCA & Autonomous `CellStateNODE` (`src/read2iso/forecast/cellstate.py`, `Safeguard M8-S3`)**:
   - Within each CV fold, `load_training_fold_gene_counts` aggregates transcript counts strictly over inner-training-fold genes, while `fit_training_fold_cellstate_pca` explicitly rejects any overlap with `forbidden_gene_ids` (all `325` `D037` confirmation genes including the `16` off-`chr8,9,18` `M02` `reporting` genes, outer held-out fold genes, inner validation chromosome genes, and `*HNRNPD*` / `*ACTN4*`).
   - Sample profiles $\log_2(1 + 10^6\, g_{i,s} / \sum_{i'} g_{i',s})$ are projected onto their top `2` right singular vectors, centered at the Day-0 replicate centroid ($\mathbf{c}_0 = \mathbf{0}$), scaled by $\|\bar{\mathbf{c}}(t_{\max})\|_2$ so $\|\hat{\mathbf{c}}(t_{\max})\|_2 = 1$, and deterministically sign-pinned on both Axis 1 ($\bar{\hat{c}}_1(t_{\max}) > 0$) and Axis 2 (midpoint time-mean $\bar{\hat{c}}_2(t_{\lfloor M/2\rfloor}) \ge 0$ when $M \ge 3$; first nonzero loading of `components[1, :] > 0` when $M = 2$, per `cellstate.py:358-371`).
   - `CellStateNODE` (`[R13-4]`) integrates $\mathrm{d}\mathbf{c}/\mathrm{d}t = f_{\theta_c}(\mathbf{c})$ (`2 -> 16 -> 2` `Tanh` `float64` MLP) simultaneously with path-smoothness energy $E(t_{\max}) = \int_0^{t_{\max}} \|f_{\theta_c}(\mathbf{c}(t))\|_2^2\,\mathrm{d}t$ via adaptive Dormand–Prince `dopri5`, adding $\mathcal{L}_{\text{cell}} = \alpha_{\text{align}} \frac{1}{S}\sum_{s=1}^S \|\mathbf{c}(t_s) - \hat{\mathbf{c}}_s\|_2^2 + \beta_{\text{path}} E(t_{\max})$ ($\alpha_{\text{align}} = 1.0$, $\beta_{\text{path}} = 0.01$).

2. **Contractive Finite-$\kappa$ `(h̃, J)` + Isoform/`UNK` ODE (`src/read2iso/forecast/model.py`, `C-M08-1`, `Safeguard M8-S2`)**:
   - Each gene $g$ anchors Day-0 log-shares at $\boldsymbol{\eta}_g(0) = \log \boldsymbol{\pi}^{\text{B1}}_g(0)$ via `ShrunkPersistenceBaseline` (`use_feature_prior=False` on `"A1_no_features"` so zero `Tier 0a` signal leaks through $p^0_g$; `use_feature_prior=True` on `"tier0a_only"`, `"full"`, and `"A2_shuffled"`).
   - Time-invariant sensitivities $\mathbf{W}_g \in \mathbb{R}^{D_u \times 2}$, bounded damping rates $\boldsymbol{\kappa}_g = \kappa_{\min} + (\kappa_{\max} - \kappa_{\min})\sigma(\mathbf{r}_g) \in [0.1, 5.0]^{D_u}\text{ day}^{-1}$, and saturation bounds $\mathbf{b}_g \in \{H_{\max}, J_{\max}\}^{D_u}$ ($H_{\max} = J_{\max} = 6.0\text{ nats}$) are precomputed **once outside `odeint`**, evolving displacement coordinates $\mathbf{u}_g(0) = \mathbf{0}$ from $\Delta\mathbf{c}(t) = \mathbf{c}(t) - \mathbf{c}(0)$ under:
     $$\frac{\mathrm{d}\mathbf{u}_g(t)}{\mathrm{d}t} = -\boldsymbol{\kappa}_g \odot \Big(\mathbf{u}_g(t) - \mathbf{u}^\star_g\big(\Delta\mathbf{c}(t)\big)\Big), \qquad \mathbf{u}^\star_g(\Delta\mathbf{c}) = \mathbf{b}_g \odot \tanh\!\left(\frac{\mathbf{W}_g \Delta\mathbf{c}}{\mathbf{b}_g}\right).$$
   - Because $\mathbf{u}^\star_g(\Delta\mathbf{c}(t))$ is independent of $\mathbf{u}_g$, any two initial conditions $\mathbf{u}^{(1)}(t_0), \mathbf{u}^{(2)}(t_0)$ driving the same $\mathbf{c}(t)$ satisfy $\frac{\mathrm{d}}{\mathrm{d}t}\|\Delta\mathbf{u}(t)\|_2^2 = -2\sum_i \kappa_{g,i}(\Delta u_i)^2 \le -2\kappa_{\min}\|\Delta\mathbf{u}(t)\|_2^2$, guaranteeing strict Euclidean contraction $\|\mathbf{u}^{(1)}(t) - \mathbf{u}^{(2)}(t)\|_2 \le e^{-\kappa_{\min}(t-t_0)}\|\mathbf{u}^{(1)}(t_0) - \mathbf{u}^{(2)}(t_0)\|_2$.
   - **Exact $0 \leftrightarrow 1$ Gauge Invariance Across the Full ODE Trajectory (`model.py:504-543`)**: On `site_level` genes (`"full"` and `"A2_shuffled"`), site sensitivity $\mathbf{W}_{h,m} = \frac{1}{2}(h_{\text{site}}([\Delta\mathbf{e}_m, \bar{\mathbf{e}}_m]) - h_{\text{site}}([-\Delta\mathbf{e}_m, \bar{\mathbf{e}}_m]))$ is odd in $\Delta\mathbf{e}_m$ while $\kappa_{h,m}(\Delta\mathbf{e}_m^{\odot 2}, \bar{\mathbf{e}}_m)$ is even; for each active complete-$2\times 2$ pair $(m, m') \in \mathcal{P}_g$ (with genomic separation $\Delta_{m,m'}$ computed cleanly for both $M_g = 2$ and $M_g \ge 3$ via `compute_pair_distance_nt`), $\mathbf{w}_{J,(m,m'),d} = \Delta\mathbf{e}_m^\top \mathbf{M}^{\text{sym}}_{(m,m'),d}\Delta\mathbf{e}_{m'}$ ($\mathbf{M}^{\text{sym}} = \frac{1}{2}(\mathbf{M}+\mathbf{M}^\top)$) is odd in each site flip while $\kappa_{J,(m,m')}$ is even. Because $\tanh$ is odd and $\mathbf{u}_g(0) = \mathbf{0}$, flipping site $m$ negates $u_{\text{site},m}(t)$ and $u_{\text{pair},(m,m')}(t)$ identically for all $t \ge 0$, canceling the sign flips of $\tilde{B}_{g,k,m} \in \{-\frac{1}{2}, +\frac{1}{2}\}$ and $\tilde{P}_{g,k,(m,m')} = \tilde{B}_{g,k,m}\tilde{B}_{g,k,m'} \in \{-\frac{1}{4}, +\frac{1}{4}\}$ to machine precision (`< 1e-15`).

3. **Centered `Layer B` Read-Mixture Score, Shared-$J$ `CenteredJointObjective`, & Analytical Fast Path (`C-M08-2`, `Safeguards M8-S1 & M8-S5`)**:
   - On canonical $2\times 2$ genes `(00, 10, 01, 11)`, `SingleGeneCoordModel` integrates piecewise-linear knot targets $\mathbf{y}(t) = \mathbf{y}_i + \frac{t - t_i}{\Delta t_i}(\mathbf{y}_{i+1} - \mathbf{y}_i)$ via the exact closed-form integral $\tilde{\boldsymbol{\phi}}_{i+1} = \mathbf{y}_{i+1} + e^{-z_i}(\tilde{\boldsymbol{\phi}}_i - \mathbf{y}_i) - \frac{1 - e^{-z_i}}{z_i}(\mathbf{y}_{i+1} - \mathbf{y}_i)$ ($z_i = \kappa \Delta t_i$; verified to `2.68e-12` against `torchdiffeq` `dopri5` and `6.22e-15` against `SciPy DOP853`).
   - `CenteredJointObjective` parameterizes per-sample replicate deviations in centered coordinates $\mathbf{u}_s = \tilde{L}\,\delta\tilde{\boldsymbol{\phi}}_s$: under `"shared_J"`, $\delta\tilde{\boldsymbol{\phi}}_s = (\delta\tilde{h}_{s,1}, \delta\tilde{h}_{s,2}, 0)^\top$, preserving $J_s \equiv J(t_s)$ identically even under large marginal replicate noise ($\sigma_{\text{marg}} = 0.35$), whereas unrestricted $\mathbf{u}_s \in \mathbb{R}^3$ (`"full_contrast"`) perturbs $J_s$ by $(\tilde{L}^{-1}\mathbf{u}_s)_3 = u_{s,1} - u_{s,2} - u_{s,3}$.
   - For any Site-2-only partial read ($a_r = (0,0,c_2,c_2)$ or $(c_2,c_2,0,0)$, $c_2 > 0$), $\partial\ell_r / \partial J = \frac{1}{2}\big(P(B_1 = B_2 \mid r, \tilde{\boldsymbol{\phi}}) - (\pi_{00} + \pi_{11})\big)$, which vanishes identically (`= 0`) on the hyperplane $\tilde{h}_1 = 0$ (and jointly across Site-1-only and Site-2-only partial reads on the symmetric marginal manifold $\tilde{h}_1 = \tilde{h}_2 = 0$, where $\partial\ell_r/\partial\tilde{h}_1 = \pm(\sigma(J/2) - \frac{1}{2})$ remains nonzero for $J \ne 0$).
   - Under explicit zero-bridge likelihoods ($A\mathbf{d} = \mathbf{0}$ for $\mathbf{d} = (1, -1, -1, 1)^\top$), the empirical Gauss–Newton matrix $G(\tilde{\boldsymbol{\phi}}) = \sum_r \nabla_{\tilde{\boldsymbol{\phi}}}\ell_r \nabla_{\tilde{\boldsymbol{\phi}}}\ell_r^\top$ has exact rank deficiency ($\dim \ker G \ge 1$ with nonzero $J$-component) and flat profile log-likelihood $\Delta\ell_{\text{prof}}([-4, 4]) = 0$, whereas the raw observed negative Hessian $-\nabla^2_{\tilde{\boldsymbol{\phi}}}\ell(\tilde{\boldsymbol{\phi}}) = X_{2\times 2}^\top\big[N\operatorname{Cov}_{\boldsymbol{\pi}} - \sum_r \operatorname{Cov}_{\mathbf{w}_r}\big]X_{2\times 2} = G(\tilde{\boldsymbol{\phi}}) - \sum_{k=1}^4 \frac{\partial\ell}{\partial\pi_k}\nabla^2_{\tilde{\boldsymbol{\phi}}}\pi_k$ remains generically full-rank (non-singular, though potentially indefinite) away from the MLE due to curved constant-marginal manifold geometry.

---

## 2. Training-Fold Cell-State Geometry and **Gate G3** Verification (`M08-C1`)

Live execution of `scripts/m8_layer_a_cv.py --config configs/m8_forecast.toml` (`1,692.75 s`, `1.72 GiB` peak RSS; `Verified` in [m08-t04-experiments.md](../docs/m08-contractive-cellstate-ode/evidence/m08-t04-experiments.md)) fits `CellStatePCAResult` strictly on each fold's inner-training development genes (`2,433`–`2,467` genes/fold; all `325` confirmation genes, outer eval fold genes, inner validation chromosome genes, and `*HNRNPD*` / `*ACTN4*` strictly blocked):

| Fold | Inner-Train PCA Genes | Eval Dev Genes | PC1 Variance Ratio | PC2 Variance Ratio | Total 2D Variance | Between-Day Variance Share | Within-Day Replicate RMS | Trajectory Bend Angle (`0->3` vs `3->5`) |
| :---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `2,433` | `630` | `61.57%` | `16.26%` | `77.83%` | **`99.14%`** | `0.0433` | `86.75°` |
| `1` | `2,463` | `644` | `63.02%` | `15.47%` | `78.50%` | **`98.95%`** | `0.0476` | `84.51°` |
| `2` | `2,457` | `648` | `61.39%` | `16.32%` | `77.72%` | **`99.06%`** | `0.0453` | `86.36°` |
| `3` | `2,467` | `644` | `60.23%` | `16.89%` | `77.12%` | **`99.10%`** | `0.0446` | `88.44°` |
| `4` | `2,444` | `661` | `60.70%` | `16.99%` | `77.69%` | **`99.27%`** | `0.0400` | `87.85°` |

- **Curved 2D Differentiation Manifold (`[R13-1]`, `Verified`)**: Across all `5` whole-chromosome folds, 2D gene-expression PCA captures `77.1%–78.5%` of total variance with **`98.95%–99.27%` between-day variance share** and an **`84.5°–88.4°` near-orthogonal bend** between early (`Day 0 -> Day 3`) and late (`Day 3 -> Day 5`) neuronal maturation, demonstrating that differentiation is genuinely 2D rather than 1D monotonic pseudotime.
- **`Gate G3` (`H-M08-1` — `PASSED`, `gate_g3.passed == True`, `Verified` in `gate_g2_g3_g4_summary.json`)**:
  1. **Adaptive `dopri5` Solver Stability**: On the deterministic `16`-gene/fold (`80`-gene) CV audit slice (`evaluate.py:1200`), standard `dopri5` (`rtol=1e-6, atol=1e-8`, max single-fold `nfe = 2,702`) vs. tight reference (`rtol=1e-9, atol=1e-11`, `nfe = 7,910`) yields `max_share_drift_vs_tight = 1.3407e-07` (**`7,458×` below the `1.0e-3` gate**), and independent batched `dopri5` verification across **all `3,227` development genes** (`D_u = 12,203`) + all `25` active-pair development genes confirms `max_share_drift = 4.0714e-07`–`1.1330e-06 <= 1.0e-3` (`swap = 0.0`, §6.3), completely eliminating `M05`'s fixed-step `rk4` discretization failure.
  2. **Euclidean Contraction**: Perturbed initial displacement states satisfy $\|\Delta\mathbf{u}(t)\|_2 \le e^{-0.1(t-t_0)}\|\Delta\mathbf{u}(t_0)\|_2$ across all tested trajectories (`contraction_verified = True`, `max_contraction_ratio_excess = -0.05704 <= 0.0`).
  3. **Trajectory-Wide $0 \leftrightarrow 1$ Label-Swap Invariance**: `max_label_swap_discrepancy = 0.00e+00` (`< 1e-15`) across both random and trained `SeqCoordODE` weights over the full `dopri5` integration path.
  4. **Partial-Read Centered Score Zero**: `site2_only_grad_j_abs = 0.00e+00` (`< 1e-15`) on $\tilde{h}_1 = \tilde{h}_2 = 0$.

---

## 3. 5-Fold Chromosome-Grouped `Layer A` CV: **Gate G2**, Ablations `A1/A2`, and Variant Stratification (`M08-C2`)

All `9` models were evaluated out-of-fold across the exact `M07` 5-fold chromosome-grouped split (`3,227` development genes, `4,687,722` Day-3/Day-5 target reads, common training-fold $\hat{\phi}_{\text{DM}} = 203.24$, `2,000` paired gene-bootstrap draws; `A2_shuffled` retrained from scratch on independently permuted `inner_train` and `inner_val` feature/sequence bundles keeping outer `eval` genes unmodified per `Safeguard M8-S3`).

### 3.1 Out-of-Fold `Layer A` Performance Table (`Verified`, [m8-layer-a-cv.tsv](m8-layer-a-cv.tsv))

| Model | Day-3 LL/read (`Gap Closed`) | Day-5 LL/read (`Gap Closed`) | Combined LL/read (`Gap Closed`) | Combined DM LL/read | All-Gene MAE (`Day 3` / `Day 5` / `Comb.`) | Changing-Gene MAE (`106` / `318` / `353`) | Direction Acc. (`Day 3` / `Day 5` / `Comb.`) | `UNK` MAE (`Comb.`: `all` / `has_unk`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Persistence) | `-0.698175` (`0.00%`) | `-0.753049` (`0.00%`) | `-0.716455` (`0.00%`) | `-0.695581` | `0.0424` / `0.0612` / `0.0518` | `0.1329` / `0.1520` / `0.1472` | `6.09%` / `6.27%` / `6.21%` | `0.0398` / `0.0475` |
| `B1` (Feature-Prior Shrunk) | `-0.697509` (`3.27%`) | `-0.751733` (`3.48%`) | `-0.715573` (`3.37%`) | `-0.695106` | `0.0415` / `0.0600` / `0.0507` | `0.1296` / `0.1495` / `0.1446` | `72.95%` / `70.71%` / `71.46%` | `0.0397` / `0.0474` |
| `B2_tier0a` (`SeqDirectSpline`) | `-0.693512` (`22.93%`) | **`-0.740304` (`33.68%`)** | `-0.709100` (`28.11%`) | `-0.692215` | `0.0384` / `0.0500` / `0.0442` | `0.1104` / `0.1110` / `0.1109` | `85.69%` / `90.73%` / `89.04%` | **`0.0342`** / **`0.0408`** |
| `B2` (`SeqDirectSpline` Full) | `-0.693629` (`22.35%`) | `-0.741011` (`31.81%`) | `-0.709414` (`26.91%`) | `-0.692309` | `0.0385` / `0.0505` / `0.0445` | **`0.1083`** / `0.1108` / `0.1102` | **`87.53%`** / `90.73%` / `89.66%` | `0.0344` / `0.0411` |
| `A1_no_features` (`use_feature_prior=False`) | `-0.694381` (`18.66%`) | `-0.744647` (`22.20%`) | `-0.711126` (`20.36%`) | `-0.693505` | `0.0400` / `0.0546` / `0.0473` | `0.1200` / `0.1314` / `0.1286` | `80.61%` / `84.14%` / `82.95%` | `0.0347` / `0.0414` |
| `A2_shuffled` (Retrained Shuffled) | `-0.693768` (`21.67%`) | `-0.741957` (`29.31%`) | `-0.709821` (`25.35%`) | `-0.692947` | `0.0401` / `0.0525` / `0.0463` | `0.1145` / `0.1186` / `0.1176` | `83.01%` / `87.88%` / `86.24%` | `0.0345` / `0.0412` |
| **`SeqCoordODE_tier0a` (`finite_kappa`)** | **`-0.693299` (`23.98%`)** | `-0.740535` (`33.07%`) | **`-0.709035` (`28.36%`)** | **`-0.692190`** | **`0.0382` / `0.0499` / `0.0440`** | `0.1096` / **`0.1094` / `0.1094`** | `86.24%` / **`91.44%` / `89.69%`** | **`0.0342` / `0.0408`** |
| `SeqCoordODE_instantaneous` ($\kappa \to \infty$) | `-0.693650` (`22.25%`) | `-0.740390` (`33.45%`) | `-0.709220` (`27.65%`) | `-0.692259` | `0.0385` / `0.0504` / `0.0444` | `0.1088` / `0.1105` / `0.1100` | `86.70%` / `90.22%` / `89.04%` | `0.0343` / `0.0409` |
| **`SeqCoordODE_full` (`finite_kappa`, `G2`)** | `-0.693705` (`21.98%`) | `-0.740980` (`31.89%`) | `-0.709454` (`26.76%`) | `-0.692381` | `0.0387` / `0.0507` / `0.0447` | `0.1085` / `0.1113` / `0.1106` | `86.15%` / `90.08%` / `88.76%` | `0.0344` / `0.0410` |

*(Ceiling LL/read: `-0.677839` Day 3, `-0.715205` Day 5, `-0.690287` Combined; `boundary_estimate_rate == 0.00%` across all `9` models and all `3` horizons. Note that `B2` and `B2_tier0a` here use the exact inner-train/inner-val split excluding Fold-`f` inner-val chromosomes uniformly alongside `SeqCoordODE`, yielding `26.91%` / `28.11%` vs. `27.12%` / `28.73%` in standalone `M07`.)*

### 3.2 Paired `2,000`-Draw Gene-Bootstrap Comparisons & Honest **Gate G2** Assessment (`gate_g2_g3_g4_summary.json`, [m08-t04-diagnostics.json](../docs/m08-contractive-cellstate-ode/evidence/m08-t04-diagnostics.json))

| Comparison (`Candidate - Reference`) | Horizon | $\Delta\text{MN-LL/read}$ (`nats`) & 95% CI | $\Delta\text{DM-LL/read}$ & 95% CI | $\Delta\text{Gap Closed}$ & 95% CI | $\Delta\text{MAE}_{\text{all}}$ & 95% CI | `MN-LL CI > 0`? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`SeqCoordODE_full vs B1` (`G2.beats_b1`)** | **Day 5** | **`+0.010753` `[+0.008605, +0.012734]`** | **`+0.005534` `[+0.004822, +0.006303]`** | **`+28.41%` `[+24.27%, +31.89%]`** | **`-0.00929` `[-0.01038, -0.00819]`** | **`PASS`** |
| **`SeqCoordODE_full vs B1` (`G2.beats_b1`)** | **Combined** | **`+0.006119` `[+0.004862, +0.007375]`** | **`+0.002725` `[+0.002348, +0.003123]`** | **`+23.38%` `[+19.78%, +26.60%]`** | **`-0.00601` `[-0.00680, -0.00525]`** | **`PASS`** |
| `SeqCoordODE_full vs A1_no_features` | Combined | `+0.001673` `[+0.000950, +0.002436]` | `+0.001124` `[+0.000899, +0.001370]` | `+6.39%` `[+3.76%, +8.97%]` | `-0.00258` `[-0.00319, -0.00200]` | `Yes` |
| **`SeqCoordODE_full vs A2_shuffled` (`G2.beats_a2`)** | **Combined** | **`+0.000368` `[-0.000234, +0.000956]`** | **`+0.000566` `[+0.000383, +0.000766]`** | **`+1.40%` `[-0.93%, +3.51%]`** | **`-0.00156` `[-0.00212, -0.00106]`** | **`FAIL` (`DM-LL & MAE PASS`)** |
| **`SeqCoordODE_full vs B2` (`G2.matches_b2`)** | **Combined** | **`-0.000040` `[-0.000489, +0.000443]`** | **`-0.000072` `[-0.000192, +0.000040]`** | **`-0.15%` `[-1.94%, +1.69%]`** | **`+0.00024` `[-0.00009, +0.00058]`** | **`FAIL` (`26.76% < 26.91%`)** |
| `SeqCoordODE_full vs SeqCoordODE_instantaneous` | Combined | `-0.000233` `[-0.000601, +0.000128]` | `-0.000122` `[-0.000221, -0.000039]` | `-0.89%` `[-2.36%, +0.47%]` | `+0.00031` `[+0.00006, +0.00055]` | `No` |
| **`SeqCoordODE_tier0a vs B1`** | **Combined** | **`+0.006538` `[+0.005275, +0.007833]`** | **`+0.002915` `[+0.002542, +0.003338]`** | **`+24.99%` `[+21.26%, +28.27%]`** | **`-0.00672` `[-0.00750, -0.00596]`** | **`Yes`** |
| **`SeqCoordODE_tier0a vs A2_shuffled`** | **Combined** | **`+0.000786` `[+0.000239, +0.001349]`** | **`+0.000757` `[+0.000598, +0.000941]`** | **`+3.01%` `[+0.98%, +4.90%]`** | **`-0.00227` `[-0.00278, -0.00178]`** | **`Yes` (`All 3 Horizons`)** |
| **`SeqCoordODE_tier0a vs B2`** | **Combined** | `+0.000379` `[-0.000123, +0.000928]` | **`+0.000119` `[+0.000027, +0.000217]`** | **`+1.45%` (`28.36% > 26.91%`)** | **`-0.00047` `[-0.00077, -0.00016]`** | `DM-LL & MAE CI > 0` |
| `SeqCoordODE_tier0a vs SeqCoordODE_full` | Combined | `+0.000419` `[-0.000017, +0.000868]` | **`+0.000191` `[+0.000084, +0.000325]`** | `+1.60%` `[-0.07%, +3.40%]` | **`-0.00071` `[-0.00106, -0.00038]`** | `Day 3 MN-LL CI > 0` |

### 3.3 Scientific Interpretation of **Gate G2** (`R10 §2–3`, `D037`)

1. **Honest Pre-Registered Outcome (`Gate G2 = FAIL` on `SeqCoordODE_full`, Preserved Without Post-Hoc Re-Selection)**:
   - Per `Safeguard M8-S3`, `GateG2Result` evaluates `SeqCoordODE_full` strictly on read-weighted Multinomial LL/read and Combined Gap Closed: **`gate_g2.passed == False`** (`beats_b1 == True`, `matches_or_beats_b2_gap == False` [`26.76%` vs. `26.91%`, `-0.15%`, statistically tied with 95% CI `[-1.94%, +1.69%]`], and `beats_a2_shuffled == False` on read-weighted Multinomial LL/read [`+0.000368`, CI `[-0.000234, +0.000956]`]).
2. **Two Mechanistic Drivers Identified (`Verified` via [m08-t04-diagnostics.json](../docs/m08-contractive-cellstate-ode/evidence/m08-t04-diagnostics.json))**:
   - **Driver 1 — Overdispersion Weighting (`DM-LL` vs. Raw Read-Weighted `MN-LL`) & `A2_shuffled` Baseline Decomposition**: On the actual training objective **`dm_ll_per_read`** (which caps effective sample weight near $\hat{\phi}_{\text{DM}} \approx 203$ reads rather than letting a few `10,000+`-read housekeeping genes dominate) and on **`mean_ae_all`**, `SeqCoordODE_full` **strictly beats `A2_shuffled`** (`\Delta\text{DM-LL/read} = +0.000566`, 95% CI **`[+0.000383, +0.000766]`**; $\Delta\text{MAE} = -0.001558$, **`[-0.002119, -0.001055]`**; Changing-Gene MAE `0.11059` vs. `0.11759`). Meanwhile, `A2_shuffled` beats `A1_no_features` (`25.35%` vs. `20.36%`) because shuffling centered features collapses $p^0_g(\theta_0)$ toward uniform $1/C_g$ (`\hat{\kappa}_0 \approx 12.4` vs. `A1`'s `13.3–16.5`), recovering the uniform-shrinkage + `UNK`-context gain (`B1_UNK = 23.28%` in `M07`) without learning isoform identity (`Changing MAE = 0.11759` vs. `0.10942` on `SeqCoordODE_tier0a`).
   - **Driver 2 — `site_level` Variance of Unpretrained `Tier 0b` `MotifScannerEncoder` (`Confirming H-M07-2`)**: Stratifying `isoform_level` (`n=2,514`) vs. `site_level` (`n=713`) genes shows that on `isoform_level` genes, **`SeqCoordODE_full` (`28.72%`) and `SeqCoordODE_instantaneous` (`29.24%`) beat `B2` (`28.27%`)**. On `site_level` genes (`~570` inner-train genes/fold, only `~20` complete-`2×2` training genes/fold for the `512`-output `pair_head`), **`SeqCoordODE_tier0a`** reaches **`30.64%` Gap Closed** (`91.84%` direction accuracy, `0.11436` Changing MAE), whereas adding `MotifScannerEncoder` + `site_head` + `pair_head` drops `SeqCoordODE_full` to `18.29%` (`even at site_weight_decay = 1e-2`, mirroring `B2`'s `29.40% -> 21.04%` drop). Consequently, **`SeqCoordODE_tier0a` achieves the highest `Combined Gap Closed` (`28.36%`), `DM-LL/read` (`-0.692190`), `All-Gene MAE` (`0.04402`), `Changing-Gene MAE` (`0.10942`), and `Direction Accuracy` (`89.69%`) across all `9` models**—and clears all three `Gate G2` numerical thresholds (`beats B1`, `beats A2_shuffled` on Day 3, Day 5, & Combined Multinomial LL/read `[+0.000239, +0.001349]`, and `28.36% >= 26.91%` `B2` & `28.11%` `B2_tier0a`).
3. **3-Day Function-Class Equivalence (`RQ2`, `§6.3`) & Held-Out Case-Study Genes**:
   - On `GSE245324` (`T = 3` days, `2` forecast horizons), `SeqCoordODE_full` (`26.76%`) and `SeqCoordODE_instantaneous` (`27.65%`) have overlapping Multinomial LL CIs (`[-0.000601, +0.000128]`), confirming that `3` sampled days cannot identify per-token relaxation rates $\kappa_{g,i}$ beyond instantaneous readout (`motivating 5-day GSE245323 in M09`).
   - On held-out case-study genes excluded from all training/validation/PCA pools, **`SeqCoordODE_tier0a`** achieves the lowest Day-5 MAE on ***ACTN4*** (`0.0307` vs. `B2` `0.0331`, `B0` `0.0422`), and **`SeqCoordODE_instantaneous`** achieves the lowest Day-3/Day-5 MAE on ***HNRNPD*** (`0.0265 / 0.0325` vs. `B2` `0.0269 / 0.0376`, `SeqCoordODE_full` `0.0366 / 0.0383`, `B0` `0.0448 / 0.0718`).

---

## 4. **Gate G4** (`UNK` Calibration & Vocabulary Dropout `S3`) and Simulations `S1–S3` (`M08-C3`)

### 4.1 **Gate G4** & Mandatory `Artifact` vs. `Isoform` `UNK` Decomposition (`gate_g4.passed == True`, `Verified`)

- **Out-of-Fold `UNK` MAE (`Safeguard M8-S3`)**: Across all `3,227` development genes, `SeqCoordODE_full` lowers `UNK` MAE from `0.039813` (Day-0 `UNK` persistence `B0`) to **`0.034367`**, yielding `delta_unk_mae = -0.005446` (`95% CI [-0.006417, -0.004504] < 0`, `unk_mae_beats_day0 == True`, `unk_calibration_slope = 0.9954`).
- **Mandatory `Artifact` vs. `Isoform` `UNK` Decomposition (`D037`, `[R13-2]`)**:

| Horizon (`3,227` Dev Genes) | Day-0 Mean `UNK` Share | Observed Mean `UNK` Share | Predicted Mean `UNK` Share (`SeqCoordODE_full`) | Observed `SQANTI3` `Artifact` Mean Share (`Read %` of `UNK`) | Observed Sub-`5%` `Isoform` Mean Share |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Day 3** | `13.73%` | `15.39%` | `15.50%` | `12.05%` (`77.36%`) | `3.35%` |
| **Day 5** | `13.73%` | `16.96%` | `16.66%` | `13.09%` (`77.34%`) | `3.87%` |
| **Combined** | `13.73%` | `16.18%` | `16.08%` | `12.57%` (`77.35%`) | `3.61%` |

- **Real-Cohort Out-of-Fold `S3` Vocabulary Dropout (`Safeguard M8-S4`)**: Dropping the second-highest-Day-0-share known isoform ($\pi_{g,k^*}(0) \ge 0.05$ per `D037` vocabulary inclusion floor; `min = 0.0500`, median `0.1761`, $K_g \ge 2$) at test time across **all `2,434` $K_g \ge 2$ development genes**—recomputing `compute_active_sites_and_pairs`, re-centering `tier0a_centered` & `tier0b_iso_centered`, updating `gene_context`, and routing dropped counts strictly into `unk_isoform_counts`—yields **`s3_model_unk_mae = 0.060154`** vs. `s3_persistence_unk_mae = 0.068890`, **`s3_delta_mae = -0.008736`** (`95% CI [-0.009965, -0.007451] < 0`, `s3_hidden_recovery_beats_persistence == True`, `s3_pearson_r = 0.8855`).

### 4.2 Controlled Dirichlet-Multinomial Simulations `S1–S3` (`Verified`, [m8-simulations-s1-s3.tsv](m8-simulations-s1-s3.tsv))

| Simulation & Regime | Genes | Key Quantitative Outcome (`Verified`) | Scientific Interpretation |
| :--- | ---: | :--- | :--- |
| **`S1` — Planted Motif/Feature Grammar** | `16` eval (`160` total) | `full - B1` $\Delta\text{MN-LL} = +0.2463$ `[+0.1392, +0.3691]`; `full - A2` **`+0.2436` `[+0.1403, +0.3639]`** (`beats_a2 = True`) | Confirms cross-gene generalization when sequence features govern true ODE sensitivities. |
| **`S1` — Unrelated Negative Control** | `16` eval (`160` total) | `full - B1` $\Delta\text{MN-LL} = -0.1531$ `[-0.3165, -0.0357]`; `full - A2` `-0.1537` `[-0.3139, -0.0354]` (`beats_a2 = False`) | Zero false-positive sequence attribution when isoform shifts are independent of sequence. |
| **`S2` — `3`-Day Schedule (`[0, 3, 5]`, $\kappa_{\text{true}}=0.6$)** | `24` (`72` across 3 schedules) | Obs MAE: `0.03519` (`finite`) vs. `0.03519` (`inst.`); Interp MAE: **`0.05061`** vs. `0.15521` ($\hat{\kappa}_{\text{med}} = 0.20$) | Exact observed-knot tie at `T = 3` (`§6.3`), while contractive ODE still lowers interior `[2, 4]` MAE `3.07×`. |
| **`S2` — `5`-Day Schedule (`[0, 1, 2, 3, 5]`, `D035`)** | `24` (`72` across 3 schedules) | Obs MAE: **`0.03840`** vs. `0.07597` (`1.98×`); Interp MAE: **`0.05297`** vs. `0.09719` (`1.83×`, $\hat{\kappa}_{\text{med}} = 1.00$) | Matches `M09`'s `GSE245323` 5-day grid: intermediate days break `finite_kappa` vs. `instantaneous` degeneracy. |
| **`S2` — `9`-Day Schedule (`[0..8]`)** | `24` (`72` across 3 schedules) | Obs MAE: **`0.03000`** vs. `0.26740` (`8.91×`); Interp MAE: **`0.03198`** vs. `0.30322` (**`9.48×`**, **`\hat{\kappa}_{\text{med}} = 0.60 == \kappa_{\text{true}}`**) | Dense sampling recovers exact $\kappa_{\text{true}} = 0.6\text{ day}^{-1}$ and `9.5×` `[2, 4]` accuracy gain. |
| **`S3` — `200`-Gene Real-Cohort Dropout Invariants** | `200` real dev (`S1`-trained model) | `max_count_diff = 0.0`, `max_center_abs = 1.48e-16`, `artifact_preserved = True`, `design_rank_invariant_ok = True`, `r = 0.8412`, `s3_delta_mae = +0.00437` | Verifies exact `M8-S4` conservation invariants on `200` real dev genes (`full_s1` trained on synthetic `S1` data yields persistence-level MAE; `[simulations]` size keys in `m8_forecast.toml` use function defaults `160/24/200`). |

---

## 5. `Testbed A` `Layer B` Splicing Coordination, $\ker G(\tilde{\phi})$, and `Step 3/3A` Truncation (`M08-C4`)

Live execution of `scripts/m8_testbed_a.py --config configs/m8_testbed_a.toml` (`1,951.70 s` = `32.53 min`, `452.41 MiB` peak RSS, preceded by the mandatory `10`-seed probe in `319.40 s` per `Safeguard M8-S5`) evaluated endpoint-matched `2×2` transcripts across $\Delta_{12} \in \{563, 1518\}\text{ nt}$ (*HNRNPD* and *ACTN4* geometries), `truncation_mean` $\in \{10^6, 2000, 1000, 500\}\text{ nt}$, and `depth` $\in \{100, 300\}$ (`S_eval = 20`).

### 5.1 `Scenario 2A` Constant-Marginal Coordination Flip ($\Psi_1 \approx \Psi_2 \approx 0.5$, $J^\star: \pm 2.5 \to \mp 2.5$) & Zero-Bridge Rescue ([m8-testbed-a-coordination.tsv](m8-testbed-a-coordination.tsv))

| $\Delta_{12}$ (`nt`) | Trunc. Mean (`nt`) | Depth $N$ | Bridge Frac. | $\ker G$ Has-$J$ Rate | Mean $\Delta\ell_{\text{prof}}$ | `read_only_3d` $J$ MAE (`Conc.`) | `read_only_1d` $J$ MAE (`Conc.`) | **`phase2_planted` $J$ MAE (`Conc.`)** | `phase2_no_signal` $J$ MAE (`Conc.`) | `zero_bridge` `read_only_3d` $J$ MAE | **`zero_bridge` `planted` $J$ MAE** | `zero_bridge` `no_signal` $J$ MAE |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `563` | `10^6` | `100` | `99.9%` | `0.00` | `244.7` | `0.202` (`0.020`) | `0.201` (`0.020`) | **`0.187` (`0.019`)** | `0.210` (`0.022`) | `2.453` | **`0.792`** | `1.445` |
| `563` | `1000` | `100` | `34.8%` | `0.00` | `83.6` | `0.358` (`0.036`) | `0.349` (`0.036`) | **`0.304` (`0.033`)** | `0.386` (`0.043`) | `3.458` | **`0.782`** | `1.459` |
| `563` | `500` | `100` | `11.5%` | `0.00` | `26.8` | `0.714` (`0.069`) | `0.631` (`0.068`) | **`0.539` (`0.061`)** | `0.772` (`0.089`) | `4.397` | **`0.805`** | `1.486` |
| `563` | `500` | `300` | `11.7%` | `0.00` | `78.4` | `0.318` (`0.033`) | `0.315` (`0.033`) | **`0.306` (`0.033`)** | `0.397` (`0.043`) | `2.833` | **`0.792`** | `1.448` |
| `1518` | `10^6` | `100` | `99.7%` | `0.00` | `246.2` | `0.175` (`0.019`) | `0.174` (`0.019`) | **`0.169` (`0.018`)** | `0.174` (`0.019`) | `1.948` | **`0.733`** | `1.496` |
| `1518` | `2000` | `100` | `36.0%` | `0.00` | `81.5` | `0.308` (`0.033`) | `0.301` (`0.032`) | **`0.266` (`0.030`)** | `0.419` (`0.047`) | `2.783` | **`0.751`** | `1.502` |
| `1518` | `1000` | `100` | `13.4%` | `0.00` | `31.1` | `0.586` (`0.059`) | `0.585` (`0.060`) | **`0.435` (`0.046`)** | `0.666` (`0.074`) | `3.759` | **`0.780`** | `1.544` |
| **`1518`** | **`500`** | **`100`** | **`1.52%`** | **`0.20`** | **`4.39`** | `2.538` (`0.140`) | `1.585` (`0.145`) | **`0.715` (`0.077`)** | `1.324` (`0.153`) | `3.419` | **`0.775`** | `1.555` |
| **`1518`** | **`500`** | **`300`** | **`1.99%`** | **`0.00`** | **`13.64`** | `1.253` (`0.096`) | `0.967` (`0.096`) | **`0.518` (`0.057`)** | `0.980` (`0.111`) | `3.554` | **`0.783`** | `1.553` |

*(Full 16-cell table including `N = 300` intermediate rows and `phase2_misspecified_higher_order` [`0.925` $J$ MAE at `1518 nt, 500 nt, N=100`] is in [m8-testbed-a-coordination.tsv](m8-testbed-a-coordination.tsv). Across all `16` explicit zero-bridge cells [$A\mathbf{d}=\mathbf{0}$], `zero_bridge_ker_g_has_j_rate == 1.00` and `zero_bridge_delta_ell_prof_max <= 4.05e-06`.)*

- **Key Finding (`H-M08-4` Supported)**: When $5'$ truncation (`500 nt`) across *ACTN4*-scale separation (`1,518 nt`) collapses bridging reads to **`1.52%`** (`ker_g_has_j_rate = 20%`, $\Delta\ell_{\text{prof}} = 4.39$), read-only `3D` coordination inference breaks down (`J MAE = 2.538`, `concordance MAE = 0.1405`), while leak-free `phase2_planted_motif` (predicting `prior_phi_star` solely from out-of-gene sequence motif features) cuts $J$ MAE **`3.55×` (`0.715`)** and concordance MAE **`1.83×` (`0.0768`)**—and rescues complete zero-bridge unidentifiability ($A\mathbf{d}=\mathbf{0}$, `read_only_3d` $J$ MAE `1.61–4.40`) to **`0.733–0.817`** without fabricating precision on `phase2_no_signal_control` (`1.42–1.56`).
- **`Scenarios 2D & 2E`**: Under sample-heterogeneous coupling (`2D`, $\sigma_J = 0.35$), `heterogeneous_r4` achieves $J$ MAE `0.2086` (`shared_J = 0.2105`); under simultaneous marginal shifts + $J$ flip (`2E`), unconstrained `3D` achieves $J$ MAE `0.1542` (`1D = 0.1599`).

### 5.2 `Controls 2B-1 / 2B-2` Parametric-Bootstrap Null Calibration (`S_cal = 100 × B = 99`, `Verified` in `null_calibration.json`)

| Control Regime ($\sigma_{\text{marg}} = 0.35$) | Depth $N$ | Deviation Parameterization | `S_cal × B` | Mean LRT Stat $2(F_{\text{null}} - F_{\text{alt}})$ | Median Bootstrap $p$-Value | Empirical Type I Error at $\alpha = 0.05$ (`Binom 97.5% <= 0.100`) |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`2B-1` Independent ($J(t) \equiv 0$, varying $\tilde{h}$)** | `100` | **`shared_J` ($u_s = \tilde{L}[\delta\tilde{h}_s, 0]$)** | `100 × 99` | `3.340` | `0.475` | **`0.050` (`Nominal PASS`)** |
| `2B-1` Independent ($J(t) \equiv 0$, varying $\tilde{h}$) | `100` | `full_contrast` (unrestricted $u_s$) | `100 × 99` | `1.399` | `0.650` | `0.000` (over-conservative) |
| **`2B-1` Independent ($J(t) \equiv 0$, varying $\tilde{h}$)** | `300` | **`shared_J` ($u_s = \tilde{L}[\delta\tilde{h}_s, 0]$)** | `100 × 99` | `3.180` | `0.455` | **`0.050` (`Nominal PASS`)** |
| `2B-1` Independent ($J(t) \equiv 0$, varying $\tilde{h}$) | `300` | `full_contrast` (unrestricted $u_s$) | `100 × 99` | `0.623` | `0.670` | `0.000` (over-conservative) |
| **`2B-2` Constant Coupling ($J(t) \equiv +1.5$, varying $\tilde{h}$)** | `100` | **`shared_J` ($u_s = \tilde{L}[\delta\tilde{h}_s, 0]$)** | `100 × 99` | `2.411` | `0.430` | **`0.070` (`Nominal PASS`)** |
| `2B-2` Constant Coupling ($J(t) \equiv +1.5$, varying $\tilde{h}$) | `100` | `full_contrast` (unrestricted $u_s$) | `100 × 99` | `1.013` | `0.490` | `0.000` (over-conservative) |
| **`2B-2` Constant Coupling ($J(t) \equiv +1.5$, varying $\tilde{h}$)** | `300` | **`shared_J` ($u_s = \tilde{L}[\delta\tilde{h}_s, 0]$)** | `100 × 99` | `1.999` | `0.515` | **`0.060` (`Nominal PASS`)** |
| `2B-2` Constant Coupling ($J(t) \equiv +1.5$, varying $\tilde{h}$) | `300` | `full_contrast` (unrestricted $u_s$) | `100 × 99` | `0.537` | `0.600` | `0.000` (over-conservative) |

### 5.3 `Step 3 / Step 3A` Alignment & $5'$-Truncation Sensitivity (`Safeguard M8-S1`, `[R13-3]`, [m8-testbed-a-truncation.tsv](m8-testbed-a-truncation.tsv))

| Truncation Mean (`nt`) | Observation Stage (`minimap2 2.31` + `oarfish 0.11.0`) | Emitted Reads | `fallback_reads` | `zero_coverage` | $J$ MAE | Concordance MAE | Isoform $\pi$ MAE | Converged |
| :---: | :--- | ---: | ---: | ---: | :---: | :---: | :---: | :---: |
| `2000` | `oracle` (exact `ReadModel.span_likelihood`) | `1,743` | `0` | `0` | `0.1173` | `0.0135` | `0.0251` | `True` |
| `2000` | `stage1` (alignment score only) | `1,673` | `0` | `0` | `0.1152` | `0.0133` | `0.0252` | `True` |
| `2000` | `stage2_p1` (static logistic `CoverageModel` + P1) | `1,673` | `0` | `0` | `0.3370` | `0.0309` | `0.0316` | `True` |
| `2000` | **`step3a_analytical` (`SpanTruncationModel`)** | `1,673` | `0` | `0` | **`0.1152`** | **`0.0133`** | **`0.0252`** | `True` |
| `2000` | **`step3a_empirical` (`SpanTruncationModel.fit`)** | `1,673` | `0` | `0` | **`0.1152`** | **`0.0133`** | **`0.0252`** | `True` |
| `2000` | `oarfish_model_truncation` (sample abundance `.quant`) | `1,673` | `0` | `0` | `—` | `—` | `0.0306` | `True` |
| `500` | `oracle` (exact `ReadModel.span_likelihood`) | `1,803` | `0` | `0` | `0.3957` | `0.0384` | `0.0357` | `True` |
| `500` | `stage1` (alignment score only) | `1,578` | `0` | `0` | `0.3493` | `0.0339` | `0.0341` | `True` |
| **`500`** | **`stage2_p1` (static logistic `CoverageModel` + P1)** | `1,578` | `0` | `0` | **`1.0215`** | **`0.0793`** | **`0.0815`** | `True` |
| **`500`** | **`step3a_analytical` (`SpanTruncationModel`)** | `1,578` | `0` | `0` | **`0.3493`** | **`0.0339`** | **`0.0341`** | `True` |
| **`500`** | **`step3a_empirical` (`SpanTruncationModel.fit`)** | `1,578` | `0` | `0` | **`0.3493`** | **`0.0339`** | **`0.0341`** | `True` |
| `500` | `oarfish_model_truncation` (sample abundance `.quant`) | `1,578` | `0` | `0` | `—` | `—` | `0.0543` | `True` |

- **Truncation Bias Removal (`Verified`)**: On the `4` endpoint- and length-matched **`1,603 nt`** synthetic MXE transcripts (`400 + 120 + 563 + 120 + 400 = 1,603 nt`), static `Stage 2` logistic `CoverageModel` (`stage2_p1`) suffers a **`2.92×` $J$ MAE inflation** (`1.0215` vs. `0.3493`) and **`2.39×` $\pi$ MAE inflation** (`0.0815` vs. `0.0341`) at `500 nt` truncation because per-transcript empirical bin estimation in `CoverageModel.fit` distorts $3'$ coverage weights on minority (`~4%` share) isoforms at $|J| = 2.5$. Both `step3a_analytical` and non-withheld-fitted `step3a_empirical` (`SpanTruncationModel.fit`, `90%` `SHA-256` training reads only) completely eliminate this distortion (`zero_coverage = 0`, `fallback_reads = 0`, `|step3a_empirical - step3a_analytical| < 1e-5` on $\pi$ MAE, outperforming abundance-only `oarfish --model-truncation` `0.0543`).

---

## 6. `R12` Scientific Claim Ledger, Seven-Step Equation Checks, `R13` Citations, and Checker Audit (`M08-C5`)

### 6.1 `R12 §1` Claim Progression Ledger & `R12 §2` Seven-Check Summary ([r12-equation-checks.json](../docs/m08-contractive-cellstate-ode/evidence/r12-equation-checks.json))

| Claim ID | Concise Statement | Final `R12` Status | Live Symbolic, Numerical (`DOP853`), Experimental, & Falsification Evidence (`Verified`) |
| :--- | :--- | :--- | :--- |
| **`C-M08-1`** | State-independent bounded target forcing ($\tilde{h}^\star, J^\star \in [-6, 6]$) with diagonal damping $\kappa \in [0.1, 5.0]$ (and exact piecewise-linear closed form in `SingleGeneCoordModel`, `M8-S5`) satisfies Euclidean contraction, $\kappa \to 0^+$ / $\kappa \to \infty$ limits, `< 1e-8` analytical-vs-`dopri5` agreement, `<= 1e-3` tight `dopri5` share stability, and `< 1e-15` `0 <-> 1` label-swap invariance (**Gate G3**). | **`checked` & `supported`** | All 7 `R12 §2` checks passed in [verify_r12_m08_equations.py](../docs/m08-contractive-cellstate-ode/scratch/verify_r12_m08_equations.py): `SymPy` `dsolve` residual `0`, $\kappa\to 0^+$ & $\kappa\to\infty$ limits `0`, Lyapunov margin `-2*dk1*du1^2 - 2*dk2*du2^2 <= 0`, swap logit diff `0`; `SingleGeneCoordModel` vs. `SciPy DOP853` (`1e-13, 1e-15`) max diff `6.22e-15` (`2.68e-12` vs. `dopri5`), `CellStateNODE` vs. `DOP853` `1.11e-11`; live **Gate G3 `PASS`** (`1.34e-7` on `80`-gene CV audit; `4.07e-7`–`1.13e-6 <= 1e-3` across all `3,227` dev genes, swap `0.0` across all `25` active-pair genes); falsification proved $\kappa = -0.5$ grows perturbations `12.18×` and non-antisymmetric bias leaks `0.174` swap error. |
| **`C-M08-2`** | Centered `2×2` score identities satisfy $\partial\ell_r/\partial J = \frac{1}{2}(P(B_1=B_2\mid r) - c)$ (`= 0` on $\tilde{h}_1 = 0$ for Site-2-only reads and jointly on $\tilde{h}_1=\tilde{h}_2=0$), $u_s = \tilde{L}(\delta\tilde{h}_{s,1}, \delta\tilde{h}_{s,2}, 0)^\top$ preserves exact $J_s = J(t_s)$, and $\ker G(\tilde{\phi})$ detects zero-bridge $J$-unidentifiability where raw $-\nabla^2_{\tilde{\phi}}\ell(\tilde{\phi})$ is generically full-rank. | **`checked` & `supported`** | All 7 `R12 §2` checks passed: `SymPy` $\tilde{L}\tilde{L}^{-1}=I_3$, log-OR residual `0`, `shared_J` residual `0`, Site-2-only score & $\partial\ell/\partial\tilde{h}_1 = \sigma(J/2)-\frac{1}{2}$ residuals `0`; zero-bridge $G(\tilde{\phi})$ smallest SV `2.36e-17` (`ker_g_dim = 1`, `ker_g_has_j_component = True`, $\Delta\ell_{\text{prof}} = 1.49e-7$) while raw autograd $-\nabla^2\ell$ smallest SV is `0.0462 > 0` (`falsification of raw Hessian diagnostic`); unrestricted $u_1$ corrupts $J_s$ by $+u_1$. |
| **`C-M08-3`** | Out-of-fold 5-fold `Layer A` CV (`3,227` dev genes, `325`-gene guarded PCA) and `S1–S3` establish **Gate G4 `PASS`** (`UNK` MAE `-0.00545`, `S3` `-0.00874`), `S1` planted vs. negative control, and `S2` `3`-day tie vs. `5/9`-day lag recovery (`9.48×`), while pre-registered **Gate G2** on `SeqCoordODE_full` is **`FAIL`** (`26.76%` vs. `26.91%` `B2`; `MN-LL` vs. `A2` spans `0` while `DM-LL` & `MAE` exclude `0`, and `SeqCoordODE_tier0a` reaches **`28.36%`** clearing all 3 thresholds). | **`supported` (`Gate G4`, `S1`, `S2`, & `tier0a` ODE) / `refuted` on pre-registered `SeqCoordODE_full` `Gate G2`** | Verified live via `scripts/m8_layer_a_cv.py` (`gate_g2_g3_g4_summary.json`, `simulations_s1_s3.json`) and stratified diagnostics ([m08-t04-diagnostics.json](../docs/m08-contractive-cellstate-ode/evidence/m08-t04-diagnostics.json)). |
| **`C-M08-4`** | On `Testbed A` ($\Delta_{12} \in \{563, 1518\}\text{ nt}$), `CenteredJointObjective` (`shared_J`) + Phase-1 planted-motif `SingleGeneCoordModel` rescues `Scenario 2A` (`2.538 -> 0.715` $J$ MAE at `1.52%` bridging) and explicit zero-bridge controls (`3.42 -> 0.775`), maintains nominal `0.050–0.070` Type I error across `S_cal = 100 × B = 99` (`2B-1/2B-2`), and cuts `500 nt` truncation $J$ MAE `2.92×` (`1.0215 -> 0.3493`) via `SpanTruncationModel`. | **`supported`** | Verified live via `scripts/m8_testbed_a.py` (`coordination_grid.json`, `null_calibration.json`, `step3_truncation.json`). |

### 6.2 `R13 §1` Full-Text Verified External Citations ([r13-citations.md](../docs/m08-contractive-cellstate-ode/evidence/r13-citations.md))

1. **`[R13-1]` Ulicevic et al. (2024)**, *"Uncovering the dynamics and consequences of RNA isoform changes during neuronal differentiation"*, *Molecular Systems Biology* **20**, 767–798 (`DOI: 10.1038/s44320-024-00039-4`, `PMCID: PMC11219738`; full-text JATS XML retrieved live; Results `Fig. 1A–B`, `Fig. 3A`, `Fig. EV3B`: *"cells differentiate into neuron-like cells of mostly bipolar morphology within 5 days"*) — **`Verified`**, grounding `GSE245324` 2D PCA cell-state progression and isoform dynamics.
2. **`[R13-2]` Pardo-Palacios et al. (2024)**, *"SQANTI3: curation of long-read transcriptomes for accurate identification of known and novel isoforms"*, *Nature Methods* **21**, 793–797 (`DOI: 10.1038/s41592-024-02229-2`, `PMCID: PMC11093726`; full-text JATS XML retrieved live; Main text `Fig. 1b–c`: *"The second module in the SQANTI3 workflow is artifact filtering based on QC descriptors"*) — **`Verified`**, grounding `Tier 0a` structural features and `Artifact` vs. `Isoform` `UNK` decomposition.
3. **`[R13-3]` Zare Jousheghani, Singh, & Patro (2025)**, *"Oarfish: enhanced probabilistic modeling leads to improved accuracy in long read transcriptome quantification"*, *Bioinformatics* **41**(Suppl. 1), i304–i313 (`DOI: 10.1093/bioinformatics/btaf240`, `PMCID: PMC12261437`; full-text JATS XML retrieved live; Sections `1` & `2.1`: *"Compared to existing methods, oarfish includes a novel coverage model term"*) — **`Verified`**, grounding `Step 3 / Step 3A` coverage vs. truncation modeling.
4. **`[R13-4]` Chen, Rubanova, Bettencourt, & Duvenaud (2018)**, *"Neural Ordinary Differential Equations"*, *NeurIPS* **31** (`arXiv:1806.07366`; full-text HTML retrieved live; Abstract & Sections `1–3`, `5`: *"we parameterize the derivative of the hidden state using a neural network"*) — **`Verified`**, grounding `CellStateNODE` continuous-time integration and **Gate G3** adaptive `dopri5` tolerance verification.

### 6.3 Parallel Two-Checker `R12 §3` Independent Synthesis (`Verified Isolated`: `pair_id = r12-m08`)

Per `R12 §3`, two concurrent, strictly isolated `Team Manager` (`advisory-checker`, `gemini-4-carbon-high`) instances—`chk-m08-a` ([consultation-m08-checker-a-report.md](../docs/m08-contractive-cellstate-ode/r12-check/chk-m08-a/consultation-m08-checker-a-report.md)) and `chk-m08-b` ([consultation-m08-checker-b-report.md](../docs/m08-contractive-cellstate-ode/r12-check/chk-m08-b/consultation-m08-checker-b-report.md)), verified isolated via `dispatch_ctl.py verify-isolation --pair-id r12-m08` (`verified_isolated: true`) and synthesized in [consultation-m08-report.md](../docs/m08-contractive-cellstate-ode/consultation-m08-report.md)—independently audited `C-M08-1..C-M08-4`:

- **Mathematical, Code, Hygiene, & Numerical Agreement (`0` Functional / Numerical Discrepancies)**: Both checkers independently executed custom `SymPy`, `SciPy DOP853` (`1e-13, 1e-15`), `PyTorch` autograd/finite-difference, full `3,227`-gene batched `dopri5` (`4.07e-7` & `1.13e-6 <= 1e-3`) + all `25` active-pair / $M_g \ge 3$ swap checks (`0.0`), `325`-gene confirmation masking & PCA `forbidden_gene_ids` audits, `A1` (`0.0` feature-corruption diff) & `A2` split-isolation checks, `SpanTruncationModel` (`0.0` vs. `ReadModel.span_likelihood`, `0.0` withheld-read drift), and first-principles OOF/bootstrap recomputations (`0.0` bit-exact diff across all `9` models × `3` horizons and `2,000`-draw CIs), confirming **`C-M08-1` & `C-M08-2` `checked & supported`**, **`C-M08-4` `supported`**, and **`C-M08-3` `supported` (`Gate G4`, `S1`, `S2`, `tier0a`) / `refuted` (`FAIL`) on pre-registered `SeqCoordODE_full` `Gate G2`**.
- **Prose Precision Reconciliation Applied (`D1–D6`, `Verified` Against Primary Code)**: Both checkers independently flagged six draft-report prose nuances—(`D1`) distinguishing the `80`-gene (`16`/fold) CV `Gate G3` slice (`1.34e-7`) from the full `3,227`-gene batched check (`4.07e-7`–`1.13e-6`), (`D2`) replacing the draft observed negative Hessian formula and *"strictly positive-definite"* wording in §1.3 with exact $G(\tilde{\boldsymbol{\phi}}) - \sum_k (\partial\ell/\partial\pi_k)\nabla^2_{\tilde{\boldsymbol{\phi}}}\pi_k$ (generically full-rank/non-singular away from the MLE, though potentially indefinite) + $\tilde{h}_1 = 0$ single-read locus, (`D3`) citing equal `1,603 nt` synthetic MXE lengths in §5.3 rather than `1,210..1,414 nt`, (`D4`) aligning §1.1 Axis-2 PCA sign-pinning prose with `cellstate.py:358-371`, (`D5`) citing $\pi_{g,k^*}(0) \ge 0.05$ (`D037` floor) in §4.1, and (`D6`) clarifying Table 4.2 `S2` (`24` genes/schedule = `72` total) & `S3` (`200` real dev genes under `S1`-trained `full_s1`) + Table 5.2's `Binomial(100, 0.05)` header. Every item was verified directly against `cellstate.py` and `evaluate.py` and resolved above.

---

## 7. Limitations, Scope Boundaries, and Forward Handoff to `M09`

1. **`T = 3` Horizon Identifiability Limit on `GSE245324` (`D035`)**: With only `2` forecast horizons (`Days 3` and `5`), `SeqCoordODE` (`finite_kappa`) and `SeqCoordODE` (`instantaneous`) share nearly identical observed-knot expressivity (`26.76%` vs. `27.65%`), whereas `Simulation S2` demonstrates `1.83×–9.48×` interior/lag gains at `5` and `9` sampled days—directly motivating `M09`'s 5-day `GSE245323` (`Days 0, 1, 2, 3, 5`) held-out `Day 2` interpolation benchmark.
2. **Small-Sample `site_level` Variance of Unpretrained `Tier 0b` `MotifScannerEncoder`**: Across `~570` `site_level` training genes/fold (`~20` complete `2×2` genes/fold), `SeqCoordODE_tier0a` (`28.36%` Combined Gap Closed, `30.64%` on `site_level`) outperforms `SeqCoordODE_full` (`26.76%`, `18.29%` on `site_level`), whereas in `Testbed A` (`Layer B`), when motif grammar genuinely governs coupling, Phase-1 sequence priors rescue `J` MAE `3.55×` under `500 nt` truncation. Both `SeqCoordODE_tier0a` and `SeqCoordODE_full` are carried forward transparently into `M09` development evaluation before locking the single `M10` confirmation specification.
3. **Untouched Confirmation Split & Deferred `Mode B` (`D034`, `D037`)**: All `325` `D037` confirmation genes (`309` `chr8,9,18` + `16` off-`chr8,9,18` `M02` `reporting`) remain `100%` Day-3/Day-5 `NaN`-masked (`assert_confirmation_masked`) and blocked from `CellStatePCAResult` until `M10`, and `Mode B` open-site BAM expansion + multi-condition `Δτ` `Scenario 2C` sweeps remain excluded per `D034`.
