# M07 — Hybrid Splicing/Isoform Tokenizer, Cohort Tables, `Tier 0a/0b` Motif Contrasts, and Baselines `B0–B2`

- **Status**: **Complete (`Stage A` verified, `2026-11-15`; `R12` 2-checker audit recorded below)** — `3,552`-gene `Layer A` cohort (`3,227` development + `325` `NaN`-masked confirmation), `200`-gene `M06` site/rank feasibility table, and 5-fold chromosome-grouped cross-validation across `B0–B2` executed and verified live on local Apple M2 CPU (`119.84 s`, `1.61 GiB` peak RSS).
- **Milestone Contract & Plan**: [README.md](../docs/m07-tokenizer-and-baselines/README.md) (`v2.0`), [milestone-plan.md](../docs/m07-tokenizer-and-baselines/milestone-plan.md) (`v1.1`), [interface-contract-tokenizer.md](../docs/m07-tokenizer-and-baselines/interface-contract-tokenizer.md) (`v1.2`, [ruling-M07-T01a-001.md](../docs/m07-tokenizer-and-baselines/ruling-M07-T01a-001.md)), [interface-contract-features.md](../docs/m07-tokenizer-and-baselines/interface-contract-features.md) (`v1.1`), [interface-contract-baselines.md](../docs/m07-tokenizer-and-baselines/interface-contract-baselines.md) (`v1.1`).
- **Evidence Ledger**: [m07-t04-experiments.md](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-experiments.md), [m07-t04-diagnostics.json](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-diagnostics.json), [r12-equation-checks.json](../docs/m07-tokenizer-and-baselines/evidence/r12-equation-checks.json), [r13-citations.md](../docs/m07-tokenizer-and-baselines/evidence/r13-citations.md), [integration-report.md](../docs/m07-tokenizer-and-baselines/tm-m07-int/integration-report.md), plus isolated parallel checker reports in `docs/m07-tokenizer-and-baselines/r12-check/chk-m07-{a,b}/`.
- **Package Source Provenance (`benchmark.source_hash()`)**: `2ad00cd62c8846cc6cb91d603f8ab515bbb8d527f7d6793e197795b64a75dd36` (`Verified` live; shifted deterministically from `M06`'s `7e02a7f4...` solely because `src/read2iso/tokenizer.py` was added alongside `src/read2iso/forecast/*.py`; all frozen `M01–M06` modules are byte-unchanged).
- **Primary Units & Hygiene Gates**: Read-generation proportions $\pi$ (`D006`); untouched `data/test/m5/` (`D008`, `D036`); automated `SQANTI3` multi-sample leak-list rejection (`M07-C2`, `D037`); **strict Day-3 and Day-5 `NaN` masking on all `325` `D037` confirmation-split genes** (`chr8, 9, 18` [`309` genes] $\cup$ `20` `M02` `reporting` genes [`16` outside `chr8, 9, 18`]) enforced via `assert_confirmation_masked` (`M07-C1`, `M07-C2`); *HNRNPD* and *ACTN4* excluded from sequence-encoder training (`is_encoder_train_excluded == True`) while scored out-of-fold (`D037`).
- **Evidentiary Labels (`R03`, `R12`, `R13`)**: `Verified` = directly supported by live command/artifact inspection in this session; `Inferred` = logically derived from `Verified` facts; `Unverified` = outside executed scope with required verification stated; equations and claims carry explicit `R12` progression (`checked` / `supported` / `refuted`).

---

## 1. Architecture, Hybrid Tokenization, and Data-Hygiene Pipeline

```mermaid
flowchart LR
    subgraph Inputs["Read-Only Local GSE245324 Inputs"]
        gff["ONT Annotation GFF + tx2gene.tsv + m2-shortlist.tsv"]
        sq["SQANTI3 Classification (50,468 tx)"]
        cnt["ONT Raw Counts (9 samples: Days 0, 3, 5 x 3)"]
        fa["GRCh38 genome.fa + .fai"]
    end

    subgraph Hygiene["Tokenizer & Hygiene Guards (tokenizer.py & features.py)"]
        tok["SplicingTokenizer<br/>(B_tilde in {-1/2,+1/2}, Active P_g, L_tilde, Mode A)"]
        coh["build_layer_a_cohort<br/>(3,552 Usable Genes; Artifact vs Isoform UNK)"]
        mask["D037 Confirmation Mask<br/>(325 Conf Genes -> Day-3/5 NaN; 3,227 Dev)"]
        leak["Leak-List Guard<br/>(Reject FL, FL.*, iso_exp, gene_exp, ratio_exp, cov, ratio_TSS)"]
        feat["Tier 0a (14D Centered) + Tier 0b (16D Iso + 24D Site)<br/>MotifScannerEncoder (Delta e_m, < 1e-15 Swap)"]
    end

    subgraph CV["5-Fold Chromosome-Grouped CV (baselines.py)"]
        split["5 Whole-Chromosome Folds on 3,227 Dev Genes<br/>(HNRNPD & ACTN4 Excluded from Encoder Fit)"]
        lad["Matched Ladder: B0 -> B1_uniform -> B1 -> B1_UNK -> B2_tier0a -> B2"]
        eval["Out-of-Fold Gate G1 (2,000x Paired Gene Bootstrap) + Stratified Audits"]
    end

    gff -->|"Exon tuples"| tok
    gff -->|"Chrom & M02 split"| coh
    cnt -->|"Day-0/3/5 counts"| coh
    sq -->|"Isoform vs Artifact"| coh
    coh -->|"split == confirmation"| mask
    sq -->|"12 safe cols only"| leak
    leak -->|"Validated annotations"| feat
    tok -->|"Choice 0/1 splice paths"| feat
    fa -->|".fai 180-nt oriented windows"| feat
    mask -->|"assert_confirmation_masked"| split
    tok -->|"b_tilde_active"| lad
    feat -->|"Tier 0a/0b + Day-0 context"| lad
    split -->|"Train/inner-val/eval"| lad
    lad -->|"OOF pi_day3, pi_day5"| eval
```

*(Diagram status per `R20 §3.7`: Current-state `flowchart LR` source audited as text against all seven `R20 §3` checks — zero orphan nodes, exact declared IDs, labeled edges, explicit `NaN` masking and leak-rejection paths, matches integrated `src/read2iso/{tokenizer.py,forecast/*}` code, real module boundaries, and honest text-only inspection disclosure.)*

### Mathematical Formulation (`Verified` in `tokenizer.py`, `features.py`, `baselines.py`)

1. **Two-Level Hybrid Tokenization (`src/read2iso/tokenizer.py`, `D034`)**:
   - For each usable gene $g$ (`$\ge 20$` total reads in all `9` samples, `$\ge 1$` `SQANTI3` `Isoform` transcript with `$\ge 5\%$` pooled Day-0 share, and `$C_g = K_g + \mathbb{I}[\text{has\_unk}_g] \ge 2$` tokens), `SplicingTokenizer` extracts strand-oriented $5' \to 3'$ binary internal splicing events $\mathcal{V}_g$ (`cassette_exon`, `mutually_exclusive_exons`, `alt_5ss`, `alt_3ss`) over active isoforms $\Omega_g$ ($|\Omega_g| = K_g$), encoding centered incidence $\tilde{B}_{g,k,m} = B_{g,k,m} - \frac{1}{2} \in \{-\frac{1}{2}, +\frac{1}{2}\}$.
   - **Level 1 (`site_level`) vs. Level 2 (`isoform_level`)**: A gene is `site_level` iff $K_g \ge 2$, $M_g \ge 1$, zero `multiway_internal` events occur among $\Omega_g$, and all $K_g$ rows of $\tilde{B}_g$ are distinct (`tokenizer.py:807-813`; coupled `terminal_5utr`, `terminal_3utr`, or `intron_retention` variation on `site_level` genes remains logged in `nonbinary_events` and modeled via `iso_head`); otherwise it seamlessly retains `isoform_level` (`whole-isoform + UNK`) representation so **zero usable genes are dropped**.
   - **Active-Site & Full-Rank Pair Masking (`\mathcal{P}_g`)**: Greedy column-rank selection builds $[1, \tilde{B}_{g,\text{act}}, \tilde{P}_g] \in \mathbb{R}^{K_g \times (1 + M_{\text{act}} + |\mathcal{P}_g|)}$ with exact full column rank $1 + M_{\text{act}} + |\mathcal{P}_g| \le K_g$, eliminating unidentifiable interaction nullspaces on incomplete catalogs ($K_g < 4$).
   - **Centered `2×2` Parameterization & Dyadic Adapter (`C-M07-1`)**: On complete `2×2` genes ordered as `((0,0), (1,0), (0,1), (1,1))`, unnormalized scores $s_{b_1 b_2} = \tilde{h}_1 \tilde{b}_1 + \tilde{h}_2 \tilde{b}_2 + J \tilde{b}_1 \tilde{b}_2$ map bijectively to `JointObjective`'s reference-anchored logits $z = (s_{00}-s_{11},\, s_{10}-s_{11},\, s_{01}-s_{11})^\top = \tilde{L}\tilde{\phi}$ ($z_{11}=0$) via exact dyadic matrices:
     $$\tilde{L} = \begin{pmatrix} -1 & -1 & 0 \\ 0 & -1 & -\tfrac{1}{2} \\ -1 & 0 & -\tfrac{1}{2} \end{pmatrix}, \qquad \tilde{L}^{-1} = \begin{pmatrix} -\tfrac{1}{2} & \tfrac{1}{2} & -\tfrac{1}{2} \\ -\tfrac{1}{2} & -\tfrac{1}{2} & \tfrac{1}{2} \\ 1 & -1 & -1 \end{pmatrix}, \qquad \tilde{L}\tilde{L}^{-1} = I_3.$$

2. **Within-Gene Centered `Tier 0a` & Contrastive `Tier 0b` Sequence Features (`src/read2iso/forecast/features.py`, `Safeguards S1, S2, S4`)**:
   - **Automated Leak Guard (`M07-C2`)**: `assert_no_leaked_columns` rejects every multi-sample `SQANTI3` expression/coverage column (`FL`, `FL.*`, `iso_exp`, `gene_exp`, `ratio_exp`, `min_cov`, `min_sample_cov`, `min_cov_pos`, `sd_cov`, `ratio_TSS`) with `ValueError`.
   - **`Tier 0a` (`14D`) & `Tier 0b` Isoform (`D_ISO0B = 16`, `Safeguard S1`)**: Within-gene mean-centered structural/coding/NMD/UTR/CAGE/polyA annotations (`Tier 0a`) and `.fai`-streamed `GRCh38` splice-site consensus PWM + exon/intron GC + neuronal RBP density features (`Tier 0b`), paired with `4D` Day-0-only gene context `DAY0_GENE_CONTEXT_NAMES = ("log_day0_depth", "log_vocab_size", "log1p_day0_oov_tx_count", "day0_unk_share")` $= \big[\log N_g(0),\, \log K_g,\, \operatorname{log1p}(\text{day0\_oov\_observed\_tx\_count}_g),\, n_{g,\text{UNK}}(0)/N_g(0)\big]$ (`features.py:85-90, 1234-1242`).
   - **Contrastive `MotifScannerEncoder` (`D_MOTIF = 24`) & Structural Odd Symmetry (`Safeguard S2`)**: Choice-0 and Choice-1 `180-nt` strand-oriented splice-site windows (`30 nt` exonic + `150 nt` intronic; exact `"-"` strand 0-based half-open intervals pinned in `Safeguard S4`) pass through shared weights $f_\theta$ to form $\Delta\mathbf{e}_{g,m} = f_\theta(\text{seq}_{g,m,1}) - f_\theta(\text{seq}_{g,m,0})$ (odd) and $\bar{\mathbf{e}}_{g,m} = \frac{1}{2}(f_\theta(\text{seq}_{g,m,1}) + f_\theta(\text{seq}_{g,m,0}))$ (even). In `SeqDirectSpline(variant="B2")`, site readout is structurally antisymmetrized in $\Delta\mathbf{e}$:
     $$g_{\theta,t}(\Delta\mathbf{e}, \bar{\mathbf{e}}) = \frac{1}{2}\Big(h_{\theta,t}(\Delta\mathbf{e}, \bar{\mathbf{e}}) - h_{\theta,t}(-\Delta\mathbf{e}, \bar{\mathbf{e}})\Big),$$
     so flipping any binary site $0 \leftrightarrow 1$ ($\tilde{B}'_{g,k,m} = -\tilde{B}_{g,k,m}$, $\Delta\mathbf{e}'_{g,m} = -\Delta\mathbf{e}_{g,m}$, $\bar{\mathbf{e}}'_{g,m} = +\bar{\mathbf{e}}_{g,m}$) leaves $\tilde{B}_{g,\text{act}}\,g_{\theta,t}(\Delta\mathbf{E}_g, \bar{\mathbf{E}}_g)$ and $\hat{\pi}_g(t)$ invariant to machine precision (`< 1e-15`) at **every** random or trained parameter state.

3. **`Layer A` Dirichlet-Multinomial Loss & Shrunk Day-0 Anchor (`src/read2iso/forecast/baselines.py`, `Safeguard S3`)**:
   - Replicate count vectors $\mathbf{n}_{g,s} \in \mathbb{R}_{\ge 0}^{C_g}$ ($N_{g,s} = \sum_c n_{g,s,c}$) at forecast horizons $t_s \in \{3, 5\}$ are scored under the `Layer A` Dirichlet-multinomial log-likelihood (with concentration $\hat{\phi}_{\text{DM}} > 0$ estimated strictly on training-fold replicate triples):
     $$\ell_{\text{DM}}(\mathbf{n} \mid \boldsymbol{\pi}, \phi_{\text{DM}}) = \log\Gamma(\phi_{\text{DM}}) - \log\Gamma(N + \phi_{\text{DM}}) + \sum_{c=1}^{C_g}\big[\log\Gamma(n_c + \phi_{\text{DM}}\pi_c) - \log\Gamma(\phi_{\text{DM}}\pi_c)\big].$$
   - Each model `B1..B2` anchors logits at $\eta_{g,c}(0) = \log(n_{g,c}(0) + \kappa_0 p^0_{g,c})$, fitting $\kappa_0 > 0$ strictly on training-fold Day-3/Day-5 `Layer A` forecast loss (`samples 3..8`) while keeping auxiliary Day-0 cross-entropy on $p^0_g(\theta_0)$ decoupled from $\kappa_0$ (`Safeguard S3`), preventing in-sample Day-0 self-likelihood collapse ($\hat{\kappa}_0 \to 0$).

---

## 2. `3,552`-Gene `Layer A` Cohort, `D037` Split Hygiene, and `UNK` Decomposition (`RQ1`, `M07-C1`, `H-M07-3`)

Live execution of `scripts/m7_cohort_audit.py cohort` (`Verified` in [m07-t04-experiments.md](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-experiments.md)) regenerates the exact **`3,552`-gene `Layer A` cohort** ([m7-cohort-summary.tsv](m7-cohort-summary.tsv)) from `GSE245324` raw ONT counts (`50,468` `tx2gene.tsv` transcripts across `17,386` genes; `ruling-M07-T01a-001` static ONT `counts_path` row-presence rule eliminates the single zero-ONT Illumina-only `UNK` transcript `TCONS_00102791` on `ENSG00000161057.12` without inspecting any post-Day-0 counts):

| Cohort Partition / Stratum (`Verified`) | Gene Count | `site_level` (`Level 1`) | `isoform_level` (`Level 2`) | `has_unk == True` | Day-3 / Day-5 Target Status |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Total Usable `Layer A` Cohort** | **`3,552`** | `791` (`22.27%`) | `2,761` (`77.73%`) | `2,980` (`83.90%`) | `0` usable genes dropped |
| Pre-union `chr8, 9, 18` chromosomes | `309` | `72` | `237` | `261` | Subset of confirmation split |
| Pre-union non-`chr8, 9, 18` chromosomes | `3,243` | `719` | `2,524` | `2,719` | `16` `M02` `reporting` genes moved to confirmation |
| **`D037` Development Split (`5`-fold CV)** | **`3,227`** | **`713` (`22.10%`)** | **`2,514` (`77.90%`)** | **`2,706` (`83.85%`)** | Unmasked (`18` `M02` `tuning`; *HNRNPD* & *ACTN4* excluded from encoder fit) |
| **`D037` Confirmation Split (`M10` one-shot)** | **`325`** | **`78` (`24.00%`)** | **`247` (`76.00%`)** | **`274` (`84.31%`)** | **`325 / 325` hard-masked with `NaN`** (`309` `chr8,9,18` + `16` off-`chr8,9,18` `M02` `reporting`) |

- **Active Isoform & Binary-Site Multiplicity (`Verified`, [m07-t04-diagnostics.json](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-diagnostics.json))**: Across all `3,552` genes, active isoform count $K_g$ spans `1` (`875` genes, all paired with `has_unk=True` so $C_g = 2$), `2` (`1,102`), `3` (`731`), `4` (`424`), and `5–10` (`420`). Among the `791` `site_level` genes, `606` have $M_g = 1$ binary site, `162` have $M_g = 2$, `17` have $M_g = 3$, and `6` have $M_g = 4$; **`32` genes** (`25` in `development`) carry at least one full-column-rank identifiable pairwise interaction (`|\mathcal{P}_g| \ge 1`), including **`18` complete `2×2` genes** ($K_g=4, M_g=2, \text{rank}=4$).
- **Mandatory `Artifact` vs. `Isoform` `UNK` Decomposition (`D037`, `H-M07-3` — `Supported`, `Verified`)**:
  To avoid compositional confounding between the `3,552`-gene Day-0 total and the `3,227`-gene unmasked Day-3/Day-5 development set, Table 2B reports both scopes explicitly:

| Scope & Time Point (`Verified`) | Total Reads | Total `UNK` Reads (`%` of Total) | `SQANTI3` `Artifact` `UNK` Reads (`%` Total / **`%` of `UNK`**) | Sub-`5%` `Isoform` `UNK` Reads (`%` Total / `%` of `UNK`) | Mean Per-Gene `UNK` Share (`Artifact` + `Isoform`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **All `3,552` Usable — Day 0** | `3,502,814` | `422,662` (`12.07%`) | `352,456` (`10.06%` / **`83.39%`**) | `70,206` (`2.00%` / `16.61%`) | `13.68%` (`11.53%` + `2.15%`) |
| **Matched `3,227` Dev — Day 0** | `3,212,660` | `391,806` (`12.20%`) | `325,928` (`10.15%` / **`83.19%`**) | `65,878` (`2.05%` / `16.81%`) | `13.73%` (`11.54%` + `2.18%`) |
| **Matched `3,227` Dev — Day 3** | `3,126,083` | `451,044` (`14.43%`) | `348,931` (`11.16%` / **`77.36%`**) | `102,113` (`3.27%` / `22.64%`) | `15.39%` (`12.05%` + `3.35%`) |
| **Matched `3,227` Dev — Day 5** | `1,561,639` | `251,238` (`16.09%`) | `194,313` (`12.44%` / **`77.34%`**) | `56,925` (`3.65%` / `22.66%`) | `16.96%` (`13.09%` + `3.87%`) |

  `H-M07-3` is **supported**: `SQANTI3` `Artifact` transcripts (`[R13-2]`) account for **`83.39%`** of Day-0 `UNK` reads (`83.19%` on dev) and remain dominant (`77.36%` Day 3, `77.34%` Day 5), while the `+3.89` percentage-point Day-0 $\to$ Day-5 `UNK` expansion on the matched `3,227` development genes reflects **both** rising `Artifact` capture (`10.15% -> 12.44%`, `+2.30 pp`) and a **`1.78×` relative expansion** in emerging sub-`5%` `Isoform` transcripts (`2.05% -> 3.65%`, `+1.59 pp`).

---

## 3. `200`-Gene `M06` Site/Rank/Bridging Feasibility and Real-GFF Case Studies (`M07-C1`, `M07-C3`)

Live execution of `scripts/m7_cohort_audit.py m6-audit --asrk-npz data/m6/obs/main_seed0/asrk/stage2.likelihoods.npz` produces [m7-m6-site-feasibility.tsv](m7-m6-site-feasibility.tsv) (`Safeguard S4`, `Verified`):

- **`200`-Gene Panel Summary**: `164` `development` + `36` `confirmation` genes; **`50` `site_level` (`25.0%`)** and **`150` `isoform_level` (`75.0%`)**; `9` multi-site ($M_g \ge 2$) genes; `8` genes with positive simulated bridging reads totaling **`16,081` bridging reads** out of `597,777` simulated reads (`2.69%`); and **`3` complete `2×2` genes** ($\text{design\_rank} = 4$):
  1. ***HNRNPD* (`ENSG00000138668.19`, `chr4`, `-` strand, `development`)**: `2` `cassette_exon` sites (`57 nt` and `147 nt`), `intervening_exonic_nt = 563 nt`, `PERM_HNRNPD = (3, 1, 0, 2)` over `TCONS_00088023..26`, `3,358 / 3,358` informative bridging reads, random-weight `B2` `0 <-> 1` swap discrepancy = **`0.00e+00`** (`< 1e-15`, `M07-C3`).
  2. ***ACTN4* (`ENSG00000130402.12`, `chr19`, `+` strand, `development`)**: `2` `mutually_exclusive_exons` sites, `intervening_exonic_nt = 1,518 nt`, `PERM_ACTN4 = (3, 2, 1, 0)` over `TCONS_00056962..65`, `2,108 / 2,108` informative bridging reads, random-weight `B2` `0 <-> 1` swap discrepancy = **`0.00e+00`** (`< 1e-15`, `M07-C3`).
  3. **`ENSG00000096746.17` (`chr10`, `+` strand, `confirmation` via `M02` `reporting`)**: `2` `alt_5ss` sites, `intervening_exonic_nt = 274 nt`, `perm = (1, 2, 3, 0)`, `2,998` bridging reads (untouched for Day-3/Day-5 expression until `M10`).
- **Implication for `M08` `Layer B` Design (`Inferred`)**: Because only `2` development genes in `m6-gene-set.tsv` (*HNRNPD* and *ACTN4*) are complete `2×2` lattices while `150/200` require Level-2 whole-isoform representation, `M07`'s hybrid two-level tokenizer is essential for full-panel `Layer B` coverage, and `M08`'s `Testbed A` synthetic `2×2` truncation benchmark (`Step 3A`) is well-motivated to systematically sweep intervening distance $\Delta_{12}$ and coupling $J$.

---

## 4. 5-Fold Chromosome-Grouped Cross-Validation Across `B0–B2`: **Gate G1** and `Tier 0b` Ablation (`RQ2`, `RQ3`, `M07-C4`)

`scripts/m7_baselines.py --config configs/m7_baselines.toml` (`seed = 20261118`, `n_bootstrap = 2,000`, `119.84 s`, `1.61 GiB` peak RSS) partitioned the `3,227` development genes across `5` balanced whole-chromosome folds (`630, 644, 648, 644, 661` eval genes; zero chromosome overlap across folds; inner early-stopping validation chromosome per fold; *HNRNPD* and *ACTN4* excluded from all training/validation pools in Fold 1; common training-fold $\hat{\phi}_{\text{DM}} = 203.24$).

### 4.1 Out-of-Fold Performance Ladder (`3,227` Development Genes, `4,687,722` Target Reads; `Verified`, [m7-baselines-cv.tsv](m7-baselines-cv.tsv))

| Model | Day-3 LL/read (`Gap Closed`) | Day-5 LL/read (`Gap Closed`) | Combined LL/read (`Gap Closed`) | Combined DM LL/read | All-Gene MAE (`Day 3` / `Day 5` / `Comb.`) | Changing-Gene MAE (`106` / `318` / `353` genes) | Direction Acc. (`Day 3` / `Day 5` / `Comb.`) | `UNK` MAE (`Comb.`: `all` / `has_unk`) | `UNK` Calib. Slope (`Comb.`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0` (Persistence) | `-0.698175` (`0.00%`) | `-0.753049` (`0.00%`) | `-0.716455` (`0.00%`) | `-0.695581` | `0.0424` / `0.0612` / `0.0518` | `0.1329` / `0.1520` / `0.1472` | `6.09%` / `6.27%` / `6.21%` | `0.0398` / `0.0475` | `0.977` |
| `B1_uniform` (Uniform Shrunk) | `-0.696845` (`6.54%`) | `-0.749553` (`9.24%`) | `-0.714404` (`7.84%`) | `-0.694591` | `0.0411` / `0.0582` / `0.0496` | `0.1267` / `0.1451` / `0.1405` | `80.79%` / `84.56%` / `83.29%` | `0.0386` / `0.0460` | `1.007` |
| `B1` (Feature-Prior Shrunk) | `-0.697509` (`3.27%`) | `-0.751733` (`3.48%`) | `-0.715573` (`3.37%`) | `-0.695106` | `0.0415` / `0.0600` / `0.0507` | `0.1296` / `0.1495` / `0.1446` | `72.95%` / `70.71%` / `71.46%` | `0.0397` / `0.0474` | `0.976` |
| `B1_UNK` (`+` Day-0 `UNK` Context) | `-0.693981` (`20.62%`) | `-0.743158` (`26.14%`) | `-0.710363` (`23.28%`) | `-0.692939` | `0.0388` / `0.0526` / `0.0457` | `0.1170` / `0.1273` / `0.1247` | `82.27%` / `87.37%` / `85.65%` | `0.0347` / `0.0413` | `0.995` |
| `B2_tier0a` (`+` `Tier 0a` Isoform) | `-0.693275` (`24.09%`) | `-0.740291` (`33.71%`) | `-0.708938` (`28.73%`) | `-0.692206` | `0.0384` / `0.0501` / `0.0442` | `0.1107` / `0.1112` / `0.1111` | `85.69%` / **`91.02%`** / **`89.22%`** | **`0.0343`** / **`0.0409`** | **`0.999`** |
| **`B2` (`SeqDirectSpline`: `0a+0b`)** | `-0.693604` (`22.48%`) | `-0.740900` (`32.10%`) | `-0.709360` (`27.12%`) | `-0.692311` | `0.0384` / `0.0505` / `0.0445` | **`0.1078`** / **`0.1105`** / **`0.1098`** | **`86.52%`** / `90.41%` / `89.10%` | `0.0343` / `0.0409` | `0.995` |

*(Ceiling LL/read: `-0.677839` Day 3, `-0.715205` Day 5, `-0.690287` Combined; `boundary_estimate_rate == 0.00%` across all `6` models and all `3` horizons. `B0` has `6.21%` rather than `0.00%` direction accuracy solely because `boundary_pseudocount = 0.5` lifts zero-count Day-0 tokens slightly above `0.0` to prevent $-\infty$ multinomial log-likelihoods.)*

### 4.2 Paired `2,000`-Draw Gene-Bootstrap Comparisons (`Verified`, `gate_g1_summary.json`)

| Comparison (`Candidate - Reference`) | Horizon | $\Delta\text{LL/read}$ (`nats`) & 95% CI | $\Delta\text{DM-LL/read}$ & 95% CI | $\Delta\text{Gap Closed}$ & 95% CI | $\Delta\text{MAE}_{\text{all}}$ & 95% CI | `CI > 0`? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B2 vs B1` (`Gate G1`)** | **Day 3** | **`+0.003905` `[+0.002874, +0.004969]`** | **`+0.001381` `[+0.001175, +0.001610]`** | **`+19.20%` `[+15.15%, +23.07%]`** | **`-0.00302` `[-0.00368, -0.00237]`** | **`PASS`** |
| **`B2 vs B1` (`Gate G1`)** | **Day 5** | **`+0.010833` `[+0.008839, +0.012838]`** | **`+0.005625` `[+0.004885, +0.006432]`** | **`+28.63%` `[+24.88%, +32.09%]`** | **`-0.00956` `[-0.01065, -0.00850]`** | **`PASS`** |
| **`B2 vs B1` (`Gate G1`)** | **Combined** | **`+0.006213` `[+0.004972, +0.007452]`** | **`+0.002795` `[+0.002420, +0.003208]`** | **`+23.74%` `[+20.22%, +27.18%]`** | **`-0.00629` `[-0.00708, -0.00553]`** | **`PASS`** |
| `B1_uniform vs B0` (Uniform shrinkage) | Combined | `+0.002052` `[+0.001651, +0.002502]` | `+0.000990` `[+0.000853, +0.001146]` | `+7.84%` `[+6.49%, +9.41%]` | `-0.00220` `[-0.00251, -0.00189]` | `Yes` |
| `B1 vs B1_uniform` (Static Day-0 prior) | Combined | `-0.001169` `[-0.001489, -0.000883]` | `-0.000515` `[-0.000617, -0.000416]` | `-4.47%` `[-5.61%, -3.45%]` | `+0.00112` `[+0.00085, +0.00138]` | `No` |
| `B1_UNK vs B1` (`+` Day-0 `UNK` context) | Combined | `+0.005210` `[+0.004222, +0.006271]` | `+0.002167` `[+0.001886, +0.002476]` | `+19.91%` `[+17.07%, +22.58%]` | `-0.00506` `[-0.00562, -0.00450]` | `Yes` |
| `B2_tier0a vs B1_UNK` (`+` `Tier 0a` iso.) | Day 5 | `+0.002866` `[+0.001839, +0.003908]` | `+0.001576` `[+0.001260, +0.001929]` | `+7.57%` `[+4.98%, +10.06%]` | `-0.00251` `[-0.00316, -0.00184]` | `Yes` |
| `B2_tier0a vs B1_UNK` (`+` `Tier 0a` iso.) | Combined | `+0.001426` `[+0.000692, +0.002156]` | `+0.000733` `[+0.000571, +0.000910]` | `+5.45%` `[+2.71%, +8.11%]` | `-0.00145` `[-0.00191, -0.00099]` | `Yes` |
| **`B2 vs B2_tier0a` (`+` `Tier 0b` seq.)** | **Combined** | **`-0.000422` `[-0.000951, +0.000071]`** | **`-0.000105` `[-0.000221, +0.000003]`** | **`-1.61%` `[-3.58%, +0.28%]`** | **`+0.00021` `[-0.00011, +0.00053]`** | **`No` (`Null`)** |

### 4.3 Scientific Interpretation, Confounder Separation, and `H-M07-2` Honest Evaluation (`R10 §2–3`)

1. **`Gate G1` (`H-M07-1`) Passes Across All Horizons and Both Tokenization Levels (`Supported`)**:
   - `B2` (`SeqDirectSpline`) decisively beats `B1` (`Shrunk Persistence`) out-of-fold on Day 3 (`+19.20%` Gap Closed), Day 5 (`+28.63%` Gap Closed, closing `32.10%` of the Day-5 KL ceiling gap), and Combined (`+23.74%` Gap Closed, `+0.006213 nats/read`, 95% CI `[+0.004972, +0.007452]`), and also beats `B1_uniform` (`7.84%` Gap Closed) by `+19.27%` Gap Closed.
   - Stratified evaluation ([m07-t04-diagnostics.json](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-diagnostics.json)) confirms `Gate G1` passes independently on **`site_level` dev genes** (`n=713`: $\Delta\text{LL/read} = +0.005118$ `[+0.002090, +0.007949]`, Changing MAE `0.1509 -> 0.1147`) and **`isoform_level` dev genes** (`n=2,514`: $\Delta\text{LL/read} = +0.006434$ `[+0.005043, +0.007890]`, Changing MAE `0.1426 -> 0.1083`).
   - On held-out case-study genes excluded from encoder training (`is_encoder_train_excluded = True`), Day-5 token MAE drops monotonically on ***HNRNPD*** (`B0 = 0.0718 -> B1 = 0.0714 -> B1_UNK = 0.0596 -> B2_tier0a = 0.0376 -> B2 = 0.0371`, a `1.93×` error reduction) and on ***ACTN4*** (`B0 = 0.0422 -> B1 = 0.0421 -> B1_UNK = 0.0380 -> B2_tier0a = 0.0256 / B2 = 0.0324`).

2. **Separating `UNK`/Depth Drift from Genuine Within-Gene Isoform Regulation (`Confounder Audit`)**:
   - Stepping from `B1` to `B1_UNK` (`+19.91%` Combined Gap Closed; `unk_mae_all` `0.0397 -> 0.0347`) captures the gene-level Day-0 $\to$ Day-5 `UNK`/depth shift documented in Table 2B (`Day-5` read depth is `48.6%` of `Day-0` on dev genes).
   - Stepping from `B1_UNK` to `B2_tier0a` (`+5.45%` Combined Gap Closed `[+2.71%, +8.11%]`; `+7.57%` on Day 5 `[+4.98%, +10.06%]`) leaves `unk_mae_all` nearly unchanged (`0.03465 -> 0.03427`) while **slashing Changing-Gene MAE from `0.1247` to `0.1111`** (`Day 5`: `0.1273 -> 0.1112`) and boosting Day-5 direction accuracy from `87.37%` to `91.02%`. Thus, within-gene centered structural/NMD/UTR/coding features predict genuine within-gene isoform switching beyond library-depth or `UNK` drift.
   - Comparing `B1` (`3.37%` Gap Closed, $\hat{\kappa}_0 \in [12.03, 12.44]$) against `B1_uniform` (`7.84%` Gap Closed, $\hat{\kappa}_0 \in [12.09, 12.38]$) shows `Safeguard S3` prevented $\hat{\kappa}_0 \to 0$ collapse on every fold, while shrinking toward `B1`'s static Day-0 feature prior $p^0_g(\theta_0)$ pulls shares toward Day-0 canonical dominance whereas differentiation increases isoform entropy toward `1/C_g`.

3. **Honest Evaluation of `H-M07-2` (`Tier 0b` Raw-FASTA Incremental Gain Over `Tier 0a`) — `Null / Slightly Negative on All-Gene LL/read`**:
   - Per our pre-registered falsification criterion ([milestone-plan.md](../docs/m07-tokenizer-and-baselines/milestone-plan.md) §3.3 #2), **`H-M07-2` is falsified on aggregate all-gene log-likelihood**: `B2 - B2_tier0a` Combined $\Delta\text{LL/read} = -0.000422$ (`95% CI [-0.000951, +0.000071]`, spanning zero with a `-1.61%` Gap Closed point delta), even though `B2` achieves the **lowest Changing-Gene MAE** across all horizons (`0.1078` Day 3, `0.1105` Day 5, `0.1098` Combined vs. `0.1111` for `B2_tier0a`) and highest Day-3 direction accuracy (`86.52%` vs. `85.69%`).
   - **Root Mechanism (`Verified` via [m07-t04-diagnostics.json](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-diagnostics.json) & `fold_summaries`)**: Both `B2_tier0a` (`15 -> 24 -> 2`) and `B2` (`31 -> 24 -> 2`) use a 2-layer `Tanh` MLP `iso_head` trained under `AdamW` (`weight_decay = 1e-3`), while `B2` additionally activates its `1,842`-parameter site pathway (`MotifScannerEncoder` `1,000` params + 2-layer `site_readout` `842` params, `weight_decay = 1e-3`) whenever `len(active_site_indices) > 0` (`713/713` `site_level` dev genes plus `524/2,514` `isoform_level` dev genes with partial active binary sites). On `isoform_level` genes (`n=2,514`), `B2` and `B2_tier0a` are statistically indistinguishable (`\Delta\text{LL/read} = -0.000021`, `95% CI [-0.000504, +0.000442]`; Day-5 Gap `33.67%` vs. `33.32%`). The `-0.000422` aggregate difference originates on `site_level` genes (`n=713`: $\Delta\text{LL/read} = -0.002407$, whereas `site_level` Changing-Gene MAE improves `0.1161 -> 0.1147`), where adding the `1,842`-parameter site MLP (`weight_decay = 1e-3` across `~570` `site_level` genes / `~65` changing `site_level` genes per fold) triggers earlier inner-validation stopping at epochs `7–53` (vs. `9–248` for `B2_tier0a`) and adds out-of-chromosome variance on stable genes. Both `B2_tier0a` and `B2` are preserved without post-hoc feature selection, directly motivating stronger low-rank/$L_2$ regularization on `MotifScannerEncoder` site projections in `M08`.

---

## 5. `R12` Scientific Claim Ledger, Seven-Step Equation Checks, and `R13` Citations (`RQ4`, `M07-C3`, `M07-C5`)

### 5.1 `R12 §1` Claim Progression Ledger & `R12 §2` Seven-Check Summary ([r12-equation-checks.json](../docs/m07-tokenizer-and-baselines/evidence/r12-equation-checks.json))

| Claim ID | Concise Statement | Final `R12` Status | Live Symbolic, Numerical, Experimental, & Falsification Evidence (`Verified`) |
| :--- | :--- | :--- | :--- |
| **`C-M07-1`** | Centered `2×2` log-linear parameterization $s_{b_1 b_2} = \tilde{h}_1 \tilde{b}_1 + \tilde{h}_2 \tilde{b}_2 + J \tilde{b}_1 \tilde{b}_2$ and dyadic adapter $z = \tilde{L}\tilde{\phi}$ satisfy $\tilde{L}\tilde{L}^{-1} = I_3$, exact symmetric log-odds identities, and `PERM_HNRNPD = (3,1,0,2)` (`563 nt`) / `PERM_ACTN4 = (3,2,1,0)` (`1,518 nt`) on `GSE245324` GFF. | **`checked` & `supported`** | All 7 `R12 §2` checks passed in [verify_r12_equations.py](../docs/m07-tokenizer-and-baselines/scratch/verify_r12_equations.py): `SymPy` residuals `0`; $\|\tilde{L}\tilde{L}^{-1}-I_3\|_\infty = 0.0$; `2,000`-point `[-10,10]^3` roundtrip `2.66e-15` & log-odds `3.33e-15`; falsification proved uncentered $\{0,1\}$ coding contaminates site-2 main effect by $+\gamma \ne 0$ under site-1 swap; real GFF verified in `test_tokenizer.py` (`43/43`) and `m6_site_feasibility.json`. |
| **`C-M07-2`** | Under $0 \leftrightarrow 1$ site label swap, `MotifScannerEncoder` satisfies $\Delta\mathbf{e}' = -\Delta\mathbf{e}$, $\bar{\mathbf{e}}' = +\bar{\mathbf{e}}$, structurally antisymmetrized `SeqDirectSpline` (`B2`, `Safeguard S2`) preserves $\hat{\pi}_g(t)$ to `< 1e-15`, and $\mathcal{P}_g$ guarantees full column rank $1 + M_{\text{act}} + |\mathcal{P}_g| \le K_g$. | **`checked` & `supported`** | All 7 `R12 §2` checks passed: `SymPy` swap residual `0`; `float64` random & trained `B2` swap discrepancy `0.00e+00` (`< 1e-15`) across synthetic, *HNRNPD*, and *ACTN4* (`test_forecast_features.py` `56/56`, `test_forecast_baselines.py` `27/27`); falsification proved naive un-antisymmetrized MLP leaks $-2\tilde{b}(w_m\bar{e}+\text{bias}) \ne 0$ and unmasked $K_g=3$ `(00,10,01)` `3×4` design is rank-deficient (`rank 3 < 4`). |
| **`C-M07-3`** | `Layer A` DM log-likelihood $\ell_{\text{DM}}(\mathbf{n}\mid\boldsymbol{\pi},\phi_{\text{DM}})$ and forecast-loss shrunk anchor $\pi^{\text{B1}}_{g,c} = \frac{n_{g,c}(0)+\kappa_0 p^0_{g,c}}{N_g(0)+\kappa_0}$ (`Safeguard S3`) satisfy exact $N=1$, $\phi_{\text{DM}}\to\infty$, $N_g(0)/\kappa_0\to\infty$, and $N_g(0)=0$ limits without Day-0 self-likelihood collapse. | **`checked` & `supported`** | All 7 `R12 §2` checks passed: `SymPy` single-read & shrinkage limits exact `0`; `float64` $N=1$ error `0.0`, $\phi=10^8$ multinomial per-read error `6.53e-9`, `200`-node Gauss–Legendre Beta-binomial integral error `1.15e-14`; falsification proved in-sample Day-0 LL has $\partial\ell_0/\partial\kappa < 0$ everywhere ($\hat{\kappa}_0 \to 0$), whereas `Safeguard S3` yields $\hat{\kappa}_0 \in [12.03, 12.44]$ across all 5 real folds. |
| **`C-M07-4`** | Across 5-fold chromosome-grouped CV on the `3,227`-gene `D037` development split, `B2` beats `B1` out-of-fold with 95% paired gene-bootstrap CI excluding zero (**Gate G1**), `Artifact` transcripts dominate Day-0 `UNK` (`83.39%`), while incremental `Tier 0b` gain over `B2_tier0a` (`H-M07-2`) is null on aggregate LL/read (`-0.000422`, CI spanning `0`) despite lowering Changing-Gene MAE (`0.1098` vs. `0.1111`). | **`supported` (`Gate G1` & `H-M07-3`) / `refuted` on aggregate LL (`H-M07-2`)** | Verified live via `scripts/m7_cohort_audit.py` and `scripts/m7_baselines.py` (`gate_g1_summary.json`, [m07-t04-diagnostics.json](../docs/m07-tokenizer-and-baselines/evidence/m07-t04-diagnostics.json)); audited independently by two isolated parallel `Team Manager` (`advisory-checker`) checkers (`chk-m07-a`, `chk-m07-b`, §5.3). |

### 5.2 `R13 §1` Verified External Citations ([r13-citations.md](../docs/m07-tokenizer-and-baselines/evidence/r13-citations.md))

1. **`[R13-1]` Ulićević et al. (2024)**, *"Uncovering the dynamics and consequences of RNA isoform changes during neuronal differentiation"*, *Molecular Systems Biology* **20**, 767–798 (`DOI: 10.1038/s44320-024-00039-4`, `PMID: 38755290`, `PMCID: PMC11219738`; full-text XML body inspected live via Europe PMC REST API; Results `Fig. 1A` & `Fig. 3A`: *"cells differentiate into neuron-like cells of mostly bipolar morphology within 5 days"*) — **`Verified`**, grounding `GSE245324` Day-0/3/5 human `NGN3m` iPSC neuronal differentiation dynamics.
2. **`[R13-2]` Pardo-Palacios et al. (2024)**, *"SQANTI3: curation of long-read transcriptomes for accurate identification of known and novel isoforms"*, *Nature Methods* **21**, 793–797 (`DOI: 10.1038/s41592-024-02229-2`, `PMID: 38509328`, `PMCID: PMC11093726`; full-text XML body inspected live via Europe PMC REST API; Main text `Fig. 1b–c`: *"The second module in the SQANTI3 workflow is artifact filtering based on QC descriptors"*) — **`Verified`**, grounding `Tier 0a` structural categories (`FSM`/`ISM`/`NIC`/`NNC`, CAGE, polyA) and `Artifact` vs. `Isoform` `UNK` decomposition.
3. **Background Splicing-Motif Context (`R13 §3` Boundary Disclosure)**: Bibliographic records for Weyn-Vanhentenryck et al. (2014, *Cell Reports* **6**, 1139–1152, `DOI: 10.1016/j.celrep.2014.02.005`) and Yeo & Burge (2004, *J. Comput. Biol.* **11**, 377–394, `DOI: 10.1089/1066527041410418`) were verified via Europe PMC search (`r13-raw-retrieval.json`), while full-text XML body text was unavailable via open REST XML (`Unverified` body text; cited solely as domain motivation for standard `RBFOX`/`PTBP`/`NOVA` and splice-consensus features, never as proof of a mathematical claim). Zero novelty claims are made (`R13 §2`).

### 5.3 Parallel Two-Checker `R12 §3` Independent Synthesis (`Verified Isolated`: `pair_id = r12-m07`)

Per `R12 §3`, two concurrent, strictly isolated `Team Manager` (`advisory-checker`, `gemini-4-carbon-high`) instances—`chk-m07-a` ([consultation-m07-checker-a-report.md](../docs/m07-tokenizer-and-baselines/r12-check/chk-m07-a/consultation-m07-checker-a-report.md)) and `chk-m07-b` ([consultation-m07-checker-b-report.md](../docs/m07-tokenizer-and-baselines/r12-check/chk-m07-b/consultation-m07-checker-b-report.md)), verified isolated via `dispatch_ctl.py verify-isolation --pair-id r12-m07` (`verified_isolated: true`) and synthesized in [consultation-m07-report.md](../docs/m07-tokenizer-and-baselines/consultation-m07-report.md)—independently audited `C-M07-1..C-M07-4`:

- **Mathematical, Code, Hygiene, & Numerical Agreement (`0` Discrepancies)**: Both checkers independently executed custom `SymPy`, `NumPy`/`SciPy` (`1D`/`2D` Gauss–Legendre quadratures, `scipy.stats.dirichlet_multinomial`), `PyTorch` autograd (`grad(aux_day0_ce, raw_kappa) is None`), `3,094`-junction real `GRCh38` `+`/`-` strand `GT/GC` (`100.0%`) & `AG` (`99.75%/99.86%`) dinucleotide checks, `3,552`-gene rank checks (`0` violations), and standalone OOF/bootstrap recomputations (`<= 8.49e-15` metric diff; `10,000`-draw & `5,000`-draw alternate-seed CIs `[+0.005010, +0.007481]` & `[+0.004997, +0.007458]`), confirming **`C-M07-1..C-M07-3` `checked & supported`**, **`Gate G1` & `H-M07-3` `supported`**, and **`H-M07-2` null on aggregate LL/read** with **zero code, math, hygiene, or numerical defects**.
- **Prose Reconciliation Applied (`D1–D4`, `Verified` Against Primary Code)**: Both checkers independently flagged three draft-report prose descriptions (`D1`: `DAY0_GENE_CONTEXT_NAMES` formula in §1; `D2`: `zero multiway_internal` vs. `zero non-binary/terminal` wording in §1; `D3`: 2-layer `Tanh` `iso_head` & `weight_decay = 1e-3` `1,842`-parameter site pathway wording in §4.3 & §6) plus minor table-header (`D4a`) and `r13-citations.md` author-initials (`D4b`) polish; all items were verified directly against `features.py:85-90,1234-1242`, `tokenizer.py:807-813`, `baselines.py:837-845,924`, and `r13-raw-retrieval.json:8` and resolved in this final report.

---

## 6. Limitations, Scope Boundaries, and Forward Handoff to `M08`

1. **Instantaneous Direct Readout vs. Path-Constrained Continuous Dynamics (`D034`, `D035`)**: `SeqDirectSpline` (`B2`) predicts Day-3 and Day-5 logit shifts directly without a shared low-dimensional cell-state trajectory $\mathbf{c}(t)$ or contractive finite-$\kappa$ relaxation ODE; testing path-constrained ODE dynamics, pairwise coordination $J_{m,m'}$, and `Testbed A` `Layer B` truncation rescue is the explicit scope of `M08` (followed by 5-day `GSE245323` held-out Day-2 interpolation in `M09`).
2. **`MotifScannerEncoder` Variance on Small `site_level` Training Pools**: As quantified in §4.3, adding the `1,842`-parameter MLP site pathway (`weight_decay = 1e-3`) over `~570` `site_level` training genes/fold reduces Changing-Gene MAE (`0.1147` vs. `0.1161`) but loses `-0.002407 nats/read` on stable `site_level` genes; `M08`'s bilinear cell-state driver $\mathbf{W}\mathbf{c}(t)$ should apply stronger $L_2$ weight decay and near-zero residual initialization around `Tier 0a` (while retaining an isoform-level residual for coupled UTR/`intron_retention` variation) alongside the retrained shuffled-sequence control `A2`.
3. **Untouched Confirmation Split & Deferred `Mode B` (`D034`, `D037`)**: All `325` `D037` confirmation-split genes (`chr8, 9, 18` $\cup$ `20` `M02` `reporting` genes) remain `100%` Day-3/Day-5 `NaN`-masked on disk (`assert_confirmation_masked`) until the one-shot `M10` evaluation, and `Mode B` open-site BAM expansion remains deferred (`NotImplementedError`) per `D034`.
