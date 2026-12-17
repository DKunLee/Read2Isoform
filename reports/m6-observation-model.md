# M06 — Sequence-Level Read Simulator, `Oarfish` Observation Baseline, and `UNK` Read Pooling

- **Status**: **Complete (`Stage A` verified, `2026-11-15`)** — simulated (`main_seed0`, `alt_seed0`, `missing_seed0`) and real local-Mac (`SRR26381926`, confirmation-blind) validations executed and verified live.
- **Milestone Contract & Plan**: [README.md](../docs/m06-observation-model/README.md) (`v3.0`), [milestone-plan.md](../docs/m06-observation-model/milestone-plan.md) (`v1.1`), [interface-contract-observation.md](../docs/m06-observation-model/interface-contract-observation.md) (`v1.1`).
- **Evidence Ledger**: [m06-t02-experiments.md](../docs/m06-observation-model/evidence/m06-t02-experiments.md), [r12-equation-checks.json](../docs/m06-observation-model/evidence/r12-equation-checks.json), [r13-citations.md](../docs/m06-observation-model/evidence/r13-citations.md), [consultation-m06-report.md](../docs/m06-observation-model/consultation-m06-report.md).
- **Package Source Provenance (`benchmark.source_hash()`)**: `7e02a7f490b5e280d1701b66d5fb7ba55535aff7b651e6899edd13c60e9643ec` (`Verified` live; shifted from frozen `M05` commit `97f8c8a` hash `5077a2fc...` because `src/read2iso/readsim.py` and `src/read2iso/observation.py` were added alongside a non-functional multi-line formatting wrap in `src/read2iso/trajectories.py`; all frozen `M01–M05` solver and benchmark modules — `likelihoods.py`, `em.py`, `temporal.py`, `joint.py`, `twostage.py`, `switches.py`, `simulate.py`, `benchmark.py`, `baseline.py`, `restarts.py` — are byte-unchanged).
- **Primary Units & Hygiene Gates**: Read-generation proportions $\pi$ (`D006`, [m6-proportion-units.md](m6-proportion-units.md)); `10%` SHA-256 read-name holdout (`is_withheld`, `D008`); untouched `data/test/m5/` (`D008`, `D036`); confirmation-split genes (`chr8, 9, 18` $\cup$ `20` `M02` `reporting` genes, `36/200` genes total) excluded **before** `per_gene_em` and `run_compare` on real Day-3 run `SRR26381926` (`D037`).
- **Evidentiary Labels (`R03`, `R12`)**: `Verified` = inspected from live command/file outputs in this session; `Inferred` = logically derived from `Verified` facts; `Unverified` = outside tested scope with required check stated; equations and claims carry explicit `R12` progression (`checked` / `supported`).

---

## 1. Architecture and Observation Pipeline

```mermaid
flowchart LR
    subgraph Inputs["Inputs (Simulated & Real ONT Direct cDNA)"]
        gs["200-Gene Panel (565 Isoforms)<br/>reports/m6-gene-set.tsv"]
        sim["readsim.py Simulated Runs<br/>(main_seed0, alt_seed0, missing_seed0)"]
        srr["Real GSE245324 Run SRR26381926<br/>(7,546,623 reads; 10.83 GiB fetch)"]
    end

    subgraph Align["Transcriptome Alignment & Holdout (D008)"]
        mm2["minimap2 --eqx -N 100<br/>50,468-tx Reference BAM"]
        split["90% Training / 10% Withheld<br/>(SHA-256 read-name hash)"]
    end

    subgraph Obs["read2iso.observation v1.1 & Oarfish 0.11.0"]
        fit["Training-Only Fit<br/>CoverageModel + Day-0 N0*pi unk_weights"]
        gl["gene_likelihoods v1.1<br/>Stage 1 / Stage 2 (P2 or P1) + UNK Col"]
        oar["External Oarfish 0.11.0<br/>(stage1, --model-coverage, --model-truncation)"]
    end

    subgraph Eval["Validation & Downstream Solvers"]
        hyg["D037 Pre-Filter on Real Data<br/>(--exclude-confirmation: 164 dev genes)"]
        g18["G18 Gate & Truncation Gap<br/>(transcriptome EM tol=1e-8 vs .quant)"]
        m15["Unchanged M01-M05 Solvers<br/>(EM, Replicate Sharing, Spline, GP)"]
    end

    gs -->|"truth trajectories"| sim
    sim -->|"exact genomic spans"| m15
    sim -->|"simulated FASTQ"| mm2
    srr -->|"delete FASTQ post-align; keep BAM"| mm2
    mm2 -->|"sorted BAM"| split
    split -->|"is_withheld == False"| fit
    split -->|"training BAM"| oar
    mm2 -->|"KeptRead stream (< 8 GiB RSS)"| gl
    fit -->|"has_support + omega_gj"| gl
    gl -->|"Simulated K / K+1 CSR"| m15
    gl -->|"Simulated stage1/stage2 EM"| g18
    gl -->|"SRR26381926 outputs"| hyg
    hyg -->|"164 dev genes only"| g18
    oar -->|"num_reads"| g18
```

*(Diagram status per `R20 §3.7`: Mermaid `flowchart LR` source audited as text against all seven `R20 §3` checks; not graphically rendered in this session.)*

### Component Summary (`Verified`)

1. **Reference Catalog & `200`-Gene Panel**: Built from GENCODE v32 primary assembly genome FASTA + `GSE245324_ONT_annotation.gff.gz` (`50,468` total transcripts across all genes, SHA-256 matched to `M02`; [17-reference.txt](../docs/migration-from-legacy-harness/preserved/plans/roadmap/evidence/17-reference.txt)). [m6-gene-set.tsv](m6-gene-set.tsv) combines the `40` `M02` shortlist genes (`20` `tuning` + `20` `reporting`) with `160` seeded (`seed=6`) `M02`-eligible genes (`200` genes, `565` active `SQANTI3` `Isoform` transcripts; `69/200` genes have max/min isoform length ratio $\ge 2.0$).
2. **Sequence-Level ONT Direct-cDNA Simulator ([readsim.py](../src/read2iso/readsim.py))**: Generates $3 \text{ timepoints} \times 3 \text{ replicates}$ per gene from `M05` trajectory families at depth $\min(\text{M02 mean count}, 500)$, applying $3'$ end gaps, geometric $5'$ truncation ($\text{mean} = 3000\text{ nt}$ in [m6_reads.toml](../configs/m6_reads.toml)), $5'$ full-length fuzz, poly(A) tails, random strand orientation, and $3\% / 2\% / 3\%$ substitution/insertion/deletion errors, alongside exact span-level oracle `ReadLikelihoods`. `main_seed0` contains `621,929` reads (`mean length = 1,112 nt`, matching real `GSE245324` sample means `1,090–1,573 nt`).
3. **`Oarfish 0.11.0`-Compatible Observation Layer ([observation.py](../src/read2iso/observation.py) `v1.1`)**:
   - **Stage 1**: Applies `Oarfish 0.11.0` default alignment filters (`min_aligned_len = 50`, `min_aligned_fraction = 0.5`, `score_threshold = 0.95`, supplementary dropped, secondary retained), tail-neutral poly(A) alignment-score adjustment, and exponential score weight $p = \exp((\text{AS} - \text{AS}_{\text{best}})/3.0)$ with **no effective-length division** (`Verified` in `REF-M06-1` & `REF-M06-2`).
   - **Stage 2 (`CoverageModel`)**: Multiplies Stage-1 weights by static $100\text{-nt}$ bin logistic coverage probabilities ($1\%$ total-weight bin smoothing, growth rate $a = 2.0$, clamped to $[10^{-8}, 0.99999]$) fit **strictly on non-withheld training reads** (`is_withheld == False`, `D008`). `CoverageModel.has_support(t)` explicitly distinguishes trained transcripts (`any(bin_probs[t] > 0)`) from untrained transcripts (`IndexError` out of bounds).
   - **Out-of-Vocabulary Same-Gene `UNK` Pooling (`include_unk=True`, `D034`)**: Appends column $K_g$ (`UNK`) pooling same-gene transcripts outside active vocabulary $\Omega_g$, $\mathcal{U}_g = \{j : \text{gene}(j) = g \land j \notin \Omega_g\}$, via count-scaled smoothed Day-0 weights (`Director Safeguard 1`, `num_reads = N_0 * fit.pi`):
     $$\omega_{g,j} = \frac{w_j + \alpha_{\text{unk}} / |\mathcal{U}_g|}{W_g + \alpha_{\text{unk}}}, \qquad a_{r,\text{UNK}} = \sum_{j \in T_{r,g} \cap \mathcal{U}_g} \omega_{g,j}\,e_{r,j}.$$
   - **Protocol Mode P1 Whole-Read Stage-1 Fallback (`stage1_fallback=True`, `D034`)**: Under cross-replicate coverage transfer, whenever any Stage-1-aligned candidate $\tau \in T_{r,g}$ lacks training coverage support (`not coverage.has_support(tau)` or $e^{(2)}_{r,\tau} \le 0$), replaces **all** entries of row $(r, g)$ with Stage-1 weights $e^{(1)}_{r,t}$, preserving exact Stage-1 row sets (`zero_coverage == 0`) and within-row likelihood scaling.

---

## 2. `G18` Validation (`Oarfish 0.11.0` Equivalence) and `--model-truncation` Gap (`M06-C1`, `M06-C4`)

Per `D030`, `G18` compares within-gene `Isoform` proportions from transcriptome-wide EM (`tol = 1e-8`) on our training-read `a_srk` against `Oarfish 0.11.0` `.quant` (`num_reads`, already in read-generation units $\pi$) across `(sample, gene)` pairs with $\ge 50$ `Oarfish` reads (`median |Δ| ≤ 0.02`, `Pearson r ≥ 0.95`). Per `CEO alignment A2` (`2026-11-14`), ungated `oarfish --model-truncation` comparisons are recorded alongside Stage 1 and gated Stage 2 (`--model-coverage`).

| Dataset & Scope (`Verified`) | Comparison | Pairs / Entries | `median \|Δ\|` | `p95 \|Δ\|` | `max \|Δ\|` | `Pearson r` | Gate / Role |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Simulated `main_seed0`** (`200` genes × `9` samples) | `ours stage1` vs. `Oarfish stage1` | `1,800` / `5,085` | `6.90e-10` | `3.37e-09` | `0.0170` | `0.9999971` | Ungated diagnostic |
| **Simulated `main_seed0`** | **`ours stage2` vs. `Oarfish stage2`** | `1,800` / `5,085` | **`7.38e-10`** | **`4.16e-08`** | `0.0127` | **`0.9999975`** | **`G18 PASS`** (`≤ 0.02`, `≥ 0.95`) |
| **Simulated `main_seed0`** | `ours stage2` vs. `Oarfish truncation` | `1,800` / `5,085` | `0.0099` | `0.1952` | `0.7078` | `0.9594` | Ungated (`A2`) |
| **Simulated `main_seed0`** | `ours stage2` vs. `truth.npz` | `1,800` / `5,085` | `0.0216` | `0.1977` | `0.6810` | `0.9560` | Static coverage baseline |
| **Simulated `main_seed0`** | `Oarfish stage2` vs. `truth.npz` | `1,800` / `5,085` | `0.0216` | `0.1977` | `0.6810` | `0.9560` | Identical error to ours |
| **Simulated `main_seed0`** | `Oarfish truncation` vs. `truth.npz` | `1,800` / `5,085` | `0.0161` | **`0.0644`** | `0.2312` | **`0.9931`** | Motivates `M08 Step 3A` |
| **Real `SRR26381926`** (`--exclude-confirmation`, `164` dev genes) | `ours stage1` vs. `Oarfish stage1` | `164` / `462` | `1.83e-10` | `9.14e-10` | `9.73e-07` | `0.99999999999998` | Ungated diagnostic |
| **Real `SRR26381926`** (`--exclude-confirmation`, `164` dev genes) | **`ours stage2` vs. `Oarfish stage2`** | `164` / `462` | **`1.97e-10`** | **`1.98e-09`** | `5.29e-05` | **`0.99999999996`** | **`G18 PASS`** (`≤ 0.02`, `≥ 0.95`) |
| **Real `SRR26381926`** (`--exclude-confirmation`, `164` dev genes) | `ours stage2` vs. `Oarfish truncation` | `164` / `462` | `0.0063` | `0.1772` | `0.7229` | `0.9772` | Ungated (`A2`) |
| **Real `SRR26381926`** (`--exclude-confirmation`, `164` dev genes) | Per-gene EM (`K`-col) vs. `Oarfish stage2` | `164` / `462` | `8.99e-09` | `0.0086` | `0.9379` | `0.9850` | Ungated (`Artifact`/cross-gene competition) |

- **Source Artifacts (`Verified`)**: [main_seed0_compare.json](../docs/m06-observation-model/evidence/main_seed0_compare.json) and [srr26381926_compare.json](../docs/m06-observation-model/evidence/srr26381926_compare.json).
- **Scientific Interpretation (`Verified` + `Inferred`)**:
  1. `observation.py` reproduces `Oarfish 0.11.0` Stage-1 and Stage-2 conditional likelihoods to `~1e-10` median difference on **both** simulated reads and `7.55M` real ONT direct-cDNA reads (`SRR26381926`), refuting the competing explanation that real supplementary/chimeric alignments or poly(A) soft-clipping cause filter/binning divergence (`H-M06-1` supported).
  2. Both our Stage-2 EM and `Oarfish` Stage-2 `.quant` incur the exact same error against simulated truth (`p95 |Δ| = 0.1977`, `r = 0.9560`), whereas `Oarfish --model-truncation` (which jointly learns $5'$/$3'$ truncation laws inside EM) cuts `p95 |Δ|` **`3.07×`** (`0.1977 -> 0.0644`, `r = 0.9931`) and shifts real `SRR26381926` estimates by `0.1772` at `p95`. This directly motivates `M08 Step 3A` (`TruncationModel` analytical start/end span likelihoods).

---

## 3. Observation Ambiguity vs. Sequence-Blind Smoothers and Read-Profile Misspecification (`M06-C3`)

We ran `scripts/m6_sensitivity.py` live on `main_seed0` ([main_seed0_sensitivity.json](../docs/m06-observation-model/evidence/main_seed0_sensitivity.json)) and `alt_seed0` ([alt_seed0_sensitivity.json](../docs/m06-observation-model/evidence/alt_seed0_sensitivity.json)), comparing four unchanged `M01–M05` methods (`em`, `replicate_sharing`, `spline` with `n_basis = 3`, and `gp` with `lengthscale = 0.8333` d, `λ = 5.5556`, `γ = 0.001`; `0` unconverged fits across all cells). At $T = 3$ timepoints, `spline` (`n_basis = 3`) spans $\mathbb{R}^3$ per isoform and is algebraically equivalent to `replicate_sharing` (`D031`).

| Dataset & Input (`Verified`) | Training Reads | `EM` Gene MAE | `RepShare` / `Spline` MAE | `GP` Gene MAE | `EM` Window MAE (`122` genes) | `EM` Switch P / R (vs. Oracle) | `EM` Switch P / R (vs. True $\pi$) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `main_seed0` — `oracle_all` | `559,569` | `0.0204` | `0.0203` / `0.0203` | `0.0206` | `0.0217` | `0.956` / `0.956` | `0.962` / `0.764` |
| `main_seed0` — `oracle_matched` | `537,845` | `0.0208` | `0.0207` / `0.0207` | `0.0210` | `0.0220` | `0.951` / `0.956` | `0.956` / `0.764` |
| `main_seed0` — **`stage2` (`a_srk`)** | `537,845` | **`0.0448`** | **`0.0443` / `0.0443`** | **`0.0437`** | **`0.0478`** | **`0.895` / `0.841`** | **`0.936` / `0.699`** |
| `alt_seed0` — `oracle_all` (true alt profile) | `558,240` | `0.0232` | `0.0234` / `0.0234` | `0.0242` | `0.0233` | `0.960` / `0.934` | `0.938` / `0.725` |
| `alt_seed0` — `oracle_matched` | `467,494` | `0.0279` | `0.0281` / `0.0281` | `0.0287` | `0.0276` | `0.931` / `0.896` | `0.926` / `0.707` |
| `alt_seed0` — `oracle_main_model` (wrong profile) | `558,240` | `0.0280` | `0.0285` / `0.0285` | `0.0290` | `0.0303` | `0.952` / `0.879` | `0.929` / `0.681` |
| `alt_seed0` — **`stage2` (`a_srk`)** | `467,494` | **`0.0657`** | **`0.0652` / `0.0652`** | **`0.0644`** | **`0.0661`** | **`0.900` / `0.742`** | **`0.927` / `0.607`** |

- **Key Finding (`C-M06-4`, `supported`)**:
  - Dropping the `3.9%` of `main_seed0` training reads rejected by alignment filters (`559,569 -> 537,845`) adds only `+0.0004` EM MAE (`0.0204 -> 0.0208`).
  - Replacing exact span likelihoods (`oracle_matched`) with `minimap2` + Stage-2 `a_srk` on the **exact same `537,845` reads** jumps EM MAE by **`+0.0240`** (`2.15×`, `0.0208 -> 0.0448`) and cuts oracle switch recall from `0.956` to `0.841`.
  - Across all four Part I temporal smoothers on Stage-2 inputs, mean gene MAE spans only **`0.0011`** (`0.001095` unrounded: `0.0437` GP to `0.0448` EM): observation/truncation ambiguity (`+0.02401` unrounded) exceeds sequence-blind smoother choice by **`21.9×` unrounded** (`21.8×` from 4-d.p. rounded `0.0240 / 0.0011`; `H-M06-2` supported). Under heavier truncation/error (`alt_seed0`, `83.7%` alignment retention), Stage-2 MAE rises further to `0.0657` (`0.0644` GP).

---

## 4. Out-of-Vocabulary `UNK` Read Pooling and Protocol Mode P1 Transfer (`M06-C2`, `M06-C3`)

### 4.1 Same-Gene `UNK` Read Pooling (`missing_seed0` vs. `Mode A` Vocabulary Dropout)

We evaluated `include_unk=True` (`unk_pseudocount = 1.0`, `unk_weights` set to Day-0 expected read counts `num_reads = N_0 * fit.pi` per Director Safeguard 1) in **two distinct incomplete-vocabulary regimes** ([missing_transcript_unk.json](../docs/m06-observation-model/evidence/missing_transcript_unk.json), [unk_vocab_dropout.json](../docs/m06-observation-model/evidence/unk_vocab_dropout.json)):

1. **Regime A — Reference FASTA Deletion (`missing_seed0`)**: One active isoform per `K ≥ 3` gene (`120` genes, `124,307` reads from removed isoforms, mean true share `0.3430`) is deleted from `transcripts.fa` *before* `minimap2` indexing; only pre-existing `SQANTI3` `Artifact` transcripts of gene $g$ remain in $\mathcal{U}_g$.
2. **Regime B — `Mode A` Full-Reference BAM Vocabulary Dropout (`D034`, `D037`)**: Reads align against the full `50,468`-transcript `GSE245324` BAM header (`main_seed0`), while the same `120` isoforms are excluded from active modeling $\Omega_g$ (moving into $\mathcal{U}_g$ alongside same-gene `Artifact` transcripts, exactly matching real `GSE245324` `Layer B` where `50,468` transcripts are in the BAM header while `565` filtered `Isoform` entries form $\Omega_g$).

| Metric (`120` `K ≥ 3` dropped genes, `1,080` pairs; `80` intact `K = 2` genes) | Regime A (`missing_seed0` FASTA deletion) `no UNK` | Regime A (`missing_seed0` FASTA deletion) `with UNK` | Regime B (`Mode A` full-BAM dropout) `no UNK` | Regime B (`Mode A` full-BAM dropout) **`with UNK`** |
| :--- | ---: | ---: | ---: | ---: |
| Stage-2 `leak_same_gene` rows (`200` genes) | `36,228` | **`0`** | `128,364` | **`0`** |
| Rescued `unk_only` / `artifact_only` rows | `0` (`1,851` dropped) | **`1,851` (`100%` rescued)** | `0` (`77,629` dropped) | **`77,629` (`100%` rescued)** |
| Unrenormalized active-isoform MAE (`K - 1` cols) | `0.1973` | `0.1914` | `0.1882` | **`0.0558` (`3.37×` lower)** |
| Conditional `K - 1` renormalized MAE (full baseline `0.0843`) | `0.1727` | `0.1720` | `0.1054` | **`0.0842` (restores baseline)** |
| Mean predicted `UNK` share on `120` dropped genes (true `0.3430`) | `0.0000` | `0.0148` (`r = 0.146`) | `0.0000` | **`0.3528` (`r = 0.9705`, MAE `0.0390`)** |
| Mean predicted `UNK` share on `80` intact `K = 2` genes (true `0.0`) | `0.0000` | **`1.23e-5`** | `0.0000` | **`1.23e-5`** |

- **Scientific Findings & Boundary Scope (`H-M06-3` supported with explicit Regime A vs. B scope)**:
  - Across `main_seed0` (`34,586 -> 0`), `missing_seed0` (`36,228 -> 0`), and `Mode A` (`128,364 -> 0`), `include_unk=True` eliminates **`100%` of unmodeled same-gene read leaks** while keeping false `UNK` absorption on intact `K = 2` genes negligible (`1.23e-5`, refuting the competing explanation of shared-$3'$ `UNK` over-absorption).
  - In **Regime B (`Mode A` vocabulary dropout)**, where out-of-vocabulary transcripts remain present in the reference BAM (`Artifact` and sub-threshold `Isoform` transcripts in `GSE245324`), `UNK` pooling tracks missing isoform mass at **`Pearson r = 0.9705`**, slashes unrenormalized active-isoform inflation **`3.37×`** (`0.1882 -> 0.0558`), and restores conditional `K - 1` MAE (`0.0842` vs. full-catalog `0.0843`).
  - In **Regime A (complete FASTA sequence absence)**, `UNK` rescues all `1,851` `Artifact`-only reads (`0.1973 -> 0.1914` unrenormalized MAE), but the `96,069` reads (`77.3%`) whose exons align *only* to remaining $\Omega_g$ transcripts cannot enter $\mathcal{U}_g$ without transcript-graph / splice-site structure — cleanly delineating why truly unannotated sequence variants require exon/site graph structure (`M07` / future `Mode B`, `D034`).

### 4.2 Protocol Mode P1 Cross-Replicate Coverage Transfer

Applying Day-0 `CoverageModel` fits to Day-3 and Day-5 `main_seed0` BAMs (`6` target samples = `1,200` gene-sample pairs; [protocol-p1-transfer.json](../docs/m06-observation-model/evidence/protocol-p1-transfer.json)):

| Cross-Replicate Coverage Regime (`Day 0 -> Day 3 & Day 5`) | `include_unk` | `P2` Dropped (`zero_coverage`) | `P1` Dropped (`zero_coverage`) | `P1` Fallback Rows | Affected Pairs | `P2` Affected MAE | `P1` Affected MAE | Overall `1,200`-Pair MAE (`P2` -> `P1`; Stage-1 `0.0598`) |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Single Day-0 replicate (`t0_r0`) | `False` | `11` | **`0`** | `20` | `6` | `0.0471` | **`0.0444`** | `0.05166 -> 0.05165` |
| Single Day-0 replicate (`t0_r0`) | `True` | `11` | **`0`** | `103` | `36` | `0.0411` | **`0.0409`** | `0.05166 -> 0.05165` |
| Pooled Day-0 (`3` replicates) | `False` | `0` | **`0`** | `0` | `0` | `—` | `—` | `0.05114 -> 0.05114` |
| Pooled Day-0 (`3` replicates) | `True` | `0` | **`0`** | `24` | `9` | `0.0543` | `0.0547` | `0.05114 -> 0.05114` |
| **Emerging-isoform stress (`87` isoforms with $\pi_0 < 0.05$ untrained at Day 0)** | `False` | **`12,463`** | **`0`** | **`72,929`** | `503` | `0.1377` | **`0.0581` (`2.37×` lower)** | **`0.08602 -> 0.05268`** |

- Across all `5` regimes, `row_set_conservation_exact == true` (`gl_p1.read_names == gl_s1.read_names`), `p1_zero_coverage_dropped == 0`, and `within_row_scale_consistency_max_abs_diff == 0.0` (`H-M06-4` supported). When emerging Day-3/Day-5 isoforms lack Day-0 coverage support, Protocol P1 cuts affected-pair MAE **`2.37×`** (`0.1377 -> 0.0581`) and beats both Protocol P2 (`0.0860`) and pure Stage-1 (`0.0598`) overall (`0.0527`).

---

## 5. Proportion-Unit Sensitivity (`D006`: Read-Generation $\pi$ vs. Molecule $\theta$) (`M06-C3`)

Live execution of `scripts/m6_length_units.py --sim data/m6/sim/main_seed0` (`Verified`) evaluates pairwise rank-reversal switch calls ($\delta = 0.10$, `D007`) across the `69 / 200` genes whose isoform lengths differ by $\ge 2\times$ under $\theta_k \propto \pi_k / c_k$ ([m6-proportion-units.md](m6-proportion-units.md)):

- **Noise-free trajectories (`104` switches in $\pi$ units across `69` genes)**: **`60` symmetric-difference (`XOR`) label flips** (`55 / 104` $\pi$-switches lost + `5` $\theta$-switches gained, across `31 / 69` genes) under short-read-like length-proportional capture $c \propto \ell$ ($\theta \propto \pi/\ell$), and **`65` symmetric-difference flips** (`57 / 104` lost + `8` gained, across `32 / 69` genes) under short-molecule-favoring capture $c \propto 1/\ell$ ($\theta \propto \pi \cdot \ell$).
- **Replicate-mean trajectories (`81` switches in $\pi$ units)**: **`45` symmetric-difference flips** (`34 / 81` lost + `11` gained, across `30 / 69` genes) under $c \propto \ell$, and **`54` symmetric-difference flips** (`42 / 81` lost + `12` gained, across `33 / 69` genes) under $c \propto 1/\ell$.
- Under length-neutral one-read-per-molecule capture ($c = \text{const} \implies \theta = \pi$, the `D006` primary convention for ONT direct cDNA and `Oarfish`), `0` labels change by construction. Because a time-constant capture bias shifts logits by $-\log(c_k/c_\ell)$ and moves rank-crossing times whenever $c_k \neq c_\ell$, downstream `M07–M10` reports standardize on $\pi$ as primary and treat $\theta$ transformations as explicit sensitivity analyses.

---

## 6. Local Mac Real-Sample Feasibility and Confirmation-Blind Audit (`SRR26381926`, `M06-C4`)

Per `D036` and `CEO alignment A3`, we executed the complete single-sample pipeline on the largest `GSE245324` ONT run, **`SRR26381926`** (`Day 3, replicate 3`, `7,546,623` reads, `10.83 GiB` `.fastq.gz`), on the local Mac workstation (`Apple M2`, `16 GiB` RAM, `~287 GiB` initial free disk; [srr26381926_summary.json](../docs/m06-observation-model/evidence/srr26381926_summary.json)):

| Pipeline Stage (`SRR26381926`) | Wall-Clock | `/usr/bin/time -l` Peak RSS | Disk Footprint / Hygiene Verification (`Verified`) |
| :--- | ---: | ---: | :--- |
| **1. `download` (`3` HTTP byte ranges, EBI)** | `10,989.2 s` (`3.05 h`, `1.06 MB/s`) | — | `11,628,430,996` B (`10.83 GiB`), `gzip -t` OK (`39.7 s`); auto-recovered transient range-2/3 HTTP drops |
| **2. `align` (`minimap2 2.31` + `samtools 1.24`, `8` threads, `--delete-fastq`)** | `1,564.0 s` (`26.1 min`) | `4.20 GiB` | `7,546,623 == 7,546,623` primary+unmapped BAM reads; `23.79 GiB` transient peak; **`.fastq.gz` deleted immediately**; `SRR26381926.bam` (`12.96 GiB`) retained |
| **3. `split` (`10%` SHA-256 holdout)** | `420.7 s` (`7.0 min`) | `1.18 GiB` | `6,790,976` training (`90.0%`) / `755,647` withheld (`10.0%`) |
| **4. `oarfish 0.11.0` (`stage1`, `stage2`, `truncation`, `8` threads)** | `70.8 s` (`1.2 min` total) | `553.3 MiB` | `17.7 s` (`stage1`), `19.5 s` (`stage2`), `32.2 s` (`truncation`); temporary `.train.bam` deleted post-run |
| **5. `asrk` (`--include-unk --stage1-fallback`, Safeguard 3)** | `7,661.1 s` (`127.7 min` total) | **`3.23 GiB`** (`< 8 GiB` target, `0` swaps) | `4,497,506` kept reads (`59.6%`; `4,047,648` training); **BAM stream + per-gene CSR + gzip = `11.6 min`**; Stage-2 `45,080`-tx EM = `8.5 min` (`7,853` iters); Stage-1 `45,080`-tx EM (`100k`-iter cap) = `107.6 min` |
| **6. `compare --exclude-confirmation` (Safeguard 2, `D037`)** | `< 2 s` | `< 0.3 GiB` | **`13.12 GiB` final retained dir** (`data/real/m6/SRR26381926/`, `240+ GiB` free); `36` confirmation genes excluded *prior* to `per_gene_em` |

- **Confirmation-Blind Depth Verification (`D037`, `Verified`)**:
  - Filtering `chr8, 9, 18` $\cup$ (`m2_split == "reporting"`) excludes `36 / 200` genes (`20` `reporting` + `16` additional `chr8, 9, 18` genes, including `2` `M02` `tuning` genes located on `chr8, 9, 18`), leaving **`164` development-split genes** and **`18` confirmation-blind `M02` `tuning` genes**.
  - **All `164 / 164` development-split genes** exceed $\ge 50$ reads under **both** depth metrics: (i) `Oarfish` Stage-2 training-BAM `Isoform` `num_reads` sums (`min = 70.6`, `p25 = 686.1`, `median = 994.5`, `mean = 2,610.7`, `max = 43,872.4`), and (ii) total per-gene `stage2.likelihoods.npz` kept CSR read rows `rec.n_reads` (`min = 428`, `p25 = 798.8`, `median = 1,221.5`, `mean = 2,996.9`, `max = 54,823`).
  - **All `18 / 18` confirmation-blind `tuning` genes** likewise exceed $\ge 50$ reads (`Oarfish` Stage-2 `Isoform` `num_reads`: `min = 503.0`, `median = 863.9`, `max = 9,640.0`; `stage2.likelihoods.npz` CSR rows: `min = 570`, `median = 961.5`, `max = 10,720`; with `UNK` column: `min = 570`, `median = 969.5`).
  - **Operational & Hygiene Implications for `M09`**: Because `84.2%` (`107.6 min`) of `asrk` wall-clock was spent in unregularized Stage-1 transcriptome-wide EM (only needed for `M06`'s diagnostic Stage-1 table), `M09` per-gene Stage-2 `Layer B` extraction requires only `~26 min` alignment + `~12 min` BAM streaming + `~8.5 min` Stage-2 transcriptome EM (`~47 min` compute/sample post-download at `3.23–4.20 GiB` RSS). Note two mandatory `M09` handoff guards: (a) single-sample Day-3 `SRR26381926` used `"unk_weights_source": "uniform_none"` because no Day-0 real sample is downloaded yet (`D036`), whereas `M09` multi-timepoint runs must include Day-0 samples so `"day0_mean_num_reads"` activates; and (b) `data/real/m6/SRR26381926/asrk/*.likelihoods.npz` stores all `200` `M06` gene records on disk while `compare --exclude-confirmation` enforces pre-`per_gene_em` `D037` blindness, so any `M09` script reading real `.npz` files directly must apply the identical `36`-gene `D037` exclusion prior to fitting.

---

## 7. `R12` Scientific Claim Ledger, Equation Checks, `R13` Citations, and Limitations

### 7.1 Scientific Claim Ledger (`R12 §1–§3`)

| Claim ID | Statement | Status | Primary Verification Evidence |
| :--- | :--- | :--- | :--- |
| `C-M06-1` | `Oarfish 0.11.0` uses no effective-length factor in Stage-1/Stage-2 read assignment, and `observation.py` Stage 2 satisfies `G18` on simulated `main_seed0` (`median \|Δ\| = 7.38e-10`, `r = 0.9999975`) and real `SRR26381926` dev-split genes (`median \|Δ\| = 1.97e-10`, `r = 0.99999999996`). | **`supported`** (literature + live sim & real experiments) | [r13-citations.md](../docs/m06-observation-model/evidence/r13-citations.md), [main_seed0_compare.json](../docs/m06-observation-model/evidence/main_seed0_compare.json), [srr26381926_compare.json](../docs/m06-observation-model/evidence/srr26381926_compare.json) |
| `C-M06-2` | Count-scaled smoothed `UNK` pooling ($\omega_{g,j}$, $a_{r,\text{UNK}}$) satisfies exact mixture-partition collapse at $\alpha_{\text{unk}} = 0$ (`max rel err = 4.44e-16 <= 1e-15`), `leak_same_gene == 0`, `100%` `Artifact`-only read rescue on `missing_seed0`, and `3.37×` active-MAE reduction (`r = 0.9705` `UNK` tracking, `1.23e-5` intact-gene `UNK`) under `Mode A` full-BAM dropout. | **`supported`** (`checked` symbolic/numeric + experiment) | [r12-equation-checks.json](../docs/m06-observation-model/evidence/r12-equation-checks.json) (`EQ-M06-1`), [missing_transcript_unk.json](../docs/m06-observation-model/evidence/missing_transcript_unk.json), [unk_vocab_dropout.json](../docs/m06-observation-model/evidence/unk_vocab_dropout.json), [test_observation_unk_p1.py](../test/test_observation_unk_p1.py) |
| `C-M06-3` | Protocol Mode P1 (`stage1_fallback=True` gated by `CoverageModel.has_support`) preserves `100%` of Stage-1 `read_names` (`zero_coverage == 0`) and exact within-row Stage-1 scaling (`max \|Δ\| = 0.0`), cutting emerging-isoform cross-replicate MAE `2.37×` (`0.1377 -> 0.0581`). | **`supported`** (`checked` symbolic/numeric + experiment) | [r12-equation-checks.json](../docs/m06-observation-model/evidence/r12-equation-checks.json) (`EQ-M06-2`), [protocol-p1-transfer.json](../docs/m06-observation-model/evidence/protocol-p1-transfer.json), [test_observation_unk_p1.py](../test/test_observation_unk_p1.py) |
| `C-M06-4` | On `main_seed0` and `alt_seed0`, `5'`-truncation alignment ambiguity increases EM MAE by `+0.0240` (`0.0208 -> 0.0448`, `alt_seed0` `0.0657`), exceeding the `0.0011` spread across sequence-blind temporal smoothers (`em`, `replicate_sharing`, `spline`, `gp`) by `21.9×` unrounded (`21.8×` rounded). | **`supported`** (live simulation experiments) | [main_seed0_sensitivity.json](../docs/m06-observation-model/evidence/main_seed0_sensitivity.json), [alt_seed0_sensitivity.json](../docs/m06-observation-model/evidence/alt_seed0_sensitivity.json) |
| `C-M06-5` | Time-constant capture bias $\theta_k = (\pi_k/c_k)/\sum_j(\pi_j/c_j)$ shifts pairwise log-odds by $-\log(c_k/c_\ell)$ and causes `60` (`55/104` lost + `5` gained, $c \propto \ell$) and `65` (`57/104` lost + `8` gained, $c \propto 1/\ell$) symmetric-difference switch-label flips across `69` genes with $\ge 2\times$ isoform length ratio (`D006`). | **`supported`** (`checked` symbolic/numeric + simulation) | [r12-equation-checks.json](../docs/m06-observation-model/evidence/r12-equation-checks.json) (`EQ-M06-3`), `scripts/m6_length_units.py`, [m6-proportion-units.md](m6-proportion-units.md) |

### 7.2 Summary of Seven-Step Equation & Active-Falsification Checks (`R12 §2`)

All seven `R12 §2` checks (`Regime`, `Dimensions`, `Limits`, `Symmetries/Invariants`, `Exact Symbolic Q-Algebra`, `Randomized Float64 Oracles`, and `Active Falsification`) passed in [verify_m06_equations.py](../docs/m06-observation-model/scratch/verify_m06_equations.py) ([r12-equation-checks.json](../docs/m06-observation-model/evidence/r12-equation-checks.json)):

1. **`EQ-M06-1` (`UNK` Pooling)**: Exact rational algebra over $\mathbb{Q}$ verified $\sum_{j \in \mathcal{U}_g}\omega_{g,j} \equiv 1$, homogeneous degree-$0$ invariance $\omega(cw, c\alpha) \equiv \omega(w, \alpha)$, and exact mixture-partition collapse at $\alpha_{\text{unk}} = 0$ (`4.44e-16` max relative float64 error over `1,000` trials spanning $[10^{-12}, 10^9]$). *Active falsification* demonstrated that passing raw transcriptome simplex proportions (`~3e-5`) instead of expected read counts (`150` reads) with $\alpha_{\text{unk}} = 1.0$ flattens $\omega$ from `[0.9967, 0.0033]` to `[0.500015, 0.499985]` (confirming Director Safeguard 1), while $\alpha_{\text{unk}} = 0$ drops `100%` of Day-3 reads hitting Day-0-unseen $\mathcal{U}_g$ transcripts.
2. **`EQ-M06-2` (Protocol Mode P1 Fallback)**: Verified `500/500` exact `read_names` conservation (`0` dropped vs. `1,964` dropped by P2) and `0.0` fallback-row difference vs. Stage 1, including the `start == end` zero-span edge where `CoverageModel.value` returns `0.5` on untrained transcripts while `has_support` returns `False`. *Active falsification* showed that naive per-entry fallback on an equal-`AS` read (`t0` coverage `0.05`, `t1` untrained) induces a spurious `20:1` (`[0.0476, 0.9524]`) bias toward `t1`, whereas whole-read P1 preserves `[0.5, 0.5]`.
3. **`EQ-M06-3` (`D006` Simplex Mapping)**: Exact rational algebra verified simplex preservation, group composition $\mathcal{M}_d \circ \mathcal{M}_c \equiv \mathcal{M}_{c \odot d}$, exact inverse $\mathcal{M}_{1/c} \circ \mathcal{M}_c \equiv \text{id}$, and log-odds shift $-\log(c_k/c_\ell)$; *active falsification* verified that a `|Δ| = 0.20` rank-reversal switch `[0.40, 0.60] -> [0.60, 0.40]` loses its crossing (`[0.6667, 0.3333] -> [0.8182, 0.1818]`) under $3\times$ length ratio when $c \propto \ell$.

### 7.3 Verified Citations (`R13 §1`, Full Six-Field Records in [r13-citations.md](../docs/m06-observation-model/evidence/r13-citations.md))

- **Zare Jousheghani, Z., Singh, N. P., & Patro, R. (2025)**. *Oarfish: enhanced probabilistic modeling leads to improved accuracy in long read transcriptome quantification*. *Bioinformatics*, 41(Suppl. 1), i304–i313. `DOI: 10.1093/bioinformatics/btaf240`, `PMCID: PMC12261437` (`Verified` live via Crossref & Europe PMC full-text XML, Section 3, Eqs. 2–3).
- **`COMBINE-lab/oarfish` `v0.11.0`** (`https://github.com/COMBINE-lab/oarfish/tree/v0.11.0`, `Verified` live across `README.md`, `prog_opts.rs`, `oarfish_types.rs`, `logistic_probability.rs`, `write_function.rs`).
- **NCBI GEO `GSE245324`** (*Dynamics and consequences of widespread transcript isoform changes during neuronal differentiation [ONT-Seq]*, `PMID: 38755290`, `PRJNA1027834`, `Verified` live).

### 7.4 Limitations and Scope Boundaries

1. **Single Seed per Simulated Condition (`seed = 0`)**: Simulated tables (`main_seed0`, `alt_seed0`, `missing_seed0`) are single-realization descriptive benchmarks over `200` genes (`1,800` gene-sample pairs), not multi-seed confidence intervals (`M08` and `M10` run multi-seed benchmarks).
2. **Simplified Sequence Simulator**: `readsim.py` models $3'$ gaps, geometric $5'$ truncation, poly(A) tails, and i.i.d. base indels/substitutions, omitting chimeric cDNA artifacts, internal poly(A) priming, and position-dependent Nanopore pore k-mer error profiles.
3. **Static Logistic Coverage vs. Analytical Truncation**: `observation.py` Stage 2 reproduces `Oarfish 0.11.0` `--model-coverage` (`G18` `PASS`), not `--model-truncation`; per-read analytical truncation likelihoods (`TruncationModel`) are scheduled for `M08 Step 3A`.
4. **FASTA-Absent Novel Transcripts**: `UNK` pooling (`Mode A`) rescues reads aligning to out-of-vocabulary reference transcripts in $\mathcal{U}_g$ (`r = 0.9705`), but cannot separate reads of completely unannotated sequence variants that align solely to shared exons of $\Omega_g$ (`Regime A`) without transcript-graph / site-level modeling (`M07` / future `Mode B`).
5. **Unregularized Stage-1 Transcriptome EM Convergence Tail**: Unregularized `45,080`-transcript Stage-1 EM on `SRR26381926` (`1` sample) and `main_seed0` `t2_r2` (`1/9` samples) hit the `100,000`-iteration cap at KKT residuals `5.17e-7` and `2.25e-6`, respectively (already matching `Oarfish` Stage-1 to `1.83e-10` and `6.90e-10` median difference); Stage-2 transcriptome EM converged cleanly within tolerance (`7,853` iterations on `SRR26381926`, residual `1.00e-8`).
