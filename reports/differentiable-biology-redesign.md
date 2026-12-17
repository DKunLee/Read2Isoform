# Redesigning `read2iso`: Biologically Meaningful Differentiable Programming & Post-Course Journal Directions

**Date:** 2026-11-11  
**Status:** Design & research roadmap proposal  
**Related repo modules:** `src/read2iso/observation.py`, `src/read2iso/likelihoods.py`, `src/read2iso/em.py`, `src/read2iso/temporal.py`, `src/read2iso/joint.py`, `src/read2iso/readsim.py`  
**Related reports:** `reports/m5-neural-fitting-decision.md`, `reports/m5-validation-runs.md`, `reports/m6-observation-model.md`, `reports/m6-proportion-units.md`, `docs/DREAM.md`

---

## Executive Summary (Plain-Language Explanation)

### 1. What the Current Pipeline Does and Why It Struggles
Right now, `read2iso` is split into two halves:
1. **Fixed heuristic preprocessing (`src/read2iso/observation.py`):** Long reads are aligned to the reference transcriptome with `minimap2`, filtered by hand-tuned thresholds (`FilterSettings`), and converted into a static read-by-isoform compatibility matrix $a_{srk} = p(\text{read } r \mid \text{isoform } k)$ (`ReadLikelihoods` in `src/read2iso/likelihoods.py`) using a fixed alignment-score exponential $\exp((\text{AS} - \text{AS}_{\text{best}})/3)$ multiplied by a coarse 100-bp bin logistic coverage curve (`CoverageModel`).
2. **Differentiable curve fitting (`src/read2iso/temporal.py`, `src/read2iso/joint.py`):** `NeuralODETemporal` fits a separate MLP per gene ($dz/dt = \text{MLP}([z, t])$) across sample collection times (`Days 0, 3, 5` in `GSE245324`), feeding predicted proportions $\pi_s = \operatorname{softmax}([z(t_s) + u_s, 0])$ into the read-mixture negative log-likelihood.

Your M5 and M6 experiments revealed two critical facts about this division of labor:
- **The temporal neural ODE has no biological input and no empirical advantage over simple smoothers.** In `reports/m5-validation-runs.md` and `reports/m5-neural-fitting-decision.md`, fitting an unconstrained per-gene neural ODE across 3–6 time points gave virtually the same abundance error (AE) as `SplineTemporal`, `GPTemporal`, and `ReplicateSharing`, while consuming 385 HPC core-hours and suffering from fixed-step RK4 integration error exploitation (triggering the Gate 1 STOP). On the 3 time points of `GSE245324`, `SplineTemporal(n_basis=3)` and `ReplicateSharing` are identical, and all temporal methods differ by at most `0.0011` in mean gene AE (`0.0437` to `0.0448`; `reports/m6-observation-model.md` §3).
- **The observation model (`observation.py`) is where half of the estimation accuracy is lost.** In `reports/m6-observation-model.md` (§3–§4), running standard EM (`fit_em` in `src/read2iso/em.py`) on the true generative span likelihoods (`oracle_matched` from `src/read2iso/readsim.py`) achieves a mean gene AE of **0.0208** and isoform switch recall of **0.956**. Running EM on the Oarfish Stage-2 alignment likelihoods for the **exact same reads** more than doubles the error to **0.0448** and drops switch recall to **0.841** (and under the higher-truncation/error profile `m6_reads_alt.toml`, Stage-2 AE jumps to **0.0657** vs. **0.0232** for the oracle).

### 2. Why Oarfish-Style `a_srk` Loses Accuracy
`filter_read` in `src/read2iso/observation.py` compresses each read–isoform alignment into a single scalar alignment score `AS`. That compression discards the biological structure of splicing and cDNA synthesis:
- **Splice-junction incompatibility vs. random sequencing noise:** When a read from an exon-skipping isoform aligns to an exon-including isoform (or vice versa), `minimap2` opens a multi-base deletion/insertion across the cassette exon or soft-clips at the splice junction. Reducing the entire CIGAR string to a scalar `AS` with fixed temperature $D = 3.0$ and hard cutoff $\text{AS}/\text{AS}_{\text{best}} \ge 0.95$ conflates random Nanopore basecalling errors inside shared exons with structural incompatibility at splice junctions.
- **Physical $5'$ truncation and $3'$ poly(A) anchoring:** Direct-cDNA reads are primed at the $3'$ poly(A) tail (small $3'$ gap $g_k = \ell_k - e_k$) and truncate toward the $5'$ end (`src/read2iso/readsim.py`). Oarfish's Stage-2 100-bp logistic coverage curve does not model $3'$ end-gap compatibility or $5'$ truncation length physics relative to alternative exons and UTRs.

### 3. The Core Shift
Instead of asking a black-box neural network to fit a curve through 3 time points *after* read information has already been compressed into a flawed static matrix, **move the differentiable programming into the biological mechanism**:
- **For the class project (Part I below):** Make the **read-to-isoform observation model $a_{srk}(\theta)$** a structured, differentiable layer that scores splice-junction agreement, base-error likelihood, and $5'$-truncation / $3'$-anchoring geometry, and train it end-to-end by **differentiating through the EM estimator (`em.py`) or joint mixture likelihood (`joint.py`)**. Keep time ($t \in \{0, 3, 5\}$) as the downstream biological payoff where cleaner read likelihoods recover lost isoform switches during neuronal differentiation (optionally pairing time with splicing-factor expression covariates).
- **For a post-class flagship journal paper (Part II below):** Expand this differentiable bridge between noisy read physics and cellular biology into a unified framework for *Nature Genetics*, *Nature Methods*, *Nature*, or *Science*.

---

## Part I — Class Project Redesign: Answering the 5 Core Questions

### 1. Comparing the Candidate Directions and Their Biological Claims

| Dimension | Direction A: Differentiable Read-to-Isoform Scoring Layer $a_{srk}(\theta)$ | Direction B: Splicing-Factor Covariate Model of Exon Inclusion $z_s = g_\phi(x_s)$ |
| :--- | :--- | :--- |
| **What the Differentiable Module Learns** | Per-alignment log-compatibility $\log a_{srk}(\theta) = \log p_\theta(r \mid k)$ from exon/splice-junction CIGAR structure, base quality, $5'$ start $b_k$, and $3'$ gap $g_k = \ell_k - e_k$, coupled to differentiable EM (`em.py`) or `JointObjective` (`joint.py`). | Replaces `VectorField(z, t)` in `temporal.py` with a regulatory function $z_{gsk} = g_\phi(x_s, f_{\text{exon}, gk})$ driven by candidate RNA-binding protein (RBP) expression $x_s$ (e.g., *NOVA*, *RBFOX*, *PTBP1*, *SRRM4*) entering the read-mixture loss. |
| **Fit with Existing Code & Data** | **Strongest fit (100% ready).** Directly uses `data/m6/sim/` and `data/m6/obs/` (`621,929` reads, 200 genes, BAM alignments, GFF exon coordinates in `readsim.py`, `ReadLikelihoods`, `fit_em`, and `fit_joint`). | **Data-constrained on `GSE245324`.** Only $S = 9$ bulk ONT samples across $T = 3$ days exist (or 24 short-read samples across 5 days in `GSE245323`). Across 3 time points of a single differentiation protocol, many RBPs change monotonically with time, confounding RBP identity with time $t$ unless pooled across many exons with sequence motifs. |
| **Effective Sample Size** | **$N \approx 5.6 \times 10^5$ training reads** ($\sim 10^6$ read–isoform alignment pairs). Low-dimensional shared parameter vector $\theta$ ($\sim 10\text{--}25$ parameters) is strongly overdetermined. | **$S = 9$ samples** (3 distinct time states) per gene. High risk of overfitting unless heavily regularized or restricted to 1–2 pre-selected RBPs. |
| **Defensible Biological Claim** | *"A differentiable read-to-isoform observation model that incorporates splice-junction structure, local vs. exon-body CIGAR errors, and $5'$-truncation / $3'$-anchoring physics recovers the quantification accuracy and isoform-switch recall lost by scalar alignment-score heuristics (`0.0448 → 0.0208` AE gap in M6)."* | *"Conditioning isoform logits on measured splicing-factor expression within the read-likelihood model captures differentiation-associated exon-inclusion trajectories with fewer parameters than unconstrained temporal models, though bulk time-course correlation does not establish causal RBP regulation."* |
| **Differentiable Programming Concept** | **Implicit / unrolled differentiation through an optimization layer (`fit_em`)** + domain-structured likelihood parameterization. | **Latent-variable regression** differentiating mixture NLL with respect to covariate weights. |

**Verdict:** **Direction A** should be the primary centerpiece of your revised class project, while **time steps ($t \in \{0, 3, 5\}$) and a lightweight RBP-covariate temporal baseline** serve as the downstream biological application showing how better read scoring sharpens temporal isoform switches.

---

### 2. Technical Walkthrough: One Gene ($K=2$), One Exon-Skipping Event, One Read at a Time

To anchor the math in your actual data, consider **`ENSG00000128463.13`** (`chr15`, `+` strand), a $K=2$ gene in the **tuning** split of `reports/m2-shortlist.tsv` and `reports/m6-gene-set.tsv`.

#### 2.1 Exon and Splice-Junction Structure of `ENSG00000128463.13`
From `load_genes` (`src/read2iso/readsim.py`), the two annotated isoforms share exons 1, 2, 3, and the final exon, and differ by a **161-bp internal cassette exon** (Exon 4 of `TCONS_00036328`), plus minor $5'$ TSS (24 bp) and $3'$ TTS (29 bp) shifts:

```text
Isoform 1 (k=1, TCONS_00036328, length ℓ₁ = 987 nt, CASSETTE EXON INCLUDED):
  [Exon 1: 186nt]—[Exon 2: 115nt]—[Exon 3: 154nt]—[Cassette Exon 4: 161nt]—[Exon 5: 371nt]
  tx coords: [0..186)      [186..301)      [301..455)      [455..616)               [616..987)
                                                           ▲         ▲
                                                  junction j₁=455   junction j₂=616

Isoform 2 (k=2, TCONS_00036329, length ℓ₂ = 831 nt, CASSETTE EXON SKIPPED):
  [Exon 1: 162nt]—[Exon 2: 115nt]—[Exon 3: 154nt]——————————(skips 161nt)——————————[Exon 4: 400nt]
  tx coords: [0..162)      [162..277)      [277..431)                              [431..831)
                                                     ▲
                                            skipping junction j*=431
```

#### 2.2 Three Real Reads from `data/m6/obs/main_seed0/aln/t0_r0.bam`
Inspecting the actual BAM records and likelihood matrices for sample `t0_r0` shows three canonical cases:

1. **Read A (`t0_r0_0000113` — spans the exon-skipping junction from Isoform 2):**
   - Alignment to $k=2$ (`TCONS_00036329`): maps across $[3, 831)$, cleanly crossing the skipping junction $j^*=431$ with contiguous match blocks (`AS = 1256`).
   - Alignment to $k=1$ (`TCONS_00036328`): maps across $[27, 987)$, where `minimap2` bridges the unexpressed cassette exon by placing a **`161D` deletion** (`[455, 616)`) right across Exon 4 (`AS = 1035`).
2. **Read B (`t0_r0_0001377` — spans the included cassette exon from Isoform 1):**
   - Alignment to $k=1$ (`TCONS_00036328`): maps across $[5, 987)$, cleanly covering the cassette exon `[455, 616)` (`AS = 1406`).
   - Alignment to $k=2$ (`TCONS_00036329`): maps across $[0, 831)$, where `minimap2` forces a **`152I` insertion** right at the skipping junction $j^*=431$ (`AS = 1010`).
3. **Read C (`t0_r0_0040700` — $5'$-truncated read landing entirely in the shared $3'$ terminal exon):**
   - True origin: Isoform 1, transcript span $[664, 959)$ ($3'$ end gap $g_1 = 987 - 959 = 28\text{ nt}$).
   - On Isoform 2, the same genomic bases correspond to $[479, 774)$, leaving a $3'$ end gap $g_2 = 831 - 774 = 57\text{ nt}$.
   - Because the aligned bases lie entirely within the shared $3'$ exon, `minimap2` gives **identical** `AS = 502` to both isoforms!
   - **What current `observation.py` outputs for Read C:** Stage 1 outputs $[0.500, 0.500]$; Stage 2 (`CoverageModel`) outputs $[0.464, 0.536]$ (leaning toward the wrong isoform). Meanwhile, the generative oracle (`readsim.py`) outputs $[1.000, 0.000]$ because $g_2 = 57\text{ nt}$ violates the $3'$ poly(A) anchoring distribution.
   - *(Conversely, for a $5'$-truncated read in the shared $3'$ exon whose $3'$ gap is valid on both isoforms, e.g. $g_1 = g_2 = 10\text{ nt}$, both isoforms should receive equal local sequence compatibility and preserve ambiguity weighted only by the generative truncation law.)*

---

#### 2.3 Layer-by-Layer Architecture: Inputs, Equations, and Learnable Parameters $\theta$

```mermaid
flowchart LR
    subgraph Features["1. Per-(Read r, Isoform k) Feature Extraction"]
        XJ["Junction Vector x_junc(r,k)<br/>[d_junc, i_junc, m_junc, c_junc, n_spanned]"]
        XB["Exon-Body Vector x_body(r,k)<br/>[n_=, n_X, n_I, n_D, mean_q]"]
        XS["Span/End Vector x_span(r,k)<br/>[b_k, e_k, ℓ_k, g_k = ℓ_k - e_k, c_3']"]
    end

    subgraph Scorer["2. Differentiable Observation Layer s_rk(θ)"]
        SJ["S_junc(r,k; θ_junc)<br/>Splice-Junction Structural Score"]
        SB["S_seq(r,k; θ_seq)<br/>Calibrated Exon-Body Error Model"]
        SS["S_span(r,k; θ_span)<br/>5'-Truncation & 3'-Anchor Physics"]
    end

    XJ --> SJ
    XB --> SB
    XS --> SS
    SJ & SB & SS -->|"s_rk(θ) = S_junc + S_seq + S_span"| Norm["Row-Normalized Likelihood<br/>ā_rk(θ) = softmax_k(s_rk(θ))"]
    Norm --> EM["Implicitly Differentiated EM (em.py)<br/>π̂_s(θ) = argmax_π Σ_r log Σ_k π_sk ā_rk(θ)"]
```

For each read $r$ and candidate isoform $k \in \{1, \dots, K\}$ to which read $r$ aligns (after removing the hard `score_threshold = 0.95` cutoff so secondary isoform alignments are retained and scored smoothly):

1. **Sub-Layer 1: Splice-Junction & Exon-Structure Compatibility $S_{\text{junc}}(r, k; \theta_{\text{junc}})$**
   - **Inputs $x_{\text{junc}}(r, k) \in \mathbb{R}^5$:** Intersect the alignment's transcript coordinate path $[b_k, e_k)$ and CIGAR operations (`_cigar_ops` in `observation.py`) with isoform $k$'s internal splice junctions $\mathcal{J}_k = \{j_{k,1}, \dots, j_{k,M_k-1}\}$ (computed from `Isoform.exons`):
     - $d_{\text{junc}}(r, k)$: total reference deletion bases (`D`) overlapping an internal exon or falling within $\pm w$ bp ($w = 10\text{ nt}$) of any junction $j \in \mathcal{J}_k$. (For Read A on $k=1$, $d_{\text{junc}} = 161$; on $k=2$, $d_{\text{junc}} = 0$.)
     - $i_{\text{junc}}(r, k)$: total query insertion bases (`I`) within $\pm w$ bp of any junction $j \in \mathcal{J}_k$. (For Read B on $k=2$, $i_{\text{junc}} = 152$; on $k=1$, $i_{\text{junc}} = 0$.)
     - $m_{\text{junc}}(r, k)$: mismatch bases (`X`) within $\pm w$ bp of spanned junctions.
     - $c_{\text{junc}}(r, k)$: soft-clipped bases (`S`) when $b_k$ or $e_k$ terminates within $\pm w$ bp of an internal junction $j \in \mathcal{J}_k$ (captures reads that `minimap2` soft-clipped at an incompatible exon boundary rather than opening a large indel).
     - $n_{\text{spanned}}(r, k)$: number of junctions in $\mathcal{J}_k$ cleanly spanned by $[b_k, e_k)$ with $\ge 8\text{ nt}$ anchor match on both flanking exons and zero indels $> 3\text{ nt}$.
   - **Transformation:**
     $$S_{\text{junc}}(r, k; \theta_{\text{junc}}) = -w_D \log(1 + d_{\text{junc}}) - w_I \log(1 + i_{\text{junc}}) - w_M m_{\text{junc}} - w_C \log(1 + c_{\text{junc}}) + w_J n_{\text{spanned}}$$
     where $\theta_{\text{junc}} = (w_D, w_I, w_M, w_C, w_J)$ with $w_\bullet = \operatorname{softplus}(\tilde{w}_\bullet) \ge 0$ (optionally augmented by a tiny 2-layer residual MLP with zero-initialized output layer so the linear biophysical model is the exact starting point).

2. **Sub-Layer 2: Quality-Calibrated Exon-Body Sequence Likelihood $S_{\text{seq}}(r, k; \theta_{\text{seq}})$**
   - **Inputs $x_{\text{body}}(r, k) \in \mathbb{R}^4$:** Outside the $\pm w$ junction windows and excluding the terminal poly(A) run (`_tail_run` in `observation.py`), count matched bases $n_=$, substitutions $n_X$, insertions $n_I$, and deletions $n_D$ (weighted by Phred error probability $10^{-Q/10}$ when per-base quality scores are present).
   - **Transformation:**
     $$S_{\text{seq}}(r, k; \theta_{\text{seq}}) = n_= \log(1 - \epsilon_S - \epsilon_D) + n_X \log \epsilon_S + n_I \log \epsilon_I + n_D \log \epsilon_D$$
     where $(\epsilon_S, \epsilon_I, \epsilon_D) = \operatorname{sigmoid}(\theta_{\text{seq}}) \in (0, 1)^3$ are learned effective sequencing error rates.

3. **Sub-Layer 3: Differentiable $5'$-Truncation & $3'$-Anchoring Physics $S_{\text{span}}(r, k; \theta_{\text{span}})$**
   - **Inputs $x_{\text{span}}(r, k) \in \mathbb{R}^4$:**
     - $g_k = \max(0, \ell_k - e_k)$: unaligned $3'$ gap on isoform $k$.
     - $L_{\text{span}, k} = e_k - b_k$: aligned transcript span on isoform $k$.
     - $b_k$: $5'$ start coordinate on isoform $k$ (distance from $5'$ TSS).
     - $c_{3', k} = \max(0, \text{clip\_right}_k - n_{\text{polyA}})$: non-poly(A) $3'$ soft-clip overhang.
   - **Transformation (smooth differentiable relaxation of `ReadModel.span_likelihood` in `src/read2iso/readsim.py`):**
     $$S_{\text{span}}(r, k; \theta_{\text{span}}) = -\beta_{3'} g_k - \beta_{\text{clip}} c_{3', k} + \log \sigma\!\left(\frac{g_{\max} - g_k}{\tau_g}\right) + \log\!\left[\rho(1-\rho)^{L_{\text{span}, k}-1}\,\sigma\!\left(\frac{b_k - \tau_5}{\tau_b}\right) + (1-\rho)^{e_k-1}\frac{\sigma\!\left(\frac{\tau_5 - b_k}{\tau_b}\right)}{\tau_5 + 1}\right]$$
     where $\theta_{\text{span}} = (\beta_{3'}, \beta_{\text{clip}}, g_{\max}, \rho, \tau_5)$ are learnable parameters Representing the $3'$ end-gap decay $\beta_{3'} \approx -\log(1-\eta)$, $3'$ overhang penalty $\beta_{\text{clip}}$, maximum $3'$ gap $g_{\max}$, $5'$ RT drop-off rate $\rho = 1/\text{truncation\_mean}$, and $5'$ full-length TSS fuzz window $\tau_5$.

4. **Combined Normalized Compatibility $\bar{a}_{rk}(\theta)$:**
   $$s_{rk}(\theta) = S_{\text{junc}}(r, k; \theta_{\text{junc}}) + S_{\text{seq}}(r, k; \theta_{\text{seq}}) + S_{\text{span}}(r, k; \theta_{\text{span}}), \qquad \bar{a}_{rk}(\theta) = \frac{\exp(s_{rk}(\theta))}{\sum_{j \in \mathcal{C}(r)} \exp(s_{rj}(\theta))}.$$
   Normalizing across candidate isoforms $\sum_k \bar{a}_{rk}(\theta) = 1$ prevents the degenerate scaling $\theta \to 0$ when optimizing held-out mixture log-likelihoods and leaves the within-sample EM optimum $\hat{\pi}_s$ invariant on $K=2$ symmetric reads while properly weighting relative evidence across isoforms.

---

#### 2.4 Loss Functions and Exact Gradient Flow (Including Implicit EM Differentiation)

Let $\bar{a}(\theta) \in \mathbb{R}^{R \times K}$ be the normalized compatibility matrix for one gene and sample.

##### A. Per-Read Mixture Log-Likelihood Gradient (Direct Path)
For any proportion vector $\pi \in \Delta^{K-1}$, the sample log-likelihood is:
$$\ell(\pi, \theta) = \sum_{r=1}^R \log \left(\sum_{k=1}^K \pi_k \, \bar{a}_{rk}(\theta)\right).$$
Define the **posterior responsibility** of isoform $k$ for read $r$:
$$p_{rk}(\pi, \theta) = \frac{\pi_k \, \bar{a}_{rk}(\theta)}{\sum_{j=1}^K \pi_j \, \bar{a}_{rj}(\theta)}.$$
By the chain rule through $\bar{a}_{rk}(\theta) = \operatorname{softmax}_k(s_{r\cdot}(\theta))$, the gradient of read $r$'s log-likelihood $\ell_r = \log \sum_k \pi_k \bar{a}_{rk}(\theta)$ with respect to the pre-softmax score $s_{rk}$ is simply:
$$\frac{\partial \ell_r}{\partial s_{rk}} = p_{rk}(\pi, \theta) - \bar{a}_{rk}(\theta) = \bar{a}_{rk}(\theta)\left(\frac{\pi_k}{\sum_j \pi_j \bar{a}_{rj}(\theta)} - 1\right).$$
- For $K=2$, notice that $\frac{\partial \ell_r}{\partial s_{r1}} = p_{r1} - \bar{a}_{r1} = - \frac{\partial \ell_r}{\partial s_{r2}}$.
- If a read lands purely in a shared exon with identical $3'$ gap ($s_{r1} = s_{r2} \implies \bar{a}_{r1} = \bar{a}_{r2} = 0.5$), both isoforms have identical features ($x(r, 1) = x(r, 2)$), so $\frac{\partial s_{r1}}{\partial \theta} = \frac{\partial s_{r2}}{\partial \theta}$ and the net gradient contribution to $\theta$ is:
  $$\frac{\partial \ell_r}{\partial s_{r1}}\frac{\partial s_{r1}}{\partial \theta} + \frac{\partial \ell_r}{\partial s_{r2}}\frac{\partial s_{r2}}{\partial \theta} = (p_{r1} - 0.5 + p_{r2} - 0.5)\frac{\partial s_{r1}}{\partial \theta} = 0.$$
  **Shared-exon reads automatically contribute zero gradient to the structural parameters $\theta$, preventing ambiguous reads from corrupting the learned scoring rules!**

##### B. Bilevel Differentiation Through the EM Solver (`src/read2iso/em.py`)
Suppose we estimate $\hat{\pi}(\theta) = \operatorname{fit\_em}(\bar{a}(\theta))$ on training reads and evaluate a loss $\mathcal{L}(\hat{\pi}(\theta), \theta)$ (either L1/KL divergence to ground-truth $\pi^{\text{true}}_s$ in simulation, or negative log-likelihood on withheld validation reads $R^{\text{val}}_s$).

We have two ways to backpropagate $\frac{\partial \mathcal{L}}{\partial \theta} = \frac{\partial \mathcal{L}}{\partial \hat{\pi}} \frac{\partial \hat{\pi}}{\partial \theta} + \frac{\partial \mathcal{L}}{\partial \theta}\big|_{\hat{\pi}}$:
1. **Unrolled EM in PyTorch:** Run $T_{\text{EM}} \approx 50$ multiplicative updates $\pi^{(t+1)} = \operatorname{normalize}(\pi^{(t)} \odot g(\pi^{(t)}, \bar{a}(\theta)))$ directly in PyTorch autograd.
2. **Exact Implicit Differentiation at the KKT Fixed Point (Zero Unrolling Memory):**
   In `src/read2iso/em.py`, `fit_em` solves for the exact KKT point $\hat{\pi} \in \Delta^{K-1}$ where, on the active support $\mathcal{S} = \{k : \hat{\pi}_k > 0\}$, the reduced logit parameterization $\hat{\pi}_k = \operatorname{softmax}([z^*, 0])_k$ ($z^* \in \mathbb{R}^{K-1}$) satisfies the stationary gradient condition:
   $$\nabla_z \ell(\operatorname{softmax}([z^*, 0]), \bar{a}(\theta)) = \mathbf{0} \iff F(z^*, \theta) = \sum_{r=1}^R \big(p_{r, 1:K-1}(z^*, \theta) - \hat{\pi}_{1:K-1}(z^*)\big) = \mathbf{0}.$$
   By the **Implicit Function Theorem**, differentiating $F(z^*(\theta), \theta) = \mathbf{0}$ with respect to $\theta$ yields:
   $$\frac{\partial z^*}{\partial \theta} = -\left(\frac{\partial F}{\partial z^*}\right)^{-1} \frac{\partial F}{\partial \theta}$$
   where the $(K-1) \times (K-1)$ Hessian block $\frac{\partial F}{\partial z^*}$ is at most $3 \times 3$ for your $K \in \{2, 3, 4\}$ genes! Thus `fit_em` runs in fast NumPy/SciPy to convergence (`tol = 1e-12`), and the backward pass solves a $3 \times 3$ linear system in microseconds.

---

### 3. Training and Independent Evaluation Data

| Data Tier | Source & Availability | Role in Training vs. Evaluation | What It Validates (and Its Boundaries) |
| :--- | :--- | :--- | :--- |
| **Tier 1: Simulated Reads with Known Origins (`readsim.py`)** | **Already in repo:** `data/m6/sim/main_seed0` and `alt_seed0` (`621,929` reads, 200 genes, 9 samples; exact read origins in `truth_reads.tsv.gz`, true $\pi_{gs}$ in `truth.npz`, BAMs in `data/m6/obs/`). | **Model development, ablation, and OOD stress test.** Fit $\theta$ on 100 training genes (excluding M2 `reporting` genes); evaluate on 100 held-out test genes under both `main_seed0` and the shifted read profile `alt_seed0` (`m6_reads_alt.toml`). | **Validates:** Recovery of the `0.0448 → 0.0208` oracle AE gap, switch recall (`0.841 → 0.956`), finite-difference gradient checks, and robustness to shifted truncation/error rates. **Boundary:** Simulated errors are position-independent with no chimeric reads or internal priming. |
| **Tier 2: Sequenced Spike-Ins with Known Mixtures (e.g., Lexogen SIRVs / Sequins)** | **External public control** (not in `GSE245324`, as noted in `reports/m6-proportion-units.md` §3, but public ONT direct-cDNA SIRV-Set 4 runs are ~100 MB FASTQs with 69 isoforms across 7 synthetic genes at known molar ratios E0/E1/E2). | **Optional external benchmark (zero retraining on spike-in truth).** Apply the learned layer (or self-supervised implicit-EM fit on SIRV training reads) and score $\hat{\pi}$ against known pipette molar mixtures. | **Validates:** Performance on real Nanopore pore noise, real reverse-transcriptase drop-off, and real splice-junction alignment artifacts where ground-truth isoform ratios are known physically. |
| **Tier 3: Real Neuronal Differentiation Samples (`GSE245324`)** | **Already audited in repo:** 9 ONT direct-cDNA samples (Days 0, 3, 5 × 3 biological replicates), 40 shortlisted genes (20 `tuning` / 20 `reporting` in `reports/m2-shortlist.tsv`), pilot BAMs in `results/m2_pilot_isoform/`, and `scripts/m6_real_sample.py`. | **Biological case study.** Fit/tune only on non-withheld reads (`is_withheld == False`) of the 20 `tuning` genes; run once on the 20 disjoint `reporting` genes. | **Validates (without ground-truth $\pi$):** <br>1. **withheld-read NLL** on the $10\%$ hash-withheld reads (`is_withheld == True`);<br>2. **leave-one-replicate-out (LORO)** prediction across the 3 replicates at Days 0, 3, 5;<br>3. **downsampling stability:** MAE between $10\%$ subsampled reads and full-depth estimates. |

---

### 4. The Smallest Experiment That Isolates Biological Value

This experiment requires **zero new data downloads** and runs directly on `data/m6/sim/main_seed0`, `data/m6/obs/main_seed0`, and `data/m6/obs/alt_seed0`.

#### Experimental Protocol
- **Split:** Partition the 200 genes in `reports/m6-gene-set.tsv` into **100 Train Genes** (used to fit $\theta$ on non-withheld reads `is_withheld == False`) and **100 Held-Out Test Genes** (containing all 20 M2 `reporting` shortlist genes).
- **Fixed Estimator:** Feed each candidate $a_{srk}$ matrix into the **exact same per-sample EM solver (`fit_em`)** and **joint temporal solver (`fit_joint` with `ReplicateSharing` / `GPTemporal`)** on the held-out test genes.
- **5-Row Ablation Table (on the identical `stage2` / `oracle_matched` read set):**

| Row | Observation Matrix $a_{srk}$ | Parameters Learned | What This Comparison Isolates |
| :--- | :--- | :--- | :--- |
| **1. Baseline (`stage2`)** | Current `observation.py`: $\exp((\text{AS} - \text{AS}_{\text{best}})/3) \times \text{CoverageModel}$. | None (Oarfish heuristics) | Current M6 benchmark (`AE = 0.0448` on `main`, `0.0657` on `alt`, switch recall `0.841`). |
| **2. Scalar-AS Calibration (No Biology)** | $s_{rk}(\theta) = \text{AS}_{rk} / D$ with learned temperature $D$ (and soft threshold). | 1–2 scalar params | Tests whether simply tuning Oarfish's denominator $D$ via differentiable EM helps *without* exon/junction or truncation structure. |
| **3. + Splice-Junction Structure** | $s_{rk}(\theta) = S_{\text{junc}}(r, k; \theta_{\text{junc}}) + S_{\text{seq}}(r, k; \theta_{\text{seq}})$. | $\theta_{\text{junc}}, \theta_{\text{seq}}$ ($\sim 8$ params) | Isolates the gain from distinguishing **splice-junction indels/clips** (`161D`, `152I`) from exon-body basecall noise. |
| **4. + Truncation & $3'$-End Physics (Full Model)** | $s_{rk}(\theta) = S_{\text{junc}} + S_{\text{seq}} + S_{\text{span}}(r, k; \theta_{\text{span}})$. | $\theta_{\text{junc}}, \theta_{\text{seq}}, \theta_{\text{span}}$ ($\sim 13$ params) | Isolates the gain from physical **$5'$ RT truncation and $3'$ poly(A) end-gap geometry**. |
| **5. Generative Ceiling (`oracle_matched`)** | Exact `ReadModel.span_likelihood` from `src/read2iso/readsim.py`. | True simulator params | Theoretical upper bound (`AE = 0.0208` on `main`, `0.0232` on `alt`, switch recall `0.956`). |

#### Success Metrics
1. **Primary Metric (Abundance Recovery):** Paired gene-level MAE difference on the 100 held-out test genes ($\text{MAE}(\text{Row } 4) - \text{MAE}(\text{Row } 1)$ and $\text{MAE}(\text{Row } 4) - \text{MAE}(\text{Row } 2)$), with 95% bootstrap confidence intervals over genes. **Target:** Recover $\ge 50\%$ of the gap between Row 1 (`0.0448`) and Row 5 (`0.0208`), beating Row 2 by more than the practical floor $\epsilon = 0.005$.
2. **Switch Preservation Metric (Across Time Steps $t \in \{0, 3, 5\}$):** Micro-averaged switch precision and recall at $\delta = 0.10$ (`scripts/m6_sensitivity.py`). **Target:** Lift switch recall from `0.841` (Row 1) toward `0.956` (Row 5).
3. **Out-of-Distribution Robustness (`alt_seed0`):** Evaluate how well self-supervised / implicit-EM training of Row 4 adapts to the heavier truncation and error rates of `m6_reads_alt.toml` (`0.0657` baseline vs. `0.0232` oracle).

---

### 5. Where Time Belongs in the Revised Project

Time remains an essential part of `read2iso`, but its role shifts from **"black-box curve fitting inside an overparameterized ODE"** to **"the biological question that cleaner read-level inference unlocks downstream"**:

1. **Why Time Alone Could Not Fix Stage-2 Error in M6:**
   In `reports/m6-observation-model.md` (§3), applying temporal smoothing (`spline` or `gp` in `scripts/m6_sensitivity.py`) on top of Stage-2 likelihoods improved AE by only `0.0011` (`0.0448 → 0.0437`). Why? Because observation-model bias (such as mis-scoring $3'$ end gaps or junction indels on a gene's isoforms) is **systematic across every time point and replicate**. Temporal smoothing averages out random Poisson read noise across replicates, but it cannot remove a systematic read-scoring bias that shifts $\hat{\pi}_s$ in the same direction at Days 0, 3, and 5!
2. **How the Differentiable Observation Layer Unlocks Temporal Switch Detection:**
   Once $a_{srk}(\theta)$ removes systematic isoform-scoring bias at the read level, your existing `fit_joint` (`src/read2iso/joint.py`) and temporal models (`ReplicateSharing`, `SplineTemporal`, `GPTemporal` in `src/read2iso/temporal.py`) can share information across replicates and time points (`Days 0, 3, 5`) without smoothing over a biased baseline—recovering the `11.5%` of isoform switches lost between `oracle_matched` (`0.956`) and `stage2` (`0.841`).
3. **Optional Bridge to Splicing Factors Over Time (`CovariateTemporal`):**
   Because `TemporalModel` in `src/read2iso/temporal.py` has a clean modular interface (`forward() -> Tensor` of shape `(T, K-1)`), you can add a 20-line subclass:
   $$z_g(t_m) = \alpha_g + W_g \, x_{\text{RBP}}(t_m)$$
   where $x_{\text{RBP}}(t_m)$ is the standardized log-expression at time $t_m \in \{0, 3, 5\}$ of key neuronal splicing factors (e.g., *NOVA1/2*, *RBFOX1/2/3*, *PTBP1/2*, *SRRM4*) computed from `GSE245324_ONT_raw_counts.csv.gz`. This requires **zero changes to `joint.py`** and lets you compare time-indexed smoothing against splicing-factor-indexed trajectories on your real differentiation case study.

---

## Part II — Creative Directions for a Post-Course Flagship Journal Paper (`Nature` / `Science` / `Nature Genetics` / `Nature Methods`)

To scale `read2iso` after the course into a top-journal publication, look at the **structural divide across all of computational genomics right now**:
- **Silo 1 — Genomic sequence-to-function models** (`Borzoi`, `AlphaGenome`, `SpliceAI`, `Splice Ninja`; reviewed in `P001` in `docs/DREAM.md`) take DNA sequence and cell-type context to predict local splice junctions or coverage tracks. **Blind spot:** They train on pre-computed point estimates or coverage tracks as if RNA measurements were exact and unambiguous. When reads are $5'$-truncated, low-depth, or shared across exons, point estimates are noisy or unidentifiable—so deep sequence models learn aligner and protocol artifacts as "regulatory grammar," and they cannot model how multiple exons coordinate along a full-length isoform molecule.
- **Silo 2 — Transcript quantifiers** (`Oarfish`, `IsoQuant`, `Bambu`, `Salmon`) model read-to-isoform ambiguity using heuristic alignment scores (`AS`). **Blind spot:** They treat every gene and sample as an isolated statistical counting problem, throwing away cis-regulatory DNA sequence, trans-acting splicing factors (RBPs), and biophysical RNA synthesis/decay kinetics.

**The unifying breakthrough** is **End-to-End Differentiable Measurement-to-Mechanism Modeling**: propagating gradients from a biological mechanism (cis-sequence, trans-RBP state, or kinetic rates) *through* a biophysical read-formation model $a_{srk}(\theta)$ directly into the ambiguous read-mixture likelihood.

Below are four distinct flagship paper concepts that grow directly out of the class project wedge in Part I.

---

### Direction 1: "Measurement-Aware Regulatory Genomics" — Differentiating Sequence & RBP Splicing Models Directly Through Ambiguous Long-Read Likelihoods
- **Target Journal Class:** *Nature Genetics* / *Nature Methods*
- **The Scientific Problem:**
  1. Sequence models (`SpliceAI`, `Pangolin`, `Splice Ninja`) predict local exon inclusion ($\Psi$), not full-length coordinated transcript isoforms (coupled $5'$ TSS, internal cassette exons, and $3'$ polyadenylation sites).
  2. In low-depth settings—such as **allele-specific isoform quantification of rare noncoding variants** in patient samples ($5\text{--}20$ phased long reads per haplotype) or **single-cell / spatial long-read RNA-seq**—two-stage pipelines (`fit EM → train/evaluate sequence model on π̂`) break down because EM point estimates at depth 10 have huge variance (`0.216` AE in your M5 `h1_corner` benchmark) and lose uncertainty structure.
- **The Differentiable Architecture:**
  Couple a **cis-sequence + trans-RBP regulatory encoder** $z_{gsk} = g_\phi(\text{DNA}_{gk}, x_{\text{RBP}, s})$ directly to the **differentiable long-read observation layer** $a_{srk}(\theta)$ inside the read-mixture likelihood:
  $$\mathcal{L}(\phi, \theta) = -\sum_{g, s} \sum_{r \in R_{gs}} \log \left(\sum_{k=1}^{K_g} \operatorname{softmax}_k\!\big(g_\phi(\text{DNA}_{gk}, x_{\text{RBP}, s}) + u_{gs}\big) \, \bar{a}_{srk}(\theta)\right) + \lambda \sum_{g,s} \|u_{gs}\|_M^2.$$
- **Why It Is *Nature Genetics* Caliber:**
  - **Automatic uncertainty weighting:** By our gradient identity $\frac{\partial \ell_r}{\partial z_{gsk}} = p_{rk} - \pi_{gsk}$, a read that is equally compatible with all isoforms ($\bar{a}_{rk} = \text{const} \implies p_{rk} = \pi_{gsk}$) produces **exact zero gradient** on the regulatory network $\phi$, while a single junction-spanning read automatically transmits a high-leverage gradient update!
  - **High-impact application (Rare Variant & sQTL Interpretation):** Given a rare noncoding variant on Haplotype A vs. Haplotype B with only 10 phased long reads per allele, the model combines the sequence-predicted cis-shift $\Delta g_\phi(\text{var}, x_{\text{RBP}})$ with the exact phased read likelihoods $a_{srk}(\theta)$ to call context-dependent isoform switches that neither sequence-only models nor read-only quantifiers can resolve alone.

---

### Direction 2: Biophysical "Isoform Velocity" — Deconvolving Co-Transcriptional Splicing Decisions from Post-Transcriptional mRNA Decay Over Time
- **Target Journal Class:** *Nature* / *Science* / *Nature Biotechnology*
- **The Scientific Problem:**
  When a differentiation time-course study (like Ulicevic et al. 2024 on `GSE245324`) reports that Isoform 1 rises from $20\%$ at Day 0 to $80\%$ at Day 5, the field routinely attributes this to "alternative splicing regulation." **But steady-state isoform ratios $\pi_{gk}(t)$ confound two distinct biological processes:**
  1. **Spliceosomal synthesis allocation ($\alpha_{gk}(t)$):** Co-transcriptional splicing factors re-route pre-mRNA toward Isoform 1.
  2. **Isoform-specific mRNA clearance / decay ($\gamma_{gk}(t)$):** Isoform 2 carries a premature termination codon (**NMD**, nonsense-mediated decay) or a $3'$-UTR miRNA/RBP destabilizing element that accelerates its degradation as cells differentiate.
- **The Differentiable Architecture:**
  Replace the black-box `NeuralODETemporal` MLP with a **mechanistic biophysical production–decay ODE** coupled to nascent/intermediate and mature long-read likelihoods:
  $$\frac{dM_{gk}(t)}{dt} = \underbrace{S_g(t) \cdot \alpha_{gk}\!\big(\text{cis}_{gk}, x_{\text{RBP}}(t); \phi_{\text{splice}}\big)}_{\text{Co-transcriptional splicing synthesis}} \;-\; \underbrace{\gamma_{gk}\!\big(\text{NMD}_{gk}, \text{3'UTR}_{gk}, x_{\text{decay}}(t); \phi_{\text{decay}}\big) \cdot M_{gk}(t)}_{\text{Isoform-specific degradation}}, \qquad \pi_{gk}(t) = \frac{M_{gk}(t)}{\sum_j M_{gj}(t)}.$$
  Crucially, `GSE245324_ONT_isoform_classification.txt.gz` already annotates NMD status, coding sequence, UTR lengths, and `20,027` non-canonical/intron-retaining transcripts (`reports/m2-gse245324-audit.md` §2), and the differentiable observation layer $a_{srk}(\theta)$ can explicitly separate technical RT drop-off from biological $5' \to 3'$ decay intermediates and unspliced pre-mRNA reads.
- **Why It Is *Nature* / *Science* Caliber:**
  - Just as **RNA Velocity** (*La Manno et al., Nature 2018*) transformed single-cell genomics by fitting a splicing kinetic ODE to unspliced/spliced gene counts, **"Isoform Kinetic Velocity"** decomposes every developmental isoform switch into its **synthesis (splicing) component** vs. **stability (NMD / $3'$-UTR decay) component**, predicting how perturbing a splicing factor vs. inhibiting NMD (`UPF1`) reshapes the trajectory.

---

### Direction 3: Self-Supervised "Differentiable Read Physics" via Implicit EM (Turning Any Long-Read Sequencer into a Self-Calibrating Physical Instrument)
- **Target Journal Class:** *Nature Methods* / *Nature Biotechnology*
- **The Scientific Problem:**
  Long-read transcriptomics (ONT direct cDNA, direct RNA, PacBio Kinnex, single-cell long reads) is distorted by protocol- and sequence-specific physical processes: reverse transcriptase (RT) stalls at RNA hairpins and G-quadruplexes, oligo(dT) primes internally at A-rich internal exons (creating false truncated isoforms), nanopore translocation stutters at RNA modifications ($\text{m}^6\text{A}$, $\Psi$), and aligners misplace indels near homopolymers vs. splice junctions. Existing quantifiers (`Oarfish`, `IsoQuant`, `NanoCount`) use rigid, hand-tuned heuristics that degrade sharply whenever library physics shift (as your M6 `m6_wrong_model.py` experiment demonstrated: Stage-2 error jumped from `0.0448` to `0.0657`).
- **The Differentiable Architecture:**
  Parameterize read formation $p_\theta(r \mid k)$ as a **sequence-dependent physical hazard model** along transcript $k$:
  - Local $5'$ RT drop-off hazard $\rho_k(b) = \sigma(f_\theta(\text{local GC / secondary structure at } b))$,
  - Local $3'$ priming affinity $q_k(e) = \operatorname{softmax}(g_\theta(\text{distance to PAS}, \text{local A-run at } e))$,
  - Homopolymer-aware vs. splice-junction-aware CIGAR likelihood,
  and train $\theta$ **self-supervisingly on any unlabeled BAM file** by maximizing held-out read likelihood through the **Implicitly Differentiated EM layer (`ImplicitEM`)**. Single-isoform genes provide an automatic in-sample physical anchor ($\pi_1 \equiv 1$), while multi-isoform genes are deconvolved jointly via the KKT implicit gradient.
- **Why It Is *Nature Methods* Caliber:**
  - Requires **zero ground-truth spike-ins or synthetic training labels**—it self-calibrates on any biological run, works across ONT cDNA, dRNA, and PacBio, and outputs both near-oracle isoform quantification and a transcriptome-wide physical diagnostic map of internal priming and RT-stall sites.

---

### Direction 4: Single-Molecule Co-Transcriptional Splicing Choreography (Autoregressive Exon-Decision Graphs from Truncated Long Reads)
- **Target Journal Class:** *Science* / *Nature*
- **The Scientific Problem:**
  Many complex human genes (especially in the brain) contain multiple variable sites along the same transcript: an alternative $5'$ promoter (TSS), several internal cassette exons, and an alternative $3'$ polyadenylation site (PAS). Biologically, these events are coupled on single molecules via RNA Polymerase II elongation kinetics and chromatin state. However, because $5'$ truncation clips most long reads before they reach the $5'$ end, standard quantifiers treat the $K$ isoforms as an unstructured flat categorical vector $\pi \in \Delta^{K-1}$ and fail when partial reads cannot be uniquely assigned to full-length combinations.
- **The Differentiable Architecture:**
  Factorize the isoform probability distribution $\pi_g(t)$ as a **differentiable autoregressive transition graph along the $5' \to 3'$ transcript architecture**:
  $$\pi_{gk}(\phi, t) = p_\phi(\text{TSS}_k \mid t) \prod_{m=1}^{M} p_\phi\!\left(\text{Exon}_{m,k} \;\middle|\; \text{TSS}_k, \text{Exon}_{<m,k}, x_{\text{RBP}}(t)\right) \, p_\phi\!\left(\text{PAS}_k \;\middle|\; \text{upstream}_k, x_{\text{RBP}}(t)\right).$$
  When a $5'$-truncated read spans only Exons $3 \to 5$, the likelihood **exact-marginalizes over the missing $5'$ prefix ($1 \to 2$)** in closed form while using the read to learn downstream conditional dependencies $p(\text{Exon}_4 \mid \text{Exon}_3)$.
- **Why It Is *Science* / *Nature* Caliber:**
  - Transforms truncated long reads into an engine for mapping **intramolecular allostery and co-transcriptional splicing coordination** across cell fate transitions—quantifying mutual information between promoter choice, distant exon inclusion, and $3'$ UTR selection across the human transcriptome.

---

## Summary Roadmap: From Class Project (Dec 10) to Flagship Paper

```mermaid
flowchart TD
    subgraph ClassProject["Phase 1: Differentiable Programming Class Project (Now – Dec 10)"]
        P1["1. Build Differentiable Read-to-Isoform Layer a_srk(θ)<br/>(Splice-Junction Indels/Clips + Exon Error + 5'/3' Truncation Physics)"]
        P2["2. Couple with Implicitly Differentiated EM (src/read2iso/em.py)<br/>(3×3 KKT Implicit Function Theorem backward pass)"]
        P3["3. Run 5-Row M6 Ablation + Temporal Switch Recovery<br/>(Close the 0.0448 → 0.0208 AE gap & 0.841 → 0.956 switch recall gap;<br/>demonstrate trajectories on GSE245324 Days 0, 3, 5)"]
        P1 --> P2 --> P3
    end

    subgraph JournalScaleUp["Phase 2: Post-Course Journal Expansion (After Dec 10)"]
        J1["Option A (Nature Genetics):<br/>Replace flat prior on π with cis-Sequence + trans-RBP Encoder<br/>& validate on phased allele-specific sQTL / rare-variant long reads"]
        J2["Option B (Nature / Science):<br/>Couple with Biophysical Splicing-Synthesis vs. NMD-Decay ODE<br/>to decompose developmental switches into splicing vs. stability"]
        J3["Option C (Nature Methods):<br/>Expand a_srk(θ) into Sequence-Dependent RT/Pore Hazard Model<br/>self-calibrated via Implicit EM across ONT cDNA, dRNA & PacBio SIRVs"]
    end

    P3 --> J1
    P3 --> J2
    P3 --> J3
```

### Immediate Next Step When You Are Ready to Implement
1. **Extract per-alignment biological features** `(x_junc, x_body, x_span)` from the existing BAMs in `data/m6/obs/main_seed0/aln/` and exon tables in `reports/m6-gene-set.tsv` + `data/gse245324/GSE245324_ONT_annotation.gff.gz`.
2. **Implement `DifferentiableObservationLayer` and `ImplicitEM`** in a new module `src/read2iso/diff_obs.py` (with finite-difference gradient verification matching your M4/M5 standards).
3. **Run the 5-row ablation script** on `main_seed0` and `alt_seed0` to generate your headline table and temporal switch recovery plots.
