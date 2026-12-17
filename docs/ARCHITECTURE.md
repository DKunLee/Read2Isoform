# Architecture (`SeqCoordODE` & `read2iso-Cell`)

This document summarizes the modular architecture of `Read2Isoform`: the core read-space foundation and primary **`SeqCoordODE`** trajectory/coordination model (`src/read2iso/*.py` and `src/read2iso/forecast/`), followed by the **`read2iso-Cell`** five-stage causal virtual-cell extension (`src/read2iso/stage1r/` through `src/read2iso/stage5/`). For the complete scientific narrative, empirical benchmarks, and interactive figures, see https://dkunlee.github.io/read2iso-report/.

## 1. Core Model: Read-Space Foundation & `SeqCoordODE` (`src/read2iso/*.py`, `forecast/`)

The top-level `src/read2iso/` modules establish the canonical read-level representation, mathematical invariants, and primary **`SeqCoordODE`** forecasting architecture:

- **`likelihoods.py`**: Canonical sparse per-read compatibility matrix $a_{srk} = p(r \mid k)$ stored as float64 CSR (`ReadLikelihoods`), supporting both $K$-isoform and $(K+1)$-column `UNK` formulations without equivalence-class collapsing.
- **`observation.py`**: Streaming `minimap2` BAM parser implementing `Oarfish`-compatible Stage-1 alignment scoring, training-only Stage-2 logistic coverage modeling (`CoverageModel`), count-scaled `UNK` pooling ($a_{r,\text{UNK}}$), Protocol Mode P1 fallback, and deterministic `SHA-256(qname)` read-level splitting.
- **`tokenizer.py`**: Two-level hybrid `SplicingTokenizer` mapping isoform proportions into centered binary splicing-site coordinates $(\tilde{h}_m, J_{m,m'})$ with full-rank active-pair masks $\mathcal{P}_g$ and exact $2\times 2$ dyadic adapters ($\tilde{L}\tilde{L}^{-1} = I_3$), falling back seamlessly to `isoform_level` + `UNK` representation.
- **`em.py`, `joint.py`, `temporal.py`, `twostage.py`, `restarts.py`, `benchmark.py`, `simulate.py`, `trajectories.py`, `switches.py`, `readsim.py`, `baseline.py`**: KKT-verified per-sample EM, scale-free float64 L-BFGS joint optimization (`replicate_sharing`, `spline`, `gp`), synthetic read/likelihood simulators, and `benchmark.source_hash()` integrity locking.
- **`forecast/model.py`, `cellstate.py`, `features.py`, `baselines.py`, `layerb.py`, `fiveday.py`, `evaluate.py`**: The primary **`SeqCoordODE`** model and evaluation stack:
  - `MotifScannerEncoder` & sequence/annotation feature builders (`tier0a`, `tier0b_lean`, full).
  - `CellStateNODE`: low-dimensional continuous-time global cell-state latent ODE driving developmental dynamics.
  - `SeqCoordODE`: contractive, isoform-label-swap-equivariant continuous-time ODE over hybrid $(\tilde{h}, J)$ / isoform + `UNK` coordinates (`torchdiffeq` adaptive solvers with tight-solver stability verification).
  - `SeqDirectSpline` (`B2`), persistence (`B0`/`B1`), feature ablations (`A1`/`A2`), `SpanTruncationModel` (`testbed A`), `Layer B` read-space `2×2` coupling analysis (`layerb.py`), and the 5-day `GSE245323` RSEM crosswalk loader (`fiveday.py`, also reused by Stage 4B).

## 2. Extended Work: Five-Stage `read2iso-Cell` Pipeline (`stage1r/` → `stage5/`)

Built directly on top of the frozen `read2iso` core, `read2iso-Cell` extends isoform dynamics into causal perturbation prediction, structural proteoform rewiring, 30-day closed-loop kinetics, and prospective therapeutic screening:

### Stage 1R — Platform-Invariant Read-Space Engine (`src/read2iso/stage1r/`)
- **`bench.py`, `ingest.py`, `store.py`**: Leak-free `IsoPerturbBench` accession/split registry synchronized across held-out chromosomes (`chr8, chr9, chr18`) and reporting genes, plus compact `.npz` shard storage.
- **`observation_v2.py`, `capture_v2.py`, `calibration_eval.py`**: Unified `spearfish` + `Oarfish` read ingestion, RT template-switching / internal poly(A) artifact filtering, Hierarchical Empirical-Bayes capture calibration (6-feature sequence prior + shrunk per-transcript residual fitted strictly on `train` splits), and collapse-proof regularized Phase-2 EM.
- **`tokenizer_v2.py`**: `Mode B` cryptic-exon graph expansion with `< 1e-15` label-swap equivariance, cross-catalog `IsoMatch` intron-chain harmonization, and gene-level design-matrix condition number ($\kappa_{\text{design}}$) / $\ker G$ identifiability tagging.

### Stage 2 — Residual `cis × trans` Perturbation Engine (`src/read2iso/stage2/`)
- **`guards.py`**: Programmatic license and split firewall enforcing open-weight-only training backbones (`CellGemma` Apache-2.0, `Flashzoi` MIT) and blocking evaluation-only APIs (`AlphaGenome`, `AlphaGenome Atlas`, `AlphaFold 3`) from training.
- **`backbones.py`, `model.py`, `features.py`, `data.py`, `train.py`, `lora_train.py`, `encode_perturb.py`**: `IsoGemmaCisTrans` combining `CellGemma E4B` LoRA trans-perturbation encoding with `Flashzoi` layer-wise FiLM cis-conditioning and a swap-equivariant residual $(\Delta\tilde{\mathbf{h}}, \Delta J, \Delta\text{UNK})$ decoder trained under identifiability-gated `Layer B` read NLL.
- **`rebuild_corpus.py`, `retrieval_v2.py`, `baselines.py`, `eval_gs2.py`, `eval_gs2_v2.py`**: `IsoGemma-CisTrans v2` with `SignedDualKernelRetriever` (combining `Axis C`, signed `K_iso`, and `CellGemma` cosine similarity), orthogonal `{P_B, P_pair, P_perp}` Evidence-Dropout decoding, and single-touch `Gate G-S2` evaluation.

### Stage 3 — Structural Proteome & Isoform-Rewired Interactome (`src/read2iso/stage3/`)
- **`proteoform.py`, `domains_idr.py`**: Deterministic ORF / PTC-NMD / uORF / 3′-APA mapper linked to `UniProt`, `InterPro`, `AlphaFold DB` pLDDT/PAE rigid domains, and `HPA` localization, with strict IDR & protein–RNA `ipTM` safety filtering for `Boltz-2`.
- **`ppi_rewire.py`, `feedback.py`, `eval_gs3.py`**: Leak-free `STRING v12` (`experimental + database ≥ 0.7`) isoform-rewired PPI kernel `K_iso`, closed-form `Zo1IsoOperator`, cross-fit PAVA selective reliability head, and `Gate G-S3` evaluation.

### Stage 4 — Kinetics & Closed-Loop Self-Rewiring Virtual Cell (`src/read2iso/stage4/`)
- **`kinetics_data.py`, `synthesis_decay.py`, `amplitude.py`, `eval_gs4a.py` (Stage 4A)**: `NanoNASC-seq` single-cell 4sU synthesis-vs-decay calibration, `ChronosPositionalCNN` 5′/3′-UTR decay modeling, NMD/exosome directional refinement, and control-only James-Stein / Wiener cross-context amplitude calibration.
- **`closed_loop_ode.py`, `signed_feedback.py`, `population_decoder.py`, `eval_gs4.py` (Stage 4B)**: Stiff-safe `ETD2RK` (`phi_1`/`phi_2` Taylor-guarded) `0–720 h` closed-loop coupled mRNA–protein–isoform rollout, grouped cross-fit signed `K_iso` feedback with structural availability $q(P)$, and an exact mean-preserving nonnegative abundance-space single-cell population decoder.

### Stage 5 — Frozen-$\psi$ Therapeutic Design & Formal Verification (`src/read2iso/stage5/`, `proofs/`)
- **Track 5A — Steric-Blocking ASOs (`cis_adapter.py`, `steric_planner.py`, `reliability.py`, `safety.py`, `eval_gs5a.py`)**: Flux-conserving frozen-$\psi$ steric blockade adapter, constrained candidate planner, two-stage label-free reliability abstention gate, and public multi-tissue off-target screening (`GTEx`, `gnomAD`, `HPA`, `GENCODE v44`).
- **Track 5B-1 — CAR-T Membrane-Isoform Switches (`membrane_topology.py`, `cart_safety.py`, `eval_gs5b.py`, `proofs/m18b_stage5b_topology.lean`)**: Oriented membrane-topology switch engine ($\Phi_{\text{orient}}$, $E_{\text{surf}}$, $D_{\text{sol}}$, $A_{\text{eff}}$) with explicit `GPI`/`UNKNOWN` abstention, disaggregated `GTEx v10` / `HPA` / `OpenTargets` safety cards (`scalar_collapse_forbidden = True`), and `74` machine-checked Lean 4.36.0 + Mathlib4 theorems.

## 3. Verification & Evaluation Discipline

- **Split Hygiene**: Held-out chromosomes `chr8`, `chr9`, `chr18` and locked `M02` reporting genes are excluded across all `SeqCoordODE` and `read2iso-Cell` training, calibration, and feature-fitting pipelines.
- **Single-Touch Gate Receipts**: Final test evaluations write SHA-256-sealed JSON receipts (`reports/m*-receipt.json`, `reports/m*-report.json`) that refuse silent overwrites.
- **Formal & Automated Checks**: Every stage includes typed `.pyi` public interface stubs, blind contract tests under `test/`, and (for Stage 5B) machine-checked Lean 4 proofs under `proofs/`.
