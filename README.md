# Read2Isoform (`SeqCoordODE` & `read2iso-Cell`)

**From sequencing reads to isoform-level splicing coordination, continuous-time trajectory forecasting (`SeqCoordODE`), and extended differentiable virtual-cell modeling (`read2iso-Cell`).**

> **Written Research Report & Interactive Figures:** https://dkunlee.github.io/read2iso-report/

`Read2Isoform` (`read2iso`) is anchored by **`SeqCoordODE`**, a contractive, sequence-conditioned neural ODE for continuous-time RNA isoform trajectory forecasting and read-space splicing coordination built directly on per-read compatibility likelihoods (`ReadLikelihoods`), `Oarfish`-compatible observation modeling, and a hybrid `(h̃, J)` + `UNK` splicing tokenizer. Building on that frozen foundation, the repository also includes the completed **`read2iso-Cell`** extension (`Stages 1R → 5B`), which extends the framework from platform-invariant long/short-read calibration to causal `cis × trans` perturbation modeling, structural isoform-rewired interactomes, 30-day closed-loop kinetics, and prospective therapeutic screening.

---

## Core Model: `SeqCoordODE` (`src/read2iso/*.py`, `src/read2iso/forecast/`)

`SeqCoordODE` models isoform-proportion dynamics directly from read-level likelihoods and sequence/annotation features without collapsing read ambiguity into fixed point estimates:

```mermaid
flowchart LR
    R["Raw Long/Short Reads<br/>ReadLikelihoods (a_srk)<br/>& Oarfish-Compatible Obs."]
    T["Hybrid SplicingTokenizer<br/>Site (h̃, J) + Isoform + UNK<br/>Exact 2×2 Dyadic Adapter"]
    F["MotifScannerEncoder<br/>& CellStateNODE<br/>(Sequence + Global State)"]
    ODE["SeqCoordODE<br/>Contractive Neural ODE<br/>(Swap-Equivariant Flow)"]
    OUT["Forecasted π(t) & UNK(t)<br/>Layer A / 5-Day / Layer B<br/>Read-Space 2×2 Coordination"]

    R --> T --> F --> ODE --> OUT
```

### Verified Headline Results (`M10` One-Shot Confirmation)

| Component | Scope | Verified Outcome |
| :--- | :--- | :--- |
| **Part I: Read-Space Replicate Sharing** | `25` untouched synthetic datasets (`data/test/m5/`) | **`H1` / `H4` Supported, `H2` Comparable**: `replicate_sharing` cuts Gene AE vs. per-sample EM by **`-0.0481`** (`[-0.0502, -0.0459]`) with `<= 1.67%` harm rate and **`+0.0213`** higher switch recall; deterministic `benchmark.source_hash()` (`2ad00cd6...`). |
| **Part II-A: `SeqCoordODE` Out-of-Chromosome Confirmation (`Layer A`)** | `325` untouched genes (`chr8, 9, 18` + `M02 reporting`; `438,922` Day-3/5 ONT reads, `GSE245324`) | **`G1` / `G3` / `G4` PASS; `G2` FAIL**: Locked `SeqCoordODE_tier0b_lean` closes **`31.39%`** LL gap (`86.90%` direction accuracy), beating persistence `B0`/`B1` (`0.0%`/`3.02%`), feature-free `A1` (`16.74%`), and shuffled `A2` (`27.03%`), with exact `0.0` label-swap error, `2.33e-7` tight-solver drift, `S3` hidden-isoform recovery `r = 0.9062`, and `82.07%` `SQANTI3` `Artifact` `UNK` decomposition — while honestly trailing simpler direct spline `B2` (`32.11%`). |
| **Part II-B: 5-Day Time-Series Confirmation (`GSE245323`)** | `273` untouched mapped genes (`10.95M` expected counts, Days `1, 2, 3, 5`) | `SeqCoordODE_tier0b_lean` closes **`9.62%`** on held-out Day 2 and **`14.66%`** across 4 horizons (strictly beating `B1`), while direct `B2-4day` (`17.08%`) outperforms finite-$\kappa$ ODE on bulk 5-day RSEM time series. |
| **Part II-C: `Layer B` Read Space & `2×2` Coordination** | `36` confirmation panel genes + untouched *HNRNPH3* (`ENSG00000096746.17`) | `stage2_p2` matches `Oarfish stage2` at `r = 0.99953` (median `|Δ| = 0.00159`); physical bridging reads (`5,215 / 8,598 = 60.65%`) identify strong positive `2×2` splicing coupling in *HNRNPH3* ($\hat{J} = +0.5234$, `+31.30` nats over independence, `ker G = 0`). |

---

## Extended Work: `read2iso-Cell` (`Stages 1R → 5B`)

Motivated by `SeqCoordODE`'s read-space domain-shift and bulk-regularization findings, **`read2iso-Cell`** extends the frozen `read2iso` core into a 5-stage causal, biophysically grounded virtual-cell pipeline:

```mermaid
flowchart LR
    S1["Stage 1R<br/>Platform-Invariant Read Space<br/>(stage1r/)"]
    S2["Stage 2<br/>IsoGemma-CisTrans v2<br/>(stage2/)"]
    S3["Stage 3<br/>Iso2Struct-PPI<br/>(stage3/)"]
    S4["Stage 4<br/>Kinetics & Closed-Loop ODE<br/>(stage4/)"]
    S5["Stage 5<br/>Therapeutic Design & Safety<br/>(stage5/ + proofs/)"]

    S1 -->|"Calibrated π, Mode B (h̃, J), κ_design"| S2
    S2 -->|"Residual Δπ̂, dual-kernel retrieval"| S3
    S3 -->|"Isoform-rewired K_iso, ORF/NMD, domains"| S4
    S4 -->|"Frozen-ψ ETD2RK 0–30d rollout & sc decoder"| S5
```

| Stage | Package | Core Capability | Headline Verified Result |
| :--- | :--- | :--- | :--- |
| **Stage 1R** | `src/read2iso/stage1r/` | Hierarchical Empirical-Bayes capture calibration (`capture_v2.py`), collapse-proof regularized EM, `Mode B` cryptic-exon expansion, `IsoMatch`, `κ_design`/`ker G` identifiability tagging, and `IsoPerturbBench` manifest | `6/6` zero-shot OOD `Schubert` reps `< 0.020` MAE (`0.0123–0.0139`, `r = 0.969–0.975`); `0` EM collapses across `23,813` gene-samples; `100%` honest `ker G` flagging |
| **Stage 2** | `src/read2iso/stage2/` | `IsoGemma-CisTrans v2`: open-weight `CellGemma E4B` (`Apache-2.0`) LoRA + `Flashzoi` (`MIT`) FiLM trunk + `SignedDualKernelRetriever` + swap-equivariant `{P_B, P_pair, P_perp}` decoder | `4/4` `val` sub-gates PASS (`+5.75%` REC); `+8.38%` REC on `HepG2 Unseen_p`; beats `Zo1` & `Perturbed Mean` on Systema `Pearson Δ_pert` in `3/3` test regimes; `3.05e-16` swap error |
| **Stage 3** | `src/read2iso/stage3/` | `Iso2Struct-PPI`: deterministic ORF/EJC-NMD + `UniProt`/`InterPro`/`AFDB`/`HPA`/`Boltz-2` isoform-rewired `STRING v12` (`exp+db ≥ 0.7`) PPI graph + `Zo1IsoOperator` + PAVA reliability head | `95.60%` EJC-NMD accuracy (`0.8815` F1); `99.35%` IDR safety on `1,987` UniProt entries; `+5.07 pp` (`CI > 0`) MS proteoform concordance over RNA-only on `Xu et al. 2026` |
| **Stage 4** | `src/read2iso/stage4/` | `NanoNASC-seq` synthesis vs. decay + `ChronosPositionalCNN` UTR decay + control-only Wiener amplitude calibration + stiff-safe `ETD2RK` 0–30 day closed-loop ODE + signed `K_iso` feedback + mean-preserving nonnegative single-cell population decoder | **10/10 sub-gates PASS** (`5/5` `G-S4A` + `5/5` `G-S4`): `9.90×` faster than `Radau` (`rel_l2 ≤ 5e-6`), pooled test `+2.34%` REC / Systema `+0.1881`, `Longcell` `30,858`-cell mean error `3.55e-15` |
| **Stage 5** | `src/read2iso/stage5/`, `proofs/` | **Track 5A**: frozen-$\psi$ flux-conserving steric-blocking ASO planner, two-stage reliability abstention, multi-tissue off-target safety (`GTEx`/`gnomAD`/`HPA`). **Track 5B-1**: CAR-T oriented membrane-isoform switches (`Φ_orient`, `E_surf`, `D_sol`, `A_eff`, explicit `GPI` abstention) + disaggregated safety cards + **74 Lean 4 + Mathlib4 theorems** | **5A (`4/5` PASS)**: `9.69×` speedup, `0` ineligible off-targets retained; honest zero-shot blind wet-lab transfer fail (`G-S5A.3`). **5B (`2/3` PASS)**: `1.0000` clinical CAR-T epitope & decoy AUROC (`G-S5B.2`), `74` Lean 4 theorems verified; honest steady-state surfaceome parity fail (`G-S5B.1`) |

For full scientific motivation, derivations, negative findings, and interactive visualizations, see the **[written project report](https://dkunlee.github.io/read2iso-report/)** and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Installation

### Python Package (CPU / Local Development & Tests)

Requires Python `>= 3.12`.

```bash
git clone https://github.com/DKunLee/Read2Isoform.git
cd Read2Isoform
pip install -e ".[dev]"
```

### Full Bioinformatics Environment (Conda / Bioconda)

To run alignment and real-read quantification workflows (`minimap2`, `samtools`, `gffread`, `oarfish`):

```bash
conda env create -f environment.yml
conda activate read2iso
```

For GPU LoRA training in the Stage 2 `read2iso-Cell` extension (`google/cellgemma-e4b`, `johahi/flashzoi-replicate-0`), install optional GPU dependencies:

```bash
pip install -e ".[gpu]"
```

---

## Quick Verification

Run the linter and full automated test suite from the repository root:

```bash
ruff check .
pytest
```

> Note: Tests that inspect raw `GSE245324` annotation files automatically skip when `data/` is absent; all unit, invariant, mathematical-contract, and synthetic end-to-end tests for both `SeqCoordODE` and `read2iso-Cell` execute without external downloads.

---

## Repository Structure

```text
Read2Isoform/
├── src/read2iso/          # Core read-space library (14 frozen root modules) + SeqCoordODE (forecast/)
│                          # + extended read2iso-Cell pipeline (stage1r/..stage5/)
├── proofs/                # Formal Lean 4 + Mathlib4 proofs (m18b_stage5b_topology.lean)
├── scripts/               # SeqCoordODE (m7–m9) and read2iso-Cell (m11–m18b) CLIs
├── configs/               # Reproducible TOML configs for SeqCoordODE (m7–m9) & read2iso-Cell (m11–m18b)
├── reports/               # M10 confirmation reports, figures, benchmark manifests, and SHA-256 gate receipts
├── test/                  # Automated pytest suite across core, SeqCoordODE, and Stages 1R–5B
├── docs/                  # Architecture overview and dataset reproduction guide
├── pyproject.toml         # Package metadata, pytest, and ruff settings
├── environment.yml        # Pinned Conda/Bioconda environment
├── THIRD_PARTY_NOTICES.md # Upstream model and public-database license attributions
├── CITATION.cff           # Citation metadata
└── LICENSE                # Apache License 2.0
```

Large raw sequencing datasets (`data/`) and trained model checkpoints (`results/`) are intentionally excluded from Git. See [docs/REPRODUCING.md](docs/REPRODUCING.md) and [reports/m11-isoperturbbench-manifest.json](reports/m11-isoperturbbench-manifest.json) for public dataset accessions and reproduction commands.

---

## License & Governance

- **Code:** Licensed under the [Apache License 2.0](LICENSE).
- **Upstream Models & Databases:** See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). `AlphaGenome` / `AlphaGenome Atlas` and `AlphaFold 3` are strictly barred from training inputs (`src/read2iso/stage2/guards.py`).

## Citation

If you use `SeqCoordODE` or the `read2iso-Cell` extension in your research, please cite via [CITATION.cff](CITATION.cff) or:

```bibtex
@software{lee2026read2isoform,
  author  = {Lee, Dongkun},
  title   = {Read2Isoform: SeqCoordODE and read2iso-Cell for Isoform Splicing Dynamics},
  year    = {2026},
  url     = {https://github.com/DKunLee/Read2Isoform},
  note    = {Written report: https://dkunlee.github.io/read2iso-report/}
}
```
