# Read2Isoform (`read2iso-Cell`)

**From sequencing reads to causal, biophysically grounded RNA isoform dynamics and therapeutic design.**

> **Written Research Report & Interactive Figures:** https://dkunlee.github.io/read2iso-report/

`Read2Isoform` (`read2iso` / `read2iso-Cell`) is a 5-stage differentiable computational biology framework that connects raw long-read and short-read RNA alignments all the way through causal perturbation modeling, structural isoform-rewired interactomes, 30-day closed-loop kinetic simulation, and prospective therapeutic screening (steric-blocking ASOs and CAR-T membrane-isoform targets).

---

## Architecture Overview (`Stage 1R → Stage 5`)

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
| **Core & Part II** | `src/read2iso/*.py`, `forecast/` | Sparse `ReadLikelihoods` (`a_srk`), `Oarfish`-compatible `observation.py`, hybrid `(h̃, J)` + `UNK` `SplicingTokenizer`, and contractive `SeqCoordODE` | Deterministic `benchmark.source_hash()` (`2ad00cd6...`); `G1/G3/G4 PASS`; `82.07%` `Artifact` `UNK` decomposition |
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

For GPU LoRA training in Stage 2 (`google/cellgemma-e4b`, `johahi/flashzoi-replicate-0`), install optional GPU dependencies:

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

> Note: Tests that inspect raw `GSE245324` annotation files automatically skip when `data/` is absent; all unit, invariant, mathematical-contract, and synthetic end-to-end tests execute without external downloads.

---

## Repository Structure

```text
Read2Isoform/
├── src/read2iso/          # Core library (14 frozen root modules + forecast/ + stage1r/..stage5/)
├── proofs/                # Formal Lean 4 + Mathlib4 proofs (m18b_stage5b_topology.lean)
├── scripts/               # Stage 1R–5B data-build, training, and gate-evaluation CLIs
├── configs/               # Reproducible TOML configurations for Stages 1R–5B
├── reports/               # Benchmark manifests, single-touch SHA-256 gate receipts, TSVs, and figures
├── test/                  # Automated pytest suite across core and Stages 1R–5B
├── docs/                  # Clean architecture overview and dataset reproduction guide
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

If you use this codebase, please cite via [CITATION.cff](CITATION.cff) or:

```bibtex
@software{lee2026read2isoform,
  author  = {Lee, Dongkun},
  title   = {Read2Isoform: From Sequencing Reads to Causal Isoform Dynamics},
  year    = {2026},
  url     = {https://github.com/DKunLee/Read2Isoform},
  note    = {Written report: https://dkunlee.github.io/read2iso-report/}
}
```
