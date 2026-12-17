# Reproducing Benchmarks & Experiments

Raw sequencing reads, alignments, external database caches (`data/`), and trained checkpoints (`results/`) are excluded from Git to keep `Read2Isoform` lightweight. Every public dataset accession, split assignment, and evaluation receipt is recorded under `reports/` and `configs/`.

## 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate read2iso
```

Verify the clean installation:

```bash
ruff check .
pytest
```

## 2. Public Dataset Accessions (`IsoPerturbBench`)

The full SHA-256-verified registry of public cohorts and leak-free split assignments lives in:
- [`reports/m11-isoperturbbench-manifest.json`](../reports/m11-isoperturbbench-manifest.json)
- [`reports/m12-isoperturbbench-v1-manifest.json`](../reports/m12-isoperturbbench-v1-manifest.json)

Key public cohorts used across Stages 1R–5B:
- **Long-Read Calibration & Time Series**: `GSE245324` (ONT direct-cDNA neuronal differentiation), `GSE245323` (5-day differentiation RSEM), `LongBench` (ONT cDNA / dRNA / PacBio Kinnex + Sequins), `Schubert et al. 2026` (Fragile X + isogenic *FMR1* rescue).
- **Perturbation & Single-Cell Isoform Corpora**: ENCODE RBP knockdown RNA-seq (`HepG2` train/val, strictly disjoint `K562` + `TARDBP`/`SF3B4` test), `Longcell` Jurkat single-cell splicing perturbations, `Xu et al. 2026` iPSC cortical neuron maturation + MS proteomics.
- **Kinetics & Decay**: `NanoNASC-seq` (4sU single-cell nascent long-read kinetics), `GSE268768` (K562 Actinomycin D decay), `Chronos` 5′/3′-UTR stability benchmarks.
- **Therapeutic Validation & Safety (Stage 5)**: `Lim 2020` & `Keuss 2026` *UNC13A* ASO benchmarks, `GSE204845` (`MDS02A`/`MDS02B`/`MDS03` CITE-seq), `GTEx v10`, `gnomAD`, `Human Protein Atlas`, `Open Targets`, `STRING v12` (`exp+db ≥ 0.7`), `UniProtKB`, `InterPro`, `AlphaFold DB`, `GENCODE v44`.

## 3. Stage-by-Stage CLI Entry Points

All scripts live in `scripts/` and take a TOML config from `configs/`:

| Stage | Scripts | Configs | Canonical Output Reports |
| :--- | :--- | :--- | :--- |
| **Stage 1R** | `m11_curate_bench.py`, `m11_validate_obs_v2.py`, `m11_validate_tok_v2.py`, `m12_ingest_cohorts.py`, `m12_build_store.py`, `m12_run_gate_gs1r.py`, `m125_run_gate_gs1r.py` | `m11_*.toml`, `m12_*.toml`, `m125_gate_gs1r.toml` | `reports/m11-isoperturbbench-manifest.json`, `reports/m12-gate-gs1r-report.json`, `reports/m125-gate-gs1r-report.json` |
| **Stage 2** | `m13_smoke_train.py`, `m13_verify_checkpoints.py`, `m14_*.py`, `m145_*.py`, `m146_build_aligned_corpus.py`, `m146_train_stage2d.py`, `m146_eval_gate_gs2_v2.py` | `m13_stage2a.toml`, `m14_stage2b.toml`, `m145_stage2c.toml`, `m146_stage2d.toml` | `reports/m13-stage2a-smoke-report.json`, `reports/m14*-gate-gs2*.json` |
| **Stage 3** | `m15_build_stage3_bundle.py`, `m15_eval_gate_gs3.py` | `m15_stage3_ppi.toml` | `reports/m15-gate-gs3-report.json` |
| **Stage 4A & 4B** | `m16_build_kinetics_bundle.py`, `m16_fit_and_eval_gs4a.py`, `m17_fit_and_eval_gs4.py` | `m16_stage4a.toml`, `m17_stage4b.toml` | `reports/m16-gate-gs4a-report.json`, `reports/m17-gate-gs4-report.json` |
| **Stage 5A & 5B** | `m18a_eval_gs5a.py`, `m18b_build_blind_vault.py`, `m18b_eval_gs5b.py` | `m18a_stage5a.toml`, `m18b_stage5b.toml` | `reports/m18a-gate-gs5a-report.json`, `reports/m18b-gate-gs5b-report.json` |

## 4. Verifying the Lean 4 Formal Proofs

If you have Lean 4 (`4.36.0`) and Mathlib4 installed in a Lake workspace:

```bash
lake env lean proofs/m18b_stage5b_topology.lean
```

`scripts/m18b_eval_gs5b.py` automatically detects `lake`/`lean` on `PATH` (or an external verifier via `READ2ISO_LEAN_VERIFIER`).
