# Third-Party Models, Tools, and Data Sources

`Read2Isoform` (`SeqCoordODE` and the `read2iso-Cell` extension) is released under the Apache License 2.0.
When reproducing experiments or downloading external datasets/models, users must comply
with the respective upstream licenses and terms of use listed below.

## Open-Weight Pretrained Models (Training & Inference)

- **CellGemma (`google/cellgemma-e4b`)**: Apache License 2.0
- **Flashzoi (`johahi/flashzoi-replicate-0`)**: MIT License
- **Boltz-2**: MIT License

> **Evaluation-Only License Boundary:** `AlphaGenome` / `AlphaGenome Atlas` AVI outputs and
> `AlphaFold 3` are strictly excluded from model training and feature pipelines (enforced
> programmatically via `src/read2iso/stage2/guards.py` and Stage 5 AST audits).

## Bioinformatics Tools (`environment.yml`)

- **minimap2** (2.31), **samtools** (1.24), **gffread** (0.12.9), **oarfish** (0.11.0 / 0.13.0),
  **spearfish** (0.3.2), **sratoolkit** (3.4.1).

## External Public Databases & Reference Annotations

Data queries and benchmark cohorts draw from the following public resources; no raw
third-party database dumps or copyrighted publications are redistributed in this repository:

- **ENCODE** (RBP knockdown RNA-seq / eCLIP), **NCBI GEO / SRA** (`GSE245324`, `GSE245323`,
  `GSE204845`, `GSE268768`, `LongBench`, `Longcell`, `NanoNASC-seq`, `Xu et al. 2026`, `Schubert et al. 2026`)
- **GENCODE** (`GRCh38` v28 / v32 / v44) & **Ensembl** (https://www.ensembl.org/info/about/legal/disclaimer.html)
- **GTEx Portal v10** (https://gtexportal.org/home/license)
- **gnomAD** (https://gnomad.broadinstitute.org/terms)
- **Human Protein Atlas (HPA)** (https://www.proteinatlas.org/about/licence)
- **Open Targets Platform** (https://platform-docs.opentargets.org/licence)
- **UniProtKB / InterPro / AlphaFold Protein Structure Database (AFDB)** (CC BY 4.0)
- **STRING v12** (CC BY 4.0 — experimental and curated database channels only)
- **Europe PMC / PubMed** (literature provenance metadata)
