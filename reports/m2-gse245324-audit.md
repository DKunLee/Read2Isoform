# M2 — GSE245324 audit

Status: **done** — accepted by Dongkun on 2026-10-21 with corrections (§4b, §4c, §6, §7): **level A (Colab), provisional** (§7) and a 40-gene seeded shortlist (`reports/m2-shortlist.tsv`, §6).
Started 2026-10-21. Gate: 2026-10-23 (D9). Plan: `.harness/plans/roadmap/02-m2-gse245324-audit.md`.
Compute host: Colab (level A), per the 2026-10-21 G3 amendments (`.harness/plans/roadmap/decisions.md` §Amendments).

Labels: **Verified** = checked on 2026-10-21 against the source named in the row ·
**Inferred** = reasoned from verified facts (the reasoning is given) · **Unverified** = not yet
checked (what would check it is given).

Evidence files live in `.harness/plans/roadmap/evidence/`. The `.harness/scratch/` scripts named
below are gitignored; committed copies are in `evidence/m2-scripts/`.

| File | Produced by |
| --- | --- |
| `m2-series-matrix-excerpt.txt` | `python3 -I .harness/scratch/m2_geo_sample_table.py GSE245324_series_matrix.txt.gz GSE245323_series_matrix.txt.gz` |
| `m2-ena-filereport-PRJNA1027834.tsv` | `curl` of the ENA filereport API (URL in §3), unedited |
| `m2-ena-totals.txt` | `python3 -I .harness/scratch/m2_ena_totals.py <ena tsv> <excerpt>` |
| `m2-download-requests.txt` | `python3 -I .harness/scratch/m2_download_requests.py <totals>` |
| `m2-geo-downloads-sha256.txt` | `shasum -a 256` of the 4 downloaded GEO files |
| `m2-note-number-check.txt` | `python3 -I .harness/scratch/m2_check_note_numbers.py <totals> <this note>` |
| `m2-pilot-colab/` | first Colab pilot outputs (all transcripts counted) |
| `m2-sra-locator.json` | `curl` of the SRA Data Locator for all 9 runs, unedited |
| `m2-download-probe-colab/` | Colab download probe (`m2_pilot.py probe`) |
| `m2-feasibility.txt` | `python3 -I .harness/scratch/m2_feasibility.py <summary.json> <totals> <probe.json> <locator>` |
| `m2-pilot-isoform-colab/` | Colab pilot re-run, Isoform transcripts only (T3 under T1) |
| `m2-shortlist-run.txt` | `scripts/m2_shortlist.py select --seed 0 …` report (§6) |
| `m2-dtu-check.txt` | `python3 -I .harness/scratch/m2_dtu_check.py <dtu> <gff> <shortlist>` |
| `m2-counts-check.txt` | `python3 -I .harness/scratch/m2_counts_check.py <counts> <totals>` |

## Item summary

| # | Item | Answer | Label | Source |
| --- | --- | --- | --- | --- |
| 1 | Sample structure | 9 ONT samples, 3 replicates × days 0/3/5; matches PROPOSAL.md:181 | Verified | §1 |
| 1b | Other series members | SuperSeries GSE245325 also holds GSE245323: 24 Illumina RNA-seq samples, days 0/1/2/3/5 | Verified | §1b |
| 2 | Supplementary files | Counts, GFF annotation, isoform classification, DTU table (25.4 MiB total); **no transcript FASTA** | Verified | §2 |
| 3 | Raw reads | 9 MinION runs, 58,992,252 reads, 73.92 GiB fastq.gz; largest SRR26381926 = 10.83 GiB | Verified | §3 |
| 4a | Library type | ONT direct cDNA, SQK-DCS109, MinION R9.4.1 | Verified | §4 |
| 4b | Annotation from reads of all samples | Yes: Pinfish was run on full-length reads from all samples | Verified (wording); consequence Inferred | §4 |
| 4c | Counts use primary mappings only | Stated for the TPM values; the GEO count file is integer, ≤ reads per sample, but covers only 14–28% of deposited reads (a filtered subset) | Partly verified | §4 |
| 5 | Step 6 thresholds + seed | Recorded in §5 before eligibility; T1 = SQANTI3 Isoform only (Dongkun) | Recorded | §5 |
| 6 | Pilot and feasibility | Colab pilot run; disk 23.57 GiB, alignment 4.69 h, download 10.2 h (one file in 3 byte ranges) | Verified (measured), extrapolation Inferred | §6 |
| 7 | Fallback level | **A, on Colab, provisional** (all three G3 criteria pass; validated on the first full sample in M6) | Decided by Dongkun 2026-10-21 | §7 |
| 8 | Gene shortlist | 407 eligible → 40 drawn (seed 0), 20 tuning / 20 reporting; identical on rerun | Verified | §6 |

## 1. Sample table (GSE245324, ONT)

Source: series matrix `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245324/matrix/GSE245324_series_matrix.txt.gz`
(2,777 bytes, fetched 2026-10-21) → `m2-series-matrix-excerpt.txt` lines 15–26. Run accessions
joined from ENA (§3) on the SRX accession.

| GSM | Title | Day | Rep | Platform | Instrument | BioSample | SRX | Run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GSM7840882 | ONT-seq, NGN3m, day 0, rep 1 | 0 | 1 | GPL24106 | MinION | SAMN37809134 | SRX22088723 | SRR26381931 |
| GSM7840883 | ONT-seq, NGN3m, day 0, rep 2 | 0 | 2 | GPL24106 | MinION | SAMN37809133 | SRX22088724 | SRR26381930 |
| GSM7840884 | ONT-seq, NGN3m, day 0, rep 3 | 0 | 3 | GPL24106 | MinION | SAMN37809132 | SRX22088725 | SRR26381929 |
| GSM7840885 | ONT-seq, NGN3m, day 3, rep 1 | 3 | 1 | GPL24106 | MinION | SAMN37809131 | SRX22088726 | SRR26381928 |
| GSM7840886 | ONT-seq, NGN3m, day 3, rep 2 | 3 | 2 | GPL24106 | MinION | SAMN37809130 | SRX22088727 | SRR26381927 |
| GSM7840887 | ONT-seq, NGN3m, day 3, rep 3 | 3 | 3 | GPL24106 | MinION | SAMN37809129 | SRX22088728 | SRR26381926 |
| GSM7840888 | ONT-seq, NGN3m, day 5, rep 1 | 5 | 1 | GPL24106 | MinION | SAMN37809128 | SRX22088729 | SRR26381925 |
| GSM7840889 | ONT-seq, NGN3m, day 5, rep 2 | 5 | 2 | GPL24106 | MinION | SAMN37809127 | SRX22088730 | SRR26381924 |
| GSM7840890 | ONT-seq, NGN3m, day 5, rep 3 | 5 | 3 | GPL24106 | MinION | SAMN37809126 | SRX22088731 | SRR26381923 |

Comparison with PROPOSAL.md:181 ("three biological replicates each at days 0, 3, and 5"):
**matches** (Verified). The script prints `samples_per_time  Day 0: 3, Day 3: 3, Day 5: 3`
(excerpt line 16). ENA has exactly one run per SRX and no SRX outside this table
(`ena_srx_not_in_geo []`, `geo_srx_not_in_ena []`, `m2-ena-totals.txt`).

Series facts (Verified, excerpt lines 5–14 and the GEO SOFT record
`https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE245324&targ=self&form=text&view=quick`):
organism Homo sapiens; BioProject PRJNA1027834; PubMed 38755290; SubSeries of GSE245325.

Metadata notes (Verified as written in GEO; meaning Inferred):
- Every sample says `cell type: Adult dermal fibroblasts` next to `cell line: PGP1 iPSC line`.
  Inferred: this describes the iPSC line's origin, not the sequenced cells (NGN3-induced
  neurons). It does not affect the audit.
- The treatment protocol says samples were collected daily, D0–D5. Only days 0, 3, 5 were
  sequenced with ONT; days 1 and 2 exist only in the short-read series (§1b).
- "rep 1–3" is GEO's label. That the ONT replicates are *biological* replicates is stated in the
  paper (§4 source, Results "Nanopore sequencing directly unveils…", para 29) — Verified.

## 1b. SuperSeries and short-read members (recorded separately)

SuperSeries **GSE245325** (SOFT record, fetched 2026-10-21) lists two SubSeries:
GSE245324 (this ONT series) and **GSE245323** ("[RNA-Seq]").

GSE245323 (series matrix → `m2-series-matrix-excerpt.txt`, block from line 65), Verified:
- 24 samples, Illumina NovaSeq 6000 (GPL24676), KAPA RNA HyperPrep with RiboErase, paired-end.
- Per day: `Day 0: 5, Day 1: 5, Day 2: 5, Day 3: 4, Day 5: 5` (excerpt line 74). Replicate
  labels have gaps (day 3: reps 1, 2, 3, 5; day 5: reps 1, 2, 4, 5, 6).
- Quantified by the authors with RSEM on GENCODE 28 (data processing field).
- Supplementary: `GSE245323_RAW.tar` (117M), `GSE245323_RNA_differential_transcript_usage.csv.gz`
  (62M) — sizes from the directory listing (rounded), not requested.

Not used by M2. Possible later use (not decided): a denser time grid (5 days) for the
short-read side; out of scope per D5.

## 2. Supplementary files and download requests

Source: `https://ftp.ncbi.nlm.nih.gov/geo/series/GSE245nnn/GSE245324/suppl/` listing, exact sizes
from `curl -sSI` `Content-Length` (2026-10-21) → `m2-download-requests.txt`.

| File | Bytes | MiB | GEO description | Use in M2 |
| --- | --- | --- | --- | --- |
| GSE245324_ONT_raw_counts.csv.gz | 586,492 | 0.6 | Raw transcript counts from ONT-seq data | step 6 count threshold |
| GSE245324_ONT_annotation.gff.gz | 4,654,872 | 4.4 | Gene annotation file from ONT-seq data analysis | isoforms per gene; pilot transcriptome |
| GSE245324_ONT_isoform_classification.txt.gz | 8,632,525 | 8.2 | Classification of transcript isoforms | FSM/ISM/NIC/NNC per isoform (§4b option) |
| GSE245324_ONT_differential_transcript_usage.csv.gz | 12,772,634 | 12.2 | Differential transcript usage analysis | G17 overlap column only |

Total GEO supplementary: 26,646,523 bytes = 25.4 MiB (script). **No transcript FASTA** is
provided (Verified: the four files above are the complete listing). The pilot (step 4) needs
transcript sequences, so they must be built from the GFF and a genome. Proposed extra request:

| File | Bytes | MiB | Why |
| --- | --- | --- | --- |
| GRCh38.primary_assembly.genome.fa.gz (GENCODE release 32) | 844,691,642 | 805.6 | extract transcript sequences for the GFF |

URL: `https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/GRCh38.primary_assembly.genome.fa.gz`.
GEO states assembly GRCh38_p12; the paper compared to GENCODE 32 (§4). That primary-assembly
chromosome sequences are the same across GRCh38 patch releases is **Unverified** here (from
memory); the check is that every GFF seqid exists in the FASTA and transcript extraction
reports no out-of-range coordinates.

Also needed for the pilot: `gffread` (or an equivalent script) is **not** in `environment.yml`
(it lists minimap2 and samtools). Adding it changes the env — part of the pilot ask.

All requests together: 871,338,165 bytes = 831.0 MiB (script). Destination: `data/gse245324/`
(gitignored, `.gitignore:3`).

**Downloaded 2026-10-21** (Dongkun's OK; the four GEO files only, not the genome). Each file's
size equals the HEAD `Content-Length` above (`stat -f "%z"`), `gzip -tv` reports OK for all four,
and SHA-256 sums are in `evidence/m2-geo-downloads-sha256.txt`.

Format check (`python3 -I .harness/scratch/m2_geo_format_check.py <gff> <counts> <classification>`,
2026-10-21; format only, no eligibility computed), Verified:
- GFF: GTF-style attributes `transcript_id "TCONS_…"; gene_id "ENSG…"`; features transcript
  (50,468), exon (403,594), CDS (310,471); 35 seqids = `chr1–22, X, Y` plus 11 GL/KI scaffolds;
  source column reads `PacBio` (a SQANTI3 label, not the platform).
- Raw counts: columns `transcript_id, day0_1 … day5_3`; 49,557 rows, all present in the GFF;
  911 GFF transcripts have no row.
- Classification: SQANTI3 table, 50,468 rows, same ids as the GFF. `filter_result`:
  Isoform 30,441, **Artifact 20,027**. The GFF keeps the Artifact transcripts.

## 3. Raw reads (ENA)

Source: `https://www.ebi.ac.uk/ena/portal/api/filereport?accession=PRJNA1027834&result=read_run&fields=run_accession,experiment_accession,sample_accession,instrument_model,library_strategy,library_source,read_count,base_count,fastq_bytes,fastq_ftp,sra_bytes&format=tsv`
(HTTP 200, 2026-10-21; a first request with more fields returned HTTP 500 and was discarded).
Totals from `m2_ena_totals.py` → `m2-ena-totals.txt`. All 9 runs: MinION, one fastq.gz each,
library_strategy OTHER, source TRANSCRIPTOMIC.

| Run | Sample | Reads | Bases | fastq.gz bytes | GiB | Mean read length |
| --- | --- | --- | --- | --- | --- | --- |
| SRR26381931 | day 0 rep 1 | 8,457,775 | 9,461,428,399 | 10,045,151,806 | 9.355 | 1118.7 |
| SRR26381930 | day 0 rep 2 | 4,403,110 | 5,011,321,115 | 5,321,170,424 | 4.956 | 1138.1 |
| SRR26381929 | day 0 rep 3 | 6,624,070 | 8,650,799,222 | 9,264,008,978 | 8.628 | 1306.0 |
| SRR26381928 | day 3 rep 1 | 9,132,348 | 9,956,703,843 | 10,518,703,223 | 9.796 | 1090.3 |
| SRR26381927 | day 3 rep 2 | 7,554,048 | 10,462,166,782 | 11,127,304,773 | 10.363 | 1385.0 |
| SRR26381926 | day 3 rep 3 | 7,546,623 | 10,932,985,916 | 11,628,430,996 | 10.830 | 1448.7 |
| SRR26381925 | day 5 rep 1 | 4,698,996 | 5,812,272,538 | 6,102,168,750 | 5.683 | 1236.9 |
| SRR26381924 | day 5 rep 2 | 5,260,413 | 6,123,126,212 | 6,502,599,680 | 6.056 | 1164.0 |
| SRR26381923 | day 5 rep 3 | 5,314,869 | 8,357,789,163 | 8,860,548,615 | 8.252 | 1572.5 |

- **Total**: 58,992,252 reads; 74,768,593,190 bases; 79,370,087,245 fastq.gz bytes =
  **73.92 GiB** (79.37 GB).
- **Largest sample by bytes**: SRR26381926 (day 3 rep 3), **10.83 GiB**. Most reads:
  SRR26381928 (9,132,348). Fewest reads: SRR26381930 (4,403,110).
- A ≤ 1 day raw download (D7/G3) needs a sustained **0.92 MB/s (7.3 Mbit/s)**
  (`m2-download-requests.txt`). The measured throughput comes from the pilot (step 4).

These are raw reads as deposited. Inferred: they are pre-Filtlong/Pychopper (ENA counts every
deposited read), so the reads the authors counted are a subset; the paper's primary mapping rates
(mean 0.729) apply to their Q>10 subset, not to these totals.

## 4. Study methods (Ulicevic et al., Mol Syst Biol 2024)

Paper record: Europe PMC `https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=EXT_ID:38755290%20AND%20SRC:MED&format=json`
→ "Uncovering the dynamics and consequences of RNA isoform changes during neuronal
differentiation.", Ulicevic J, …, Mayer A; Mol Syst Biol 20(7):767–798, 2024;
DOI 10.1038/s44320-024-00039-4; PMCID PMC11219738; open access. The GEO record links the same
PubMed ID (38755290). Full text: `https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11219738/fullTextXML`,
searched with `python3 -I .harness/scratch/m2_paper_grep.py <xml> DCS109 "direct cDNA" pinfish …`.
Paragraph numbers below are that script's indices.

These three questions came from Dongkun's review and were unverified before today.

### 4a. Library type — Verified
Methods › "ONT-seq library preparation and sequencing" (para 68): direct cDNA sequencing kit
SQK-DCS109, MinION, R9.4.1 FLO-MIN106 flow cells, 48–72 h runs. GEO's extract protocol says
the same (excerpt, `!Sample_extract_protocol_ch1`). So: ONT direct cDNA (not direct RNA, not
PCR-cDNA).

### 4b. Annotation assembled from reads of all samples — Verified
Methods › "Transcript isoform detection and quantification" (para 69); GEO's data processing
field describes the same steps in nearly the same words: Pinfish was applied to "full-length transcripts from all
samples"; the clusters were then compared to GENCODE 32 with GffCompare, and reads were aligned
to this "reference-corrected transcriptome" with minimap2 `-uf`.

```mermaid
flowchart LR
    Reads["Reads of all samples"] -->|"Pychopper full-length reads"| Pinfish["Pinfish de novo clusters"]
    Pinfish -->|"GffCompare vs GENCODE 32"| Annot["GEO annotation (GFF)"]
    Annot -->|"isoform set"| M7["M7 held-out fold"]
    Reads -->|"held-out sample is one of the 9"| M7
```

Consequence (Inferred from the above): in M7's leave-one-replicate-out test, the held-out
sample's own reads helped define the isoform set. An isoform supported mainly by that sample
can exist in the annotation only because of it, so the evaluation is not fully independent of
the held-out data. Size of the effect is unknown until the files are read. Options considered:
- (a) Accept and label the dependence in M7.
- (b) Restrict to genes whose isoforms are all SQANTI3 FSM. **This does not establish an
  independent reference** (correction from Dongkun's review, 2026-10-21): FSM means every splice
  junction matches a reference transcript, but transcript ends may differ (SQANTI3 categories,
  `https://github.com/ConesaLab/SQANTI3/wiki/SQANTI3-isoform-classification%3A-categories-and-subcategories`).
  Checked (`python3 -I .harness/scratch/m2_fsm_ends_check.py <shortlist> <classification>` →
  `evidence/m2-fsm-ends-check.txt`), Verified: the 19 shortlisted `all_fsm` genes have 50
  isoforms, all `full-splice_match`, and **all 50** have a non-zero `diff_to_TSS` or
  `diff_to_TTS`. Their ends were still set from these samples' reads, so (b) neither gives exact
  GENCODE matches nor removes the held-out-data dependence.
- (c) Rebuild the annotation per fold without the held-out sample (costly; needs all raw reads).

**Decision (Dongkun, 2026-10-21): (a).** For this descriptive case study (G23: verdicts come from
simulation only), the dependence is accepted and labeled in M7. `all_fsm` stays a descriptive
column only.

Partly checked: whether the GEO GFF is the post-GffCompare "reference-corrected" set the reads
were counted against. Its transcript ids are GffCompare-style `TCONS_…` and all 49,557 count-file
ids are in the GFF (§2 format check) — Verified; that the counts were made against exactly this
GFF is Inferred from that match.

### 4c. Processed counts use primary mappings only — partly verified
Para 69: TPM values were computed from read counts normalized with DESeq2, "counting only
primary mappings of the reads" (Verified for the TPM values). It also reports primary mapping
rates (mean 0.729, min 0.597, max 0.865).
- That `GSE245324_ONT_raw_counts.csv.gz` holds exactly those primary-mapping counts is
  **Inferred** (GEO calls it "Raw transcript counts" and describes no other counting), not
  stated. Checked after download (`python3 -I .harness/scratch/m2_counts_check.py <counts>
  <ena totals>` → `evidence/m2-counts-check.txt`), Verified: all values are integers and every
  sample's total is ≤ its run's deposited reads — consistent with one count per read — but the
  totals are only **0.1447–0.2773** of deposited reads (e.g. day0_1: 1,990,809 of 8,457,775).
  That is far below the paper's 0.597–0.865 primary mapping rates (of Q > 10 reads) and below the
  pilot's 0.55–0.69 counted share of raw prefix reads, so the file counts a filtered subset —
  likely full-length/quality-filtered reads (Inferred; the filter is not stated).
  T2 stays in author-count units (Dongkun's review, 2026-10-21): ≥ 50 author-reported counts,
  summed over the gene's retained Isoform transcripts, in every sample. The sample-wide 14–28%
  ratio does not establish a corresponding raw-read depth for any one gene, nor does it
  guarantee ≥ 50 usable reads per gene after M6's filtering. **Actual usable depth per gene is
  checked in M6.**
- Consequence (Inferred): the study's counts give each read to one isoform (its primary
  alignment), not EM-shared. Using them as "truth" or as a baseline would compare against
  winner-take-all assignment. In M2 they are used only for the expression threshold (§5), where
  this matters little.

## 5. Step 6 thresholds and seed (recorded before eligibility is computed, G17)

Recorded 2026-10-21. At this time no count file, annotation or read has been downloaded, so
nothing below was chosen by looking at results. Changing any value after step 6 runs needs a
dated entry here with the reason.

| ID | Criterion | Value | Data |
| --- | --- | --- | --- |
| T1 | Annotated isoforms per gene | 2 ≤ n ≤ 4 transcripts | GEO GFF, gene grouping as in the GFF |
| T2 | Minimum expression | gene count (sum of its isoforms) ≥ 50 in **each** of the 9 samples | GEO raw counts |
| T3 | Ambiguity | share of pilot reads aligning to > 1 of the gene's isoforms ≥ 0.20 | step 4 pilot |
| T3a | Pilot support for T3 | ≥ 30 pilot reads for the gene, pooled over the 3 pilot prefixes; fewer → ineligible (absent, not zero) | step 4 pilot |
| T4 | Optional (§4b-b, only if Dongkun agrees) | every isoform of the gene is FSM | classification file |
| S | Seed | `--seed 0` (numpy `default_rng(0)`) for the 40-gene draw and the 50/50 split | — |

T3 operational definition (fixed in `scripts/m2_pilot.py` before the pilot runs): alignments
are `minimap2 --eqx -N 100 -ax map-ont` to all 50,468 GFF transcripts (Oarfish's ONT
recommendation, README at `https://github.com/COMBINE-lab/oarfish`, read 2026-10-21). A read
counts for a gene if any primary or secondary alignment hits one of its transcripts; it is
ambiguous for that gene if those alignments hit ≥ 2 of the gene's transcripts. Supplementary
and unmapped records are ignored.

**T1 decided 2026-10-21 (Dongkun):** "T1 counts only transcripts with SQANTI3 filter_result ==
Isoform; keep all 50,468 in the alignment reference." Recorded before any eligibility was
computed. Note for G17: the pilot's ambiguity histogram (all transcripts, §6) had been seen
when this was chosen.

Definitions that follow from T1 (my implementation choices, recorded 2026-10-21 before
eligibility is computed; "a gene's isoforms" = its GFF transcripts with `filter_result ==
Isoform`, gene grouping = GFF `gene_id`):

| ID | Exact rule |
| --- | --- |
| T1 | 2 ≤ number of the gene's isoforms ≤ 4 |
| T2 | for each of the 9 sample columns of `GSE245324_ONT_raw_counts.csv.gz`, the sum over the gene's isoforms ≥ 50. An isoform with no row in the count file (911 GFF ids have none) counts as 0 — this can only exclude a gene, never admit one |
| T3, T3a | from a pilot re-run on the same three 100k-read prefixes, with hits restricted to Isoform transcripts: a read counts for a gene if it hits ≥ 1 of the gene's isoforms, and is ambiguous if it hits ≥ 2 of them; ≥ 30 such reads pooled, share ≥ 0.20. Hits on Artifact transcripts are ignored (they stay in the alignment reference) |
| T4 | not applied; reported as column `all_fsm` (every isoform `structural_category == full-splice_match`). Descriptive only: FSM matches junctions, not ends, so it is not an independent-reference proxy (§4b) |
| Overlap (G17) | column `ulicevic_dtu` only: the gene has ≥ 1 isoform with `isoform_switch_q_value < 0.05` and \|dIF\| ≥ 0.1 in a consecutive comparison (day0–day3 or day3–day5), the paper's cutoffs (Methods, DTU, para 62; ONT DTU "followed a similar procedure", para 73). DTU rows map to GFF genes via `isoform_id`, because the DTU table groups by gffcompare locus (`XLOC_…`), not by the GFF's `ENSG…` gene_id |
| Draw | if > 40 genes are eligible: 40 drawn without replacement, allocated to isoform-count strata (2, 3, 4) in proportion to stratum size (largest remainder; ties to the smaller count); within a stratum, genes sorted by id, then `numpy.random.default_rng(seed).choice` |
| Split | expression = mean over the 9 samples of the T2 sum; terciles by rank among the 40 selected; cells = isoform count × tercile; each cell's genes permuted by the same RNG, cells concatenated in sorted order, then assigned alternately tuning / reporting (20 / 20) |

Draw and split as in plan step 6 (stratified by isoform count; split by isoform count ×
expression tercile, G30). The G17 overlap column uses the DTU table.

Why these values: T2 keeps every sample in the leave-one-replicate-out test with enough reads
for a proportion estimate at every time point; T3 keeps genes where read assignment is actually
uncertain, which is where a temporal prior can matter; T3a stops a share from a handful of
reads deciding eligibility. All are provisional choices of mine, not derived — Dongkun can
change them now, before any data arrives.

## 6. Pilot, feasibility and shortlist

### Pilot design (step 4)
Code: `scripts/m2_pilot.py` (stdlib only; same file on Mac and Colab), tests
`test/test_m2_pilot.py` (unit tests plus an end-to-end run on a synthetic genome through real
gffread/minimap2/samtools; 4 passed, full suite 1004 passed, ruff clean, 2026-10-21).
Colab: `notebooks/m2_pilot_colab.ipynb` (not yet run; JSON and ruff checked only). Plots:
`scripts/m2_pilot_plots.py` (tests `test/test_m2_pilot_plots.py`; layout checked on fake data).

| Item | Choice |
| --- | --- |
| Pilot runs | rep 1 of each day: SRR26381931 (day 0), SRR26381928 (day 3), SRR26381925 (day 5) |
| Prefix | first 100,000 reads of each fastq.gz, streamed (not a random sample; raw, no Filtlong/Pychopper) |
| Throughput | first 256 MiB of each run fetched to `/dev/null`; curl's measured rate |
| Reference | GEO GFF + GENCODE 32 genome → `gffread -w`; all 50,468 transcripts; `minimap2 -x map-ont -d` index, timed |
| Alignment | `minimap2 -t <all cores> --eqx -N 100 -ax map-ont`, piped to `samtools view -b`, timed end to end |
| Recorded | machine spec + tool versions, index time/size, per-run reads/s, BAM bytes, prefix compressed bytes, mapping and multi-gene counts, per-gene reads and ambiguous reads |
| Same on both hosts | identical script, tool versions pinned (minimap2 2.31, samtools 1.24, gffread 0.12.9), same prefixes; `transcripts_sha256` in `ref.json` must match between hosts |

Mac run (after the genome download is approved):

```bash
curl -sS --fail -o data/gse245324/GRCh38.primary_assembly.genome.fa.gz https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_32/GRCh38.primary_assembly.genome.fa.gz
```

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/conda run -n read2iso python scripts/m2_pilot.py transcriptome --gff data/gse245324/GSE245324_ONT_annotation.gff.gz --genome data/gse245324/GRCh38.primary_assembly.genome.fa.gz --out data/gse245324/pilot/ref
```

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/conda run -n read2iso python scripts/m2_pilot.py run --ref data/gse245324/pilot/ref --out data/gse245324/pilot/mac
```

Colab run (Drive loop, agreed 2026-10-21): copy `notebooks/m2_pilot_colab.ipynb`,
`scripts/m2_pilot.py` and `scripts/m2_pilot_plots.py` to `My Drive/projects/read2Iso/` (Mac
path `~/Library/CloudStorage/GoogleDrive-…/My Drive/projects/read2Iso/`); run the notebook in
Colab; copy `results/m2_pilot/` back to the repo's `results/m2_pilot/` (gitignored) for review.
Inputs and the built reference are cached in `…/data/gse245324/` on Drive and reused when their
checksums match; read prefixes and BAMs stay on the VM disk. On review, `scripts_sha256.json`
must match the repo's scripts.

### Pilot results — Colab, 2026-10-21

Source: `results/m2_pilot/` copied back from Drive; claim-backing copies in
`evidence/m2-pilot-colab/`. `scripts_sha256.json` equals the repo's `scripts/m2_pilot.py`
(3e429003…180bfb) and `scripts/m2_pilot_plots.py` (f450d579…0c92) — Verified with `shasum -a 256`.

Host (Verified, `summary.json` / `runtime_spec.txt`): AMD EPYC 7B12, 8 vCPUs (4 cores × 2
threads), 54,750,396,416 bytes RAM, 198G free on `/content` (`df -h`); minimap2 2.31-r1302,
samtools 1.24, gffread 0.12.9.

Reference (Verified, `ref.json`): 50,468 transcripts in 17,386 genes extracted from the GFF +
GENCODE 32 genome (no missing seqids or transcripts); `transcripts.fa` 108,663,476 bytes,
SHA-256 675606d2…e6c0; index 307,136,784 bytes, built in 2.5 s.

| Run | Sample | Download probe (bytes/s) | Prefix reads | Align (s) | Reads/s | Mapped | Multi-gene | BAM bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SRR26381931 | day0_1 | 674,972 | 100,000 | 28.58 | 3,498.8 | 71,533 | 9,089 | 151,806,821 |
| SRR26381928 | day3_1 | 678,967 | 100,000 | 28.41 | 3,519.9 | 59,356 | 7,643 | 138,551,160 |
| SRR26381925 | day5_1 | 583,197 | 100,000 | 28.62 | 3,493.9 | 58,587 | 6,701 | 157,406,064 |

minimap2's own log agrees (SRR26381931: "Real time: 28.193 sec; CPU: 168.586 sec; Peak RSS:
1.368 GB"). Mapped = reads with ≥ 1 primary/secondary alignment, out of raw reads (no Q filter);
the study's 0.597–0.865 primary mapping rates were on its Q > 10 subset, so these are not
directly comparable (Inferred).

Ambiguity (pooled over the 3 prefixes, genes with ≥ 30 pilot reads; transcript counts **include
SQANTI3 Artifacts**, `pilot_plot_data.tsv`): 2 transcripts 209 genes (114 ≥ T3), 3: 228 (178),
4: 186 (151), 5+: 500 (471). Many genes sit at a share near 1.0, most in the 5+ panel
(`pilot_ambiguity.png`). Not an eligibility result: T1 (Artifacts) and T2 (count file) are not
applied yet. Note for G17: these distributions were seen before the T1 choice is made.

### Feasibility — step 5 (`python3 -I .harness/scratch/m2_feasibility.py <summary.json> <ena totals>` → `evidence/m2-feasibility.txt`)

| D7 / G3 criterion | Colab result | G3 threshold | Verdict |
| --- | --- | --- | --- |
| Alignment, all 9 samples | 4.69 h at the slowest run's rate (3,493.9 reads/s, 8 threads) | ≤ 24 h | **PASS** |
| Peak disk, one sample at a time | 23.57 GiB (SRR26381928: fastq + unfiltered BAM + reference); 13.77 GiB if fastq is piped into minimap2 | ≤ 100 GiB | **PASS** |
| Raw download, all 9 | 34.1 h at the mean probe rate (645,712 bytes/s, one connection); 37.8 h at the slowest | ≤ 24 h | **FAIL** — needs 918,635 bytes/s, 1.42 × the measured rate |

The thresholds above are G3's Mac numbers; per the 2026-10-21 amendment the Colab thresholds
are Dongkun's to set. The download rate is per connection to EBI from one Colab VM; whether
parallel connections or another mirror (NCBI SRA) are faster is **untested**. The largest
single sample takes 5.0 h at the measured rate, so a per-sample session fits in one runtime
(Inferred; Colab session limits not checked). Extrapolations assume prefix rates hold for whole
files; prefixes are the first 100k reads of each file (bias labeled in §6).

No level is stated yet (step 7): it depends on the download decision above and on the Mac pilot
(not run).

**Download probe (designed 2026-10-21, not yet run).** `m2_pilot.py probe`, notebook cell 9:
128 MiB per connection to `/dev/null`, five scenarios with no byte range fetched twice — EBI
fastq.gz with 1 connection, 3 runs at once, and 1 run split into 3 ranges; NCBI SRA on AWS S3
with 1 connection and 3 runs at once. Second source facts (Verified, SRA Data Locator
`https://locate.ncbi.nlm.nih.gov/sdl/2/retrieve?acc=…` → `evidence/m2-sra-locator.json`): all 9
runs have an `.sra` copy at `https://sra-pub-run-odp.s3.amazonaws.com/sra/<run>/<run>`
(us-east-1, byte ranges accepted, e.g. SRR26381931 = 8,901,984,333 bytes vs 10,045,151,806 for
its fastq.gz); no Google Cloud copy was listed. `.sra` needs `fasterq-dump` (sra-tools) to become
FASTQ; that conversion cost is not measured by the probe. A 1 KiB-per-connection smoke run
from the Mac returned the requested bytes in all 5 scenarios.

**Download probe results — Colab, 2026-10-21** (`evidence/m2-download-probe-colab/probe.json`;
recorded `m2_pilot.py` SHA-256 5dc9003c…a3d8 = repo; times from `m2_feasibility.py` →
`evidence/m2-feasibility.txt`; 128 MiB per connection):

| Scenario | Aggregate bytes/s | Per connection | All 9 samples | ≤ 24 h |
| --- | --- | --- | --- | --- |
| EBI, 1 connection | 845,866 | 845,907 | 26.1 h (79,370,087,245 B fastq.gz) | FAIL |
| EBI, 3 runs at once | 2,053,634 | 684,579–782,768 | 10.7 h | PASS |
| EBI, 1 run in 3 ranges (level A plan, §7) | 2,155,003 | 718,373–786,565 | **10.2 h** | PASS |
| S3 (NCBI .sra), 1 connection | 16,100,918 | 16,115,371 | 1.2 h (70,380,142,134 B .sra) | PASS* |
| S3, 3 runs at once | 28,251,439 | 9,422,925–14,147,425 | 0.7 h | PASS* |

\* S3 times exclude `fasterq-dump` conversion (unmeasured) and the extra disk the converted
FASTQ needs.

Reading (Inferred from the table): EBI limits speed per connection, at about 0.7–0.85 MB/s;
three connections give 2.43 × one. So parallel connections, not a different host, fix the
download criterion. Each scenario lasted 8–196 s, so sustained rates over ~11 h and behaviour
with more than 3 connections are **unverified**.

### Isoform-only pilot re-run (T3 under T1) — Colab, 2026-10-21

Source: `results/m2_pilot_isoform/` → `evidence/m2-pilot-isoform-colab/`. Verified:
`scripts_sha256.json` = repo (`m2_pilot.py` 7f9ed82b…e2cb, `m2_pilot_plots.py` 0cfd0843…bf7a);
`summary.json` `isoform_filter` = `isoform_ids.txt` SHA-256 df44e3bb…565f, 30,441 ids; reference
`transcripts_sha256` 675606d2…e6c0 = first pilot. The same reads were aligned the same way: per
run, `compressed_bytes_read`, `fastq_bytes`, `bam_bytes` and `mapped` equal the first pilot
(e.g. SRR26381931: 120,848,394 / 233,132,641 / 151,806,821 / 71,533).

| Run | Mapped | Counted (≥ 1 Isoform hit) | Multi-gene, first pilot → Isoform only |
| --- | --- | --- | --- |
| SRR26381931 | 71,533 | 68,568 | 9,089 → 2,129 |
| SRR26381928 | 59,356 | 55,950 | 7,643 → 1,764 |
| SRR26381925 | 58,587 | 54,835 | 6,701 → 1,708 |

Genes with ≥ 30 pooled reads (`pilot_plot_data.tsv`): 2 isoforms 280 (203 ≥ T3), 3: 192
(174), 4: 119 (116), 5+: 181 (176). Most such genes sit at an ambiguous share near 1.0
(`pilot_ambiguity.png`): even without Artifacts, nearly all of their reads are compatible with
≥ 2 isoforms.

### Shortlist — step 6 (`reports/m2-shortlist.tsv`)

Command (run twice, plus a third time for the saved report; `cmp` of the outputs printed
nothing, exit 0 — identical):

```bash
/opt/homebrew/Caskroom/miniforge/base/bin/conda run -n read2iso python scripts/m2_shortlist.py select --seed 0 --gff data/gse245324/GSE245324_ONT_annotation.gff.gz --classification data/gse245324/GSE245324_ONT_isoform_classification.txt.gz --counts data/gse245324/GSE245324_ONT_raw_counts.csv.gz --dtu data/gse245324/GSE245324_ONT_differential_transcript_usage.csv.gz --pilot-genes results/m2_pilot_isoform/genes_pooled.tsv --out reports/m2-shortlist.tsv
```

Output (`evidence/m2-shortlist-run.txt`), Verified:

| Stage | Genes |
| --- | --- |
| GFF genes with ≥ 1 Isoform transcript | 12,129 |
| T1 (2–4 isoforms) | 5,664 |
| + T2 (≥ 50 in each of 9 samples) | 808 |
| + T3a (≥ 30 pilot reads) | 490 |
| + T3 (share ≥ 0.20) = eligible | **407** (2: 163, 3: 152, 4: 92) |
| Drawn (seed 0, proportional) | **40** (2: 16, 3: 15, 4: 9) |
| Split | tuning 20, reporting 20; per isoform × tercile cell within ± 1 |
| Marked `all_fsm` (T4, not applied) | 19 of 40 |
| Marked `ulicevic_dtu` (G17, not applied) | 1 of 40 |

The DTU mark was cross-checked by an independent script (`evidence/m2-dtu-check.txt`): 430 of
the 12,129 GFF genes carry it under consecutive comparisons (1,097 would if day0–day5 counted),
and it recomputes 1 of 40 for the shortlist — the low overlap is a property of the data-only
selection, not a parsing error. Every column of the TSV is defined in §5.

**Reported overlap with Ulicevic et al.: 1 of the 40 shortlisted genes** has a differentially
used isoform in a consecutive-day comparison (day0–day3 or day3–day5; q < 0.05, |dIF| ≥ 0.1).
Per G17 this is an annotation only; the selection is data-only and does not target the paper's
genes.

Kept as drawn (Dongkun's review, 2026-10-21): the selection rules and all 40 genes, with no
ambiguity cap. Many shortlisted genes have `ambiguous_share` near 1.0, but high alignment
ambiguity alone does not establish unidentifiability; identifiability is handled by G21's flag
in M6/M7.

### Remaining steps

None for M2. Review completed by Dongkun on 2026-10-21 (accepted with the corrections recorded in
§4b, §4c, §6 and §7).

Dropped from M2's gate (2026-10-21, Dongkun): the Mac pilot and the GENCODE genome download to
the Mac (decisions.md §Amendments, second row).

## 7. Fallback level (D7)

**Level A — public raw reads, processed on Colab — accepted provisionally** by Dongkun on
2026-10-21 (decisions.md §Amendments: Colab thresholds = G3's numbers). Speed and disk are
validated on the first full sample in M6.

| D7 criterion (G3 numbers, Colab host) | Measured / extrapolated | Threshold | Result | Source |
| --- | --- | --- | --- | --- |
| Peak disk, one sample at a time | 23.57 GiB (largest case SRR26381928: fastq.gz + unfiltered BAM + reference); VM has 198G free | ≤ 100 GiB | PASS | `evidence/m2-feasibility.txt` |
| Alignment, all 9 samples | 4.69 h at the slowest pilot rate (3,493.9 reads/s, 8 threads) | ≤ 24 h | PASS | same |
| Raw download, all 9 samples | 10.2 h with **one file split into three byte ranges** fetched at once (`ebi_1_run_3_ranges`, 2,155,003 bytes/s aggregate) | ≤ 24 h | PASS | same; `evidence/m2-download-probe-colab/probe.json` |

The download uses three ranges of one file, not three runs at once, so processing stays one
sample at a time and the peak-disk figure above holds (Dongkun's review). The three-runs scenario
(10.7 h) is not the plan: it would hold three samples on disk together.

How level A runs (D7 text plus what the pilot fixed): Colab VM (8 vCPU AMD EPYC 7B12, tools
pinned as in §6); each sample's fastq.gz from EBI as three concurrent byte ranges of that file;
one sample at a time on the VM disk, deleted afterwards; reference from the Drive cache
(`data/gse245324/ref/`); only alignments for shortlisted genes are kept (Drive `results/`).
Random read subsampling stays allowed if needed (D7).

Validated on the first full sample in M6, not yet verified:
- Speed and disk: rates are extrapolated from 100k-read prefixes and 128–256 MiB probes lasting
  8–460 s. Sustained EBI rates over ~10 h, alignment speed on whole files, and actual peak disk
  are checked on the first full sample.
- Colab session limits were not checked; one sample is ~5 h of download on one connection
  (`largest_sample_download_hours`), less with three ranges.
- The S3 `.sra` route is **unvalidated**: its download is faster, but `fasterq-dump` conversion
  time and disk were never measured. It is not part of level A.

No instructor or lab notice is needed (D7: that applies to levels B and C).

Proposed text for `docs/ROADMAP.md` D7 (human-owned; not edited): change "alignment of all 9
samples ≤ 24 h on the local Mac" to "alignment of all 9 samples ≤ 24 h on the processing host
(the local Mac or Colab; decided 2026-10-21: Colab)", and record "M2 result: level A
(provisional; speed and disk validated on the first full sample in M6)".
