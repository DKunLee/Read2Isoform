# M6 — Proportion units: read generation (π) vs molecules (θ) (D6)

Status: **reviewed** — accepted by Dongkun on 2026-11-05 ("Accept both": θ = π is the default reading for direct
cDNA; task 20 step 4 compares c ∝ ℓ and c ∝ 1/ℓ). The D5/D6 wording in §5 is still a proposal for `docs/ROADMAP.md`.

Labels: **Verified** = checked on 2026-11-05 against the source named · **Derived** = follows from the stated
assumptions, not tool-checked · **Unverified** = not checked (what would check it is given).

## 1. Facts this note uses
| Fact | Label | Source |
| --- | --- | --- |
| GSE245324 is ONT direct cDNA (SQK-DCS109, MinION R9.4.1), not direct RNA and not PCR-cDNA | Verified (M2) | `reports/m2-gse245324-audit.md` §4a |
| Long-read protocols give about one read per captured molecule; Oarfish therefore does not divide abundances by an effective length | Verified (README) | Oarfish 0.11.0 README, lines 139–140 |
| Poly(A)-primed cDNA reads end at the 3' end and are truncated toward the 5' end | Verified (README statement) | same, lines 141–142 |
| Oarfish's model has no effective-length term; θ_j is the probability that a read comes from transcript j | Verified (paper) | Zare Jousheghani et al. 2025, Bioinformatics 41:i304, Methods, Eq. 2; `evidence/17-oarfish-facts.md` |
| Oarfish reports `num_reads`, expected read counts, with no TPM and no length division | Verified (code) | `write_function.rs:151`; README line 365 |

So Oarfish's θ is our π (read-generation units), and Oarfish's within-gene proportions need no conversion before they
are compared with ours (correction to D5's wording; see §5).

## 2. Definitions
For one gene in one sample, with isoforms k = 1…K of lengths ℓ_k:
- θ_k — molecule proportion: fraction of the gene's polyadenylated RNA molecules that are isoform k.
- c_k — capture yield: probability that one molecule of isoform k becomes one read that aligns and passes the
  filters (reverse transcription, library loading, sequencing, alignment, filters together).
- π_k — read-generation proportion: fraction of the gene's filtered reads that come from isoform k. This is what
  `a_srk`-based EM estimates, what Oarfish estimates, and what M1–M5 simulated (D6).

Derived (one read at most per molecule, molecules independent): π_k = θ_k c_k / Σ_j θ_j c_j, so
θ_k = (π_k / c_k) / Σ_j (π_j / c_j). Only ratios of c matter.

## 3. When θ ∝ π/ℓ holds and when it fails
| Case | Capture yield c_k | Mapping | D6's θ ∝ π/ℓ |
| --- | --- | --- | --- |
| A. Short-read fragments (D6's origin) | ∝ ℓ_k (a molecule gives fragments in proportion to its length) | θ ∝ π/ℓ | holds |
| B. One read per molecule, length-neutral capture | constant | θ = π | **fails**: no length factor |
| C. One read per molecule, length-dependent capture | c(ℓ_k), some function of length | θ ∝ π / c(ℓ) | holds only if c(ℓ) ∝ ℓ |

Direct cDNA is a one-read-per-molecule protocol (§1), so case A does not describe it. Whether GSE245324 is case B or
C, and the shape of c(ℓ) in C, is **Unverified**: it needs molecules of known amounts and lengths (spike-ins), and
whether this dataset has spike-ins was not checked. Possible length effects (Unverified, not quantified here):
reverse transcription that stops before the 5' end still gives one read, so it does not by itself change c; reads
too short to pass the aligned-length (≥ 50) or aligned-fraction (≥ 0.5) filters do lower c, more for some read
lengths than others.

Derived: if c does not change over time, log θ_k = log π_k − log c_k + const, so z shifts by a constant vector (D6's
derived statement, now for any time-constant c, not only c ∝ ℓ). A constant shift keeps the dynamics but moves
crossings: π_k = π_l and θ_k = θ_l happen at different times when c_k ≠ c_l, and a crossing can exist in one unit
and not in the other. Switch labels (D2, gap ≥ δ in proportion units) can therefore differ between units.

## 4. What M6 does with this
- Simulator (task 18): reads are drawn as k ~ π_s, one read per simulated molecule; the truth is stored in π units
  (as M1–M5). θ is not a simulator input.
- Length-sensitivity case (task 20 step 4): for genes with max/min isoform length ≥ 2 (69 of the 200 genes,
  `evidence/17-gene-set.txt`), compute switch labels on π_s and on θ_s = mapping(π_s) under two mappings: case A
  (c ∝ ℓ, D6 as written) and, as a contrast, c ∝ 1/ℓ (a capture that favours short molecules). Case B gives zero
  differences by construction and is stated, not computed. Report label differences per gene.
- M7: report π (read-generation units) as the primary unit for every method, Oarfish included. A θ column needs a
  chosen c(ℓ) and is labeled as model-dependent.

## 5. Proposed text for Dongkun (docs/ROADMAP.md is human-owned; not edited)
- D6: "In M1–M5, π means read-generation proportions … Molecule proportions are θ_k ∝ π_k / c_k, with c_k the
  per-molecule capture yield. For short-read fragments c ∝ ℓ, which gives θ ∝ π/ℓ; for one-read-per-molecule long
  reads (direct cDNA), c is constant unless capture depends on length, and then θ = π. M6's length case compares
  c ∝ ℓ with c ∝ 1/ℓ."
- D5: "Oarfish's row uses the mean of the other replicates' Oarfish estimates (`num_reads`, already in
  read-generation units; no conversion), and is labeled cross-model."

## 6. Review questions
1. Accept case B (θ = π) as the default reading for direct cDNA, with c(ℓ) unknown?
2. Accept the two mappings for task 20 step 4 (c ∝ ℓ and c ∝ 1/ℓ)?
