# read2iso: research directions from a class project to a biological discovery

**Date:** November 11, 2026  
**Status:** Design discussion; proposed experiments, not an adopted implementation plan.  
**Purpose:** Choose a feasible differentiable-programming project that can grow into a substantial research program.

## 1. Recommendation

Build a trustworthy way to infer complete isoform usage from incomplete reads, then use it to investigate **when and how genetic or regulatory changes alter isoform programs during development**.

The immediate differentiable component should have a concrete job: learn how strongly an observed read supports each candidate isoform using alignment evidence, exon/junction structure, and truncation patterns. Retain the statistical mixture model and EM where they are useful.

For a more distinctive computational extension, study **changes in combinations of exons that individual exon-inclusion measurements can miss**. For the longer-term biological question, investigate whether variants disrupt the **timing** of those combinations during differentiation.

The proposed research question connecting these stages is:

> Do disease-associated variants disrupt the timing of coordinated isoform programs during neuronal differentiation?

This is a hypothesis to develop, not an established finding or a novelty claim. A project aimed at journals such as *Nature Genetics*, *Nature*, or *Science* would need compelling biological evidence, appropriate independent validation, and a contribution beyond existing work. Journal placement cannot be predicted from an idea alone.

## 2. What the repository already supports

The current pipeline provides several reusable components:

| Component | Existing capability | Role in a revised project |
| --- | --- | --- |
| Read simulator | Transcript structures, simulated reads, origins, spans, and mixture truth | Controlled training and evaluation |
| Observation pipeline | Alignment filtering, alignment-score weights, and fitted coverage weights | Baseline and feature-extraction starting point |
| Likelihood format | One read-by-isoform matrix per gene and sample | Interface between read evidence and mixture inference |
| EM | Estimates sample proportions from fixed read evidence | Reliable initial inference component |
| Joint temporal models | Read likelihood combined with temporal logits and replicate deviations | Optional temporal inference after validating the observation model |

Relevant code: [observation.py](/Users/dklee/read2iso/src/read2iso/observation.py), [likelihoods.py](/Users/dklee/read2iso/src/read2iso/likelihoods.py), [em.py](/Users/dklee/read2iso/src/read2iso/em.py), [readsim.py](/Users/dklee/read2iso/src/read2iso/readsim.py), [joint.py](/Users/dklee/read2iso/src/read2iso/joint.py), and [temporal.py](/Users/dklee/read2iso/src/read2iso/temporal.py).

### Evidence motivating the shift

The M6 report compares inference on the same retained simulated reads:

| Read evidence | Mean absolute proportion error |
| --- | ---: |
| Oracle likelihoods on retained reads | 0.0208 |
| Current alignment-derived likelihoods on those reads | 0.0448 |

Changing among EM, replicate sharing, spline, and GP changes mean error by at most 0.0011 on a given input in that experiment. This suggests that the observation model is a promising place to improve the pipeline. It does not establish that learning will remove the gap: the oracle has access to true spans unavailable in real inference.

These results use one simulation seed and are descriptive. The M6 report still marks full real-sample checks as pending. The M5 neural-ODE extension also records a stop after gradient-consistency and optimization criteria failed. The revised project should not depend on resolving that numerical problem first.

Sources: [M6 observation report](/Users/dklee/read2iso/reports/m6-observation-model.md), [M5 neural fitting decision](/Users/dklee/read2iso/reports/m5-neural-fitting-decision.md).

### A concrete initial event

A check of the local annotation against the M6 gene set found a clean pair in `ENSG00000110321.17`:

- Inclusion isoform: `TCONS_00020681`, 3,794 bases.
- Skipping isoform: `TCONS_00020680`, 3,680 bases.
- Difference: one internal 114-base exon at chr11:10,801,661–10,801,774, on the minus strand; coordinates are 1-based inclusive.

This was the only exact single-internal-exon-skipping pair found among the 200 M6 genes under a strict requirement that all other exon boundaries match. It is a useful measurement proof of concept, not a ready-made dataset for learning general exon coordination.

Source: [M6 gene set](/Users/dklee/read2iso/reports/m6-gene-set.tsv:61), checked against the local GFF. No new fitted-model result is reported here.

## 3. Direction A: variants that change the timing of an isoform switch

### Biological question

> Can a variant delay, advance, or prolong an isoform program during development, causing a functional effect even when the final isoform ratio is normal?

Consider a hypothetical reference trajectory that switches to a mature isoform around day 3 and a variant trajectory that switches around day 5. By day 10, both populations have the same ratio. If the relevant isoform was needed during an earlier developmental window, an endpoint measurement could miss the consequential difference.

The target is therefore not only abundance at a time point. It includes switch timing, duration of an abnormal state, and coordination with other developmental events.

### Model and differentiable role

A restrained initial model is:

\[
\operatorname{logit}\pi_{I,g}(t)=b_g(t)+v\,h_g(t),
\]

where `v` indicates variant status, `b_g(t)` is the reference trajectory, and `h_g(t)` is the time-dependent variant effect. Fit this through the read likelihood, allowing biological-replicate variation.

A later model could condition the effect on measured regulator abundance or activity and sequence features. An unconstrained neural ODE is not required to test the first hypothesis.

### Smallest class experiment

1. Simulate reference and variant groups with the same endpoints but shifted switch times.
2. Generate incomplete, noisy reads using the existing simulator.
3. Compare independent EM, a static group-effect model, and a simple group-by-time model.
4. Measure switch-time error, detection of true timing differences, false positives when groups are identical, and uncertainty coverage.
5. Vary sampling density and read depth to identify when switch timing is recoverable. Include trajectories with no unique crossing, for which a single switch time is not defined.

This is a controlled capability experiment. The current differentiation data cannot establish a variant effect without suitable genotypes or perturbations.

### Evidence needed for a larger study

- Isogenic reference/edited cells, independent clones, and independent differentiation batches.
- Denser sampling around the candidate transition.
- Matched cell-state measurements to distinguish an isoform-specific delay from generally delayed differentiation or changed cell composition.
- Functional measurements appropriate to the gene and cell system.
- An intervention restoring the relevant isoform at different times, testing whether functional rescue depends on timing.

Long-read allele-specific evidence can provide useful within-sample comparisons, but mapping bias, linked variants, and allele assignment must be addressed; allelic association alone does not identify the causal variant.

### Prior work and reasons to stop

Developmental genetic effects on splicing and temporally organized splicing programs are already established [1, 2]. The proposed contribution would be a specific, validated connection between a variant, an altered isoform trajectory, and a functional consequence.

Do not advance a strong timing-mechanism claim if the apparent effect disappears after cell-state matching, if sampling cannot resolve the proposed delay, or if only a flexible model detects it without independent predictive support.

## 4. Direction B: exon combinations invisible to separate exon analyses

### Biological question

> Do cells regulate which RNA-processing decisions occur together on the same molecule, and do variants or regulator perturbations disrupt those combinations?

Consider two optional exons, B and D:

| Isoform | B included? | D included? | Early state | Late state |
| --- | --- | --- | ---: | ---: |
| Neither | No | No | 50% | 0% |
| B only | Yes | No | 0% | 50% |
| D only | No | Yes | 0% | 50% |
| Both | Yes | Yes | 50% | 0% |

Both exons have 50% inclusion in both states, while the complete isoform distribution changes. An analysis restricted to the two marginal inclusion fractions misses this constructed example. Reads linking both events can distinguish the distributions.

The scientific opportunity is to understand changes in combinations that matter for RNA or protein function. Functional consequences must be measured rather than inferred solely from transcript annotation.

### Model and differentiable role

Represent candidate isoforms by exon-choice vectors `x`. A small association model could use:

\[
P_\phi(x\mid c)=\frac{1}{Z(c)}
\exp\left[\sum_i h_i(c)x_i+\sum_{i<j}J_{ij}(c)x_ix_j\right],
\]

where `c` is measured context or time and `Z` normalizes over valid candidate isoforms. The `h` terms describe individual preferences; the `J` terms describe associations between choices. They are not automatically causal interactions.

Connect this distribution to observed reads through:

\[
p(r\mid c)=\sum_{x\in\mathcal X}p(r\mid x)P_\phi(x\mid c).
\]

A read spanning only B informs B. A read spanning B and D informs their joint pattern. Truncation must not be interpreted as evidence that an unobserved exon is absent.

Candidate completeness matters. A model normalized over a restricted annotation cannot discover an excluded isoform. Begin with an explicit four-isoform simulation; evaluate real candidate structures separately.

### Smallest class experiment

1. Construct a gene with four valid isoforms corresponding to the table above.
2. Simulate independent choices, positively associated choices, and negatively associated choices, including time-varying associations.
3. Generate realistic partial reads and alignment-derived evidence.
4. Compare an independent-event model with an association model and unconstrained four-isoform EM.
5. Measure full-distribution error, held-out read prediction under a common observation model, and false association calls under independence.
6. Vary the fraction of reads linking both events and the truncation profile.

The unconstrained EM comparison is essential: recovering full isoform combinations alone does not show that the structured differentiable model adds value. Its potential benefit is more efficient estimation or context-dependent generalization with appropriate uncertainty.

Include a deliberately uninformative condition in which no reads or other justified observations identify the association. The model should expose that limitation rather than turn a prior into apparent evidence.

### Evidence needed for a larger study

- Multiple events with sufficient reads linking their component choices.
- Replication across biological samples and independent datasets.
- Cell-type-resolved or suitably controlled measurements to distinguish within-cell regulation from changing cell mixtures.
- Perturbations of candidate regulators or cis-regulatory elements.
- Functional assays comparing complete isoform combinations, ideally including rescue.

### Prior work and reasons to stop

Long-read studies have already demonstrated coordinated splicing, and experimental work implicates the exon junction complex in coordinated exon blocks [3, 4]. The contribution must concern a new biological mechanism, a new context-dependent prediction, or a demonstrable inference improvement.

Do not advance if apparent coordination is explained by cell mixtures or mapping artifacts, if the model invents associations without linking evidence, or if the structured model adds no value beyond ordinary isoform EM.

## 5. Direction C: distinguish altered production from altered RNA survival

### Biological question

> Does an observed isoform switch arise because cells produce different isoforms, or because the existing isoforms have different degradation rates?

An increasing isoform fraction can reflect increased production of that isoform, slower loss of it, or faster loss of competing isoforms. Those explanations imply different biology and potentially different interventions.

### Model and differentiable role

An effective two-isoform kinetic model is:

\[
\frac{dm_I}{dt}=\alpha(t)\psi(t)-\delta_I(t)m_I(t),
\qquad
\frac{dm_S}{dt}=\alpha(t)[1-\psi(t)]-\delta_S(t)m_S(t).
\]

Here `m` denotes isoform abundance, `alpha` is total effective production flux into the modeled mature isoforms, `psi` is the inclusion share of that flux, and `delta` denotes degradation. Under equal capture yields, the observed inclusion proportion is `m_I / (m_I + m_S)`; otherwise the observation model must include capture differences.

This models production and loss of mature isoforms, not conversion of a mature inclusion transcript into a skipping transcript. A more detailed model could explicitly include precursor RNA and processing steps, provided the data can identify them.

Differentiable integration can estimate a small number of rate parameters or constrained response functions. Allowing every rate to vary freely would generally make the problem underdetermined.

### Smallest class experiment

1. Simulate alternative production/decay mechanisms with similar proportion trajectories.
2. Demonstrate their ambiguity using ratio observations alone.
3. Add simulated newly synthesized RNA and abundance measurements.
4. Test whether the augmented design distinguishes the mechanisms and recovers parameters with calibrated uncertainty.
5. Compare with a simpler descriptive ratio model and test sensitivity to incorrect kinetic assumptions.

An informative negative result would show which measurements are required. Differentiability does not resolve structural non-identifiability.

### Evidence needed for a larger study

- Appropriate metabolic-labeling or nascent-RNA measurements and time-resolved abundance information.
- A protocol whose labeling and sequencing errors are characterized.
- Perturbations that distinguish production/splicing effects from degradation effects.
- Independent validation of relevant rates and functional consequences.

The current direct-cDNA differentiation dataset does not contain the required labeling information. This direction needs a different dataset or an experimental collaboration.

### Prior work and reasons to stop

Nano-ID already combines metabolic labeling with native long-read sequencing to study isoform synthesis and stability [5]. A follow-up must identify a new biological mechanism or a substantive methodological contribution.

Stop or narrow the model if rate estimates are driven by priors, remain non-identifiable after adding measurements, or change substantially under equally plausible observation models.

## 6. Shared measurement foundation: learned evidence with statistical inference

All three directions benefit from reliable observation modeling, but a new scorer is not a prerequisite for biological discovery if existing evidence models are adequate.

For a small scorer, use alignment evidence, supported or contradicted junctions, event coverage, and endpoint patterns. Train with simulated origin labels, then freeze it before evaluating downstream mixture inference. The current simulator writes constant FASTQ qualities, so it cannot establish a benefit from base-quality features without further data/model development.

A classifier estimates `q(k | read features)`, whereas EM needs relative likelihoods. With training-origin prior `rho_k`, use:

\[
a_{rk}\propto\frac{q_\phi(k\mid x_r)}{\rho_k}.
\]

This likelihood-ratio interpretation requires calibration and transferable class-conditional observations. Account for the training selection procedure when determining `rho`. An ambiguous shared-exon read should not acquire a preference merely because one isoform was more common in training.

Use the existing EM for fixed scorer outputs. Differentiating through EM is optional later; the current NumPy/SciPy implementation does not provide an autograd path.

The initial comparison should include current stage-2 evidence, learned calibration using existing features, and the same learner with structural/truncation features. Keep candidate construction and read selection comparable, report candidate-origin recall, and include an existing truncation-aware comparator. Oarfish already models coverage and truncation [7].

Do not jointly learn unrestricted evidence scores and unknown proportions from an unlabeled mixture objective without addressing normalization and identifiability. Arbitrary row scaling also prevents meaningful comparison of raw likelihood values between separately scaled scorers.

## 7. Training and evaluation requirements

| Data source | Known information | Appropriate use | Main limitation |
| --- | --- | --- | --- |
| Simulated reads | Origin, generation parameters, and mixture truth | Supervised training; controlled accuracy and identifiability tests | Success may depend on simulator assumptions |
| Sequenced spike-ins | Input molecule mixtures | Experimental evaluation of the measurement pipeline | Capture/filtering can change retained-read proportions; ambiguous read origins usually remain unknown |
| Real differentiation samples | Conditions, times, and observed reads | Biological case studies and prediction tests | True endogenous isoform proportions are unknown |
| Perturbation or genotype series | Designed intervention or genotype plus observations | Test regulatory and genetic hypotheses | Requires replication, confounding controls, and functional validation |

Use independent simulation seeds and held-out profiles. Hold out genes/events for generalization to new structures, donors or clones for biological generalization, and entire days for temporal prediction. A read-level split within an observed day does not test prediction of an unseen day.

Report read-generation proportions separately from molecule proportions. Under isoform-specific capture yields `c_k`:

\[
\pi_k=\frac{\theta_k c_k}{\sum_j\theta_j c_j}.
\]

Compare simulations both with the generating mixture and with the realized origin fractions among evaluated reads. This helps separate sampling/filtering effects from allocation errors. See [M6 proportion units](/Users/dklee/read2iso/reports/m6-proportion-units.md).

For temporal tasks, distinguish:

- **Estimation:** infer a sampled day's proportions from its reads.
- **Interpolation:** predict a withheld interior day from surrounding days.
- **Forecasting:** predict a later day using only earlier observations.

The current ONT series has days 0, 3, and 5 with three biological replicates per day. It supports a bounded case study, not a densely resolved developmental mechanism. The related short-read series offers additional days, but sample matching and annotation compatibility need checking. See [M2 audit](/Users/dklee/read2iso/reports/m2-gse245324-audit.md).

## 8. Priorities and staged experiment plan

| Direction | Class-project fit | Role of time | Additional data burden | Long-term scientific target |
| --- | --- | --- | --- | --- |
| A: variant-dependent timing | Good controlled simulation study | Central | High for biological validation | Developmental disease mechanism |
| B: exon combinations | Strongest computational extension | Optional initially; useful for changing associations | Moderate for discovery, high for causality | Regulation and function of complete isoforms |
| C: production versus decay | Good mechanistic identifiability study | Central | Highest departure from current data | Cause of RNA abundance changes |

### Stage 1: establish measurement reliability

Use the identified two-isoform event to determine whether structural features improve inference over existing scores. Predefine error metrics, independent splits, and a stopping rule. If the baseline is already near the oracle, report limited headroom rather than selecting an event because it gives a favorable result.

**Deliverable:** an interpretable evidence model, or a justified decision to retain the existing model.

### Stage 2: test the distinctive computational idea

Build the four-isoform simulation for Direction B. Evaluate the structured model against independent-event inference and unconstrained EM. Establish when incomplete reads support recovery of changing exon associations.

**Deliverable:** a class report demonstrating capability, uncertainty, and limits. This can be the core computational study even if the learned scorer provides no improvement.

### Stage 3: seek reproducible biological candidates

Analyze suitable independent differentiation data for changes in complete isoform combinations that are not captured by marginal exon inclusion. Establish cell-state and technical controls before interpreting the changes as regulation.

**Deliverable:** replicated candidate events and falsifiable predictions, not causal conclusions.

### Stage 4: test variant effects and developmental timing

With an experimental collaborator, perturb selected variants or regulators, measure trajectories, and test whether predicted isoform combinations and timing affect function. Include rescue experiments when scientifically appropriate.

**Deliverable:** evidence linking perturbation, isoform program, developmental timing, and phenotype.

An ambitious hypothetical result would be:

> A variant leaves marginal exon inclusion and final gene expression largely unchanged but disrupts which exons occur together during a developmental window. Restoring the appropriate isoform combination during that window rescues a cellular defect.

This statement describes a discovery to test for. None of its biological claims has been demonstrated by the current read2iso results.

## 9. Decisions to make before implementation

1. Choose whether the class centerpiece is observation-model calibration or the four-isoform coordination experiment; avoid committing to all three research directions.
2. Decide whether an experimental collaborator and suitable perturbation data are realistically accessible after the class.
3. Specify the intended generalization claim: new reads, new mixtures, new events, new donors, or new conditions.
4. Select independent evaluation data and prospective success/failure criteria.
5. Review the closest primary studies in full before making a novelty claim or adopting their biological assumptions.

This report complements the existing [DREAM idea notebook](/Users/dklee/read2iso/docs/DREAM.md), particularly its variant-dependent dynamics direction. Adoption into the project roadmap remains a separate decision.

## 10. Literature and scope of this review

The sources below establish relevant prior work. The discussion was informed by accessible abstracts and article text; it is an initial landscape check, not an exhaustive novelty review or a reproduction of these methods.

1. [Brain-trait-associated variants impact cell-type-specific gene regulation during neurogenesis](https://pmc.ncbi.nlm.nih.gov/articles/PMC8456186/). Prior evidence for context-specific genetic regulation of expression and splicing during neurogenesis.
2. [Precise temporal regulation of alternative splicing during neural development](https://pmc.ncbi.nlm.nih.gov/articles/PMC5989265/). Prior evidence for temporally organized developmental splicing programs.
3. [Microfluidic isoform sequencing shows widespread splicing coordination in the human transcriptome](https://pmc.ncbi.nlm.nih.gov/articles/PMC5793787/). Prior evidence for associations among RNA-processing decisions and the importance of cell-mixture interpretation.
4. [The exon junction complex coordinates the cotranscriptional inclusion of blocks of neighboring exons](https://genesdev.cshlp.org/content/early/2025/10/16/gad.353081.125.full.pdf). Experimental precedent for mechanistic investigation of exon coordination.
5. [Native molecule sequencing by nano-ID reveals synthesis and stability of RNA isoforms](https://genome.cshlp.org/content/30/9/1332). Existing integration of metabolic labeling, long reads, and isoform kinetics.
6. [HELIX: a scalable model for predicting context-dependent regulation of RNA splicing and isoform usage](https://pubmed.ncbi.nlm.nih.gov/42156927/). Existing sequence-plus-RNA-binding-protein-expression prediction; those input types alone do not establish novelty.
7. [Oarfish coverage and truncation models](https://combine-lab.github.io/oarfish/guides/models/). Existing observation-model comparators; pin software versions for experiments because current documentation may differ from the repository's M6 version.
