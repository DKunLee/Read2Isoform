"""Blind contract & invariant tests for `read2iso.stage3.proteoform` and `read2iso.stage3.domains_idr` (`M15-T4`).

Written strictly against the public `.pyi` stubs and `M15` specification without reading `src/` bodies.
"""

from __future__ import annotations

import gzip
import json
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from read2iso.stage1r.bench import (
    DatasetRecord,
    IsoPerturbManifest,
    PerturbationSample,
    SplitPolicy,
    build_split_assignments,
    compute_manifest_sha256,
)
from read2iso.stage2.guards import ModelLicenseSpec, OpenWeightLicenseRegistry, Stage2SplitGuard
from read2iso.stage3.domains_idr import (
    APPROVED_COFOLDING_LICENSE,
    APPROVED_COFOLDING_MODEL_ID,
    DEFAULT_MAX_IDR_OVERLAP_FRACTION,
    DEFAULT_MIN_BOLTZ2_IPTM,
    DEFAULT_RIGID_PLDDT_MIN,
    Boltz2CandidateInterface,
    Boltz2CofoldSafetyConfig,
    GeneStructuralProfile,
    ProteinRegionAnnotation,
    build_boltz2_yaml_spec,
    compute_isoform_structural_delta,
    gate_boltz2_cofolding_candidate,
    run_idr_safety_audit,
)
from read2iso.stage3.proteoform import (
    DEFAULT_MS_PERCOLATOR_Q_THRESHOLD,
    EJC_NMD_DISTANCE_NT,
    STAGE3_SCHEMA_VERSION,
    XU2026_SPLIT_ROLES,
    ExonInterval,
    ProteoformSurvivalConfig,
    ProteoformSurvivalModel,
    TranscriptOrfRecord,
    XuProteoformObservation,
    assign_xu2026_gene_splits,
    evaluate_ejc_nmd,
    evaluate_ejc_nmd_rule,
    evaluate_proteoform_concordance,
    extract_proteoform_features,
    load_xu2026_expression_counts,
    parse_xu2026_best_orf,
    parse_xu2026_gtf_exons,
    parse_xu2026_percolator_ms,
)


def _make_split_guard(
    *,
    forbidden_genes: frozenset[str] = frozenset({"ENSG00000100001", "ENSG00000100002"}),
    gene_chromosomes: dict[str, str] | None = None,
) -> Stage2SplitGuard:
    """Build a valid D037-compliant `Stage2SplitGuard` strictly via public `stage1r.bench` + `stage2.guards` APIs."""
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=forbidden_genes,
        heldout_cell_contexts=frozenset({"K562_heldout"}),
        heldout_perturbations=frozenset({"TARDBP_KD"}),
        heldout_moa_families=frozenset({"heldout_rbp"}),
        val_fraction=0.2,
        seed=42,
        allow_training_on_eval_only_outputs=False,
    )
    dataset = DatasetRecord(
        cohort_id="SYNTH_XU",
        title="Synthetic Cohort",
        citation_id="SYNTH2026",
        access_status="PUBLIC_VERIFIED",
        accessions=("SYNTH001",),
        repository="GEO",
        platforms=("PACBIO_KINNEX",),
        modalities=("long_read_rna",),
        organism="Homo sapiens",
        n_samples=2,
        n_perturbations=1,
        license_note="CC-BY-4.0",
        provenance_url="https://example.org/synth",
    )
    samples = (
        PerturbationSample(
            sample_id="S_TRAIN_1",
            cohort_id="SYNTH_XU",
            cell_context="Neuron",
            perturbation_id="CTRL",
            moa_family="control",
            platform="PACBIO_KINNEX",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000200001",),
            is_control=True,
        ),
        PerturbationSample(
            sample_id="S_LOCKED_1",
            cohort_id="SYNTH_XU",
            cell_context="Neuron",
            perturbation_id="CTRL",
            moa_family="control",
            platform="PACBIO_KINNEX",
            chromosomes=("chr8",),
            gene_ids=("ENSG00000100001",),
            is_control=True,
        ),
    )
    assignments = build_split_assignments(samples, policy)
    sha = compute_manifest_sha256("1.0", (dataset,), samples, policy, assignments)
    manifest = IsoPerturbManifest(
        schema_version="1.0",
        created_utc="2026-12-05T00:00:00Z",
        datasets=(dataset,),
        samples=samples,
        policy=policy,
        assignments=assignments,
        manifest_sha256=sha,
    )
    return Stage2SplitGuard(
        manifest=manifest,
        forbidden_gene_ids=forbidden_genes,
        gene_chromosomes=gene_chromosomes or {},
    )


def _make_tx_record(
    transcript_id: str,
    gene_id: str,
    *,
    chrom: str = "chr1",
    strand: str = "+",
    exons: tuple[ExonInterval, ...] = (
        ExonInterval(100, 199),
        ExonInterval(300, 399),
        ExonInterval(500, 599),
    ),
    orf_start_1based: int | None = 10,
    orf_end_1based: int | None = 250,
    has_upstream_uorf: bool = False,
    uorf_count: int = 0,
    utr3_length_nt: int = 50,
    apa_shortening_nt: int = 0,
    rna_tpm_or_count: float = 100.0,
    rna_gene_fraction: float = 0.5,
    uniprot_canonical_match: bool = False,
    is_annotated_fsm: bool = True,
    coding_exon_count: int = 3,
) -> TranscriptOrfRecord:
    tx_len = sum(e.length() for e in exons)
    orf_len = 0 if (orf_start_1based is None or orf_end_1based is None) else (orf_end_1based - orf_start_1based + 1)
    return TranscriptOrfRecord(
        transcript_id=transcript_id,
        gene_id=gene_id,
        chrom=chrom,
        strand=strand,  # type: ignore[arg-type]
        exons=exons,
        transcript_length_nt=tx_len,
        orf_start_1based=orf_start_1based,
        orf_end_1based=orf_end_1based,
        orf_length_nt=orf_len,
        has_upstream_uorf=has_upstream_uorf,
        uorf_count=uorf_count,
        utr3_length_nt=utr3_length_nt,
        apa_shortening_nt=apa_shortening_nt,
        rna_tpm_or_count=rna_tpm_or_count,
        rna_gene_fraction=rna_gene_fraction,
        uniprot_canonical_match=uniprot_canonical_match,
        is_annotated_fsm=is_annotated_fsm,
        coding_exon_count=coding_exon_count,
    )


# ---------------------------------------------------------------------------
# 1. Stage 3 Proteoform Constants & 50 nt EJC-NMD Exact Rule + Monotonicity
# ---------------------------------------------------------------------------


def test_proteoform_constants_contract() -> None:
    assert isinstance(STAGE3_SCHEMA_VERSION, int) and STAGE3_SCHEMA_VERSION >= 1
    assert EJC_NMD_DISTANCE_NT == 50
    assert DEFAULT_MS_PERCOLATOR_Q_THRESHOLD == pytest.approx(0.01)
    assert XU2026_SPLIT_ROLES == frozenset({"xu_train", "xu_val", "xu_test"})
    assert ExonInterval(100, 199).length() == 100


def test_ejc_nmd_exact_50nt_rule_plus_and_minus_strands() -> None:
    # Asymmetric exon lengths: 50, 100, 200 (total 350 nt).
    # + strand 5'->3': len 50, 100, 200 -> junctions at J1=50, J2=150 (last EJC = 150).
    # - strand 5'->3': len 200, 100, 50 -> junctions at J1=200, J2=300 (last EJC = 300).
    exons_unsorted = (
        ExonInterval(300, 399),  # len 100
        ExonInterval(500, 699),  # len 200
        ExonInterval(100, 149),  # len 50
    )

    # + strand: exact 50 nt upstream of last EJC (150 - 100 = 50) -> PTC-NMD
    rec_plus_nmd = _make_tx_record(
        "TX_PLUS_50",
        "G1",
        strand="+",
        exons=exons_unsorted,
        orf_start_1based=10,
        orf_end_1based=100,
    )
    res_plus_nmd = evaluate_ejc_nmd(rec_plus_nmd, ejc_threshold_nt=50)
    assert res_plus_nmd.is_coding is True
    assert res_plus_nmd.n_exons == 3
    assert res_plus_nmd.last_exon_junction_pos_1based == 150
    assert res_plus_nmd.distance_stop_to_last_ejc_nt == 50
    assert res_plus_nmd.n_junctions_downstream_of_stop == 1
    assert res_plus_nmd.is_ptc_nmd is True
    assert res_plus_nmd.fate == "ptc_nmd"

    # + strand: 49 nt upstream of last EJC (150 - 101 = 49 < 50) -> escapes NMD
    rec_plus_escape = _make_tx_record(
        "TX_PLUS_49",
        "G1",
        strand="+",
        exons=exons_unsorted,
        orf_start_1based=10,
        orf_end_1based=101,
    )
    res_plus_escape = evaluate_ejc_nmd(rec_plus_escape, ejc_threshold_nt=50)
    assert res_plus_escape.distance_stop_to_last_ejc_nt == 49
    assert res_plus_escape.n_junctions_downstream_of_stop == 1
    assert res_plus_escape.is_ptc_nmd is False
    assert res_plus_escape.fate != "ptc_nmd"

    # + strand: stop inside last exon (orf_end=240 > J2=150) -> escapes NMD
    rec_plus_last_exon = _make_tx_record(
        "TX_PLUS_LAST",
        "G1",
        strand="+",
        exons=exons_unsorted,
        orf_start_1based=10,
        orf_end_1based=240,
    )
    res_plus_last = evaluate_ejc_nmd(rec_plus_last_exon, ejc_threshold_nt=50)
    assert res_plus_last.n_junctions_downstream_of_stop == 0
    assert res_plus_last.is_ptc_nmd is False

    # - strand with the SAME orf_end=240: last EJC is 300, distance = 300 - 240 = 60 >= 50 -> PTC-NMD!
    rec_minus_nmd = _make_tx_record(
        "TX_MINUS_60",
        "G1",
        strand="-",
        exons=exons_unsorted,
        orf_start_1based=10,
        orf_end_1based=240,
    )
    res_minus_nmd = evaluate_ejc_nmd(rec_minus_nmd, ejc_threshold_nt=50)
    assert res_minus_nmd.last_exon_junction_pos_1based == 300
    assert res_minus_nmd.distance_stop_to_last_ejc_nt == 60
    assert res_minus_nmd.n_junctions_downstream_of_stop == 1
    assert res_minus_nmd.is_ptc_nmd is True
    assert res_minus_nmd.fate == "ptc_nmd"

    # - strand: stop at 251 -> distance = 49 < 50 -> escapes NMD
    rec_minus_escape = _make_tx_record(
        "TX_MINUS_49",
        "G1",
        strand="-",
        exons=exons_unsorted,
        orf_start_1based=10,
        orf_end_1based=251,
    )
    res_minus_escape = evaluate_ejc_nmd(rec_minus_escape, ejc_threshold_nt=50)
    assert res_minus_escape.distance_stop_to_last_ejc_nt == 49
    assert res_minus_escape.is_ptc_nmd is False


def test_ejc_nmd_single_exon_and_noncoding_escape() -> None:
    single_exon = _make_tx_record(
        "TX_SINGLE",
        "G1",
        exons=(ExonInterval(100, 599),),
        orf_start_1based=10,
        orf_end_1based=120,
        coding_exon_count=1,
    )
    res_single = evaluate_ejc_nmd(single_exon)
    assert res_single.is_coding is True
    assert res_single.n_exons == 1
    assert res_single.last_exon_junction_pos_1based is None
    assert res_single.distance_stop_to_last_ejc_nt == 0
    assert res_single.n_junctions_downstream_of_stop == 0
    assert res_single.is_ptc_nmd is False

    noncoding = _make_tx_record(
        "TX_NONCODING",
        "G1",
        orf_start_1based=None,
        orf_end_1based=None,
        coding_exon_count=0,
    )
    res_nc = evaluate_ejc_nmd(noncoding)
    assert res_nc.is_coding is False
    assert res_nc.distance_stop_to_last_ejc_nt == 0
    assert res_nc.is_ptc_nmd is False
    assert res_nc.fate == "noncoding_or_no_orf"


def test_ejc_nmd_strict_monotonicity_in_distance_and_threshold() -> None:
    exons = (ExonInterval(100, 199), ExonInterval(300, 399), ExonInterval(500, 599))
    # Last EJC = 200. Sweep orf_end downward from 250 to 40 -> distance strictly increases.
    seen_true = False
    for orf_end in range(250, 39, -3):
        rec = _make_tx_record("TX_MONO", "G1", exons=exons, orf_start_1based=1, orf_end_1based=orf_end)
        res = evaluate_ejc_nmd(rec, ejc_threshold_nt=50)
        if seen_true:
            assert res.is_ptc_nmd is True, f"Monotonicity violated at orf_end={orf_end}"
        if res.is_ptc_nmd:
            seen_true = True
    assert seen_true is True

    # Sweep threshold upward at fixed distance=50: True for <=50, False for >50.
    rec_fixed = _make_tx_record("TX_THRESH", "G1", exons=exons, orf_start_1based=1, orf_end_1based=150)
    seen_false = False
    for thresh in (1, 10, 49, 50, 51, 75, 120):
        res = evaluate_ejc_nmd(rec_fixed, ejc_threshold_nt=thresh)
        assert res.is_ptc_nmd is (50 >= thresh)
        if seen_false:
            assert res.is_ptc_nmd is False
        if not res.is_ptc_nmd:
            seen_false = True
    assert seen_false is True


# ---------------------------------------------------------------------------
# 2. D037-Clean Split Assignment
# ---------------------------------------------------------------------------


def test_assign_xu2026_gene_splits_d037_isolation_disjoint_and_deterministic() -> None:
    forbidden = frozenset({"ENSG00000100001", "ENSG00000100002"})
    gene_chroms = {
        "ENSG00000100001": "chr1",
        "ENSG00000100002": "chr2",
        "ENSG00000300008": "chr8",
        "ENSG00000300009": "chr9",
        "ENSG00000300018": "chr18",
    }
    clean_genes = [f"ENSG000002{i:05d}" for i in range(60)]
    for g in clean_genes:
        gene_chroms[g] = "chr1"

    guard = _make_split_guard(forbidden_genes=forbidden, gene_chromosomes=gene_chroms)
    mixed_input = [
        *clean_genes,
        "ENSG00000100001",
        "ENSG00000100001.14",  # versioned forbidden gene
        "ENSG00000100002",
        "ENSG00000300008",  # chr8 confirmation_locked
        "ENSG00000300009",  # chr9 confirmation_locked
        "ENSG00000300018",  # chr18 confirmation_locked
    ]

    splits_a = assign_xu2026_gene_splits(mixed_input, split_guard=guard, train_frac=0.6, val_frac=0.2, seed=17)
    splits_b = assign_xu2026_gene_splits(mixed_input, split_guard=guard, train_frac=0.6, val_frac=0.2, seed=17)
    splits_c = assign_xu2026_gene_splits(mixed_input, split_guard=guard, train_frac=0.6, val_frac=0.2, seed=99)

    assert splits_a == splits_b
    assert splits_a != splits_c
    assert set(splits_a.keys()) == set(clean_genes)
    assert guard.audit_gene_ids_clean(list(splits_a.keys())) == ()
    assert set(splits_a.values()).issubset(XU2026_SPLIT_ROLES)
    assert len(set(splits_a.values())) == 3

    # Verify disjointness by role
    by_role = {r: {g for g, role in splits_a.items() if role == r} for r in XU2026_SPLIT_ROLES}
    assert by_role["xu_train"].isdisjoint(by_role["xu_val"])
    assert by_role["xu_train"].isdisjoint(by_role["xu_test"])
    assert by_role["xu_val"].isdisjoint(by_role["xu_test"])

    with pytest.raises(ValueError):
        assign_xu2026_gene_splits(clean_genes, split_guard=guard, train_frac=0.0, val_frac=0.2)
    with pytest.raises(ValueError):
        assign_xu2026_gene_splits(clean_genes, split_guard=guard, train_frac=0.5, val_frac=0.0)
    with pytest.raises(ValueError):
        assign_xu2026_gene_splits(clean_genes, split_guard=guard, train_frac=0.6, val_frac=0.4)


# ---------------------------------------------------------------------------
# 3. ProteoformSurvivalModel, Leakage Guard, Roundtrip, Concordance & Bootstrap CI
# ---------------------------------------------------------------------------


def _build_synthetic_xu_cohort(
    n_genes: int,
    split_role: str,
    *,
    gene_offset: int = 0,
) -> list[XuProteoformObservation]:
    """Synthetic multi-isoform cohort where canonical non-NMD isoforms are MS-detected while
    higher-RNA PTC-NMD isoforms are NOT MS-detected, testing survival lift over RNA-only baseline."""
    rng = np.random.default_rng(1234 + gene_offset)
    exons = (ExonInterval(100, 199), ExonInterval(300, 399), ExonInterval(500, 699))  # len 400, J2=200
    obs: list[XuProteoformObservation] = []
    for i in range(n_genes):
        gid = f"ENSG000005{gene_offset + i:05d}"
        # Isoform 1: canonical coding, stop in last exon (orf_end=340 > J2=200), MS detected,
        # intentionally moderate RNA so RNA-only baseline ranks the NMD isoform first on most genes.
        rna_good = float(rng.uniform(20.0, 50.0))
        rna_nmd = float(rng.uniform(70.0, 150.0))
        rna_uorf = float(rng.uniform(10.0, 30.0))
        rna_tot = rna_good + rna_nmd + rna_uorf

        rec_good = _make_tx_record(
            f"{gid}_T1",
            gid,
            exons=exons,
            orf_start_1based=15,
            orf_end_1based=340,
            utr3_length_nt=60,
            rna_tpm_or_count=rna_good,
            rna_gene_fraction=rna_good / rna_tot,
            uniprot_canonical_match=True,
            is_annotated_fsm=True,
            coding_exon_count=3,
        )
        ejc_good = evaluate_ejc_nmd(rec_good)
        obs.append(
            XuProteoformObservation(
                record=rec_good,
                ejc_nmd=ejc_good,
                ms_detected=True,
                ms_best_qvalue=0.001,
                ms_peptide_count=4,
                reference_is_nmd=False,
                split_role=split_role,  # type: ignore[arg-type]
            )
        )

        # Isoform 2: PTC-NMD (orf_end=110, distance=90 >= 50), higher RNA, NOT MS-detected.
        rec_nmd = _make_tx_record(
            f"{gid}_T2",
            gid,
            exons=exons,
            orf_start_1based=15,
            orf_end_1based=110,
            utr3_length_nt=290,
            rna_tpm_or_count=rna_nmd,
            rna_gene_fraction=rna_nmd / rna_tot,
            uniprot_canonical_match=False,
            is_annotated_fsm=False,
            coding_exon_count=2,
        )
        ejc_nmd = evaluate_ejc_nmd(rec_nmd)
        obs.append(
            XuProteoformObservation(
                record=rec_nmd,
                ejc_nmd=ejc_nmd,
                ms_detected=False,
                ms_best_qvalue=None,
                ms_peptide_count=0,
                reference_is_nmd=True,
                split_role=split_role,  # type: ignore[arg-type]
            )
        )

        # Isoform 3: short uORF-repressed non-canonical isoform, NOT MS-detected.
        rec_uorf = _make_tx_record(
            f"{gid}_T3",
            gid,
            exons=exons,
            orf_start_1based=120,
            orf_end_1based=210,
            has_upstream_uorf=True,
            uorf_count=3,
            utr3_length_nt=190,
            rna_tpm_or_count=rna_uorf,
            rna_gene_fraction=rna_uorf / rna_tot,
            uniprot_canonical_match=False,
            is_annotated_fsm=False,
            coding_exon_count=2,
        )
        ejc_uorf = evaluate_ejc_nmd(rec_uorf)
        obs.append(
            XuProteoformObservation(
                record=rec_uorf,
                ejc_nmd=ejc_uorf,
                ms_detected=False,
                ms_best_qvalue=None,
                ms_peptide_count=0,
                reference_is_nmd=False,
                split_role=split_role,  # type: ignore[arg-type]
            )
        )
    return obs


def test_proteoform_survival_model_leakage_roundtrip_and_concordance() -> None:
    train_obs = _build_synthetic_xu_cohort(40, "xu_train", gene_offset=0)
    val_obs = _build_synthetic_xu_cohort(30, "xu_val", gene_offset=100)
    test_obs = _build_synthetic_xu_cohort(30, "xu_test", gene_offset=200)

    # Feature vector contract & flag isolation
    rec0 = train_obs[0].record
    ejc0 = train_obs[0].ejc_nmd
    f_full = extract_proteoform_features(rec0, ejc0, include_rna_expression=True, include_uniprot_canonical=True)
    f_seq = extract_proteoform_features(rec0, ejc0, include_rna_expression=False, include_uniprot_canonical=False)
    assert f_full.ndim == 1 and f_full.dtype == np.float64 and np.all(np.isfinite(f_full))
    assert f_seq.ndim == 1 and f_seq.dtype == np.float64 and np.all(np.isfinite(f_seq))

    rec0_perturbed = replace(
        rec0,
        rna_tpm_or_count=rec0.rna_tpm_or_count * 10.0 + 500.0,
        rna_gene_fraction=min(1.0, max(0.0, 1.0 - rec0.rna_gene_fraction)),
        uniprot_canonical_match=not rec0.uniprot_canonical_match,
    )
    f_seq_perturbed = extract_proteoform_features(
        rec0_perturbed,
        ejc0,
        include_rna_expression=False,
        include_uniprot_canonical=False,
    )
    f_full_perturbed = extract_proteoform_features(
        rec0_perturbed,
        ejc0,
        include_rna_expression=True,
        include_uniprot_canonical=True,
    )
    assert np.array_equal(f_seq, f_seq_perturbed)
    assert not np.allclose(f_full, f_full_perturbed)

    # Leakage & invalid fit guards
    model = ProteoformSurvivalModel(ProteoformSurvivalConfig(ridge_l2=1.0, seed=7))
    with pytest.raises(ValueError):
        model.fit([])
    with pytest.raises(ValueError):
        model.fit([*train_obs, val_obs[0]])
    with pytest.raises(ValueError):
        model.fit([*train_obs, test_obs[0]])
    with pytest.raises(ValueError):
        model.fit([o for o in train_obs if o.ms_detected])  # single-class labels

    # Valid train-only fit
    model.fit(train_obs)
    assert model.is_fitted is True
    assert model.weights is not None and np.all(np.isfinite(model.weights))

    # Predictions finite and strictly in (0, 1)
    test_records = [o.record for o in test_obs]
    batch_preds = model.predict_batch(test_records)
    assert len(batch_preds) == len(test_records)
    for rec, pred in zip(test_records, batch_preds, strict=True):
        one = model.predict_one(rec)
        assert pred.survival_prob == pytest.approx(one.survival_prob, abs=1e-15)
        assert np.isfinite(pred.survival_prob)
        assert 0.0 < pred.survival_prob < 1.0
        assert np.isfinite(pred.logit_score)

    # JSON to_dict / from_dict roundtrip
    raw_dict = model.to_dict()
    reloaded = ProteoformSurvivalModel.from_dict(json.loads(json.dumps(raw_dict)))
    assert reloaded.is_fitted is True
    for rec, orig_pred in zip(test_records[:12], batch_preds[:12], strict=True):
        rt_pred = reloaded.predict_one(rec)
        assert abs(rt_pred.survival_prob - orig_pred.survival_prob) < 1e-12
        assert abs(rt_pred.logit_score - orig_pred.logit_score) < 1e-12

    # EJC-NMD audit metrics
    nmd_metrics = evaluate_ejc_nmd_rule(test_obs)
    assert nmd_metrics.n_evaluated == len(test_obs)
    assert nmd_metrics.accuracy == pytest.approx(1.0)
    assert nmd_metrics.f1 == pytest.approx(1.0)

    # Held-out MS proteoform concordance & bootstrap CI
    report = evaluate_proteoform_concordance(test_obs, model, split_name="xu_test", n_bootstrap=200, seed=11)
    assert report.split_name == "xu_test"
    assert report.n_genes == 30
    assert report.n_transcripts == 90
    assert report.model_concordance > 0.85
    assert report.rna_only_baseline_concordance < 0.25
    assert report.concordance_lift == pytest.approx(report.model_concordance - report.rna_only_baseline_concordance, abs=1e-12)
    assert report.concordance_lift > 0.5
    assert report.auroc > 0.90
    assert report.bootstrap_ci_low > 0.0
    assert report.bootstrap_ci_high >= report.bootstrap_ci_low
    assert report.ci_strictly_positive is True


# ---------------------------------------------------------------------------
# 4. Xu et al. 2026 Parsers (GTF, best_orf TSV/zip, hybrid_percolator, expression)
# ---------------------------------------------------------------------------


def test_xu2026_parsers_gtf_orf_percolator_and_expression(tmp_path: Path) -> None:
    # 1) GTF exons parser
    gtf_path = tmp_path / "sample.gtf"
    gtf_path.write_text(
        "\n".join(
            [
                "# comment line",
                'chr1\tGENCODE\ttranscript\t100\t599\t.\t+\t.\tgene_id "G1"; transcript_id "PB.1.1";',
                'chr1\tGENCODE\texon\t500\t599\t.\t+\t.\tgene_id "G1"; transcript_id "PB.1.1";',
                'chr1\tGENCODE\texon\t100\t199\t.\t+\t.\tgene_id "G1"; transcript_id "PB.1.1";',
                'chr2\tGENCODE\texon\t200\t299\t.\t-\t.\tgene_id "G2"; transcript_id "PB.2.1";',
                'chr2\tGENCODE\texon\t400\t549\t.\t-\t.\tgene_id "G2"; transcript_id "PB.2.1";',
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    all_exons = parse_xu2026_gtf_exons(gtf_path)
    assert set(all_exons.keys()) == {"PB.1.1", "PB.2.1"}
    chrom1, strand1, ex1 = all_exons["PB.1.1"]
    assert chrom1 == "chr1" and strand1 == "+" and len(ex1) == 2
    assert sum(e.length() for e in ex1) == 200

    filtered_exons = parse_xu2026_gtf_exons(gtf_path, allowed_transcripts=frozenset({"PB.2.1"}))
    assert set(filtered_exons.keys()) == {"PB.2.1"}
    assert filtered_exons["PB.2.1"][1] == "-"

    # 2) best_orf.tsv (plain TSV and zip archive)
    orf_tsv_content = "\n".join(
        [
            "pb_acc\tlen\torf_start\torf_end\torf_len",
            "PB.1.1\t200\t11\t160\t150",
            "PB.2.1\t250\t21\t200\t180",
        ]
    ) + "\n"
    orf_tsv = tmp_path / "best_orf.tsv"
    orf_tsv.write_text(orf_tsv_content, encoding="utf-8")
    orfs_plain = parse_xu2026_best_orf(orf_tsv)
    assert orfs_plain["PB.1.1"] == (200, 11, 160, 150)
    assert orfs_plain["PB.2.1"] == (250, 21, 200, 180)

    orf_zip = tmp_path / "best_orf.zip"
    with zipfile.ZipFile(orf_zip, "w") as zf:
        zf.writestr("nested/best_orf.tsv", orf_tsv_content)
    orfs_zip = parse_xu2026_best_orf(orf_zip, zip_member="nested/best_orf.tsv")
    assert orfs_zip == orfs_plain

    # 3) hybrid_percolator.tsv (q-filter and comma-separated proteinIds)
    perc_content = "\n".join(
        [
            "PSMId\tscore\tq-value\tposterior_error_prob\tpeptide\tproteinIds",
            "psm1\t5.2\t0.002\t0.0001\tPEPTIDEA\tPB.1.1,PB.1.2",
            "psm2\t4.1\t0.008\t0.0005\tPEPTIDEB\tPB.1.1",
            "psm3\t1.0\t0.050\t0.0400\tPEPTIDEC\tPB.2.1",
            "psm4\t3.5\t0.010\t0.0020\tPEPTIDED\tPB.3.1",
        ]
    ) + "\n"
    perc_tsv = tmp_path / "hybrid_percolator.tsv"
    perc_tsv.write_text(perc_content, encoding="utf-8")
    ms_hits = parse_xu2026_percolator_ms(perc_tsv, q_threshold=0.01)
    assert "PB.1.1" in ms_hits
    assert "PB.1.2" in ms_hits
    assert "PB.3.1" in ms_hits  # boundary q == 0.01 included
    assert "PB.2.1" not in ms_hits  # q == 0.05 excluded
    assert ms_hits["PB.1.1"][0] == pytest.approx(0.002)
    assert ms_hits["PB.1.1"][1] == 2
    assert ms_hits["PB.1.2"][0] == pytest.approx(0.002)
    assert ms_hits["PB.1.2"][1] == 1

    perc_zip = tmp_path / "percolator.zip"
    with zipfile.ZipFile(perc_zip, "w") as zf:
        zf.writestr("hybrid_percolator.tsv", perc_content)
    assert parse_xu2026_percolator_ms(perc_zip, q_threshold=0.01) == ms_hits

    # 4) expression counts (.tsv, .tsv.gz, .json)
    expr_tsv_text = "transcript_id\tday30_rep1\tday30_rep2\tother_rep1\nPB.1.1\t10.0\t20.0\t100.0\nPB.2.1\t4.0\t6.0\t50.0\n"
    expr_tsv = tmp_path / "expr.tsv"
    expr_tsv.write_text(expr_tsv_text, encoding="utf-8")
    counts_tsv = load_xu2026_expression_counts(expr_tsv, sample_prefix="day30")
    assert counts_tsv["PB.1.1"] > counts_tsv["PB.2.1"] > 0.0

    expr_gz = tmp_path / "expr.tsv.gz"
    with gzip.open(expr_gz, "wt", encoding="utf-8") as gz:
        gz.write(expr_tsv_text)
    counts_gz = load_xu2026_expression_counts(expr_gz, sample_prefix="day30")
    assert counts_gz == pytest.approx(counts_tsv)

    expr_json = tmp_path / "expr.json"
    expr_json.write_text(json.dumps({"PB.1.1": 15.0, "PB.2.1": 5.0}), encoding="utf-8")
    counts_json = load_xu2026_expression_counts(expr_json, sample_prefix=None)
    assert counts_json["PB.1.1"] == pytest.approx(15.0)
    assert counts_json["PB.2.1"] == pytest.approx(5.0)


# ---------------------------------------------------------------------------
# 5. Domains, IDR Safety Audit, Membrane Topology & Fail-Closed Boltz-2 Gate
# ---------------------------------------------------------------------------


def _make_structural_profile(
    gene_id: str,
    *,
    is_membrane: bool = False,
    aa_len: int = 500,
) -> GeneStructuralProfile:
    regions: list[ProteinRegionAnnotation] = [
        ProteinRegionAnnotation(
            region_id=f"{gene_id}_RRM",
            name="RRM_1",
            kind="rigid_domain",
            source="interpro",
            aa_start=51,
            aa_end=150,
            mean_plddt=92.0,
            is_interface_core=True,
        ),
        ProteinRegionAnnotation(
            region_id=f"{gene_id}_IDR",
            name="Disordered_linker",
            kind="idr",
            source="uniprot",
            aa_start=251,
            aa_end=350,
            mean_plddt=42.0,
            is_interface_core=False,
        ),
        ProteinRegionAnnotation(
            region_id=f"{gene_id}_BIND",
            name="Active_site",
            kind="binding_site",
            source="uniprot",
            aa_start=100,
            aa_end=120,
            mean_plddt=95.0,
            is_interface_core=True,
        ),
    ]
    if is_membrane:
        regions.append(
            ProteinRegionAnnotation(
                region_id=f"{gene_id}_TM",
                name="TM_helix_1",
                kind="transmembrane",
                source="hpa",
                aa_start=401,
                aa_end=430,
                mean_plddt=86.0,
                is_interface_core=False,
            )
        )
    return GeneStructuralProfile(
        gene_id=gene_id,
        gene_symbol=f"SYM_{gene_id}",
        uniprot_accession=f"P{gene_id[-5:]}",
        canonical_aa_length=aa_len,
        regions=tuple(regions),
        hpa_compartments=("membrane",) if is_membrane else ("nuclear",),
        is_membrane_protein=is_membrane,
        mean_afdb_plddt=78.5,
    )


def test_domains_idr_bounds_ordering_and_membrane_topology_switch() -> None:
    profile = _make_structural_profile("ENSG00000111111", is_membrane=True, aa_len=500)

    # Full canonical retention
    full_delta = compute_isoform_structural_delta(profile, "TX_FULL", [(1, 500)], is_ptc_nmd=False, survival_prob=0.95)
    for val in (
        full_delta.rigid_domain_retention,
        full_delta.idr_retention,
        full_delta.transmembrane_retention,
        full_delta.binding_site_retention,
        full_delta.rigid_domain_disruption,
        full_delta.idr_disruption,
        full_delta.structural_disruption_score,
    ):
        assert 0.0 <= val <= 1.0
    assert full_delta.rigid_domain_retention == pytest.approx(1.0)
    assert full_delta.idr_retention == pytest.approx(1.0)
    assert full_delta.rigid_domain_disruption == pytest.approx(1.0 - full_delta.rigid_domain_retention, abs=1e-12)
    assert full_delta.idr_disruption == pytest.approx(1.0 - full_delta.idr_retention, abs=1e-12)
    assert full_delta.membrane_topology_switched is False

    # Excise 100-aa rigid domain [51, 150] vs equal-length 100-aa IDR [251, 350]
    rigid_excised = compute_isoform_structural_delta(
        profile,
        "TX_NO_RIGID",
        [(1, 50), (151, 500)],
        is_ptc_nmd=False,
        survival_prob=0.90,
    )
    idr_excised = compute_isoform_structural_delta(
        profile,
        "TX_NO_IDR",
        [(1, 250), (351, 500)],
        is_ptc_nmd=False,
        survival_prob=0.90,
    )
    assert rigid_excised.rigid_domain_disruption == pytest.approx(1.0)
    assert idr_excised.idr_disruption == pytest.approx(1.0)
    assert rigid_excised.structural_disruption_score > idr_excised.structural_disruption_score
    assert 0.0 <= rigid_excised.structural_disruption_score <= 1.0
    assert 0.0 <= idr_excised.structural_disruption_score <= 1.0

    # Membrane topology switch when transmembrane helix [401, 430] is excised
    tm_excised = compute_isoform_structural_delta(
        profile,
        "TX_NO_TM",
        [(1, 400), (431, 500)],
        is_ptc_nmd=False,
        survival_prob=0.90,
    )
    assert tm_excised.transmembrane_retention == pytest.approx(0.0)
    assert tm_excised.membrane_topology_switched is True

    # Audit >= 95% rigid-domain > IDR disruption ordering across a panel of 25 proteins
    profiles = [_make_structural_profile(f"ENSG000001{i:05d}", is_membrane=(i % 3 == 0), aa_len=450 + i * 5) for i in range(25)]
    audit = run_idr_safety_audit(profiles, pass_threshold=0.95)
    assert audit.n_proteins_tested == 25
    assert audit.pass_rate >= 0.95
    assert audit.passed is True
    assert audit.min_margin > 0.0
    assert audit.mean_margin > 0.0


def test_boltz2_cofolding_gate_fail_closed_and_allow() -> None:
    assert DEFAULT_RIGID_PLDDT_MIN == pytest.approx(70.0)
    assert DEFAULT_MAX_IDR_OVERLAP_FRACTION == pytest.approx(0.5)
    assert 0.0 < DEFAULT_MIN_BOLTZ2_IPTM < 1.0
    assert "boltz" in APPROVED_COFOLDING_MODEL_ID.lower()
    assert APPROVED_COFOLDING_LICENSE.upper() == "MIT"

    seq_a = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQQIAAALEHHHHHH"
    seq_b = "GSVQELKQRLQALREKLEQLEQENQELKQRLQALREKLEQLEQENQELKQRLQALREKLEQLEQENQELKQRLQALREKLEQLE"

    good_candidate = Boltz2CandidateInterface(
        candidate_id="CAND_OK_PPI",
        gene_a="ENSG00000200001",
        gene_b="ENSG00000200002",
        transcript_a="ENST00000200001",
        transcript_b="ENST00000200002",
        sequence_a=seq_a,
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=88.5,
        interface_idr_overlap_fraction=0.10,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.82,
    )
    ok_dec = gate_boltz2_cofolding_candidate(good_candidate)
    assert ok_dec.allowed is True
    assert ok_dec.verdict == "ALLOW_BOLTZ2"
    assert ok_dec.yaml_payload is not None and len(ok_dec.yaml_payload) > 0
    assert ok_dec.yaml_payload == build_boltz2_yaml_spec(good_candidate)
    assert seq_a in ok_dec.yaml_payload
    assert seq_b in ok_dec.yaml_payload

    # Grounded protein-RNA interface allowed
    grounded_rna = Boltz2CandidateInterface(
        candidate_id="CAND_OK_RNA",
        gene_a="ENSG00000200001",
        gene_b="RNA_MOTIF_1",
        transcript_a="ENST00000200001",
        transcript_b=None,
        sequence_a=seq_a,
        sequence_b_or_rna="AUGCUAGCUAGCUAGCUAGCUAGC",
        interaction_type="protein_rna",
        interface_mean_plddt=84.0,
        interface_idr_overlap_fraction=0.15,
        has_experimental_rna_binding_support=True,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.78,
    )
    rna_ok = gate_boltz2_cofolding_candidate(grounded_rna)
    assert rna_ok.allowed is True
    assert rna_ok.verdict == "ALLOW_BOLTZ2"
    assert rna_ok.yaml_payload is not None

    # 1) Block AlphaFold 3 / eval-only model
    af3_cand = Boltz2CandidateInterface(
        candidate_id="CAND_AF3",
        gene_a="G1",
        gene_b="G2",
        transcript_a="T1",
        transcript_b="T2",
        sequence_a=seq_a,
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=92.0,
        interface_idr_overlap_fraction=0.05,
        model_id="alphafold3",
        observed_iptm=0.90,
    )
    af3_dec = gate_boltz2_cofolding_candidate(af3_cand)
    assert af3_dec.allowed is False
    assert af3_dec.verdict == "BLOCK_EVAL_ONLY_MODEL"
    assert af3_dec.yaml_payload is None

    # 2) Block custom eval-only model via OpenWeightLicenseRegistry
    reg = OpenWeightLicenseRegistry(
        specs=(
            ModelLicenseSpec(
                model_id="custom/eval-only-folder",
                role="joint",
                license_id="non-commercial",
                gated=False,
                eval_only=True,
                source_url="https://example.org/eval-only",
            ),
        )
    )
    eval_only_cand = Boltz2CandidateInterface(
        candidate_id="CAND_EVAL_REG",
        gene_a="G1",
        gene_b="G2",
        transcript_a="T1",
        transcript_b="T2",
        sequence_a=seq_a,
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=90.0,
        interface_idr_overlap_fraction=0.05,
        model_id="custom/eval-only-folder",
        observed_iptm=0.85,
    )
    reg_dec = gate_boltz2_cofolding_candidate(eval_only_cand, license_registry=reg)
    assert reg_dec.allowed is False
    assert reg_dec.verdict == "BLOCK_EVAL_ONLY_MODEL"
    assert reg_dec.yaml_payload is None

    # 3) allow_eval_only_models=True must fail-closed (ValueError at config or gate time)
    with pytest.raises(ValueError):
        bad_cfg = Boltz2CofoldSafetyConfig(allow_eval_only_models=True)
        gate_boltz2_cofolding_candidate(good_candidate, config=bad_cfg)

    # 4) Block low pLDDT (< 70)
    low_plddt = Boltz2CandidateInterface(
        candidate_id="CAND_LOW_PLDDT",
        gene_a="G1",
        gene_b="G2",
        transcript_a="T1",
        transcript_b="T2",
        sequence_a=seq_a,
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=55.0,
        interface_idr_overlap_fraction=0.10,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.80,
    )
    low_plddt_dec = gate_boltz2_cofolding_candidate(low_plddt)
    assert low_plddt_dec.allowed is False
    assert low_plddt_dec.verdict == "BLOCK_LOW_PLDDT"
    assert low_plddt_dec.yaml_payload is None

    # 5) Block high IDR overlap (> 50%)
    high_idr = Boltz2CandidateInterface(
        candidate_id="CAND_HIGH_IDR",
        gene_a="G1",
        gene_b="G2",
        transcript_a="T1",
        transcript_b="T2",
        sequence_a=seq_a,
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=85.0,
        interface_idr_overlap_fraction=0.75,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.80,
    )
    high_idr_dec = gate_boltz2_cofolding_candidate(high_idr)
    assert high_idr_dec.allowed is False
    assert high_idr_dec.verdict == "BLOCK_IDR_OVERLAP"
    assert high_idr_dec.yaml_payload is None

    # 6) Block ungrounded protein-RNA decoy
    rna_decoy = Boltz2CandidateInterface(
        candidate_id="CAND_RNA_DECOY",
        gene_a="G1",
        gene_b="RNA_DECOY",
        transcript_a="T1",
        transcript_b=None,
        sequence_a=seq_a,
        sequence_b_or_rna="AUGCUAGCUAGCUAGCUAGCUAGC",
        interaction_type="protein_rna",
        interface_mean_plddt=86.0,
        interface_idr_overlap_fraction=0.10,
        has_experimental_rna_binding_support=False,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.85,
    )
    decoy_dec = gate_boltz2_cofolding_candidate(rna_decoy)
    assert decoy_dec.allowed is False
    assert decoy_dec.verdict == "BLOCK_PROTEIN_RNA_DECOY"
    assert decoy_dec.yaml_payload is None

    # 7) Block low observed ipTM
    low_iptm = Boltz2CandidateInterface(
        candidate_id="CAND_LOW_IPTM",
        gene_a="G1",
        gene_b="G2",
        transcript_a="T1",
        transcript_b="T2",
        sequence_a=seq_a,
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=88.0,
        interface_idr_overlap_fraction=0.10,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.20,
    )
    low_iptm_dec = gate_boltz2_cofolding_candidate(low_iptm)
    assert low_iptm_dec.allowed is False
    assert low_iptm_dec.verdict == "BLOCK_LOW_IPTM"
    assert low_iptm_dec.yaml_payload is None

    # 8) Block invalid/empty input sequence
    invalid_seq = Boltz2CandidateInterface(
        candidate_id="CAND_INVALID_SEQ",
        gene_a="G1",
        gene_b="G2",
        transcript_a="T1",
        transcript_b="T2",
        sequence_a="",
        sequence_b_or_rna=seq_b,
        interaction_type="protein_protein",
        interface_mean_plddt=88.0,
        interface_idr_overlap_fraction=0.10,
        model_id=APPROVED_COFOLDING_MODEL_ID,
        observed_iptm=0.80,
    )
    invalid_dec = gate_boltz2_cofolding_candidate(invalid_seq)
    assert invalid_dec.allowed is False
    assert invalid_dec.verdict == "BLOCK_INVALID_INPUT"
    assert invalid_dec.yaml_payload is None


def test_proteoform_and_region_input_validation_invariants() -> None:
    with pytest.raises(ValueError):
        ExonInterval(start=0, end=100)
    with pytest.raises(ValueError):
        ExonInterval(start=200, end=100)
    with pytest.raises(ValueError):
        ProteinRegionAnnotation("R1", "Bad", "rigid_domain", "uniprot", aa_start=100, aa_end=50)
    with pytest.raises(ValueError):
        ProteinRegionAnnotation("R2", "BadPLDDT", "rigid_domain", "afdb", aa_start=1, aa_end=50, mean_plddt=120.0)
    with pytest.raises(ValueError):
        ProteoformSurvivalConfig(ejc_threshold_nt=0)
    with pytest.raises(ValueError):
        ProteoformSurvivalConfig(ridge_l2=0.0)

