"""Blind contract & invariant tests for `read2iso.stage3.eval_gs3` (`M15-T4`).

Written strictly against `src/read2iso/stage3/eval_gs3.pyi` and related `.pyi` stubs without reading `src/` bodies.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
from scipy import sparse

from read2iso.likelihoods import ReadLikelihoods
from read2iso.stage1r.bench import (
    DatasetRecord,
    IsoPerturbManifest,
    PerturbationSample,
    SplitPolicy,
    build_split_assignments,
    compute_manifest_sha256,
)
from read2iso.stage1r.tokenizer_v2 import DesignIdentifiabilityReport
from read2iso.stage2.baselines import BaselinePrediction
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2Dataset,
    build_within_platform_contrasts,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage3.domains_idr import (
    GeneStructuralProfile,
    IdrSafetyAuditReport,
    IsoformStructuralDelta,
    ProteinRegionAnnotation,
    compute_isoform_structural_delta,
)
from read2iso.stage3.eval_gs3 import (
    EJC_NMD_ACCURACY_THRESHOLD,
    EJC_NMD_F1_THRESHOLD,
    GATE_GS3_SCHEMA_VERSION,
    IDR_SAFETY_THRESHOLD,
    MS_CONCORDANCE_THRESHOLD,
    build_default_unresolved_dimensions,
    classify_contrast_regime,
    compute_complex_mate_precision_at_k,
    evaluate_gate_gs3,
    gate_gs3_report_to_dict,
    run_goodarzi_causal_chain_audit,
)
from read2iso.stage3.feedback import (
    SelectivePredictionCurve,
    Zo1OperatorDiagnostics,
    project_logits_to_simplex,
)
from read2iso.stage3.ppi_rewire import (
    GeneIsoformPpiKernel,
    RawPpiEdge,
    StringChannelHygieneConfig,
    StringChannelScores,
    StringHygieneAudit,
    build_gene_isoform_ppi_kernel,
    filter_leak_free_ppi_edges,
)
from read2iso.stage3.proteoform import (
    EjcNmdAuditMetrics,
    ProteoformConcordanceReport,
)


def _make_identifiability(gene_id: str, n_reads: int, n_isoforms: int) -> DesignIdentifiabilityReport:
    return DesignIdentifiabilityReport(
        gene_id=gene_id,
        n_reads=n_reads,
        n_isoforms=n_isoforms,
        numerical_rank=n_isoforms,
        nullspace_dim=0,
        kappa_design=1.4,
        singular_values=np.linspace(2.0, 1.4, n_isoforms, dtype=np.float64),
        collinear_pairs=(),
        zero_support_isoforms=(),
        status="IDENTIFIABLE",
    )


def _make_read_likelihoods(gene_id: str, sample_id: str, pi: np.ndarray, *, n_reads: int = 120) -> ReadLikelihoods:
    k = len(pi)
    counts = np.maximum(1, np.round(pi * n_reads).astype(int))
    total = int(counts.sum())
    rows = np.arange(total, dtype=np.int64)
    cols = np.repeat(np.arange(k, dtype=np.int64), counts)
    mat = sparse.csr_array((np.ones(total, dtype=np.float64), (rows, cols)), shape=(total, k), dtype=np.float64)
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=mat)


def _make_sample(
    sample_id: str,
    gene_id: str,
    *,
    cell_context: str,
    perturbation_id: str,
    is_control: bool,
    pi: np.ndarray,
    anchor_pi: np.ndarray,
) -> GeneLayerBSample:
    k = len(pi)
    raw = np.log(np.clip(anchor_pi, 1e-6, 1.0))
    anchor_logits = (raw - np.mean(raw)).astype(np.float64)
    b_tilde = np.array([[-0.5, -0.5], [+0.5, -0.5], [-0.5, +0.5]], dtype=np.float64)[:k, :]
    liks = _make_read_likelihoods(gene_id, sample_id, pi)
    return GeneLayerBSample(
        sample_id=sample_id,
        cohort_id="SYNTH_GS3",
        cell_context=cell_context,
        perturbation_id=perturbation_id,
        moa_family="control" if is_control else "spliceosome",
        platform="PACBIO_KINNEX",
        batch_id="B1",
        is_control=is_control,
        gene_id=gene_id,
        transcript_ids=tuple(f"{gene_id}_T{i + 1}" for i in range(k)),
        has_unk=False,
        likelihoods=liks,
        identifiability=_make_identifiability(gene_id, liks.a.shape[0], k),
        identifiability_weight=1.0,
        anchor_logits=anchor_logits,
        b_tilde=b_tilde,
        active_pairs=((0, 1),),
        site_choice0_features=np.zeros((2, 4), dtype=np.float64),
        site_choice1_features=np.ones((2, 4), dtype=np.float64),
        pair_distances=np.array([120.0], dtype=np.float64),
        isoform_features=np.zeros((k, 3), dtype=np.float64),
        unk_features=np.zeros((2,), dtype=np.float64),
        is_mode_b_expanded=False,
    )


def _make_pred_from_pi(sample: GeneLayerBSample, pi: np.ndarray, model_name: str) -> BaselinePrediction:
    logits = np.log(np.clip(pi, 1e-8, 1.0)).astype(np.float64)
    logits = logits - float(np.mean(logits))
    return BaselinePrediction(
        sample_id=sample.sample_id,
        gene_id=sample.gene_id,
        model_name=model_name,
        biological_logits=logits,
        pi_biological=project_logits_to_simplex(logits),
        delta_h_tilde=np.zeros((sample.b_tilde.shape[1],), dtype=np.float64),
        delta_j=np.zeros((len(sample.active_pairs),), dtype=np.float64),
    )


def _make_split_guard(
    test_sample_ids: tuple[str, ...],
    clean_gene_ids: tuple[str, ...],
    *,
    locked_sample_id: str = "S_LOCKED_CHR8",
    forbidden_gene_id: str = "ENSG00000100001",
) -> Stage2SplitGuard:
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset({forbidden_gene_id}),
        heldout_cell_contexts=frozenset({"Neuron"}),
        heldout_perturbations=frozenset({"TARDBP_KD"}),
        heldout_moa_families=frozenset({"heldout_moa"}),
        val_fraction=0.2,
        seed=42,
        allow_training_on_eval_only_outputs=False,
    )
    dataset = DatasetRecord(
        cohort_id="SYNTH_GS3",
        title="Synthetic Gate GS3 Cohort",
        citation_id="SYNTH2026",
        access_status="PUBLIC_VERIFIED",
        accessions=("SYNTH002",),
        repository="GEO",
        platforms=("PACBIO_KINNEX",),
        modalities=("long_read_rna",),
        organism="Homo sapiens",
        n_samples=len(test_sample_ids) + 1,
        n_perturbations=2,
        license_note="CC-BY-4.0",
        provenance_url="https://example.org/synth-gs3",
    )
    manifest_samples = [
        PerturbationSample(
            sample_id=sid,
            cohort_id="SYNTH_GS3",
            cell_context="Neuron",
            perturbation_id="TARDBP_KD",
            moa_family="spliceosome",
            platform="PACBIO_KINNEX",
            chromosomes=("chr1",),
            gene_ids=clean_gene_ids,
            is_control=("CTRL" in sid),
        )
        for sid in test_sample_ids
    ]
    manifest_samples.append(
        PerturbationSample(
            sample_id=locked_sample_id,
            cohort_id="SYNTH_GS3",
            cell_context="Neuron",
            perturbation_id="TARDBP_KD",
            moa_family="spliceosome",
            platform="PACBIO_KINNEX",
            chromosomes=("chr8",),
            gene_ids=(forbidden_gene_id,),
            is_control=False,
        )
    )
    assignments = build_split_assignments(manifest_samples, policy)
    sha = compute_manifest_sha256("1.0", (dataset,), manifest_samples, policy, assignments)
    manifest = IsoPerturbManifest(
        schema_version="1.0",
        created_utc="2026-12-05T00:00:00Z",
        datasets=(dataset,),
        samples=tuple(manifest_samples),
        policy=policy,
        assignments=assignments,
        manifest_sha256=sha,
    )
    gene_chroms = {g: "chr1" for g in clean_gene_ids}
    gene_chroms[forbidden_gene_id] = "chr8"
    return Stage2SplitGuard(
        manifest=manifest,
        forbidden_gene_ids=frozenset({forbidden_gene_id}),
        gene_chromosomes=gene_chroms,
    )


def _build_gate_gs3_fixture() -> dict[str, object]:
    """Construct a complete, passing synthetic Gate G-S3 fixture over 12 clean genes."""
    gene_ids = tuple(f"ENSG000002{i:05d}" for i in range(12))
    raw_edges = [
        RawPpiEdge(
            gene_ids[i],
            gene_ids[(i + 1) % len(gene_ids)],
            "string_v12_exp_db",
            StringChannelScores(experimental=0.82, database=0.55),
        )
        for i in range(len(gene_ids))
    ]
    edges, hygiene_audit = filter_leak_free_ppi_edges(
        raw_edges,
        config=StringChannelHygieneConfig(min_confidence=0.7, top_m_neighbors=32),
    )

    survival_by_gene: dict[str, dict[str, float]] = {}
    deltas_by_gene: dict[str, dict[str, IsoformStructuralDelta]] = {}
    tx_order: dict[str, tuple[str, ...]] = {}
    for idx, gid in enumerate(gene_ids):
        profile = GeneStructuralProfile(
            gene_id=gid,
            gene_symbol=f"SYM{idx}",
            uniprot_accession=f"P100{idx:02d}",
            canonical_aa_length=400,
            regions=(
                ProteinRegionAnnotation(f"{gid}_DOM", "RRM", "rigid_domain", "interpro", 51, 150, mean_plddt=92.0, is_interface_core=True),
                ProteinRegionAnnotation(f"{gid}_IDR", "IDR", "idr", "uniprot", 251, 350, mean_plddt=42.0, is_interface_core=False),
            ),
            hpa_compartments=("nuclear",),
            is_membrane_protein=False,
            mean_afdb_plddt=78.0,
        )
        t1, t2, t3 = f"{gid}_T1", f"{gid}_T2", f"{gid}_T3"
        tx_order[gid] = (t1, t2, t3)
        survival_by_gene[gid] = {t1: 0.94, t2: 0.55, t3: 0.10}
        deltas_by_gene[gid] = {
            t1: compute_isoform_structural_delta(profile, t1, [(1, 400)], is_ptc_nmd=False, survival_prob=0.94),
            t2: compute_isoform_structural_delta(profile, t2, [(1, 50), (151, 400)], is_ptc_nmd=False, survival_prob=0.55),
            t3: compute_isoform_structural_delta(profile, t3, [(1, 100)], is_ptc_nmd=True, survival_prob=0.10),
        }

    ppi_kernel = build_gene_isoform_ppi_kernel(
        gene_ids=gene_ids,
        leak_free_edges=edges,
        isoform_survival_by_gene=survival_by_gene,
        structural_deltas_by_gene=deltas_by_gene,
        transcript_order_by_gene=tx_order,
        hygiene_audit=hygiene_audit,
    )

    samples: list[GeneLayerBSample] = []
    primary_preds: dict[tuple[str, str], BaselinePrediction] = {}
    static_preds: dict[tuple[str, str], BaselinePrediction] = {}
    base_preds: dict[tuple[str, str], BaselinePrediction] = {}
    zo1_k_iso_preds: dict[tuple[str, str], BaselinePrediction] = {}
    zo1_gene_preds: dict[tuple[str, str], BaselinePrediction] = {}

    contexts_perts = (
        ("HepG2", "PTBP1_KD"),   # Transport
        ("HepG2", "TARDBP_KD"),  # Unseen_p
        ("Neuron", "SRRM4_KD"),  # Zero_shot_c
    )
    ctrl_by_ctx_gene: dict[tuple[str, str], np.ndarray] = {}
    for ctx in ("HepG2", "Neuron"):
        for idx, gid in enumerate(gene_ids):
            ctrl_pi = np.array([0.65 - 0.01 * idx, 0.25 + 0.005 * idx, 0.10 + 0.005 * idx], dtype=np.float64)
            ctrl_pi = ctrl_pi / ctrl_pi.sum()
            ctrl_by_ctx_gene[(ctx, gid)] = ctrl_pi
            cs = _make_sample(
                f"S_{ctx}_CTRL",
                gid,
                cell_context=ctx,
                perturbation_id="CTRL",
                is_control=True,
                pi=ctrl_pi,
                anchor_pi=ctrl_pi,
            )
            samples.append(cs)
            key = (cs.sample_id, gid)
            for store, name in (
                (primary_preds, "iso2struct_ppi"),
                (static_preds, "static_string"),
                (base_preds, "stage2_base"),
                (zo1_k_iso_preds, "zo1_k_iso"),
                (zo1_gene_preds, "zo1_gene_string"),
            ):
                store[key] = _make_pred_from_pi(cs, ctrl_pi, name)

    for p_idx, (ctx, pert) in enumerate(contexts_perts):
        for idx, gid in enumerate(gene_ids):
            ctrl_pi = ctrl_by_ctx_gene[(ctx, gid)]
            true_pi = np.array([0.22 + 0.02 * (p_idx % 2), 0.58 - 0.01 * (idx % 3), 0.20], dtype=np.float64)
            true_pi = true_pi / true_pi.sum()
            ts = _make_sample(
                f"S_{ctx}_{pert}",
                gid,
                cell_context=ctx,
                perturbation_id=pert,
                is_control=False,
                pi=true_pi,
                anchor_pi=ctrl_pi,
            )
            samples.append(ts)
            key = (ts.sample_id, gid)
            # Primary & Zo1 K_iso predict close to true_pi; comparators stay closer to ctrl_pi
            p_primary = 0.92 * true_pi + 0.08 * ctrl_pi
            p_static = 0.25 * true_pi + 0.75 * ctrl_pi
            p_base = 0.15 * true_pi + 0.85 * ctrl_pi
            p_zo1_iso = 0.85 * true_pi + 0.15 * ctrl_pi
            p_zo1_gene = 0.30 * true_pi + 0.70 * ctrl_pi
            primary_preds[key] = _make_pred_from_pi(ts, p_primary, "iso2struct_ppi")
            static_preds[key] = _make_pred_from_pi(ts, p_static, "static_string")
            base_preds[key] = _make_pred_from_pi(ts, p_base, "stage2_base")
            zo1_k_iso_preds[key] = _make_pred_from_pi(ts, p_zo1_iso, "zo1_k_iso")
            zo1_gene_preds[key] = _make_pred_from_pi(ts, p_zo1_gene, "zo1_gene_string")

    contrasts = build_within_platform_contrasts(samples)
    test_dataset = Stage2Dataset(samples=samples, contrast_pairs=contrasts)
    unique_sids = tuple(sorted({s.sample_id for s in samples}))
    split_guard = _make_split_guard(unique_sids, gene_ids)

    proteoform_report = ProteoformConcordanceReport(
        split_name="xu_test",
        n_genes=120,
        n_transcripts=360,
        model_concordance=0.91,
        rna_only_baseline_concordance=0.62,
        concordance_lift=0.29,
        auroc=0.93,
        bootstrap_ci_low=0.22,
        bootstrap_ci_high=0.35,
        ci_strictly_positive=True,
        ejc_nmd_metrics=EjcNmdAuditMetrics(
            n_evaluated=360,
            tp=88,
            fp=4,
            tn=260,
            fn=8,
            accuracy=348 / 360,
            precision=88 / 92,
            recall=88 / 96,
            f1=2 * 88 / (2 * 88 + 4 + 8),
        ),
    )
    idr_audit = IdrSafetyAuditReport(
        n_proteins_tested=100,
        n_ordered_pairs_passed=98,
        pass_rate=0.98,
        min_margin=0.05,
        mean_margin=0.28,
        passed=True,
        threshold=0.95,
    )
    zo1_k_iso_diag = Zo1OperatorDiagnostics(
        kernel_name="K_iso",
        n_contrasts=len(contrasts),
        n_donor_free_contrasts=12,
        mean_axis_p_mass=1.8,
        mean_axis_c_mass=0.9,
        mean_jsd=0.015,
        perturbed_mean_jsd=0.055,
        jsd_gain_vs_perturbed_mean=0.040,
        systema_pearson_delta_pert=0.62,
        perturbed_mean_systema_pearson=0.0,
    )
    zo1_gene_diag = Zo1OperatorDiagnostics(
        kernel_name="K_static",
        n_contrasts=len(contrasts),
        n_donor_free_contrasts=12,
        mean_axis_p_mass=1.8,
        mean_axis_c_mass=0.9,
        mean_jsd=0.038,
        perturbed_mean_jsd=0.055,
        jsd_gain_vs_perturbed_mean=0.017,
        systema_pearson_delta_pert=0.31,
        perturbed_mean_systema_pearson=0.0,
    )
    selective_curve = SelectivePredictionCurve(
        model_name="iso2struct_ppi",
        n_points=len(contrasts),
        spearman_rho=0.65,
        auroc_top_half=0.81,
        norm_only_spearman_rho=0.45,
        norm_only_auroc_top_half=0.71,
        top50_recovery=0.72,
        top25_recovery=0.84,
        full_coverage_recovery=0.58,
        abstention_rate=0.20,
        retained_mean_error=0.012,
        abstained_mean_error=0.045,
    )
    ckpt_sha = hashlib.sha256(b"m15-stage3-checkpoint").hexdigest()

    return {
        "test_dataset": test_dataset,
        "primary_predictions": primary_preds,
        "static_string_predictions": static_preds,
        "base_stage2_predictions": base_preds,
        "zo1_k_iso_predictions": zo1_k_iso_preds,
        "zo1_gene_string_predictions": zo1_gene_preds,
        "zo1_k_iso_diagnostics": zo1_k_iso_diag,
        "zo1_gene_string_diagnostics": zo1_gene_diag,
        "proteoform_concordance": proteoform_report,
        "idr_safety_audit": idr_audit,
        "ppi_kernel": ppi_kernel,
        "structural_deltas_by_gene": deltas_by_gene,
        "selective_prediction": selective_curve,
        "split_guard": split_guard,
        "train_perturbations": frozenset({"PTBP1_KD", "RBFOX2_KD"}),
        "train_cell_contexts": frozenset({"HepG2", "K562"}),
        "complex_memberships": {
            "PTBP1_KD": frozenset({"SPLICEOSOME_U2"}),
            "TARDBP_KD": frozenset({"SPLICEOSOME_U2"}),
            "SRRM4_KD": frozenset({"EXON_DEFINITION"}),
        },
        "checkpoint_path": "checkpoints/m15_iso2struct_ppi.pt",
        "checkpoint_sha256": ckpt_sha,
        "boltz2_spot_check": {"status": "ALLOW_BOLTZ2", "n_allowed": 2, "n_blocked": 3},
        "n_bootstrap": 200,
        "seed": 42,
    }


# ---------------------------------------------------------------------------
# 1. Constants & 3-Regime Classifier
# ---------------------------------------------------------------------------


def test_eval_gs3_constants_and_classify_contrast_regime() -> None:
    assert isinstance(GATE_GS3_SCHEMA_VERSION, int) and GATE_GS3_SCHEMA_VERSION >= 1
    assert MS_CONCORDANCE_THRESHOLD == pytest.approx(0.85)
    assert IDR_SAFETY_THRESHOLD == pytest.approx(0.95)
    assert EJC_NMD_ACCURACY_THRESHOLD == pytest.approx(0.90)
    assert EJC_NMD_F1_THRESHOLD == pytest.approx(0.85)

    train_p = frozenset({"PTBP1_KD", "RBFOX2_KD"})
    train_c = frozenset({"HepG2", "K562"})

    assert classify_contrast_regime("PTBP1_KD", "HepG2", train_perturbations=train_p, train_cell_contexts=train_c) == "Transport"
    assert classify_contrast_regime("TARDBP_KD", "HepG2", train_perturbations=train_p, train_cell_contexts=train_c) == "Unseen_p"
    assert classify_contrast_regime("TARDBP_KD", "Neuron", train_perturbations=train_p, train_cell_contexts=train_c) == "Zero_shot_c"
    seen_p_unseen_c = classify_contrast_regime("PTBP1_KD", "Neuron", train_perturbations=train_p, train_cell_contexts=train_c)
    assert seen_p_unseen_c in {"Transport", "Zero_shot_c"}


# ---------------------------------------------------------------------------
# 2. Complex-Mate Precision@k & Exact Combinatorial Null Baseline
# ---------------------------------------------------------------------------


def test_complex_mate_precision_at_k_exactness_and_combinatorial_null() -> None:
    group_a = ("A1", "A2", "A3", "A4")
    group_b = ("B1", "B2", "B3", "B4")
    # Tightly separated orthogonal clusters so top-3 cosine neighbors are exact complex mates
    vectors: dict[str, np.ndarray] = {}
    for i, p in enumerate(group_a):
        vectors[p] = np.array([1.0, 0.01 * (i + 1), 0.0, 0.0], dtype=np.float64)
    for i, p in enumerate(group_b):
        vectors[p] = np.array([0.0, 0.0, 1.0, 0.01 * (i + 1)], dtype=np.float64)

    # Contract: complex_memberships maps perturbation_id -> frozenset[complex_id]
    pert_to_complex = {
        **{p: frozenset({"COMPLEX_A"}) for p in group_a},
        **{p: frozenset({"COMPLEX_B"}) for p in group_b},
    }

    res = compute_complex_mate_precision_at_k(vectors, pert_to_complex, model_name="k_iso", k=3)
    # 8 queries, 7 other perturbations each, 3 complex mates each -> exact combinatorial null = 3/7
    assert res.model_name == "k_iso"
    assert res.k == 3
    assert res.n_queries_evaluated == 8
    assert res.precision_at_k == pytest.approx(1.0, abs=1e-12)
    assert res.null_precision_at_k == pytest.approx(3.0 / 7.0, abs=1e-12)
    assert res.lift_over_null == pytest.approx(1.0 - 3.0 / 7.0, abs=1e-12)
    assert res.status == "PASS"

    # Negative tests: empty or all-singleton disjoint memberships -> NOT_AVAILABLE with 0 evaluated queries
    empty_res = compute_complex_mate_precision_at_k(vectors, {}, model_name="k_iso", k=3)
    assert empty_res.n_queries_evaluated == 0
    assert empty_res.status == "NOT_AVAILABLE"

    singleton_memberships = {p: frozenset({f"SOLO_{p}"}) for p in (*group_a, *group_b)}
    disjoint_res = compute_complex_mate_precision_at_k(vectors, singleton_memberships, model_name="k_iso", k=3)
    assert disjoint_res.n_queries_evaluated == 0
    assert disjoint_res.status == "NOT_AVAILABLE"


# ---------------------------------------------------------------------------
# 3. Goodarzi Causal-Chain Audit & Unresolved Dimensions Table
# ---------------------------------------------------------------------------


def test_goodarzi_causal_chain_audit_and_unresolved_dimensions() -> None:
    fx = _build_gate_gs3_fixture()
    ds: Stage2Dataset = fx["test_dataset"]  # type: ignore[assignment]
    ppi_kernel: GeneIsoformPpiKernel = fx["ppi_kernel"]  # type: ignore[assignment]
    deltas_by_gene: dict[str, dict[str, IsoformStructuralDelta]] = fx["structural_deltas_by_gene"]  # type: ignore[assignment]

    audit = run_goodarzi_causal_chain_audit(
        dataset=ds,
        predictions=fx["primary_predictions"],  # type: ignore[arg-type]
        ppi_kernel=ppi_kernel,
        structural_deltas_by_gene=deltas_by_gene,
    )
    assert audit.n_evaluated_edges > 0
    assert audit.status == "PASS"
    assert audit.a_to_b_concordance >= 0.5
    assert audit.b_to_c_concordance >= 0.5
    assert audit.c_to_d_concordance >= 0.5
    assert audit.end_to_end_abcd_concordance >= 0.5
    for val in (
        audit.a_to_b_concordance,
        audit.b_to_c_concordance,
        audit.c_to_d_concordance,
        audit.end_to_end_abcd_concordance,
    ):
        assert np.isfinite(val)
        assert 0.0 <= val <= 1.0

    # Corrupted / inverted causal chain: flip predicted isoform shifts opposite to observed shifts -> FAIL
    inverted_preds: dict[tuple[str, str], BaselinePrediction] = {}
    ctrl_pi_by_key: dict[tuple[str, str], np.ndarray] = {}
    for pair in ds.contrast_pairs:
        ctrl_pi_by_key[(pair.treated.sample_id, pair.gene_id)] = project_logits_to_simplex(pair.control.anchor_logits)
    for sample in ds.samples:
        key = (sample.sample_id, sample.gene_id)
        if sample.is_control:
            inverted_preds[key] = _make_pred_from_pi(sample, project_logits_to_simplex(sample.anchor_logits), "inverted")
        else:
            ctrl_pi = ctrl_pi_by_key[key]
            # Observed shift moved mass from T1 -> T2; invert strongly to T1 -> 0.90, T2 -> 0.05, T3 -> 0.05
            inv_pi = np.array([0.92, 0.04, 0.04], dtype=np.float64)
            if np.argmax(ctrl_pi) != 0:
                inv_pi = np.array([0.04, 0.04, 0.92], dtype=np.float64)
            inverted_preds[key] = _make_pred_from_pi(sample, inv_pi, "inverted")

    bad_audit = run_goodarzi_causal_chain_audit(
        dataset=ds,
        predictions=inverted_preds,
        ppi_kernel=ppi_kernel,
        structural_deltas_by_gene=deltas_by_gene,
    )
    assert bad_audit.n_evaluated_edges > 0
    assert bad_audit.status == "FAIL"
    assert bad_audit.a_to_b_concordance < 0.5
    assert bad_audit.end_to_end_abcd_concordance < audit.end_to_end_abcd_concordance

    # Unresolved dimensions: verify exact ResolutionStatus transitions between passing and degraded inputs
    dims_resolved = build_default_unresolved_dimensions(
        ms_concordance=0.91,
        idr_pass_rate=0.98,
        n_donor_free=0,
        n_total_contrasts=36,
        boltz2_status="ALLOW_BOLTZ2",
    )
    dims_degraded = build_default_unresolved_dimensions(
        ms_concordance=0.70,
        idr_pass_rate=0.80,
        n_donor_free=18,
        n_total_contrasts=36,
        boltz2_status="NOT_AVAILABLE",
    )
    assert len(dims_resolved) >= 3
    assert len(dims_degraded) == len(dims_resolved)
    for entry in (*dims_resolved, *dims_degraded):
        assert entry.dimension and entry.measured_metric and entry.value
        assert entry.mitigation_milestone

    assert any(e.status == "RESOLVED" for e in dims_resolved)
    assert any(e.status in {"PARTIAL", "UNRESOLVED"} for e in dims_degraded)
    assert sum(e.status == "RESOLVED" for e in dims_degraded) < sum(e.status == "RESOLVED" for e in dims_resolved)

    for entry in dims_resolved:
        label = f"{entry.dimension} {entry.measured_metric}".lower()
        if "ms" in label or "proteoform" in label or "idr" in label:
            assert entry.status == "RESOLVED"
    for entry in dims_degraded:
        label = f"{entry.dimension} {entry.measured_metric}".lower()
        if "ms" in label or "proteoform" in label or "idr" in label:
            assert entry.status != "RESOLVED"
        if "boltz" in label:
            assert entry.status in {"PARTIAL", "UNRESOLVED"}
        if "donor" in label:
            assert entry.status in {"PARTIAL", "UNRESOLVED"}


# ---------------------------------------------------------------------------
# 4. Gate G-S3 Refusal Guards, R03-Honest PASS/FAIL, SHA-256 Receipt & JSON
# ---------------------------------------------------------------------------


def test_evaluate_gate_gs3_pass_receipt_and_json_roundtrip() -> None:
    fx = _build_gate_gs3_fixture()
    report = evaluate_gate_gs3(**fx)  # type: ignore[arg-type]

    assert report.schema_version == GATE_GS3_SCHEMA_VERSION
    assert report.overall_status == "PASS"
    required_subgates = (
        "ejc_nmd_accuracy_and_f1",
        "xu2026_ms_concordance_gt_85",
        "idr_safety_audit_ge_95",
        "string_channel_hygiene",
        "beat_static_string_ci",
        "zo1_k_iso_vs_perturbed_mean",
    )
    for sg in required_subgates:
        assert sg in report.subgate_statuses
        assert report.subgate_statuses[sg] == "PASS"

    assert report.primary_vs_static_string_ci.ci_strictly_positive is True
    assert len(report.regime_breakdown) >= 1
    assert len(report.unresolved_dimensions) >= 1

    # SingleTouchTestReceipt cryptographic invariants
    receipt = report.test_receipt
    assert receipt.confirmation_locked_touched is False
    assert receipt.checkpoint_sha256 == fx["checkpoint_sha256"]
    assert receipt.test_gene_count == 12
    assert len(receipt.receipt_sha256) == 64
    int(receipt.receipt_sha256, 16)  # valid lowercase/uppercase hex SHA-256

    # Canonical JSON serialization roundtrip
    payload = gate_gs3_report_to_dict(report)
    serialized = json.dumps(payload, sort_keys=True)
    reloaded = json.loads(serialized)
    assert reloaded["overall_status"] == "PASS"
    assert reloaded["test_receipt"]["confirmation_locked_touched"] is False
    assert reloaded["test_receipt"]["receipt_sha256"] == receipt.receipt_sha256


def test_evaluate_gate_gs3_refuses_empty_locked_forbidden_and_hygiene_violation() -> None:
    # 1) Empty test_dataset
    fx_empty = _build_gate_gs3_fixture()
    fx_empty["test_dataset"] = Stage2Dataset(samples=(), contrast_pairs=())
    with pytest.raises(ValueError):
        evaluate_gate_gs3(**fx_empty)  # type: ignore[arg-type]

    # 2) confirmation_locked sample present in test_dataset
    fx_locked = _build_gate_gs3_fixture()
    ds: Stage2Dataset = fx_locked["test_dataset"]  # type: ignore[assignment]
    locked_sample = replace(ds.samples[0], sample_id="S_LOCKED_CHR8")
    fx_locked["test_dataset"] = Stage2Dataset(samples=(*ds.samples, locked_sample), contrast_pairs=ds.contrast_pairs)
    with pytest.raises(ValueError):
        evaluate_gate_gs3(**fx_locked)  # type: ignore[arg-type]

    # 3) D037-forbidden gene present in test_dataset
    fx_forb = _build_gate_gs3_fixture()
    ds_f: Stage2Dataset = fx_forb["test_dataset"]  # type: ignore[assignment]
    forb_sample = replace(ds_f.samples[0], gene_id="ENSG00000100001")
    fx_forb["test_dataset"] = Stage2Dataset(samples=(*ds_f.samples, forb_sample), contrast_pairs=ds_f.contrast_pairs)
    with pytest.raises(ValueError):
        evaluate_gate_gs3(**fx_forb)  # type: ignore[arg-type]

    # 4) Violated STRING channel hygiene (`forbidden_channels_excluded=False`)
    fx_hyg = _build_gate_gs3_fixture()
    orig_kernel: GeneIsoformPpiKernel = fx_hyg["ppi_kernel"]  # type: ignore[assignment]
    bad_audit: StringHygieneAudit = replace(orig_kernel.hygiene_audit, forbidden_channels_excluded=False)
    fx_hyg["ppi_kernel"] = replace(orig_kernel, hygiene_audit=bad_audit)
    with pytest.raises(ValueError):
        evaluate_gate_gs3(**fx_hyg)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("failure_mode", "expected_failed_subgate"),
    [
        ("ms_concordance_le_85", "xu2026_ms_concordance_gt_85"),
        ("ms_ci_not_positive", "xu2026_ms_concordance_gt_85"),
        ("ejc_nmd_low_accuracy", "ejc_nmd_accuracy_and_f1"),
        ("idr_below_95", "idr_safety_audit_ge_95"),
        ("no_gain_over_static_string", "beat_static_string_ci"),
        ("zo1_no_gain_vs_perturbed_mean", "zo1_k_iso_vs_perturbed_mean"),
    ],
)
def test_evaluate_gate_gs3_r03_honest_fail_on_any_single_subgate(
    failure_mode: str,
    expected_failed_subgate: str,
) -> None:
    fx = _build_gate_gs3_fixture()
    if failure_mode == "ms_concordance_le_85":
        prot: ProteoformConcordanceReport = fx["proteoform_concordance"]  # type: ignore[assignment]
        fx["proteoform_concordance"] = replace(prot, model_concordance=0.85)  # strictly > 0.85 required
    elif failure_mode == "ms_ci_not_positive":
        prot = fx["proteoform_concordance"]  # type: ignore[assignment]
        fx["proteoform_concordance"] = replace(prot, bootstrap_ci_low=-0.01, ci_strictly_positive=False)
    elif failure_mode == "ejc_nmd_low_accuracy":
        prot = fx["proteoform_concordance"]  # type: ignore[assignment]
        bad_ejc = replace(prot.ejc_nmd_metrics, accuracy=0.82, f1=0.78)
        fx["proteoform_concordance"] = replace(prot, ejc_nmd_metrics=bad_ejc)
    elif failure_mode == "idr_below_95":
        idr: IdrSafetyAuditReport = fx["idr_safety_audit"]  # type: ignore[assignment]
        fx["idr_safety_audit"] = replace(idr, n_ordered_pairs_passed=94, pass_rate=0.94, passed=False)
    elif failure_mode == "no_gain_over_static_string":
        fx["primary_predictions"] = fx["static_string_predictions"]
    elif failure_mode == "zo1_no_gain_vs_perturbed_mean":
        zo1: Zo1OperatorDiagnostics = fx["zo1_k_iso_diagnostics"]  # type: ignore[assignment]
        fx["zo1_k_iso_diagnostics"] = replace(
            zo1,
            mean_jsd=zo1.perturbed_mean_jsd + 0.01,
            jsd_gain_vs_perturbed_mean=-0.01,
            systema_pearson_delta_pert=-0.05,
        )
        ds_z: Stage2Dataset = fx["test_dataset"]  # type: ignore[assignment]
        fx["zo1_k_iso_predictions"] = {
            (s.sample_id, s.gene_id): _make_pred_from_pi(
                s,
                project_logits_to_simplex(s.anchor_logits),
                "zo1_k_iso",
            )
            for s in ds_z.samples
        }

    report = evaluate_gate_gs3(**fx)  # type: ignore[arg-type]
    assert report.overall_status == "FAIL"
    assert report.subgate_statuses[expected_failed_subgate] == "FAIL"
