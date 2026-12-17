"""Blind contract tests for `read2iso.stage2.encode_perturb` (`M14.5-T4`).

Written strictly from public `.pyi` stubs (`encode_perturb.pyi`, `guards.pyi`, `data.pyi`)
and `docs/milestones/M14.5-stage2c-scaling.md` without reading any `src/**/*.py` implementation.
"""

from __future__ import annotations

import gzip
import io
import zipfile
from dataclasses import replace
from pathlib import Path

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
    save_manifest,
)
from read2iso.stage1r.tokenizer_v2 import compute_design_identifiability
from read2iso.stage2.data import (
    GeneLayerBSample,
    Stage2Dataset,
    build_within_platform_contrasts,
)
from read2iso.stage2.encode_perturb import (
    DEFAULT_HELD_OUT_TEST_CELL_LINES,
    DEFAULT_HELD_OUT_TEST_RBPS,
    DEFAULT_HELD_OUT_VAL_RBPS,
    ENCODE_CORPUS_SCHEMA_VERSION,
    RBP_MOA_FAMILY_MAP,
    EncodeCorpusBuildConfig,
    EncodeExperimentRecord,
    EncodeQuantFileSpec,
    LongcellDemuxSummary,
    MultiAxisSplitAuditReport,
    MultiAxisSplitPolicy,
    assign_experiment_split,
    audit_multi_axis_disjointness,
    bind_control_anchors,
    build_encode_stage2_dataset,
    demux_longcell_zip,
    fetch_encode_rbp_experiments,
    infer_rbp_moa_family,
    normalize_rbp_symbol,
    parse_encode_search_payload,
    parse_rsem_transcript_quant_tsv,
    select_train_splicing_gene_panel,
)
from read2iso.stage2.guards import Stage2SplitGuard

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))


def _build_split_guard(
    tmp_path: Path,
    extra_gene_chromosomes: dict[str, str] | None = None,
) -> Stage2SplitGuard:
    """Create a valid `D037`-enforcing `Stage2SplitGuard` with chr8/chr9/chr18 + 20 M02 genes locked."""
    datasets = (
        DatasetRecord(
            cohort_id="encode_rbp_kd",
            title="ENCODE RBP KD",
            citation_id="encode2020",
            access_status="PUBLIC_VERIFIED",
            accessions=("ENCSR000TST",),
            repository="ENCODE",
            platforms=("ILLUMINA_SR",),
            modalities=("short_read_rna",),
            organism="Homo sapiens",
            n_samples=6,
            n_perturbations=3,
            license_note="CC-BY-4.0",
            provenance_url="https://www.encodeproject.org/",
        ),
    )
    samples = (
        PerturbationSample(
            sample_id="s_train_ctrl",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_train_treat",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="HNRNPC_KD",
            moa_family="RBP_HNRNP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_treat",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="PCBP2_KD",
            moa_family="RBP_PCBP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_test_heldout",
            cohort_id="encode_rbp_kd",
            cell_context="K562",
            perturbation_id="TARDBP_KD",
            moa_family="RBP_TDP43",
            platform="ILLUMINA_SR",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="PERT_LOCKED",
            moa_family="MOA_LOCKED",
            platform="ILLUMINA_SR",
            chromosomes=("chr8", "chr9", "chr18"),
            gene_ids=("ENSG00000800008", "ENSG00000800009", "ENSG00000800018"),
            is_control=False,
        ),
    )
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset(M02_REPORTING_GENES),
        heldout_cell_contexts=frozenset({"K562"}),
        heldout_perturbations=frozenset({"TARDBP_KD"}),
        heldout_moa_families=frozenset({"RBP_TDP43"}),
        val_fraction=0.35,
        seed=17,
        allow_training_on_eval_only_outputs=False,
    )
    assignments = build_split_assignments(samples, policy)
    schema_version = "1.0.0"
    digest = compute_manifest_sha256(schema_version, datasets, samples, policy, assignments)
    manifest = IsoPerturbManifest(
        schema_version=schema_version,
        created_utc="2026-01-01T00:00:00Z",
        datasets=datasets,
        samples=samples,
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
    )
    manifest_path = tmp_path / "m145_manifest.json"
    save_manifest(manifest_path, manifest)

    gene_chromosomes: dict[str, str] = {
        "ENSG00000001001": "chr1",
        "ENSG00000001002": "chr2",
        "ENSG00000001003": "chr3",
        "ENSG00000001004": "chr4",
        "ENSG00000001005": "chr5",
        "ENSG00000001006": "chr6",
        "ENSG00000800008": "chr8",
        "ENSG00000800009": "chr9",
        "ENSG00000800018": "chr18",
    }
    if extra_gene_chromosomes:
        gene_chromosomes.update(extra_gene_chromosomes)
    return Stage2SplitGuard.from_manifest(manifest_path, gene_chromosomes=gene_chromosomes)


def _make_experiment(
    *,
    accession: str = "ENCSR000AAA",
    target_rbp: str = "HNRNPC",
    biosample: str = "HepG2",
    assay_title: str = "shRNA RNA-seq",
    lab: str = "Brenton Graveley, UConn",
    controls: tuple[str, ...] = ("ENCSR000CTL",),
    is_control: bool = False,
) -> EncodeExperimentRecord:
    qfile = EncodeQuantFileSpec(
        accession=f"ENCFF_{accession}",
        experiment_accession=accession,
        biological_replicate=1,
        href=f"/files/ENCFF_{accession}/@@download/ENCFF_{accession}.tsv",
        md5sum="a" * 32,
        assembly="GRCh38",
        output_type="transcript quantifications",
    )
    return EncodeExperimentRecord(
        experiment_accession=accession,
        target_rbp=target_rbp,
        biosample=biosample,
        assay_title=assay_title,
        lab=lab,
        control_experiment_accessions=controls,
        quant_files=(qfile,),
        is_control=is_control,
    )


def _make_layer_b_sample(
    *,
    sample_id: str,
    gene_id: str = "ENSG00000001001",
    cohort_id: str = "encode_rbp_kd",
    cell_context: str = "HepG2",
    perturbation_id: str = "HNRNPC",
    moa_family: str = "RBP_HNRNP",
    platform: str = "ILLUMINA_SR",
    batch_id: str = "batch_0",
    is_control: bool = False,
    anchor_logits: tuple[float, ...] = (0.6, -0.2, -0.2, -0.2),
    seed: int = 11,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(anchor_logits)
    rows: list[np.ndarray] = []
    for k in range(k_total):
        for _ in range(5):
            row = np.full(k_total, 0.05 / max(k_total - 1, 1), dtype=np.float64)
            row[k] = 0.95
            rows.append(row)
    dense = np.vstack(rows)
    lik = ReadLikelihoods(
        gene_id=gene_id,
        sample_id=sample_id,
        time=0.0,
        replicate=0,
        a=sparse.csr_matrix(dense),
    )
    ident = compute_design_identifiability(lik, gene_id=gene_id)
    anchor = np.asarray(anchor_logits, dtype=np.float64)
    anchor = anchor - anchor.mean()
    m_sites = 2
    b_tilde = np.array(
        [[(-0.5 if ((k >> s) & 1) == 0 else 0.5) for s in range(m_sites)] for k in range(k_total)],
        dtype=np.float64,
    )
    iso_feat = rng.normal(0.0, 0.3, size=(k_total, 4)).astype(np.float64)
    iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    return GeneLayerBSample(
        sample_id=sample_id,
        cohort_id=cohort_id,
        cell_context=cell_context,
        perturbation_id="CTRL" if is_control else perturbation_id,
        moa_family="CTRL" if is_control else moa_family,
        platform=platform,  # type: ignore[arg-type]
        batch_id=batch_id,
        is_control=is_control,
        gene_id=gene_id,
        transcript_ids=tuple(f"ENST_{gene_id}_{i}" for i in range(k_total)),
        has_unk=False,
        likelihoods=lik,
        identifiability=ident,
        identifiability_weight=1.0,
        anchor_logits=anchor,
        b_tilde=b_tilde,
        active_pairs=((0, 1),),
        site_choice0_features=rng.normal(0.0, 0.5, size=(m_sites, 6)).astype(np.float64),
        site_choice1_features=rng.normal(0.0, 0.5, size=(m_sites, 6)).astype(np.float64),
        pair_distances=np.array([250.0], dtype=np.float64),
        isoform_features=iso_feat,
        unk_features=np.zeros((4,), dtype=np.float64),
        is_mode_b_expanded=False,
    )


# ---------------------------------------------------------------------------
# 1. normalize_rbp_symbol & infer_rbp_moa_family
# ---------------------------------------------------------------------------


def test_normalize_rbp_symbol_variants_and_idempotency() -> None:
    assert isinstance(ENCODE_CORPUS_SCHEMA_VERSION, int)
    assert ENCODE_CORPUS_SCHEMA_VERSION >= 1

    assert normalize_rbp_symbol("TARDBP-human") == "TARDBP"
    assert normalize_rbp_symbol("sf3b4_kd") == "SF3B4"
    assert normalize_rbp_symbol("  srsf1-HUMAN  ") == "SRSF1"
    assert normalize_rbp_symbol("FMR1_KO") == "FMR1"
    assert normalize_rbp_symbol("srrm4_shrna") == "SRRM4"
    assert normalize_rbp_symbol("HNRNPC") == "HNRNPC"

    for raw in ("TARDBP-human", "sf3b4_kd", "  PTBP1_kd ", "FMR1_KO", "rbfox2"):
        norm = normalize_rbp_symbol(raw)
        assert norm == norm.upper()
        assert normalize_rbp_symbol(norm) == norm


def test_infer_rbp_moa_family_controls_known_and_unknown() -> None:
    assert len(RBP_MOA_FAMILY_MAP) > 0

    ctrl_family = infer_rbp_moa_family("CTRL", is_control=True)
    assert isinstance(ctrl_family, str) and len(ctrl_family) > 0
    # Control flag must override even if a known RBP symbol is passed
    assert infer_rbp_moa_family("TARDBP", is_control=True) == ctrl_family

    # Every mapped RBP should resolve deterministically (including unnormalized inputs)
    for rbp, expected_moa in list(RBP_MOA_FAMILY_MAP.items())[:10]:
        assert infer_rbp_moa_family(rbp, is_control=False) == expected_moa
        assert infer_rbp_moa_family(f"{rbp.lower()}-human", is_control=False) == expected_moa
        assert infer_rbp_moa_family(f"{rbp.lower()}_kd", is_control=False) == expected_moa

    # Unknown symbol should still return a deterministic non-empty MoA string
    unk_a = infer_rbp_moa_family("ZZZ_NOVEL_RBP_999", is_control=False)
    unk_b = infer_rbp_moa_family("zzz_novel_rbp_999-human", is_control=False)
    assert isinstance(unk_a, str) and len(unk_a) > 0
    assert unk_a == unk_b
    assert unk_a != ctrl_family


# ---------------------------------------------------------------------------
# 2. MultiAxisSplitPolicy validation & defaults
# ---------------------------------------------------------------------------


def test_multi_axis_split_policy_defaults() -> None:
    policy = MultiAxisSplitPolicy()
    assert policy.allow_training_on_eval_only_outputs is False
    assert "K562" in DEFAULT_HELD_OUT_TEST_CELL_LINES
    assert "K562" in policy.test_cell_lines

    required_test_rbps = {"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}
    assert required_test_rbps.issubset({normalize_rbp_symbol(x) for x in DEFAULT_HELD_OUT_TEST_RBPS})
    assert required_test_rbps.issubset({normalize_rbp_symbol(x) for x in policy.test_rbps})

    norm_val = {normalize_rbp_symbol(x) for x in policy.val_rbps}
    norm_test = {normalize_rbp_symbol(x) for x in policy.test_rbps}
    assert len(DEFAULT_HELD_OUT_VAL_RBPS) >= 20
    assert len(norm_val) >= 20
    assert norm_val.isdisjoint(norm_test)


def test_multi_axis_split_policy_rejects_invalid_configs() -> None:
    # Eval-only training override MUST be rejected
    with pytest.raises(ValueError):
        MultiAxisSplitPolicy(allow_training_on_eval_only_outputs=True)

    # Exact overlap between test_rbps and val_rbps MUST be rejected
    with pytest.raises(ValueError):
        MultiAxisSplitPolicy(
            test_rbps=frozenset({"TARDBP", "SF3B4"}),
            val_rbps=frozenset({"SF3B4", "PTBP1"}),
        )

    # Case / suffix variant overlap MUST also be rejected
    with pytest.raises(ValueError):
        MultiAxisSplitPolicy(
            test_rbps=frozenset({"TARDBP-human"}),
            val_rbps=frozenset({"tardbp_kd", "PTBP1"}),
        )

    with pytest.raises(ValueError):
        MultiAxisSplitPolicy(min_train_rbps=0)

    with pytest.raises(ValueError):
        MultiAxisSplitPolicy(min_val_rbps=0)


# ---------------------------------------------------------------------------
# 3. assign_experiment_split strict precedence
# ---------------------------------------------------------------------------


def test_assign_experiment_split_strict_precedence() -> None:
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}),
        val_rbps=frozenset({"PCBP2", "U2AF2", "RBM22"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )

    # Rule 1: K562 ALWAYS routes to test, regardless of control status or RBP
    assert assign_experiment_split(_make_experiment(biosample="K562", target_rbp="HNRNPC"), policy) == "test"
    assert assign_experiment_split(_make_experiment(biosample="K562", target_rbp="PCBP2"), policy) == "test"
    assert (
        assign_experiment_split(
            _make_experiment(biosample="K562", target_rbp="CTRL", is_control=True), policy
        )
        == "test"
    )

    # Rule 2: test_rbps in HepG2 ALWAYS routes to test (including case/suffix variants)
    assert assign_experiment_split(_make_experiment(biosample="HepG2", target_rbp="TARDBP"), policy) == "test"
    assert (
        assign_experiment_split(_make_experiment(biosample="HepG2", target_rbp="TARDBP-human"), policy)
        == "test"
    )
    assert (
        assign_experiment_split(_make_experiment(biosample="HepG2", target_rbp="sf3b4_kd"), policy) == "test"
    )

    # Rule 3: val_rbps in HepG2 -> val
    assert assign_experiment_split(_make_experiment(biosample="HepG2", target_rbp="PCBP2"), policy) == "val"
    assert (
        assign_experiment_split(_make_experiment(biosample="HepG2", target_rbp="u2af2-human"), policy)
        == "val"
    )

    # Rule 4: other HepG2 RBPs & HepG2 controls -> train
    assert assign_experiment_split(_make_experiment(biosample="HepG2", target_rbp="HNRNPC"), policy) == "train"
    assert (
        assign_experiment_split(
            _make_experiment(biosample="HepG2", target_rbp="CTRL", is_control=True), policy
        )
        == "train"
    )


# ---------------------------------------------------------------------------
# 4. parse_encode_search_payload & fetch_encode_rbp_experiments (offline DI)
# ---------------------------------------------------------------------------


def _synthetic_encode_exp(
    *,
    accession: str,
    biosample: str,
    target_label: str | None,
    controls: list[str] | None = None,
    files: list[dict[str, object]] | None = None,
    assay_title: str = "shRNA RNA-seq",
    is_control: bool = False,
) -> dict[str, object]:
    if files is None:
        files = [
            {
                "accession": f"ENCFF_{accession}_1",
                "file_format": "tsv",
                "output_type": "transcript quantifications",
                "assembly": "GRCh38",
                "status": "released",
                "biological_replicates": [1],
                "href": f"/files/ENCFF_{accession}_1/@@download/ENCFF_{accession}_1.tsv",
                "md5sum": "1" * 32,
            }
        ]
    rec: dict[str, object] = {
        "accession": accession,
        "assay_title": assay_title,
        "biosample_ontology": {"term_name": biosample},
        "lab": {"title": "Brenton Graveley, UConn"},
        "possible_controls": [f"/experiments/{c}/" for c in (controls or [])],
        "files": files,
    }
    if is_control:
        rec["control_type"] = "control"
        if target_label is not None:
            rec["target"] = {"label": target_label}
    else:
        rec["target"] = {"label": target_label or "HNRNPC"}
    return rec


def test_parse_encode_search_payload_filters_grch38_tsv_and_rejects_revoked() -> None:
    mixed_files = [
        # Valid GRCh38 transcript quantifications TSV
        {
            "accession": "ENCFF_GOOD_1",
            "file_format": "tsv",
            "output_type": "transcript quantifications",
            "assembly": "GRCh38",
            "status": "released",
            "biological_replicates": [1],
            "href": "/files/ENCFF_GOOD_1/@@download/ENCFF_GOOD_1.tsv",
            "md5sum": "a" * 32,
        },
        # Wrong assembly (hg19) -> MUST be excluded
        {
            "accession": "ENCFF_HG19",
            "file_format": "tsv",
            "output_type": "transcript quantifications",
            "assembly": "hg19",
            "status": "released",
            "biological_replicates": [1],
            "href": "/files/ENCFF_HG19/@@download/ENCFF_HG19.tsv",
            "md5sum": "b" * 32,
        },
        # Wrong output_type (gene quantifications) -> MUST be excluded
        {
            "accession": "ENCFF_GENE",
            "file_format": "tsv",
            "output_type": "gene quantifications",
            "assembly": "GRCh38",
            "status": "released",
            "biological_replicates": [1],
            "href": "/files/ENCFF_GENE/@@download/ENCFF_GENE.tsv",
            "md5sum": "c" * 32,
        },
        # Wrong format (bam) -> MUST be excluded
        {
            "accession": "ENCFF_BAM",
            "file_format": "bam",
            "output_type": "alignments",
            "assembly": "GRCh38",
            "status": "released",
            "biological_replicates": [1],
            "href": "/files/ENCFF_BAM/@@download/ENCFF_BAM.bam",
            "md5sum": "d" * 32,
        },
        # Revoked status -> MUST be excluded
        {
            "accession": "ENCFF_REVOKED",
            "file_format": "tsv",
            "output_type": "transcript quantifications",
            "assembly": "GRCh38",
            "status": "revoked",
            "biological_replicates": [2],
            "href": "/files/ENCFF_REVOKED/@@download/ENCFF_REVOKED.tsv",
            "md5sum": "e" * 32,
        },
        # Archived status -> MUST be excluded
        {
            "accession": "ENCFF_ARCHIVED",
            "file_format": "tsv",
            "output_type": "transcript quantifications",
            "assembly": "GRCh38",
            "status": "archived",
            "biological_replicates": [2],
            "href": "/files/ENCFF_ARCHIVED/@@download/ENCFF_ARCHIVED.tsv",
            "md5sum": "f" * 32,
        },
    ]

    payload = {
        "@graph": [
            _synthetic_encode_exp(
                accession="ENCSR001KD",
                biosample="HepG2",
                target_label="HNRNPC-human",
                controls=["ENCSR001CTL"],
                files=mixed_files,
            ),
            # Disallowed biosample -> MUST be excluded when allowed_biosamples={"HepG2", "K562"}
            _synthetic_encode_exp(
                accession="ENCSR002HELA",
                biosample="HeLa-S3",
                target_label="HNRNPC-human",
                controls=["ENCSR002CTL"],
            ),
            # Control experiment in HepG2
            _synthetic_encode_exp(
                accession="ENCSR001CTL",
                biosample="HepG2",
                target_label=None,
                is_control=True,
            ),
        ]
    }

    records = parse_encode_search_payload(payload, allowed_biosamples=frozenset({"HepG2", "K562"}))
    by_acc = {r.experiment_accession: r for r in records}
    assert set(by_acc) == {"ENCSR001KD", "ENCSR001CTL"}

    kd = by_acc["ENCSR001KD"]
    assert kd.is_control is False
    assert kd.biosample == "HepG2"
    assert normalize_rbp_symbol(kd.target_rbp) == "HNRNPC"
    assert kd.control_experiment_accessions == ("ENCSR001CTL",)
    assert len(kd.quant_files) == 1
    assert kd.quant_files[0].accession == "ENCFF_GOOD_1"
    assert kd.quant_files[0].assembly == "GRCh38"

    ctl = by_acc["ENCSR001CTL"]
    assert ctl.is_control is True
    assert ctl.biosample == "HepG2"


def test_fetch_encode_rbp_experiments_preserves_control_backfill_under_small_limit() -> None:
    """Even under `limit=1`, matched control experiments referenced by treated runs MUST be preserved."""
    called_urls: list[str] = []

    kd_1 = _synthetic_encode_exp(
        accession="ENCSR100KD1",
        biosample="HepG2",
        target_label="HNRNPC-human",
        controls=["ENCSR100CTL"],
    )
    kd_2 = _synthetic_encode_exp(
        accession="ENCSR100KD2",
        biosample="HepG2",
        target_label="PTBP1-human",
        controls=["ENCSR100CTL"],
    )
    ctl_with_revoked = _synthetic_encode_exp(
        accession="ENCSR100CTL",
        biosample="HepG2",
        target_label=None,
        is_control=True,
        files=[
            {
                "accession": "ENCFF_CTL_VALID",
                "file_format": "tsv",
                "output_type": "transcript quantifications",
                "assembly": "GRCh38",
                "status": "released",
                "biological_replicates": [1],
                "href": "/files/ENCFF_CTL_VALID/@@download/ENCFF_CTL_VALID.tsv",
                "md5sum": "2" * 32,
            },
            {
                "accession": "ENCFF_CTL_REVOKED",
                "file_format": "tsv",
                "output_type": "transcript quantifications",
                "assembly": "GRCh38",
                "status": "revoked",
                "biological_replicates": [2],
                "href": "/files/ENCFF_CTL_REVOKED/@@download/ENCFF_CTL_REVOKED.tsv",
                "md5sum": "3" * 32,
            },
        ],
    )

    def fake_fetch_json(url: str) -> dict[str, object]:
        called_urls.append(url)
        if "ENCSR100CTL" in url:
            if "/search/" in url:
                return {"@graph": [ctl_with_revoked]}
            return ctl_with_revoked
        # Initial search response intentionally omits ENCSR100CTL to force backfill
        return {"@graph": [kd_1, kd_2]}

    records = fetch_encode_rbp_experiments(
        biosamples=("HepG2",),
        assay_titles=("shRNA RNA-seq",),
        limit=1,
        fetch_json_fn=fake_fetch_json,
    )

    assert len(called_urls) >= 1
    by_acc = {r.experiment_accession: r for r in records}
    # Treated experiment(s) respected small limit AND control was backfilled & preserved
    non_controls = [r for r in records if not r.is_control]
    assert len(non_controls) >= 1
    assert "ENCSR100CTL" in by_acc
    ctl = by_acc["ENCSR100CTL"]
    assert ctl.is_control is True
    assert tuple(f.accession for f in ctl.quant_files) == ("ENCFF_CTL_VALID",)

    # Case 2: Matched control already in primary @graph beyond `[:limit]` MUST also be preserved
    kd_a = _synthetic_encode_exp(
        accession="ENCSR000AAA",
        biosample="HepG2",
        target_label="HNRNPC-human",
        controls=["ENCSR000ZZZ"],
    )
    kd_b = _synthetic_encode_exp(
        accession="ENCSR000AAB",
        biosample="HepG2",
        target_label="PTBP1-human",
        controls=["ENCSR000ZZZ"],
    )
    ctl_z = _synthetic_encode_exp(
        accession="ENCSR000ZZZ",
        biosample="HepG2",
        target_label=None,
        is_control=True,
    )
    in_graph_records = fetch_encode_rbp_experiments(
        biosamples=("HepG2",),
        assay_titles=("shRNA RNA-seq",),
        limit=1,
        fetch_json_fn=lambda _url: {"@graph": [kd_a, kd_b, ctl_z]},
    )
    in_graph_accs = {r.experiment_accession for r in in_graph_records}
    assert "ENCSR000AAA" in in_graph_accs
    assert "ENCSR000ZZZ" in in_graph_accs


# ---------------------------------------------------------------------------
# 5. parse_rsem_transcript_quant_tsv (.tsv & .tsv.gz + version strip + zero counts)
# ---------------------------------------------------------------------------


def test_parse_rsem_transcript_quant_tsv_plain_and_gzip(tmp_path: Path) -> None:
    tsv_body = (
        "transcript_id\tgene_id\tlength\teffective_length\texpected_count\tTPM\tFPKM\tIsoPct\n"
        "ENST00000001001.5\tENSG00000001001.12\t1200\t1050.0\t45.5\t12.0\t10.0\t60.0\n"
        "ENST00000001002.3\tENSG00000001001.12\t1100\t950.0\t0.0\t0.0\t0.0\t0.0\n"
        "ENST00000001003.1\tENSG00000001001.12\t1300\t1150.0\t30.0\t8.0\t7.0\t40.0\n"
        "ENST00000002001.2\tENSG00000001002.7\t900\t800.0\t18.0\t5.0\t4.0\t100.0\n"
    )
    plain_path = tmp_path / "sample.tsv"
    gz_path = tmp_path / "sample.tsv.gz"
    plain_path.write_text(tsv_body, encoding="utf-8")
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        fh.write(tsv_body)

    plain_stripped = parse_rsem_transcript_quant_tsv(
        plain_path, min_expected_count=0.0, strip_version_suffix=True
    )
    gz_stripped = parse_rsem_transcript_quant_tsv(
        gz_path, min_expected_count=0.0, strip_version_suffix=True
    )
    assert plain_stripped == gz_stripped
    assert "ENSG00000001001" in plain_stripped
    assert "ENST00000001001" in plain_stripped["ENSG00000001001"]
    assert plain_stripped["ENSG00000001001"]["ENST00000001001"] == pytest.approx(45.5)
    assert plain_stripped["ENSG00000001001"]["ENST00000001002"] == pytest.approx(0.0)
    assert plain_stripped["ENSG00000001001"]["ENST00000001003"] == pytest.approx(30.0)

    # Preserve version suffix when requested
    plain_unstripped = parse_rsem_transcript_quant_tsv(
        plain_path, min_expected_count=0.0, strip_version_suffix=False
    )
    assert "ENSG00000001001.12" in plain_unstripped
    assert "ENST00000001001.5" in plain_unstripped["ENSG00000001001.12"]

    # min_expected_count filter drops zero/low transcripts
    filtered = parse_rsem_transcript_quant_tsv(
        plain_path, min_expected_count=1.0, strip_version_suffix=True
    )
    assert "ENST00000001002" not in filtered["ENSG00000001001"]
    assert set(filtered["ENSG00000001001"]) == {"ENST00000001001", "ENST00000001003"}

    # Zero-count RSEM transcripts parsed with min_expected_count=0.0 MUST NOT zero identifiability_weight
    kd_tsv_body = (
        "transcript_id\tgene_id\tlength\teffective_length\texpected_count\tTPM\tFPKM\tIsoPct\n"
        "ENST00000001001.5\tENSG00000001001.12\t1200\t1050.0\t15.0\t4.0\t3.0\t20.0\n"
        "ENST00000001002.3\tENSG00000001001.12\t1100\t950.0\t0.0\t0.0\t0.0\t0.0\n"
        "ENST00000001003.1\tENSG00000001001.12\t1300\t1150.0\t60.0\t16.0\t14.0\t80.0\n"
    )
    kd_gz_path = tmp_path / "kd_sample.tsv.gz"
    with gzip.open(kd_gz_path, "wt", encoding="utf-8") as fh:
        fh.write(kd_tsv_body)
    kd_counts = parse_rsem_transcript_quant_tsv(
        kd_gz_path, min_expected_count=0.0, strip_version_suffix=True
    )
    assert kd_counts["ENSG00000001001"]["ENST00000001002"] == pytest.approx(0.0)

    guard = _build_split_guard(tmp_path)
    ds = build_encode_stage2_dataset(
        {"s_ctrl": plain_stripped, "s_kd": kd_counts},
        {
            "s_ctrl": {
                "cohort_id": "encode_rbp_kd",
                "cell_context": "HepG2",
                "perturbation_id": "CTRL",
                "moa_family": "CTRL",
                "batch_id": "lab_graveley",
                "is_control": True,
            },
            "s_kd": {
                "cohort_id": "encode_rbp_kd",
                "cell_context": "HepG2",
                "perturbation_id": "HNRNPC",
                "moa_family": infer_rbp_moa_family("HNRNPC"),
                "batch_id": "lab_graveley",
                "is_control": False,
            },
        },
        selected_gene_ids=("ENSG00000001001",),
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        config=EncodeCorpusBuildConfig(min_reads_per_gene=5, bind_control_anchors=True),
    )
    assert len(ds.contrast_pairs) == 1
    pair = ds.contrast_pairs[0]
    assert "ENST00000001002" not in pair.treated.transcript_ids
    assert pair.treated.identifiability_weight > 0.0
    assert pair.control.identifiability_weight > 0.0


# ---------------------------------------------------------------------------
# 6. select_train_splicing_gene_panel & EncodeCorpusBuildConfig validation
# ---------------------------------------------------------------------------


def test_encode_corpus_build_config_validation() -> None:
    cfg = EncodeCorpusBuildConfig()
    assert cfg.max_genes >= 1
    assert cfg.min_transcripts_per_gene >= 2
    assert cfg.max_transcripts_per_gene >= cfg.min_transcripts_per_gene
    assert cfg.min_total_count_per_gene > 0.0
    assert 0.0 <= cfg.min_abs_delta_psi_for_panel <= 1.0

    with pytest.raises(ValueError):
        EncodeCorpusBuildConfig(max_genes=0)
    with pytest.raises(ValueError):
        EncodeCorpusBuildConfig(min_transcripts_per_gene=1)
    with pytest.raises(ValueError):
        EncodeCorpusBuildConfig(min_transcripts_per_gene=4, max_transcripts_per_gene=2)
    with pytest.raises(ValueError):
        EncodeCorpusBuildConfig(min_total_count_per_gene=0.0)
    with pytest.raises(ValueError):
        EncodeCorpusBuildConfig(min_abs_delta_psi_for_panel=-0.1)
    with pytest.raises(ValueError):
        EncodeCorpusBuildConfig(min_abs_delta_psi_for_panel=1.1)


def test_select_train_splicing_gene_panel_excludes_d037_and_ranks_by_delta_psi(
    tmp_path: Path,
) -> None:
    guard = _build_split_guard(tmp_path)
    # Construct train counts with:
    # - D037-locked genes (chr8, chr9, chr18, M02 reporting gene) having HUGE |Delta PSI| = 0.90
    # - Clean genes with ordered |Delta PSI|: G3 (0.70) > G1 (0.40) > G2 (0.15)
    m02_gene = M02_REPORTING_GENES[0]
    train_counts: dict[str, dict[str, dict[str, float]]] = {
        "ctrl_1": {
            "ENSG00000800008": {"T1": 95.0, "T2": 5.0},  # chr8 (locked)
            "ENSG00000800009": {"T1": 95.0, "T2": 5.0},  # chr9 (locked)
            "ENSG00000800018": {"T1": 95.0, "T2": 5.0},  # chr18 (locked)
            m02_gene: {"T1": 95.0, "T2": 5.0},  # M02 reporting (locked)
            "ENSG00000001001": {"T1": 80.0, "T2": 20.0},  # clean, Delta PSI = 0.40
            "ENSG00000001002": {"T1": 60.0, "T2": 40.0},  # clean, Delta PSI = 0.15
            "ENSG00000001003": {"T1": 90.0, "T2": 10.0},  # clean, Delta PSI = 0.70
        },
        "kd_1": {
            "ENSG00000800008": {"T1": 5.0, "T2": 95.0},
            "ENSG00000800009": {"T1": 5.0, "T2": 95.0},
            "ENSG00000800018": {"T1": 5.0, "T2": 95.0},
            m02_gene: {"T1": 5.0, "T2": 95.0},
            "ENSG00000001001": {"T1": 40.0, "T2": 60.0},
            "ENSG00000001002": {"T1": 45.0, "T2": 55.0},
            "ENSG00000001003": {"T1": 20.0, "T2": 80.0},
        },
    }

    cfg = EncodeCorpusBuildConfig(
        max_genes=10,
        min_transcripts_per_gene=2,
        max_transcripts_per_gene=8,
        min_total_count_per_gene=10.0,
        min_abs_delta_psi_for_panel=0.05,
    )
    panel = select_train_splicing_gene_panel(
        train_counts,
        control_sample_ids=frozenset({"ctrl_1"}),
        split_guard=guard,
        config=cfg,
    )

    # Zero D037 genes allowed even though their |Delta PSI| is highest
    assert guard.audit_gene_ids_clean(panel) == ()
    assert "ENSG00000800008" not in panel
    assert "ENSG00000800009" not in panel
    assert "ENSG00000800018" not in panel
    assert m02_gene not in panel

    # Clean genes ranked strictly by descending |Delta PSI|
    assert panel == ("ENSG00000001003", "ENSG00000001001", "ENSG00000001002")

    # Deterministic repeat + max_genes cap
    panel_top2 = select_train_splicing_gene_panel(
        train_counts,
        control_sample_ids=frozenset({"ctrl_1"}),
        split_guard=guard,
        config=replace(cfg, max_genes=2),
    )
    assert panel_top2 == ("ENSG00000001003", "ENSG00000001001")


# ---------------------------------------------------------------------------
# 7. bind_control_anchors & build_encode_stage2_dataset (zero leakage + identifiability)
# ---------------------------------------------------------------------------


def test_bind_control_anchors_and_build_encode_stage2_dataset(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)

    # Include an unexpressed zero-count transcript (ENST4=0.0) to confirm it does not corrupt identifiability_weight
    counts_a = {
        "s_ctrl": {
            "ENSG00000001001": {"ENST1": 80.0, "ENST2": 15.0, "ENST3": 5.0, "ENST4": 0.0},
            "ENSG00000001002": {"ENST_A": 70.0, "ENST_B": 30.0},
        },
        "s_kd_hnrnpc": {
            "ENSG00000001001": {"ENST1": 5.0, "ENST2": 75.0, "ENST3": 20.0, "ENST4": 0.0},
            "ENSG00000001002": {"ENST_A": 10.0, "ENST_B": 90.0},
        },
    }
    # Perturb treated counts dramatically while keeping control counts identical
    counts_b = {
        "s_ctrl": counts_a["s_ctrl"],
        "s_kd_hnrnpc": {
            "ENSG00000001001": {"ENST1": 2.0, "ENST2": 3.0, "ENST3": 95.0, "ENST4": 0.0},
            "ENSG00000001002": {"ENST_A": 99.0, "ENST_B": 1.0},
        },
    }

    metadata = {
        "s_ctrl": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "CTRL",
            "moa_family": "CTRL",
            "batch_id": "lab_graveley",
            "is_control": True,
        },
        "s_kd_hnrnpc": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "HNRNPC",
            "moa_family": infer_rbp_moa_family("HNRNPC"),
            "batch_id": "lab_graveley",
            "is_control": False,
        },
    }

    cfg = EncodeCorpusBuildConfig(
        max_genes=10,
        min_transcripts_per_gene=2,
        max_transcripts_per_gene=8,
        min_total_count_per_gene=5.0,
        min_reads_per_gene=5,
        cis_in_dim=6,
        iso_in_dim=4,
        unk_in_dim=4,
        bind_control_anchors=True,
        seed=42,
    )

    ds_a = build_encode_stage2_dataset(
        counts_a,
        metadata,
        selected_gene_ids=("ENSG00000001001", "ENSG00000001002"),
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        cohort_id="encode_rbp_kd",
        platform="ILLUMINA_SR",
        config=cfg,
    )
    ds_b = build_encode_stage2_dataset(
        counts_b,
        metadata,
        selected_gene_ids=("ENSG00000001001", "ENSG00000001002"),
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        cohort_id="encode_rbp_kd",
        platform="ILLUMINA_SR",
        config=cfg,
    )

    assert len(ds_a.contrast_pairs) == 2
    assert len(ds_b.contrast_pairs) == 2

    # 1. Exact control-bound anchors on every contrast pair
    for pair in ds_a.contrast_pairs:
        assert np.allclose(pair.treated.anchor_logits, pair.control.anchor_logits, atol=1e-12, rtol=0.0)
        assert pair.treated.transcript_ids == pair.control.transcript_ids
        # Zero-count transcript MUST NOT zero identifiability_weight
        assert pair.treated.identifiability_weight > 0.0
        assert pair.control.identifiability_weight > 0.0

    # 2. Zero treated-count leakage into anchor_logits: changing treated counts leaves treated anchor_logits identical
    anchors_a = {p.gene_id: p.treated.anchor_logits for p in ds_a.contrast_pairs}
    anchors_b = {p.gene_id: p.treated.anchor_logits for p in ds_b.contrast_pairs}
    for gid in ("ENSG00000001001", "ENSG00000001002"):
        assert np.allclose(anchors_a[gid], anchors_b[gid], atol=1e-12, rtol=0.0)

    # 3. Direct bind_control_anchors test on mismatched anchors
    ctrl_s = _make_layer_b_sample(
        sample_id="c0", is_control=True, anchor_logits=(1.2, -0.4, -0.4, -0.4)
    )
    treat_s = _make_layer_b_sample(
        sample_id="t0", is_control=False, anchor_logits=(-1.5, 0.5, 0.5, 0.5)
    )
    raw_ds = Stage2Dataset((ctrl_s, treat_s), build_within_platform_contrasts((ctrl_s, treat_s)))
    assert not np.allclose(raw_ds.contrast_pairs[0].treated.anchor_logits, ctrl_s.anchor_logits)

    bound_ds = bind_control_anchors(raw_ds)
    assert len(bound_ds.contrast_pairs) == 1
    pair0 = bound_ds.contrast_pairs[0]
    assert np.allclose(pair0.treated.anchor_logits, pair0.control.anchor_logits, atol=1e-12, rtol=0.0)
    assert np.allclose(pair0.control.anchor_logits, ctrl_s.anchor_logits, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# 8. audit_multi_axis_disjointness
# ---------------------------------------------------------------------------


def test_audit_multi_axis_disjointness_clean_and_violation_cases(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}),
        val_rbps=frozenset({"PCBP2", "U2AF2"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )

    def _ds(*samples: GeneLayerBSample) -> Stage2Dataset:
        return Stage2Dataset(samples, build_within_platform_contrasts(samples))

    train_clean = _ds(
        _make_layer_b_sample(sample_id="tr_ctrl", cell_context="HepG2", is_control=True),
        _make_layer_b_sample(sample_id="tr_hnrnpc", cell_context="HepG2", perturbation_id="HNRNPC"),
    )
    val_clean = _ds(
        _make_layer_b_sample(sample_id="va_ctrl", cell_context="HepG2", is_control=True),
        _make_layer_b_sample(sample_id="va_pcbp2", cell_context="HepG2", perturbation_id="PCBP2"),
    )
    test_clean = _ds(
        _make_layer_b_sample(sample_id="te_ctrl", cell_context="K562", is_control=True),
        _make_layer_b_sample(sample_id="te_tardbp", cell_context="K562", perturbation_id="TARDBP"),
    )

    clean_report = audit_multi_axis_disjointness(
        train_clean, val_clean, test_clean, split_guard=guard, policy=policy
    )
    assert isinstance(clean_report, MultiAxisSplitAuditReport)
    assert clean_report.passed is True
    assert clean_report.overlapping_rbps == ()
    assert clean_report.leaked_cell_lines == ()
    assert clean_report.d037_leaked_genes == ()
    assert clean_report.reasons == ()

    # Case A: RBP overlap between train and val (even with suffix variant)
    val_overlap = _ds(
        _make_layer_b_sample(sample_id="va_ctrl", cell_context="HepG2", is_control=True),
        _make_layer_b_sample(sample_id="va_leak", cell_context="HepG2", perturbation_id="hnrnpc-human"),
    )
    rep_overlap = audit_multi_axis_disjointness(
        train_clean, val_overlap, test_clean, split_guard=guard, policy=policy
    )
    assert rep_overlap.passed is False
    assert "HNRNPC" in rep_overlap.overlapping_rbps
    assert len(rep_overlap.reasons) >= 1

    # Case B: K562 leaked into train
    train_k562 = _ds(
        _make_layer_b_sample(sample_id="tr_k562", cell_context="K562", perturbation_id="HNRNPC"),
    )
    rep_k562 = audit_multi_axis_disjointness(
        train_k562, val_clean, test_clean, split_guard=guard, policy=policy
    )
    assert rep_k562.passed is False
    assert "K562" in rep_k562.leaked_cell_lines
    assert len(rep_k562.reasons) >= 1

    # Case C: held-out test_rbp (TARDBP) leaked into train
    train_test_rbp = _ds(
        _make_layer_b_sample(sample_id="tr_tdp", cell_context="HepG2", perturbation_id="TARDBP_kd"),
    )
    rep_test_rbp = audit_multi_axis_disjointness(
        train_test_rbp, val_clean, test_clean, split_guard=guard, policy=policy
    )
    assert rep_test_rbp.passed is False
    assert len(rep_test_rbp.reasons) >= 1

    # Case D: D037-locked gene (chr8) leaked into train
    train_d037 = _ds(
        _make_layer_b_sample(
            sample_id="tr_chr8",
            gene_id="ENSG00000800008",
            cell_context="HepG2",
            perturbation_id="HNRNPC",
        ),
    )
    rep_d037 = audit_multi_axis_disjointness(
        train_d037, val_clean, test_clean, split_guard=guard, policy=policy
    )
    assert rep_d037.passed is False
    assert "ENSG00000800008" in rep_d037.d037_leaked_genes
    assert len(rep_d037.reasons) >= 1


# ---------------------------------------------------------------------------
# 9. demux_longcell_zip (synthetic Longcell archive isolation)
# ---------------------------------------------------------------------------


def test_demux_longcell_zip_excludes_heldout_cell_line_rbps_and_d037_genes(
    tmp_path: Path,
) -> None:
    guard = _build_split_guard(tmp_path)
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4", "SRRM4", "FMR1", "SRSF1"}),
        val_rbps=frozenset({"PCBP2", "U2AF2"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )

    m02_gene = M02_REPORTING_GENES[1]
    zip_path = tmp_path / "longcell_main.zip"

    # Jurkat iso/sig tables containing:
    # - clean train RBP (HNRNPLL) + control (CTRL) on clean genes ENSG00000001001 & ENSG00000001002
    # - held-out test RBP (TARDBP) row -> MUST be excluded from train
    # - D037-locked gene (chr8 ENSG00000800008 and M02 gene) -> MUST be excluded from train
    jurkat_iso_tsv = (
        "gene_id\ttranscript_id\tperturbation\tcell_context\tcount\n"
        "ENSG00000001001\tENST00000001001\tCTRL\tJurkat\t80\n"
        "ENSG00000001001\tENST00000001002\tCTRL\tJurkat\t20\n"
        "ENSG00000001001\tENST00000001001\tHNRNPLL\tJurkat\t25\n"
        "ENSG00000001001\tENST00000001002\tHNRNPLL\tJurkat\t75\n"
        "ENSG00000001001\tENST00000001001\tTARDBP\tJurkat\t10\n"
        "ENSG00000001001\tENST00000001002\tTARDBP\tJurkat\t90\n"
        "ENSG00000800008\tENST00000800001\tCTRL\tJurkat\t60\n"
        "ENSG00000800008\tENST00000800002\tCTRL\tJurkat\t40\n"
        "ENSG00000800008\tENST00000800001\tHNRNPLL\tJurkat\t15\n"
        "ENSG00000800008\tENST00000800002\tHNRNPLL\tJurkat\t85\n"
        f"{m02_gene}\tENST_M02_1\tCTRL\tJurkat\t50\n"
        f"{m02_gene}\tENST_M02_2\tCTRL\tJurkat\t50\n"
        f"{m02_gene}\tENST_M02_1\tHNRNPLL\tJurkat\t90\n"
        f"{m02_gene}\tENST_M02_2\tHNRNPLL\tJurkat\t10\n"
    )

    jurkat_sig_tsv = (
        "gene_id\ttranscript_id\tperturbation\tcell_context\tcount\n"
        "ENSG00000001002\tENST00000002001\tCTRL\tJurkat\t70\n"
        "ENSG00000001002\tENST00000002002\tCTRL\tJurkat\t30\n"
        "ENSG00000001002\tENST00000002001\tHNRNPLL\tJurkat\t20\n"
        "ENSG00000001002\tENST00000002002\tHNRNPLL\tJurkat\t80\n"
    )

    # Held-out K562 member file: MUST NOT enter train AND MUST NEVER be relabeled as "Jurkat"
    k562_iso_tsv = (
        "gene_id\ttranscript_id\tperturbation\tcount\n"
        "ENSG00000001003\tENST00000003001\tCTRL\t60\n"
        "ENSG00000001003\tENST00000003002\tCTRL\t40\n"
        "ENSG00000001003\tENST00000003001\tRBM39\t10\n"
        "ENSG00000001003\tENST00000003002\tRBM39\t90\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("Longcell-main/jurkat_iso.tsv", jurkat_iso_tsv)
        zf.writestr("Longcell-main/jurkat_sig.tsv", jurkat_sig_tsv)
        zf.writestr("Longcell-main/k562_iso.tsv", k562_iso_tsv)
    zip_path.write_bytes(buf.getvalue())

    cfg = EncodeCorpusBuildConfig(
        max_genes=20,
        min_transcripts_per_gene=2,
        max_transcripts_per_gene=8,
        min_total_count_per_gene=5.0,
        min_reads_per_gene=5,
        cis_in_dim=6,
        iso_in_dim=4,
        unk_in_dim=4,
        bind_control_anchors=True,
        seed=7,
    )

    dataset, summary = demux_longcell_zip(
        zip_path,
        split_guard=guard,
        policy=policy,
        allowed_roles=frozenset({"train"}),
        mode="train",
        cohort_id="longcell_jurkat",
        platform="ONT_CDNA",
        config=cfg,
    )

    assert isinstance(summary, LongcellDemuxSummary)
    assert len(dataset) > 0
    assert summary.n_samples == len(dataset)
    assert summary.n_contrasts == len(dataset.contrast_pairs)

    # D037-locked genes excluded
    assert guard.audit_gene_ids_clean(tuple(dataset.gene_ids())) == ()
    assert "ENSG00000800008" not in dataset.gene_ids()
    assert m02_gene not in dataset.gene_ids()
    assert summary.d037_filtered_genes >= 1

    # Held-out K562 member excluded and NEVER relabeled as Jurkat
    assert "ENSG00000001003" not in dataset.gene_ids()
    emitted_perts = {normalize_rbp_symbol(s.perturbation_id) for s in dataset.samples if not s.is_control}
    assert "RBM39" not in emitted_perts
    assert "TARDBP" not in emitted_perts
    assert "HNRNPLL" in emitted_perts
    assert "TARDBP" in {normalize_rbp_symbol(x) for x in summary.skipped_heldout_rbps}

    # Cell contexts must not contain K562
    assert "K562" not in {s.cell_context for s in dataset.samples}
    assert "K562" not in set(summary.cell_contexts)

    # Control-bound anchors enforced on contrast pairs
    assert len(dataset.contrast_pairs) >= 1
    for pair in dataset.contrast_pairs:
        assert np.allclose(pair.treated.anchor_logits, pair.control.anchor_logits, atol=1e-12, rtol=0.0)
