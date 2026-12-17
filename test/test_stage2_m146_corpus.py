"""Blind contract tests for `read2iso.stage2.rebuild_corpus` (`M14.6-T4`).

Written strictly from public `.pyi` stubs (`rebuild_corpus.pyi`, `encode_perturb.pyi`,
`data.pyi`, `guards.pyi`) and `docs/milestones/M14.6-stage2d-rebuild.md` without reading
any implementation `.py` file under `src/`.
"""

from __future__ import annotations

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
    compute_kappa_weight,
)
from read2iso.stage2.encode_perturb import (
    EncodeCorpusBuildConfig,
    EncodeExperimentRecord,
    EncodeQuantFileSpec,
    MultiAxisSplitPolicy,
    audit_multi_axis_disjointness,
    infer_rbp_moa_family,
    normalize_rbp_symbol,
)
from read2iso.stage2.guards import Stage2SplitGuard
from read2iso.stage2.rebuild_corpus import (
    LONG_READ_PLATFORMS,
    REBUILD_CORPUS_SCHEMA_VERSION,
    AssaySupervisionTag,
    IdentifiabilityRepairSummary,
    KdEfficacyRecord,
    TranscriptVocabMap,
    TransportSplitSummary,
    build_aligned_stage2_dataset,
    classify_sample_assay_supervision,
    compute_delta_j_supervision_mask,
    extract_empirical_kd_efficacy,
    extract_train_transcript_vocab,
    is_strictly_diagonal_likelihoods,
    partition_k562_transport_experiments,
    restore_diagonal_rsem_identifiability,
    verify_transcript_vocab_alignment,
)

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))


def _make_likelihoods(
    dense: np.ndarray,
    *,
    gene_id: str = "ENSG00000001001",
    sample_id: str = "s0",
) -> ReadLikelihoods:
    return ReadLikelihoods(
        gene_id=gene_id,
        sample_id=sample_id,
        time=0.0,
        replicate=0,
        a=sparse.csr_matrix(np.asarray(dense, dtype=np.float64)),
    )


def _make_diagonal_likelihoods(
    counts: tuple[int, ...],
    *,
    gene_id: str,
    sample_id: str,
) -> ReadLikelihoods:
    k_total = len(counts)
    total_reads = sum(counts)
    if total_reads == 0:
        return _make_likelihoods(np.zeros((0, k_total), dtype=np.float64), gene_id=gene_id, sample_id=sample_id)
    rows = np.arange(total_reads, dtype=np.int64)
    cols = np.repeat(np.arange(k_total, dtype=np.int64), np.asarray(counts, dtype=np.int64))
    data = np.ones(total_reads, dtype=np.float64)
    mat = sparse.csr_matrix((data, (rows, cols)), shape=(total_reads, k_total), dtype=np.float64)
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=mat)


def _make_sample(
    *,
    sample_id: str,
    gene_id: str,
    transcript_ids: tuple[str, ...],
    likelihoods: ReadLikelihoods,
    cohort_id: str = "encode_rbp_kd",
    cell_context: str = "HepG2",
    perturbation_id: str = "HNRNPC",
    moa_family: str = "RBP_HNRNP",
    platform: str = "ILLUMINA_SR",
    batch_id: str = "batch_0",
    is_control: bool = False,
    identifiability_weight: float | None = None,
    m_sites: int = 2,
    cis_in_dim: int = 6,
    iso_in_dim: int = 4,
    unk_in_dim: int = 4,
    seed: int = 13,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(transcript_ids)
    ident = compute_design_identifiability(likelihoods, gene_id=gene_id)
    w_g = compute_kappa_weight(ident) if identifiability_weight is None else float(identifiability_weight)

    anchor = np.zeros((k_total,), dtype=np.float64)
    if m_sites > 0:
        b_tilde = np.array(
            [[(-0.5 if ((k >> s) & 1) == 0 else 0.5) for s in range(m_sites)] for k in range(k_total)],
            dtype=np.float64,
        )
        active_pairs = tuple((i, j) for i in range(m_sites) for j in range(i + 1, m_sites))
        c0 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64)
        c1 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64)
        pair_dist = np.full((len(active_pairs),), 200.0, dtype=np.float64)
    else:
        b_tilde = np.zeros((k_total, 0), dtype=np.float64)
        active_pairs = ()
        c0 = np.zeros((0, cis_in_dim), dtype=np.float64)
        c1 = np.zeros((0, cis_in_dim), dtype=np.float64)
        pair_dist = np.zeros((0,), dtype=np.float64)

    iso_feat = rng.normal(0.0, 0.4, size=(k_total, iso_in_dim)).astype(np.float64)
    if k_total > 1:
        iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    unk_feat = np.zeros((unk_in_dim,), dtype=np.float64)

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
        transcript_ids=transcript_ids,
        has_unk=False,
        likelihoods=likelihoods,
        identifiability=ident,
        identifiability_weight=w_g,
        anchor_logits=anchor,
        b_tilde=b_tilde,
        active_pairs=active_pairs,
        site_choice0_features=c0,
        site_choice1_features=c1,
        pair_distances=pair_dist,
        isoform_features=iso_feat,
        unk_features=unk_feat,
        is_mode_b_expanded=False,
    )


def _build_split_guard(
    tmp_path: Path,
    extra_gene_chromosomes: dict[str, str] | None = None,
) -> Stage2SplitGuard:
    datasets = (
        DatasetRecord(
            cohort_id="encode_rbp_kd",
            title="ENCODE RBP KD",
            citation_id="encode2020",
            access_status="PUBLIC_VERIFIED",
            accessions=("ENCSR000M146",),
            repository="ENCODE",
            platforms=("ILLUMINA_SR",),
            modalities=("short_read_rna",),
            organism="Homo sapiens",
            n_samples=6,
            n_perturbations=4,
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
            sample_id="s_train_hnrnpc",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="HNRNPC",
            moa_family="RBP_HNRNP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_pcbp2",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="PCBP2",
            moa_family="RBP_PCBP",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_test_k562_tardbp",
            cohort_id="encode_rbp_kd",
            cell_context="K562",
            perturbation_id="TARDBP",
            moa_family="RBP_TDP43",
            platform="ILLUMINA_SR",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="encode_rbp_kd",
            cell_context="HepG2",
            perturbation_id="LOCKED_PERT",
            moa_family="LOCKED_MOA",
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
        heldout_perturbations=frozenset({"TARDBP"}),
        heldout_moa_families=frozenset({"RBP_TDP43"}),
        val_fraction=0.35,
        seed=29,
        allow_training_on_eval_only_outputs=False,
    )
    assignments = build_split_assignments(samples, policy)
    schema_version = "1.0.0"
    digest = compute_manifest_sha256(schema_version, datasets, samples, policy, assignments)
    manifest = IsoPerturbManifest(
        schema_version=schema_version,
        created_utc="2026-12-05T00:00:00Z",
        datasets=datasets,
        samples=samples,
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
    )
    manifest_path = tmp_path / "m146_manifest.json"
    save_manifest(manifest_path, manifest)

    gene_chromosomes: dict[str, str] = {
        "ENSG00000001001": "chr1",
        "ENSG00000001002": "chr2",
        "ENSG00000001003": "chr3",
        "ENSG00000001004": "chr4",
        "ENSG00000800008": "chr8",
        "ENSG00000800009": "chr9",
        "ENSG00000800018": "chr18",
    }
    if extra_gene_chromosomes:
        gene_chromosomes.update(extra_gene_chromosomes)
    return Stage2SplitGuard.from_manifest(manifest_path, gene_chromosomes=gene_chromosomes)


def _make_experiment(
    accession: str,
    *,
    target_rbp: str,
    biosample: str,
    is_control: bool = False,
    controls: tuple[str, ...] = ("ENCSR000CTRL",),
) -> EncodeExperimentRecord:
    return EncodeExperimentRecord(
        experiment_accession=accession,
        target_rbp=target_rbp,
        biosample=biosample,
        assay_title="shRNA RNA-seq",
        lab="brenton-graveley",
        control_experiment_accessions=() if is_control else controls,
        quant_files=(
            EncodeQuantFileSpec(
                accession=f"ENCFF_{accession}",
                experiment_accession=accession,
                biological_replicate=1,
                href=f"/files/ENCFF_{accession}/@@download/ENCFF_{accession}.tsv",
                md5sum=None,
                assembly="GRCh38",
                output_type="transcript quantifications",
            ),
        ),
        is_control=is_control,
    )


# ---------------------------------------------------------------------------
# 1. Train-Defined Transcript Vocab Alignment (0 Scrambled Genes Across Splits)
# ---------------------------------------------------------------------------


def test_extract_and_verify_train_transcript_vocab_invariants() -> None:
    assert isinstance(REBUILD_CORPUS_SCHEMA_VERSION, int)
    assert REBUILD_CORPUS_SCHEMA_VERSION >= 1

    g1 = "ENSG00000001001"
    g2 = "ENSG00000001002"
    tx_g1 = ("ENST0001", "ENST0002", "ENST0003")
    tx_g2 = ("ENST0010", "ENST0011")

    s_ctrl_1 = _make_sample(
        sample_id="s_ctrl",
        gene_id=g1,
        transcript_ids=tx_g1,
        likelihoods=_make_diagonal_likelihoods((20, 10, 5), gene_id=g1, sample_id="s_ctrl"),
        is_control=True,
    )
    s_kd_1 = _make_sample(
        sample_id="s_kd",
        gene_id=g1,
        transcript_ids=tx_g1,
        likelihoods=_make_diagonal_likelihoods((8, 22, 5), gene_id=g1, sample_id="s_kd"),
        is_control=False,
    )
    s_ctrl_2 = _make_sample(
        sample_id="s_ctrl",
        gene_id=g2,
        transcript_ids=tx_g2,
        likelihoods=_make_diagonal_likelihoods((15, 15), gene_id=g2, sample_id="s_ctrl"),
        is_control=True,
    )

    train_ds = Stage2Dataset([s_ctrl_1, s_kd_1, s_ctrl_2], build_within_platform_contrasts([s_ctrl_1, s_kd_1, s_ctrl_2]))
    vocab = extract_train_transcript_vocab(train_ds)
    assert isinstance(vocab, TranscriptVocabMap)
    assert vocab.schema_version == REBUILD_CORPUS_SCHEMA_VERSION
    assert vocab.n_genes == 2
    assert dict(vocab.transcripts_by_gene) == {g1: tx_g1, g2: tx_g2}
    assert len(vocab.vocab_sha256) == 64
    assert all(c in "0123456789abcdef" for c in vocab.vocab_sha256.lower())

    # Deterministic SHA-256 across repeated extractions
    vocab_repeat = extract_train_transcript_vocab(train_ds)
    assert vocab_repeat.vocab_sha256 == vocab.vocab_sha256

    # Clean alignment returns (True, ())
    ok, mismatches = verify_transcript_vocab_alignment(train_ds, vocab)
    assert ok is True
    assert mismatches == ()

    # Scrambled transcript order in val/test MUST be detected and named
    scrambled_sample = replace(s_kd_1, sample_id="s_val_kd", transcript_ids=("ENST0003", "ENST0002", "ENST0001"))
    scrambled_ds = Stage2Dataset([scrambled_sample, s_ctrl_2])
    ok_bad, mismatches_bad = verify_transcript_vocab_alignment(scrambled_ds, vocab)
    assert ok_bad is False
    assert g1 in mismatches_bad
    assert g2 not in mismatches_bad

    # Changing transcript order changes vocab_sha256
    reordered_ds = Stage2Dataset([replace(s_ctrl_1, transcript_ids=("ENST0002", "ENST0001", "ENST0003")), s_ctrl_2])
    vocab_reordered = extract_train_transcript_vocab(reordered_ds)
    assert vocab_reordered.vocab_sha256 != vocab.vocab_sha256

    # Empty dataset and inconsistent per-gene transcript tuples raise ValueError
    with pytest.raises(ValueError):
        extract_train_transcript_vocab(Stage2Dataset([]))

    inconsistent_ds = Stage2Dataset([s_ctrl_1, replace(s_kd_1, transcript_ids=("ENST0002", "ENST0001", "ENST0003"))])
    with pytest.raises(ValueError):
        extract_train_transcript_vocab(inconsistent_ds)


def test_build_aligned_stage2_dataset_prevents_isoform_scrambling_across_splits(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    cfg = EncodeCorpusBuildConfig(
        max_genes=10,
        min_transcripts_per_gene=2,
        max_transcripts_per_gene=6,
        min_total_count_per_gene=5.0,
        min_reads_per_gene=5,
        cis_in_dim=6,
        iso_in_dim=4,
        unk_in_dim=4,
        bind_control_anchors=True,
        seed=42,
    )

    # Train ranks ENST_A >> ENST_B >> ENST_C >> ENST_D
    train_counts = {
        "s_tr_ctrl": {
            "ENSG00000001001": {"ENST_A": 120.0, "ENST_B": 40.0, "ENST_C": 15.0, "ENST_D": 5.0},
            "ENSG00000001002": {"ENST_X": 90.0, "ENST_Y": 30.0, "ENST_Z": 10.0},
        },
        "s_tr_kd": {
            "ENSG00000001001": {"ENST_A": 70.0, "ENST_B": 65.0, "ENST_C": 35.0, "ENST_D": 10.0},
            "ENSG00000001002": {"ENST_X": 50.0, "ENST_Y": 60.0, "ENST_Z": 20.0},
        },
    }
    train_meta = {
        "s_tr_ctrl": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "CTRL",
            "moa_family": "CTRL",
            "batch_id": "lab_a",
            "is_control": True,
        },
        "s_tr_kd": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "HNRNPC",
            "moa_family": infer_rbp_moa_family("HNRNPC"),
            "batch_id": "lab_a",
            "is_control": False,
        },
    }

    train_ds, train_summary = build_aligned_stage2_dataset(
        train_counts,
        train_meta,
        selected_gene_ids=("ENSG00000001001", "ENSG00000001002"),
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        fixed_vocab=None,
        cohort_id="encode_rbp_kd",
        platform="ILLUMINA_SR",
        config=cfg,
        restore_diagonal_identifiability=True,
    )
    assert isinstance(train_summary, IdentifiabilityRepairSummary)
    assert len(train_ds.contrast_pairs) == 2
    train_vocab = extract_train_transcript_vocab(train_ds)

    # Val and test completely INVERT isoform abundance rankings (ENST_D >> ENST_C >> ENST_B >> ENST_A)
    # and include an unexpressed 0-count transcript (ENST_A = 0.0) in test!
    val_counts = {
        "s_va_ctrl": {
            "ENSG00000001001": {"ENST_D": 150.0, "ENST_C": 50.0, "ENST_B": 15.0, "ENST_A": 5.0},
            "ENSG00000001002": {"ENST_Z": 100.0, "ENST_Y": 20.0, "ENST_X": 5.0},
        },
        "s_va_kd": {
            "ENSG00000001001": {"ENST_D": 40.0, "ENST_C": 140.0, "ENST_B": 30.0, "ENST_A": 10.0},
            "ENSG00000001002": {"ENST_Z": 25.0, "ENST_Y": 95.0, "ENST_X": 5.0},
        },
    }
    val_meta = {
        "s_va_ctrl": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "CTRL",
            "moa_family": "CTRL",
            "batch_id": "lab_a",
            "is_control": True,
        },
        "s_va_kd": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "PCBP2",
            "moa_family": infer_rbp_moa_family("PCBP2"),
            "batch_id": "lab_a",
            "is_control": False,
        },
    }
    test_counts = {
        "s_te_ctrl": {
            "ENSG00000001001": {"ENST_D": 180.0, "ENST_C": 20.0, "ENST_B": 10.0, "ENST_A": 0.0},
            "ENSG00000001002": {"ENST_Z": 80.0, "ENST_Y": 40.0, "ENST_X": 0.0},
        },
        "s_te_kd": {
            "ENSG00000001001": {"ENST_D": 20.0, "ENST_C": 170.0, "ENST_B": 20.0, "ENST_A": 0.0},
            "ENSG00000001002": {"ENST_Z": 10.0, "ENST_Y": 110.0, "ENST_X": 0.0},
        },
    }
    test_meta = {
        "s_te_ctrl": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "K562",
            "perturbation_id": "CTRL",
            "moa_family": "CTRL",
            "batch_id": "lab_k562",
            "is_control": True,
        },
        "s_te_kd": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "K562",
            "perturbation_id": "TARDBP",
            "moa_family": infer_rbp_moa_family("TARDBP"),
            "batch_id": "lab_k562",
            "is_control": False,
        },
    }

    val_ds, _ = build_aligned_stage2_dataset(
        val_counts,
        val_meta,
        selected_gene_ids=("ENSG00000001001", "ENSG00000001002"),
        split_guard=guard,
        allowed_roles=frozenset({"val"}),
        mode="val",
        fixed_vocab=train_vocab,
        cohort_id="encode_rbp_kd",
        platform="ILLUMINA_SR",
        config=cfg,
        restore_diagonal_identifiability=True,
    )
    test_ds, test_summary = build_aligned_stage2_dataset(
        test_counts,
        test_meta,
        selected_gene_ids=("ENSG00000001001", "ENSG00000001002"),
        split_guard=guard,
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        fixed_vocab=train_vocab,
        cohort_id="encode_rbp_kd",
        platform="ILLUMINA_SR",
        config=cfg,
        restore_diagonal_identifiability=True,
    )

    # Zero scrambled genes in both val and test
    assert verify_transcript_vocab_alignment(val_ds, train_vocab) == (True, ())
    assert verify_transcript_vocab_alignment(test_ds, train_vocab) == (True, ())

    # Verify read counts actually align to train_vocab's transcript index (not scrambled!)
    for sample in test_ds.samples:
        if sample.sample_id == "s_te_ctrl" and sample.gene_id == "ENSG00000001001":
            idx_d = sample.transcript_ids.index("ENST_D")
            idx_a = sample.transcript_ids.index("ENST_A")
            col_sums = np.asarray(sample.likelihoods.a.sum(axis=0)).ravel()
            assert int(np.argmax(col_sums)) == idx_d
            assert col_sums[idx_a] == pytest.approx(0.0)
            # Zero-count diagonal isoform MUST still be identifiable after repair
            assert sample.identifiability_weight == pytest.approx(1.0)

    # Control-bound anchor_logits invariant enforced on every split
    for ds in (train_ds, val_ds, test_ds):
        assert len(ds.contrast_pairs) == 2
        for pair in ds.contrast_pairs:
            assert pair.treated.transcript_ids == pair.control.transcript_ids
            assert np.allclose(pair.treated.anchor_logits, pair.control.anchor_logits, atol=1e-12, rtol=0.0)
            assert abs(float(np.mean(pair.control.anchor_logits))) < 1e-10

    assert test_summary.n_identifiable_genes_after == 2


# ---------------------------------------------------------------------------
# 3. Diagonal-RSEM Identifiability vs. Ambiguous Non-Diagonal G Preservation
# ---------------------------------------------------------------------------


def test_is_strictly_diagonal_likelihoods_and_restore_preserves_ambiguous_ker_g() -> None:
    g_diag_zero = "ENSG00000001001"
    g_diag_full = "ENSG00000001002"
    g_ambig = "ENSG00000001003"

    # Diagonal RSEM matrix with one 0-count isoform column (index 2 has 0 reads)
    lik_diag_zero = _make_diagonal_likelihoods((30, 15, 0), gene_id=g_diag_zero, sample_id="s_diag_zero")
    assert is_strictly_diagonal_likelihoods(lik_diag_zero) is True

    # Empty read matrix -> NOT strictly diagonal
    lik_empty = _make_diagonal_likelihoods((0, 0, 0), gene_id=g_diag_zero, sample_id="s_empty")
    assert is_strictly_diagonal_likelihoods(lik_empty) is False

    # Full-support diagonal matrix
    lik_diag_full = _make_diagonal_likelihoods((20, 20, 10), gene_id=g_diag_full, sample_id="s_diag_full")
    assert is_strictly_diagonal_likelihoods(lik_diag_full) is True

    # Non-diagonal ambiguous long-read matrix with exact collinearity (non-trivial ker G)
    ambig_rows = np.vstack(
        [
            np.tile(np.array([[0.5, 0.5, 0.0]], dtype=np.float64), (20, 1)),
            np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float64), (10, 1)),
        ]
    )
    lik_ambig = _make_likelihoods(ambig_rows, gene_id=g_ambig, sample_id="s_ambig")
    assert is_strictly_diagonal_likelihoods(lik_ambig) is False

    # Build samples:
    # - s_diag_zero has zero-support column -> compute_design_identifiability gives nullspace_dim=1, w_g=0.0
    # - s_diag_full has w_g=1.0
    # - s_ambig has ker G (nullspace_dim=1, w_g=0.0)
    s_diag_zero_ctrl = _make_sample(
        sample_id="s_ctrl",
        gene_id=g_diag_zero,
        transcript_ids=("T1", "T2", "T3"),
        likelihoods=_make_diagonal_likelihoods((30, 15, 0), gene_id=g_diag_zero, sample_id="s_ctrl"),
        is_control=True,
    )
    s_diag_zero_kd = _make_sample(
        sample_id="s_kd",
        gene_id=g_diag_zero,
        transcript_ids=("T1", "T2", "T3"),
        likelihoods=lik_diag_zero,
        is_control=False,
    )
    s_diag_full = _make_sample(
        sample_id="s_kd",
        gene_id=g_diag_full,
        transcript_ids=("T1", "T2", "T3"),
        likelihoods=lik_diag_full,
        is_control=False,
    )
    s_ambig = _make_sample(
        sample_id="s_lr_ambig",
        gene_id=g_ambig,
        transcript_ids=("T1", "T2", "T3"),
        likelihoods=lik_ambig,
        platform="ONT_CDNA",
        is_control=False,
    )

    assert s_diag_zero_ctrl.identifiability_weight == pytest.approx(0.0)
    assert s_diag_zero_kd.identifiability_weight == pytest.approx(0.0)
    assert s_diag_full.identifiability_weight == pytest.approx(1.0)
    assert s_ambig.identifiability.nullspace_dim >= 1
    assert s_ambig.identifiability_weight == pytest.approx(0.0)

    ds_raw = Stage2Dataset(
        [s_diag_zero_ctrl, s_diag_zero_kd, s_diag_full, s_ambig],
        build_within_platform_contrasts([s_diag_zero_ctrl, s_diag_zero_kd, s_diag_full, s_ambig]),
    )

    repaired_ds, summary = restore_diagonal_rsem_identifiability(ds_raw)
    assert isinstance(summary, IdentifiabilityRepairSummary)
    assert summary.n_total_samples == 4
    assert summary.n_previously_identifiable == 1
    assert summary.n_restored_diagonal == 2
    assert summary.n_remaining_ambiguous_unidentifiable == 1
    assert summary.n_identifiable_genes_before == 1
    assert summary.n_identifiable_genes_after == 2

    by_key = {(s.sample_id, s.gene_id): s for s in repaired_ds.samples}
    # Diagonal zero-count RSEM samples restored to 1.0
    assert by_key[("s_ctrl", g_diag_zero)].identifiability_weight == pytest.approx(1.0)
    assert by_key[("s_kd", g_diag_zero)].identifiability_weight == pytest.approx(1.0)
    # Previously identifiable diagonal sample untouched
    assert by_key[("s_kd", g_diag_full)].identifiability_weight == pytest.approx(1.0)
    # Non-diagonal ambiguous long-read sample keeps ker G / kappa_design weight 100% untouched!
    repaired_ambig = by_key[("s_lr_ambig", g_ambig)]
    assert repaired_ambig.identifiability_weight == pytest.approx(s_ambig.identifiability_weight)
    assert repaired_ambig.identifiability.nullspace_dim == s_ambig.identifiability.nullspace_dim
    assert repaired_ambig.identifiability.status == s_ambig.identifiability.status

    # Contrast pairs in repaired dataset carry the updated identifiability weights
    assert len(repaired_ds.contrast_pairs) == 1
    assert repaired_ds.contrast_pairs[0].treated.identifiability_weight == pytest.approx(1.0)
    assert repaired_ds.contrast_pairs[0].control.identifiability_weight == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 4. Leak-Free Empirical KD Efficacy Extraction & Nominal Fallback
# ---------------------------------------------------------------------------


def test_extract_empirical_kd_efficacy_and_leak_free_fallback(tmp_path: Path) -> None:
    g_spliced = "ENSG00000001001"
    target_hnrnpc = "ENSG00000092199"
    target_ptbp1 = "ENSG00000011304"

    quant_dir = tmp_path / "encode_quants"
    quant_dir.mkdir()

    def _write_rsem_tsv(sample_id: str, tpm_by_gene: dict[str, tuple[float, float]]) -> None:
        lines = ["transcript_id\tgene_id\tlength\teffective_length\texpected_count\tTPM\tFPKM\tIsoPct"]
        for gid, (t1_tpm, t2_tpm) in tpm_by_gene.items():
            lines.append(f"{gid}_T1.1\t{gid}.5\t1200\t1050.0\t50.0\t{t1_tpm:.4f}\t{t1_tpm:.4f}\t50.0")
            lines.append(f"{gid}_T2.1\t{gid}.5\t1100\t950.0\t50.0\t{t2_tpm:.4f}\t{t2_tpm:.4f}\t50.0")
        (quant_dir / f"{sample_id}.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Control basal: HNRNPC total TPM = 100.0, PTBP1 total TPM = 80.0
    _write_rsem_tsv("ENCFF_CTRL", {target_hnrnpc: (60.0, 40.0), target_ptbp1: (50.0, 30.0)})
    # Strong HNRNPC KD: total TPM = 10.0 (~ -3.32 log2FC)
    _write_rsem_tsv("ENCFF_KD_STRONG", {target_hnrnpc: (6.0, 4.0), target_ptbp1: (50.0, 30.0)})
    # Zero/no-effect PTBP1 KD: total TPM = 80.0 (0.0 log2FC)
    _write_rsem_tsv("ENCFF_KD_NONE", {target_hnrnpc: (60.0, 40.0), target_ptbp1: (50.0, 30.0)})
    # Note: ENCFF_KD_MISSING intentionally has no TSV file -> nominal fallback

    lik = _make_diagonal_likelihoods((20, 20), gene_id=g_spliced, sample_id="s")
    s_ctrl = _make_sample(
        sample_id="ENCFF_CTRL",
        gene_id=g_spliced,
        transcript_ids=("T1", "T2"),
        likelihoods=lik,
        perturbation_id="CTRL",
        is_control=True,
    )
    s_strong = _make_sample(
        sample_id="ENCFF_KD_STRONG",
        gene_id=g_spliced,
        transcript_ids=("T1", "T2"),
        likelihoods=lik,
        perturbation_id="HNRNPC",
        is_control=False,
    )
    s_none = _make_sample(
        sample_id="ENCFF_KD_NONE",
        gene_id=g_spliced,
        transcript_ids=("T1", "T2"),
        likelihoods=lik,
        perturbation_id="PTBP1",
        is_control=False,
    )
    s_missing = _make_sample(
        sample_id="ENCFF_KD_MISSING",
        gene_id=g_spliced,
        transcript_ids=("T1", "T2"),
        likelihoods=lik,
        perturbation_id="HNRNPC",
        is_control=False,
    )
    ds = Stage2Dataset([s_ctrl, s_strong, s_none, s_missing], build_within_platform_contrasts([s_ctrl, s_strong, s_none, s_missing]))

    sym_map = {"HNRNPC": target_hnrnpc, "PTBP1": target_ptbp1}
    records = extract_empirical_kd_efficacy(
        ds,
        quant_dir=quant_dir,
        symbol_to_gene_id=sym_map,
        nominal_kd_log2fc=-2.0,
    )

    assert set(records.keys()) == {"ENCFF_CTRL", "ENCFF_KD_STRONG", "ENCFF_KD_NONE", "ENCFF_KD_MISSING"}
    for rec in records.values():
        assert isinstance(rec, KdEfficacyRecord)
        assert 0.0 <= rec.kd_efficacy_score <= 1.0
        assert rec.basal_ctrl_tpm >= 0.0
        assert np.isfinite(rec.kd_log2fc)

    # Control invariants
    rec_ctrl = records["ENCFF_CTRL"]
    assert rec_ctrl.is_control is True
    assert rec_ctrl.kd_log2fc == pytest.approx(0.0)
    assert rec_ctrl.kd_efficacy_score == pytest.approx(0.0)

    # Strong empirical KD vs no-effect empirical KD
    rec_strong = records["ENCFF_KD_STRONG"]
    rec_none = records["ENCFF_KD_NONE"]
    assert rec_strong.is_empirical is True
    assert rec_strong.target_gene_id == target_hnrnpc
    assert rec_strong.treated_tpm == pytest.approx(10.0)
    assert rec_strong.basal_ctrl_tpm == pytest.approx(100.0)
    assert rec_strong.kd_log2fc < -2.0
    assert rec_strong.kd_efficacy_score > 0.5

    assert rec_none.is_empirical is True
    assert rec_none.target_gene_id == target_ptbp1
    assert abs(rec_none.kd_log2fc) < 0.05
    assert rec_none.kd_efficacy_score == pytest.approx(0.0, abs=1e-6)
    assert rec_strong.kd_efficacy_score > rec_none.kd_efficacy_score

    # Missing file falls back cleanly to nominal KD without crashing
    rec_missing = records["ENCFF_KD_MISSING"]
    assert rec_missing.is_empirical is False
    assert rec_missing.treated_tpm is None
    assert rec_missing.kd_log2fc == pytest.approx(-2.0)
    assert rec_missing.kd_efficacy_score > 0.0

    # Leak-free test-split evaluation using train-only `control_basal_tpm_by_gene` (no test control TSV needed)
    test_only_ds = Stage2Dataset([s_strong])
    leak_free_records = extract_empirical_kd_efficacy(
        test_only_ds,
        quant_dir=quant_dir,
        symbol_to_gene_id=sym_map,
        control_basal_tpm_by_gene={target_hnrnpc: 120.0},
        nominal_kd_log2fc=-2.0,
    )
    lf_rec = leak_free_records["ENCFF_KD_STRONG"]
    assert lf_rec.is_empirical is True
    assert lf_rec.basal_ctrl_tpm == pytest.approx(120.0)
    assert lf_rec.kd_log2fc < -3.0

    # Full nominal fallback when quant_dir is None
    nominal_records = extract_empirical_kd_efficacy(ds, quant_dir=None, nominal_kd_log2fc=-1.5)
    assert nominal_records["ENCFF_CTRL"].kd_log2fc == pytest.approx(0.0)
    assert nominal_records["ENCFF_CTRL"].kd_efficacy_score == pytest.approx(0.0)
    assert nominal_records["ENCFF_KD_STRONG"].is_empirical is False
    assert nominal_records["ENCFF_KD_STRONG"].kd_log2fc == pytest.approx(-1.5)

    # Boundary cases:
    # (a) Upregulation (treated_tpm > basal_ctrl_tpm) -> kd_log2fc > 0 and kd_efficacy_score == 0.0
    _write_rsem_tsv("ENCFF_KD_UPREG", {target_hnrnpc: (150.0, 100.0), target_ptbp1: (50.0, 30.0)})
    s_upreg = _make_sample(
        sample_id="ENCFF_KD_UPREG",
        gene_id=g_spliced,
        transcript_ids=("T1", "T2"),
        likelihoods=lik,
        perturbation_id="HNRNPC",
        is_control=False,
    )
    # (b) Unmapped perturbation_id (absent from symbol_to_gene_id) -> clean nominal fallback
    s_unmapped = _make_sample(
        sample_id="ENCFF_KD_UNMAPPED",
        gene_id=g_spliced,
        transcript_ids=("T1", "T2"),
        likelihoods=lik,
        perturbation_id="UNMAPPED_RBP",
        is_control=False,
    )
    _write_rsem_tsv("ENCFF_KD_UNMAPPED", {target_hnrnpc: (10.0, 10.0)})
    ds_edge = Stage2Dataset([s_ctrl, s_upreg, s_unmapped], build_within_platform_contrasts([s_ctrl, s_upreg, s_unmapped]))
    edge_records = extract_empirical_kd_efficacy(
        ds_edge,
        quant_dir=quant_dir,
        symbol_to_gene_id=sym_map,
        nominal_kd_log2fc=-2.0,
    )
    rec_upreg = edge_records["ENCFF_KD_UPREG"]
    assert rec_upreg.is_empirical is True
    assert rec_upreg.treated_tpm == pytest.approx(250.0)
    assert rec_upreg.basal_ctrl_tpm == pytest.approx(100.0)
    assert rec_upreg.kd_log2fc > 0.0
    assert rec_upreg.kd_efficacy_score == pytest.approx(0.0, abs=1e-6)

    rec_unmapped = edge_records["ENCFF_KD_UNMAPPED"]
    assert rec_unmapped.is_empirical is False
    assert rec_unmapped.target_gene_id is None
    assert 0.0 <= rec_unmapped.kd_efficacy_score <= 1.0
    assert np.isfinite(rec_unmapped.kd_log2fc)

    # (c) Zero basal_ctrl_tpm == 0.0 -> finite kd_log2fc and bounded kd_efficacy_score in [0, 1] (no div-by-zero/NaN)
    zero_basal_records = extract_empirical_kd_efficacy(
        Stage2Dataset([s_strong]),
        quant_dir=quant_dir,
        symbol_to_gene_id=sym_map,
        control_basal_tpm_by_gene={target_hnrnpc: 0.0},
        nominal_kd_log2fc=-2.0,
    )
    rec_zero_basal = zero_basal_records["ENCFF_KD_STRONG"]
    assert rec_zero_basal.basal_ctrl_tpm == pytest.approx(0.0)
    assert np.isfinite(rec_zero_basal.kd_log2fc)
    assert 0.0 <= rec_zero_basal.kd_efficacy_score <= 1.0


# ---------------------------------------------------------------------------
# 5. Assay-Split Delta J Supervision Masks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("long_read_platform", ("ONT_CDNA", "ONT_DRNA", "PACBIO_KINNEX"))
def test_assay_split_delta_j_supervision_tags_and_masks(long_read_platform: str) -> None:
    assert long_read_platform in LONG_READ_PLATFORMS
    assert "ILLUMINA_SR" not in LONG_READ_PLATFORMS

    gid = "ENSG00000001001"
    tx4 = ("T00", "T10", "T01", "T11")

    # 1. Long-read phased sample across every supported long-read platform
    s_lr = _make_sample(
        sample_id=f"s_lr_{long_read_platform.lower()}",
        gene_id=gid,
        transcript_ids=tx4,
        likelihoods=_make_diagonal_likelihoods((25, 25, 25, 25), gene_id=gid, sample_id="s_lr"),
        platform=long_read_platform,
        m_sites=2,
    )
    # 2. Short-read diagonal sample with all 4 corners well-populated
    s_sr_full = _make_sample(
        sample_id="s_sr_full",
        gene_id=gid,
        transcript_ids=tx4,
        likelihoods=_make_diagonal_likelihoods((25, 25, 25, 25), gene_id=gid, sample_id="s_sr_full"),
        platform="ILLUMINA_SR",
        m_sites=2,
    )
    # 3. Short-read diagonal sample with a degenerate 0-count corner (T11 == 0)
    s_sr_degen = _make_sample(
        sample_id="s_sr_degen",
        gene_id=gid,
        transcript_ids=tx4,
        likelihoods=_make_diagonal_likelihoods((40, 35, 25, 0), gene_id=gid, sample_id="s_sr_degen"),
        platform="ILLUMINA_SR",
        m_sites=2,
    )

    tag_lr = classify_sample_assay_supervision(s_lr)
    tag_sr_default = classify_sample_assay_supervision(s_sr_full)
    tag_sr_degen_default = classify_sample_assay_supervision(s_sr_degen)

    assert isinstance(tag_lr, AssaySupervisionTag)
    assert tag_lr.platform == long_read_platform
    assert tag_lr.assay_mode == "long_read_phased"
    assert tag_lr.delta_j_supervision_weight == pytest.approx(1.0)
    assert tag_lr.n_nondegenerate_corners == 4

    # Default assay-split supervision assigns 0.0 Delta J supervision weight to short-read diagonal samples
    assert tag_sr_default.assay_mode == "short_read_diagonal"
    assert tag_sr_default.delta_j_supervision_weight == pytest.approx(0.0)
    assert tag_sr_default.n_nondegenerate_corners == 4

    assert tag_sr_degen_default.assay_mode == "short_read_diagonal"
    assert tag_sr_degen_default.delta_j_supervision_weight == pytest.approx(0.0)
    assert tag_sr_degen_default.n_nondegenerate_corners == 3

    # With positive short_read_delta_j_weight, non-degenerate 4-corner short-read receives weight
    # while degenerate 0-count corner short-read remains masked to 0.0!
    tag_sr_full_weighted = classify_sample_assay_supervision(
        s_sr_full,
        short_read_delta_j_weight=0.25,
        long_read_delta_j_weight=1.0,
        min_corner_prob=0.05,
    )
    tag_sr_degen_weighted = classify_sample_assay_supervision(
        s_sr_degen,
        short_read_delta_j_weight=0.25,
        long_read_delta_j_weight=1.0,
        min_corner_prob=0.05,
    )
    assert tag_sr_full_weighted.delta_j_supervision_weight == pytest.approx(0.25)
    assert tag_sr_degen_weighted.delta_j_supervision_weight == pytest.approx(0.0)

    # Vectorized mask matches per-sample tags exactly in float64
    samples = [s_lr, s_sr_full, s_sr_degen]
    mask = compute_delta_j_supervision_mask(
        samples,
        short_read_delta_j_weight=0.25,
        long_read_delta_j_weight=1.0,
        min_corner_prob=0.05,
    )
    assert mask.dtype == np.float64
    assert mask.shape == (3,)
    assert np.all(np.isfinite(mask))
    assert np.allclose(mask, np.array([1.0, 0.25, 0.0], dtype=np.float64))

    empty_mask = compute_delta_j_supervision_mask([])
    assert empty_mask.dtype == np.float64
    assert empty_mask.shape == (0,)


# ---------------------------------------------------------------------------
# 6. Strict D037 confirmation_locked Exclusion & K562 Transport Split Separation
# ---------------------------------------------------------------------------


def test_d037_confirmation_locked_exclusion_and_k562_train_val_isolation(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    cfg = EncodeCorpusBuildConfig(
        max_genes=10,
        min_transcripts_per_gene=2,
        max_transcripts_per_gene=6,
        min_total_count_per_gene=5.0,
        min_reads_per_gene=5,
        cis_in_dim=6,
        iso_in_dim=4,
        unk_in_dim=4,
        bind_control_anchors=True,
        seed=7,
    )

    counts = {
        "s_tr_ctrl": {
            "ENSG00000001001": {"T1": 50.0, "T2": 30.0},
            "ENSG00000800008": {"T1": 60.0, "T2": 40.0},  # chr8 locked!
            M02_REPORTING_GENES[0]: {"T1": 70.0, "T2": 30.0},  # M02 locked!
        },
        "s_tr_kd": {
            "ENSG00000001001": {"T1": 20.0, "T2": 60.0},
            "ENSG00000800008": {"T1": 10.0, "T2": 90.0},
            M02_REPORTING_GENES[0]: {"T1": 20.0, "T2": 80.0},
        },
    }
    meta = {
        "s_tr_ctrl": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "CTRL",
            "moa_family": "CTRL",
            "batch_id": "b0",
            "is_control": True,
        },
        "s_tr_kd": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "HNRNPC",
            "moa_family": infer_rbp_moa_family("HNRNPC"),
            "batch_id": "b0",
            "is_control": False,
        },
    }

    # Unconditionally rejects confirmation_locked role and test role in train/val mode
    with pytest.raises(ValueError):
        build_aligned_stage2_dataset(
            counts,
            meta,
            selected_gene_ids=("ENSG00000001001",),
            split_guard=guard,
            allowed_roles=frozenset({"confirmation_locked"}),
            mode="eval_test",
            config=cfg,
        )
    with pytest.raises(ValueError):
        build_aligned_stage2_dataset(
            counts,
            meta,
            selected_gene_ids=("ENSG00000001001",),
            split_guard=guard,
            allowed_roles=frozenset({"test"}),
            mode="train",
            config=cfg,
        )

    # D037 chr8 & M02 reporting genes are unconditionally stripped even if passed in selected_gene_ids
    ds_train, _ = build_aligned_stage2_dataset(
        counts,
        meta,
        selected_gene_ids=("ENSG00000001001", "ENSG00000800008", M02_REPORTING_GENES[0]),
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        config=cfg,
    )
    assert ds_train.gene_ids() == frozenset({"ENSG00000001001"})
    assert guard.audit_gene_ids_clean(tuple(ds_train.gene_ids())) == ()

    # Multi-axis disjointness audit confirms 0 K562 in train/val and 0 D037 leaks
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4"}),
        val_rbps=frozenset({"PCBP2"}),
        min_train_rbps=1,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )
    val_ds, _ = build_aligned_stage2_dataset(
        {
            "s_va_ctrl": {"ENSG00000001001": {"T1": 50.0, "T2": 30.0}},
            "s_va_kd": {"ENSG00000001001": {"T1": 15.0, "T2": 65.0}},
        },
        {
            "s_va_ctrl": {
                "cohort_id": "encode_rbp_kd",
                "cell_context": "HepG2",
                "perturbation_id": "CTRL",
                "moa_family": "CTRL",
                "batch_id": "b0",
                "is_control": True,
            },
            "s_va_kd": {
                "cohort_id": "encode_rbp_kd",
                "cell_context": "HepG2",
                "perturbation_id": "PCBP2",
                "moa_family": infer_rbp_moa_family("PCBP2"),
                "batch_id": "b0",
                "is_control": False,
            },
        },
        selected_gene_ids=("ENSG00000001001",),
        split_guard=guard,
        allowed_roles=frozenset({"val"}),
        mode="val",
        fixed_vocab=extract_train_transcript_vocab(ds_train),
        config=cfg,
    )
    test_ds, _ = build_aligned_stage2_dataset(
        {
            "s_te_ctrl": {
                "ENSG00000001001": {"T1": 50.0, "T2": 30.0},
                "ENSG00000800008": {"T1": 55.0, "T2": 45.0},  # D037 chr8 gene in eval_test!
                M02_REPORTING_GENES[0]: {"T1": 60.0, "T2": 40.0},  # D037 M02 gene in eval_test!
            },
            "s_te_kd": {
                "ENSG00000001001": {"T1": 10.0, "T2": 70.0},
                "ENSG00000800008": {"T1": 15.0, "T2": 85.0},
                M02_REPORTING_GENES[0]: {"T1": 10.0, "T2": 90.0},
            },
        },
        {
            "s_te_ctrl": {
                "cohort_id": "encode_rbp_kd",
                "cell_context": "K562",
                "perturbation_id": "CTRL",
                "moa_family": "CTRL",
                "batch_id": "b1",
                "is_control": True,
            },
            "s_te_kd": {
                "cohort_id": "encode_rbp_kd",
                "cell_context": "K562",
                "perturbation_id": "TARDBP",
                "moa_family": infer_rbp_moa_family("TARDBP"),
                "batch_id": "b1",
                "is_control": False,
            },
        },
        selected_gene_ids=("ENSG00000001001", "ENSG00000800008", M02_REPORTING_GENES[0]),
        split_guard=guard,
        allowed_roles=frozenset({"test"}),
        mode="eval_test",
        fixed_vocab=extract_train_transcript_vocab(ds_train),
        config=cfg,
    )
    # D037 genes MUST remain excluded even in mode="eval_test"
    assert test_ds.gene_ids() == frozenset({"ENSG00000001001"})
    assert guard.audit_gene_ids_clean(tuple(test_ds.gene_ids())) == ()

    audit = audit_multi_axis_disjointness(ds_train, val_ds, test_ds, split_guard=guard, policy=policy)
    assert audit.passed is True
    assert "K562" not in audit.train_cell_lines
    assert "K562" not in audit.val_cell_lines
    assert audit.leaked_cell_lines == ()
    assert audit.d037_leaked_genes == ()

    # Negative isolation: passing K562 or confirmation_locked samples to train/val MUST be rejected or excluded
    k562_leak_counts = {
        "s_tr_ctrl": {"ENSG00000001001": {"T1": 50.0, "T2": 30.0}},
        "s_test_k562_tardbp": {"ENSG00000001001": {"T1": 15.0, "T2": 65.0}},
    }
    k562_leak_meta = {
        "s_tr_ctrl": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "CTRL",
            "moa_family": "CTRL",
            "batch_id": "b0",
            "is_control": True,
        },
        "s_test_k562_tardbp": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "K562",
            "perturbation_id": "TARDBP",
            "moa_family": infer_rbp_moa_family("TARDBP"),
            "batch_id": "b1",
            "is_control": False,
        },
    }
    locked_sample_counts = {
        "s_tr_ctrl": {"ENSG00000001001": {"T1": 50.0, "T2": 30.0}},
        "s_locked_chr8": {"ENSG00000001001": {"T1": 20.0, "T2": 60.0}},
    }
    locked_sample_meta = {
        "s_tr_ctrl": k562_leak_meta["s_tr_ctrl"],
        "s_locked_chr8": {
            "cohort_id": "encode_rbp_kd",
            "cell_context": "HepG2",
            "perturbation_id": "LOCKED_PERT",
            "moa_family": "LOCKED_MOA",
            "batch_id": "b0",
            "is_control": False,
        },
    }
    for split_mode, roles in (("train", frozenset({"train"})), ("val", frozenset({"val"}))):
        try:
            ds_k562_attempt, _ = build_aligned_stage2_dataset(
                k562_leak_counts,
                k562_leak_meta,
                selected_gene_ids=("ENSG00000001001",),
                split_guard=guard,
                allowed_roles=roles,
                mode=split_mode,  # type: ignore[arg-type]
                config=cfg,
            )
        except ValueError:
            pass
        else:
            # If returned instead of raising, either K562 was excluded or audit_multi_axis_disjointness MUST fail
            if any(s.cell_context == "K562" for s in ds_k562_attempt.samples):
                bad_audit = audit_multi_axis_disjointness(
                    ds_k562_attempt if split_mode == "train" else ds_train,
                    ds_k562_attempt if split_mode == "val" else val_ds,
                    test_ds,
                    split_guard=guard,
                    policy=policy,
                )
                assert bad_audit.passed is False
                assert "K562" in bad_audit.leaked_cell_lines

        try:
            ds_locked_attempt, _ = build_aligned_stage2_dataset(
                locked_sample_counts,
                locked_sample_meta,
                selected_gene_ids=("ENSG00000001001",),
                split_guard=guard,
                allowed_roles=roles,
                mode=split_mode,  # type: ignore[arg-type]
                config=cfg,
            )
        except ValueError:
            pass
        else:
            assert all(s.sample_id != "s_locked_chr8" for s in ds_locked_attempt.samples)


def test_partition_k562_transport_experiments_separation_and_validation() -> None:
    policy = MultiAxisSplitPolicy(
        test_cell_lines=frozenset({"K562"}),
        test_rbps=frozenset({"TARDBP", "SF3B4"}),
        val_rbps=frozenset({"PCBP2", "QKI"}),
        min_train_rbps=2,
        min_val_rbps=1,
        allow_training_on_eval_only_outputs=False,
    )
    train_rbps = frozenset({"HNRNPC", "PTBP1", "RBFOX2"})
    val_rbps = frozenset({"PCBP2", "QKI"})
    disjoint_test_rbps = frozenset({"TARDBP", "SF3B4", "SRRM4"})

    experiments = (
        # HepG2 train experiments (must NEVER enter K562 Transport)
        _make_experiment("ENCSR_HEP_HNRNPC", target_rbp="HNRNPC-human", biosample="HepG2"),
        _make_experiment("ENCSR_HEP_PTBP1", target_rbp="PTBP1-human", biosample="HepG2"),
        # K562 overlapping-train-RBP experiments -> MUST be selected for Transport
        _make_experiment("ENCSR_K562_HNRNPC", target_rbp="HNRNPC-human", biosample="K562", controls=("ENCSR_K562_CTRL",)),
        _make_experiment("ENCSR_K562_PTBP1", target_rbp="PTBP1", biosample="K562", controls=("ENCSR_K562_CTRL",)),
        # K562 val-RBP experiment -> MUST be excluded from Transport
        _make_experiment("ENCSR_K562_PCBP2", target_rbp="PCBP2-human", biosample="K562", controls=("ENCSR_K562_CTRL",)),
        # K562 disjoint test-RBP experiments -> MUST stay disjoint from Transport
        _make_experiment("ENCSR_K562_TARDBP", target_rbp="TARDBP-human", biosample="K562", controls=("ENCSR_K562_CTRL",)),
        _make_experiment("ENCSR_K562_SRRM4", target_rbp="SRRM4-human", biosample="K562", controls=("ENCSR_K562_CTRL",)),
        # K562 matched control
        _make_experiment("ENCSR_K562_CTRL", target_rbp="CTRL", biosample="K562", is_control=True),
    )

    selected, summary = partition_k562_transport_experiments(
        experiments,
        train_rbps=train_rbps,
        val_rbps=val_rbps,
        disjoint_test_rbps=disjoint_test_rbps,
        policy=policy,
        transport_cell_line="K562",
    )

    assert isinstance(summary, TransportSplitSummary)
    assert summary.transport_cell_line == "K562"
    assert summary.disjoint_overlap_count == 0
    assert summary.val_overlap_count == 0
    assert summary.d037_clean is True
    assert set(summary.transport_rbps) == {"HNRNPC", "PTBP1"}
    assert summary.n_transport_rbps == 2
    assert set(summary.transport_rbps).issubset(train_rbps)
    assert set(summary.transport_rbps).isdisjoint(val_rbps)
    assert set(summary.transport_rbps).isdisjoint(disjoint_test_rbps)
    assert summary.n_transport_experiments >= 2

    # Every returned experiment belongs strictly to K562; non-control targets are strictly in train_rbps
    assert len(selected) >= 2
    selected_non_ctrl = [e for e in selected if not e.is_control]
    assert {e.experiment_accession for e in selected_non_ctrl} == {"ENCSR_K562_HNRNPC", "ENCSR_K562_PTBP1"}
    for exp in selected:
        assert exp.biosample == "K562"
        if not exp.is_control:
            norm = normalize_rbp_symbol(exp.target_rbp)
            assert norm in train_rbps
            assert norm not in val_rbps
            assert norm not in disjoint_test_rbps

    # Refuses transport_cell_line that is NOT held out in policy.test_cell_lines (prevents HepG2 train/val leak!)
    with pytest.raises(ValueError):
        partition_k562_transport_experiments(
            experiments,
            train_rbps=train_rbps,
            val_rbps=val_rbps,
            disjoint_test_rbps=disjoint_test_rbps,
            policy=policy,
            transport_cell_line="HepG2",
        )
