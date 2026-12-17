"""Blind contract tests for `read2iso.stage2.features` and `read2iso.stage2.train` (`M14-T5`).

Designed strictly from `docs/milestones/M14-stage2b-training.md` and the public `*.pyi` stubs.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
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
from read2iso.stage2 import (
    CellGemmaLoRABackbone,
    CisTrunkConfig,
    GeneLayerBSample,
    IsoGemmaCisTrans,
    IsoGemmaCisTransConfig,
    LayerBLossConfig,
    LoRAConfig,
    PlatformNuisanceConfig,
    Stage2DataConfig,
    Stage2Dataset,
    Stage2SplitGuard,
    SwapEquivarianceReport,
    TransBackboneConfig,
    audit_swap_equivariance,
    build_within_platform_contrasts,
    load_stage2_checkpoint,
)
from read2iso.stage2.features import (
    FEATURE_CACHE_SCHEMA_VERSION,
    CachedEmbeddingStore,
    FeatureCacheManifest,
    GeneSequenceWindow,
    PerturbationDescriptor,
    apply_cached_backbone_embeddings,
    build_perturbation_descriptors,
    extract_gene_junction_windows,
    load_perturbation_matrix_samples,
    merge_stage2_datasets,
)
from read2iso.stage2.train import (
    EpochMetrics,
    Stage2TrainConfig,
    Stage2Trainer,
    Stage2TrainRunReport,
    ValCandidateResult,
    select_best_val_checkpoint,
)

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))

_REVCOMP_TABLE = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(seq: str) -> str:
    return seq.translate(_REVCOMP_TABLE)[::-1].upper()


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


def _build_split_guard(tmp_path: Path) -> Stage2SplitGuard:
    datasets = (
        DatasetRecord(
            cohort_id="longcell_jurkat",
            title="Longcell Jurkat",
            citation_id="longcell2024",
            access_status="PUBLIC_VERIFIED",
            accessions=("PRJNA000101",),
            repository="GEO",
            platforms=("ONT_CDNA",),
            modalities=("long_read_rna",),
            organism="Homo sapiens",
            n_samples=6,
            n_perturbations=3,
            license_note="CC-BY-4.0",
            provenance_url="https://example.org/longcell",
        ),
    )
    samples = (
        PerturbationSample(
            sample_id="s_train_ctrl",
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ONT_CDNA",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_train_treat",
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            perturbation_id="HNRNPLL_KD",
            moa_family="RBP_HNRNP",
            platform="ONT_CDNA",
            chromosomes=("chr1", "chr2", "chr3"),
            gene_ids=("ENSG00000001001", "ENSG00000001002", "ENSG00000001003"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_treat",
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            perturbation_id="PCBP2_KD",
            moa_family="RBP_PCBP",
            platform="ONT_CDNA",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_test_heldout",
            cohort_id="longcell_jurkat",
            cell_context="K562_heldout",
            perturbation_id="TARDBP_KD",
            moa_family="RBP_TDP43",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            perturbation_id="PERT_LOCKED",
            moa_family="MOA_LOCKED",
            platform="ONT_CDNA",
            chromosomes=("chr8", "chr9", "chr18"),
            gene_ids=("ENSG00000800008", "ENSG00000800009", "ENSG00000800018"),
            is_control=False,
        ),
    )
    policy = SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset(M02_REPORTING_GENES),
        heldout_cell_contexts=frozenset({"K562_heldout"}),
        heldout_perturbations=frozenset({"TARDBP_KD"}),
        heldout_moa_families=frozenset({"RBP_TDP43"}),
        val_fraction=0.35,
        seed=19,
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
    manifest_path = tmp_path / "m14_manifest.json"
    save_manifest(manifest_path, manifest)
    gene_chromosomes = {
        "ENSG00000001001": "chr1",
        "ENSG00000001002": "chr2",
        "ENSG00000001003": "chr3",
        "ENSG00000001004": "chr4",
        "ENSG00000001005": "chr5",
        "ENSG00000800008": "chr8",
        "ENSG00000800009": "chr9",
        "ENSG00000800018": "chr18",
    }
    return Stage2SplitGuard.from_manifest(manifest_path, gene_chromosomes=gene_chromosomes)


def _make_sample(
    *,
    sample_id: str,
    gene_id: str = "ENSG00000001001",
    cohort_id: str = "longcell_jurkat",
    cell_context: str = "Jurkat",
    perturbation_id: str = "PERT_A",
    moa_family: str = "RBP_A",
    platform: str = "ONT_CDNA",
    batch_id: str = "batch_0",
    is_control: bool = False,
    isoform_probs: tuple[float, ...] = (0.75, 0.15, 0.05, 0.05),
    n_reads: int = 24,
    m_sites: int = 2,
    cis_in_dim: int = 6,
    iso_in_dim: int = 4,
    unk_in_dim: int = 4,
    seed: int = 11,
) -> GeneLayerBSample:
    rng = np.random.default_rng(seed)
    k_total = len(isoform_probs)
    probs = np.asarray(isoform_probs, dtype=np.float64)
    probs = probs / probs.sum()

    # Build a full-rank well-conditioned read-likelihood matrix reflecting `probs`
    counts = np.maximum(1, np.round(probs * n_reads).astype(int))
    rows: list[np.ndarray] = []
    for k, cnt in enumerate(counts):
        for _ in range(int(cnt)):
            row = np.full(k_total, 0.05 / max(k_total - 1, 1), dtype=np.float64)
            row[k] = 0.95
            rows.append(row)
    dense = np.vstack(rows)
    lik = _make_likelihoods(dense, gene_id=gene_id, sample_id=sample_id)
    ident = compute_design_identifiability(lik, gene_id=gene_id)

    transcript_ids = tuple(f"ENST_{gene_id}_{i}" for i in range(k_total))
    anchor = np.zeros((k_total,), dtype=np.float64)

    if m_sites > 0:
        b_tilde = np.array(
            [[(-0.5 if ((k >> s) & 1) == 0 else 0.5) for s in range(m_sites)] for k in range(k_total)],
            dtype=np.float64,
        )
        active_pairs = tuple((i, j) for i in range(m_sites) for j in range(i + 1, m_sites))
        c0 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64)
        c1 = rng.normal(0.0, 0.5, size=(m_sites, cis_in_dim)).astype(np.float64)
        pair_dist = np.full((len(active_pairs),), 300.0, dtype=np.float64)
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
        likelihoods=lik,
        identifiability=ident,
        identifiability_weight=1.0,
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


def _make_compact_model_config(
    *,
    state_dim: int = 6,
    pert_dim: int = 6,
    z_trans_dim: int = 6,
    cis_in_dim: int = 6,
    hidden_dim: int = 8,
    iso_in_dim: int = 4,
    unk_in_dim: int = 4,
    seed: int = 23,
) -> IsoGemmaCisTransConfig:
    return IsoGemmaCisTransConfig(
        trans=TransBackboneConfig(
            model_id="google/cellgemma-e4b",
            mode="compact_proxy",
            state_dim=state_dim,
            pert_dim=pert_dim,
            hidden_dim=10,
            z_trans_dim=z_trans_dim,
            n_layers=1,
            lora=LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
            seed=seed,
            allow_training_on_eval_only_outputs=False,
        ),
        cis=CisTrunkConfig(
            model_id="johahi/flashzoi-replicate-0",
            mode="compact_proxy",
            cis_in_dim=cis_in_dim,
            hidden_dim=hidden_dim,
            n_layers=1,
            n_heads=2,
            z_trans_dim=z_trans_dim,
            seed=seed + 1,
            allow_training_on_eval_only_outputs=False,
        ),
        nuisance=PlatformNuisanceConfig(
            n_platforms=3,
            n_batches=3,
            embed_dim=4,
            nuisance_max_abs=1.5,
            l2_weight=1e-2,
        ),
        iso_in_dim=iso_in_dim,
        unk_in_dim=unk_in_dim,
        h_max=4.0,
        j_max=2.0,
        unk_max=3.0,
        pair_rank=2,
    )


def _make_identifiable_train_val_datasets() -> tuple[Stage2Dataset, Stage2Dataset]:
    """Construct clean train/val datasets with strong identifiable perturbation signal."""
    train_samples: list[GeneLayerBSample] = []
    val_samples: list[GeneLayerBSample] = []

    genes = ("ENSG00000001001", "ENSG00000001002", "ENSG00000001003")
    for idx, gene_id in enumerate(genes):
        seed_base = 100 + idx * 10
        # Control stays balanced around uniform anchor
        ctrl = _make_sample(
            sample_id="s_train_ctrl",
            gene_id=gene_id,
            is_control=True,
            isoform_probs=(0.25, 0.25, 0.25, 0.25),
            n_reads=32,
            seed=seed_base,
        )
        # Treated shifts strongly toward isoform 3 (both sites = +0.5 -> marginal + pairwise signal)
        treat = _make_sample(
            sample_id="s_train_treat",
            gene_id=gene_id,
            perturbation_id="HNRNPLL_KD",
            moa_family="RBP_HNRNP",
            is_control=False,
            isoform_probs=(0.04, 0.06, 0.10, 0.80),
            n_reads=32,
            seed=seed_base,
        )
        # Keep identical cis features for same gene across control/treated
        treat = replace(
            treat,
            site_choice0_features=ctrl.site_choice0_features.copy(),
            site_choice1_features=ctrl.site_choice1_features.copy(),
            isoform_features=ctrl.isoform_features.copy(),
            pair_distances=ctrl.pair_distances.copy(),
        )
        train_samples.extend([ctrl, treat])

        val_ctrl = replace(ctrl, sample_id="s_val_ctrl")
        val_treat = replace(treat, sample_id="s_val_treat")
        val_samples.extend([val_ctrl, val_treat])

    train_ds = Stage2Dataset(train_samples, build_within_platform_contrasts(train_samples))
    val_ds = Stage2Dataset(val_samples, build_within_platform_contrasts(val_samples))
    return train_ds, val_ds


# ---------------------------------------------------------------------------
# 1. CachedEmbeddingStore
# ---------------------------------------------------------------------------


def test_cached_embedding_store_roundtrip_atomic_and_readonly(tmp_path: Path) -> None:
    assert isinstance(FEATURE_CACHE_SCHEMA_VERSION, int)
    assert FEATURE_CACHE_SCHEMA_VERSION >= 1

    emb_a = np.array([[1.0, -2.5, 3.25, 0.5], [0.25, 0.75, -1.0, 2.0]], dtype=np.float32)
    emb_b = np.array([[0.1, 0.2, 0.3, 0.4], [-0.5, -0.6, -0.7, -0.8]], dtype=np.float64)
    store = CachedEmbeddingStore(
        backbone_model_id="johahi/flashzoi-replicate-0",
        backbone_role="cis",
        embeddings={"gene_b": emb_b, "gene_a": emb_a},
        metadata={"source": "unit_test", "window_bp": 512},
    )

    assert store.keys() == ("gene_a", "gene_b")
    assert store.contains("gene_a") is True
    assert store.contains("missing") is False

    got_a = store.get("gene_a")
    assert got_a.dtype == np.float64
    assert np.allclose(got_a, emb_a.astype(np.float64))
    assert got_a.flags.writeable is False
    with pytest.raises((ValueError, TypeError)):
        got_a[0, 0] = 999.0

    with pytest.raises(KeyError):
        store.get("nonexistent_key")

    cache_path = tmp_path / "flashzoi_cis.npz"
    saved_manifest = store.save(cache_path)
    assert isinstance(saved_manifest, FeatureCacheManifest)
    assert saved_manifest.schema_version == FEATURE_CACHE_SCHEMA_VERSION
    assert saved_manifest.backbone_model_id == "johahi/flashzoi-replicate-0"
    assert saved_manifest.backbone_role == "cis"
    assert saved_manifest.embedding_dim == 4
    assert saved_manifest.n_entries == 2
    assert len(saved_manifest.weights_sha256) == 64
    assert saved_manifest.entry_keys == ("gene_a", "gene_b")
    assert cache_path.exists()

    loaded = CachedEmbeddingStore.load(cache_path, expected_sha256=saved_manifest.weights_sha256)
    assert loaded.keys() == ("gene_a", "gene_b")
    assert loaded.manifest.weights_sha256 == saved_manifest.weights_sha256
    assert loaded.manifest.backbone_model_id == "johahi/flashzoi-replicate-0"
    assert np.array_equal(loaded.get("gene_a"), store.get("gene_a"))
    assert np.array_equal(loaded.get("gene_b"), store.get("gene_b"))
    assert loaded.manifest.metadata["source"] == "unit_test"


def test_cached_embedding_store_sha256_tamper_rejection(tmp_path: Path) -> None:
    store = CachedEmbeddingStore(
        backbone_model_id="google/cellgemma-e4b",
        backbone_role="trans",
        embeddings={"Jurkat": np.array([0.1, 0.2, 0.3], dtype=np.float64)},
    )
    cache_path = tmp_path / "cellgemma_trans.npz"
    manifest = store.save(cache_path)

    # Wrong expected_sha256 must fail
    wrong_sha = ("0" if manifest.weights_sha256[0] != "0" else "1") + manifest.weights_sha256[1:]
    with pytest.raises(ValueError):
        CachedEmbeddingStore.load(cache_path, expected_sha256=wrong_sha)

    # Tampering raw .npz bytes must fail even without expected_sha256
    raw = bytearray(cache_path.read_bytes())
    raw[-1] ^= 0xFF
    cache_path.write_bytes(bytes(raw))
    with pytest.raises(ValueError):
        CachedEmbeddingStore.load(cache_path)


def test_cached_embedding_store_manifest_tamper_to_eval_only_rejected(tmp_path: Path) -> None:
    store = CachedEmbeddingStore(
        backbone_model_id="google/cellgemma-e4b",
        backbone_role="trans",
        embeddings={"Jurkat": np.array([1.0, 2.0, 3.0], dtype=np.float64)},
    )
    cache_path = tmp_path / "cellgemma_tamper_manifest.npz"
    store.save(cache_path)

    manifest_path = Path(f"{cache_path}.manifest.json")
    assert manifest_path.exists()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    payload["backbone_model_id"] = "google/alphagenome"
    manifest_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        CachedEmbeddingStore.load(cache_path)


@pytest.mark.parametrize(
    "bad_array",
    [
        np.array([1.0, np.nan, 0.5], dtype=np.float64),
        np.array([1.0, np.inf, 0.5], dtype=np.float64),
        np.array([1.0, -np.inf, 0.5], dtype=np.float64),
    ],
)
def test_cached_embedding_store_rejects_nan_and_inf(bad_array: np.ndarray) -> None:
    with pytest.raises(ValueError):
        CachedEmbeddingStore(
            backbone_model_id="johahi/flashzoi-replicate-0",
            backbone_role="cis",
            embeddings={"bad": bad_array},
        )


def test_cached_embedding_store_rejects_empty_and_mismatched_dim() -> None:
    with pytest.raises(ValueError):
        CachedEmbeddingStore(
            backbone_model_id="johahi/flashzoi-replicate-0",
            backbone_role="cis",
            embeddings={},
        )
    with pytest.raises(ValueError):
        CachedEmbeddingStore(
            backbone_model_id="johahi/flashzoi-replicate-0",
            backbone_role="cis",
            embeddings={
                "k1": np.zeros((2, 4), dtype=np.float64),
                "k2": np.zeros((2, 6), dtype=np.float64),
            },
        )


@pytest.mark.parametrize(
    "forbidden_model_id",
    [
        "google/alphagenome",
        "AlphaGenome",
        "AlphaGenome Atlas",
        "alphagenome_atlas",
        "alphagenome-2",
        "google/alphafold3",
        "AlphaFold 3",
        "unknown/unregistered-model",
    ],
)
def test_cached_embedding_store_rejects_d037_d038_eval_only_models(forbidden_model_id: str) -> None:
    with pytest.raises(ValueError):
        CachedEmbeddingStore(
            backbone_model_id=forbidden_model_id,
            backbone_role="cis",
            embeddings={"k": np.zeros((4,), dtype=np.float64)},
        )


# ---------------------------------------------------------------------------
# 2. extract_gene_junction_windows
# ---------------------------------------------------------------------------


def _write_synthetic_gtf_and_fasta(tmp_path: Path, *, gzipped: bool) -> tuple[Path, Path, dict[str, str]]:
    # Contigs:
    # chr1 (120 bp): plus-strand gene ENSG00000001001 at 21..80 (1-based) with 2 exons
    # chr2 (120 bp): minus-strand gene ENSG00000001002 at 31..90 (1-based) with 2 exons
    # chr3 (50 bp):  short contig edge gene ENSG00000001003 at 1..30 (1-based) -> requires N-padding for window_bp=80
    # chr8/9/18:     D037 confirmation chromosomes
    chr1_seq = ("A" * 20) + "ATGGCCGGTTAACCGGAATT" + ("T" * 20) + "CCGGTTAACCGGTTAACCGG" + ("A" * 40)
    chr2_seq = ("C" * 30) + "AAACCCGGGTTTACGTAACG" + ("G" * 20) + "TTTAAACCCGGGCTAGCTAG" + ("T" * 30)
    chr3_seq = "ACGTACGTAC" * 5  # 50 bp
    chr8_seq = "GCTAGCTAGC" * 12
    chr9_seq = "TTGGCCAATT" * 12
    chr18_seq = "CCGGAATTCC" * 12

    contigs = {
        "chr1": chr1_seq,
        "chr2": chr2_seq,
        "chr3": chr3_seq,
        "chr8": chr8_seq,
        "chr9": chr9_seq,
        "chr18": chr18_seq,
    }

    fasta_lines: list[str] = []
    for chrom, seq in contigs.items():
        fasta_lines.append(f">{chrom} synthetic")
        fasta_lines.append(seq[:60])
        if len(seq) > 60:
            fasta_lines.append(seq[60:])
    fasta_text = "\n".join(fasta_lines) + "\n"

    m02_gene = M02_REPORTING_GENES[0]
    gtf_rows = [
        'chr1\tGENCODE\tgene\t21\t80\t.\t+\t.\tgene_id "ENSG00000001001.1"; gene_name "GENE1";',
        'chr1\tGENCODE\texon\t21\t40\t.\t+\t.\tgene_id "ENSG00000001001.1"; transcript_id "ENST00000001001.1"; gene_name "GENE1";',
        'chr1\tGENCODE\texon\t61\t80\t.\t+\t.\tgene_id "ENSG00000001001.1"; transcript_id "ENST00000001001.1"; gene_name "GENE1";',
        'chr1\tGENCODE\texon\t21\t50\t.\t+\t.\tgene_id "ENSG00000001001.1"; transcript_id "ENST00000001002.1"; gene_name "GENE1";',
        'chr1\tGENCODE\texon\t61\t80\t.\t+\t.\tgene_id "ENSG00000001001.1"; transcript_id "ENST00000001002.1"; gene_name "GENE1";',
        'chr2\tGENCODE\tgene\t31\t90\t.\t-\t.\tgene_id "ENSG00000001002.2"; gene_name "GENE2";',
        'chr2\tGENCODE\texon\t31\t50\t.\t-\t.\tgene_id "ENSG00000001002.2"; transcript_id "ENST00000002001.1"; gene_name "GENE2";',
        'chr2\tGENCODE\texon\t71\t90\t.\t-\t.\tgene_id "ENSG00000001002.2"; transcript_id "ENST00000002001.1"; gene_name "GENE2";',
        'chr3\tGENCODE\tgene\t1\t30\t.\t+\t.\tgene_id "ENSG00000001003"; gene_name "GENE3";',
        'chr3\tGENCODE\texon\t1\t10\t.\t+\t.\tgene_id "ENSG00000001003"; transcript_id "ENST00000003001"; gene_name "GENE3";',
        'chr3\tGENCODE\texon\t21\t30\t.\t+\t.\tgene_id "ENSG00000001003"; transcript_id "ENST00000003001"; gene_name "GENE3";',
        # D037 confirmation chromosomes (chr8, chr9, chr18) + M02 reporting gene on chr1
        'chr8\tGENCODE\tgene\t21\t80\t.\t+\t.\tgene_id "ENSG00000800008"; gene_name "STMN2_SIM";',
        'chr8\tGENCODE\texon\t21\t40\t.\t+\t.\tgene_id "ENSG00000800008"; transcript_id "ENST800008.1"; gene_name "STMN2_SIM";',
        'chr8\tGENCODE\texon\t61\t80\t.\t+\t.\tgene_id "ENSG00000800008"; transcript_id "ENST800008.1"; gene_name "STMN2_SIM";',
        'chr9\tGENCODE\tgene\t21\t80\t.\t+\t.\tgene_id "ENSG00000800009"; gene_name "CHR9_SIM";',
        'chr9\tGENCODE\texon\t21\t40\t.\t+\t.\tgene_id "ENSG00000800009"; transcript_id "ENST800009.1"; gene_name "CHR9_SIM";',
        'chr9\tGENCODE\texon\t61\t80\t.\t+\t.\tgene_id "ENSG00000800009"; transcript_id "ENST800009.1"; gene_name "CHR9_SIM";',
        'chr18\tGENCODE\tgene\t21\t80\t.\t+\t.\tgene_id "ENSG00000800018"; gene_name "CHR18_SIM";',
        'chr18\tGENCODE\texon\t21\t40\t.\t+\t.\tgene_id "ENSG00000800018"; transcript_id "ENST800018.1"; gene_name "CHR18_SIM";',
        'chr18\tGENCODE\texon\t61\t80\t.\t+\t.\tgene_id "ENSG00000800018"; transcript_id "ENST800018.1"; gene_name "CHR18_SIM";',
        f'chr1\tGENCODE\tgene\t21\t80\t.\t+\t.\tgene_id "{m02_gene}.3"; gene_name "M02_FORBIDDEN";',
        f'chr1\tGENCODE\texon\t21\t40\t.\t+\t.\tgene_id "{m02_gene}.3"; transcript_id "ENSTM02.1"; gene_name "M02_FORBIDDEN";',
        f'chr1\tGENCODE\texon\t61\t80\t.\t+\t.\tgene_id "{m02_gene}.3"; transcript_id "ENSTM02.1"; gene_name "M02_FORBIDDEN";',
    ]
    gtf_text = "\n".join(gtf_rows) + "\n"

    if gzipped:
        gtf_path = tmp_path / "annot.gtf.gz"
        fasta_path = tmp_path / "genome.fa.gz"
        with gzip.open(gtf_path, "wt", encoding="utf-8") as fh:
            fh.write(gtf_text)
        with gzip.open(fasta_path, "wt", encoding="utf-8") as fh:
            fh.write(fasta_text)
    else:
        gtf_path = tmp_path / "annot.gtf"
        fasta_path = tmp_path / "genome.fa"
        gtf_path.write_text(gtf_text, encoding="utf-8")
        fasta_path.write_text(fasta_text, encoding="utf-8")
    return gtf_path, fasta_path, contigs


def test_extract_gene_junction_windows_strands_padding_sha_gc_and_d037(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    gtf_plain, fa_plain, contigs = _write_synthetic_gtf_and_fasta(tmp_path, gzipped=False)
    gtf_gz, fa_gz, _ = _write_synthetic_gtf_and_fasta(tmp_path, gzipped=True)

    requested = [
        "ENSG00000001001",
        "ENSG00000001002",
        "ENSG00000001003",
        "ENSG00000800008",  # chr8 -> D037 excluded
        "ENSG00000800009",  # chr9 -> D037 excluded
        "ENSG00000800018",  # chr18 -> D037 excluded
        M02_REPORTING_GENES[0],  # M02 reporting gene -> D037 excluded
    ]
    windows = extract_gene_junction_windows(
        gtf_plain,
        fa_plain,
        requested,
        guard,
        window_bp=80,
    )
    windows_gz = extract_gene_junction_windows(
        gtf_gz,
        fa_gz,
        requested,
        guard,
        window_bp=80,
    )

    # D037 confirmation chromosomes (chr8/chr9/chr18) and M02 genes strictly excluded by default
    assert set(windows.keys()) == {"ENSG00000001001", "ENSG00000001002", "ENSG00000001003"}
    assert windows == windows_gz

    # 1. Plus-strand window
    w1: GeneSequenceWindow = windows["ENSG00000001001"]
    assert w1.locus.strand == "+"
    assert w1.locus.chrom == "chr1"
    assert 0 <= w1.locus.window_start <= w1.locus.tx_start < w1.locus.tx_end <= w1.locus.window_end
    assert len(w1.locus.exon_junction_coords) >= 1
    assert all(d < a for d, a in w1.locus.exon_junction_coords)
    assert len(w1.sequence) == 80
    # Center of [20, 80) is 50 -> [10, 90)
    expected_w1_seq = contigs["chr1"][w1.center_bp - 40 : w1.center_bp + 40].upper()
    assert w1.sequence == expected_w1_seq
    assert w1.sequence_sha256 == hashlib.sha256(w1.sequence.encode("utf-8")).hexdigest()
    expected_gc_1 = sum(1 for ch in w1.sequence if ch in {"G", "C"}) / len(w1.sequence)
    assert w1.gc_fraction == pytest.approx(expected_gc_1, abs=1e-12)

    # 2. Minus-strand window must be reverse-complemented into 5' -> 3' transcript orientation
    w2 = windows["ENSG00000001002"]
    assert w2.locus.strand == "-"
    assert w2.locus.chrom == "chr2"
    assert len(w2.sequence) == 80
    forward_slice_2 = contigs["chr2"][w2.center_bp - 40 : w2.center_bp + 40].upper()
    expected_w2_seq = _revcomp(forward_slice_2)
    assert w2.sequence == expected_w2_seq
    assert w2.sequence != forward_slice_2
    assert w2.sequence_sha256 == hashlib.sha256(w2.sequence.encode("utf-8")).hexdigest()
    expected_gc_2 = sum(1 for ch in w2.sequence if ch in {"G", "C"}) / len(w2.sequence)
    assert w2.gc_fraction == pytest.approx(expected_gc_2, abs=1e-12)

    # 3. Contig-edge window (chr3 is only 50 bp, window_bp=80 -> N-padded cleanly on edges)
    w3 = windows["ENSG00000001003"]
    assert w3.locus.chrom == "chr3"
    assert len(w3.sequence) == 80
    assert w3.sequence.startswith("N") or w3.sequence.endswith("N")
    assert contigs["chr3"][:25] in w3.sequence
    assert w3.sequence_sha256 == hashlib.sha256(w3.sequence.encode("utf-8")).hexdigest()
    assert 0.0 <= w3.gc_fraction <= 1.0

    # 4. max_genes cap and invalid window_bp rejection
    capped = extract_gene_junction_windows(gtf_plain, fa_plain, requested, guard, window_bp=80, max_genes=2)
    assert len(capped) == 2

    with pytest.raises(ValueError):
        extract_gene_junction_windows(gtf_plain, fa_plain, requested, guard, window_bp=81)
    with pytest.raises(ValueError):
        extract_gene_junction_windows(gtf_plain, fa_plain, requested, guard, window_bp=0)

    # 5. allow_d037_eval_only=True permits zero-shot eval extraction of chr8 locus
    eval_windows = extract_gene_junction_windows(
        gtf_plain,
        fa_plain,
        ["ENSG00000800008"],
        guard,
        window_bp=80,
        allow_d037_eval_only=True,
    )
    assert "ENSG00000800008" in eval_windows


# ---------------------------------------------------------------------------
# 3. build_perturbation_descriptors
# ---------------------------------------------------------------------------


def test_build_perturbation_descriptors_control_zero_z_trans_and_cached_store() -> None:
    ctrl_s = _make_sample(sample_id="s_ctrl", is_control=True, perturbation_id="CTRL")
    treat_s = _make_sample(sample_id="s_treat", is_control=False, perturbation_id="HNRNPLL_KD", moa_family="RBP_HNRNP")
    other_treat_s = _make_sample(sample_id="s_treat2", is_control=False, perturbation_id="PCBP2_KD", moa_family="RBP_PCBP")

    descs = build_perturbation_descriptors([ctrl_s, treat_s, other_treat_s], state_dim=6, pert_dim=6)
    assert set(descs.keys()) == {"s_ctrl", "s_treat", "s_treat2"}

    d_ctrl: PerturbationDescriptor = descs["s_ctrl"]
    d_treat: PerturbationDescriptor = descs["s_treat"]
    d_treat2: PerturbationDescriptor = descs["s_treat2"]

    assert d_ctrl.source_kind == "deterministic_context"
    assert d_ctrl.is_control is True
    assert d_ctrl.cell_state_vector.dtype == np.float64
    assert d_ctrl.pert_vector.dtype == np.float64
    assert d_ctrl.control_pert_vector.dtype == np.float64
    assert d_ctrl.cell_state_vector.shape == (6,)
    assert d_ctrl.pert_vector.shape == (6,)
    assert np.array_equal(d_ctrl.pert_vector, d_ctrl.control_pert_vector)

    # Treated samples share canonical control_pert_vector in same (cohort_id, cell_context) and have distinct pert_vector
    assert np.array_equal(d_treat.control_pert_vector, d_ctrl.control_pert_vector)
    assert np.array_equal(d_treat2.control_pert_vector, d_ctrl.control_pert_vector)
    assert not np.array_equal(d_treat.pert_vector, d_treat.control_pert_vector)
    assert not np.array_equal(d_treat.pert_vector, d_treat2.pert_vector)

    # Verify exact 0.0 z_trans through CellGemmaLoRABackbone even with non-zero LoRA weights
    backbone = CellGemmaLoRABackbone(
        TransBackboneConfig(
            model_id="google/cellgemma-e4b",
            mode="compact_proxy",
            state_dim=6,
            pert_dim=6,
            hidden_dim=10,
            z_trans_dim=6,
            n_layers=1,
            lora=LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=("q_proj", "v_proj")),
            seed=31,
            allow_training_on_eval_only_outputs=False,
        ),
        dtype=torch.float64,
    )
    gen = torch.Generator().manual_seed(77)
    with torch.no_grad():
        for p in backbone.trainable_parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.3)

    z_ctrl = backbone(
        torch.tensor(d_ctrl.cell_state_vector, dtype=torch.float64),
        torch.tensor(d_ctrl.pert_vector, dtype=torch.float64),
        control_pert_embedding=torch.tensor(d_ctrl.control_pert_vector, dtype=torch.float64),
    )
    assert torch.max(torch.abs(z_ctrl)).item() == 0.0

    z_treat = backbone(
        torch.tensor(d_treat.cell_state_vector, dtype=torch.float64),
        torch.tensor(d_treat.pert_vector, dtype=torch.float64),
        control_pert_embedding=torch.tensor(d_treat.control_pert_vector, dtype=torch.float64),
    )
    assert torch.all(torch.isfinite(z_treat))
    assert torch.max(torch.abs(z_treat)).item() > 0.0

    # Determinism across repeated calls and distinct control vectors across cell contexts
    descs_repeat = build_perturbation_descriptors([ctrl_s, treat_s, other_treat_s], state_dim=6, pert_dim=6)
    for sid in ("s_ctrl", "s_treat", "s_treat2"):
        assert np.array_equal(descs[sid].cell_state_vector, descs_repeat[sid].cell_state_vector)
        assert np.array_equal(descs[sid].pert_vector, descs_repeat[sid].pert_vector)
        assert np.array_equal(descs[sid].control_pert_vector, descs_repeat[sid].control_pert_vector)

    other_ctx_ctrl = _make_sample(sample_id="s_ctrl_hepg2", cell_context="HepG2", is_control=True, perturbation_id="CTRL")
    descs_multi_ctx = build_perturbation_descriptors([ctrl_s, other_ctx_ctrl], state_dim=6, pert_dim=6)
    assert np.array_equal(
        descs_multi_ctx["s_ctrl_hepg2"].pert_vector,
        descs_multi_ctx["s_ctrl_hepg2"].control_pert_vector,
    )
    assert not np.array_equal(
        descs_multi_ctx["s_ctrl"].cell_state_vector,
        descs_multi_ctx["s_ctrl_hepg2"].cell_state_vector,
    )

    # Cached CellGemma store integration
    cell_vec = np.array([0.5, -0.25, 0.75, 0.1, -0.4, 0.2], dtype=np.float64)
    ctrl_pert_vec = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float64)
    treat_pert_vec = np.array([-0.9, 0.8, -0.7, 0.6, -0.5, 0.4], dtype=np.float64)
    cell_store = CachedEmbeddingStore(
        backbone_model_id="google/cellgemma-e4b",
        backbone_role="trans",
        embeddings={
            "Jurkat": cell_vec,
            "longcell_jurkat::Jurkat": cell_vec,
            "s_ctrl": cell_vec,
            "s_treat": cell_vec,
        },
    )
    pert_store = CachedEmbeddingStore(
        backbone_model_id="google/cellgemma-e4b",
        backbone_role="trans",
        embeddings={
            "CTRL": ctrl_pert_vec,
            "HNRNPLL_KD": treat_pert_vec,
            "s_ctrl": ctrl_pert_vec,
            "s_treat": treat_pert_vec,
        },
    )
    cached_descs = build_perturbation_descriptors(
        [ctrl_s, treat_s],
        cell_embedding_store=cell_store,
        pert_embedding_store=pert_store,
        state_dim=6,
        pert_dim=6,
    )
    assert cached_descs["s_ctrl"].source_kind == "cached_cellgemma"
    assert cached_descs["s_treat"].source_kind == "cached_cellgemma"
    assert np.array_equal(cached_descs["s_ctrl"].pert_vector, cached_descs["s_ctrl"].control_pert_vector)
    assert np.allclose(cached_descs["s_ctrl"].cell_state_vector, cell_vec)
    assert np.allclose(cached_descs["s_treat"].pert_vector, treat_pert_vec)
    assert np.allclose(cached_descs["s_treat"].control_pert_vector, ctrl_pert_vec)


# ---------------------------------------------------------------------------
# 4. load_perturbation_matrix_samples, apply_cached_backbone_embeddings, merge_stage2_datasets
# ---------------------------------------------------------------------------


def test_load_perturbation_matrix_samples_canonical_longcell_and_guards(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    data_cfg = Stage2DataConfig(
        allowed_roles=frozenset({"train"}),
        mode="train",
        min_reads_per_gene=5,
        cis_in_dim=6,
        iso_in_dim=4,
        unk_in_dim=4,
    )

    # 1. Canonical read2iso TSV with clean + D037-forbidden genes
    canonical_tsv = tmp_path / "canonical.tsv"
    canonical_lines = [
        "sample_id\tperturbation_id\tgene_id\ttranscript_id\tcount\tcell_context\tmoa_family\tis_control",
        "s_ctrl_1\tCTRL\tENSG00000001001\tENST1_A\t20\tJurkat\tCTRL\ttrue",
        "s_ctrl_1\tCTRL\tENSG00000001001\tENST1_B\t10\tJurkat\tCTRL\ttrue",
        "s_treat_1\tHNRNPLL_KD\tENSG00000001001\tENST1_A\t8\tJurkat\tRBP_HNRNP\tfalse",
        "s_treat_1\tHNRNPLL_KD\tENSG00000001001\tENST1_B\t22\tJurkat\tRBP_HNRNP\tfalse",
        # D037 forbidden chr8 gene & M02 reporting gene must be filtered out
        "s_ctrl_1\tCTRL\tENSG00000800008\tENST8_A\t15\tJurkat\tCTRL\ttrue",
        "s_ctrl_1\tCTRL\tENSG00000800008\tENST8_B\t15\tJurkat\tCTRL\ttrue",
        f"s_treat_1\tHNRNPLL_KD\t{M02_REPORTING_GENES[0]}\tENSTM_A\t12\tJurkat\tRBP_HNRNP\tfalse",
        f"s_treat_1\tHNRNPLL_KD\t{M02_REPORTING_GENES[0]}\tENSTM_B\t18\tJurkat\tRBP_HNRNP\tfalse",
    ]
    canonical_tsv.write_text("\n".join(canonical_lines) + "\n", encoding="utf-8")

    ds_canon = load_perturbation_matrix_samples(
        canonical_tsv,
        cohort_id="longcell_jurkat",
        cell_context="Jurkat",
        platform="ONT_CDNA",
        batch_id="batch_canon",
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        data_config=data_cfg,
    )
    assert ds_canon.gene_ids() == frozenset({"ENSG00000001001"})
    assert guard.audit_gene_ids_clean(list(ds_canon.gene_ids())) == ()
    assert len(ds_canon) == 2
    assert len(ds_canon.contrast_pairs) == 1
    pair = ds_canon.contrast_pairs[0]
    assert pair.control.is_control is True
    assert pair.treated.is_control is False
    assert pair.gene_id == "ENSG00000001001"
    assert pair.control.likelihoods.n_reads == 30
    assert pair.treated.likelihoods.n_reads == 30

    # 2. Longcell-style TSV auto-detection
    longcell_tsv = tmp_path / "longcell.tsv"
    longcell_lines = [
        "gene\tisoform\tperturbation\tcount",
        "ENSG00000001002\tENST2_A\tNontarget\t18",
        "ENSG00000001002\tENST2_B\tNontarget\t12",
        "ENSG00000001002\tENST2_A\tHNRNPLL\t6",
        "ENSG00000001002\tENST2_B\tHNRNPLL\t24",
        "ENSG00000800009\tENST9_A\tNontarget\t10",
        "ENSG00000800009\tENST9_B\tNontarget\t10",
    ]
    longcell_tsv.write_text("\n".join(longcell_lines) + "\n", encoding="utf-8")

    ds_lc = load_perturbation_matrix_samples(
        longcell_tsv,
        cohort_id="longcell_jurkat",
        cell_context="Jurkat",
        platform="ONT_CDNA",
        batch_id="batch_lc",
        split_guard=guard,
        allowed_roles=frozenset({"train"}),
        mode="train",
        control_perturbation_ids=frozenset({"Nontarget"}),
        moa_by_perturbation={"HNRNPLL": "RBP_HNRNP"},
        data_config=data_cfg,
    )
    assert ds_lc.gene_ids() == frozenset({"ENSG00000001002"})
    assert guard.audit_gene_ids_clean(list(ds_lc.gene_ids())) == ()
    assert len(ds_lc.contrast_pairs) == 1
    assert ds_lc.contrast_pairs[0].treated.moa_family == "RBP_HNRNP"

    # 3. Split guard rejection of confirmation_locked / test in train mode
    with pytest.raises(ValueError):
        load_perturbation_matrix_samples(
            canonical_tsv,
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            platform="ONT_CDNA",
            batch_id="b0",
            split_guard=guard,
            allowed_roles=frozenset({"confirmation_locked"}),
            mode="train",
        )
    with pytest.raises(ValueError):
        load_perturbation_matrix_samples(
            canonical_tsv,
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            platform="ONT_CDNA",
            batch_id="b0",
            split_guard=guard,
            allowed_roles=frozenset({"test"}),
            mode="train",
        )
    with pytest.raises(ValueError):
        load_perturbation_matrix_samples(
            canonical_tsv,
            cohort_id="longcell_jurkat",
            cell_context="Jurkat",
            platform="ONT_CDNA",
            batch_id="b0",
            split_guard=guard,
            allowed_roles=frozenset({"test"}),
            mode="val",
        )


def test_apply_cached_backbone_embeddings_and_merge_stage2_datasets(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    s_ctrl = _make_sample(sample_id="s_ctrl", gene_id="ENSG00000001001", is_control=True, m_sites=2, cis_in_dim=6)
    s_treat = _make_sample(sample_id="s_treat", gene_id="ENSG00000001001", is_control=False, m_sites=2, cis_in_dim=6)
    s_other = _make_sample(sample_id="s_other", gene_id="ENSG00000001002", is_control=True, m_sites=2, cis_in_dim=6)

    # Merging separate control & treated datasets rebuilds within-platform contrasts
    ds_part1 = Stage2Dataset([s_ctrl])
    ds_part2 = Stage2Dataset([s_treat, s_other])
    merged = merge_stage2_datasets([ds_part1, ds_part2], split_guard=guard)
    assert len(merged) == 3
    assert len(merged.contrast_pairs) == 1
    assert merged.contrast_pairs[0].gene_id == "ENSG00000001001"

    # Empty merge or D037-dirty merge must raise ValueError
    with pytest.raises(ValueError):
        merge_stage2_datasets([], split_guard=guard)
    dirty_sample = _make_sample(sample_id="s_bad", gene_id="ENSG00000800008", is_control=False)
    with pytest.raises(ValueError):
        merge_stage2_datasets([Stage2Dataset([dirty_sample])], split_guard=guard)

    # Apply verified Flashzoi cis embeddings
    c0_g1 = np.full((2, 6), 1.25, dtype=np.float64)
    c1_g1 = np.full((2, 6), -0.75, dtype=np.float64)
    cis_store_partial = CachedEmbeddingStore(
        backbone_model_id="johahi/flashzoi-replicate-0",
        backbone_role="cis",
        embeddings={
            "ENSG00000001001::choice0": c0_g1,
            "ENSG00000001001::choice1": c1_g1,
        },
    )

    # strict=True rejects missing gene ENSG00000001002
    with pytest.raises(ValueError):
        apply_cached_backbone_embeddings(merged, cis_store_partial, split_guard=guard, strict=True)

    # strict=False updates matching gene and preserves unmatched gene
    updated_partial = apply_cached_backbone_embeddings(merged, cis_store_partial, split_guard=guard, strict=False)
    for rec in updated_partial.samples:
        if rec.gene_id == "ENSG00000001001":
            assert np.allclose(rec.site_choice0_features, c0_g1)
            assert np.allclose(rec.site_choice1_features, c1_g1)
    assert len(updated_partial.contrast_pairs) == 1
    assert np.allclose(updated_partial.contrast_pairs[0].treated.site_choice0_features, c0_g1)

    # Base Ensembl ID lookup without version suffix (e.g. ENSG00000001001.2 -> ENSG00000001001::choice0)
    s_versioned = _make_sample(sample_id="s_ver", gene_id="ENSG00000001001.2", is_control=True, m_sites=2, cis_in_dim=6)
    updated_ver = apply_cached_backbone_embeddings(Stage2Dataset([s_versioned]), cis_store_partial, split_guard=guard, strict=True)
    assert np.allclose(updated_ver.samples[0].site_choice0_features, c0_g1)
    assert np.allclose(updated_ver.samples[0].site_choice1_features, c1_g1)

    # Shape mismatch must raise ValueError
    bad_shape_store = CachedEmbeddingStore(
        backbone_model_id="johahi/flashzoi-replicate-0",
        backbone_role="cis",
        embeddings={
            "ENSG00000001001::choice0": np.zeros((3, 6), dtype=np.float64),
            "ENSG00000001001::choice1": np.zeros((3, 6), dtype=np.float64),
        },
    )
    with pytest.raises(ValueError):
        apply_cached_backbone_embeddings(Stage2Dataset([s_ctrl]), bad_shape_store, split_guard=guard, strict=True)

    # Dirty dataset rejected by apply_cached_backbone_embeddings
    with pytest.raises(ValueError):
        apply_cached_backbone_embeddings(
            Stage2Dataset([dirty_sample]),
            cis_store_partial,
            split_guard=guard,
            strict=False,
        )


# ---------------------------------------------------------------------------
# 5. Stage2Trainer & select_best_val_checkpoint
# ---------------------------------------------------------------------------


def test_stage2_trainer_multi_epoch_frozen_base_nuisance_checkpoint_and_swap(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    train_ds, val_ds = _make_identifiable_train_val_datasets()
    train_descs = build_perturbation_descriptors(train_ds.samples, state_dim=6, pert_dim=6)
    val_descs = build_perturbation_descriptors(val_ds.samples, state_dim=6, pert_dim=6)

    model_cfg = _make_compact_model_config(seed=41)
    model = IsoGemmaCisTrans(model_cfg, dtype=torch.float64)

    frozen_before = {name: p.detach().clone() for name, p in model.named_parameters() if not p.requires_grad}
    trainable_before = {name: p.detach().clone() for name, p in model.named_parameters() if p.requires_grad}
    assert len(frozen_before) > 0
    assert len(trainable_before) > 0

    ckpt_dir = tmp_path / "ckpt_full"
    train_cfg = Stage2TrainConfig(
        epochs=6,
        batch_size=4,
        grad_accum_steps=1,
        learning_rate=4e-2,
        weight_decay=0.0,
        warmup_steps=1,
        max_grad_norm=5.0,
        loss_config=LayerBLossConfig(contrast_weight=0.25, nuisance_l2_weight=1e-2, normalize_by_reads=True),
        device="cpu",
        dtype="float64",
        seed=7,
        eval_every_epochs=1,
        early_stop_patience=6,
        include_nuisance_in_train=True,
        zero_delta_j=False,
        checkpoint_dir=str(ckpt_dir),
        verify_swap_after_train=True,
        swap_tol=1e-12,
    )
    trainer = Stage2Trainer(model, train_cfg, split_guard=guard)

    init_eval: EpochMetrics = trainer.evaluate_split(train_ds, train_descs, epoch=0, include_nuisance=False)
    assert init_eval.all_finite is True

    report: Stage2TrainRunReport = trainer.fit(
        train_ds,
        val_ds,
        train_descriptors=train_descs,
        val_descriptors=val_descs,
        run_id="m14_unit_full",
    )

    assert report.run_id == "m14_unit_full"
    assert report.train_sample_count == len(train_ds)
    assert report.val_sample_count == len(val_ds)
    assert report.trainable_param_count > 0
    assert report.frozen_param_count > 0
    assert len(report.history) >= 2
    assert all(m.all_finite for m in report.history)

    # Multi-epoch training strictly decreases loss on synthetic identifiable data
    assert report.best_val_total_loss < init_eval.val_total_loss
    assert report.history[-1].train_total_loss < report.history[0].train_total_loss

    # Frozen base weights MUST stay bit-identical while trainable LoRA/FiLM params update
    for name, p in model.named_parameters():
        if not p.requires_grad:
            assert torch.equal(p.detach(), frozen_before[name]), f"Frozen weight mutated: {name}"
    any_updated = any(not torch.equal(p.detach(), trainable_before[name]) for name, p in model.named_parameters() if p.requires_grad)
    assert any_updated is True

    # Val evaluation enforces include_nuisance=False regardless of nuisance head weights
    eval_before_nuis = trainer.evaluate_split(val_ds, val_descs, epoch=1)
    with torch.no_grad():
        for p in model.nuisance_head.parameters():
            p.fill_(1.25)
    eval_after_nuis = trainer.evaluate_split(val_ds, val_descs, epoch=1)
    eval_with_nuis = trainer.evaluate_split(val_ds, val_descs, epoch=1, include_nuisance=True)
    assert eval_after_nuis.val_read_nll == pytest.approx(eval_before_nuis.val_read_nll, abs=1e-12)
    assert eval_after_nuis.val_mean_jsd == pytest.approx(eval_before_nuis.val_mean_jsd, abs=1e-12)
    assert abs(eval_with_nuis.val_read_nll - eval_after_nuis.val_read_nll) > 1e-6

    # Atomic weights_only=True checkpoint saved & reloads with verified SHA-256
    assert report.checkpoint_path is not None
    assert report.checkpoint_sha256 is not None
    assert len(report.checkpoint_sha256) == 64
    reloaded, ckpt_manifest = load_stage2_checkpoint(
        report.checkpoint_path,
        expected_sha256=report.checkpoint_sha256,
        map_location="cpu",
    )
    assert ckpt_manifest.state_sha256 == report.checkpoint_sha256
    wrong_ckpt_sha = ("0" if report.checkpoint_sha256[0] != "0" else "1") + report.checkpoint_sha256[1:]
    with pytest.raises(ValueError):
        load_stage2_checkpoint(report.checkpoint_path, expected_sha256=wrong_ckpt_sha, map_location="cpu")

    # Reloaded checkpoint matches best-val biological predictions identically
    sample_check = val_ds.samples[1]
    desc_check = val_descs[sample_check.sample_id]
    with torch.no_grad():
        p_orig = model.forward_gene(
            sample_check,
            torch.tensor(desc_check.cell_state_vector, dtype=torch.float64),
            torch.tensor(desc_check.pert_vector, dtype=torch.float64),
            control_pert_embedding=torch.tensor(desc_check.control_pert_vector, dtype=torch.float64),
            include_nuisance=False,
        )
        p_reload = reloaded.forward_gene(
            sample_check,
            torch.tensor(desc_check.cell_state_vector, dtype=torch.float64),
            torch.tensor(desc_check.pert_vector, dtype=torch.float64),
            control_pert_embedding=torch.tensor(desc_check.control_pert_vector, dtype=torch.float64),
            include_nuisance=False,
        )
    assert torch.allclose(p_orig.pi_biological, p_reload.pi_biological, atol=1e-12)

    # Post-training CPU float64 swap equivariance < 1e-12 passes on report and reloaded checkpoint
    assert report.swap_report is not None
    assert report.swap_report.passed is True
    assert report.swap_report.max_overall_err < 1e-12

    reloaded_swap = audit_swap_equivariance(
        reloaded,
        sample_check,
        torch.tensor(desc_check.cell_state_vector, dtype=torch.float64),
        torch.tensor(desc_check.pert_vector, dtype=torch.float64),
        tol=1e-12,
    )
    assert reloaded_swap.passed is True
    assert reloaded_swap.max_overall_err < 1e-12


def test_stage2_trainer_zero_delta_j_and_guard_rejections(tmp_path: Path) -> None:
    guard = _build_split_guard(tmp_path)
    train_ds, val_ds = _make_identifiable_train_val_datasets()
    train_descs = build_perturbation_descriptors(train_ds.samples, state_dim=6, pert_dim=6)
    val_descs = build_perturbation_descriptors(val_ds.samples, state_dim=6, pert_dim=6)

    model = IsoGemmaCisTrans(_make_compact_model_config(seed=53), dtype=torch.float64)
    cfg_j0 = Stage2TrainConfig(
        epochs=3,
        batch_size=3,
        grad_accum_steps=2,
        learning_rate=2e-2,
        weight_decay=0.0,
        warmup_steps=1,
        max_grad_norm=2.0,
        device="cpu",
        dtype="float64",
        seed=13,
        zero_delta_j=True,
        checkpoint_dir=str(tmp_path / "ckpt_j0"),
        verify_swap_after_train=True,
        swap_tol=1e-12,
    )
    trainer = Stage2Trainer(model, cfg_j0, split_guard=guard)
    report = trainer.fit(
        train_ds,
        val_ds,
        train_descriptors=train_descs,
        val_descriptors=val_descs,
        run_id="m14_unit_j0",
    )
    assert all(m.all_finite for m in report.history)
    assert report.swap_report is not None and report.swap_report.passed is True

    # Invalid Stage2TrainConfig parameters rejected
    with pytest.raises(ValueError):
        Stage2TrainConfig(epochs=0)
    with pytest.raises(ValueError):
        Stage2TrainConfig(learning_rate=0.0)
    with pytest.raises(ValueError):
        Stage2TrainConfig(swap_tol=0.0)

    # Empty or D037-dirty datasets rejected
    with pytest.raises(ValueError):
        trainer.fit(
            Stage2Dataset([]),
            val_ds,
            train_descriptors=train_descs,
            val_descriptors=val_descs,
        )
    dirty_sample = _make_sample(sample_id="s_dirty", gene_id="ENSG00000800008", is_control=False)
    dirty_descs = build_perturbation_descriptors([dirty_sample], state_dim=6, pert_dim=6)
    with pytest.raises(ValueError):
        trainer.fit(
            Stage2Dataset([dirty_sample]),
            val_ds,
            train_descriptors=dirty_descs,
            val_descriptors=val_descs,
        )


def test_select_best_val_checkpoint_filtering_and_deterministic_ranking() -> None:
    train_cfg = Stage2TrainConfig(epochs=2, device="cpu", dtype="float64")
    model_cfg = _make_compact_model_config(seed=9)

    swap_ok = SwapEquivarianceReport(
        passed=True,
        max_h_tilde_err=1e-15,
        max_j_err=1e-15,
        max_unk_err=0.0,
        max_pi_err=1e-15,
        max_overall_err=1e-15,
        tolerance=1e-12,
        n_sites_tested=2,
        n_pairs_tested=1,
    )
    swap_fail = replace(swap_ok, passed=False, max_overall_err=1e-4)

    def _cand(
        cid: str,
        *,
        total: float,
        nll: float,
        jsd: float,
        swap: SwapEquivarianceReport = swap_ok,
    ) -> ValCandidateResult:
        return ValCandidateResult(
            candidate_id=cid,
            config=train_cfg,
            model_config=model_cfg,
            best_epoch=2,
            best_val_total_loss=total,
            best_val_read_nll=nll,
            best_val_mean_jsd=jsd,
            checkpoint_path=f"/tmp/{cid}.pt",
            checkpoint_sha256="a" * 64,
            swap_report=swap,
        )

    # Empty or zero-eligible lists rejected
    with pytest.raises(ValueError):
        select_best_val_checkpoint([])
    with pytest.raises(ValueError):
        select_best_val_checkpoint(
            [
                _cand("bad_swap", total=0.1, nll=0.1, jsd=0.01, swap=swap_fail),
                _cand("nan_loss", total=float("nan"), nll=0.1, jsd=0.01, swap=swap_ok),
                _cand("inf_jsd", total=0.1, nll=0.1, jsd=float("inf"), swap=swap_ok),
            ]
        )

    # Disqualified lower-loss candidates are ignored; tie-breakers work strictly in order
    candidates = [
        _cand("disqualified_swap", total=0.01, nll=0.01, jsd=0.001, swap=swap_fail),
        _cand("disqualified_nan", total=float("nan"), nll=0.01, jsd=0.001, swap=swap_ok),
        _cand("cand_z", total=0.50, nll=0.40, jsd=0.10),
        _cand("cand_b", total=0.50, nll=0.35, jsd=0.10),
        _cand("cand_a", total=0.50, nll=0.35, jsd=0.08),
        _cand("cand_a0", total=0.50, nll=0.35, jsd=0.08),
    ]
    winner = select_best_val_checkpoint(candidates)
    assert winner.candidate_id == "cand_a"
