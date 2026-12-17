"""Blind contract, D037/D038 hygiene, and data-loader tests for `read2iso.stage2` (`M13-T5`)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import sparse

import read2iso.stage2 as stage2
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
from read2iso.stage1r.capture_v2 import (
    HierarchicalCaptureCalibrator,
    HierarchicalCaptureConfig,
    TranscriptNuisanceFeatures,
    fit_hierarchical_calibrators,
)
from read2iso.stage1r.ingest import save_compact_likelihoods_npz
from read2iso.stage1r.store import build_isoperturbbench_v1_store
from read2iso.stage1r.tokenizer_v2 import (
    DesignIdentifiabilityReport,
    compute_design_identifiability,
)
from read2iso.stage2.data import (
    GeneLayerBSample,
    IdentifiabilityWeightConfig,
    Stage2DataConfig,
    Stage2Dataset,
    build_within_platform_contrasts,
    collate_layer_b_batch,
    compute_kappa_weight,
    load_stage2_split_dataset,
)
from read2iso.stage2.guards import (
    APPROVED_OPEN_WEIGHT_LICENSES,
    DEFAULT_APPROVED_BACKBONES,
    EVAL_ONLY_MODEL_PATTERNS,
    STAGE2_SCHEMA_VERSION,
    ModelLicenseSpec,
    OpenWeightLicenseRegistry,
    Stage2SplitGuard,
    assert_trainable_backbone_allowed,
    verify_hf_checkpoint_metadata,
)

EXPECTED_STAGE2_EXPORTS = frozenset(
    {
        "APPROVED_OPEN_WEIGHT_LICENSES",
        "DEFAULT_APPROVED_BACKBONES",
        "EVAL_ONLY_MODEL_PATTERNS",
        "STAGE2_CHECKPOINT_SCHEMA_VERSION",
        "STAGE2_SCHEMA_VERSION",
        "SWAP_EQUIVARIANCE_TOL",
        "BackboneRole",
        "CellGemmaLoRABackbone",
        "CheckpointMetadataReport",
        "CisTrunkConfig",
        "CisTrunkMode",
        "CisTrunkOutput",
        "FiLMCisJunctionTrunk",
        "FiLMModulation",
        "GeneLayerBSample",
        "GradCheckReport",
        "IdentifiabilityWeightConfig",
        "IsoGemmaCisTrans",
        "IsoGemmaCisTransConfig",
        "IsoGemmaPrediction",
        "LayerBBatch",
        "LayerBIdentifiabilityLoss",
        "LayerBLossBreakdown",
        "LayerBLossConfig",
        "LoRAConfig",
        "LoRALinear",
        "ModelLicenseSpec",
        "OpenWeightLicenseRegistry",
        "PlatformNuisanceConfig",
        "PlatformNuisanceHead",
        "SplitGuardMode",
        "Stage2CheckpointManifest",
        "Stage2DataConfig",
        "Stage2Dataset",
        "Stage2SplitGuard",
        "SwapEquivarianceReport",
        "TransBackboneConfig",
        "TransBackboneMode",
        "WithinPlatformContrastPair",
        "assert_trainable_backbone_allowed",
        "audit_finite_diff_gradients",
        "audit_swap_equivariance",
        "build_within_platform_contrasts",
        "collate_layer_b_batch",
        "compute_kappa_weight",
        "load_stage2_checkpoint",
        "load_stage2_split_dataset",
        "save_stage2_checkpoint",
        "verify_hf_checkpoint_metadata",
    }
)

M02_REPORTING_GENES = tuple(f"ENSG00000900{i:03d}" for i in range(20))


def _make_likelihoods(
    dense: np.ndarray,
    *,
    gene_id: str = "ENSG00000000001",
    sample_id: str = "s0",
) -> ReadLikelihoods:
    csr = sparse.csr_matrix(np.asarray(dense, dtype=np.float64))
    return ReadLikelihoods(gene_id=gene_id, sample_id=sample_id, time=0.0, replicate=0, a=csr)


def _make_identifiability_report(
    *,
    gene_id: str = "ENSG00000000001",
    n_reads: int = 20,
    n_isoforms: int = 3,
    numerical_rank: int = 3,
    nullspace_dim: int = 0,
    kappa_design: float = 2.5,
    status: str = "IDENTIFIABLE",
) -> DesignIdentifiabilityReport:
    return DesignIdentifiabilityReport(
        gene_id=gene_id,
        n_reads=n_reads,
        n_isoforms=n_isoforms,
        numerical_rank=numerical_rank,
        nullspace_dim=nullspace_dim,
        kappa_design=kappa_design,
        singular_values=np.array([1.0, 0.7, 0.4][:n_isoforms], dtype=np.float64),
        collinear_pairs=(),
        zero_support_isoforms=(),
        status=status,  # type: ignore[arg-type]
    )


def _make_synthetic_gene_sample(
    *,
    sample_id: str,
    cohort_id: str = "cohort_a",
    cell_context: str = "HepG2",
    perturbation_id: str = "PERT_1",
    moa_family: str = "SF3B",
    platform: str = "ONT_CDNA",
    batch_id: str = "batch_0",
    is_control: bool = False,
    gene_id: str = "ENSG00000000001",
    transcript_ids: tuple[str, ...] = ("ENST00000000001.1", "ENST00000000002.1"),
    has_unk: bool = False,
    identifiability_weight: float = 1.0,
    cis_in_dim: int = 8,
    iso_in_dim: int = 6,
    unk_in_dim: int = 4,
) -> GeneLayerBSample:
    k_total = len(transcript_ids)
    k_known = k_total - 1 if has_unk else k_total
    dense = np.array(
        [
            [0.85, 0.15] if k_total == 2 else [0.8, 0.15, 0.05],
            [0.20, 0.80] if k_total == 2 else [0.1, 0.8, 0.1],
            [0.60, 0.40] if k_total == 2 else [0.2, 0.2, 0.6],
            [0.35, 0.65] if k_total == 2 else [0.5, 0.3, 0.2],
        ],
        dtype=np.float64,
    )
    lik = _make_likelihoods(dense, gene_id=gene_id, sample_id=sample_id)
    report = compute_design_identifiability(lik, gene_id=gene_id)
    anchor = np.linspace(-0.2, 0.2, k_total, dtype=np.float64)
    anchor = anchor - anchor.mean()
    m_sites = 2
    b_tilde = np.where(
        (np.arange(k_known)[:, None] + np.arange(m_sites)[None, :]) % 2 == 0,
        -0.5,
        0.5,
    ).astype(np.float64)
    iso_feat = np.arange(k_known * iso_in_dim, dtype=np.float64).reshape(k_known, iso_in_dim)
    if k_known > 1:
        iso_feat = iso_feat - iso_feat.mean(axis=0, keepdims=True)
    return GeneLayerBSample(
        sample_id=sample_id,
        cohort_id=cohort_id,
        cell_context=cell_context,
        perturbation_id=perturbation_id,
        moa_family=moa_family,
        platform=platform,  # type: ignore[arg-type]
        batch_id=batch_id,
        is_control=is_control,
        gene_id=gene_id,
        transcript_ids=transcript_ids,
        has_unk=has_unk,
        likelihoods=lik,
        identifiability=report,
        identifiability_weight=identifiability_weight,
        anchor_logits=anchor,
        b_tilde=b_tilde,
        active_pairs=((0, 1),),
        site_choice0_features=np.ones((m_sites, cis_in_dim), dtype=np.float64) * 0.25,
        site_choice1_features=np.ones((m_sites, cis_in_dim), dtype=np.float64) * -0.25,
        pair_distances=np.array([250.0], dtype=np.float64),
        isoform_features=iso_feat,
        unk_features=np.zeros((unk_in_dim,), dtype=np.float64),
        is_mode_b_expanded=False,
    )


def _build_synthetic_manifest(tmp_path: Path) -> tuple[Path, IsoPerturbManifest, dict[str, str]]:
    datasets = (
        DatasetRecord(
            cohort_id="nanonasc_seq",
            title="NanoNASC-seq",
            citation_id="nanonasc2024",
            access_status="PUBLIC_VERIFIED",
            accessions=(
                "PRJNA1103155",
                "GSE269100",
                "GSE268768",
                "10.5281/zenodo.12797949",
            ),
            repository="GEO/Zenodo",
            platforms=("ONT_CDNA", "PACBIO_KINNEX"),
            modalities=("long_read_rna",),
            organism="Homo sapiens",
            n_samples=6,
            n_perturbations=3,
            license_note="CC-BY-4.0",
            provenance_url="https://doi.org/10.5281/zenodo.12797949",
        ),
        DatasetRecord(
            cohort_id="crispore_seq",
            title="CRISPore-seq",
            citation_id="crispore2025",
            access_status="PUBLIC_VERIFIED",
            accessions=("PRJNA000001",),
            repository="SRA",
            platforms=("ONT_CDNA",),
            modalities=("long_read_rna",),
            organism="Homo sapiens",
            n_samples=2,
            n_perturbations=1,
            license_note="CC-BY-4.0",
            provenance_url="https://example.org/crispore",
        ),
    )

    samples = (
        PerturbationSample(
            sample_id="s_train_ctrl",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="CTRL",
            moa_family="CTRL",
            platform="ONT_CDNA",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=True,
        ),
        PerturbationSample(
            sample_id="s_train_treat_1",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="PERT_ALPHA",
            moa_family="MOA_ALPHA",
            platform="ONT_CDNA",
            chromosomes=("chr1", "chr2"),
            gene_ids=("ENSG00000001001", "ENSG00000001002"),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_train_treat_2",
            cohort_id="crispore_seq",
            cell_context="MDA-MB-231",
            perturbation_id="PERT_BETA",
            moa_family="MOA_BETA",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_candidate_1",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="PERT_GAMMA",
            moa_family="MOA_GAMMA",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_candidate_2",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="PERT_DELTA",
            moa_family="MOA_DELTA",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_val_candidate_3",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="PERT_EPSILON",
            moa_family="MOA_EPSILON",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_test_heldout",
            cohort_id="nanonasc_seq",
            cell_context="K562_heldout",
            perturbation_id="TARDBP_KD",
            moa_family="RBP_TDP43",
            platform="ONT_CDNA",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000001001",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8_chr9",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="PERT_LOCKED_89",
            moa_family="MOA_LOCKED_89",
            platform="ONT_CDNA",
            chromosomes=("chr8", "chr9", "chr18"),
            gene_ids=("ENSG00000800890",),
            is_control=False,
        ),
        PerturbationSample(
            sample_id="s_locked_chr8",
            cohort_id="nanonasc_seq",
            cell_context="HepG2",
            perturbation_id="PERT_LOCKED",
            moa_family="MOA_LOCKED",
            platform="ONT_CDNA",
            chromosomes=("chr1", "chr8"),
            gene_ids=("ENSG00000800001", "ENSG00000800999"),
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
        seed=42,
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
    manifest_path = tmp_path / "manifest.json"
    save_manifest(manifest_path, manifest)

    gene_chromosomes = {
        "ENSG00000001001": "chr1",
        "ENSG00000001002": "chr2",
        "ENSG00000001003": "chr3",
        "ENSG00000800008": "chr8",
        "ENSG00000800009": "chr9",
        "ENSG00000800018": "chr18",
        "ENSG00000800001": "chr8",
    }
    return manifest_path, manifest, gene_chromosomes


def _write_likelihoods_npz(
    path: Path,
    entries: list[dict[str, Any]],
    *,
    default_sample_id: str = "s_train_ctrl",
) -> None:
    """Write a synthetic compact `likelihoods_npz` shard via `save_compact_likelihoods_npz`."""
    records: list[ReadLikelihoods] = []
    gene_to_transcripts: dict[str, tuple[str, ...]] = {}
    for entry in entries:
        gid = str(entry["gene_id"])
        sid = str(entry.get("sample_id", default_sample_id))
        records.append(_make_likelihoods(entry["matrix"], gene_id=gid, sample_id=sid))
        gene_to_transcripts[gid] = tuple(str(t) for t in entry["transcript_ids"])
    save_compact_likelihoods_npz(
        path,
        records,
        gene_to_transcripts=gene_to_transcripts,
    )


# ---------------------------------------------------------------------------
# Public re-export surface
# ---------------------------------------------------------------------------


def test_stage2_public_reexports_match_stub() -> None:
    assert isinstance(STAGE2_SCHEMA_VERSION, str) and STAGE2_SCHEMA_VERSION
    assert {"apache-2.0", "mit"}.issubset(APPROVED_OPEN_WEIGHT_LICENSES)
    assert len(EVAL_ONLY_MODEL_PATTERNS) >= 4
    assert len(DEFAULT_APPROVED_BACKBONES) >= 2
    assert set(stage2.__all__) == EXPECTED_STAGE2_EXPORTS
    for name in EXPECTED_STAGE2_EXPORTS:
        assert hasattr(stage2, name), f"Missing export {name} in read2iso.stage2"
        assert getattr(stage2, name) is not None


# ---------------------------------------------------------------------------
# M13-C1: OpenWeightLicenseRegistry & verify_hf_checkpoint_metadata
# ---------------------------------------------------------------------------


def test_license_registry_admits_cellgemma_and_flashzoi() -> None:
    registry = OpenWeightLicenseRegistry()
    spec_trans = registry.assert_trainable("google/cellgemma-e4b")
    spec_cis = registry.assert_trainable("johahi/flashzoi-replicate-0")

    assert spec_trans.license_id.lower() == "apache-2.0"
    assert spec_trans.gated is False
    assert spec_trans.eval_only is False
    assert spec_trans.role == "trans"

    assert spec_cis.license_id.lower() == "mit"
    assert spec_cis.gated is False
    assert spec_cis.eval_only is False
    assert spec_cis.role == "cis"

    assert assert_trainable_backbone_allowed("google/cellgemma-e4b") == spec_trans
    assert assert_trainable_backbone_allowed("johahi/flashzoi-replicate-0") == spec_cis

    specs = registry.list_specs()
    assert [s.model_id for s in specs] == sorted(s.model_id for s in specs)


@pytest.mark.parametrize(
    "forbidden_model_id",
    [
        "AlphaGenome",
        "alphagenome",
        "google-deepmind/alpha-genome",
        "alpha_genome",
        "AlphaGenome Atlas",
        "alphagenome-atlas",
        "ALPHAGENOME_ATLAS",
        "AlphaGenome 2",
        "alphagenome-2",
        "alphagenome2",
        "AlphaFold 3",
        "alphafold3",
        "alpha_fold_3",
        "google-deepmind/alphafold-3",
    ],
)
def test_license_registry_blocks_eval_only_models_and_variants(forbidden_model_id: str) -> None:
    registry = OpenWeightLicenseRegistry()
    assert registry.is_eval_only(forbidden_model_id) is True

    with pytest.raises(ValueError):
        registry.assert_trainable(forbidden_model_id)

    with pytest.raises(ValueError):
        assert_trainable_backbone_allowed(forbidden_model_id)

    # Cannot smuggle an eval-only model in via register(..., eval_only=False)
    with pytest.raises(ValueError):
        registry.register(
            ModelLicenseSpec(
                model_id=forbidden_model_id,
                role="cis",
                license_id="apache-2.0",
                gated=False,
                eval_only=False,
                source_url="https://example.org/smuggle",
            )
        )


def test_license_registry_rejects_override_unapproved_gated_and_unregistered() -> None:
    registry = OpenWeightLicenseRegistry()

    # allow_training_on_eval_only_outputs=True is unconditionally rejected even for approved models
    with pytest.raises(ValueError):
        registry.assert_trainable(
            "google/cellgemma-e4b",
            allow_training_on_eval_only_outputs=True,
        )
    with pytest.raises(ValueError):
        assert_trainable_backbone_allowed(
            "johahi/flashzoi-replicate-0",
            allow_training_on_eval_only_outputs=True,
        )

    # Unregistered model rejected
    with pytest.raises(ValueError):
        registry.assert_trainable("org/unregistered-model")

    # Gated model rejected
    registry.register(
        ModelLicenseSpec(
            model_id="org/gated-apache",
            role="trans",
            license_id="apache-2.0",
            gated=True,
            eval_only=False,
            source_url="https://huggingface.co/org/gated-apache",
        )
    )
    with pytest.raises(ValueError):
        registry.assert_trainable("org/gated-apache")

    # Private checkpoint rejected
    def fetch_private(url: str) -> dict[str, Any]:
        if url.endswith("config.json"):
            return {"architectures": ["CustomModel"]}
        return {
            "id": "org/private-model",
            "gated": False,
            "private": True,
            "cardData": {"license": "apache-2.0"},
            "siblings": [{"rfilename": "model.safetensors", "size": 2048}],
        }

    priv_report = verify_hf_checkpoint_metadata(
        "org/private-model",
        fetch_json_fn=fetch_private,
    )
    assert priv_report.private is True
    assert priv_report.allowed_for_training is False

    # Unapproved license rejected
    registry.register(
        ModelLicenseSpec(
            model_id="org/noncommercial-model",
            role="cis",
            license_id="cc-by-nc-4.0",
            gated=False,
            eval_only=False,
            source_url="https://huggingface.co/org/noncommercial-model",
        )
    )
    with pytest.raises(ValueError):
        registry.assert_trainable("org/noncommercial-model")

    # Custom approved ungated open-weight model admitted
    custom = ModelLicenseSpec(
        model_id="org/custom-open-mit",
        role="joint",
        license_id="MIT",
        gated=False,
        eval_only=False,
        source_url="https://huggingface.co/org/custom-open-mit",
    )
    registry.register(custom)
    assert registry.assert_trainable("org/custom-open-mit") == custom

    # Invalid ModelLicenseSpec fields rejected
    for bad_spec_kwargs in [
        {
            "model_id": "",
            "role": "trans",
            "license_id": "apache-2.0",
            "gated": False,
            "eval_only": False,
            "source_url": "https://example.org",
        },
        {
            "model_id": "org/valid",
            "role": "trans",
            "license_id": "",
            "gated": False,
            "eval_only": False,
            "source_url": "https://example.org",
        },
        {
            "model_id": "org/valid",
            "role": "trans",
            "license_id": "apache-2.0",
            "gated": False,
            "eval_only": False,
            "source_url": "",
        },
        {
            "model_id": "org/valid",
            "role": "invalid_role",
            "license_id": "apache-2.0",
            "gated": False,
            "eval_only": False,
            "source_url": "https://example.org",
        },
    ]:
        with pytest.raises(ValueError):
            registry.register(ModelLicenseSpec(**bad_spec_kwargs))  # type: ignore[arg-type]

    # Conflicting duplicate registration rejected
    with pytest.raises(ValueError):
        registry.register(
            ModelLicenseSpec(
                model_id="org/custom-open-mit",
                role="joint",
                license_id="apache-2.0",
                gated=False,
                eval_only=False,
                source_url="https://huggingface.co/org/custom-open-mit",
            )
        )


def test_verify_hf_checkpoint_metadata_offline_injection() -> None:
    def fetch_approved(url: str) -> dict[str, Any]:
        if url.endswith("config.json"):
            return {
                "architectures": ["Gemma4ForCausalLM"],
                "transformers_version": "4.51.0",
            }
        return {
            "id": "google/cellgemma-e4b",
            "gated": False,
            "private": False,
            "cardData": {"license": "apache-2.0"},
            "safetensors": {"total": 4_000_000_000},
            "siblings": [
                {"rfilename": "model-00001-of-00002.safetensors", "size": 2_000_000_000},
                {"rfilename": "model-00002-of-00002.safetensors", "size": 2_000_000_000},
            ],
        }

    ok_report = verify_hf_checkpoint_metadata(
        "google/cellgemma-e4b",
        fetch_json_fn=fetch_approved,
    )
    assert ok_report.allowed_for_training is True
    assert ok_report.accessible is True
    assert ok_report.gated is False
    assert ok_report.private is False
    assert ok_report.eval_only_blocked is False
    assert ok_report.http_status == 200
    assert ok_report.license_id is not None and ok_report.license_id.lower() == "apache-2.0"
    assert ok_report.safetensors_bytes > 0
    assert "Gemma4ForCausalLM" in ok_report.architectures
    assert ok_report.transformers_version == "4.51.0"

    # Gated checkpoint rejected
    def fetch_gated(url: str) -> dict[str, Any]:
        if url.endswith("config.json"):
            return {"architectures": ["LlamaForCausalLM"]}
        return {
            "id": "org/gated-model",
            "gated": "manual",
            "private": False,
            "cardData": {"license": "apache-2.0"},
            "siblings": [{"rfilename": "model.safetensors", "size": 1024}],
        }

    gated_report = verify_hf_checkpoint_metadata("org/gated-model", fetch_json_fn=fetch_gated)
    assert gated_report.gated is True
    assert gated_report.allowed_for_training is False

    # Private checkpoint rejected
    def fetch_private(url: str) -> dict[str, Any]:
        if url.endswith("config.json"):
            return {"architectures": ["CustomModel"]}
        return {
            "id": "org/private-model",
            "gated": False,
            "private": True,
            "cardData": {"license": "apache-2.0"},
            "siblings": [{"rfilename": "model.safetensors", "size": 2048}],
        }

    priv_report = verify_hf_checkpoint_metadata(
        "org/private-model",
        fetch_json_fn=fetch_private,
    )
    assert priv_report.private is True
    assert priv_report.allowed_for_training is False

    # Unapproved license rejected
    def fetch_unapproved_license(url: str) -> dict[str, Any]:
        if url.endswith("config.json"):
            return {"architectures": ["CustomModel"]}
        return {
            "id": "org/nc-model",
            "gated": False,
            "private": False,
            "cardData": {"license": "cc-by-nc-4.0"},
            "siblings": [{"rfilename": "model.safetensors", "size": 2048}],
        }

    nc_report = verify_hf_checkpoint_metadata(
        "org/nc-model",
        fetch_json_fn=fetch_unapproved_license,
    )
    assert nc_report.allowed_for_training is False

    # Eval-only model unconditionally blocked even if metadata claims apache-2.0
    eval_only_report = verify_hf_checkpoint_metadata(
        "google-deepmind/alphagenome-atlas",
        fetch_json_fn=fetch_approved,
    )
    assert eval_only_report.eval_only_blocked is True
    assert eval_only_report.allowed_for_training is False


# ---------------------------------------------------------------------------
# M13-C1: Stage2SplitGuard
# ---------------------------------------------------------------------------


def test_stage2_split_guard_manifest_verification_and_role_isolation(tmp_path: Path) -> None:
    manifest_path, manifest, gene_chroms = _build_synthetic_manifest(tmp_path)

    guard = Stage2SplitGuard.from_manifest(
        manifest_path,
        gene_chromosomes=gene_chroms,
        expected_manifest_sha256=manifest.manifest_sha256,
    )

    # Wrong expected SHA-256 rejected
    with pytest.raises(ValueError):
        Stage2SplitGuard.from_manifest(
            manifest_path,
            gene_chromosomes=gene_chroms,
            expected_manifest_sha256="0" * 64,
        )

    # Tampered manifest rejected
    tampered_path = tmp_path / "tampered_manifest.json"
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw["policy"]["allow_training_on_eval_only_outputs"] = True
    tampered_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError):
        Stage2SplitGuard.from_manifest(tampered_path, gene_chromosomes=gene_chroms)

    # Role isolation
    guard.assert_roles_allowed(frozenset({"train"}), mode="train")
    guard.assert_roles_allowed(frozenset({"val"}), mode="val")
    guard.assert_roles_allowed(frozenset({"test"}), mode="eval_test")

    for bad_roles, mode in [
        (frozenset(), "train"),
        (frozenset({"unknown"}), "train"),  # type: ignore[arg-type]
        (frozenset({"confirmation_locked"}), "train"),
        (frozenset({"confirmation_locked"}), "val"),
        (frozenset({"confirmation_locked"}), "eval_test"),
        (frozenset({"test"}), "train"),
        (frozenset({"test"}), "val"),
        (frozenset({"train", "test"}), "eval_test"),
    ]:
        with pytest.raises(ValueError):
            guard.assert_roles_allowed(bad_roles, mode=mode)  # type: ignore[arg-type]


def test_stage2_split_guard_d037_gene_filtering_exact_versioned_and_multichrom(
    tmp_path: Path,
) -> None:
    manifest_path, manifest, gene_chroms = _build_synthetic_manifest(tmp_path)
    guard = Stage2SplitGuard.from_manifest(
        manifest_path,
        gene_chromosomes=gene_chroms,
        expected_manifest_sha256=manifest.manifest_sha256,
    )

    # Multi-chromosome confirmation_locked sample (chr8/chr9/chr18) locked even with gene_chromosomes=None
    guard_no_chrom_map = Stage2SplitGuard.from_manifest(
        manifest_path,
        gene_chromosomes=None,
        expected_manifest_sha256=manifest.manifest_sha256,
    )
    assert guard_no_chrom_map.is_gene_forbidden("ENSG00000800890") is True
    assert guard_no_chrom_map.is_gene_forbidden("ENSG00000800890.5") is True
    assert guard_no_chrom_map.is_gene_forbidden(M02_REPORTING_GENES[0]) is True
    assert guard_no_chrom_map.is_gene_forbidden(f"{M02_REPORTING_GENES[0]}.9") is True

    # chr8, chr9, chr18 exact + versioned + multi-chromosome confirmation_locked sample
    for locked_gene in [
        "ENSG00000800008",
        "ENSG00000800008.12",
        "ENSG00000800009",
        "ENSG00000800009.4",
        "ENSG00000800018",
        "ENSG00000800018.9",
        "ENSG00000800001",
        "ENSG00000800001.3",
        "ENSG00000800890",
        "ENSG00000800890.5",
    ]:
        assert guard.is_gene_forbidden(locked_gene) is True

    # All 20 M02 reporting genes exact + versioned
    for m02_gene in M02_REPORTING_GENES:
        assert guard.is_gene_forbidden(m02_gene) is True
        assert guard.is_gene_forbidden(f"{m02_gene}.17") is True

    # Clean genes allowed
    for clean_gene in ["ENSG00000001001", "ENSG00000001001.5", "ENSG00000001002"]:
        assert guard.is_gene_forbidden(clean_gene) is False

    mixed = [
        "ENSG00000001002.1",
        "ENSG00000800008.3",
        M02_REPORTING_GENES[0],
        f"{M02_REPORTING_GENES[19]}.11",
        "ENSG00000800890.1",
        "ENSG00000001001",
    ]
    filtered = guard.filter_gene_ids(mixed)
    assert filtered == ("ENSG00000001002.1", "ENSG00000001001")
    assert guard.audit_gene_ids_clean(filtered) == ()
    dirty = guard.audit_gene_ids_clean(mixed)
    assert len(dirty) == 4
    assert list(dirty) == sorted(dirty)


# ---------------------------------------------------------------------------
# M13-C2: compute_kappa_weight
# ---------------------------------------------------------------------------


def test_compute_kappa_weight_boundaries_and_monotonicity() -> None:
    cfg = IdentifiabilityWeightConfig(
        kappa_good=10.0,
        kappa_bad=1000.0,
        unidentifiable_weight=0.0,
        decay_power=1.0,
    )

    # Full-rank <= kappa_good -> exact 1.0
    assert compute_kappa_weight(_make_identifiability_report(kappa_design=1.0), cfg) == 1.0
    assert compute_kappa_weight(_make_identifiability_report(kappa_design=10.0), cfg) == 1.0

    # UNIDENTIFIABLE, nullspace_dim > 0, NaN/Inf, >= kappa_bad -> exact unidentifiable_weight
    for bad_report in [
        _make_identifiability_report(status="UNIDENTIFIABLE", kappa_design=2.0),
        _make_identifiability_report(nullspace_dim=1, numerical_rank=2, kappa_design=2.0),
        _make_identifiability_report(kappa_design=float("nan")),
        _make_identifiability_report(kappa_design=float("inf")),
        _make_identifiability_report(kappa_design=float("-inf")),
        _make_identifiability_report(kappa_design=1000.0),
        _make_identifiability_report(kappa_design=5000.0),
    ]:
        assert compute_kappa_weight(bad_report, cfg) == 0.0

    # Nonzero unidentifiable_weight respected
    cfg_floor = IdentifiabilityWeightConfig(
        kappa_good=10.0,
        kappa_bad=1000.0,
        unidentifiable_weight=0.1,
        decay_power=2.0,
    )
    assert (
        compute_kappa_weight(_make_identifiability_report(status="UNIDENTIFIABLE"), cfg_floor)
        == 0.1
    )

    # Strictly monotone decay on (kappa_good, kappa_bad) matching exact analytical formula
    kappas = [12.0, 25.0, 100.0, 250.0, 500.0, 900.0]
    weights = [
        compute_kappa_weight(
            _make_identifiability_report(
                kappa_design=k,
                status="CONDITIONALLY_IDENTIFIABLE",
            ),
            cfg_floor,
        )
        for k in kappas
    ]
    for w_prev, w_next in zip(weights[:-1], weights[1:], strict=True):
        assert w_prev > w_next

    for k, w in zip(kappas, weights, strict=True):
        t = (math.log(k) - math.log(10.0)) / (math.log(1000.0) - math.log(10.0))
        expected = 0.1 + 0.9 * ((1.0 - t) ** 2.0)
        assert math.isclose(w, expected, rel_tol=1e-12, abs_tol=1e-12)

    # Invalid configs fail fast
    with pytest.raises(ValueError):
        IdentifiabilityWeightConfig(kappa_good=0.5, kappa_bad=100.0)
    with pytest.raises(ValueError):
        IdentifiabilityWeightConfig(kappa_good=100.0, kappa_bad=100.0)
    with pytest.raises(ValueError):
        IdentifiabilityWeightConfig(unidentifiable_weight=-0.1)
    with pytest.raises(ValueError):
        IdentifiabilityWeightConfig(unidentifiable_weight=1.0)
    with pytest.raises(ValueError):
        IdentifiabilityWeightConfig(decay_power=0.0)


# ---------------------------------------------------------------------------
# M13-C2: build_within_platform_contrasts, collate_layer_b_batch, Stage2Dataset
# ---------------------------------------------------------------------------


def test_within_platform_contrasts_and_collation() -> None:
    ctrl_a = _make_synthetic_gene_sample(
        sample_id="ctrl_1",
        cohort_id="c1",
        cell_context="HepG2",
        perturbation_id="CTRL",
        platform="ONT_CDNA",
        batch_id="b1",
        is_control=True,
        gene_id="G1",
    )
    treat_a = _make_synthetic_gene_sample(
        sample_id="treat_1",
        cohort_id="c1",
        cell_context="HepG2",
        perturbation_id="P1",
        platform="ONT_CDNA",
        batch_id="b1",
        is_control=False,
        gene_id="G1",
    )
    # Different platform -> MUST NOT pair with ctrl_a
    treat_other_plat = _make_synthetic_gene_sample(
        sample_id="treat_pb",
        cohort_id="c1",
        cell_context="HepG2",
        perturbation_id="P1",
        platform="PACBIO_KINNEX",
        batch_id="b2",
        is_control=False,
        gene_id="G1",
    )
    # Different cell context -> MUST NOT pair with ctrl_a
    treat_other_cell = _make_synthetic_gene_sample(
        sample_id="treat_k562",
        cohort_id="c1",
        cell_context="K562",
        perturbation_id="P1",
        platform="ONT_CDNA",
        batch_id="b1",
        is_control=False,
        gene_id="G1",
    )
    # Different transcript_ids -> MUST NOT pair with ctrl_a
    treat_diff_tx = _make_synthetic_gene_sample(
        sample_id="treat_tx",
        cohort_id="c1",
        cell_context="HepG2",
        perturbation_id="P2",
        platform="ONT_CDNA",
        batch_id="b1",
        is_control=False,
        gene_id="G1",
        transcript_ids=("ENST00000000001.1", "ENST00000000099.1"),
    )

    samples = [treat_other_plat, treat_a, treat_other_cell, ctrl_a, treat_diff_tx]
    pairs_1 = build_within_platform_contrasts(samples)
    pairs_2 = build_within_platform_contrasts(list(reversed(samples)))

    assert len(pairs_1) == 1
    assert pairs_1 == pairs_2
    pair = pairs_1[0]
    assert pair.cohort_id == "c1"
    assert pair.cell_context == "HepG2"
    assert pair.platform == "ONT_CDNA"
    assert pair.gene_id == "G1"
    assert pair.treated.sample_id == "treat_1"
    assert pair.control.sample_id == "ctrl_1"
    assert pair.treated.is_control is False
    assert pair.control.is_control is True

    ds = Stage2Dataset(samples, contrast_pairs=pairs_1)
    assert len(ds) == 5
    assert ds[0] == treat_other_plat
    assert ds.gene_ids() == frozenset({"G1"})
    assert ds.platform_vocab() == ("ONT_CDNA", "PACBIO_KINNEX")
    assert ds.batch_vocab() == ("b1", "b2")

    batch = collate_layer_b_batch(
        [ctrl_a, treat_a, treat_other_plat],
        platform_to_index={"ONT_CDNA": 0, "PACBIO_KINNEX": 1},
        batch_to_index={"b1": 0, "b2": 1},
        contrast_pairs=pairs_1,
    )
    assert list(batch.platform_indices) == [0, 0, 1]
    assert list(batch.batch_indices) == [0, 0, 1]
    assert batch.identifiability_weights.shape == (3,)
    assert len(batch.contrast_pairs) == 1

    # Empty samples rejected
    with pytest.raises(ValueError):
        collate_layer_b_batch([])

    # Unknown platform / batch rejected when explicit vocab supplied
    with pytest.raises(ValueError):
        collate_layer_b_batch(
            [treat_other_plat],
            platform_to_index={"ONT_CDNA": 0},
        )
    with pytest.raises(ValueError):
        collate_layer_b_batch(
            [treat_other_plat],
            batch_to_index={"b1": 0},
        )


# ---------------------------------------------------------------------------
# M13-C1 & M13-C2: load_stage2_split_dataset end-to-end store + calibrator tests
# ---------------------------------------------------------------------------


def _fit_synthetic_calibrator() -> tuple[
    dict[str, HierarchicalCaptureCalibrator],
    dict[str, TranscriptNuisanceFeatures],
]:
    features = {
        "ENST00000001001.1": TranscriptNuisanceFeatures(
            transcript_id="ENST00000001001.1",
            gene_id="ENSG00000001001",
            length=600,
            gc=0.45,
            gc5=0.50,
            gc3=0.40,
            internal_polya_density=0.05,
            chromosome="chr1",
        ),
        "ENST00000001001.2": TranscriptNuisanceFeatures(
            transcript_id="ENST00000001001.2",
            gene_id="ENSG00000001001",
            length=4500,
            gc=0.58,
            gc5=0.55,
            gc3=0.61,
            internal_polya_density=0.20,
            chromosome="chr1",
        ),
        "ENST00000001002.1": TranscriptNuisanceFeatures(
            transcript_id="ENST00000001002.1",
            gene_id="ENSG00000001002",
            length=1200,
            gc=0.50,
            gc5=0.52,
            gc3=0.48,
            internal_polya_density=0.02,
            chromosome="chr2",
        ),
        "ENST00000001002.2": TranscriptNuisanceFeatures(
            transcript_id="ENST00000001002.2",
            gene_id="ENSG00000001002",
            length=3000,
            gc=0.52,
            gc5=0.50,
            gc3=0.54,
            internal_polya_density=0.10,
            chromosome="chr2",
        ),
        "ENST_UNSEEN_MODEB.1": TranscriptNuisanceFeatures(
            transcript_id="ENST_UNSEEN_MODEB.1",
            gene_id="ENSG00000001003",
            length=900,
            gc=0.48,
            gc5=0.50,
            gc3=0.46,
            internal_polya_density=0.04,
            chromosome="chr3",
        ),
        "ENST_UNSEEN_MODEB.2": TranscriptNuisanceFeatures(
            transcript_id="ENST_UNSEEN_MODEB.2",
            gene_id="ENSG00000001003",
            length=4200,
            gc=0.60,
            gc5=0.58,
            gc3=0.62,
            internal_polya_density=0.15,
            chromosome="chr3",
        ),
    }

    counts_by_context = {
        "ctx_train_1": {
            "ONT_CDNA": {
                "ENSG00000001001": {"ENST00000001001.1": 80.0, "ENST00000001001.2": 20.0},
                "ENSG00000001002": {"ENST00000001002.1": 60.0, "ENST00000001002.2": 40.0},
            },
            "PACBIO_KINNEX": {
                "ENSG00000001001": {"ENST00000001001.1": 40.0, "ENST00000001001.2": 60.0},
                "ENSG00000001002": {"ENST00000001002.1": 50.0, "ENST00000001002.2": 50.0},
            },
        },
        "ctx_train_2": {
            "ONT_CDNA": {
                "ENSG00000001001": {"ENST00000001001.1": 75.0, "ENST00000001001.2": 25.0},
                "ENSG00000001002": {"ENST00000001002.1": 55.0, "ENST00000001002.2": 45.0},
            },
            "PACBIO_KINNEX": {
                "ENSG00000001001": {"ENST00000001001.1": 45.0, "ENST00000001001.2": 55.0},
                "ENSG00000001002": {"ENST00000001002.1": 48.0, "ENST00000001002.2": 52.0},
            },
        },
    }
    calibrators = fit_hierarchical_calibrators(
        counts_by_context,  # type: ignore[arg-type]
        sample_split_roles={"ctx_train_1": "train", "ctx_train_2": "train"},
        features_by_transcript=features,
        forbidden_gene_ids=frozenset(M02_REPORTING_GENES) | frozenset({"ENSG00000800008"}),
        config=HierarchicalCaptureConfig(min_gene_reads=10.0),
    )
    return calibrators, features  # type: ignore[return-value]


def test_load_stage2_split_dataset_strips_d037_calibrates_and_pairs(tmp_path: Path) -> None:
    manifest_path, manifest, gene_chroms = _build_synthetic_manifest(tmp_path)
    role_by_sample = {a.sample_id: a.role for a in manifest.assignments}

    # Build NPZ shards containing clean, unidentifiable, unseen-transcript, and D037-forbidden genes
    src_dir = tmp_path / "raw_shards"
    src_dir.mkdir()

    well_conditioned = np.array(
        [
            [0.9, 0.1],
            [0.1, 0.9],
            [0.85, 0.15],
            [0.15, 0.85],
        ],
        dtype=np.float64,
    )
    collinear_unidentifiable = np.array(
        [
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
            [0.5, 0.5],
        ],
        dtype=np.float64,
    )

    ctrl_npz = src_dir / "s_train_ctrl.npz"
    _write_likelihoods_npz(
        ctrl_npz,
        [
            {
                "gene_id": "ENSG00000001001",
                "transcript_ids": ["ENST00000001001.1", "ENST00000001001.2"],
                "matrix": well_conditioned,
            },
            {
                "gene_id": "ENSG00000001002",
                "transcript_ids": ["ENST00000001002.1", "ENST00000001002.2"],
                "matrix": collinear_unidentifiable,
            },
            {
                "gene_id": "ENSG00000001003",
                "transcript_ids": ["ENST_UNSEEN_MODEB.1", "ENST_UNSEEN_MODEB.2"],
                "matrix": well_conditioned,
            },
            # D037-locked genes that MUST be stripped inside train shard:
            {
                "gene_id": "ENSG00000800008.7",
                "transcript_ids": ["ENST_CHR8.1", "ENST_CHR8.2"],
                "matrix": well_conditioned,
            },
            {
                "gene_id": f"{M02_REPORTING_GENES[3]}.4",
                "transcript_ids": ["ENST_M02.1", "ENST_M02.2"],
                "matrix": well_conditioned,
            },
            {
                "gene_id": "ENSG00000800890",
                "transcript_ids": ["ENST_MULTI.1", "ENST_MULTI.2"],
                "matrix": well_conditioned,
            },
        ],
    )

    # Ensure we know which non-control nanonasc_seq sample is assigned train
    assert role_by_sample["s_train_ctrl"] == "train"
    train_nonctrl = "s_train_treat_1"
    if role_by_sample[train_nonctrl] != "train":
        train_nonctrl = next(
            s.sample_id
            for s in manifest.samples
            if not s.is_control
            and role_by_sample[s.sample_id] == "train"
            and s.cohort_id == "nanonasc_seq"
        )

    treat_npz = src_dir / f"{train_nonctrl}.npz"
    _write_likelihoods_npz(
        treat_npz,
        [
            {
                "gene_id": "ENSG00000001001",
                "transcript_ids": ["ENST00000001001.1", "ENST00000001001.2"],
                "matrix": well_conditioned,
            },
            {
                "gene_id": "ENSG00000800018",
                "transcript_ids": ["ENST_CHR18.1", "ENST_CHR18.2"],
                "matrix": well_conditioned,
            },
        ],
        default_sample_id=train_nonctrl,
    )

    test_npz = src_dir / "s_test_heldout.npz"
    _write_likelihoods_npz(
        test_npz,
        [
            {
                "gene_id": "ENSG00000001001",
                "transcript_ids": ["ENST00000001001.1", "ENST00000001001.2"],
                "matrix": well_conditioned,
            }
        ],
        default_sample_id="s_test_heldout",
    )

    sample_artifacts = {
        "s_train_ctrl": [(ctrl_npz, "likelihoods_npz", 6, 24)],
        train_nonctrl: [(treat_npz, "likelihoods_npz", 2, 8)],
        "s_test_heldout": [(test_npz, "likelihoods_npz", 1, 4)],
    }

    store_root = tmp_path / "store"
    store_manifest_path = tmp_path / "store_manifest.json"
    build_isoperturbbench_v1_store(
        manifest=manifest,
        sample_artifacts=sample_artifacts,  # type: ignore[arg-type]
        store_root=store_root,
        manifest_output_path=store_manifest_path,
    )

    guard = Stage2SplitGuard.from_manifest(
        store_manifest_path,
        gene_chromosomes=gene_chroms,
        expected_manifest_sha256=manifest.manifest_sha256,
    )

    calibrators, features = _fit_synthetic_calibrator()

    ds_uncal = load_stage2_split_dataset(
        store_root,
        guard,
        config=Stage2DataConfig(
            allowed_roles=frozenset({"train"}),
            mode="train",
            apply_capture_calibration=False,
        ),
    )
    ds_cal = load_stage2_split_dataset(
        store_root,
        guard,
        calibrators=calibrators,  # type: ignore[arg-type]
        features_by_transcript=features,
        config=Stage2DataConfig(
            allowed_roles=frozenset({"train"}),
            mode="train",
            apply_capture_calibration=True,
            allow_level2_calibration=True,
        ),
    )
    ds_cal_l1 = load_stage2_split_dataset(
        store_root,
        guard,
        calibrators=calibrators,  # type: ignore[arg-type]
        features_by_transcript=features,
        config=Stage2DataConfig(
            allowed_roles=frozenset({"train"}),
            mode="train",
            apply_capture_calibration=True,
            allow_level2_calibration=False,
        ),
    )

    # Shard-level guard isolation
    train_shards = guard.allowed_shards(store_root, allowed_roles=frozenset({"train"}), mode="train")
    assert len(train_shards) == 2
    assert all(s.role == "train" for s in train_shards)
    with pytest.raises(ValueError):
        guard.allowed_shards(store_root, allowed_roles=frozenset({"test"}), mode="train")
    with pytest.raises(ValueError):
        guard.allowed_shards(
            store_root,
            allowed_roles=frozenset({"confirmation_locked"}),
            mode="val",
        )

    # Zero D037-locked genes survive inside train dataset
    loaded_genes = [s.gene_id for s in ds_cal.samples]
    assert guard.audit_gene_ids_clean(loaded_genes) == ()
    for forbidden_g in (
        "ENSG00000800008.7",
        f"{M02_REPORTING_GENES[3]}.4",
        "ENSG00000800890",
        "ENSG00000800018",
    ):
        assert forbidden_g not in ds_cal.gene_ids()
        assert forbidden_g not in ds_uncal.gene_ids()
    assert "ENSG00000001001" in ds_cal.gene_ids()
    assert "ENSG00000001002" in ds_cal.gene_ids()
    assert "ENSG00000001003" in ds_cal.gene_ids()
    assert len(ds_cal.contrast_pairs) >= 1

    # Check shape & centering invariants + identifiability weight on collinear gene
    for sample in ds_cal.samples:
        k_total = len(sample.transcript_ids)
        k_known = k_total - 1 if sample.has_unk else k_total
        assert sample.likelihoods.n_isoforms == k_total
        assert sample.anchor_logits.shape == (k_total,)
        assert np.all(np.isfinite(sample.anchor_logits))
        assert abs(float(sample.anchor_logits.mean())) < 1e-10
        assert sample.b_tilde.shape[0] == k_known
        if sample.b_tilde.size > 0:
            assert set(np.unique(sample.b_tilde)).issubset({-0.5, 0.5})
        m_sites = sample.b_tilde.shape[1]
        assert sample.site_choice0_features.shape[0] == m_sites
        assert sample.site_choice1_features.shape[0] == m_sites
        assert sample.pair_distances.shape == (len(sample.active_pairs),)
        if sample.pair_distances.size > 0:
            assert np.all(np.isfinite(sample.pair_distances))
            assert np.all(sample.pair_distances >= 0.0)
        for m, mp in sample.active_pairs:
            assert 0 <= m < mp < m_sites
        assert sample.isoform_features.shape[0] == k_known
        if k_known > 1:
            assert np.max(np.abs(sample.isoform_features.mean(axis=0))) < 1e-10
        assert 0.0 <= sample.identifiability_weight <= 1.0
        if sample.gene_id == "ENSG00000001002":
            assert sample.identifiability_weight == 0.0

    # Calibration changes ENSG00000001001 likelihood columns relative to uncalibrated
    uncal_g1 = next(
        s for s in ds_uncal.samples if s.sample_id == "s_train_ctrl" and s.gene_id == "ENSG00000001001"
    )
    cal_g1 = next(
        s for s in ds_cal.samples if s.sample_id == "s_train_ctrl" and s.gene_id == "ENSG00000001001"
    )
    assert not np.allclose(uncal_g1.likelihoods.a.toarray(), cal_g1.likelihoods.a.toarray())

    # Unseen / Mode B gene ENSG00000001003 falls back cleanly to Level-1 (L2 == L1)
    cal_g3_l2 = next(
        s for s in ds_cal.samples if s.sample_id == "s_train_ctrl" and s.gene_id == "ENSG00000001003"
    )
    cal_g3_l1 = next(
        s for s in ds_cal_l1.samples if s.sample_id == "s_train_ctrl" and s.gene_id == "ENSG00000001003"
    )
    assert np.allclose(
        cal_g3_l2.likelihoods.a.toarray(),
        cal_g3_l1.likelihoods.a.toarray(),
        atol=1e-12,
    )

    # Also verify val shard loading enforces D037 stripping in mode="val"
    val_candidates = [
        s.sample_id
        for s in manifest.samples
        if role_by_sample[s.sample_id] == "val" and s.cohort_id == "nanonasc_seq"
    ]
    if val_candidates:
        val_sid = val_candidates[0]
        val_npz = src_dir / f"{val_sid}.npz"
        _write_likelihoods_npz(
            val_npz,
            [
                {
                    "gene_id": "ENSG00000001001",
                    "transcript_ids": ["ENST00000001001.1", "ENST00000001001.2"],
                    "matrix": well_conditioned,
                },
                {
                    "gene_id": "ENSG00000800009.2",
                    "transcript_ids": ["ENST_CHR9.1", "ENST_CHR9.2"],
                    "matrix": well_conditioned,
                },
                {
                    "gene_id": M02_REPORTING_GENES[10],
                    "transcript_ids": ["ENST_M02V.1", "ENST_M02V.2"],
                    "matrix": well_conditioned,
                },
            ],
            default_sample_id=val_sid,
        )
        store_val = tmp_path / "store_val"
        manifest_val = tmp_path / "manifest_val.json"
        build_isoperturbbench_v1_store(
            manifest=manifest,
            sample_artifacts={val_sid: [(val_npz, "likelihoods_npz", 3, 12)]},
            store_root=store_val,
            manifest_output_path=manifest_val,
        )
        guard_val = Stage2SplitGuard.from_manifest(
            manifest_val,
            gene_chromosomes=gene_chroms,
            expected_manifest_sha256=manifest.manifest_sha256,
        )
        ds_val = load_stage2_split_dataset(
            store_val,
            guard_val,
            config=Stage2DataConfig(allowed_roles=frozenset({"val"}), mode="val"),
        )
        assert ds_val.gene_ids() == frozenset({"ENSG00000001001"})
        assert guard_val.audit_gene_ids_clean([s.gene_id for s in ds_val.samples]) == ()

    # Test / confirmation_locked roles rejected in train/val modes
    with pytest.raises(ValueError):
        load_stage2_split_dataset(
            store_root,
            guard,
            config=Stage2DataConfig(allowed_roles=frozenset({"test"}), mode="train"),
        )
    with pytest.raises(ValueError):
        load_stage2_split_dataset(
            store_root,
            guard,
            config=Stage2DataConfig(
                allowed_roles=frozenset({"confirmation_locked"}),
                mode="val",
            ),
        )


def test_load_stage2_split_dataset_rejects_cross_split_npz_and_missing_metadata(
    tmp_path: Path,
) -> None:
    manifest_path, manifest, gene_chroms = _build_synthetic_manifest(tmp_path)

    src_dir = tmp_path / "raw_cross"
    src_dir.mkdir()
    well_conditioned = np.array([[0.9, 0.1], [0.1, 0.9], [0.8, 0.2], [0.2, 0.8]], dtype=np.float64)

    # Multi-sample NPZ placed under a train shard that smuggles a `test` sample_id record
    cross_npz = src_dir / "cross_split.npz"
    _write_likelihoods_npz(
        cross_npz,
        [
            {
                "sample_id": "s_train_ctrl",
                "gene_id": "ENSG00000001001",
                "transcript_ids": ["ENST1", "ENST2"],
                "matrix": well_conditioned,
            },
            {
                "sample_id": "s_test_heldout",
                "gene_id": "ENSG00000001002",
                "transcript_ids": ["ENST3", "ENST4"],
                "matrix": well_conditioned,
            },
        ],
    )

    store_cross = tmp_path / "store_cross"
    manifest_cross = tmp_path / "manifest_cross.json"
    build_isoperturbbench_v1_store(
        manifest=manifest,
        sample_artifacts={"s_train_ctrl": [(cross_npz, "likelihoods_npz", 2, 8)]},
        store_root=store_cross,
        manifest_output_path=manifest_cross,
    )
    guard = Stage2SplitGuard.from_manifest(
        manifest_cross,
        gene_chromosomes=gene_chroms,
        expected_manifest_sha256=manifest.manifest_sha256,
    )
    with pytest.raises(ValueError) as exc_cross:
        load_stage2_split_dataset(
            store_cross,
            guard,
            config=Stage2DataConfig(allowed_roles=frozenset({"train"}), mode="train"),
        )
    assert "Unsupported likelihoods_npz schema" not in str(exc_cross.value)

    # Missing manifest sample metadata fails fast: shard in store_index.json whose sample_id
    # is absent from the manifest MUST raise ValueError rather than silently synthesizing metadata.
    store_missing = tmp_path / "store_missing"
    manifest_missing = tmp_path / "manifest_missing.json"
    clean_npz = src_dir / "clean_for_missing.npz"
    _write_likelihoods_npz(
        clean_npz,
        [
            {
                "sample_id": "s_train_ctrl",
                "gene_id": "ENSG00000001001",
                "transcript_ids": ["ENST1", "ENST2"],
                "matrix": well_conditioned,
            }
        ],
    )
    build_isoperturbbench_v1_store(
        manifest=manifest,
        sample_artifacts={"s_train_ctrl": [(clean_npz, "likelihoods_npz", 1, 4)]},
        store_root=store_missing,
        manifest_output_path=manifest_missing,
    )
    index_path = store_missing / "store_index.json"
    index_obj = json.loads(index_path.read_text(encoding="utf-8"))
    index_obj["shards"][0]["sample_id"] = "s_unknown_not_in_manifest"
    index_path.write_text(json.dumps(index_obj), encoding="utf-8")

    guard_missing = Stage2SplitGuard.from_manifest(
        manifest_missing,
        gene_chromosomes=gene_chroms,
        expected_manifest_sha256=manifest.manifest_sha256,
    )
    with pytest.raises(ValueError) as exc_missing:
        load_stage2_split_dataset(
            store_missing,
            guard_missing,
            config=Stage2DataConfig(allowed_roles=frozenset({"train"}), mode="train"),
        )
    assert "Unsupported likelihoods_npz schema" not in str(exc_missing.value)
