"""Blind contract and adversarial tests for `read2iso.stage1r.store` (M12-T3 / M12-C3).

Written strictly against `src/read2iso/stage1r/store.pyi`,
`src/read2iso/stage1r/bench.pyi`, and `docs/milestones/M12-stage1r-ingest.md`
with direct per-module imports and zero skips.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from read2iso.stage1r.bench import (
    FORBIDDEN_LEAK_COLUMNS,
    DatasetRecord,
    IsoPerturbManifest,
    PerturbationSample,
    SplitAssignment,
    SplitPolicy,
    SplitRole,
    build_split_assignments,
    compute_manifest_sha256,
)
from read2iso.stage1r.store import (
    STORE_SCHEMA_VERSION,
    StoreBuildResult,
    StoreIntegrityReport,
    StoreShardKind,
    StoreShardRecord,
    build_isoperturbbench_v1_store,
    compute_file_sha256,
    iter_split_shards,
    validate_store_manifest_updates,
    verify_isoperturbbench_v1_store,
)

NANONASC_REQUIRED_ACCESSIONS = (
    "PRJNA1103155",
    "GSE269100",
    "GSE268768",
    "10.5281/zenodo.12797949",
)


def _make_dataset(
    cohort_id: str,
    *,
    access_status: str = "PUBLIC_VERIFIED",
    accessions: tuple[str, ...] = ("GSE303762",),
    platforms: tuple[str, ...] = ("ONT_CDNA", "PACBIO_KINNEX"),
) -> DatasetRecord:
    return DatasetRecord(
        cohort_id=cohort_id,
        title=f"Verified cohort {cohort_id}",
        citation_id="Stage1R2026",
        access_status=access_status,  # type: ignore[arg-type]
        accessions=accessions,
        repository="GEO/ENA/Zenodo",
        platforms=platforms,
        modalities=("long_read_rna",),
        organism="Homo sapiens",
        n_samples=6,
        n_perturbations=4,
        license_note="CC-BY-4.0",
        provenance_url="https://example.org/stage1r",
    )


def _make_standard_policy(*, allow_eval_only: bool = False) -> SplitPolicy:
    return SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset({"ENSG00000130477", "ENSG00000105329"}),
        heldout_cell_contexts=frozenset({"HEPG2"}),
        heldout_perturbations=frozenset({"PERT_HELDOUT"}),
        heldout_moa_families=frozenset({"MOA_HELDOUT"}),
        val_fraction=0.30,
        seed=42,
        allow_training_on_eval_only_outputs=allow_eval_only,
    )


def _make_valid_m12_manifest(
    *,
    crispore_cell_context: str = "MDA-MB-231",
    nanonasc_status: str = "PUBLIC_VERIFIED",
    nanonasc_accessions: tuple[str, ...] = NANONASC_REQUIRED_ACCESSIONS,
    allow_eval_only: bool = False,
    extra_leak_column: str | None = None,
    override_assignments: tuple[SplitAssignment, ...] | None = None,
) -> IsoPerturbManifest:
    datasets = (
        _make_dataset("longbench", accessions=("GSE303762",)),
        _make_dataset("crispore_seq", accessions=("PRJNA1369506",), platforms=("ONT_CDNA",)),
        _make_dataset(
            "nanonasc_seq",
            access_status=nanonasc_status,
            accessions=nanonasc_accessions,
            platforms=("ONT_CDNA",),
        ),
    )

    meta_cols = ("batch_id", "read_depth") if extra_leak_column is None else ("batch_id", extra_leak_column)

    samples = [
        # Confirmation locked via chr8 & M02 reporting gene
        PerturbationSample(
            sample_id="s_conf_chr8",
            cohort_id="longbench",
            cell_context="H1975",
            perturbation_id="PERT_C1",
            moa_family="MOA_C1",
            platform="ONT_CDNA",
            chromosomes=("chr8",),
            gene_ids=("ENSG00000100001",),
            is_control=False,
            metadata_columns=meta_cols,
        ),
        PerturbationSample(
            sample_id="s_conf_m02",
            cohort_id="longbench",
            cell_context="H69",
            perturbation_id="PERT_C2",
            moa_family="MOA_C2",
            platform="PACBIO_KINNEX",
            chromosomes=("chr19",),
            gene_ids=("ENSG00000130477",),
            is_control=False,
            metadata_columns=meta_cols,
        ),
        # Held-out test via cell context
        PerturbationSample(
            sample_id="s_test_hepg2",
            cohort_id="longbench",
            cell_context="HEPG2",
            perturbation_id="PERT_T1",
            moa_family="MOA_T1",
            platform="PACBIO_KINNEX",
            chromosomes=("chr1",),
            gene_ids=("ENSG00000100002",),
            is_control=False,
            metadata_columns=meta_cols,
        ),
        # CRISPore-seq sample (must use MDA-MB-231)
        PerturbationSample(
            sample_id="s_crispore_1",
            cohort_id="crispore_seq",
            cell_context=crispore_cell_context,
            perturbation_id="PERT_CRISP_1",
            moa_family="SRSF_FAMILY",
            platform="ONT_CDNA",
            chromosomes=("chr2",),
            gene_ids=("ENSG00000100003",),
            is_control=False,
            metadata_columns=meta_cols,
        ),
    ]
    # Add 12 distinct train/val-eligible perturbation groups so both `train` and `val` are guaranteed populated
    for i in range(12):
        samples.append(
            PerturbationSample(
                sample_id=f"s_tv_{i:02d}",
                cohort_id="longbench",
                cell_context="H1975",
                perturbation_id=f"PERT_TV_{i:02d}",
                moa_family=f"MOA_TV_{i:02d}",
                platform="ONT_CDNA" if i % 2 == 0 else "PACBIO_KINNEX",
                chromosomes=("chr1",),
                gene_ids=(f"ENSG000002000{i:02d}",),
                is_control=False,
                metadata_columns=meta_cols,
            )
        )

    samples_tuple = tuple(samples)
    policy = _make_standard_policy(allow_eval_only=allow_eval_only)

    if override_assignments is not None:
        assignments = override_assignments
    else:
        # Build assignments with valid policy when testing invalid policy/metadata flags
        assign_policy = _make_standard_policy(allow_eval_only=False)
        clean_samples = tuple(
            dataclasses.replace(s, metadata_columns=("batch_id", "read_depth")) for s in samples_tuple
        )
        assignments = build_split_assignments(clean_samples, assign_policy)

    sdk_audit = {"stage1r": "m12_blind_test"}
    digest = compute_manifest_sha256("1.0.0", datasets, samples_tuple, policy, assignments, sdk_audit=sdk_audit)
    return IsoPerturbManifest(
        schema_version="1.0.0",
        created_utc="2026-04-01T00:00:00Z",
        datasets=datasets,
        samples=samples_tuple,
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
        sdk_audit=sdk_audit,
    )


def _create_sample_artifacts(
    manifest: IsoPerturbManifest,
    src_dir: Path,
) -> dict[str, tuple[tuple[Path, StoreShardKind, int, int], ...]]:
    """Create real artifact files on disk covering at least one sample per split role."""
    src_dir.mkdir(parents=True, exist_ok=True)
    role_by_sid = {a.sample_id: a.role for a in manifest.assignments}
    seen_roles: set[SplitRole] = set()
    selected: list[PerturbationSample] = []

    # Ensure every role gets at least one sample (and include crispore_seq)
    for sample in manifest.samples:
        role = role_by_sid[sample.sample_id]
        if role not in seen_roles or sample.cohort_id == "crispore_seq":
            selected.append(sample)
            seen_roles.add(role)
    assert seen_roles == {"train", "val", "test", "confirmation_locked"}

    artifacts: dict[str, tuple[tuple[Path, StoreShardKind, int, int], ...]] = {}
    for idx, sample in enumerate(selected):
        npz_file = src_dir / f"{sample.sample_id}_likelihoods.npz"
        npz_file.write_bytes(f"NPZ_SHARD_PAYLOAD_{sample.sample_id}_{idx}".encode())
        meta_file = src_dir / f"{sample.sample_id}_meta.json"
        meta_file.write_text(json.dumps({"sample_id": sample.sample_id, "cohort": sample.cohort_id}), encoding="utf-8")
        artifacts[sample.sample_id] = (
            (npz_file, "likelihoods_npz", 120 + idx, 5000 + 100 * idx),
            (meta_file, "metadata_json", 0, 0),
        )
    return artifacts


class TestComputeFileSha256:
    def test_exact_digest_for_empty_small_and_multichunk_files(self, tmp_path: Path) -> None:
        assert isinstance(STORE_SCHEMA_VERSION, str) and len(STORE_SCHEMA_VERSION) > 0

        for name, payload in (
            ("empty.bin", b""),
            ("small.txt", b"IsoPerturbBench v1 canonical payload\n"),
            ("large.bin", bytes(range(256)) * 2048),  # 512 KiB multi-chunk
        ):
            p = tmp_path / name
            p.write_bytes(payload)
            expected = hashlib.sha256(payload).hexdigest()
            actual = compute_file_sha256(p)
            assert actual == expected
            assert actual == actual.lower()
            assert len(actual) == 64

        with pytest.raises(FileNotFoundError):
            compute_file_sha256(tmp_path / "does_not_exist.bin")


class TestValidateStoreManifestUpdates:
    def test_accepts_clean_valid_m12_manifest(self) -> None:
        manifest = _make_valid_m12_manifest()
        violations = validate_store_manifest_updates(manifest)
        assert violations == ()

    def test_rejects_hek293t_and_non_mdamb231_in_crispore_seq(self) -> None:
        manifest_hek = _make_valid_m12_manifest(crispore_cell_context="HEK293T")
        violations_hek = validate_store_manifest_updates(manifest_hek)
        assert len(violations_hek) >= 1

        manifest_other = _make_valid_m12_manifest(crispore_cell_context="K562")
        violations_other = validate_store_manifest_updates(manifest_other)
        assert len(violations_other) >= 1

    @pytest.mark.parametrize("bad_status", ["EMBARGOED_OR_PENDING", "CONTROLLED_ACCESS"])
    def test_rejects_nanonasc_seq_when_not_public_verified(self, bad_status: str) -> None:
        manifest = _make_valid_m12_manifest(nanonasc_status=bad_status)
        violations = validate_store_manifest_updates(manifest)
        assert len(violations) >= 1

    @pytest.mark.parametrize("missing_accession", NANONASC_REQUIRED_ACCESSIONS)
    def test_rejects_nanonasc_seq_missing_each_required_accession(self, missing_accession: str) -> None:
        reduced = tuple(acc for acc in NANONASC_REQUIRED_ACCESSIONS if acc != missing_accession)
        manifest = _make_valid_m12_manifest(nanonasc_accessions=reduced)
        violations = validate_store_manifest_updates(manifest)
        assert len(violations) >= 1

    def test_rejects_allow_training_on_eval_only_outputs_and_leakage_violations(self) -> None:
        manifest_eval = _make_valid_m12_manifest(allow_eval_only=True)
        assert len(validate_store_manifest_updates(manifest_eval)) >= 1

        # Direct split leakage: assign chr8 confirmation sample to `train`
        valid = _make_valid_m12_manifest()
        leaked_assignments = tuple(
            SplitAssignment(sample_id=a.sample_id, role="train", reason="tampered")
            if a.sample_id == "s_conf_chr8"
            else a
            for a in valid.assignments
        )
        manifest_split_leak = _make_valid_m12_manifest(override_assignments=leaked_assignments)
        assert len(validate_store_manifest_updates(manifest_split_leak)) >= 1

        # Forbidden leak column in metadata_columns
        assert len(FORBIDDEN_LEAK_COLUMNS) > 0
        forbidden_col = sorted(FORBIDDEN_LEAK_COLUMNS)[0]
        manifest_forbidden = _make_valid_m12_manifest(extra_leak_column=forbidden_col)
        assert len(validate_store_manifest_updates(manifest_forbidden)) >= 1


class TestBuildAndVerifyIsoPerturbBenchV1Store:
    def test_build_layout_sha256_and_verify_clean_store(self, tmp_path: Path) -> None:
        manifest = _make_valid_m12_manifest()
        artifacts = _create_sample_artifacts(manifest, tmp_path / "src_artifacts")
        store_root = tmp_path / "isoperturbbench_v1"
        manifest_out = tmp_path / "reports" / "m12-isoperturbbench-v1-manifest.json"

        build_res = build_isoperturbbench_v1_store(
            manifest,
            artifacts,
            store_root,
            manifest_out,
            copy_files=True,
        )
        assert isinstance(build_res, StoreBuildResult)
        assert build_res.store_root.resolve() == store_root.resolve()
        assert build_res.manifest_path.resolve() == manifest_out.resolve()
        assert len(build_res.manifest_sha256) == 64
        assert len(build_res.store_index_sha256) == 64
        assert build_res.leakage_report.passed is True
        assert build_res.leakage_report.violations == ()
        assert (store_root / "store_index.json").is_file()
        assert manifest_out.is_file()

        # Verify split-isolated directory partitioning and exact SHA-256 of every shard
        expected_total_shards = sum(len(v) for v in artifacts.values())
        assert len(build_res.shards) == expected_total_shards
        roles_seen: set[str] = set()
        for shard in build_res.shards:
            assert isinstance(shard, StoreShardRecord)
            roles_seen.add(shard.role)
            expected_prefix = f"{shard.role}/{shard.cohort_id}/{shard.sample_id}/"
            assert shard.relative_path.startswith(expected_prefix)
            shard_file = store_root / shard.relative_path
            assert shard_file.is_file()
            assert compute_file_sha256(shard_file) == shard.sha256
            assert shard_file.stat().st_size == shard.size_bytes
        assert roles_seen == {"train", "val", "test", "confirmation_locked"}

        # Verify clean store passes integrity audit with and without expected_manifest_sha256
        report_no_pin = verify_isoperturbbench_v1_store(store_root, manifest_out)
        assert isinstance(report_no_pin, StoreIntegrityReport)
        assert report_no_pin.passed is True
        assert report_no_pin.manifest_valid is True
        assert report_no_pin.leakage_passed is True
        assert report_no_pin.shards_checked == expected_total_shards
        assert report_no_pin.missing_shards == ()
        assert report_no_pin.corrupted_shards == ()
        assert report_no_pin.role_directory_violations == ()
        assert report_no_pin.violations == ()

        report_pinned = verify_isoperturbbench_v1_store(
            store_root,
            manifest_out,
            expected_manifest_sha256=build_res.manifest_sha256,
        )
        assert report_pinned.passed is True

        # Wrong expected_manifest_sha256 MUST fail verification
        report_wrong_sha = verify_isoperturbbench_v1_store(
            store_root,
            manifest_out,
            expected_manifest_sha256="0" * 64,
        )
        assert report_wrong_sha.passed is False

    def test_tamper_detection_corrupted_missing_and_extra_unlisted_files(self, tmp_path: Path) -> None:
        manifest = _make_valid_m12_manifest()
        artifacts = _create_sample_artifacts(manifest, tmp_path / "src_artifacts")

        # 1. Corrupted shard bytes
        store_corrupt = tmp_path / "store_corrupt"
        manifest_corrupt = tmp_path / "m_corrupt.json"
        res_c = build_isoperturbbench_v1_store(manifest, artifacts, store_corrupt, manifest_corrupt, copy_files=True)
        target_file = store_corrupt / res_c.shards[0].relative_path
        target_file.write_bytes(target_file.read_bytes() + b"\x00TAMPERED")

        rep_corrupt = verify_isoperturbbench_v1_store(store_corrupt, manifest_corrupt)
        assert rep_corrupt.passed is False
        assert len(rep_corrupt.corrupted_shards) >= 1

        # 2. Missing shard file
        store_missing = tmp_path / "store_missing"
        manifest_missing = tmp_path / "m_missing.json"
        res_m = build_isoperturbbench_v1_store(manifest, artifacts, store_missing, manifest_missing, copy_files=True)
        (store_missing / res_m.shards[0].relative_path).unlink()

        rep_missing = verify_isoperturbbench_v1_store(store_missing, manifest_missing)
        assert rep_missing.passed is False
        assert len(rep_missing.missing_shards) >= 1

        # 3. Extra unlisted file inside a split directory
        store_extra = tmp_path / "store_extra"
        manifest_extra = tmp_path / "m_extra.json"
        build_isoperturbbench_v1_store(manifest, artifacts, store_extra, manifest_extra, copy_files=True)
        rogue_file = store_extra / "train" / "unlisted_rogue_shard.npz"
        rogue_file.parent.mkdir(parents=True, exist_ok=True)
        rogue_file.write_bytes(b"ROGUE_UNLISTED_DATA")

        rep_extra = verify_isoperturbbench_v1_store(store_extra, manifest_extra)
        assert rep_extra.passed is False
        assert len(rep_extra.role_directory_violations) + len(rep_extra.violations) >= 1

    def test_build_store_validation_errors(self, tmp_path: Path) -> None:
        valid_manifest = _make_valid_m12_manifest()
        valid_artifacts = _create_sample_artifacts(valid_manifest, tmp_path / "src_artifacts")

        # Invalid manifest (HEK293T in crispore_seq)
        bad_manifest = _make_valid_m12_manifest(crispore_cell_context="HEK293T")
        with pytest.raises(ValueError):
            build_isoperturbbench_v1_store(bad_manifest, valid_artifacts, tmp_path / "s1", tmp_path / "m1.json")

        # Unknown sample_id in sample_artifacts
        dummy = tmp_path / "dummy.npz"
        dummy.write_bytes(b"DUMMY")
        with pytest.raises(ValueError):
            build_isoperturbbench_v1_store(
                valid_manifest,
                {"UNKNOWN_SAMPLE_999": ((dummy, "likelihoods_npz", 10, 100),)},
                tmp_path / "s2",
                tmp_path / "m2.json",
            )

        # Missing source artifact file
        first_sid = next(iter(valid_artifacts.keys()))
        with pytest.raises(ValueError):
            build_isoperturbbench_v1_store(
                valid_manifest,
                {first_sid: ((tmp_path / "missing_source.npz", "likelihoods_npz", 10, 100),)},
                tmp_path / "s3",
                tmp_path / "m3.json",
            )

        # Negative gene/read counts
        with pytest.raises(ValueError):
            build_isoperturbbench_v1_store(
                valid_manifest,
                {first_sid: ((dummy, "likelihoods_npz", -1, 100),)},
                tmp_path / "s4",
                tmp_path / "m4.json",
            )
        with pytest.raises(ValueError):
            build_isoperturbbench_v1_store(
                valid_manifest,
                {first_sid: ((dummy, "likelihoods_npz", 10, -5),)},
                tmp_path / "s5",
                tmp_path / "m5.json",
            )


class TestIterSplitShards:
    def test_iter_split_shards_filters_strictly_and_blocks_train_confirmation_mixing(self, tmp_path: Path) -> None:
        manifest = _make_valid_m12_manifest()
        artifacts = _create_sample_artifacts(manifest, tmp_path / "src_artifacts")
        store_root = tmp_path / "store_iter"
        manifest_out = tmp_path / "m_iter.json"

        build_res = build_isoperturbbench_v1_store(manifest, artifacts, store_root, manifest_out, copy_files=True)
        expected_by_role: dict[str, set[str]] = {"train": set(), "val": set(), "test": set(), "confirmation_locked": set()}
        for shard in build_res.shards:
            expected_by_role[shard.role].add(shard.shard_id)

        train_only = iter_split_shards(store_root, allowed_roles=frozenset({"train"}))
        assert len(train_only) > 0
        assert all(s.role == "train" for s in train_only)
        assert {s.shard_id for s in train_only} == expected_by_role["train"]

        train_val = iter_split_shards(store_root, allowed_roles=frozenset({"train", "val"}))
        assert all(s.role in {"train", "val"} for s in train_val)
        assert {s.shard_id for s in train_val} == expected_by_role["train"] | expected_by_role["val"]

        conf_only = iter_split_shards(store_root, allowed_roles=frozenset({"confirmation_locked"}))
        assert len(conf_only) > 0
        assert all(s.role == "confirmation_locked" for s in conf_only)
        assert {s.shard_id for s in conf_only} == expected_by_role["confirmation_locked"]

        test_only = iter_split_shards(store_root, allowed_roles=frozenset({"test"}))
        assert len(test_only) > 0
        assert all(s.role == "test" for s in test_only)
        assert {s.shard_id for s in test_only} == expected_by_role["test"]

        # Mixing train and confirmation_locked MUST raise ValueError
        with pytest.raises(ValueError):
            iter_split_shards(store_root, allowed_roles=frozenset({"train", "confirmation_locked"}))

        with pytest.raises(ValueError):
            iter_split_shards(store_root, allowed_roles=frozenset({"train", "val", "confirmation_locked"}))

        # Empty allowed_roles MUST raise ValueError
        with pytest.raises(ValueError):
            iter_split_shards(store_root, allowed_roles=frozenset())

        # Invalid role name MUST raise ValueError
        with pytest.raises(ValueError):
            iter_split_shards(store_root, allowed_roles=frozenset({"not_a_real_role"}))  # type: ignore[arg-type]
