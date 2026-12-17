"""Blind contract and adversarial tests for `read2iso.stage1r.bench` (M11-T1 / M11-C1).

Written strictly against `src/read2iso/stage1r/bench.pyi` and
`docs/milestones/M11-stage1r-engine.md` with direct per-module imports and zero skips.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from read2iso.stage1r.bench import (
    CONFIRMATION_CHROMOSOMES,
    FORBIDDEN_LEAK_COLUMNS,
    DatasetRecord,
    IsoPerturbManifest,
    LeakageReport,
    PerturbationSample,
    SplitAssignment,
    SplitPolicy,
    audit_no_leakage,
    build_split_assignments,
    compute_manifest_sha256,
    load_manifest,
    save_manifest,
    verify_manifest_receipt,
)


def _make_dataset(
    cohort_id: str = "cohort_a",
    *,
    access_status: str = "PUBLIC_VERIFIED",
    accessions: tuple[str, ...] = ("GSE123456",),
    platforms: tuple[str, ...] = ("ONT_CDNA", "PACBIO_KINNEX"),
    n_samples: int = 12,
    n_perturbations: int = 4,
) -> DatasetRecord:
    return DatasetRecord(
        cohort_id=cohort_id,
        title=f"Title for {cohort_id}",
        citation_id="Author2026",
        access_status=access_status,  # type: ignore[arg-type]
        accessions=accessions,
        repository="GEO",
        platforms=platforms,
        modalities=("long_read_rna",),
        organism="Homo sapiens",
        n_samples=n_samples,
        n_perturbations=n_perturbations,
        license_note="CC-BY-4.0",
        provenance_url="https://example.org/data",
    )


def _make_sample(
    sample_id: str,
    *,
    cohort_id: str = "cohort_a",
    cell_context: str = "K562",
    perturbation_id: str = "PERT_1",
    moa_family: str = "SRSF_FAMILY",
    platform: str = "ONT_CDNA",
    chromosomes: tuple[str, ...] = ("chr1",),
    gene_ids: tuple[str, ...] = ("ENSG00000100001",),
    is_control: bool = False,
    metadata_columns: tuple[str, ...] = ("batch_id", "read_depth"),
) -> PerturbationSample:
    return PerturbationSample(
        sample_id=sample_id,
        cohort_id=cohort_id,
        cell_context=cell_context,
        perturbation_id=perturbation_id,
        moa_family=moa_family,
        platform=platform,
        chromosomes=chromosomes,
        gene_ids=gene_ids,
        is_control=is_control,
        metadata_columns=metadata_columns,
    )


def _make_standard_policy() -> SplitPolicy:
    return SplitPolicy(
        confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
        reporting_gene_ids=frozenset({"ENSG00000999001", "ENSG00000999002"}),
        heldout_cell_contexts=frozenset({"HEPG2"}),
        heldout_perturbations=frozenset({"PERT_HELDOUT"}),
        heldout_moa_families=frozenset({"MOA_HELDOUT"}),
        val_fraction=0.25,
        seed=42,
        allow_training_on_eval_only_outputs=False,
    )


def _make_valid_manifest(
    *,
    created_utc: str = "2026-04-01T00:00:00Z",
    sdk_audit: dict[str, str] | None = None,
) -> IsoPerturbManifest:
    datasets = (_make_dataset("cohort_a"), _make_dataset("cohort_b", accessions=("PRJNA999999",)))
    policy = _make_standard_policy()
    samples = (
        _make_sample("s_conf_chr", chromosomes=("chr8",), perturbation_id="PERT_C1", moa_family="MOA_A"),
        _make_sample("s_conf_gene", chromosomes=("chr2",), gene_ids=("ENSG00000999001",), perturbation_id="PERT_C2", moa_family="MOA_A"),
        _make_sample("s_test_cell", cell_context="HEPG2", perturbation_id="PERT_T1", moa_family="MOA_B"),
        _make_sample("s_test_pert", perturbation_id="PERT_HELDOUT", moa_family="MOA_B"),
        _make_sample("s_test_moa", perturbation_id="PERT_T2", moa_family="MOA_HELDOUT"),
        _make_sample("s_tv_1a", perturbation_id="PERT_1", moa_family="MOA_1"),
        _make_sample("s_tv_1b", perturbation_id="PERT_1", moa_family="MOA_1"),
        _make_sample("s_tv_2", perturbation_id="PERT_2", moa_family="MOA_2"),
        _make_sample("s_tv_3", perturbation_id="PERT_3", moa_family="MOA_3"),
        _make_sample("s_tv_4", perturbation_id="PERT_4", moa_family="MOA_4"),
        _make_sample("s_ctrl", perturbation_id="NT_CTRL", moa_family="CONTROL", is_control=True),
    )
    assignments = build_split_assignments(samples, policy)
    audit_map = {"schema_check": "ok"} if sdk_audit is None else sdk_audit
    digest = compute_manifest_sha256(
        schema_version="1.0",
        datasets=datasets,
        samples=samples,
        policy=policy,
        assignments=assignments,
        sdk_audit=audit_map,
    )
    return IsoPerturbManifest(
        schema_version="1.0",
        created_utc=created_utc,
        datasets=datasets,
        samples=samples,
        policy=policy,
        assignments=assignments,
        manifest_sha256=digest,
        sdk_audit=audit_map,
    )


class TestBenchConstantsAndDataclasses:
    def test_module_constants_nonempty_and_d037_chromosomes_present(self) -> None:
        assert isinstance(CONFIRMATION_CHROMOSOMES, frozenset)
        assert {"chr8", "chr9", "chr18"}.issubset(CONFIRMATION_CHROMOSOMES)
        assert isinstance(FORBIDDEN_LEAK_COLUMNS, frozenset)
        assert len(FORBIDDEN_LEAK_COLUMNS) > 0

    def test_dataset_record_valid_and_frozen(self) -> None:
        rec = _make_dataset()
        assert rec.cohort_id == "cohort_a"
        with pytest.raises(dataclasses.FrozenInstanceError):
            rec.cohort_id = "mutated"  # type: ignore[misc]

        controlled = _make_dataset(
            "cohort_ctrl",
            access_status="CONTROLLED_ACCESS",
            accessions=(),
        )
        assert controlled.accessions == ()

        embargoed = _make_dataset(
            "cohort_emb",
            access_status="EMBARGOED_OR_PENDING",
            accessions=(),
        )
        assert embargoed.accessions == ()

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"cohort_id": ""},
            {"title": ""},
            {"citation_id": ""},
            {"license_note": ""},
            {"access_status": "PUBLIC_VERIFIED", "accessions": ()},
            {"platforms": ()},
            {"platforms": ("PACBIO_KINNEX", "ONT_CDNA")},
            {"platforms": ("ONT_CDNA", "ONT_CDNA")},
            {"n_samples": -1},
            {"n_perturbations": -2},
        ],
    )
    def test_dataset_record_rejects_invariant_violations(self, kwargs: dict[str, object]) -> None:
        base: dict[str, object] = {
            "cohort_id": "cohort_x",
            "title": "Valid Title",
            "citation_id": "Cite2026",
            "access_status": "PUBLIC_VERIFIED",
            "accessions": ("GSE000001",),
            "repository": "GEO",
            "platforms": ("ONT_CDNA", "PACBIO_KINNEX"),
            "modalities": ("long_read_rna",),
            "organism": "Homo sapiens",
            "n_samples": 5,
            "n_perturbations": 2,
            "license_note": "MIT",
            "provenance_url": "https://example.org",
        }
        base.update(kwargs)
        with pytest.raises(ValueError):
            DatasetRecord(**base)  # type: ignore[arg-type]

    def test_perturbation_sample_defaults_and_validation(self) -> None:
        sample = PerturbationSample(
            sample_id="s1",
            cohort_id="c1",
            cell_context="K562",
            perturbation_id="P1",
            moa_family="M1",
            platform="ONT_CDNA",
        )
        assert sample.sample_id == "s1"

        for field in ("sample_id", "cohort_id", "cell_context", "perturbation_id", "moa_family", "platform"):
            bad = {
                "sample_id": "s1",
                "cohort_id": "c1",
                "cell_context": "K562",
                "perturbation_id": "P1",
                "moa_family": "M1",
                "platform": "ONT_CDNA",
                field: "",
            }
            with pytest.raises(ValueError):
                PerturbationSample(**bad)  # type: ignore[arg-type]

    def test_split_policy_defaults_succeed(self) -> None:
        policy = SplitPolicy()
        assert {"chr8", "chr9", "chr18"}.issubset(policy.confirmation_chromosomes)
        assert 0.0 <= policy.val_fraction < 0.5
        assert policy.allow_training_on_eval_only_outputs is False

        samples = (_make_sample("s_default_1"), _make_sample("s_default_2", perturbation_id="PERT_2"))
        assignments = build_split_assignments(samples, policy)
        assert len(assignments) == 2
        report = audit_no_leakage(samples, assignments, policy)
        assert report.passed is True


class TestSplitAssignmentsAndPrecedence:
    def test_precedence_confirmation_over_heldout_over_train_val(self) -> None:
        policy = _make_standard_policy()
        samples = (
            # Touches BOTH chr8 AND heldout cell/pert/moa -> MUST be confirmation_locked
            _make_sample(
                "s_both_chr_and_heldout",
                cell_context="HEPG2",
                perturbation_id="PERT_HELDOUT",
                moa_family="MOA_HELDOUT",
                chromosomes=("chr1", "chr8"),
            ),
            # Touches reporting gene AND heldout cell -> MUST be confirmation_locked
            _make_sample(
                "s_both_gene_and_heldout",
                cell_context="HEPG2",
                gene_ids=("ENSG00000999002",),
            ),
            # Heldout axes without confirmation -> MUST be test
            _make_sample("s_heldout_cell", cell_context="HEPG2", perturbation_id="P_X", moa_family="M_X"),
            _make_sample("s_heldout_pert", perturbation_id="PERT_HELDOUT", moa_family="M_Y"),
            _make_sample("s_heldout_moa", perturbation_id="P_Z", moa_family="MOA_HELDOUT"),
            # Eligible for train/val
            _make_sample("s_elig_1", perturbation_id="P_E1", moa_family="M_E1"),
        )
        assignments = build_split_assignments(samples, policy)
        by_id = {a.sample_id: a.role for a in assignments}

        assert by_id["s_both_chr_and_heldout"] == "confirmation_locked"
        assert by_id["s_both_gene_and_heldout"] == "confirmation_locked"
        assert by_id["s_heldout_cell"] == "test"
        assert by_id["s_heldout_pert"] == "test"
        assert by_id["s_heldout_moa"] == "test"
        assert by_id["s_elig_1"] in {"train", "val"}

        report = audit_no_leakage(samples, assignments, policy)
        assert report.passed is True
        assert report.violations == ()

    def test_group_atomicity_and_determinism_across_reordering(self) -> None:
        policy = _make_standard_policy()
        samples = tuple(
            _make_sample(
                f"s_g{g}_r{r}",
                perturbation_id=f"PERT_{g}",
                moa_family=f"MOA_{g % 5}",
            )
            for g in range(24)
            for r in range(3)
        )
        assignments_a = build_split_assignments(samples, policy)
        assignments_b = build_split_assignments(tuple(reversed(samples)), policy)

        map_a = {a.sample_id: a.role for a in assignments_a}
        map_b = {a.sample_id: a.role for a in assignments_b}
        assert map_a == map_b

        # Every non-control (moa_family, perturbation_id) group must land in a single split.
        for g in range(24):
            roles = {map_a[f"s_g{g}_r{r}"] for r in range(3)}
            assert len(roles) == 1
            assert roles <= {"train", "val"}

        # With 24 groups and val_fraction=0.25, both train and val should be populated.
        assert "train" in map_a.values()
        assert "val" in map_a.values()

    def test_val_fraction_zero_routes_all_eligible_to_train(self) -> None:
        policy = SplitPolicy(
            confirmation_chromosomes=frozenset({"chr8", "chr9", "chr18"}),
            reporting_gene_ids=frozenset(),
            heldout_cell_contexts=frozenset(),
            heldout_perturbations=frozenset(),
            heldout_moa_families=frozenset(),
            val_fraction=0.0,
            seed=7,
            allow_training_on_eval_only_outputs=False,
        )
        samples = tuple(_make_sample(f"s_{i}", perturbation_id=f"P_{i}", moa_family=f"M_{i}") for i in range(10))
        assignments = build_split_assignments(samples, policy)
        assert all(a.role == "train" for a in assignments)

    def test_empty_samples_returns_empty_assignments(self) -> None:
        policy = _make_standard_policy()
        assignments = build_split_assignments((), policy)
        assert assignments == ()
        report = audit_no_leakage((), assignments, policy)
        assert report.passed is True

    def test_build_split_assignments_rejects_duplicates_leak_columns_and_bad_policy(self) -> None:
        policy = _make_standard_policy()

        # Duplicate sample_id
        dup = (_make_sample("dup_id"), _make_sample("dup_id", perturbation_id="PERT_2"))
        with pytest.raises(ValueError):
            build_split_assignments(dup, policy)

        # Forbidden leak column in metadata_columns
        leak_col = next(iter(FORBIDDEN_LEAK_COLUMNS))
        leaky_sample = (_make_sample("s_leak", metadata_columns=("batch_id", leak_col)),)
        with pytest.raises(ValueError):
            build_split_assignments(leaky_sample, policy)

        # Licensing guard: allow_training_on_eval_only_outputs=True
        with pytest.raises(ValueError):
            bad_policy = SplitPolicy(allow_training_on_eval_only_outputs=True)
            build_split_assignments((_make_sample("s1"),), bad_policy)

        # Invalid val_fraction bounds
        for bad_frac in (-0.01, 0.5, 0.9):
            with pytest.raises(ValueError):
                bad_policy = SplitPolicy(val_fraction=bad_frac)
                build_split_assignments((_make_sample("s1"),), bad_policy)


class TestAuditNoLeakageAdversarial:
    def test_detects_missing_extra_and_duplicate_assignments(self) -> None:
        policy = _make_standard_policy()
        samples = (_make_sample("s1", perturbation_id="P1"), _make_sample("s2", perturbation_id="P2"))

        # Missing s2
        rep_missing = audit_no_leakage(samples, (SplitAssignment("s1", "train", "ok"),), policy)
        assert isinstance(rep_missing, LeakageReport)
        assert rep_missing.passed is False
        assert len(rep_missing.violations) > 0

        # Extra unknown sample
        rep_extra = audit_no_leakage(
            samples,
            (
                SplitAssignment("s1", "train", "ok"),
                SplitAssignment("s2", "train", "ok"),
                SplitAssignment("s_unknown", "test", "extra"),
            ),
            policy,
        )
        assert rep_extra.passed is False

        # Duplicate assignment for s1
        rep_dup = audit_no_leakage(
            samples,
            (
                SplitAssignment("s1", "train", "ok"),
                SplitAssignment("s1", "val", "dup"),
                SplitAssignment("s2", "train", "ok"),
            ),
            policy,
        )
        assert rep_dup.passed is False

    def test_detects_forbidden_leak_column(self) -> None:
        policy = _make_standard_policy()
        leak_col = next(iter(FORBIDDEN_LEAK_COLUMNS))
        samples = (_make_sample("s1", metadata_columns=(leak_col,)),)
        assignments = (SplitAssignment("s1", "train", "manual"),)
        rep = audit_no_leakage(samples, assignments, policy)
        assert rep.passed is False
        assert len(rep.violations) > 0

    @pytest.mark.parametrize("bad_role", ["train", "val", "test"])
    def test_detects_confirmation_chromosome_or_reporting_gene_leak(self, bad_role: str) -> None:
        policy = _make_standard_policy()
        s_chr = _make_sample("s_chr9", chromosomes=("chr9",))
        rep_chr = audit_no_leakage((s_chr,), (SplitAssignment("s_chr9", bad_role, "bad"),), policy)  # type: ignore[arg-type]
        assert rep_chr.passed is False

        s_gene = _make_sample("s_rep", gene_ids=("ENSG00000999001",))
        rep_gene = audit_no_leakage((s_gene,), (SplitAssignment("s_rep", bad_role, "bad"),), policy)  # type: ignore[arg-type]
        assert rep_gene.passed is False

    @pytest.mark.parametrize("bad_role", ["train", "val"])
    def test_detects_heldout_axis_leaks_into_train_or_val(self, bad_role: str) -> None:
        policy = _make_standard_policy()
        for sample in (
            _make_sample("s_hc", cell_context="HEPG2", perturbation_id="P_OK", moa_family="M_OK"),
            _make_sample("s_hp", perturbation_id="PERT_HELDOUT", moa_family="M_OK"),
            _make_sample("s_hm", perturbation_id="P_OK", moa_family="MOA_HELDOUT"),
        ):
            rep = audit_no_leakage((sample,), (SplitAssignment(sample.sample_id, bad_role, "leak"),), policy)  # type: ignore[arg-type]
            assert rep.passed is False

    @pytest.mark.parametrize("other_role", ["val", "test"])
    def test_detects_non_control_group_split_across_train_and_eval(self, other_role: str) -> None:
        policy = _make_standard_policy()
        samples = (
            _make_sample("s_a", perturbation_id="PERT_SHARED", moa_family="MOA_SHARED"),
            _make_sample("s_b", perturbation_id="PERT_SHARED", moa_family="MOA_SHARED"),
        )
        assignments = (
            SplitAssignment("s_a", "train", "train"),
            SplitAssignment("s_b", other_role, "leak"),  # type: ignore[arg-type]
        )
        rep = audit_no_leakage(samples, assignments, policy)
        assert rep.passed is False


class TestManifestReceiptsAndTamperRejection:
    def test_sha256_determinism_timestamp_independence_and_roundtrip(self, tmp_path: Path) -> None:
        m1 = _make_valid_manifest(created_utc="2026-04-01T00:00:00Z")
        m2 = _make_valid_manifest(created_utc="2026-12-31T23:59:59Z")

        assert len(m1.manifest_sha256) == 64
        assert all(c in "0123456789abcdef" for c in m1.manifest_sha256)
        # Timestamp must not affect canonical content digest.
        assert m1.manifest_sha256 == m2.manifest_sha256

        # Mutating sdk_audit must change digest.
        m3 = _make_valid_manifest(sdk_audit={"schema_check": "modified"})
        assert m3.manifest_sha256 != m1.manifest_sha256

        out = tmp_path / "manifest.json"
        saved_sha = save_manifest(out, m1)
        assert saved_sha == m1.manifest_sha256

        loaded = load_manifest(out)
        assert loaded.manifest_sha256 == m1.manifest_sha256
        assert loaded.schema_version == m1.schema_version
        assert loaded.datasets == m1.datasets
        assert loaded.samples == m1.samples
        assert loaded.assignments == m1.assignments
        assert verify_manifest_receipt(out, m1.manifest_sha256) is True
        assert verify_manifest_receipt(out, "0" * 64) is False

    def test_save_manifest_rejects_bad_digest_and_leaky_assignments(self, tmp_path: Path) -> None:
        m = _make_valid_manifest()

        bad_digest_manifest = dataclasses.replace(m, manifest_sha256="f" * 64)
        with pytest.raises(ValueError):
            save_manifest(tmp_path / "bad_sha.json", bad_digest_manifest)

        # Construct leaky assignments (chr8 sample placed into train) WITH a recomputed digest.
        leaky_assignments = tuple(
            SplitAssignment(a.sample_id, "train", "tampered") if a.sample_id == "s_conf_chr" else a
            for a in m.assignments
        )
        leaky_digest = compute_manifest_sha256(
            schema_version=m.schema_version,
            datasets=m.datasets,
            samples=m.samples,
            policy=m.policy,
            assignments=leaky_assignments,
            sdk_audit=m.sdk_audit,
        )
        leaky_manifest = dataclasses.replace(m, assignments=leaky_assignments, manifest_sha256=leaky_digest)
        with pytest.raises(ValueError):
            save_manifest(tmp_path / "leaky.json", leaky_manifest)

    def test_load_and_verify_reject_disk_tampering(self, tmp_path: Path) -> None:
        m = _make_valid_manifest()
        out = tmp_path / "manifest.json"
        save_manifest(out, m)

        # Tamper 1: alter a field in JSON without updating sha256
        raw = json.loads(out.read_text(encoding="utf-8"))
        raw["datasets"][0]["title"] = "Tampered Cohort Title"
        tampered_path = tmp_path / "tampered.json"
        tampered_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

        with pytest.raises(ValueError):
            load_manifest(tampered_path)
        assert verify_manifest_receipt(tampered_path, m.manifest_sha256) is False

        # Tamper 2: corrupt JSON with a leaky assignment AND matching recomputed sha256
        raw_leak = json.loads(out.read_text(encoding="utf-8"))
        for entry in raw_leak["assignments"]:
            if entry["sample_id"] == "s_conf_chr":
                entry["role"] = "train"
        leaky_assignments = tuple(
            SplitAssignment(a.sample_id, "train", a.reason) if a.sample_id == "s_conf_chr" else a
            for a in m.assignments
        )
        raw_leak["manifest_sha256"] = compute_manifest_sha256(
            schema_version=m.schema_version,
            datasets=m.datasets,
            samples=m.samples,
            policy=m.policy,
            assignments=leaky_assignments,
            sdk_audit=m.sdk_audit,
        )
        tampered_leak_path = tmp_path / "tampered_leak.json"
        tampered_leak_path.write_text(json.dumps(raw_leak, indent=2), encoding="utf-8")

        with pytest.raises(ValueError):
            load_manifest(tampered_leak_path)
        assert verify_manifest_receipt(tampered_leak_path, raw_leak["manifest_sha256"]) is False


class TestM11C1ManifestArtifact:
    def test_m11_c1_curated_manifest_artifact(self) -> None:
        manifest_path = Path("reports/m11-isoperturbbench-manifest.json")
        assert manifest_path.is_file(), "M11-C1 requires reports/m11-isoperturbbench-manifest.json"

        manifest = load_manifest(manifest_path)
        assert len(manifest.datasets) == 13
        assert verify_manifest_receipt(manifest_path, manifest.manifest_sha256) is True

        report = audit_no_leakage(manifest.samples, manifest.assignments, manifest.policy)
        assert report.passed is True
        assert report.violations == ()

        assert manifest.policy.allow_training_on_eval_only_outputs is False
        assert {"chr8", "chr9", "chr18"}.issubset(manifest.policy.confirmation_chromosomes)
        assert len(manifest.policy.reporting_gene_ids) >= 20

        forbidden_placeholders = ("UNVERIFIED", "TBD", "TODO", "FAKE", "PLACEHOLDER")
        for ds in manifest.datasets:
            assert ds.access_status in {"PUBLIC_VERIFIED", "CONTROLLED_ACCESS", "EMBARGOED_OR_PENDING"}
            if ds.access_status == "PUBLIC_VERIFIED":
                assert len(ds.accessions) >= 1
                for acc in ds.accessions:
                    upper = acc.strip().upper()
                    assert upper != ""
                    assert not any(tok in upper for tok in forbidden_placeholders)
