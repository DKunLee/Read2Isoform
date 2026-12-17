"""Public interface stub for `read2iso.stage2.guards` (`M13-T1`, `D037`/`D038`/`D040`).

Enforces two non-negotiable Stage 2 governance invariants:
  1. Open-weight licensing hygiene (`D037`/`D038`): only verified open-weight models
     (e.g., `google/cellgemma-e4b` Apache 2.0, `johahi/flashzoi-replicate-0` MIT) may be
     trained or fine-tuned; `AlphaGenome`, `AlphaGenome Atlas`, `AlphaGenome 2`, and
     `AlphaFold 3` remain strictly evaluation/analysis-only (`allow_training_on_eval_only_outputs=False`).
  2. Multi-axis split & `D037` gene-level isolation: blocks `confirmation_locked`
     (`chr8`, `chr9`, `chr18` + `20` `M02` reporting genes, exact and Ensembl version-stripped)
     and `test` cohorts (`Schubert`, `TARDBP_KD`, `SRRM4_KD`, `FMR1_KO`, `K562_heldout`, etc.)
     both at shard selection and inside multi-gene `train`/`val` shards.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from read2iso.stage1r.bench import IsoPerturbManifest, SplitRole
from read2iso.stage1r.store import StoreShardRecord

STAGE2_SCHEMA_VERSION: str
APPROVED_OPEN_WEIGHT_LICENSES: frozenset[str]
EVAL_ONLY_MODEL_PATTERNS: tuple[str, ...]

BackboneRole = Literal["trans", "cis", "joint"]
SplitGuardMode = Literal["train", "val", "eval_test"]


@dataclass(frozen=True)
class ModelLicenseSpec:
    """Verified open-weight licensing metadata for one trainable or eval-only backbone.

    Invariants:
        - `model_id`, `license_id`, and `source_url` are non-empty strings.
        - `role` is one of `"trans"`, `"cis"`, or `"joint"`.
    """

    model_id: str
    role: BackboneRole
    license_id: str
    gated: bool
    eval_only: bool
    source_url: str
    notes: str = ...


DEFAULT_APPROVED_BACKBONES: tuple[ModelLicenseSpec, ...]


@dataclass(frozen=True)
class CheckpointMetadataReport:
    """Auditable metadata report returned by `verify_hf_checkpoint_metadata`."""

    model_id: str
    http_status: int
    accessible: bool
    gated: bool
    private: bool
    license_id: str | None
    eval_only_blocked: bool
    allowed_for_training: bool
    safetensors_bytes: int
    architectures: tuple[str, ...]
    transformers_version: str | None
    reason: str


class OpenWeightLicenseRegistry:
    """Registry enforcing `D037`/`D038` open-weight training eligibility."""

    def __init__(self, specs: Sequence[ModelLicenseSpec] | None = None) -> None: ...

    def register(self, spec: ModelLicenseSpec) -> None:
        """Register one `ModelLicenseSpec`, validating invariants and rejecting eval-only training overrides.

        Raises:
            ValueError: Invalid spec fields, duplicate `model_id` with conflicting policy, or
                attempting to register a model matching `EVAL_ONLY_MODEL_PATTERNS` with `eval_only=False`.
        """
        ...

    def is_eval_only(self, model_id: str) -> bool:
        """Return `True` if `model_id` matches any `EVAL_ONLY_MODEL_PATTERNS` or is marked `eval_only=True`."""
        ...

    def assert_trainable(
        self,
        model_id: str,
        *,
        allow_training_on_eval_only_outputs: bool = ...,
    ) -> ModelLicenseSpec:
        """Verify `model_id` is explicitly approved for training/fine-tuning under `D037`/`D038`.

        Raises:
            ValueError: If `allow_training_on_eval_only_outputs` is `True`, `model_id` is eval-only,
                `model_id` is unregistered, `spec.gated` is `True`, or `spec.license_id.lower()` is
                not in `APPROVED_OPEN_WEIGHT_LICENSES`.
        """
        ...

    def list_specs(self) -> tuple[ModelLicenseSpec, ...]:
        """Return all registered `ModelLicenseSpec` entries sorted by `model_id`."""
        ...


def assert_trainable_backbone_allowed(
    model_id: str,
    *,
    registry: OpenWeightLicenseRegistry | None = None,
    allow_training_on_eval_only_outputs: bool = ...,
) -> ModelLicenseSpec:
    """Convenience wrapper verifying `model_id` against `registry` (or default `OpenWeightLicenseRegistry`)."""
    ...


def verify_hf_checkpoint_metadata(
    model_id: str,
    *,
    timeout_seconds: float = ...,
    registry: OpenWeightLicenseRegistry | None = None,
    fetch_json_fn: Callable[[str], Mapping[str, object]] | None = None,
) -> CheckpointMetadataReport:
    """Verify HuggingFace Hub model card, license, gating, and safetensors size for `model_id`.

    Supports dependency injection via `fetch_json_fn` for deterministic offline testing.
    Never downloads model weights; queries only HuggingFace Hub JSON metadata and `config.json`.
    """
    ...


@dataclass(frozen=True)
class Stage2SplitGuard:
    """Shard-level and in-shard gene-level `D037` split isolator for `IsoPerturbBench v1`.

    Enforces:
        - `manifest` passes `audit_no_leakage` and `policy.allow_training_on_eval_only_outputs is False`.
        - `"confirmation_locked"` is unconditionally rejected in all `Stage 2-A` modes.
        - `"test"` is rejected in `"train"` and `"val"` modes and may never be mixed with `"train"`.
        - Every gene matching `forbidden_gene_ids` (exact or Ensembl version-stripped) or located on
          `manifest.policy.confirmation_chromosomes` is excluded inside every `train`/`val` shard.
    """

    manifest: IsoPerturbManifest
    forbidden_gene_ids: frozenset[str]
    gene_chromosomes: Mapping[str, str]

    @classmethod
    def from_manifest(
        cls,
        manifest_path: str | Path,
        *,
        gene_chromosomes: Mapping[str, str] | None = None,
        expected_manifest_sha256: str | None = None,
    ) -> Stage2SplitGuard:
        """Load and cryptographically verify `IsoPerturbManifest` and resolve `D037` forbidden gene IDs.

        Raises:
            ValueError: Manifest tampering, leakage violation, `allow_training_on_eval_only_outputs=True`,
                or SHA-256 mismatch against `expected_manifest_sha256`.
        """
        ...

    def assert_roles_allowed(
        self,
        roles: frozenset[SplitRole],
        *,
        mode: SplitGuardMode = ...,
    ) -> None:
        """Validate requested `SplitRole` set against `mode` isolation rules.

        Raises:
            ValueError: Empty `roles`, unknown role, `"confirmation_locked"` in `roles`,
                `"test"` in `"train"`/`"val"` mode, or mixing `"train"` with `"test"`.
        """
        ...

    def is_gene_forbidden(self, gene_id: str) -> bool:
        """Return `True` if `gene_id` (exact or version-stripped) is `D037`-locked."""
        ...

    def filter_gene_ids(self, gene_ids: Sequence[str]) -> tuple[str, ...]:
        """Return eligible gene IDs preserving input order with all `D037`-locked genes removed."""
        ...

    def audit_gene_ids_clean(self, gene_ids: Sequence[str]) -> tuple[str, ...]:
        """Return sorted tuple of any `D037`-locked gene IDs present in `gene_ids` (empty == clean)."""
        ...

    def allowed_shards(
        self,
        store_root: str | Path,
        *,
        allowed_roles: frozenset[SplitRole],
        mode: SplitGuardMode = ...,
    ) -> tuple[StoreShardRecord, ...]:
        """Return `StoreShardRecord` entries from `store_root` strictly permitted under `(allowed_roles, mode)`."""
        ...
