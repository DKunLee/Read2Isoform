"""Stage 2 open-weight licensing and multi-axis split isolation guards (`M13-T1`, `D037`/`D038`/`D040`).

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

import hmac
import json
import math
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from read2iso.stage1r.bench import (
    IsoPerturbManifest,
    SplitRole,
    audit_no_leakage,
    load_manifest,
)
from read2iso.stage1r.capture_v2 import (
    resolve_d037_forbidden_genes,
    strip_ensembl_version,
)
from read2iso.stage1r.store import StoreShardRecord, iter_split_shards

STAGE2_SCHEMA_VERSION: str = "1.0.0"

APPROVED_OPEN_WEIGHT_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "bsd-2-clause",
        "cc-by-4.0",
        "cc0-1.0",
        "isc",
        "mpl-2.0",
    }
)

EVAL_ONLY_MODEL_PATTERNS: tuple[str, ...] = (
    "alphagenome",
    "alphagenome-atlas",
    "alphagenome-2",
    "alphafold3",
    "alphafold-3",
    "alphafold 3",
    "af3",
)

BackboneRole = Literal["trans", "cis", "joint"]
SplitGuardMode = Literal["train", "val", "eval_test"]

_VALID_BACKBONE_ROLES: frozenset[str] = frozenset({"trans", "cis", "joint"})
_VALID_SPLIT_ROLES: frozenset[str] = frozenset({"train", "val", "test", "confirmation_locked"})
_VALID_GUARD_MODES: frozenset[str] = frozenset({"train", "val", "eval_test"})
_AF3_TOKEN_RE = re.compile(r"(?:^|[^a-z0-9])af3(?:$|[^a-z0-9])")
_COMPACT_SEP_RE = re.compile(r"[-_.\s/]+")
_DTYPE_BYTES: Mapping[str, float] = MappingProxyType(
    {
        "F64": 8.0,
        "I64": 8.0,
        "U64": 8.0,
        "F32": 4.0,
        "I32": 4.0,
        "U32": 4.0,
        "F16": 2.0,
        "BF16": 2.0,
        "I16": 2.0,
        "U16": 2.0,
        "F8_E4M3": 1.0,
        "F8_E5M2": 1.0,
        "I8": 1.0,
        "U8": 1.0,
        "BOOL": 1.0,
        "I4": 0.5,
        "U4": 0.5,
    }
)

__all__ = [
    "APPROVED_OPEN_WEIGHT_LICENSES",
    "DEFAULT_APPROVED_BACKBONES",
    "EVAL_ONLY_MODEL_PATTERNS",
    "STAGE2_SCHEMA_VERSION",
    "BackboneRole",
    "CheckpointMetadataReport",
    "ModelLicenseSpec",
    "OpenWeightLicenseRegistry",
    "SplitGuardMode",
    "Stage2SplitGuard",
    "assert_trainable_backbone_allowed",
    "verify_hf_checkpoint_metadata",
]


def _require_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _require_bool(value: object, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool, got {type(value).__name__}")
    return value


def _normalize_chromosome(chrom: str) -> str:
    cleaned = _require_non_empty_str(chrom, "chromosome").strip()
    body = cleaned[3:] if cleaned.lower().startswith("chr") else cleaned
    if not body:
        raise ValueError(f"Invalid chromosome name: {chrom!r}")
    return f"chr{body.lower()}"


def _is_license_approved(license_id: str) -> bool:
    low = license_id.strip().lower()
    if low in APPROVED_OPEN_WEIGHT_LICENSES:
        return True
    return low.replace(" ", "-") in APPROVED_OPEN_WEIGHT_LICENSES


def _matches_eval_only_pattern(model_id: str) -> bool:
    low = model_id.strip().lower()
    compact = _COMPACT_SEP_RE.sub("", low)
    for pattern in EVAL_ONLY_MODEL_PATTERNS:
        if pattern == "af3":
            if _AF3_TOKEN_RE.search(low) is not None:
                return True
            continue
        pat_compact = _COMPACT_SEP_RE.sub("", pattern)
        if pattern in low or (pat_compact and pat_compact in compact):
            return True
    return False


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
    notes: str = ""

    def __post_init__(self) -> None:
        _require_non_empty_str(self.model_id, "model_id")
        if self.role not in _VALID_BACKBONE_ROLES:
            raise ValueError(f"role must be one of {sorted(_VALID_BACKBONE_ROLES)}, got {self.role!r}")
        _require_non_empty_str(self.license_id, "license_id")
        _require_bool(self.gated, "gated")
        _require_bool(self.eval_only, "eval_only")
        _require_non_empty_str(self.source_url, "source_url")
        if not isinstance(self.notes, str):
            raise ValueError(f"notes must be a string, got {type(self.notes).__name__}")


DEFAULT_APPROVED_BACKBONES: tuple[ModelLicenseSpec, ...] = (
    ModelLicenseSpec(
        model_id="google/cellgemma-e4b",
        role="trans",
        license_id="apache-2.0",
        gated=False,
        eval_only=False,
        source_url="https://huggingface.co/google/cellgemma-e4b",
        notes="Open-weight CellGemma E4B perturbation trans-state foundation backbone (Apache 2.0, ungated).",
    ),
    ModelLicenseSpec(
        model_id="johahi/flashzoi-replicate-0",
        role="cis",
        license_id="mit",
        gated=False,
        eval_only=False,
        source_url="https://huggingface.co/johahi/flashzoi-replicate-0",
        notes="Open-weight Flashzoi replicate 0 cis-sequence trunk (MIT, ungated).",
    ),
    ModelLicenseSpec(
        model_id="johahi/flashzoi-replicate-1",
        role="cis",
        license_id="mit",
        gated=False,
        eval_only=False,
        source_url="https://huggingface.co/johahi/flashzoi-replicate-1",
        notes="Open-weight Flashzoi replicate 1 cis-sequence trunk (MIT, ungated).",
    ),
    ModelLicenseSpec(
        model_id="johahi/flashzoi-replicate-2",
        role="cis",
        license_id="mit",
        gated=False,
        eval_only=False,
        source_url="https://huggingface.co/johahi/flashzoi-replicate-2",
        notes="Open-weight Flashzoi replicate 2 cis-sequence trunk (MIT, ungated).",
    ),
    ModelLicenseSpec(
        model_id="johahi/flashzoi-replicate-3",
        role="cis",
        license_id="mit",
        gated=False,
        eval_only=False,
        source_url="https://huggingface.co/johahi/flashzoi-replicate-3",
        notes="Open-weight Flashzoi replicate 3 cis-sequence trunk (MIT, ungated).",
    ),
)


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

    def __init__(self, specs: Sequence[ModelLicenseSpec] | None = None) -> None:
        self._specs: dict[str, ModelLicenseSpec] = {}
        self._eval_only_lower: set[str] = set()
        initial_specs = DEFAULT_APPROVED_BACKBONES if specs is None else specs
        for spec in initial_specs:
            self.register(spec)

    def register(self, spec: ModelLicenseSpec) -> None:
        """Register one `ModelLicenseSpec`, validating invariants and rejecting eval-only training overrides.

        Raises:
            ValueError: Invalid spec fields, duplicate `model_id` with conflicting policy, or
                attempting to register a model matching `EVAL_ONLY_MODEL_PATTERNS` with `eval_only=False`.
        """
        if not isinstance(spec, ModelLicenseSpec):
            raise ValueError(f"spec must be a ModelLicenseSpec, got {type(spec).__name__}")
        if _matches_eval_only_pattern(spec.model_id) and not spec.eval_only:
            raise ValueError(
                f"Cannot register eval-only model {spec.model_id!r} with eval_only=False (D037/D038 guard)"
            )
        existing = self._specs.get(spec.model_id)
        if existing is not None:
            if existing != spec:
                raise ValueError(
                    f"Duplicate model_id {spec.model_id!r} with conflicting ModelLicenseSpec policy"
                )
            return
        self._specs[spec.model_id] = spec
        if spec.eval_only:
            self._eval_only_lower.add(spec.model_id.strip().lower())

    def is_eval_only(self, model_id: str) -> bool:
        """Return `True` if `model_id` matches any `EVAL_ONLY_MODEL_PATTERNS` or is marked `eval_only=True`."""
        cleaned = _require_non_empty_str(model_id, "model_id").strip()
        if _matches_eval_only_pattern(cleaned):
            return True
        spec = self._specs.get(cleaned)
        if spec is not None and spec.eval_only:
            return True
        return cleaned.lower() in self._eval_only_lower

    def assert_trainable(
        self,
        model_id: str,
        *,
        allow_training_on_eval_only_outputs: bool = False,
    ) -> ModelLicenseSpec:
        """Verify `model_id` is explicitly approved for training/fine-tuning under `D037`/`D038`.

        Raises:
            ValueError: If `allow_training_on_eval_only_outputs` is `True`, `model_id` is eval-only,
                `model_id` is unregistered, `spec.gated` is `True`, or `spec.license_id.lower()` is
                not in `APPROVED_OPEN_WEIGHT_LICENSES`.
        """
        allow_eval_flag = _require_bool(
            allow_training_on_eval_only_outputs, "allow_training_on_eval_only_outputs"
        )
        if allow_eval_flag:
            raise ValueError(
                "allow_training_on_eval_only_outputs=True is unconditionally prohibited under D037/D038"
            )
        cleaned = _require_non_empty_str(model_id, "model_id").strip()
        if self.is_eval_only(cleaned):
            raise ValueError(
                f"Model {cleaned!r} is restricted to evaluation/analysis only under D037/D038"
            )
        spec = self._specs.get(cleaned)
        if spec is None:
            raise ValueError(
                f"Model {cleaned!r} is not registered in OpenWeightLicenseRegistry"
            )
        if spec.eval_only:
            raise ValueError(
                f"Model {cleaned!r} is marked eval_only=True and cannot be trained"
            )
        if spec.gated:
            raise ValueError(
                f"Model {cleaned!r} is gated and cannot be trained without verified open-weight access"
            )
        if not _is_license_approved(spec.license_id):
            raise ValueError(
                f"Model {cleaned!r} license {spec.license_id!r} is not in APPROVED_OPEN_WEIGHT_LICENSES"
            )
        return spec

    def list_specs(self) -> tuple[ModelLicenseSpec, ...]:
        """Return all registered `ModelLicenseSpec` entries sorted by `model_id`."""
        return tuple(self._specs[mid] for mid in sorted(self._specs.keys()))


def assert_trainable_backbone_allowed(
    model_id: str,
    *,
    registry: OpenWeightLicenseRegistry | None = None,
    allow_training_on_eval_only_outputs: bool = False,
) -> ModelLicenseSpec:
    """Convenience wrapper verifying `model_id` against `registry` (or default `OpenWeightLicenseRegistry`)."""
    reg = registry if registry is not None else OpenWeightLicenseRegistry()
    return reg.assert_trainable(
        model_id,
        allow_training_on_eval_only_outputs=allow_training_on_eval_only_outputs,
    )


def _default_fetch_json(url: str, *, timeout_seconds: float) -> Mapping[str, object]:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": f"read2iso-stage2/{STAGE2_SCHEMA_VERSION}",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:
        raw = resp.read().decode("utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Expected JSON object from {url}, got {type(parsed).__name__}")
    return parsed


def _parse_bool_flag(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    if raw is None:
        return False
    if isinstance(raw, str):
        return raw.strip().lower() not in {"", "false", "0", "no", "none"}
    return bool(raw)


def _extract_hf_license(model_info: Mapping[str, object]) -> str | None:
    card_data = model_info.get("cardData")
    if isinstance(card_data, Mapping):
        raw_lic = card_data.get("license")
        if isinstance(raw_lic, str) and raw_lic.strip():
            return raw_lic.strip()
        if isinstance(raw_lic, Sequence) and not isinstance(raw_lic, (str, bytes)):
            for item in raw_lic:
                if isinstance(item, str) and item.strip():
                    return item.strip()
    top_lic = model_info.get("license")
    if isinstance(top_lic, str) and top_lic.strip():
        return top_lic.strip()
    tags = model_info.get("tags")
    if isinstance(tags, Sequence) and not isinstance(tags, (str, bytes)):
        for tag in tags:
            if isinstance(tag, str) and tag.lower().startswith("license:"):
                val = tag.split(":", 1)[1].strip()
                if val:
                    return val
    return None


def _positive_int_or_zero(value: object) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return 0


def _safetensors_bytes_from_siblings(siblings: object) -> int:
    if not isinstance(siblings, Sequence) or isinstance(siblings, (str, bytes)):
        return 0
    total = 0
    for item in siblings:
        if not isinstance(item, Mapping):
            continue
        rfilename = item.get("rfilename")
        if not isinstance(rfilename, str) or not rfilename.endswith(".safetensors"):
            continue
        size = _positive_int_or_zero(item.get("size"))
        if size > 0:
            total += size
            continue
        lfs = item.get("lfs")
        if isinstance(lfs, Mapping):
            total += _positive_int_or_zero(lfs.get("size"))
    return total


def _safetensors_bytes_from_params(st_info: object) -> int:
    if not isinstance(st_info, Mapping):
        return 0
    params = st_info.get("parameters")
    if not isinstance(params, Mapping):
        return 0
    est = 0.0
    for dtype_key, count in params.items():
        if isinstance(count, (int, float)) and not isinstance(count, bool) and count > 0:
            est += float(count) * _DTYPE_BYTES.get(str(dtype_key).upper(), 2.0)
    return int(round(est)) if est > 0.0 else 0


def _extract_safetensors_bytes(model_info: Mapping[str, object]) -> int:
    direct = model_info.get("safetensors_bytes")
    if isinstance(direct, int) and not isinstance(direct, bool) and direct >= 0:
        return direct
    sibling_bytes = _safetensors_bytes_from_siblings(model_info.get("siblings"))
    if sibling_bytes > 0:
        return sibling_bytes
    return _safetensors_bytes_from_params(model_info.get("safetensors"))


def _extract_architectures_and_version(
    model_info: Mapping[str, object],
    config_info: Mapping[str, object] | None,
) -> tuple[tuple[str, ...], str | None]:
    sources: list[Mapping[str, object]] = []
    if config_info is not None:
        sources.append(config_info)
    embedded_cfg = model_info.get("config")
    if isinstance(embedded_cfg, Mapping):
        sources.append(embedded_cfg)
    sources.append(model_info)

    architectures: tuple[str, ...] = ()
    transformers_version: str | None = None

    for src in sources:
        if not architectures:
            raw_arch = src.get("architectures")
            if isinstance(raw_arch, Sequence) and not isinstance(raw_arch, (str, bytes)):
                arch_list = [str(a).strip() for a in raw_arch if isinstance(a, str) and a.strip()]
                if arch_list:
                    architectures = tuple(arch_list)
        if transformers_version is None:
            raw_ver = src.get("transformers_version")
            if isinstance(raw_ver, str) and raw_ver.strip():
                transformers_version = raw_ver.strip()

    return architectures, transformers_version


def _failed_metadata_report(
    model_id: str,
    *,
    http_status: int,
    eval_only_blocked: bool,
    detail: str,
) -> CheckpointMetadataReport:
    prefix = f"Blocked eval-only model ({model_id}) and " if eval_only_blocked else ""
    return CheckpointMetadataReport(
        model_id=model_id,
        http_status=http_status,
        accessible=False,
        gated=False,
        private=False,
        license_id=None,
        eval_only_blocked=eval_only_blocked,
        allowed_for_training=False,
        safetensors_bytes=0,
        architectures=(),
        transformers_version=None,
        reason=f"{prefix}{detail}",
    )


def _evaluate_training_eligibility(
    model_id: str,
    *,
    eval_only_blocked: bool,
    gated: bool,
    private: bool,
    license_id: str | None,
    reg: OpenWeightLicenseRegistry,
) -> tuple[bool, str]:
    reasons: list[str] = []
    if eval_only_blocked:
        reasons.append("model is restricted to evaluation/analysis only under D037/D038")
    if gated:
        reasons.append("checkpoint is gated on HuggingFace Hub")
    if private:
        reasons.append("checkpoint is private on HuggingFace Hub")
    if license_id is None:
        reasons.append("license metadata is missing on HuggingFace Hub")
    elif not _is_license_approved(license_id):
        reasons.append(f"license {license_id!r} is not in APPROVED_OPEN_WEIGHT_LICENSES")
    if not eval_only_blocked:
        try:
            reg.assert_trainable(model_id)
        except ValueError as exc:
            reasons.append(str(exc))
    if not reasons:
        return True, "approved open-weight checkpoint verified"
    return False, "; ".join(reasons)


def _fetch_optional_config_json(
    fetcher: Callable[[str], Mapping[str, object]],
    config_url: str,
) -> Mapping[str, object] | None:
    try:
        raw_cfg = fetcher(config_url)
    except Exception:  # noqa: BLE001
        return None
    return raw_cfg if isinstance(raw_cfg, Mapping) else None


def verify_hf_checkpoint_metadata(
    model_id: str,
    *,
    timeout_seconds: float = 15.0,
    registry: OpenWeightLicenseRegistry | None = None,
    fetch_json_fn: Callable[[str], Mapping[str, object]] | None = None,
) -> CheckpointMetadataReport:
    """Verify HuggingFace Hub model card, license, gating, and safetensors size for `model_id`.

    Supports dependency injection via `fetch_json_fn` for deterministic offline testing.
    Never downloads model weights; queries only HuggingFace Hub JSON metadata and `config.json`.
    """
    cleaned_id = _require_non_empty_str(model_id, "model_id").strip()
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, (int, float)):
        raise ValueError(f"timeout_seconds must be a positive float, got {timeout_seconds!r}")
    if not math.isfinite(float(timeout_seconds)) or float(timeout_seconds) <= 0.0:
        raise ValueError(f"timeout_seconds must be finite and > 0, got {timeout_seconds!r}")

    reg = registry if registry is not None else OpenWeightLicenseRegistry()
    eval_only_blocked = reg.is_eval_only(cleaned_id)
    quoted_id = urllib.parse.quote(cleaned_id, safe="/")
    api_url = f"https://huggingface.co/api/models/{quoted_id}"
    config_url = f"https://huggingface.co/{quoted_id}/raw/main/config.json"

    fetcher: Callable[[str], Mapping[str, object]] = (
        fetch_json_fn
        if fetch_json_fn is not None
        else (lambda url: _default_fetch_json(url, timeout_seconds=float(timeout_seconds)))
    )

    try:
        model_info = fetcher(api_url)
    except urllib.error.HTTPError as exc:
        return _failed_metadata_report(
            cleaned_id,
            http_status=int(exc.code),
            eval_only_blocked=eval_only_blocked,
            detail=f"HF metadata request failed with HTTP {exc.code}",
        )
    except Exception as exc:  # noqa: BLE001
        return _failed_metadata_report(
            cleaned_id,
            http_status=0,
            eval_only_blocked=eval_only_blocked,
            detail=f"HF metadata request failed: {exc}",
        )

    if not isinstance(model_info, Mapping):
        return _failed_metadata_report(
            cleaned_id,
            http_status=200,
            eval_only_blocked=eval_only_blocked,
            detail=f"Invalid HF metadata payload type: {type(model_info).__name__}",
        )

    config_info = _fetch_optional_config_json(fetcher, config_url)
    gated = _parse_bool_flag(model_info.get("gated", False))
    private = _parse_bool_flag(model_info.get("private", False))
    license_id = _extract_hf_license(model_info)
    safetensors_bytes = _extract_safetensors_bytes(model_info)
    architectures, transformers_version = _extract_architectures_and_version(model_info, config_info)

    allowed_for_training, reason = _evaluate_training_eligibility(
        cleaned_id,
        eval_only_blocked=eval_only_blocked,
        gated=gated,
        private=private,
        license_id=license_id,
        reg=reg,
    )

    return CheckpointMetadataReport(
        model_id=cleaned_id,
        http_status=200,
        accessible=True,
        gated=gated,
        private=private,
        license_id=license_id,
        eval_only_blocked=eval_only_blocked,
        allowed_for_training=allowed_for_training,
        safetensors_bytes=safetensors_bytes,
        architectures=architectures,
        transformers_version=transformers_version,
        reason=reason,
    )


def _collect_manifest_confirmation_genes(manifest: IsoPerturbManifest) -> dict[str, str]:
    """Infer confirmation gene mappings from `confirmation_locked` manifest samples on confirmation chromosomes."""
    conf_chroms = frozenset(_normalize_chromosome(c) for c in manifest.policy.confirmation_chromosomes)
    assignments_by_id = {a.sample_id: a.role for a in manifest.assignments}
    inferred: dict[str, str] = {}
    for sample in manifest.samples:
        if assignments_by_id.get(sample.sample_id) != "confirmation_locked":
            continue
        if not sample.chromosomes:
            continue
        norm_chroms = tuple(_normalize_chromosome(c) for c in sample.chromosomes)
        if all(chrom in conf_chroms for chrom in norm_chroms):
            primary_chrom = norm_chroms[0]
            for gid in sample.gene_ids:
                inferred[gid] = primary_chrom
    return inferred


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

    def __post_init__(self) -> None:
        if not isinstance(self.manifest, IsoPerturbManifest):
            raise ValueError(f"manifest must be an IsoPerturbManifest, got {type(self.manifest).__name__}")
        if self.manifest.policy.allow_training_on_eval_only_outputs is not False:
            raise ValueError(
                "manifest.policy.allow_training_on_eval_only_outputs must be False (D037/D038 guard)"
            )
        leakage = audit_no_leakage(
            self.manifest.samples,
            self.manifest.assignments,
            self.manifest.policy,
        )
        if not leakage.passed:
            raise ValueError(
                f"Manifest failed audit_no_leakage: {'; '.join(leakage.violations)}"
            )
        if not isinstance(self.gene_chromosomes, Mapping):
            raise ValueError("gene_chromosomes must be a Mapping[str, str]")
        if isinstance(self.forbidden_gene_ids, (str, bytes)):
            raise ValueError("forbidden_gene_ids must be a frozenset[str], not a bare string")

        clean_gc: dict[str, str] = {}
        for gid, chrom in self.gene_chromosomes.items():
            clean_gid = _require_non_empty_str(gid, "gene_chromosomes key").strip()
            if not isinstance(chrom, str):
                raise ValueError(f"gene_chromosomes[{gid!r}] must be a string")
            clean_gc[clean_gid] = chrom.strip()

        merged_gc = dict(_collect_manifest_confirmation_genes(self.manifest))
        merged_gc.update(clean_gc)

        resolved_d037 = resolve_d037_forbidden_genes(
            sorted(self.manifest.policy.confirmation_chromosomes),
            sorted(self.manifest.policy.reporting_gene_ids),
            merged_gc,
        )
        all_forbidden: set[str] = set(resolved_d037)
        for gid in self.forbidden_gene_ids:
            clean_gid = _require_non_empty_str(gid, "forbidden_gene_ids item").strip()
            all_forbidden.add(clean_gid)
            all_forbidden.add(strip_ensembl_version(clean_gid))

        object.__setattr__(self, "forbidden_gene_ids", frozenset(all_forbidden))
        object.__setattr__(self, "gene_chromosomes", MappingProxyType(clean_gc))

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
        manifest = load_manifest(manifest_path)
        if expected_manifest_sha256 is not None:
            if not isinstance(expected_manifest_sha256, str) or not hmac.compare_digest(
                manifest.manifest_sha256, expected_manifest_sha256
            ):
                raise ValueError(
                    f"Manifest SHA-256 mismatch: expected {expected_manifest_sha256!r}, "
                    f"got {manifest.manifest_sha256!r}"
                )
        if manifest.policy.allow_training_on_eval_only_outputs is not False:
            raise ValueError(
                "manifest.policy.allow_training_on_eval_only_outputs must be False (D037/D038 guard)"
            )
        gc_map = dict(gene_chromosomes) if gene_chromosomes is not None else {}
        merged_gc = dict(_collect_manifest_confirmation_genes(manifest))
        merged_gc.update(gc_map)
        forbidden = resolve_d037_forbidden_genes(
            sorted(manifest.policy.confirmation_chromosomes),
            sorted(manifest.policy.reporting_gene_ids),
            merged_gc,
        )
        return cls(
            manifest=manifest,
            forbidden_gene_ids=forbidden,
            gene_chromosomes=gc_map,
        )

    def assert_roles_allowed(
        self,
        roles: frozenset[SplitRole],
        *,
        mode: SplitGuardMode = "train",
    ) -> None:
        """Validate requested `SplitRole` set against `mode` isolation rules.

        Raises:
            ValueError: Empty `roles`, unknown role, `"confirmation_locked"` in `roles`,
                `"test"` in `"train"`/`"val"` mode, or mixing `"train"` with `"test"`.
        """
        if mode not in _VALID_GUARD_MODES:
            raise ValueError(f"mode must be one of {sorted(_VALID_GUARD_MODES)}, got {mode!r}")
        if isinstance(roles, (str, bytes)) or not roles:
            raise ValueError("roles must be a non-empty frozenset[SplitRole]")
        role_set = set(roles)
        unknown = sorted(r for r in role_set if not isinstance(r, str) or r not in _VALID_SPLIT_ROLES)
        if unknown:
            raise ValueError(f"Unknown split role(s): {unknown}")
        if "confirmation_locked" in role_set:
            raise ValueError(
                "'confirmation_locked' is unconditionally forbidden in Stage 2-A (D037 isolation guard)"
            )
        if "train" in role_set and "test" in role_set:
            raise ValueError("Mixing 'train' and 'test' roles is strictly forbidden")
        if mode in {"train", "val"} and "test" in role_set:
            raise ValueError(f"'test' role is forbidden in mode={mode!r}")

    def is_gene_forbidden(self, gene_id: str) -> bool:
        """Return `True` if `gene_id` (exact or version-stripped) is `D037`-locked."""
        cleaned = _require_non_empty_str(gene_id, "gene_id").strip()
        stripped = strip_ensembl_version(cleaned)
        if cleaned in self.forbidden_gene_ids or stripped in self.forbidden_gene_ids:
            return True
        conf_chroms = frozenset(_normalize_chromosome(c) for c in self.manifest.policy.confirmation_chromosomes)
        chrom = self.gene_chromosomes.get(cleaned) or self.gene_chromosomes.get(stripped)
        if chrom:
            return _normalize_chromosome(chrom) in conf_chroms
        return False

    def filter_gene_ids(self, gene_ids: Sequence[str]) -> tuple[str, ...]:
        """Return eligible gene IDs preserving input order with all `D037`-locked genes removed."""
        if isinstance(gene_ids, (str, bytes)):
            raise ValueError("gene_ids must be a sequence of gene ID strings, not a bare string")
        return tuple(gid for gid in gene_ids if not self.is_gene_forbidden(gid))

    def audit_gene_ids_clean(self, gene_ids: Sequence[str]) -> tuple[str, ...]:
        """Return sorted tuple of any `D037`-locked gene IDs present in `gene_ids` (empty == clean)."""
        if isinstance(gene_ids, (str, bytes)):
            raise ValueError("gene_ids must be a sequence of gene ID strings, not a bare string")
        violations = {gid for gid in gene_ids if self.is_gene_forbidden(gid)}
        return tuple(sorted(violations))

    def allowed_shards(
        self,
        store_root: str | Path,
        *,
        allowed_roles: frozenset[SplitRole],
        mode: SplitGuardMode = "train",
    ) -> tuple[StoreShardRecord, ...]:
        """Return `StoreShardRecord` entries from `store_root` strictly permitted under `(allowed_roles, mode)`."""
        self.assert_roles_allowed(allowed_roles, mode=mode)
        shards = iter_split_shards(store_root, allowed_roles=allowed_roles)
        assignments_by_sample = {a.sample_id: a.role for a in self.manifest.assignments}
        for shard in shards:
            if shard.role not in allowed_roles:
                raise ValueError(
                    f"Shard {shard.shard_id!r} role {shard.role!r} not in allowed_roles={sorted(allowed_roles)}"
                )
            manifest_role = assignments_by_sample.get(shard.sample_id)
            if manifest_role is not None and (manifest_role != shard.role or manifest_role not in allowed_roles):
                raise ValueError(
                    f"Shard {shard.shard_id!r} role {shard.role!r} disagrees with manifest role {manifest_role!r}"
                )
        return shards
