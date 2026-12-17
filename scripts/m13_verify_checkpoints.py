#!/usr/bin/env python3
"""M13 Stage 2-A D037/D038 open-weight license audit, live HF metadata verifier, and Colab GPU helper (`M13-T4`).

Verifies:
  1. `OpenWeightLicenseRegistry` admits `google/cellgemma-e4b` (`apache-2.0`) and
     `johahi/flashzoi-replicate-0` (`mit`), and unconditionally rejects eval-only models
     (`alphagenome`, `alphagenome_atlas`, `alphagenome_2`, `alphafold3`) and
     `allow_training_on_eval_only_outputs=True`.
  2. Unless `--offline` is set, queries live HuggingFace Hub JSON metadata via
     `verify_hf_checkpoint_metadata` (stdlib `urllib.request`, zero HF package dependencies)
     recording ungated status, verified open-weight license, safetensors size, and architecture.
  3. Provides a bounded 1-step Colab GPU (H100/A100) real-weight verification snippet
     (`--print-colab-snippet`) and JSON merge helper (`--record-colab-json`) for `M13-C4`.
  4. Merges `checkpoint_verification` (and optionally `colab_gpu_verification`) into `--output`
     JSON while preserving all existing report sections (e.g., `smoke_train`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
_REPO_SRC = str(_REPO_ROOT / "src")
if _REPO_SRC not in sys.path:
    sys.path.insert(0, _REPO_SRC)

from read2iso.stage2.guards import (  # noqa: E402
    APPROVED_OPEN_WEIGHT_LICENSES,
    STAGE2_SCHEMA_VERSION,
    CheckpointMetadataReport,
    OpenWeightLicenseRegistry,
    verify_hf_checkpoint_metadata,
)

DEFAULT_CONFIG_PATH = Path("configs/m13_stage2a.toml")
_EXPECTED_BACKBONE_LICENSES: dict[str, str] = {
    "google/cellgemma-e4b": "apache-2.0",
    "johahi/flashzoi-replicate-0": "mit",
}
_GIB = float(1024**3)


def _resolve_repo_path(raw_path: str | Path) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return _REPO_ROOT / path


def _load_config(config_path: Path) -> dict[str, Any]:
    resolved = _resolve_repo_path(config_path)
    with resolved.open("rb") as handle:
        return tomllib.load(handle)


def _merge_and_write_report(
    output_path: Path,
    updates: Mapping[str, Any],
) -> dict[str, Any]:
    existing: dict[str, Any] = {}
    if output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            existing = dict(loaded)

    existing["schema_version"] = STAGE2_SCHEMA_VERSION
    existing["updated_utc"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    for key, value in updates.items():
        existing[key] = value

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(existing, indent=2, sort_keys=True) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=f".{output_path.name}.", suffix=".tmp", dir=str(output_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
        os.replace(tmp_name, output_path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return existing


def _serialize_hf_report(report: CheckpointMetadataReport) -> dict[str, Any]:
    return {
        "model_id": report.model_id,
        "http_status": report.http_status,
        "accessible": report.accessible,
        "gated": report.gated,
        "private": report.private,
        "license_id": report.license_id,
        "eval_only_blocked": report.eval_only_blocked,
        "allowed_for_training": report.allowed_for_training,
        "safetensors_bytes": report.safetensors_bytes,
        "safetensors_gib": round(report.safetensors_bytes / _GIB, 4),
        "architectures": list(report.architectures),
        "transformers_version": report.transformers_version,
        "reason": report.reason,
    }


def verify_registry_policy(
    registry: OpenWeightLicenseRegistry,
    *,
    trans_model_id: str,
    cis_model_id: str,
    eval_only_blocked_models: Sequence[str],
    allow_training_on_eval_only_outputs: bool,
) -> dict[str, Any]:
    """Run deterministic offline `D037`/`D038` policy checks on `OpenWeightLicenseRegistry`."""
    if allow_training_on_eval_only_outputs:
        raise ValueError("D037/D038 violation: allow_training_on_eval_only_outputs must be false.")

    admitted: dict[str, dict[str, Any]] = {}
    for role, model_id in (("trans", trans_model_id), ("cis", cis_model_id)):
        spec = registry.assert_trainable(model_id, allow_training_on_eval_only_outputs=False)
        expected_license = _EXPECTED_BACKBONE_LICENSES.get(model_id)
        if expected_license is not None and spec.license_id.lower() != expected_license:
            raise AssertionError(
                f"Expected license {expected_license!r} for {model_id!r}, got {spec.license_id!r}."
            )
        if spec.license_id.lower() not in APPROVED_OPEN_WEIGHT_LICENSES:
            raise AssertionError(f"License {spec.license_id!r} for {model_id!r} is not in APPROVED_OPEN_WEIGHT_LICENSES.")
        if spec.gated or spec.eval_only:
            raise AssertionError(f"Approved trainable model {model_id!r} must be ungated and non-eval-only.")
        admitted[model_id] = {
            "role": role,
            "license_id": spec.license_id,
            "gated": spec.gated,
            "eval_only": spec.eval_only,
            "source_url": spec.source_url,
            "admitted": True,
        }

    blocked: dict[str, dict[str, Any]] = {}
    for model_id in eval_only_blocked_models:
        is_eval = registry.is_eval_only(model_id)
        if not is_eval:
            raise AssertionError(f"Expected {model_id!r} to be flagged eval-only.")
        try:
            registry.assert_trainable(model_id, allow_training_on_eval_only_outputs=False)
        except ValueError as exc:
            blocked[model_id] = {
                "is_eval_only": True,
                "blocked": True,
                "error": str(exc),
            }
        else:
            raise AssertionError(f"Eval-only model {model_id!r} was not blocked by assert_trainable.")

    # Verify allow_training_on_eval_only_outputs=True is unconditionally blocked even for approved models.
    try:
        registry.assert_trainable(trans_model_id, allow_training_on_eval_only_outputs=True)
    except ValueError as exc:
        override_blocked_error = str(exc)
    else:
        raise AssertionError("Registry failed to block allow_training_on_eval_only_outputs=True.")

    # Verify unknown/unregistered models cannot slip through.
    unregistered_probe = "unknown-org/unregistered-proprietary-model"
    try:
        registry.assert_trainable(unregistered_probe, allow_training_on_eval_only_outputs=False)
    except ValueError as exc:
        unregistered_blocked_error = str(exc)
    else:
        raise AssertionError("Registry failed to reject unregistered model ID.")

    return {
        "passed": True,
        "allow_training_on_eval_only_outputs": False,
        "approved_open_weight_licenses": sorted(APPROVED_OPEN_WEIGHT_LICENSES),
        "admitted_backbones": admitted,
        "eval_only_blocked_models": blocked,
        "eval_only_override_blocked": True,
        "eval_only_override_error": override_blocked_error,
        "unregistered_model_blocked": True,
        "unregistered_model_error": unregistered_blocked_error,
    }


def build_colab_gpu_verification_snippet(
    trans_model_id: str = "google/cellgemma-e4b",
    cis_model_id: str = "johahi/flashzoi-replicate-0",
) -> str:
    """Return a self-contained bounded 1-step Colab GPU (H100/A100) real-weight verification snippet."""
    return f'''"""Bounded 1-step Colab GPU real-weight verification for M13 Stage 2-A (D037/D038)."""
import json
import time
import torch
from transformers import AutoConfig, AutoModel

TRANS_MODEL_ID = {trans_model_id!r}
CIS_MODEL_ID = {cis_model_id!r}

assert torch.cuda.is_available(), "Run this verification on a Colab GPU runtime (A100/H100)."
device = torch.device("cuda")
t0 = time.perf_counter()

# 1. Verify google/cellgemma-e4b config + bounded 1-step forward/backward with rank-4 LoRA residual.
trans_cfg = AutoConfig.from_pretrained(TRANS_MODEL_ID)
trans_model = AutoModel.from_pretrained(TRANS_MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto")
trans_model.requires_grad_(False)
hidden_size = int(getattr(trans_cfg, "hidden_size", getattr(getattr(trans_cfg, "text_config", None), "hidden_size", 2560)))
lora_a = torch.nn.Parameter(torch.randn(4, hidden_size, device=device, dtype=torch.float32) * 0.02)
lora_b = torch.nn.Parameter(torch.zeros(16, 4, device=device, dtype=torch.float32))
dummy_ids = torch.tensor([[1, 2, 3, 4]], device=device, dtype=torch.long)
with torch.no_grad():
    trans_out = trans_model(input_ids=dummy_ids)
pooled = trans_out.last_hidden_state[:, -1, :].float()
z_trans = (pooled @ lora_a.T) @ lora_b.T
loss_trans = (z_trans + 0.1).pow(2).mean()
loss_trans.backward()
trans_grad_nonzero = bool(lora_b.grad is not None and lora_b.grad.abs().max().item() > 0.0)
del trans_model
torch.cuda.empty_cache()

# 2. Verify johahi/flashzoi-replicate-0 real weights + bounded 1-step forward/backward with FiLM gate.
from borzoi_pytorch import Borzoi

cis_model = Borzoi.from_pretrained(CIS_MODEL_ID).to(device=device, dtype=torch.bfloat16)
cis_model.eval()
cis_model.requires_grad_(False)
cis_arch = [type(cis_model).__name__]
dummy_seq = torch.zeros((1, 4, 8192), device=device, dtype=torch.bfloat16)
dummy_seq[:, 0, :] = 1.0
with torch.no_grad():
    cis_emb = cis_model.get_embs_after_crop(dummy_seq)
cis_dim = int(cis_emb.shape[1])
h_cis = cis_emb.float().mean(dim=-1)
film_proj = torch.nn.Linear(16, cis_dim, bias=False, device=device)
torch.nn.init.zeros_(film_proj.weight)
z_probe = torch.randn(1, 16, device=device)
loss_cis = (h_cis * (1.0 + film_proj(z_probe))).pow(2).mean()
loss_cis.backward()
cis_grad_nonzero = bool(film_proj.weight.grad is not None and film_proj.weight.grad.abs().max().item() > 0.0)
del cis_model
torch.cuda.empty_cache()

result = {{
    "passed": bool(trans_grad_nonzero and cis_grad_nonzero),
    "gpu_name": torch.cuda.get_device_name(0),
    "cuda_version": torch.version.cuda,
    "torch_version": torch.__version__,
    "trans_model_id": TRANS_MODEL_ID,
    "trans_architecture": getattr(trans_cfg, "model_type", "unknown"),
    "trans_hidden_size": hidden_size,
    "trans_lora_grad_nonzero": trans_grad_nonzero,
    "cis_model_id": CIS_MODEL_ID,
    "cis_architectures": cis_arch,
    "cis_film_grad_nonzero": cis_grad_nonzero,
    "peak_vram_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
    "elapsed_seconds": round(time.perf_counter() - t0, 3),
}}
print(json.dumps(result, indent=2, sort_keys=True))
'''


def validate_colab_gpu_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a Colab GPU 1-step real-weight verification payload before merging into report JSON."""
    required = ("passed", "gpu_name", "trans_model_id", "cis_model_id")
    missing = [field for field in required if field not in payload]
    if missing:
        raise ValueError(f"Colab GPU verification JSON missing required fields: {missing}")
    if not isinstance(payload["passed"], bool):
        raise ValueError("Colab GPU verification field 'passed' must be a boolean.")
    for str_field in ("gpu_name", "trans_model_id", "cis_model_id"):
        val = payload[str_field]
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Colab GPU verification field {str_field!r} must be a non-empty string.")
    return dict(payload)


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify M13 Stage 2-A D037/D038 open-weight licensing and HuggingFace checkpoint metadata.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to M13 Stage 2-A TOML config (default: configs/m13_stage2a.toml).",
    )
    parser.add_argument("--output", type=Path, default=None, help="Override output report JSON path.")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip live HuggingFace Hub metadata HTTP requests and run registry policy checks only.",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Override HTTP timeout in seconds for HuggingFace metadata queries.",
    )
    parser.add_argument(
        "--print-colab-snippet",
        action="store_true",
        help="Print a bounded 1-step Colab GPU real-weight verification snippet and exit.",
    )
    parser.add_argument(
        "--record-colab-json",
        type=Path,
        default=None,
        help="Optional path to a Colab GPU verification JSON result to validate and merge into --output.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    cfg = _load_config(args.config)
    paths_cfg = cfg["paths"]
    gov_cfg = cfg["governance"]
    ckpt_cfg = cfg.get("checkpoint_verification", {})

    trans_model_id = str(gov_cfg["trans_model_id"])
    cis_model_id = str(gov_cfg["cis_model_id"])
    eval_only_blocked = [str(item) for item in gov_cfg["eval_only_blocked_models"]]
    allow_eval_only = bool(gov_cfg["allow_training_on_eval_only_outputs"])

    if args.print_colab_snippet:
        print(build_colab_gpu_verification_snippet(trans_model_id=trans_model_id, cis_model_id=cis_model_id))
        return 0

    output_path = args.output if args.output is not None else _resolve_repo_path(paths_cfg["report_path"])
    timeout_seconds = float(args.timeout) if args.timeout is not None else float(ckpt_cfg.get("timeout_seconds", 15.0))

    registry = OpenWeightLicenseRegistry()
    policy_summary = verify_registry_policy(
        registry,
        trans_model_id=trans_model_id,
        cis_model_id=cis_model_id,
        eval_only_blocked_models=eval_only_blocked,
        allow_training_on_eval_only_outputs=allow_eval_only,
    )

    hf_metadata: dict[str, dict[str, Any]] = {}
    live_hf_checked = not bool(args.offline)
    if live_hf_checked:
        for model_id in (trans_model_id, cis_model_id):
            report = verify_hf_checkpoint_metadata(
                model_id,
                timeout_seconds=timeout_seconds,
                registry=registry,
            )
            serialized = _serialize_hf_report(report)
            hf_metadata[model_id] = serialized
            if not report.accessible:
                raise RuntimeError(f"HF metadata unavailable for {model_id!r}: http={report.http_status}, reason={report.reason}")
            if report.gated or report.private:
                raise AssertionError(f"HF checkpoint {model_id!r} must be ungated and public: gated={report.gated}, private={report.private}")
            if report.eval_only_blocked or not report.allowed_for_training:
                raise AssertionError(
                    f"HF checkpoint {model_id!r} failed open-weight training eligibility: "
                    f"license={report.license_id}, reason={report.reason}"
                )
            expected_license = _EXPECTED_BACKBONE_LICENSES.get(model_id)
            if expected_license is not None and (report.license_id or "").lower() != expected_license:
                raise AssertionError(
                    f"HF checkpoint {model_id!r} license mismatch: expected {expected_license!r}, got {report.license_id!r}"
                )

    checkpoint_section: dict[str, Any] = {
        "passed": True,
        "config_path": str(args.config),
        "offline": bool(args.offline),
        "live_hf_checked": live_hf_checked,
        "registry_policy": policy_summary,
        "hf_metadata": hf_metadata,
    }

    updates: dict[str, Any] = {"checkpoint_verification": checkpoint_section}
    if args.record_colab_json is not None:
        colab_raw = json.loads(args.record_colab_json.read_text(encoding="utf-8"))
        if not isinstance(colab_raw, Mapping):
            raise ValueError("--record-colab-json must contain a JSON object.")
        updates["colab_gpu_verification"] = validate_colab_gpu_payload(colab_raw)

    _merge_and_write_report(output_path, updates)

    print(
        json.dumps(
            {
                "passed": True,
                "output": str(output_path),
                "offline": bool(args.offline),
                "admitted": sorted(policy_summary["admitted_backbones"].keys()),
                "blocked": sorted(policy_summary["eval_only_blocked_models"].keys()),
                "hf_checked": sorted(hf_metadata.keys()),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
