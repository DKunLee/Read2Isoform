"""Open-weight `IsoGemma-CisTrans` backbones behind strict `D037`/`D038` licensing guards (`M13-T2`).

Implements:
  1. `LoRAConfig` / `LoRALinear`: frozen linear base projection augmented with zero-initialized `B`
     low-rank residual adapters `(alpha / rank) * B(A(x))`.
  2. `TransBackboneConfig` / `CellGemmaLoRABackbone`: open-weight `google/cellgemma-e4b` (`Apache 2.0`)
     LoRA `trans` backbone emitting residual perturbation state `z_trans(c, p)` with exact control
     preservation (`z_trans(c, ctrl) == 0` identically). Supports `"compact_proxy"` (pure PyTorch,
     CPU `float64` & Apple Silicon MPS `float32`) and `"pretrained_hf"` (lazy-imported HF model).
  3. `FiLMModulation`, `CisTrunkConfig`, `CisTrunkOutput`, and `FiLMCisJunctionTrunk`: open-weight
     `johahi/flashzoi-replicate-0` (`MIT`) / PyTorch-native identity-initialized FiLM-conditioned
     2D Donor-Acceptor Junction Attention preserving exact per-site odd/even separation under
     arbitrary `0 <-> 1` site-label subset swaps and exact `(m, m') <-> (m', m)` pair symmetry.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from read2iso.stage2.guards import OpenWeightLicenseRegistry, assert_trainable_backbone_allowed

TransBackboneMode = Literal["compact_proxy", "pretrained_hf"]
CisTrunkMode = Literal["compact_proxy", "flashzoi_hf"]

__all__ = [
    "CellGemmaLoRABackbone",
    "CisTrunkConfig",
    "CisTrunkMode",
    "CisTrunkOutput",
    "FiLMCisJunctionTrunk",
    "FiLMModulation",
    "LoRAConfig",
    "LoRALinear",
    "TransBackboneConfig",
    "TransBackboneMode",
]


def _validate_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}")


def _validate_non_bool_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")


def _validate_finite_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _align_cond_to_hidden(cond: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Broadcast conditioning tensor `cond` of shape `(..., D)` to align with `target`."""
    if cond.ndim == target.ndim or cond.ndim == 1:
        return cond
    if cond.ndim < target.ndim:
        prefix = cond.shape[:-1]
        if target.shape[: len(prefix)] == prefix:
            extra_dims = target.ndim - cond.ndim
            return cond.reshape(*prefix, *((1,) * extra_dims), cond.shape[-1])
    return cond


def _pseudo_huber_even(x: torch.Tensor) -> torch.Tensor:
    """Smooth, strictly even, globally 1-Lipschitz magnitude proxy `sqrt(x^2 + 1) - 1`."""
    return torch.sqrt(x * x + 1.0) - 1.0


def _symmetric_log_distance(d: torch.Tensor) -> torch.Tensor:
    """Smooth, strictly even log-distance `0.5 * log(1 + d^2)` safe at `d == 0`."""
    return 0.5 * torch.log1p(d * d)


class _RMSNorm(nn.Module):
    """Smooth RMS normalization with frozen unit scale."""

    def __init__(self, hidden_dim: int, *, eps: float = 1e-6, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(hidden_dim, dtype=dtype), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


@dataclass(frozen=True)
class LoRAConfig:
    """Rank-`r` LoRA adapter hyperparameters.

    Invariants:
        - `rank >= 1`, `alpha > 0.0`, `0.0 <= dropout < 1.0`.
        - `target_modules` is non-empty.
    """

    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    def __post_init__(self) -> None:
        _validate_positive_int(self.rank, "rank")
        alpha = _validate_finite_float(self.alpha, "alpha")
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0.0, got {self.alpha!r}")
        dropout = _validate_finite_float(self.dropout, "dropout")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout!r}")
        if (
            not isinstance(self.target_modules, tuple)
            or len(self.target_modules) == 0
            or any(not isinstance(m, str) or not m.strip() for m in self.target_modules)
        ):
            raise ValueError(f"target_modules must be a non-empty tuple of non-empty strings, got {self.target_modules!r}")


class LoRALinear(nn.Module):
    """Frozen linear projection augmented with trainable low-rank residual `(alpha / rank) * B(A(x))`.

    Guarantees:
        - `base_linear` parameters have `requires_grad == False`.
        - `lora_b` is initialized to exact zeros so `LoRALinear(x) == base_linear(x)` at init.
    """

    base_linear: nn.Linear
    lora_a: nn.Parameter
    lora_b: nn.Parameter
    scaling: float

    def __init__(
        self,
        base_linear: nn.Linear,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(base_linear, nn.Linear):
            raise TypeError(f"base_linear must be an nn.Linear instance, got {type(base_linear).__name__}")
        _validate_positive_int(rank, "rank")
        alpha_val = _validate_finite_float(alpha, "alpha")
        if alpha_val <= 0.0:
            raise ValueError(f"alpha must be > 0.0, got {alpha!r}")
        dropout_val = _validate_finite_float(dropout, "dropout")
        if not (0.0 <= dropout_val < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {dropout!r}")
        if seed is not None:
            _validate_non_bool_int(seed, "seed")

        for param in base_linear.parameters():
            param.requires_grad_(False)
        self.base_linear = base_linear
        self.scaling = alpha_val / float(rank)
        self._dropout: nn.Module = nn.Dropout(p=dropout_val) if dropout_val > 0.0 else nn.Identity()

        device = base_linear.weight.device
        dtype = base_linear.weight.dtype
        in_features = base_linear.in_features
        out_features = base_linear.out_features

        a_init = torch.empty((rank, in_features), dtype=dtype)
        if seed is not None:
            generator = torch.Generator(device="cpu").manual_seed(seed)
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0), generator=generator)
        else:
            nn.init.kaiming_uniform_(a_init, a=math.sqrt(5.0))
        self.lora_a = nn.Parameter(a_init.to(device=device, dtype=dtype), requires_grad=True)
        self.lora_b = nn.Parameter(
            torch.zeros((out_features, rank), device=device, dtype=dtype),
            requires_grad=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_linear(x)
        lora_hidden = F.linear(self._dropout(x), self.lora_a)
        lora_delta = F.linear(lora_hidden, self.lora_b) * self.scaling
        return base_out + lora_delta


class _CompactGemmaBlock(nn.Module):
    """Frozen-base Gemma-style residual MLP block augmented with `LoRALinear` adapters."""

    def __init__(
        self,
        hidden_dim: int,
        lora: LoRAConfig,
        *,
        seed: int,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.norm = _RMSNorm(hidden_dim, eps=1e-6, dtype=dtype)
        base_up = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        base_down = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.up_proj = LoRALinear(
            base_up,
            rank=lora.rank,
            alpha=lora.alpha,
            dropout=lora.dropout,
            seed=seed + 1,
        )
        self.down_proj = LoRALinear(
            base_down,
            rank=lora.rank,
            alpha=lora.alpha,
            dropout=lora.dropout,
            seed=seed + 2,
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        u = self.norm(h)
        u = F.gelu(self.up_proj(u), approximate="tanh")
        return h + self.down_proj(u)


def _inject_lora_adapters(root: nn.Module, lora: LoRAConfig, *, seed: int) -> int:
    """Replace matching `nn.Linear` submodules inside `root` with frozen-base `LoRALinear` adapters."""
    target_names = frozenset(lora.target_modules)
    targets: list[tuple[nn.Module, str, nn.Linear]] = []
    for parent in root.modules():
        for child_name, child_module in parent.named_children():
            if child_name in target_names and isinstance(child_module, nn.Linear):
                targets.append((parent, child_name, child_module))

    for idx, (parent, child_name, child_linear) in enumerate(targets):
        wrapped = LoRALinear(
            child_linear,
            rank=lora.rank,
            alpha=lora.alpha,
            dropout=lora.dropout,
            seed=seed + idx + 1,
        )
        setattr(parent, child_name, wrapped)
    return len(targets)


@dataclass(frozen=True)
class TransBackboneConfig:
    """Configuration for `CellGemmaLoRABackbone` (`google/cellgemma-e4b`, Apache 2.0)."""

    model_id: str = "google/cellgemma-e4b"
    mode: TransBackboneMode = "compact_proxy"
    state_dim: int = 32
    pert_dim: int = 16
    hidden_dim: int = 64
    z_trans_dim: int = 32
    n_layers: int = 2
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    seed: int = 42
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError(f"model_id must be a non-empty string, got {self.model_id!r}")
        if self.mode not in ("compact_proxy", "pretrained_hf"):
            raise ValueError(f"mode must be 'compact_proxy' or 'pretrained_hf', got {self.mode!r}")
        _validate_positive_int(self.state_dim, "state_dim")
        _validate_positive_int(self.pert_dim, "pert_dim")
        _validate_positive_int(self.hidden_dim, "hidden_dim")
        _validate_positive_int(self.z_trans_dim, "z_trans_dim")
        _validate_positive_int(self.n_layers, "n_layers")
        if not isinstance(self.lora, LoRAConfig):
            raise TypeError(f"lora must be a LoRAConfig instance, got {type(self.lora).__name__}")
        _validate_non_bool_int(self.seed, "seed")
        if not isinstance(self.allow_training_on_eval_only_outputs, bool):
            raise TypeError(
                "allow_training_on_eval_only_outputs must be a bool, "
                f"got {type(self.allow_training_on_eval_only_outputs).__name__}"
            )


class CellGemmaLoRABackbone(nn.Module):
    """Open-weight `CellGemma` LoRA `trans` perturbation backbone predicting residual `z_trans(c, p)`.

    Guarantees:
        - Calls `assert_trainable_backbone_allowed` on `config.model_id` during `__init__`.
        - Base backbone weights remain frozen (`requires_grad == False`); only LoRA adapters and
          residual trans projector weights are trainable.
        - `forward(c, p, control_pert_embedding=p)` returns exact zeros (`max |z_trans| == 0.0`)
          regardless of weights (exact control baseline preservation).
    """

    config: TransBackboneConfig

    def __init__(
        self,
        config: TransBackboneConfig | None = None,
        *,
        registry: OpenWeightLicenseRegistry | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else TransBackboneConfig()
        if not isinstance(cfg, TransBackboneConfig):
            raise TypeError(f"config must be a TransBackboneConfig instance, got {type(cfg).__name__}")

        self.license_spec = assert_trainable_backbone_allowed(
            cfg.model_id,
            registry=registry,
            allow_training_on_eval_only_outputs=cfg.allow_training_on_eval_only_outputs,
        )
        self.config = cfg
        target_dtype = dtype if dtype is not None else torch.float32

        self._hf_model: nn.Module | None = None
        self._hf_input_proj: nn.Linear | None = None
        self._compact_in_proj: LoRALinear | None = None
        self._compact_blocks: nn.ModuleList | None = None
        self._compact_norm: _RMSNorm | None = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            if cfg.mode == "compact_proxy":
                base_in = nn.Linear(cfg.state_dim + cfg.pert_dim, cfg.hidden_dim, bias=True, dtype=target_dtype)
                self._compact_in_proj = LoRALinear(
                    base_in,
                    rank=cfg.lora.rank,
                    alpha=cfg.lora.alpha,
                    dropout=cfg.lora.dropout,
                    seed=cfg.seed + 1,
                )
                self._compact_blocks = nn.ModuleList(
                    [
                        _CompactGemmaBlock(
                            cfg.hidden_dim,
                            cfg.lora,
                            seed=cfg.seed + 100 * (layer_idx + 1),
                            dtype=target_dtype,
                        )
                        for layer_idx in range(cfg.n_layers)
                    ]
                )
                self._compact_norm = _RMSNorm(cfg.hidden_dim, eps=1e-6, dtype=target_dtype)
                proj_in_dim = cfg.hidden_dim
            else:
                proj_in_dim = self._init_pretrained_hf(cfg, target_dtype=target_dtype)

            self.residual_projector = nn.Linear(proj_in_dim, cfg.z_trans_dim, bias=False, dtype=target_dtype)

    def _init_pretrained_hf(self, cfg: TransBackboneConfig, *, target_dtype: torch.dtype) -> int:
        try:
            import transformers
        except ImportError as exc:
            raise ImportError(
                "CellGemmaLoRABackbone(mode='pretrained_hf') requires `transformers`. "
                "Install it in the GPU/Colab runtime, or use mode='compact_proxy' for lean local execution."
            ) from exc

        try:
            loaded = transformers.AutoModel.from_pretrained(cfg.model_id, torch_dtype=target_dtype)
        except Exception:
            loaded = transformers.AutoModelForCausalLM.from_pretrained(cfg.model_id, torch_dtype=target_dtype)

        core: nn.Module = loaded
        if hasattr(loaded, "language_model") and isinstance(loaded.language_model, nn.Module):
            core = loaded.language_model
        elif hasattr(loaded, "model") and isinstance(loaded.model, nn.Module):
            inner = loaded.model
            if hasattr(inner, "language_model") and isinstance(inner.language_model, nn.Module):
                core = inner.language_model
            else:
                core = inner

        for param in core.parameters():
            param.requires_grad_(False)

        n_wrapped = _inject_lora_adapters(core, cfg.lora, seed=cfg.seed)
        if n_wrapped == 0:
            raise ValueError(
                f"No nn.Linear modules matched lora.target_modules={cfg.lora.target_modules!r} "
                f"inside HuggingFace model {cfg.model_id!r}."
            )

        hf_config: Any = getattr(core, "config", getattr(loaded, "config", None))
        text_config: Any = getattr(hf_config, "text_config", hf_config)
        hf_hidden_dim = getattr(text_config, "hidden_size", None)
        if not isinstance(hf_hidden_dim, int) or hf_hidden_dim < 1:
            raise ValueError(f"Could not determine hidden_size from HuggingFace model {cfg.model_id!r}.")

        input_proj = nn.Linear(cfg.state_dim + cfg.pert_dim, hf_hidden_dim, bias=False, dtype=target_dtype)
        for param in input_proj.parameters():
            param.requires_grad_(False)

        self._hf_model = core
        self._hf_input_proj = input_proj
        return hf_hidden_dim

    def _encode(self, cell_state: torch.Tensor, pert_embedding: torch.Tensor) -> torch.Tensor:
        joint = torch.cat((cell_state, pert_embedding), dim=-1)
        if self.config.mode == "compact_proxy":
            assert self._compact_in_proj is not None
            assert self._compact_blocks is not None
            assert self._compact_norm is not None
            h = self._compact_in_proj(joint)
            for block in self._compact_blocks:
                h = block(h)
            return self._compact_norm(h)

        assert self._hf_model is not None
        assert self._hf_input_proj is not None
        lead_shape = joint.shape[:-1]
        flat_joint = joint.reshape(-1, joint.shape[-1])
        inputs_embeds = self._hf_input_proj(flat_joint).unsqueeze(1)
        outputs = self._hf_model(
            inputs_embeds=inputs_embeds,
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        if hasattr(outputs, "last_hidden_state") and outputs.last_hidden_state is not None:
            hidden = outputs.last_hidden_state[:, 0, :]
        else:
            hidden = outputs.hidden_states[-1][:, 0, :]
        return hidden.reshape(*lead_shape, hidden.shape[-1])

    def forward(
        self,
        cell_state: torch.Tensor,
        pert_embedding: torch.Tensor,
        *,
        control_pert_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute residual perturbation trans-state `z_trans(c, p)` of shape `(..., z_trans_dim)`."""
        if cell_state.ndim < 1 or cell_state.shape[-1] != self.config.state_dim:
            raise ValueError(
                f"cell_state must have shape (..., {self.config.state_dim}), got {tuple(cell_state.shape)}"
            )
        if pert_embedding.ndim < 1 or pert_embedding.shape[-1] != self.config.pert_dim:
            raise ValueError(
                f"pert_embedding must have shape (..., {self.config.pert_dim}), got {tuple(pert_embedding.shape)}"
            )

        ctrl_emb = torch.zeros_like(pert_embedding) if control_pert_embedding is None else control_pert_embedding
        if ctrl_emb.ndim < 1 or ctrl_emb.shape[-1] != self.config.pert_dim:
            raise ValueError(
                f"control_pert_embedding must have shape (..., {self.config.pert_dim}), got {tuple(ctrl_emb.shape)}"
            )

        try:
            lead_shape = torch.broadcast_shapes(
                cell_state.shape[:-1],
                pert_embedding.shape[:-1],
                ctrl_emb.shape[:-1],
            )
        except RuntimeError as exc:
            raise ValueError(
                f"Incompatible leading shapes for cell_state={tuple(cell_state.shape)}, "
                f"pert_embedding={tuple(pert_embedding.shape)}, "
                f"control_pert_embedding={tuple(ctrl_emb.shape)}"
            ) from exc

        c_exp = cell_state.expand(*lead_shape, self.config.state_dim)
        p_exp = pert_embedding.expand(*lead_shape, self.config.pert_dim)
        ctrl_exp = ctrl_emb.expand(*lead_shape, self.config.pert_dim)

        if self.training and self.config.lora.dropout > 0.0:
            if c_exp.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
                mps_state = torch.mps.get_rng_state()
                h_pert = self._encode(c_exp, p_exp)
                torch.mps.set_rng_state(mps_state)
                h_ctrl = self._encode(c_exp, ctrl_exp)
            else:
                devices = [c_exp.device] if c_exp.device.type == "cuda" else []
                with torch.random.fork_rng(devices=devices):
                    h_pert = self._encode(c_exp, p_exp)
                h_ctrl = self._encode(c_exp, ctrl_exp)
        else:
            h_pert = self._encode(c_exp, p_exp)
            h_ctrl = self._encode(c_exp, ctrl_exp)

        return self.residual_projector(h_pert - h_ctrl)

    def trainable_parameters(self) -> tuple[nn.Parameter, ...]:
        """Return tuple of trainable parameters (LoRA adapters + residual trans projector)."""
        return tuple(param for param in self.parameters() if param.requires_grad)

    def frozen_parameter_count(self) -> int:
        """Return total number of frozen base-model scalar parameters."""
        return sum(param.numel() for param in self.parameters() if not param.requires_grad)

    def trainable_parameter_count(self) -> int:
        """Return total number of trainable scalar parameters."""
        return sum(param.numel() for param in self.parameters() if param.requires_grad)


class FiLMModulation(nn.Module):
    """Identity-initialized Feature-wise Linear Modulation `(1 + delta_gamma(z)) * h + beta(z)`.

    Guarantees:
        - Final projection layer is initialized to zeros so `FiLMModulation(h, z) == h` at init.
        - `FiLMModulation(h, zeros_like(z)) == h` identically when `bias=False`.
    """

    hidden_dim: int
    cond_dim: int

    def __init__(
        self,
        hidden_dim: int,
        cond_dim: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        _validate_positive_int(hidden_dim, "hidden_dim")
        _validate_positive_int(cond_dim, "cond_dim")
        self.hidden_dim = hidden_dim
        self.cond_dim = cond_dim
        self.proj = nn.Linear(cond_dim, 2 * hidden_dim, bias=False, dtype=dtype)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor, z_trans: torch.Tensor) -> torch.Tensor:
        if h.ndim < 1 or h.shape[-1] != self.hidden_dim:
            raise ValueError(f"h must have shape (..., {self.hidden_dim}), got {tuple(h.shape)}")
        if z_trans.ndim < 1 or z_trans.shape[-1] != self.cond_dim:
            raise ValueError(f"z_trans must have shape (..., {self.cond_dim}), got {tuple(z_trans.shape)}")
        params = self.proj(z_trans)
        delta_gamma, beta = params.chunk(2, dim=-1)
        delta_gamma = _align_cond_to_hidden(delta_gamma, h)
        beta = _align_cond_to_hidden(beta, h)
        return (1.0 + delta_gamma) * h + beta


class _ChoiceFiLMBlock(nn.Module):
    """Weight-tied per-choice residual FiLM block."""

    def __init__(self, hidden_dim: int, z_trans_dim: int, *, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.film = FiLMModulation(hidden_dim, z_trans_dim, dtype=dtype)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)

    def forward(self, h: torch.Tensor, z_trans: torch.Tensor) -> torch.Tensor:
        u = self.film(self.norm(h), z_trans)
        return h + self.fc2(F.gelu(self.fc1(u), approximate="tanh"))


class _SymmetryJunctionLayer(nn.Module):
    """FiLM-conditioned 2D Donor-Acceptor Junction Attention preserving exact per-site odd/even streams."""

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int,
        z_trans_dim: int,
        *,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads

        self.even_attn_norm = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.o_proj = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.pair_bias_proj = nn.Linear(2, n_heads, bias=True, dtype=dtype)

        self.even_film = FiLMModulation(hidden_dim, z_trans_dim, dtype=dtype)
        self.even_ffn_norm = nn.LayerNorm(hidden_dim, dtype=dtype)
        self.even_ffn1 = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.even_ffn2 = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        self.odd_mag_to_even = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)

        self.odd_film_scale = nn.Linear(z_trans_dim, hidden_dim, bias=False, dtype=dtype)
        nn.init.zeros_(self.odd_film_scale.weight)
        self.odd_even_gate = nn.Linear(hidden_dim, hidden_dim, bias=True, dtype=dtype)
        nn.init.zeros_(self.odd_even_gate.weight)
        nn.init.zeros_(self.odd_even_gate.bias)
        self.odd_in = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype)
        self.odd_out = nn.Linear(hidden_dim, hidden_dim, bias=False, dtype=dtype)

    def forward(
        self,
        h_odd: torch.Tensor,
        h_even: torch.Tensor,
        z_trans: torch.Tensor,
        pair_bias_features: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_sites = h_even.shape[0]
        even_norm = self.even_attn_norm(h_even)

        q = self.q_proj(even_norm).reshape(n_sites, self.n_heads, self.head_dim).transpose(0, 1)
        k = self.k_proj(even_norm).reshape(n_sites, self.n_heads, self.head_dim).transpose(0, 1)
        v = self.v_proj(even_norm).reshape(n_sites, self.n_heads, self.head_dim).transpose(0, 1)

        scale = 1.0 / math.sqrt(float(self.head_dim))
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale
        pair_bias = self.pair_bias_proj(pair_bias_features).permute(2, 0, 1)
        attn_weights = torch.softmax(attn_logits + pair_bias, dim=-1)
        attn_out = torch.matmul(attn_weights, v).transpose(0, 1).reshape(n_sites, self.hidden_dim)

        h_even = h_even + self.o_proj(attn_out)
        h_even = h_even + self.odd_mag_to_even(_pseudo_huber_even(h_odd))
        h_even = self.even_film(h_even, z_trans)
        ffn_in = self.even_ffn_norm(h_even)
        h_even = h_even + self.even_ffn2(F.gelu(self.even_ffn1(ffn_in), approximate="tanh"))

        gamma_odd = 1.0 + self.odd_film_scale(z_trans)
        gate_even = 2.0 * torch.sigmoid(self.odd_even_gate(h_even))
        odd_res = self.odd_out(torch.tanh(self.odd_in(h_odd)))
        h_odd = gamma_odd * (gate_even * h_odd + odd_res)
        return h_odd, h_even


@dataclass(frozen=True)
class CisTrunkConfig:
    """Configuration for `FiLMCisJunctionTrunk` (`johahi/flashzoi-replicate-0`, MIT)."""

    model_id: str = "johahi/flashzoi-replicate-0"
    mode: CisTrunkMode = "compact_proxy"
    cis_in_dim: int = 32
    hidden_dim: int = 64
    n_layers: int = 2
    n_heads: int = 4
    z_trans_dim: int = 32
    seed: int = 42
    allow_training_on_eval_only_outputs: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError(f"model_id must be a non-empty string, got {self.model_id!r}")
        if self.mode not in ("compact_proxy", "flashzoi_hf"):
            raise ValueError(f"mode must be 'compact_proxy' or 'flashzoi_hf', got {self.mode!r}")
        _validate_positive_int(self.cis_in_dim, "cis_in_dim")
        _validate_positive_int(self.hidden_dim, "hidden_dim")
        _validate_positive_int(self.n_layers, "n_layers")
        _validate_positive_int(self.n_heads, "n_heads")
        if self.hidden_dim % self.n_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by n_heads ({self.n_heads})"
            )
        _validate_positive_int(self.z_trans_dim, "z_trans_dim")
        _validate_non_bool_int(self.seed, "seed")
        if not isinstance(self.allow_training_on_eval_only_outputs, bool):
            raise TypeError(
                "allow_training_on_eval_only_outputs must be a bool, "
                f"got {type(self.allow_training_on_eval_only_outputs).__name__}"
            )


@dataclass(frozen=True)
class CisTrunkOutput:
    """Symmetry-decomposed site, pair, and gene representations emitted by `FiLMCisJunctionTrunk`.

    Symmetry invariants under `0 <-> 1` label swap at any subset of sites `S`:
        - `delta_e[m]` flips sign (`-> -delta_e[m]`) for `m in S` and is unchanged for `m not in S`.
        - `mean_e[m]` is invariant for all `m`.
        - `pair_context[p]` is invariant under `0 <-> 1` swaps AND symmetric under `(m, m') <-> (m', m)`.
        - `gene_summary` is invariant under all `0 <-> 1` swaps and site permutations.
    """

    delta_e: torch.Tensor
    mean_e: torch.Tensor
    pair_context: torch.Tensor
    gene_summary: torch.Tensor


class FiLMCisJunctionTrunk(nn.Module):
    """FiLM-conditioned open-weight `cis` trunk + 2D Donor-Acceptor Junction Attention.

    Guarantees:
        - Calls `assert_trainable_backbone_allowed` on `config.model_id` during `__init__`.
        - Encodes `choice0_features` and `choice1_features` with weight-tied FiLM blocks,
          routes 2D junction self-attention strictly through swap-invariant `mean_e` + symmetric
          pair-distance biases, and modulates `delta_e` exclusively via multiplicative even gates
          so `< 1e-12` swap equivariance holds identically in `float64`.
        - Handles `M_sites == 0` (isoform-only genes) cleanly without error.
    """

    config: CisTrunkConfig

    def __init__(
        self,
        config: CisTrunkConfig | None = None,
        *,
        registry: OpenWeightLicenseRegistry | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        cfg = config if config is not None else CisTrunkConfig()
        if not isinstance(cfg, CisTrunkConfig):
            raise TypeError(f"config must be a CisTrunkConfig instance, got {type(cfg).__name__}")

        self.license_spec = assert_trainable_backbone_allowed(
            cfg.model_id,
            registry=registry,
            allow_training_on_eval_only_outputs=cfg.allow_training_on_eval_only_outputs,
        )
        self.config = cfg
        target_dtype = dtype if dtype is not None else torch.float32

        self._flashzoi_backbone: nn.Module | None = None
        self._flashzoi_proj: nn.Linear | None = None

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(cfg.seed)
            if cfg.mode == "flashzoi_hf":
                self._init_flashzoi_hf(cfg, target_dtype=target_dtype)

            self.choice_in_proj = nn.Linear(cfg.cis_in_dim, cfg.hidden_dim, bias=True, dtype=target_dtype)
            self.choice_blocks = nn.ModuleList(
                [_ChoiceFiLMBlock(cfg.hidden_dim, cfg.z_trans_dim, dtype=target_dtype) for _ in range(cfg.n_layers)]
            )
            self.junction_layers = nn.ModuleList(
                [
                    _SymmetryJunctionLayer(
                        cfg.hidden_dim,
                        cfg.n_heads,
                        cfg.z_trans_dim,
                        dtype=target_dtype,
                    )
                    for _ in range(cfg.n_layers)
                ]
            )
            self.pair_fc1 = nn.Linear(4 * cfg.hidden_dim + 1, cfg.hidden_dim, bias=True, dtype=target_dtype)
            self.pair_fc2 = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=True, dtype=target_dtype)
            self.pair_film = FiLMModulation(cfg.hidden_dim, cfg.z_trans_dim, dtype=target_dtype)

            self.gene_pool_fc1 = nn.Linear(2 * cfg.hidden_dim, cfg.hidden_dim, bias=True, dtype=target_dtype)
            self.gene_pool_fc2 = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=True, dtype=target_dtype)
            self.gene_film = FiLMModulation(cfg.hidden_dim, cfg.z_trans_dim, dtype=target_dtype)
            self.empty_gene_embedding = nn.Parameter(
                torch.randn(cfg.hidden_dim, dtype=target_dtype) * 0.02,
                requires_grad=True,
            )

    def _init_flashzoi_hf(self, cfg: CisTrunkConfig, *, target_dtype: torch.dtype) -> None:
        try:
            from borzoi_pytorch import Borzoi
        except ImportError as exc:
            raise ImportError(
                "FiLMCisJunctionTrunk(mode='flashzoi_hf') requires `borzoi-pytorch`. "
                "Install it in the GPU/Colab runtime, or use mode='compact_proxy' for lean local execution."
            ) from exc

        backbone = Borzoi.from_pretrained(cfg.model_id)
        backbone = backbone.to(dtype=target_dtype)
        flashzoi_dim = int(getattr(getattr(backbone, "config", None), "dim", 1536))
        self._flashzoi_backbone = backbone
        self._flashzoi_proj = nn.Linear(flashzoi_dim, cfg.hidden_dim, bias=True, dtype=target_dtype)

    def _encode_choice(self, choice_features: torch.Tensor, z_trans: torch.Tensor) -> torch.Tensor:
        if choice_features.ndim == 3:
            if self._flashzoi_backbone is None or self._flashzoi_proj is None:
                raise ValueError(
                    "3D sequence features (M, C, L) are only supported in mode='flashzoi_hf'; "
                    f"got shape {tuple(choice_features.shape)} in mode={self.config.mode!r}"
                )
            if hasattr(self._flashzoi_backbone, "get_embs_after_crop"):
                emb = self._flashzoi_backbone.get_embs_after_crop(choice_features)
            else:
                emb = self._flashzoi_backbone(choice_features)
            if isinstance(emb, tuple):
                emb = emb[0]
            if emb.ndim == 3:
                emb = emb.mean(dim=-1)
            h = self._flashzoi_proj(emb)
        else:
            h = self.choice_in_proj(choice_features)

        for block in self.choice_blocks:
            h = block(h, z_trans)
        return h

    @staticmethod
    def _validate_active_pairs(
        n_sites: int,
        active_pairs: Sequence[tuple[int, int]],
    ) -> list[tuple[int, int]]:
        validated: list[tuple[int, int]] = []
        for pair in active_pairs:
            if len(pair) != 2:
                raise ValueError(f"Each active pair must be a 2-tuple (m, m'), got {pair!r}")
            m0, m1 = pair
            valid_m0 = not isinstance(m0, bool) and isinstance(m0, int) and 0 <= m0 < n_sites
            valid_m1 = not isinstance(m1, bool) and isinstance(m1, int) and 0 <= m1 < n_sites
            if not (valid_m0 and valid_m1):
                raise ValueError(f"Active pair {(m0, m1)!r} is out of bounds for M_sites={n_sites}")
            validated.append((m0, m1))
        return validated

    @staticmethod
    def _resolve_pair_distances(
        n_sites: int,
        validated_pairs: list[tuple[int, int]],
        pair_distances: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        n_pairs = len(validated_pairs)
        zeros_mat = torch.zeros((n_sites, n_sites), device=device, dtype=dtype)
        if pair_distances is None:
            return torch.zeros((n_pairs,), device=device, dtype=dtype), zeros_mat, zeros_mat.clone(), False

        if not isinstance(pair_distances, torch.Tensor):
            raise TypeError(f"pair_distances must be a torch.Tensor or None, got {type(pair_distances).__name__}")
        pd = pair_distances.to(device=device, dtype=dtype)
        is_full_matrix = (
            pd.ndim == 2
            and pd.shape == (n_sites, n_sites)
            and not (n_sites == 1 and n_pairs == 1)
        )
        if is_full_matrix:
            sym_mat = _symmetric_log_distance(0.5 * (torch.abs(pd) + torch.abs(pd.transpose(0, 1))))
            ones_mat = torch.ones((n_sites, n_sites), device=device, dtype=dtype)
            if n_pairs == 0:
                return torch.zeros((0,), device=device, dtype=dtype), sym_mat, ones_mat, True
            idx0 = torch.tensor([m0 for m0, _ in validated_pairs], device=device, dtype=torch.long)
            idx1 = torch.tensor([m1 for _, m1 in validated_pairs], device=device, dtype=torch.long)
            return sym_mat[idx0, idx1], sym_mat, ones_mat, True

        if pd.ndim == 1 and pd.shape == (n_pairs,):
            return _symmetric_log_distance(pd), zeros_mat, zeros_mat.clone(), False
        if pd.ndim == 2 and pd.shape == (n_pairs, 1):
            return _symmetric_log_distance(pd.squeeze(-1)), zeros_mat, zeros_mat.clone(), False
        raise ValueError(
            f"pair_distances must have shape ({n_pairs},), ({n_pairs}, 1), or ({n_sites}, {n_sites}); "
            f"got {tuple(pair_distances.shape)}"
        )

    def _build_pair_structures(
        self,
        n_sites: int,
        active_pairs: Sequence[tuple[int, int]],
        pair_distances: torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build symmetric 2D attention bias features `(M, M, 2)` and per-active-pair log distances `(P, 1)`."""
        validated_pairs = self._validate_active_pairs(n_sites, active_pairs)
        per_pair_dist, dist_sum, dist_count, is_full_matrix = self._resolve_pair_distances(
            n_sites,
            validated_pairs,
            pair_distances,
            device=device,
            dtype=dtype,
        )
        active_adj = torch.zeros((n_sites, n_sites), device=device, dtype=dtype)
        if validated_pairs:
            idx0 = torch.tensor([m0 for m0, _ in validated_pairs], device=device, dtype=torch.long)
            idx1 = torch.tensor([m1 for _, m1 in validated_pairs], device=device, dtype=torch.long)
            active_adj[idx0, idx1] = 1.0
            active_adj[idx1, idx0] = 1.0
            if not is_full_matrix:
                ones = torch.ones_like(per_pair_dist)
                dist_sum = dist_sum.index_put((idx0, idx1), per_pair_dist, accumulate=True)
                dist_sum = dist_sum.index_put((idx1, idx0), per_pair_dist, accumulate=True)
                dist_count = dist_count.index_put((idx0, idx1), ones, accumulate=True)
                dist_count = dist_count.index_put((idx1, idx0), ones, accumulate=True)

        dist_feat_mat = torch.where(
            dist_count > 0.0,
            dist_sum / torch.clamp(dist_count, min=1.0),
            torch.zeros_like(dist_sum),
        )
        pair_bias_features = torch.stack((dist_feat_mat, active_adj), dim=-1)
        return pair_bias_features, per_pair_dist.unsqueeze(-1)

    def _validate_forward_inputs(
        self,
        choice0_features: torch.Tensor,
        choice1_features: torch.Tensor,
        z_trans: torch.Tensor,
    ) -> torch.Tensor:
        if choice0_features.shape != choice1_features.shape:
            raise ValueError(
                f"choice0_features {tuple(choice0_features.shape)} and "
                f"choice1_features {tuple(choice1_features.shape)} must have identical shapes"
            )
        valid_dims = (2,) if self.config.mode == "compact_proxy" else (2, 3)
        if choice0_features.ndim not in valid_dims:
            raise ValueError(
                f"choice features in mode={self.config.mode!r} must have ndim in {valid_dims}, "
                f"got shape {tuple(choice0_features.shape)}"
            )
        if choice0_features.ndim == 2 and choice0_features.shape[-1] != self.config.cis_in_dim:
            raise ValueError(
                f"choice features must have shape (M_sites, {self.config.cis_in_dim}), "
                f"got {tuple(choice0_features.shape)}"
            )
        if z_trans.ndim == 2 and z_trans.shape[0] == 1:
            z_vec = z_trans.squeeze(0)
        elif z_trans.ndim == 1:
            z_vec = z_trans
        else:
            raise ValueError(
                f"z_trans must have shape ({self.config.z_trans_dim},) or (1, {self.config.z_trans_dim}), "
                f"got {tuple(z_trans.shape)}"
            )
        if z_vec.shape[0] != self.config.z_trans_dim:
            raise ValueError(
                f"z_trans last dimension must equal {self.config.z_trans_dim}, got {z_vec.shape[0]}"
            )
        return z_vec

    def _empty_gene_output(
        self,
        active_pairs: Sequence[tuple[int, int]],
        pair_distances: torch.Tensor | None,
        z_vec: torch.Tensor,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> CisTrunkOutput:
        if len(active_pairs) != 0:
            raise ValueError(f"active_pairs must be empty when M_sites == 0, got {len(active_pairs)} pairs")
        if pair_distances is not None:
            if not isinstance(pair_distances, torch.Tensor):
                raise TypeError(
                    f"pair_distances must be a torch.Tensor or None, got {type(pair_distances).__name__}"
                )
            if pair_distances.numel() != 0:
                raise ValueError(
                    f"pair_distances must be empty when M_sites == 0, got shape {tuple(pair_distances.shape)}"
                )
        empty_sites = torch.empty((0, self.config.hidden_dim), device=device, dtype=dtype)
        empty_pairs = torch.empty((0, self.config.hidden_dim), device=device, dtype=dtype)
        gene_summary = self.gene_film(self.empty_gene_embedding.to(device=device, dtype=dtype), z_vec)
        return CisTrunkOutput(
            delta_e=empty_sites,
            mean_e=empty_sites.clone(),
            pair_context=empty_pairs,
            gene_summary=gene_summary,
        )

    def _encode_pair_context(
        self,
        h_even: torch.Tensor,
        abs_odd: torch.Tensor,
        active_pairs: Sequence[tuple[int, int]],
        per_pair_dist: torch.Tensor,
        z_vec: torch.Tensor,
    ) -> torch.Tensor:
        if not active_pairs:
            return torch.empty((0, self.config.hidden_dim), device=h_even.device, dtype=h_even.dtype)
        idx0 = torch.tensor([m0 for m0, _ in active_pairs], device=h_even.device, dtype=torch.long)
        idx1 = torch.tensor([m1 for _, m1 in active_pairs], device=h_even.device, dtype=torch.long)
        even_0, even_1 = h_even[idx0], h_even[idx1]
        odd_0, odd_1 = abs_odd[idx0], abs_odd[idx1]
        pair_in = torch.cat((even_0 + even_1, even_0 * even_1, odd_0 + odd_1, odd_0 * odd_1, per_pair_dist), dim=-1)
        pair_hidden = self.pair_fc2(F.gelu(self.pair_fc1(pair_in), approximate="tanh"))
        return self.pair_film(pair_hidden, z_vec)

    def forward(
        self,
        choice0_features: torch.Tensor,
        choice1_features: torch.Tensor,
        z_trans: torch.Tensor,
        *,
        active_pairs: Sequence[tuple[int, int]] = (),
        pair_distances: torch.Tensor | None = None,
    ) -> CisTrunkOutput:
        """Compute symmetry-decomposed `(delta_e, mean_e, pair_context, gene_summary)` for one gene."""
        z_vec = self._validate_forward_inputs(choice0_features, choice1_features, z_trans)
        n_sites = choice0_features.shape[0]
        device = choice0_features.device
        dtype = choice0_features.dtype

        if n_sites == 0:
            return self._empty_gene_output(active_pairs, pair_distances, z_vec, device=device, dtype=dtype)

        pair_bias_features, per_pair_dist = self._build_pair_structures(
            n_sites,
            active_pairs,
            pair_distances,
            device=device,
            dtype=dtype,
        )

        e0 = self._encode_choice(choice0_features, z_vec)
        e1 = self._encode_choice(choice1_features, z_vec)
        h_odd = 0.5 * (e1 - e0)
        h_even = 0.5 * (e1 + e0)

        for layer in self.junction_layers:
            h_odd, h_even = layer(h_odd, h_even, z_vec, pair_bias_features)

        abs_odd = _pseudo_huber_even(h_odd)
        pair_context = self._encode_pair_context(h_even, abs_odd, active_pairs, per_pair_dist, z_vec)
        gene_in = torch.cat((h_even.mean(dim=0), abs_odd.mean(dim=0)), dim=-1)
        gene_hidden = self.gene_pool_fc2(F.gelu(self.gene_pool_fc1(gene_in), approximate="tanh"))
        gene_summary = self.gene_film(gene_hidden, z_vec)

        return CisTrunkOutput(
            delta_e=h_odd,
            mean_e=h_even,
            pair_context=pair_context,
            gene_summary=gene_summary,
        )
