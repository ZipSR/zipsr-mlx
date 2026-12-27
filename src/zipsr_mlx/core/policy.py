# Copyright 2026 ZipSR-MLX Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Configuration, FP64-to-FP32 scalar precomputation, and Emb32/LN32 grouping policy."""

from __future__ import annotations

import dataclasses
import math
from typing import Callable, Optional

import numpy as np

FP32IslandFn = Callable[[str, tuple[int, ...]], Optional[bool]]

_ISLAND_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "position_embeddings",
        "embed_positions",
        "lm_head",
        "wte",
        "wpe",
        "shared",
        "norm",
        "final_norm",
        "ln_f",
        "ln_1",
        "ln_2",
        "layernorm",
        "rmsnorm",
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "router",
    }
)
_TOP_OUTPUT_PARENTS: frozenset[str] = frozenset(
    {"model", "transformer", "backbone", "language_model"}
)
_CONV_3D_REJECT_SEGMENTS: frozenset[str] = frozenset(
    {
        "conv",
        "conv1",
        "conv2",
        "conv1d",
        "conv2d",
        "conv3d",
        "conv_in",
        "conv_out",
        "dconv",
        "dwconv",
        "short_conv",
        "patch_embed",
        "patch_embedding",
    }
)
_CONV_3D_REJECT_PREFIXES: tuple[str, ...] = ("conv_", "dconv_", "dwconv_")
_CONV_3D_REJECT_SUFFIXES: tuple[str, ...] = ("_conv", "_conv1d", "_conv2d", "_dconv", "_dwconv")
_MOE_CONTEXT_SEGMENTS: frozenset[str] = frozenset(
    {"switch_mlp", "experts", "block_sparse_moe", "sparse_moe", "moe"}
)
_MOE_PARAM_LEAVES: frozenset[str] = frozenset({"bias", "scales", "biases"})
_ISLAND_SUFFIXES: tuple[str, ...] = (
    "_norm",
    "_layernorm",
    "_rmsnorm",
    "_embed",
    "_embeddings",
)
_NORM_SEGMENTS: frozenset[str] = frozenset(
    {
        "norm",
        "final_norm",
        "ln_f",
        "ln_1",
        "ln_2",
        "layernorm",
        "rmsnorm",
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    }
)
EMB_ROWV_BLOCK_C: int = 128
SUPPORTED_EMB_STATE_MODES: tuple[str, ...] = ("fp32", "row_v_int8_m")
_EMB_ROWV_EXACT_SEGMENTS: frozenset[str] = frozenset(
    {
        "embed_tokens",
        "tok_embeddings",
        "word_embeddings",
        "lm_head",
        "wte",
        "shared",
    }
)
_EMB_ROWV_SUFFIXES: tuple[str, ...] = ("_embed", "_embeddings")


@dataclasses.dataclass(frozen=True)
class ZipSRConfig:
    """Immutable hyperparameter configuration for ZipSR-MLX AdamW.

    Note: ``cautious_max_scale`` defaults to ``None`` (unbounded block-128 scaling,
    preserving v0.1.0 0-bit golden vectors). For sparse/RL/noisy fine-tuning, pass
    ``cautious_max_scale=4.0`` (exact power-of-two ``min_phi=0.25``, healthy ``p=0.50``
    false-clip probability ``2.08e-9``; ``8.0`` optional; avoid ``2.0`` which clips
    ``46.5%`` of healthy blocks). ``m_nf4_sr`` stays ``False`` (NF4-RTN) by default.
    """

    learning_rate: float = 1e-4
    beta1: float = 0.9
    beta2: float = 0.999
    eps: float = 1e-8
    weight_decay: float = 0.01
    use_cautious: bool = True
    m_nf4_sr: bool = False
    n_rounds: int = 7
    seed: int = 42
    block_size: int = 128
    cautious_max_scale: float | None = None
    emb_state_mode: str = "fp32"
    emb_rowv_min_vocab: int = 32768

    def __post_init__(self) -> None:
        if not (math.isfinite(self.learning_rate) and self.learning_rate >= 0.0):
            raise ValueError(f"learning_rate must be finite and >= 0, got {self.learning_rate}")
        if not (0.0 <= self.beta1 < 1.0 and 0.0 <= self.beta2 < 1.0):
            raise ValueError(f"betas must lie in [0, 1), got ({self.beta1}, {self.beta2})")
        if not (math.isfinite(self.eps) and self.eps >= 1.17549435e-38):
            raise ValueError(f"eps must be >= FP32 min normal (1.17549435e-38), got {self.eps}")
        if not (math.isfinite(self.weight_decay) and self.weight_decay >= 0.0):
            raise ValueError(f"weight_decay must be finite and >= 0, got {self.weight_decay}")
        if self.block_size != 128:
            raise ValueError(f"block_size must be 128 for Metal 3.1 kernels, got {self.block_size}")
        if self.n_rounds < 1:
            raise ValueError(f"n_rounds must be >= 1, got {self.n_rounds}")
        if self.cautious_max_scale is not None:
            if isinstance(self.cautious_max_scale, bool):
                raise ValueError(
                    f"cautious_max_scale must be finite and >= 1.0, got bool {self.cautious_max_scale!r}"
                )
            cms = float(self.cautious_max_scale)
            if not (math.isfinite(cms) and cms >= 1.0):
                raise ValueError(
                    f"cautious_max_scale must be finite and >= 1.0, got {self.cautious_max_scale}"
                )
        if self.emb_state_mode not in SUPPORTED_EMB_STATE_MODES:
            raise ValueError(
                f"emb_state_mode must be one of {SUPPORTED_EMB_STATE_MODES}, "
                f"got {self.emb_state_mode!r}"
            )
        if (
            isinstance(self.emb_rowv_min_vocab, bool)
            or not isinstance(self.emb_rowv_min_vocab, int)
            or self.emb_rowv_min_vocab < 1
        ):
            raise ValueError(
                f"emb_rowv_min_vocab must be an int >= 1, got {self.emb_rowv_min_vocab!r}"
            )


@dataclasses.dataclass(frozen=True)
class StepScalars:
    """Host FP64-computed, FP32-rounded scalars guaranteeing 0-bit Metal/CPU parity."""

    lr: float
    beta1: float
    beta2: float
    eps: float
    weight_decay: float
    inv_bc1: float
    inv_sqrt_bc2: float
    one_m_beta1: float
    one_m_beta2: float
    decay_host: float
    lr_wd_host: float = 0.0

    def as_fparams_list(self) -> list[float]:
        """Return ordered 10-element float32 scalar vector for the Metal AdamW kernel."""
        return [
            self.lr,
            self.beta1,
            self.beta2,
            self.eps,
            self.weight_decay,
            self.inv_bc1,
            self.inv_sqrt_bc2,
            self.one_m_beta1,
            self.one_m_beta2,
            self.lr_wd_host,
        ]


def compute_step_scalars(
    cfg: ZipSRConfig, step: int, lr_override: float | None = None
) -> StepScalars:
    """Compute step scalars in FP64 before rounding to FP32 (fixes 1.0f-0.9f drift)."""
    if int(step) < 1:
        raise ValueError(f"step must be >= 1 for bias correction, got {step}")
    lr_f = float(cfg.learning_rate if lr_override is None else lr_override)
    if not (math.isfinite(lr_f) and lr_f >= 0.0):
        raise ValueError(f"lr_override must be finite and >= 0, got {lr_f}")
    b1_f, b2_f = float(cfg.beta1), float(cfg.beta2)
    wd_f = float(cfg.weight_decay)
    bc1 = max(1.0 - (b1_f**step), 1e-30)
    bc2 = max(1.0 - (b2_f**step), 1e-30)
    return StepScalars(
        lr=float(np.float32(lr_f)),
        beta1=float(np.float32(b1_f)),
        beta2=float(np.float32(b2_f)),
        eps=float(np.float32(cfg.eps)),
        weight_decay=float(np.float32(wd_f)),
        inv_bc1=float(np.float32(1.0 / bc1)),
        inv_sqrt_bc2=float(np.float32(1.0 / math.sqrt(bc2))),
        one_m_beta1=float(np.float32(1.0 - b1_f)),
        one_m_beta2=float(np.float32(1.0 - b2_f)),
        decay_host=float(np.float32(1.0 - lr_f * wd_f)),
        lr_wd_host=float(np.float32(lr_f * wd_f)),
    )


def compute_cautious_min_phi(cautious_max_scale: float | None, block_size: int = 128) -> float:
    """Return FP32 min_phi floor for block-128 Cautious scaling (None -> 1/block_size)."""
    base = 1.0 / float(block_size)
    if cautious_max_scale is None:
        return float(np.float32(base))
    if isinstance(cautious_max_scale, bool):
        raise ValueError(f"cautious_max_scale cannot be bool, got {cautious_max_scale!r}")
    return float(np.float32(max(1.0 / float(cautious_max_scale), base)))


def _segment_matches(seg: str, exact: frozenset[str], suffixes: tuple[str, ...]) -> bool:
    return (seg in exact) or any(seg.endswith(sfx) for sfx in suffixes)


def _passes_hard_alignment(shape: tuple[int, ...], block_size: int) -> bool:
    if len(shape) not in (2, 3, 4) or any(d <= 0 for d in shape):
        return False
    if len(shape) == 2:
        return (shape[0] * shape[1]) % block_size == 0
    return (math.prod(shape[1:]) % block_size) == 0


def _is_final_output_head(segs: list[str]) -> bool:
    if segs in (["output"], ["output", "weight"], ["output", "bias"]):
        return True
    return (
        len(segs) == 3
        and segs[0] in _TOP_OUTPUT_PARENTS
        and segs[1] == "output"
        and segs[2] in ("weight", "bias")
    )


def _is_moe_protected_param(segs: list[str], shape: tuple[int, ...]) -> bool:
    has_moe_ctx = any(s in _MOE_CONTEXT_SEGMENTS for s in segs[:-1])
    if segs[-1] in _MOE_PARAM_LEAVES and has_moe_ctx:
        return True
    if "shared_expert_gate" in segs:
        return True
    if "gate" in segs and has_moe_ctx:
        return True
    return len(shape) == 2 and min(shape) <= 512 and ("gate" in segs)


def _is_conv_3d_path(segs: list[str]) -> bool:
    return any(
        _segment_matches(s, _CONV_3D_REJECT_SEGMENTS, _CONV_3D_REJECT_SUFFIXES)
        or s.startswith(_CONV_3D_REJECT_PREFIXES)
        for s in segs
    )


def is_fp32_island(
    name: str,
    shape: tuple[int, ...],
    *,
    block_size: int = 128,
    fp32_island_fn: FP32IslandFn | None = None,
) -> bool:
    """Return True if a parameter belongs to the FP32-protected Emb32/LN32 island."""
    if not _passes_hard_alignment(shape, block_size):
        return True
    if fp32_island_fn is not None:
        custom = fp32_island_fn(name, shape)
        if custom is not None:
            return bool(custom)
    segs = name.lower().split(".")
    if len(shape) in (3, 4) and _is_conv_3d_path(segs):
        return True
    if _is_final_output_head(segs) or _is_moe_protected_param(segs, shape):
        return True
    return any(_segment_matches(s, _ISLAND_EXACT_SEGMENTS, _ISLAND_SUFFIXES) for s in segs)


def is_no_decay_param(name: str, shape: tuple[int, ...]) -> bool:
    """Return True if a parameter should skip decoupled weight decay (1D, bias, norm)."""
    if len(shape) < 2:
        return True
    low = name.lower()
    if low.endswith(".bias") or low == "bias":
        return True
    segs = low.split(".")
    return any(
        _segment_matches(s, _NORM_SEGMENTS, ("_norm", "_layernorm", "_rmsnorm")) for s in segs
    )


def should_use_emb_rowv(path: str, shape: tuple[int, ...], cfg: ZipSRConfig) -> bool:
    """Return True when a 2D embedding weight should route to Mode A emb_rowv."""
    if cfg.emb_state_mode != "row_v_int8_m":
        return False
    if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
        return False
    if shape[0] < cfg.emb_rowv_min_vocab:
        return False
    segs = path.lower().split(".")
    if segs[-1] == "bias" or _is_conv_3d_path(segs):
        return False
    if any(_segment_matches(s, _NORM_SEGMENTS, ("_norm", "_layernorm", "_rmsnorm")) for s in segs):
        return False
    if _is_final_output_head(segs):
        return True
    return any(_segment_matches(s, _EMB_ROWV_EXACT_SEGMENTS, _EMB_ROWV_SUFFIXES) for s in segs)
