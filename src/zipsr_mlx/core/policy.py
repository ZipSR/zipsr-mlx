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

import numpy as np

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
        "output",
    }
)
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


@dataclasses.dataclass(frozen=True)
class ZipSRConfig:
    """Immutable hyperparameter configuration for ZipSR-MLX AdamW."""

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


def _segment_matches(seg: str, exact: frozenset[str], suffixes: tuple[str, ...]) -> bool:
    return (seg in exact) or any(seg.endswith(sfx) for sfx in suffixes)


def is_fp32_island(name: str, shape: tuple[int, ...], *, block_size: int = 128) -> bool:
    """Return True if a parameter belongs to the FP32-protected Emb32/LN32 island."""
    if len(shape) != 2:
        return True
    numel = 1
    for dim in shape:
        numel *= dim
    if numel <= 0 or (numel % block_size != 0):
        return True
    segs = name.lower().split(".")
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
