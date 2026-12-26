# Copyright 2026 A2O Labs (Apache-2.0).
"""Configuration, FP64-to-FP32 scalar precomputation, and Emb32/LN32 grouping policy."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

_ISLAND_TOKENS: tuple[str, ...] = ("embed_tokens", "lm_head", "wte", "wpe", "norm")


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
            self.decay_host,
        ]


def compute_step_scalars(
    cfg: ZipSRConfig, step: int, lr_override: float | None = None
) -> StepScalars:
    """Compute step scalars in FP64 before rounding to FP32 (fixes 1.0f-0.9f drift)."""
    lr_f = float(cfg.learning_rate if lr_override is None else lr_override)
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
    )


def is_fp32_island(name: str, shape: tuple[int, ...], *, block_size: int = 128) -> bool:
    """Return True if a parameter belongs to the FP32-protected Emb32/LN32 island."""
    if len(shape) != 2:
        return True
    numel = 1
    for dim in shape:
        numel *= dim
    if numel % block_size != 0:
        return True
    low = name.lower()
    return any(tok in low for tok in _ISLAND_TOKENS)
