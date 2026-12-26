# Copyright 2026 A2O Labs (Apache-2.0).
"""Layer 2: drop-in MLX optimizers built on ZipSR-MLX Metal kernels."""

from __future__ import annotations

from .adamw import ZipSRAdamW

__all__ = ["ZipSRAdamW"]
