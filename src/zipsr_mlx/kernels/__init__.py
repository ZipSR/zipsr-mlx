# Copyright 2026 A2O Labs (Apache-2.0).
"""Layer 1: Apple Silicon Metal 3.1 compute kernels and lazy MLX dispatch."""

from __future__ import annotations

from .metal_dispatch import metal_kernels_available

__all__ = ["metal_kernels_available"]
