# Copyright 2026 A2O Labs (Apache-2.0).
"""Layer 0: pure NumPy/stdlib constants, policies, and CPU reference oracles."""

from __future__ import annotations

from .policy import StepScalars, ZipSRConfig, compute_step_scalars, is_fp32_island

__all__ = ["StepScalars", "ZipSRConfig", "compute_step_scalars", "is_fp32_island"]
