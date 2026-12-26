# Copyright 2026 A2O Labs (Apache-2.0).
"""Static hygiene tests for Metal 3.1 compute shader sources."""

from __future__ import annotations

from conftest import METAL_PATH
from zipsr_mlx.core.oracle import check_metal_source


def test_metal_literals_ftz_fix_and_luts() -> None:
    """Assert zero [01]f literals, FTZ integer-bit fix, and 0-bit LUT identity."""
    res = check_metal_source(METAL_PATH)
    assert res["ok"] is True
    assert res["invalid_0f_1f_literals"] == 0
    assert res["ftz_fix_present"] is True
    assert res["luts_0bit_exact"]["NF4_LEVELS"] == 16
    assert res["luts_0bit_exact"]["INV_DSQRT_DYN4"] == 16
