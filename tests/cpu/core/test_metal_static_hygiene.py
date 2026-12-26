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


def test_kernel3_64t_simd_nan_guard_and_cold_block_hygiene() -> None:
    """Verify Kernel 3 uses 64t SIMD reductions, NaN guards, and safe scalar paired loads."""
    src = METAL_PATH.read_text(encoding="utf-8")
    k3 = src.split("kernel void zipsr_adamw_nf4_dyn4_step_kernel", maxsplit=1)[1]
    for required in (
        "threadgroup float s_red[4];",
        "threadgroup uint s_red_u[2];",
        "simd_sum(uint(aligned0) + uint(aligned1))",
        "simd_all(cold_lane)",
        "simd_any(lm != lm) ? NAN : simd_max(lm)",
        "simd_any(lv != lv) ? NAN : simd_max(lv)",
        "simd_broadcast_first(",
        "0x77u",
        "0x8000u",
        "lr_wd_host == 0.0f",
    ):
        assert required in k3, f"Missing required Kernel 3 token: {required}"
    for forbidden in ("s_m[", "s_v[", "s_qm[", "s_qv[", "ushort2", "float2"):
        assert forbidden not in k3, f"Unexpected forbidden Kernel 3 token: {forbidden}"
