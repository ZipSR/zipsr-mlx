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
    """Verify Kernel 3 uses 64t SIMD reductions, [BC-U3-MLX-COLD], 14/31 slots, and safe loads."""
    import re

    src = METAL_PATH.read_text(encoding="utf-8")
    k3_full = src.split("kernel void zipsr_adamw_nf4_dyn4_step_kernel", maxsplit=1)[1]
    k3 = k3_full.split("kernel void zipsr_muon_bf16_sr_writeback_kernel", maxsplit=1)[0]
    slots = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", k3)]
    assert slots == list(range(14)), f"Expected 14/31 packed buffer slots (0..13), got {slots}"
    for required in (
        "threadgroup float s_red[4];",
        "threadgroup float s_red_phi[2];",
        "threadgroup uint s_cold_u[2];",
        "simd_sum(uint(aligned0) + uint(aligned1))",
        "simd_all(cold_lane)",
        "simd_any(lm != lm) ? NAN : simd_max(lm)",
        "simd_any(lv != lv) ? NAN : simd_max(lv)",
        "simd_broadcast_first(",
        "0x77u",
        "0x8000u",
        "lr_wd_host == 0.0f",
        '[[host_name("zipsr_adamw_nf4_dyn4_step_f32g")]]',
        '[[host_name("zipsr_adamw_nf4_dyn4_step_bf16g")]]',
    ):
        assert required in k3, f"Missing required Kernel 3 token: {required}"
    for forbidden in ("s_m[", "s_v[", "s_qm[", "s_qv[", "ushort2", "float2", "| 256u"):
        assert forbidden not in k3, f"Unexpected forbidden Kernel 3 token: {forbidden}"


def test_kernel2_bf16_grad_and_kernel4_sg1_cwd_hygiene() -> None:
    """Verify Kernel 2/4 template instantiations, load_grad_f32_bits, SG-1, and slot caps."""
    import re

    src = METAL_PATH.read_text(encoding="utf-8")
    k2 = src.split("kernel void zipsr_muon_int8_ue8m0_kernel", maxsplit=1)[1].split(
        "kernel void zipsr_adamw_nf4_dyn4_step_kernel", maxsplit=1
    )[0]
    assert "load_grad_f32_bits(g_in[idx])" in k2
    assert '[[host_name("zipsr_muon_int8_ue8m0_f32g")]]' in k2
    assert '[[host_name("zipsr_muon_int8_ue8m0_bf16g")]]' in k2

    k4 = src.split("kernel void zipsr_muon_bf16_sr_writeback_kernel", maxsplit=1)[1]
    slots = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", k4)]
    assert slots == list(range(12)), f"Expected 12 static buffer slots, got {slots}"
    for required in (
        "load_grad_f32(o_in[gid])",
        "!((p_f32 * o_f32) > 0.0f)",
        "eff_lr == 0.0f",
        "philox4x32_7(seed_lo, seed_hi, gid, 0u, step_lo, step_hi, n_rounds)",
        "fp32_to_bf16_sr_u16(w_ideal, r.x & 0xFFFFu)",
        '[[host_name("zipsr_muon_bf16_sr_wb_f32o")]]',
        '[[host_name("zipsr_muon_bf16_sr_wb_bf16o")]]',
    ):
        assert required in k4, f"Missing required Kernel 4 token: {required}"
    for forbidden in ("ushort2", "float2"):
        assert forbidden not in k4, f"Unexpected forbidden Kernel 4 token: {forbidden}"
