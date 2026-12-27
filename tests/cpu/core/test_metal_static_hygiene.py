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
    assert "load_grad_f32_bits(g_in[idx0])" in k2
    assert "load_grad_f32_bits(g_in[idx1])" in k2
    assert "threadgroup uint s_flags_u[2];" in k2
    assert "threadgroup uint s_abs_u[2];" in k2
    assert "simd_or(" in k2 and "simd_max(" in k2
    assert "s_flags[128]" not in k2 and "s_abs_bits[128]" not in k2
    assert '[[host_name("zipsr_muon_int8_ue8m0_f32g")]]' in k2
    assert '[[host_name("zipsr_muon_int8_ue8m0_bf16g")]]' in k2

    k4 = src.split("kernel void zipsr_muon_bf16_sr_writeback_kernel", maxsplit=1)[1].split(
        "kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel", maxsplit=1
    )[0]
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

    k3v = src.split("kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel", maxsplit=1)[1]
    vslots = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", k3v)]
    assert vslots == list(range(14)), f"Expected 14/31 slots in Kernel 3v, got {vslots}"
    for required in (
        "ushort4",
        "simdgroup_barrier(mem_flags::mem_device)",
        "simd_all(cold_lane)",
        '[[host_name("zipsr_adamw_nf4_dyn4_step_vec4_f32g")]]',
        '[[host_name("zipsr_adamw_nf4_dyn4_step_vec4_bf16g")]]',
    ):
        assert required in k3v, f"Missing required Kernel 3v token: {required}"
    assert "| 256u" not in k3v


def test_cpp26_contracts_cmake_order_pathb_and_no_smooth_cautious() -> None:
    """Enforce [BG-R1-1], [BG-R1-2], [BG-MLX-1], [BC-U3-MLX-COLD], and header hygiene."""
    from conftest import REPO_ROOT, SRC_ROOT

    cpp_dir = REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive"
    cmake = (cpp_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    contracts = (cpp_dir / "zipsr_formal_contracts.hpp").read_text(encoding="utf-8")
    hpp = (cpp_dir / "zipsr_mlx_primitive.hpp").read_text(encoding="utf-8")
    cpp = (cpp_dir / "zipsr_mlx_primitive.cpp").read_text(encoding="utf-8")

    # [BG-R1-1]: strict P2900 version guard.
    assert "#if defined(__cpp_contracts) && (__cpp_contracts >= 202502L)" in contracts
    assert "#if defined(__cpp_contracts)\n" not in contracts

    # [BG-R1-2]: dialect flag after nanobind_add_module, no hard C++17/26 standard, static_assert.
    assert "set(CMAKE_CXX_STANDARD 17)" not in cmake
    assert "set(CMAKE_CXX_STANDARD 26)" not in cmake
    assert "-std=metal3.1 -fmath-mode=safe" in cmake and "FATAL_ERROR" in cmake
    idx_nb = cmake.index("nanobind_add_module(")
    idx_opt = cmake.index(
        "target_compile_options(zipsr_mlx_ext PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${A2O_CXX_DIALECT_FLAG}>)"
    )
    assert idx_opt > idx_nb
    assert "static_assert(__cplusplus > 202002L" in cpp
    assert "nanobind/nanobind.h" not in hpp

    # [BG-MLX-1]: Path B enforces BOTH MTLMathModeSafe & MTLMathFloatingPointFunctionsPrecise.
    assert "MTL::MathModeSafe" in cpp
    assert "MTL::MathFloatingPointFunctionsPrecise" in cpp
    assert "setMathFloatingPointFunctions:" in cpp
    assert "opts->release();" in cpp
    assert "CommandEncoder::ConcurrentContext" in cpp
    assert "ZipSRMuonInt8Primitive" in hpp and "ZipSRMuonWritebackPrimitive" in hpp

    # [BC-U3-MLX-COLD]: zero Smooth-Cautious anywhere in src/.
    for path in SRC_ROOT.rglob("*"):
        if path.is_file() and path.suffix in (".py", ".metal", ".cpp", ".hpp"):
            txt = path.read_text(encoding="utf-8").lower()
            assert "smooth_cautious" not in txt, f"smooth_cautious leaked into {path}"
            assert "cautious_tau" not in txt, f"cautious_tau leaked into {path}"
