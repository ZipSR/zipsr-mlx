# Copyright 2026 A2O Labs (Apache-2.0).
"""Static hygiene tests for Metal 3.1 shader sources and split C++26 Primitive units."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from conftest import METAL_PATH, REPO_ROOT, SRC_ROOT
from zipsr_mlx.core.oracle import check_metal_source

CPP_DIR = SRC_ROOT / "kernels" / "cpp_primitive"
_METAL_UNITS = (
    "zipsr_metal.metal",
    "zipsr_metal_emb.metal",
    "zipsr_metal_ext.metal",
    "zipsr_metal_muon_wb.metal",
)


def _read_all_metal() -> str:
    return "\n".join((SRC_ROOT / "kernels" / u).read_text(encoding="utf-8") for u in _METAL_UNITS)


def _probe_cxx_dialect(gxx: str) -> tuple[str, bool]:
    """Dynamically detect highest supported C++ dialect and optional -fcontracts linkability."""
    with tempfile.TemporaryDirectory() as td:
        src = "int main() { return 0; }\n"
        out = Path(td) / "probe"
        for flag in ("-std=c++26", "-std=c++2c", "-std=c++20"):
            rc = subprocess.run(
                [gxx, flag, "-x", "c++", "-", "-o", str(out)],
                input=src,
                capture_output=True,
                text=True,
                check=False,
            ).returncode
            if rc == 0:
                fc_rc = subprocess.run(
                    [gxx, flag, "-fcontracts", "-x", "c++", "-", "-o", str(out)],
                    input=src,
                    capture_output=True,
                    text=True,
                    check=False,
                ).returncode
                return flag, (fc_rc == 0)
    return "-std=c++20", False


def test_metal_literals_ftz_guard_and_luts() -> None:
    """Assert zero [01]f literals, FTZ integer-bit guard, and 0-bit LUT identity."""
    res = check_metal_source(METAL_PATH)
    assert res["ok"] is True
    assert res["invalid_0f_1f_literals"] == 0
    assert res["ftz_fix_present"] is True
    assert res["luts_0bit_exact"]["NF4_LEVELS"] == 16
    assert res["luts_0bit_exact"]["INV_DSQRT_DYN4"] == 16


def test_kernel_vec4_multisid_constant_buffers_and_staging_removed() -> None:
    """Verify O1-O3 vec4 Metal shader structure and complete removal of staging/."""
    assert not (SRC_ROOT / "staging").exists()
    src = _read_all_metal()
    k3v = src.split("kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel", maxsplit=1)[1].split(
        "kernel void zipsr_emb_rowv_dense_kernel", maxsplit=1
    )[0]
    slots = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", k3v)]
    assert slots == list(range(14))
    for req in (
        "ushort4",
        "constant uint* dims_seed_flags",
        "constant float* fparams",
        "constant uint* step_u",
        "philox4x32_7_unrolled(",
        "simdgroup_barrier(mem_flags::mem_device)",
        "simd_all(cold_lane)",
    ):
        assert req in k3v, f"Missing Kernel 3v token: {req}"
    assert "[[max_total_threads_per_threadgroup(32)]]" in src
    assert "| 256u" not in k3v


def test_cpp_primitive_split_hygiene_cmake_and_zero_internal_tokens() -> None:
    """Verify split C++26 files <= 450L, CMake Path A flags, RPATH, and clean public repo."""
    assert (CPP_DIR / "CMakeLists.txt").is_file()
    cmake = (CPP_DIR / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "set(CMAKE_CXX_STANDARD 17)" not in cmake
    assert "set(CMAKE_CXX_STANDARD 26)" not in cmake
    assert "-std=metal3.1" in cmake and "-fmath-mode=safe" in cmake
    assert "-fmath-floating-point-functions=precise" in cmake
    assert "${METAL_COMPILE_FLAGS}" in cmake
    assert "@loader_path/../../mlx/lib" in cmake
    assert cmake.index("target_compile_options(") > cmake.index("nanobind_add_module(")

    bare_ns_re = re.compile(r"(?<!NS::)\bNSU?Integer\b")
    for p in sorted(CPP_DIR.iterdir()):
        if p.suffix in (".cpp", ".hpp"):
            txt = p.read_text(encoding="utf-8")
            assert len(txt.splitlines()) <= 450, f"{p.name} exceeds 450 lines"
            assert not bare_ns_re.findall(txt), f"Unqualified NS integer in {p.name}"
            assert "mlx::core::copy_gpu" not in txt
            assert "waitUntilCompleted" not in txt

    forbidden_internal = (
        "rul" + "ing",
        "global" + "desk",
        "loop-" + "exec",
        "loop-" + "plan",
        "scratch" + "pad",
        "setup_" + "forge",
        "loop_" + "gates",
        "rsi" + "loop",
    )
    for root in (SRC_ROOT, REPO_ROOT / "tests"):
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in (".py", ".metal", ".cpp", ".hpp"):
                txt = path.read_text(encoding="utf-8").lower()
                if root == SRC_ROOT:
                    assert "smooth_cautious" not in txt
                    assert "cautious_tau" not in txt
                for tok in forbidden_internal:
                    assert tok not in txt, f"Internal token {tok!r} leaked into {path}"


def test_cpp_primitive_metal_buffer_slot_abi_parity() -> None:
    """Assert exact slot-set equality between split C++ encoder binds and Metal kernels."""
    metal = _read_all_metal()
    adamw_cpp = (CPP_DIR / "zipsr_adamw_primitive.cpp").read_text(encoding="utf-8")
    muon_cpp = (CPP_DIR / "zipsr_muon_primitive.cpp").read_text(encoding="utf-8")
    emb_cpp = (CPP_DIR / "zipsr_emb_rowv_primitive.cpp").read_text(encoding="utf-8")

    fn_slots = {
        m.group(1): {int(s) for s in re.findall(r"\[\[buffer\((\d+)\)\]\]", m.group(2))}
        for m in re.finditer(r"kernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{", metal, re.S)
    }
    host_slots = {
        m.group(1): fn_slots[m.group(2)]
        for m in re.finditer(
            r'\[\[host_name\("([^"]+)"\)\]\]\s*kernel\s+void\s+(\w+)\s*<', metal, re.S
        )
    }
    checks = [
        (
            adamw_cpp,
            "bind_and_dispatch_adamw_leaf",
            ("zipsr_adamw_nf4_dyn4_step_vec4_f32g", "zipsr_adamw_nf4_dyn4_step_vec4_bf16g"),
        ),
        (
            muon_cpp,
            "ZipSRMuonInt8Primitive::eval_gpu",
            ("zipsr_muon_int8_ue8m0_packed_f32g", "zipsr_muon_int8_ue8m0_packed_bf16g"),
        ),
        (
            muon_cpp,
            "ZipSRMuonWritebackPrimitive::eval_gpu",
            ("zipsr_muon_bf16_sr_wb_packed_f32o", "zipsr_muon_bf16_sr_wb_packed_bf16o"),
        ),
        (
            emb_cpp,
            "ZipSREmbRowvDensePrimitive::eval_gpu",
            ("zipsr_emb_rowv_dense_f32g", "zipsr_emb_rowv_dense_bf16g"),
        ),
    ]
    for src, fn_sig, k_names in checks:
        body = src.split(fn_sig, maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
        if fn_sig == "ZipSRMuonInt8Primitive::eval_gpu" and "} else {" in body:
            check_body = body.split("} else {", maxsplit=1)[1]
            # Collect input/output binds before the branch plus the packed else branch.
            prefix = body.rsplit("if (cfg_.return_norm_sq)", maxsplit=1)[0]
            scan_body = prefix + check_body
        else:
            scan_body = body
        bound = {
            int(s)
            for s in re.findall(r"enc\.set_(?:input|output)_array\([^,]+,\s*(\d+)\)", scan_body)
        }
        for k_name in k_names:
            assert f'"{k_name}"' in src
            assert bound == host_slots[k_name]


def test_formal_guards_header_compiles_with_probed_dialect() -> None:
    """Compile zipsr_formal_guards.hpp using dynamically probed host C++ dialect/contracts."""
    gxx = shutil.which("g++")
    if gxx is None:
        return
    dialect, has_contracts = _probe_cxx_dialect(gxx)
    probe = r"""
#include <cassert>
#include "zipsr_formal_guards.hpp"
static_assert(zipsr_mlx::guards::kEmbRowvDonationPairs.size() == 4u);
static_assert(zipsr_mlx::guards::vec4_multi_block_bounds_ok(32u, 32u));
static_assert(zipsr_mlx::guards::vec4_multi_block_bounds_ok(128u, 32u));
static_assert(zipsr_mlx::guards::vec4_multi_block_bounds_ok(256u, 32u));
static_assert(!zipsr_mlx::guards::vec4_multi_block_bounds_ok(48u, 32u));
static_assert(!zipsr_mlx::guards::vec4_multi_block_bounds_ok(512u, 32u));
static_assert(zipsr_mlx::guards::numel_in_u32_range(4294967167u));
static_assert(!zipsr_mlx::guards::numel_in_u32_range(0u));
int main() { return 0; }
"""
    variants: list[list[str]] = [[]]
    if has_contracts:
        variants.append(["-fcontracts"])
    with tempfile.TemporaryDirectory() as td:
        for extra in variants:
            out_bin = Path(td) / "probe_guards"
            proc = subprocess.run(
                [
                    gxx,
                    dialect,
                    *extra,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{CPP_DIR}",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(out_bin),
                ],
                input=probe,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"dialect={dialect} extra={extra} stderr={proc.stderr}"
