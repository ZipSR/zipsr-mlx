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

    k3v = src.split("kernel void zipsr_adamw_nf4_dyn4_step_vec4_kernel", maxsplit=1)[1].split(
        "kernel void zipsr_muon_int8_ue8m0_packed_kernel", maxsplit=1
    )[0]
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
    bindings = (cpp_dir / "bindings.cpp").read_text(encoding="utf-8")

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

    # [FIX-MLX-1] & [BG-MLX-1]: dynamic selector probes, zero non-dependent macOS 15 MTL::* refs.
    guards = (cpp_dir / "zipsr_formal_guards.hpp").read_text(encoding="utf-8")
    assert "if constexpr (requires" not in cpp
    assert "MAC_OS_VERSION_15_0" not in cpp
    assert "MTL::MathModeSafe" not in cpp
    assert "MTL::MathFloatingPointFunctionsPrecise" not in cpp
    assert "configure_pathb_math_options(" in cpp
    assert '"setMathMode:"' in guards
    assert '"setMathFloatingPointFunctions:"' in guards
    assert "setFastMathEnabled(false)" in guards
    assert "opts->release();" in cpp

    # [FIX-MLX-2]: lazy batch Primitive only (zero eager encode_single_adamw_leaf in batch factory).
    assert "class ZipSRBatchInplaceStepPrimitive" in hpp
    assert "zipsr_inplace_step_batch" in bindings
    batch_fn = cpp.split("zipsr_inplace_step_batch(", maxsplit=1)[1]
    assert "make_arrays(" in batch_fn
    assert "encode_single_adamw_leaf(" not in batch_fn
    assert "get_command_encoder(" not in batch_fn
    assert "load_metal_library_path_a_or_b(" not in batch_fn
    assert "CommandEncoder::ConcurrentContext" in cpp
    assert "ZipSRMuonInt8Primitive" in hpp and "ZipSRMuonWritebackPrimitive" in hpp

    # [BC-U3-MLX-COLD] & [FIX-MLX-4]: zero Smooth-Cautious and zero internal governance tokens.
    forbidden_internal = (
        "rul" + "ing",
        "global" + "desk",
        "loop-" + "exec",
        "loop-" + "plan",
        "scratch" + "pad",
        "setup_" + "forge",
        "loop_" + "gates",
    )
    for root in (SRC_ROOT, REPO_ROOT / "tests"):
        for path in root.rglob("*"):
            if path.is_file() and path.suffix in (".py", ".metal", ".cpp", ".hpp"):
                txt = path.read_text(encoding="utf-8").lower()
                if root == SRC_ROOT:
                    assert "smooth_cautious" not in txt, f"smooth_cautious leaked into {path}"
                    assert "cautious_tau" not in txt, f"cautious_tau leaked into {path}"
                for tok in forbidden_internal:
                    assert tok not in txt, f"Internal token {tok!r} leaked into {path}"


def test_cpp_primitive_metal_buffer_slot_abi_parity() -> None:
    """[FIX-MLX-3]: Assert exact slot-set equality between C++ get_kernel binds and Metal kernels."""
    import re

    from conftest import REPO_ROOT

    metal = METAL_PATH.read_text(encoding="utf-8")
    cpp = (
        REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive" / "zipsr_mlx_primitive.cpp"
    ).read_text(encoding="utf-8")

    # Map [[host_name("<name>")]] -> template kernel function -> [[buffer(k)]] set.
    fn_slots: dict[str, set[int]] = {}
    for m in re.finditer(r"kernel\s+void\s+(\w+)\s*\((.*?)\)\s*\{", metal, re.S):
        fn_slots[m.group(1)] = {int(s) for s in re.findall(r"\[\[buffer\((\d+)\)\]\]", m.group(2))}
    host_slots: dict[str, set[int]] = {}
    for m in re.finditer(
        r'\[\[host_name\("([^"]+)"\)\]\]\s*kernel\s+void\s+(\w+)\s*<', metal, re.S
    ):
        host_slots[m.group(1)] = fn_slots[m.group(2)]

    # Verify every kernel name referenced in C++ matches its encoder binding slot set exactly.
    checks = [
        (
            "encode_single_adamw_leaf",
            (
                "zipsr_adamw_nf4_dyn4_step_f32g",
                "zipsr_adamw_nf4_dyn4_step_bf16g",
                "zipsr_adamw_nf4_dyn4_step_vec4_f32g",
                "zipsr_adamw_nf4_dyn4_step_vec4_bf16g",
            ),
        ),
        (
            "ZipSRMuonInt8Primitive::eval_gpu",
            ("zipsr_muon_int8_ue8m0_packed_f32g", "zipsr_muon_int8_ue8m0_packed_bf16g"),
        ),
        (
            "ZipSRMuonWritebackPrimitive::eval_gpu",
            ("zipsr_muon_bf16_sr_wb_packed_f32o", "zipsr_muon_bf16_sr_wb_packed_bf16o"),
        ),
    ]
    for fn_sig, k_names in checks:
        body = cpp.split(fn_sig, maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
        bound = {
            int(s) for s in re.findall(r"enc\.set_(?:input|output)_array\([^,]+,\s*(\d+)\)", body)
        }
        for k_name in k_names:
            assert f'"{k_name}"' in body, f"{fn_sig} missing kernel reference {k_name}"
            assert k_name in host_slots, f"Metal missing host_name {k_name}"
            assert bound == host_slots[k_name], (
                f"ABI mismatch for {k_name}: C++ bound {sorted(bound)} != "
                f"Metal {sorted(host_slots[k_name])}"
            )
            assert len(bound) <= 31


def test_pathb_math_options_dual_mock_gcc26() -> None:
    """[FIX-MLX-1]: Compile & run Path B selector logic against old and new CompileOptions mocks."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from conftest import REPO_ROOT

    gxx = shutil.which("g++")
    if gxx is None:
        return
    cpp_dir = REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive"
    probe = r"""
#include <cassert>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include "zipsr_formal_contracts.hpp"
#include "zipsr_formal_guards.hpp"

struct OldCompileOptions {
  bool fast_math = true;
  void setFastMathEnabled(bool v) { fast_math = v; }
};

struct NewCompileOptions {
  bool fast_math = true;
  std::size_t math_mode = 99u;
  std::size_t fp_funcs = 99u;
  void setFastMathEnabled(bool v) { fast_math = v; }
  void setMathMode(std::size_t v) { math_mode = v; }
  void setMathFloatingPointFunctions(std::size_t v) { fp_funcs = v; }
};

int main() {
  // 1) Old mock lacking both macOS 15 selectors -> fallback + fail-closed throw.
  OldCompileOptions old_missing;
  bool threw = false;
  try {
    zipsr_mlx::guards::configure_pathb_math_options(
        &old_missing,
        [](OldCompileOptions*, const char*) { return false; },
        [](OldCompileOptions*, const char*, std::size_t) {});
  } catch (const std::runtime_error&) {
    threw = true;
  }
  assert(threw && !old_missing.fast_math);

  // 2) Old wrapper lacking C++ methods, ObjC exposes setMathFloatingPointFunctions: only.
  OldCompileOptions old_objc;
  std::size_t got_fp = 99u;
  zipsr_mlx::guards::configure_pathb_math_options(
      &old_objc,
      [](OldCompileOptions*, const char* s) {
        return std::strcmp(s, "setMathFloatingPointFunctions:") == 0;
      },
      [&](OldCompileOptions*, const char* s, std::size_t v) {
        if (std::strcmp(s, "setMathFloatingPointFunctions:") == 0) got_fp = v;
      });
  assert(!old_objc.fast_math && got_fp == 1u);

  // 3) New mock exposing both selectors -> Safe (0) + Precise (1), fast_math untouched.
  NewCompileOptions modern;
  zipsr_mlx::guards::configure_pathb_math_options(
      &modern,
      [](NewCompileOptions*, const char*) { return true; },
      [](NewCompileOptions* o, const char* s, std::size_t v) {
        if (std::strcmp(s, "setMathMode:") == 0) o->setMathMode(v);
        if (std::strcmp(s, "setMathFloatingPointFunctions:") == 0) o->setMathFloatingPointFunctions(v);
      });
  assert(modern.fast_math && modern.math_mode == 0u && modern.fp_funcs == 1u);
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "probe_pathb"
        for extra in ([], ["-fcontracts"]):
            proc = subprocess.run(
                [
                    gxx,
                    "-std=c++26",
                    *extra,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{cpp_dir}",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(bin_path),
                ],
                input=probe,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"extra={extra} stderr={proc.stderr}"
            run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            assert run_proc.returncode == 0, f"extra={extra} run stderr={run_proc.stderr}"


def test_fix_mlx5_ns_qualified_integers_and_compile_options_raii() -> None:
    """[FIX-MLX-5]: Ban bare NSUInteger/NSInteger and enforce RAII CompileOptions release."""
    import re

    from conftest import REPO_ROOT

    cpp_dir = REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive"
    bare_ns_re = re.compile(r"(?<!NS::)\bNSU?Integer\b")
    for path in sorted(cpp_dir.iterdir()):
        if path.suffix in (".cpp", ".hpp"):
            txt = path.read_text(encoding="utf-8")
            hits = bare_ns_re.findall(txt)
            assert not hits, f"Unqualified NS integer type in {path.name}: {hits}"

    cpp = (cpp_dir / "zipsr_mlx_primitive.cpp").read_text(encoding="utf-8")
    assert "NS::UInteger" in cpp
    assert "struct CompileOptionsReleaser" in cpp
    assert "~CompileOptionsReleaser()" in cpp
    assert "ptr->release();" in cpp
    assert "opts->release();" in cpp
    idx_alloc = cpp.index("MTL::CompileOptions* opts = MTL::CompileOptions::alloc()->init();")
    idx_guard = cpp.index("CompileOptionsReleaser opts_guard{opts};")
    idx_cfg = cpp.index("guards::configure_pathb_math_options(opts")
    assert idx_alloc < idx_guard < idx_cfg
    assert "opts_guard.ptr = nullptr;" in cpp


def test_fix_mlx6_batch_eval_gpu_offset_indexing_no_by_value_copies() -> None:
    """[FIX-MLX-6]: Ensure batch eval_gpu indexes inputs/outputs by offset without copying."""
    from conftest import REPO_ROOT

    cpp = (
        REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive" / "zipsr_mlx_primitive.cpp"
    ).read_text(encoding="utf-8")
    batch_body = cpp.split("ZipSRBatchInplaceStepPrimitive::eval_gpu(", maxsplit=1)[1].split(
        "\n}\n", maxsplit=1
    )[0]
    for forbidden in ("sliced_in", "sliced_out", "inputs.begin()", "outputs.begin()"):
        assert forbidden not in batch_body, f"Forbidden by-value copy token {forbidden!r}"
    assert (
        "encode_single_adamw_leaf(\n"
        "        inputs, i * kAdamWInputCount, outputs, i * kAdamWOutputCount"
        in batch_body
        or "encode_single_adamw_leaf(inputs, i * kAdamWInputCount, outputs, i * kAdamWOutputCount"
        in batch_body
    )

    leaf_body = cpp.split("encode_single_adamw_leaf(", maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
    assert (
        "donate_or_allocate_output(inputs, in_base + pair.input_slot, "
        "outputs[out_base + pair.output_slot], s, d)" in leaf_body
    )

    vec4_body = cpp.split("is_vec4_16b_aligned(", maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
    for slot in (0, 1, 3):
        assert f"outputs[out_base + {slot}u]" in vec4_body


def test_fix_mlx6_shared_ptr_use_count_offset_vs_by_value_gcc26() -> None:
    """[FIX-MLX-6]: Prove offset indexing preserves use_count()==1 while slice copy breaks it."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    gxx = shutil.which("g++")
    if gxx is None:
        return
    probe = r"""
#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <vector>

struct Arr {
  std::shared_ptr<int> desc;
  bool is_donatable() const noexcept { return desc.use_count() == 1; }
};

int main() {
  constexpr std::size_t kIn = 9u;
  constexpr std::size_t kLeaves = 3u;
  constexpr std::array<std::size_t, 5> kStateSlots = {0u, 2u, 3u, 4u, 5u};
  std::vector<Arr> inputs;
  inputs.reserve(kLeaves * kIn);
  for (std::size_t i = 0u; i < kLeaves * kIn; ++i) {
    inputs.push_back(Arr{std::make_shared<int>(static_cast<int>(i))});
  }

  // Offset indexing preserves use_count() == 1 across all leaves.
  for (std::size_t leaf = 0u; leaf < kLeaves; ++leaf) {
    const std::size_t base = leaf * kIn;
    for (std::size_t slot : kStateSlots) {
      assert(inputs[base + slot].is_donatable());
    }
  }

  // By-value slicing raises use_count() to 2 and destroys donation eligibility.
  std::vector<std::vector<Arr>> sliced_in(kLeaves);
  for (std::size_t leaf = 0u; leaf < kLeaves; ++leaf) {
    const std::ptrdiff_t base = static_cast<std::ptrdiff_t>(leaf * kIn);
    sliced_in[leaf].assign(inputs.begin() + base,
                           inputs.begin() + base + static_cast<std::ptrdiff_t>(kIn));
    for (std::size_t slot : kStateSlots) {
      assert(sliced_in[leaf][slot].desc.use_count() == 2);
      assert(!sliced_in[leaf][slot].is_donatable());
    }
  }
  return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        bin_path = Path(td) / "probe_use_count"
        for extra in ([], ["-fcontracts"]):
            proc = subprocess.run(
                [
                    gxx,
                    "-std=c++26",
                    *extra,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(bin_path),
                ],
                input=probe,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"extra={extra} stderr={proc.stderr}"
            run_proc = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
            assert run_proc.returncode == 0, f"extra={extra} run stderr={run_proc.stderr}"


def test_fix_mlx7_cmake_path_a_path_b_failclosed_and_setup_probe(monkeypatch) -> None:
    """[FIX-MLX-7]: Verify CMake Path A/B/fail-closed branches and setup.py probe behavior."""
    import importlib.util
    import subprocess

    from conftest import REPO_ROOT

    cpp_dir = REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive"
    cmake = (cpp_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    for required in (
        "xcrun -sdk macosx --find metal",
        "xcrun -sdk macosx --find metallib",
        "elseif(ZIPSR_ALLOW_RUNTIME_METAL_COMPILE)",
        "POST_BUILD",
        "-E copy_if_different",
        "$<TARGET_FILE_DIR:zipsr_mlx_ext>/zipsr_metal.metal",
        'message(FATAL_ERROR "Xcode metal/metallib CLI unavailable and '
        'ZIPSR_ALLOW_RUNTIME_METAL_COMPILE=OFF")',
        "-std=metal3.1 -fmath-mode=safe",
        "add_dependencies(zipsr_mlx_ext zipsr_metallib)",
    ):
        assert required in cmake, f"Missing CMake token: {required}"

    idx_if = cmake.index("if(_ZIPSR_XCRUN_METAL_RC EQUAL 0 AND _ZIPSR_XCRUN_METALLIB_RC EQUAL 0)")
    idx_elseif = cmake.index("elseif(ZIPSR_ALLOW_RUNTIME_METAL_COMPILE)")
    idx_else = cmake.index("else()", idx_elseif)
    assert idx_if < idx_elseif < idx_else
    path_b_seg = cmake[idx_elseif:idx_else]
    assert "xcrun -sdk macosx metal" not in path_b_seg
    assert "xcrun -sdk macosx metallib" not in path_b_seg

    setup_path = cpp_dir / "setup.py"
    spec = importlib.util.spec_from_file_location("zipsr_cpp_primitive_setup", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    monkeypatch.setattr(mod.shutil, "which", lambda _name: "/usr/bin/cmake")

    def fake_run_missing_xcrun(cmd, **_kwargs):
        if cmd[0] == "xcrun":
            return subprocess.CompletedProcess(cmd, 1, "", "")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run_missing_xcrun)
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=True) == []
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=False) == [
        "xcrun-metal-sdk:metal",
        "xcrun-metal-sdk:metallib",
    ]

    def fake_run_no_xcrun_binary(cmd, **_kwargs):
        if cmd[0] == "xcrun":
            raise FileNotFoundError("xcrun not found")
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mod.subprocess, "run", fake_run_no_xcrun_binary)
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=True) == []
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=False) == [
        "xcrun-metal-sdk:metal",
        "xcrun-metal-sdk:metallib",
    ]

    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    assert "cmake" in mod._probe_build_prereqs(allow_runtime_metal_compile=True)

    monkeypatch.setattr(mod.shutil, "which", lambda _name: "/usr/bin/cmake")

    def fake_run_missing_mod(cmd, **_kwargs):
        if cmd[0] == "xcrun":
            return subprocess.CompletedProcess(cmd, 1, "", "")
        return subprocess.CompletedProcess(cmd, 1, "", "ModuleNotFoundError")

    monkeypatch.setattr(mod.subprocess, "run", fake_run_missing_mod)
    assert mod._probe_build_prereqs(allow_runtime_metal_compile=True) == [
        "python-module:mlx.core",
        "python-module:nanobind",
    ]

    monkeypatch.setenv("ZIPSR_ALLOW_RUNTIME_METAL_COMPILE", "0")
    assert mod._allow_runtime_metal_compile_from_env() is False
    monkeypatch.delenv("ZIPSR_ALLOW_RUNTIME_METAL_COMPILE", raising=False)
    assert mod._allow_runtime_metal_compile_from_env() is True


def test_fix_mlx8_to_11_mlx033_nanobind_domain_and_public_contiguous_api(
    tmp_path, monkeypatch
) -> None:
    """[FIX-MLX-8..11]: Verify NB_DOMAIN mlx, Python_EXECUTABLE/MLX_DIR, and mlx 0.33.0 APIs."""
    import importlib.util
    import sys

    from conftest import REPO_ROOT

    cpp_dir = REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive"
    cmake = (cpp_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    nb_block = cmake.split("nanobind_add_module(", maxsplit=1)[1].split(")", maxsplit=1)[0]
    assert "NB_DOMAIN mlx" in nb_block
    idx_nb = cmake.index("nanobind_add_module(")
    idx_opt = cmake.index(
        "target_compile_options(zipsr_mlx_ext PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${A2O_CXX_DIALECT_FLAG}>)"
    )
    assert idx_opt > idx_nb
    assert "-std=metal3.1 -fmath-mode=safe" in cmake and "FATAL_ERROR" in cmake

    setup_src = (cpp_dir / "setup.py").read_text(encoding="utf-8")
    assert "-DPython_EXECUTABLE=" in setup_src
    assert "-DMLX_DIR=" in setup_src
    spec = importlib.util.spec_from_file_location(
        "zipsr_cpp_primitive_setup_fix8", cpp_dir / "setup.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "executable", "/opt/venv/bin/python3.12")

    mlx_no_cfg = tmp_path / "mlx_no_cfg"
    mlx_no_cfg.mkdir()
    cmd_off = mod._build_cmake_configure_cmd(
        cpp_dir, tmp_path / "build", str(mlx_no_cfg), "/opt/nb", allow_runtime_metal=False
    )
    assert "-DPython_EXECUTABLE=/opt/venv/bin/python3.12" in cmd_off
    assert f"-DCMAKE_PREFIX_PATH={mlx_no_cfg};/opt/nb" in cmd_off
    assert "-DZIPSR_ALLOW_RUNTIME_METAL_COMPILE=OFF" in cmd_off
    assert not any(arg.startswith("-DMLX_DIR=") for arg in cmd_off)

    mlx_with_cfg = tmp_path / "mlx_with_cfg"
    cmake_cfg_dir = mlx_with_cfg / "share" / "cmake" / "MLX"
    cmake_cfg_dir.mkdir(parents=True)
    (cmake_cfg_dir / "MLXConfig.cmake").write_text("# mock\n", encoding="utf-8")
    cmd_on = mod._build_cmake_configure_cmd(
        cpp_dir, tmp_path / "build", str(mlx_with_cfg), "/opt/nb", allow_runtime_metal=True
    )
    assert "-DPython_EXECUTABLE=/opt/venv/bin/python3.12" in cmd_on
    assert f"-DCMAKE_PREFIX_PATH={mlx_with_cfg};/opt/nb" in cmd_on
    assert "-DZIPSR_ALLOW_RUNTIME_METAL_COMPILE=ON" in cmd_on
    assert f"-DMLX_DIR={cmake_cfg_dir}" in cmd_on

    cpp = (cpp_dir / "zipsr_mlx_primitive.cpp").read_text(encoding="utf-8")
    for required in (
        '#include "mlx/ops.h"',
        "mlx::core::contiguous(",
        "ensure_row_contiguous(",
        "require_row_contiguous(",
        "@formal:donation_guard",
        "@formal:threadgroup_bounds",
        "@formal:nocopy_alignment",
        "array_desc_use_count == 1u &&",
    ):
        assert required in cpp, f"Missing required token in zipsr_mlx_primitive.cpp: {required}"
    assert cpp.count("mlx::core::metal::get_command_encoder(s)") == 4

    for forbidden in (
        "mlx::core::copy_gpu",
        "d.get_command_encoder(",
        "d.add_temporary(",
        "mlx/backend/gpu/copy.h",
    ):
        assert forbidden not in cpp, f"Forbidden legacy mlx token remained: {forbidden}"

    for entry in (
        "std::vector<mlx::core::array> zipsr_inplace_step(",
        "std::vector<std::vector<mlx::core::array>> zipsr_inplace_step_batch(",
        "std::vector<mlx::core::array> zipsr_muon_int8_step(",
        "mlx::core::array zipsr_muon_writeback(",
    ):
        body = cpp.split(entry, maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
        assert "ensure_row_contiguous(" in body, f"{entry} missing ensure_row_contiguous"


def test_m4_reg2_and_reg3_lazy_contiguous_and_sibling_donation_guards() -> None:
    """[M4-REG-2/3]: Guard is_available() before flags().row_contiguous and sibling ref release."""
    from conftest import REPO_ROOT

    cpp = (
        REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive" / "zipsr_mlx_primitive.cpp"
    ).read_text(encoding="utf-8")

    # [M4-REG-2]: Unevaluated lazy arrays default Flags to {true, true, true} in MLX 0.33.0.
    erc = cpp.split("inline mlx::core::array ensure_row_contiguous(", maxsplit=1)[1].split(
        "\n}\n", maxsplit=1
    )[0]
    assert "if (src.is_available() && src.flags().row_contiguous)" in erc
    assert "mlx::core::contiguous(src, /*allow_col_major=*/false, s);" in erc

    # [M4-REG-3]: Multi-output sibling ArrayDesc::inputs clearing guarded by !is_tracer() & non-owner.
    rel = cpp.split("inline void release_non_owner_sibling_inputs(", maxsplit=1)[1].split(
        "\n}\n", maxsplit=1
    )[0]
    assert "if (o.is_tracer())" in rel
    assert "&o.inputs() != &inputs" in rel
    assert "o.inputs().size() == inputs.size()" in rel
    assert "o.inputs().clear();" in rel
    assert cpp.count("release_non_owner_sibling_inputs(inputs, outputs);") == 3
    for eval_sig in (
        "void ZipSRInplaceStepPrimitive::eval_gpu(",
        "void ZipSRMuonInt8Primitive::eval_gpu(",
        "void ZipSRBatchInplaceStepPrimitive::eval_gpu(",
    ):
        body = cpp.split(eval_sig, maxsplit=1)[1].split("\n}\n", maxsplit=1)[0]
        assert "release_non_owner_sibling_inputs(inputs, outputs);" in body


def test_emb_rowv_metal_kernel_and_cpp_primitive_hygiene() -> None:
    """Verify emb_rowv 12/31 slots, [BC-U3-MLX-COLD], C++26 Primitive reuse, and ABI parity."""
    import re
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path

    from conftest import REPO_ROOT

    metal = METAL_PATH.read_text(encoding="utf-8")
    k5 = metal.split("kernel void zipsr_emb_rowv_dense_kernel", maxsplit=1)[1]
    sig_part = k5.split(") {", maxsplit=1)[0]
    slots = [int(m) for m in re.findall(r"\[\[buffer\((\d+)\)\]\]", sig_part)]
    assert slots == list(range(12)), f"Expected 12/31 slots in emb_rowv, got {slots}"
    for req in (
        "threadgroup float s_sum_g2[2];",
        "threadgroup uint s_nz_u[2];",
        "threadgroup uint s_sc_nz_u[2];",
        "threadgroup float s_amax[2];",
        "in_place_donated",
        "ForceCopyOnCold",
        '[[host_name("zipsr_emb_rowv_dense_f32g")]]',
        '[[host_name("zipsr_emb_rowv_dense_bf16g")]]',
        '[[host_name("zipsr_emb_rowv_dense_f32g_copy")]]',
        '[[host_name("zipsr_emb_rowv_dense_bf16g_copy")]]',
    ):
        assert req in k5, f"Missing required emb_rowv Metal token: {req}"
    assert "| 256u" not in k5

    cpp_dir = REPO_ROOT / "src" / "zipsr_mlx" / "staging" / "cpp_primitive"
    emb_hpp = (cpp_dir / "zipsr_emb_rowv_primitive.hpp").read_text(encoding="utf-8")
    emb_cpp = (cpp_dir / "zipsr_emb_rowv_primitive.cpp").read_text(encoding="utf-8")
    bindings = (cpp_dir / "bindings.cpp").read_text(encoding="utf-8")
    cmake = (cpp_dir / "CMakeLists.txt").read_text(encoding="utf-8")
    assert "nanobind/nanobind.h" not in emb_hpp
    assert "zipsr_emb_rowv_primitive.cpp" in cmake
    assert "zipsr_emb_rowv_dense_step" in bindings and "emb_rowv_donation_map" in bindings
    assert "src.is_available() && src.flags().row_contiguous" in emb_cpp
    assert "release_non_owner_sibling_inputs(inputs, outputs);" in emb_cpp
    assert "if (o.is_tracer())" in emb_cpp
    assert "load_zipsr_metal_library(d, resolve_ext_dir())" in emb_cpp
    assert "mlx::core::metal::get_command_encoder(s)" in emb_cpp
    bound = {
        int(s) for s in re.findall(r"enc\.set_(?:input|output)_array\([^,]+,\s*(\d+)\)", emb_cpp)
    }
    assert bound == set(range(12))
    assert "copy_gpu" not in emb_cpp and "waitUntilCompleted" not in emb_cpp
    assert not (REPO_ROOT / "src" / "zipsr_mlx" / "kernels" / "cpp_primitive").exists()

    gxx = shutil.which("g++")
    if gxx is None:
        return
    probe = r"""
#include "zipsr_formal_guards.hpp"
static_assert(zipsr_mlx::guards::kEmbRowvDonationPairs.size() == 4u);
static_assert(zipsr_mlx::guards::kEmbRowvReadonlySlots.size() == 4u);
static_assert(zipsr_mlx::guards::buffer_slot_count_ok(12u));
static_assert(zipsr_mlx::guards::donation_map_excludes_readonly(
    zipsr_mlx::guards::kEmbRowvDonationPairs,
    zipsr_mlx::guards::kEmbRowvReadonlySlots, 8u, 4u));
int main() { return 0; }
"""
    with tempfile.TemporaryDirectory() as td:
        for extra in ([], ["-fcontracts"]):
            proc = subprocess.run(
                [
                    gxx,
                    "-std=c++26",
                    *extra,
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    f"-I{cpp_dir}",
                    "-x",
                    "c++",
                    "-",
                    "-o",
                    str(Path(td) / "probe_emb"),
                ],
                input=probe,
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, f"extra={extra} stderr={proc.stderr}"
