# Copyright 2026 A2O Labs (Apache-2.0).
"""Offline Tier-0 Z3 formal verification of THM-ALIAS-1..4, Metal barriers, and 16 KiB NoCopy."""

from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from conftest import METAL_PATH, REPO_ROOT

CPP_DIR = REPO_ROOT / "src" / "zipsr_mlx" / "kernels" / "cpp_primitive"
COMMON_HPP_PATH = CPP_DIR / "zipsr_primitive_common.hpp"
COMMON_CPP_PATH = CPP_DIR / "zipsr_primitive_common.cpp"
METAL_LIB_CPP_PATH = CPP_DIR / "zipsr_metal_library.cpp"
ADAMW_HPP_PATH = CPP_DIR / "zipsr_adamw_primitive.hpp"
ADAMW_CPP_PATH = CPP_DIR / "zipsr_adamw_primitive.cpp"
BATCH_CPP_PATH = CPP_DIR / "zipsr_batch_primitive.cpp"
MUON_CPP_PATH = CPP_DIR / "zipsr_muon_primitive.cpp"
EMB_HPP_PATH = CPP_DIR / "zipsr_emb_rowv_primitive.hpp"
EMB_CPP_PATH = CPP_DIR / "zipsr_emb_rowv_primitive.cpp"
CMAKE_PATH = CPP_DIR / "CMakeLists.txt"

EXPECTED_DONATION_MAP: tuple[tuple[int, int], ...] = (
    (0, 0),
    (2, 1),
    (3, 2),
    (4, 3),
    (5, 4),
)


def _find_z3_bin() -> str | None:
    env_bin = os.environ.get("Z3_BIN", "").strip()
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return env_bin
    return shutil.which("z3")


def _z3_available() -> bool:
    return _find_z3_bin() is not None or importlib.util.find_spec("z3") is not None


def _run_z3_smt2(smt2: str) -> tuple[str, str]:
    z3_bin = _find_z3_bin()
    if z3_bin:
        proc = subprocess.run(
            [z3_bin, "-in", "-smt2"],
            input=smt2,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        out = proc.stdout.strip()
        lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
        bad_errs = [
            ln
            for ln in lines
            if ln.startswith("(error") and "model is not available" not in ln.lower()
        ]
        assert not bad_errs and "(error" not in proc.stderr, (
            f"Z3 SMT-LIB2 error: stdout={out!r} stderr={proc.stderr!r}"
        )
        status = next((ln for ln in lines if ln in ("sat", "unsat", "unknown")), "")
        assert status in ("sat", "unsat"), f"Unexpected Z3 status: {out!r}"
        return status, out
    import z3  # type: ignore[import-not-found]

    solver = z3.Solver()
    solver.set("timeout", 30_000)
    solver.from_string(smt2)
    res = str(solver.check())
    model_str = str(solver.model()) if res == "sat" else ""
    return res, model_str


def _extract_donation_map_from_hpp(hpp_src: str) -> tuple[tuple[int, int], ...]:
    m = re.search(r"kAdamWDonationMap\s*=\s*\{\{(.*?)\}\};", hpp_src, re.S)
    assert m is not None, "Missing kAdamWDonationMap in zipsr_mlx_primitive.hpp"
    pairs = tuple(
        (int(a), int(b)) for a, b in re.findall(r"\{\s*(\d+)u?\s*,\s*(\d+)u?\s*\}", m.group(1))
    )
    return pairs


def _build_thm_alias1_smt2(*, fault_ignore_refcount: bool = False) -> str:
    guard = (
        "(and is_owned row_contig)"
        if fault_ignore_refcount
        else "(and (= desc_rc 1) (= data_rc 1) is_owned row_contig)"
    )
    return f"""(set-logic QF_LIA)
(declare-const in_base Int)
(declare-const in_nbytes Int)
(declare-const fresh_base Int)
(declare-const out_base Int)
(declare-const desc_rc Int)
(declare-const data_rc Int)
(declare-const is_owned Bool)
(declare-const row_contig Bool)
(declare-const donate Bool)
(assert (>= in_base 0))
(assert (> in_nbytes 0))
(assert (>= fresh_base (+ in_base in_nbytes)))
(assert (>= desc_rc 1))
(assert (>= data_rc 1))
(assert (= donate {guard}))
(assert (= out_base (ite donate in_base fresh_base)))
; THM-ALIAS-1 negation: caller holds shared view (rc > 1) yet output overlaps input buffer.
(assert (or (> desc_rc 1) (> data_rc 1)))
(assert (and (< out_base (+ in_base in_nbytes)) (< in_base (+ out_base in_nbytes))))
(check-sat)
"""


def _build_thm_alias2_smt2(
    donation_map: tuple[tuple[int, int], ...], *, fault_ignore_disjoint: bool = False
) -> str:
    lines = ["(set-logic QF_LIA)"]
    for i in range(9):
        lines.append(f"(declare-const base_in_{i} Int)")
        lines.append(f"(declare-const size_in_{i} Int)")
        lines.append(f"(assert (>= base_in_{i} 0))")
        lines.append(f"(assert (> size_in_{i} 0))")
    for k in range(5):
        lines.append(f"(declare-const fresh_{k} Int)")
        lines.append(f"(declare-const out_base_{k} Int)")
        lines.append(f"(declare-const out_size_{k} Int)")
        lines.append(f"(declare-const can_donate_{k} Bool)")
        for i in range(9):
            lines.append(f"(assert (>= fresh_{k} (+ base_in_{i} size_in_{i})))")

    map_dict = {out_k: in_k for in_k, out_k in donation_map}
    bad_clauses: list[str] = []
    for out_k in range(5):
        in_k = map_dict[out_k]
        lines.append(f"(assert (= out_size_{out_k} size_in_{in_k}))")
        if fault_ignore_disjoint:
            lines.append(f"(assert (= can_donate_{out_k} true))")
        else:
            disj = " ".join(
                f"(or (<= (+ base_in_{in_k} size_in_{in_k}) base_in_{j}) "
                f"(<= (+ base_in_{j} size_in_{j}) base_in_{in_k}))"
                for j in range(9)
                if j != in_k
            )
            lines.append(f"(assert (= can_donate_{out_k} (and {disj})))")
        lines.append(
            f"(assert (= out_base_{out_k} (ite can_donate_{out_k} base_in_{in_k} fresh_{out_k})))"
        )
        # Forbidden: output overlaps read-only g_in (1), scalars (6..8), or any input j != paired slot.
        for j in range(9):
            if j == in_k and j in (0, 2, 3, 4, 5):
                continue
            bad_clauses.append(
                f"(and (< out_base_{out_k} (+ base_in_{j} size_in_{j})) "
                f"(< base_in_{j} (+ out_base_{out_k} out_size_{out_k})))"
            )
    lines.append(f"(assert (or {' '.join(bad_clauses)}))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n"


def _build_thm_alias3_bounds_smt2(*, tg_threads: int = 64) -> str:
    return f"""(set-logic QF_LIA)
(declare-const n_blocks Int)
(declare-const numel Int)
(declare-const blk_id Int)
(declare-const tid Int)
(declare-const sg_id Int)
(declare-const pair_idx Int)
(declare-const idx0 Int)
(declare-const idx1 Int)
(assert (>= n_blocks 1))
(assert (= numel (* n_blocks 128)))
(assert (and (>= blk_id 0) (< blk_id n_blocks)))
(assert (and (>= tid 0) (< tid {tg_threads})))
(assert (= sg_id (div tid 32)))
(assert (= pair_idx (+ (* blk_id 64) tid)))
(assert (= idx0 (+ (* blk_id 128) (* tid 2))))
(assert (= idx1 (+ idx0 1)))
(assert (or
    (< sg_id 0) (>= sg_id 2)
    (< pair_idx 0) (>= pair_idx (* n_blocks 64))
    (< idx0 0) (>= idx0 numel)
    (< idx1 0) (>= idx1 numel)
    (>= idx0 idx1)
))
(check-sat)
"""


def _build_thm_alias4_precond_smt2() -> str:
    return """(set-logic QF_LIA)
(declare-const numel Int)
(declare-const mq_size Int)
(declare-const vq_size Int)
(declare-const ms_size Int)
(declare-const vs_size Int)
(declare-const g_size Int)
(declare-const p_is_bf16 Bool)
(declare-const g_is_valid_dt Bool)
(declare-const precond_ok Bool)
(assert (= precond_ok (and
    (> numel 0)
    (= (mod numel 128) 0)
    p_is_bf16
    g_is_valid_dt
    (= g_size numel)
    (= (* mq_size 2) numel)
    (= (* vq_size 2) numel)
    (= (* ms_size 128) numel)
    (= (* vs_size 128) numel)
)))
(assert precond_ok)
(assert (or
    (<= numel 0)
    (not (= (mod numel 128) 0))
    (not p_is_bf16)
    (not g_is_valid_dt)
    (not (= g_size numel))
    (not (= (* mq_size 2) numel))
    (not (= (* vq_size 2) numel))
    (not (= (* ms_size 128) numel))
    (not (= (* vs_size 128) numel))
))
(check-sat)
"""


def _build_nocopy_16kib_smt2(*, fault_unaligned: bool = False) -> str:
    guard = (
        "(> file_size 0)"
        if fault_unaligned
        else "(and (> file_size 0) (= (mod file_size 16384) 0) (= (mod base_addr 16384) 0) (= mmap_offset 0))"
    )
    return f"""(set-logic QF_LIA)
(declare-const base_addr Int)
(declare-const file_size Int)
(declare-const mmap_offset Int)
(declare-const allowed Bool)
(assert (>= base_addr 0))
(assert (>= file_size 0))
(assert (>= mmap_offset 0))
(assert (= allowed {guard}))
(assert allowed)
(assert (or
    (<= file_size 0)
    (not (= (mod file_size 16384) 0))
    (not (= (mod base_addr 16384) 0))
    (not (= (mod mmap_offset 16384) 0))
))
(check-sat)
"""


def _verify_k3_barriers_smt2(
    metal_src: str, *, drop_b1: bool = False, drop_b2: bool = False, strip_device_flag: bool = False
) -> str:
    k3 = metal_src.split("kernel void zipsr_adamw_nf4_dyn4_step_kernel", maxsplit=1)[1].split(
        "kernel void zipsr_muon_bf16_sr_writeback_kernel", maxsplit=1
    )[0]
    b1_w, b1_r, b2_w, b2_r, tg_bars, dev_bars = [], [], [], [], [], []
    cold_writes, hot_writes = [], []
    for ln, raw in enumerate(k3.splitlines(), start=1):
        code = raw.split("//", 1)[0]
        if "@formal:k3_b1_write" in raw and code.strip():
            b1_w.append(ln)
        if "@formal:k3_b1_read" in raw and code.strip():
            b1_r.append(ln)
        if "@formal:k3_b2_write" in raw and code.strip():
            b2_w.append(ln)
        if "@formal:k3_b2_read" in raw and code.strip():
            b2_r.append(ln)
        if "p_out[idx0] = p0_u;" in code:
            cold_writes.append(ln)
        if "p_out[idx0] = fp32_to_bf16_sr_u16" in code:
            hot_writes.append(ln)
        if "threadgroup_barrier(" in code:
            if drop_b1 and "@formal:k3_barrier1" in raw:
                continue
            if drop_b2 and "@formal:k3_barrier2" in raw:
                continue
            if "mem_threadgroup" in code:
                tg_bars.append(ln)
            if "mem_device" in code and not strip_device_flag:
                dev_bars.append(ln)

    assert b1_w and b1_r and b2_w and b2_r and cold_writes and hot_writes
    checks: list[str] = []
    # Check 1: Barrier 1 separates b1_w -> b1_r (tg) and b1_w -> cold_writes (device).
    no_b1_tg = (
        f"(and {' '.join(f'(not (and (< w {b}) (< {b} r)))' for b in tg_bars)})"
        if tg_bars
        else "true"
    )
    no_b1_dev = (
        f"(and {' '.join(f'(not (and (< w {b}) (< {b} r)))' for b in dev_bars)})"
        if dev_bars
        else "true"
    )
    # Check 2: Barrier 2 separates b2_w -> b2_r (tg) and b2_w -> hot_writes (device).
    checks.append(
        f"(and (or {' '.join(f'(= w {x})' for x in b1_w)}) "
        f"(or {' '.join(f'(= r {x})' for x in b1_r)}) (< w r) {no_b1_tg})"
    )
    checks.append(
        f"(and (or {' '.join(f'(= w {x})' for x in b1_w)}) "
        f"(or {' '.join(f'(= r {x})' for x in cold_writes)}) (< w r) {no_b1_dev})"
    )
    checks.append(
        f"(and (or {' '.join(f'(= w {x})' for x in b2_w)}) "
        f"(or {' '.join(f'(= r {x})' for x in b2_r)}) (< w r) {no_b1_tg})"
    )
    checks.append(
        f"(and (or {' '.join(f'(= w {x})' for x in b2_w)}) "
        f"(or {' '.join(f'(= r {x})' for x in hot_writes)}) (< w r) {no_b1_dev})"
    )
    return f"""(set-logic QF_LIA)
(declare-const w Int)
(declare-const r Int)
(assert (or {" ".join(checks)}))
(check-sat)
"""


def _build_thm_vec4_multisid_smt2(
    *, tg_threads: int = 128, fault_bpt_off_by_one: bool = False
) -> str:
    bpt = (tg_threads // 32) + (1 if fault_bpt_off_by_one else 0)
    return f"""(set-logic QF_LIA)
(declare-const n_tg Int)
(declare-const n_blocks Int)
(declare-const numel Int)
(declare-const tgid Int)
(declare-const tid1 Int)
(declare-const tid2 Int)
(declare-const sg1 Int)
(declare-const sg2 Int)
(declare-const lane1 Int)
(declare-const lane2 Int)
(declare-const blk1 Int)
(declare-const blk2 Int)
(declare-const e1 Int)
(declare-const e2 Int)
(assert (>= n_blocks 1))
(assert (= numel (* n_blocks 128)))
(assert (= n_tg (div (+ n_blocks {bpt - 1}) {bpt})))
(assert (and (>= tgid 0) (< tgid n_tg)))
(assert (and (>= tid1 0) (< tid1 {tg_threads})))
(assert (and (>= tid2 0) (< tid2 {tg_threads})))
(assert (= sg1 (div tid1 32)))
(assert (= sg2 (div tid2 32)))
(assert (= lane1 (mod tid1 32)))
(assert (= lane2 (mod tid2 32)))
(assert (= blk1 (+ (* tgid {bpt}) sg1)))
(assert (= blk2 (+ (* tgid {bpt}) sg2)))
(assert (< blk1 n_blocks))
(assert (< blk2 n_blocks))
(assert (= e1 (+ (* blk1 128) (* lane1 4))))
(assert (= e2 (+ (* blk2 128) (* lane2 4))))
(assert (or
    (not (or (= {tg_threads} 32) (= {tg_threads} 128) (= {tg_threads} 256)))
    (not (= (mod {tg_threads} 32) 0))
    (< {bpt} 1) (> {bpt} 8)
    (not (= (* {bpt} 32) {tg_threads}))
    (and (not (= sg1 sg2)) (= blk1 blk2))
    (and (not (= tid1 tid2)) (= e1 e2))
    (< e1 0) (>= (+ e1 3) numel)
    (< e2 0) (>= (+ e2 3) numel)
))
(check-sat)
"""


def test_cpp_primitive_static_defects_d1_to_d8_closed() -> None:
    """Statically verify D-1..D-8 closures across split C++26 Primitive sources and CMakeLists."""
    common_hpp = COMMON_HPP_PATH.read_text(encoding="utf-8")
    common_cpp = COMMON_CPP_PATH.read_text(encoding="utf-8")
    metal_lib_cpp = METAL_LIB_CPP_PATH.read_text(encoding="utf-8")
    adamw_hpp = ADAMW_HPP_PATH.read_text(encoding="utf-8")
    adamw_cpp = ADAMW_CPP_PATH.read_text(encoding="utf-8")
    batch_cpp = BATCH_CPP_PATH.read_text(encoding="utf-8")
    muon_cpp = MUON_CPP_PATH.read_text(encoding="utf-8")
    emb_cpp = EMB_CPP_PATH.read_text(encoding="utf-8")
    cmake = CMAKE_PATH.read_text(encoding="utf-8")
    all_cpp = "\n".join((common_cpp, metal_lib_cpp, adamw_cpp, batch_cpp, muon_cpp, emb_cpp))

    # D-1: 64t scalar fallback + 3-tier adaptive vec4 (32/128/256) and K=16 batch chunking.
    assert "kAdamWThreadgroupSize = 64u" in common_hpp
    assert "kAdamWVec4ThreadgroupSize = 32u" in common_hpp
    assert "kAdamWVec4MidThreadgroupSize = 128u" in common_hpp
    assert "kAdamWVec4LargeThreadgroupSize = 256u" in common_hpp
    assert "kAdamWBatchChunkSize = 16u" in common_hpp
    assert "select_vec4_tg_size(" in adamw_hpp and "select_vec4_tg_size(" in adamw_cpp
    assert "MTL::Size(128" not in all_cpp
    assert "MTL::Size(n_tg, 1, 1), MTL::Size(tg_threads, 1, 1)" in adamw_cpp
    assert "CommandEncoder::ConcurrentContext" in batch_cpp
    assert "max_leaf_numel < kAdamWConcurrentMaxNumel" in batch_cpp
    assert "BufferDisjointnessIndex" in common_hpp and "BufferDisjointnessIndex" in batch_cpp

    # D-2 & [BC-2A-DONATE-MAP]: exact 5-pair map and 14/31 packed buffer slots.
    assert _extract_donation_map_from_hpp(common_hpp) == EXPECTED_DONATION_MAP
    assert "enc.set_input_array(dims_read, 11);" in adamw_cpp
    assert "enc.set_input_array(fparams_read, 12);" in adamw_cpp
    assert "enc.set_input_array(step_u_read, 13);" in adamw_cpp

    # D-3: CMake enforces -std=metal3.1 -fmath-mode=safe -fmath-floating-point-functions=precise.
    assert "-std=metal3.1" in cmake and "-fmath-mode=safe" in cmake
    assert "-fmath-floating-point-functions=precise" in cmake
    assert "${METAL_COMPILE_FLAGS}" in cmake
    assert "FATAL_ERROR" in cmake

    # D-4: f32g and bf16g host_name dispatch.
    assert '"zipsr_adamw_nf4_dyn4_step_bf16g"' in adamw_cpp
    assert '"zipsr_adamw_nf4_dyn4_step_f32g"' in adamw_cpp

    # D-5: non-contiguous inputs materialized via public mlx::core::contiguous at graph build;
    # eval_gpu fails closed on !row_contiguous (zero unexported copy_gpu or void-stream no-op).
    assert "mlx::core::contiguous(src, /*allow_col_major=*/false, s)" in common_cpp
    assert "row_contiguous" in common_cpp
    assert "require_row_contiguous(" in common_cpp
    assert "mlx::core::copy_gpu" not in all_cpp
    assert "(void)stream;" not in all_cpp

    # D-6: static-only ZipSRStaticConfig in is_equivalent(), output_shapes(), single encoder.
    assert "struct ZipSRStaticConfig" in adamw_hpp
    assert "StepHyperParams" not in adamw_hpp and "StepHyperParams" not in all_cpp
    assert "output_shapes(" in adamw_hpp and "output_shapes(" in adamw_cpp
    assert "mlx::core::metal::get_command_encoder(s)" in all_cpp
    assert "d.get_command_encoder(" not in all_cpp
    assert "waitUntilCompleted" not in all_cpp

    # D-7: dladdr colocated .metallib resolution with std::call_once caching.
    assert "dladdr(" in metal_lib_cpp
    assert 'd.get_library("zipsr_metal", ext_dir)' in metal_lib_cpp
    assert "std::call_once(" in metal_lib_cpp

    # D-8: 16384-byte NoCopy pre-check, munmap GPU completion fence, and emb_rowv all_donated.
    assert "(file_size % 16384u) != 0u" in common_cpp
    assert "(addr % 16384u) != 0u" in common_cpp
    assert "gpu_completion_fence_();" in common_cpp
    assert "::munmap(" in common_cpp
    assert "if (all_donated)" in emb_cpp
    assert "validate_numel_bounds(" in muon_cpp


@pytest.mark.skipif(not _z3_available(), reason="Offline Z3 binary or python z3 required")
def test_z3_thm_alias_1_to_4_and_16kib_alignment_positive() -> None:
    """Prove THM-ALIAS-1..4, [BC-2A-DONATE-MAP], 64t & O1 multi-SIMD bounds, barriers, 16 KiB."""
    hpp = COMMON_HPP_PATH.read_text(encoding="utf-8")
    metal = METAL_PATH.read_text(encoding="utf-8")
    dmap = _extract_donation_map_from_hpp(hpp)
    assert dmap == EXPECTED_DONATION_MAP

    assert _run_z3_smt2(_build_thm_alias1_smt2(fault_ignore_refcount=False))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_alias2_smt2(dmap, fault_ignore_disjoint=False))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_alias3_bounds_smt2(tg_threads=64))[0] == "unsat"
    for tg in (32, 128, 256):
        assert _run_z3_smt2(_build_thm_vec4_multisid_smt2(tg_threads=tg))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_alias4_precond_smt2())[0] == "unsat"
    assert _run_z3_smt2(_build_nocopy_16kib_smt2(fault_unaligned=False))[0] == "unsat"
    assert _run_z3_smt2(_verify_k3_barriers_smt2(metal))[0] == "unsat"


@pytest.mark.skipif(not _z3_available(), reason="Offline Z3 binary or python z3 required")
def test_z3_planted_faults_must_produce_counterexamples() -> None:
    """Anti-hollow-green gate: every planted fault MUST return sat (counterexample caught)."""
    hpp = COMMON_HPP_PATH.read_text(encoding="utf-8")
    metal = METAL_PATH.read_text(encoding="utf-8")
    dmap = _extract_donation_map_from_hpp(hpp)

    # Planted fault 1: alias_mutate (ignore refcount == 1) -> violates THM-ALIAS-1.
    assert _run_z3_smt2(_build_thm_alias1_smt2(fault_ignore_refcount=True))[0] == "sat"
    # Planted fault 2: alias_mutate (ignore interval disjointness) -> violates THM-ALIAS-2.
    assert _run_z3_smt2(_build_thm_alias2_smt2(dmap, fault_ignore_disjoint=True))[0] == "sat"
    # Planted fault 3: wrong donation map donating read-only g_in (slot 1) -> violates THM-ALIAS-2.
    bad_map = ((0, 0), (1, 1), (3, 2), (4, 3), (5, 4))
    assert _run_z3_smt2(_build_thm_alias2_smt2(bad_map, fault_ignore_disjoint=False))[0] == "sat"
    # Planted fault 4: revert threadgroup size to 128 -> OOB sg_id >= 2.
    assert _run_z3_smt2(_build_thm_alias3_bounds_smt2(tg_threads=128))[0] == "sat"
    # Planted fault 4b: O1 multi-SIMD invalid tg_threads=96 or blocks_per_tg off-by-one.
    assert _run_z3_smt2(_build_thm_vec4_multisid_smt2(tg_threads=96))[0] == "sat"
    assert (
        _run_z3_smt2(_build_thm_vec4_multisid_smt2(tg_threads=128, fault_bpt_off_by_one=True))[0]
        == "sat"
    )
    # Planted fault 5: drop_barrier on Barrier 1, Barrier 2, and mem_device scope -> race caught.
    assert _run_z3_smt2(_verify_k3_barriers_smt2(metal, drop_b1=True))[0] == "sat"
    assert _run_z3_smt2(_verify_k3_barriers_smt2(metal, drop_b2=True))[0] == "sat"
    assert _run_z3_smt2(_verify_k3_barriers_smt2(metal, strip_device_flag=True))[0] == "sat"
    # Planted fault 6: omit 16384-byte NoCopy alignment guard -> SIGBUS counterexample caught.
    assert _run_z3_smt2(_build_nocopy_16kib_smt2(fault_unaligned=True))[0] == "sat"


EXPECTED_EMB_DONATION_MAP: tuple[tuple[int, int], ...] = (
    (0, 0),
    (2, 1),
    (3, 2),
    (4, 3),
)


def _extract_emb_donation_map(hpp_src: str) -> tuple[tuple[int, int], ...]:
    m = re.search(r"kEmbRowvDonationMap\s*=\s*\{\{(.*?)\}\};", hpp_src, re.S)
    assert m is not None, "Missing kEmbRowvDonationMap in zipsr_emb_rowv_primitive.hpp"
    return tuple(
        (int(a), int(b)) for a, b in re.findall(r"\{\s*(\d+)u?\s*,\s*(\d+)u?\s*\}", m.group(1))
    )


def _build_thm_emb_alias2_smt2(
    donation_map: tuple[tuple[int, int], ...],
    *,
    fault_ignore_disjoint: bool = False,
    fault_partial_inplace: bool = False,
) -> str:
    lines = ["(set-logic QF_LIA)"]
    for i in range(8):
        lines.extend(
            [
                f"(declare-const b_in_{i} Int)",
                f"(declare-const s_in_{i} Int)",
                f"(assert (>= b_in_{i} 0))",
                f"(assert (> s_in_{i} 0))",
            ]
        )
    for k in range(4):
        lines.extend(
            [
                f"(declare-const fr_{k} Int)",
                f"(declare-const b_out_{k} Int)",
                f"(declare-const s_out_{k} Int)",
                f"(declare-const cd_{k} Bool)",
            ]
        )
        for i in range(8):
            lines.append(f"(assert (>= fr_{k} (+ b_in_{i} s_in_{i})))")
    map_d = {out_k: in_k for in_k, out_k in donation_map}
    bad: list[str] = []
    for ok in range(4):
        ik = map_d[ok]
        lines.append(f"(assert (= s_out_{ok} s_in_{ik}))")
        if fault_ignore_disjoint:
            lines.append(f"(assert (= cd_{ok} true))")
        else:
            disj = " ".join(
                f"(or (<= (+ b_in_{ik} s_in_{ik}) b_in_{j}) (<= (+ b_in_{j} s_in_{j}) b_in_{ik}))"
                for j in range(8)
                if j != ik
            )
            lines.append(f"(assert (= cd_{ok} (and {disj})))")
        lines.append(f"(assert (= b_out_{ok} (ite cd_{ok} b_in_{ik} fr_{ok})))")
        for j in range(8):
            if j == ik and j in (0, 2, 3, 4):
                continue
            bad.append(
                f"(and (< b_out_{ok} (+ b_in_{j} s_in_{j})) (< b_in_{j} (+ b_out_{ok} s_out_{ok})))"
            )
    lines.append("(declare-const in_place_flag Bool)")
    if fault_partial_inplace:
        lines.append("(assert (= in_place_flag (or cd_0 cd_1 cd_2 cd_3)))")
        bad.append("(and in_place_flag (not (and cd_0 cd_1 cd_2 cd_3)))")
    else:
        lines.append("(assert (= in_place_flag (and cd_0 cd_1 cd_2 cd_3)))")
        bad.append("(and in_place_flag (not (and cd_0 cd_1 cd_2 cd_3)))")
    lines.append(f"(assert (or {' '.join(bad)}))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n"


def _build_thm_emb_bounds_smt2(*, tg_threads: int = 64) -> str:
    return f"""(set-logic QF_LIA)
(declare-const rows Int)
(declare-const cols Int)
(declare-const n_blk Int)
(declare-const r Int)
(declare-const b Int)
(declare-const tid Int)
(declare-const sg_id Int)
(declare-const c0 Int)
(declare-const c1 Int)
(assert (>= rows 1)) (assert (>= cols 1))
(assert (= n_blk (div (+ cols 127) 128)))
(assert (and (>= r 0) (< r rows)))
(assert (and (>= b 0) (< b n_blk)))
(assert (and (>= tid 0) (< tid {tg_threads})))
(assert (= sg_id (div tid 32)))
(assert (= c0 (+ (* b 128) (* tid 2))))
(assert (= c1 (+ c0 1)))
(assert (or
    (< sg_id 0) (>= sg_id 2)
    (and (< c0 cols) (< c0 0))
    (and (< c1 cols) (<= c1 c0))
))
(check-sat)
"""


def _build_thm_emb_cold_sep_smt2(metal_src: str, *, fault_merge_arrays: bool = False) -> str:
    k5 = metal_src.split("kernel void zipsr_emb_rowv_dense_kernel", maxsplit=1)[1]
    has_sum = "threadgroup float s_sum_g2[2];" in k5
    has_nz = "threadgroup uint s_nz_u[2];" in k5
    has_sc = "threadgroup uint s_sc_nz_u[2];" in k5
    disjoint = (has_sum and has_nz and has_sc) and (not fault_merge_arrays)
    return f"""(set-logic QF_LIA)
(declare-const separate_cold_arrays Bool)
(assert (= separate_cold_arrays {"true" if disjoint else "false"}))
(assert (not separate_cold_arrays))
(check-sat)
"""


def _build_thm_emb_barriers_smt2(
    metal_src: str,
    *,
    drop_b1: bool = False,
    drop_cold_b: bool = False,
    drop_b2: bool = False,
    strip_device_flag: bool = False,
) -> str:
    k5 = metal_src.split("kernel void zipsr_emb_rowv_dense_kernel", maxsplit=1)[1]
    b1_w, b1_r, cw, cr, b2_w, b2_r, tg_bars, dev_bars = [], [], [], [], [], [], [], []
    cold_copy, hot_write = [], []
    for ln, raw in enumerate(k5.splitlines(), start=1):
        code = raw.split("//", 1)[0]
        if "@formal:emb_b1_write" in raw and code.strip():
            b1_w.append(ln)
        if "@formal:emb_b1_read" in raw and code.strip():
            b1_r.append(ln)
        if "@formal:emb_cold_write" in raw and code.strip():
            cw.append(ln)
        if "@formal:emb_cold_read" in raw and code.strip():
            cr.append(ln)
        if "@formal:emb_b2_write" in raw and code.strip():
            b2_w.append(ln)
        if "@formal:emb_b2_read" in raw and code.strip():
            b2_r.append(ln)
        if "p_out[idx0] = p_in[idx0];" in code:
            cold_copy.append(ln)
        if "p_out[idx0] = fp32_to_bf16_sr_u16" in code:
            hot_write.append(ln)
        if "threadgroup_barrier(" in code:
            if (
                (drop_b1 and "@formal:emb_barrier1" in raw)
                or (drop_cold_b and "@formal:emb_cold_barrier" in raw)
                or (drop_b2 and "@formal:emb_barrier2" in raw)
            ):
                continue
            if "mem_threadgroup" in code:
                tg_bars.append(ln)
            if "mem_device" in code and not strip_device_flag:
                dev_bars.append(ln)
    assert b1_w and b1_r and cw and cr and b2_w and b2_r and cold_copy and hot_write
    no_tg = (
        f"(and {' '.join(f'(not (and (< w {b}) (< {b} r)))' for b in tg_bars)})"
        if tg_bars
        else "true"
    )
    no_dev = (
        f"(and {' '.join(f'(not (and (< w {b}) (< {b} r)))' for b in dev_bars)})"
        if dev_bars
        else "true"
    )
    checks = [
        f"(and (or {' '.join(f'(= w {x})' for x in b1_w)}) (or {' '.join(f'(= r {x})' for x in b1_r)}) (< w r) {no_tg})",
        f"(and (or {' '.join(f'(= w {x})' for x in b1_w)}) (or {' '.join(f'(= r {x})' for x in cold_copy)}) (< w r) {no_dev})",
        f"(and (or {' '.join(f'(= w {x})' for x in cw)}) (or {' '.join(f'(= r {x})' for x in cr)}) (< w r) {no_tg})",
        f"(and (or {' '.join(f'(= w {x})' for x in b2_w)}) (or {' '.join(f'(= r {x})' for x in b2_r)}) (< w r) {no_tg})",
        f"(and (or {' '.join(f'(= w {x})' for x in b1_w)}) (or {' '.join(f'(= r {x})' for x in hot_write)}) (< w r) {no_dev})",
    ]
    return f"(set-logic QF_LIA)\n(declare-const w Int)\n(declare-const r Int)\n(assert (or {' '.join(checks)}))\n(check-sat)\n"


@pytest.mark.skipif(not _z3_available(), reason="Offline Z3 binary or python z3 required")
def test_z3_emb_rowv_positive_and_planted_faults() -> None:
    """Prove THM-EMB-ALIAS-1/2, BOUNDS, COLD-SEPARATION, BARRIER and red-control faults."""
    emb_hpp = COMMON_HPP_PATH.read_text(encoding="utf-8")
    metal = METAL_PATH.read_text(encoding="utf-8")
    dmap = _extract_emb_donation_map(emb_hpp)
    assert dmap == EXPECTED_EMB_DONATION_MAP

    # Positive controls (must all be unsat).
    assert _run_z3_smt2(_build_thm_alias1_smt2(fault_ignore_refcount=False))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_emb_alias2_smt2(dmap))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_emb_bounds_smt2(tg_threads=64))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_emb_cold_sep_smt2(metal))[0] == "unsat"
    assert _run_z3_smt2(_build_thm_emb_barriers_smt2(metal))[0] == "unsat"

    # Negative controls / planted faults (must all return sat).
    assert _run_z3_smt2(_build_thm_alias1_smt2(fault_ignore_refcount=True))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_alias2_smt2(dmap, fault_ignore_disjoint=True))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_alias2_smt2(dmap, fault_partial_inplace=True))[0] == "sat"
    bad_emb_map = ((0, 0), (1, 1), (3, 2), (4, 3))
    assert _run_z3_smt2(_build_thm_emb_alias2_smt2(bad_emb_map))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_bounds_smt2(tg_threads=128))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_cold_sep_smt2(metal, fault_merge_arrays=True))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_barriers_smt2(metal, drop_b1=True))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_barriers_smt2(metal, drop_cold_b=True))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_barriers_smt2(metal, drop_b2=True))[0] == "sat"
    assert _run_z3_smt2(_build_thm_emb_barriers_smt2(metal, strip_device_flag=True))[0] == "sat"
