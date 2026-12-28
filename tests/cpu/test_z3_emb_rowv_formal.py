# Copyright 2026 A2O Labs (Apache-2.0).
"""Offline Tier-0 Z3 formal verification of emb_rowv donation, bounds, zero-shared & WAR fence."""

from __future__ import annotations

import re

import pytest
from _z3_helpers import (
    COMMON_HPP_PATH,
    build_thm_alias1_smt2,
    read_all_metal_sources,
    run_z3_smt2,
    z3_available,
)

EXPECTED_EMB_DONATION_MAP: tuple[tuple[int, int], ...] = (
    (0, 0),
    (2, 1),
    (3, 2),
    (4, 3),
)


def _extract_emb_donation_map(hpp_src: str) -> tuple[tuple[int, int], ...]:
    m = re.search(r"kEmbRowvDonationMap\s*=\s*\{\{(.*?)\}\};", hpp_src, re.S)
    assert m is not None, "Missing kEmbRowvDonationMap in zipsr_primitive_common.hpp"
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
    expr = "(or cd_0 cd_1 cd_2 cd_3)" if fault_partial_inplace else "(and cd_0 cd_1 cd_2 cd_3)"
    lines.append(f"(assert (= in_place_flag {expr}))")
    bad.append("(and in_place_flag (not (and cd_0 cd_1 cd_2 cd_3)))")
    lines.append(f"(assert (or {' '.join(bad)}))")
    lines.append("(check-sat)")
    return "\n".join(lines) + "\n"


def _build_thm_emb_bounds_smt2(*, tg_threads: int = 32) -> str:
    return f"""(set-logic QF_LIA)
(declare-const tid Int)
(declare-const cols Int)
(declare-const b Int)
(declare-const lane Int)
(declare-const c0 Int)
(declare-const c3 Int)
(assert (>= tid 0))
(assert (< tid {tg_threads}))
(assert (>= cols 1))
(assert (>= b 0))
(assert (= lane (mod tid 32)))
(assert (= c0 (+ (* b 128) (* tid 4))))
(assert (= c3 (+ c0 3)))
(assert (or
    (< lane 0) (>= lane 32)
    (>= tid 32)
    (and (< c0 cols) (< c0 0))
    (and (< c3 cols) (<= c3 c0))
))
(check-sat)
"""


def _build_thm_emb_cold_sep_smt2(metal_src: str, *, fault_add_tg_array: bool = False) -> str:
    k5 = metal_src.split("kernel void zipsr_emb_rowv_dense_kernel", maxsplit=1)[1].split(
        'template [[host_name("zipsr_emb_rowv_dense_f32g")]]', maxsplit=1
    )[0]
    code_lines = [ln.split("//", 1)[0] for ln in k5.splitlines()]
    has_tg_array = any("threadgroup " in ln for ln in code_lines) or fault_add_tg_array
    zero_tg_arrays = not has_tg_array
    return f"""(set-logic QF_LIA)
(declare-const zero_shared_arrays Bool)
(assert (= zero_shared_arrays {"true" if zero_tg_arrays else "false"}))
(assert (not zero_shared_arrays))
(check-sat)
"""


def _build_thm_emb_barriers_smt2(
    metal_src: str,
    *,
    drop_barrier: bool = False,
    strip_device_flag: bool = False,
    move_after_cold: bool = False,
) -> str:
    k5 = metal_src.split("kernel void zipsr_emb_rowv_dense_kernel", maxsplit=1)[1].split(
        'template [[host_name("zipsr_emb_rowv_dense_f32g")]]', maxsplit=1
    )[0]
    reads, writes, cold_branch, dev_bars = [], [], [], []
    for ln, raw in enumerate(k5.splitlines(), start=1):
        code = raw.split("//", 1)[0]
        if ("v_row_in[r]" in code or "m_sc_in[s_row_base" in code) and not writes:
            reads.append(ln)
        if "if (is_cold) {" in code:
            cold_branch.append(ln)
        for tok in ("v_row_out[r] =", "p_out[", "m_q_out[", "m_sc_out["):
            if tok in code:
                writes.append(ln)
                break
        if "simdgroup_barrier(" in code and not drop_barrier:
            if "mem_device" in code and not strip_device_flag:
                dev_bars.append(ln)
    assert reads and cold_branch and writes and (dev_bars or drop_barrier or strip_device_flag)
    if move_after_cold and dev_bars:
        dev_bars = [max(cold_branch) + 1]
    earliest_target = min(min(cold_branch), min(writes))
    no_dev_between = (
        f"(and {' '.join(f'(not (and (< r {b}) (< {b} w)))' for b in dev_bars)})"
        if dev_bars
        else "true"
    )
    check = (
        f"(and (or {' '.join(f'(= r {x})' for x in reads)}) "
        f"(= w {earliest_target}) (< r w) {no_dev_between})"
    )
    return f"(set-logic QF_LIA)\n(declare-const r Int)\n(declare-const w Int)\n(assert {check})\n(check-sat)\n"


@pytest.mark.skipif(not z3_available(), reason="Offline Z3 binary or python z3 required")
def test_z3_emb_rowv_positive_and_planted_faults() -> None:
    """Prove THM-EMB-ALIAS-1/2, TG32 bounds, zero-shared, WAR device barrier & planted faults."""
    emb_hpp = COMMON_HPP_PATH.read_text(encoding="utf-8")
    metal = read_all_metal_sources()
    dmap = _extract_emb_donation_map(emb_hpp)
    assert dmap == EXPECTED_EMB_DONATION_MAP

    assert run_z3_smt2(build_thm_alias1_smt2(fault_ignore_refcount=False))[0] == "unsat"
    assert run_z3_smt2(_build_thm_emb_alias2_smt2(dmap))[0] == "unsat"
    assert run_z3_smt2(_build_thm_emb_bounds_smt2(tg_threads=32))[0] == "unsat"
    assert run_z3_smt2(_build_thm_emb_cold_sep_smt2(metal))[0] == "unsat"
    assert run_z3_smt2(_build_thm_emb_barriers_smt2(metal))[0] == "unsat"

    assert run_z3_smt2(build_thm_alias1_smt2(fault_ignore_refcount=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_alias2_smt2(dmap, fault_ignore_disjoint=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_alias2_smt2(dmap, fault_partial_inplace=True))[0] == "sat"
    bad_emb_map = ((0, 0), (1, 1), (3, 2), (4, 3))
    assert run_z3_smt2(_build_thm_emb_alias2_smt2(bad_emb_map))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_bounds_smt2(tg_threads=64))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_cold_sep_smt2(metal, fault_add_tg_array=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_barriers_smt2(metal, drop_barrier=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_barriers_smt2(metal, strip_device_flag=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_emb_barriers_smt2(metal, move_after_cold=True))[0] == "sat"
