# Copyright 2026 A2O Labs (Apache-2.0).
"""Offline Tier-0 Z3 formal proofs for 3D MoE O(1) lazy decay primitives."""

from __future__ import annotations

import re

import pytest
from _z3_helpers import CPP_DIR, read_all_metal_sources, run_z3_smt2, z3_available

EXPECTED_LAZY_K2_MAP: tuple[tuple[int, int], ...] = ((1, 0), (2, 1))
EXPECTED_LAZY_WB_MAP: tuple[tuple[int, int], ...] = ((0, 0),)


def _extract_map(hpp_src: str, sym: str) -> tuple[tuple[int, int], ...]:
    m = re.search(rf"{sym}\s*=\s*\{{\{{(.*?)\}}\}};", hpp_src, re.S)
    assert m is not None, f"Missing {sym}"
    return tuple(
        (int(a), int(b)) for a, b in re.findall(r"\{\s*(\d+)u?\s*,\s*(\d+)u?\s*\}", m.group(1))
    )


def _build_thm_moe_lazy_alias_smt2(
    *,
    fault_skip_nondonated_copy: bool = False,
    fault_ignore_window_len: bool = False,
) -> str:
    """Prove THM-MOE-LAZY-ALIAS including non-donated slice fallback completeness."""
    nondon_impl = (
        "(assert (and writes_upd writes_blk_sq (not writes_mq_copy) (not writes_ms_copy)))"
        if fault_skip_nondonated_copy
        else "(assert (and writes_upd writes_blk_sq writes_mq_copy writes_ms_copy))"
    )
    k_guard = "true" if fault_ignore_window_len else "(= rows (* k_cur d_out))"
    return f"""(set-logic QF_NIA)
(declare-const rows Int)
(declare-const k_cur Int)
(declare-const d_out Int)
(declare-const e_loc Int)
(declare-const donated Bool)
(declare-const b_eff_neg Bool)
(declare-const writes_upd Bool)
(declare-const writes_blk_sq Bool)
(declare-const writes_mq_copy Bool)
(declare-const writes_ms_copy Bool)
(declare-const uninit_read Bool)
(declare-const oob_beta Bool)
(assert (> k_cur 0))
(assert (> d_out 0))
(assert (> rows 0))
(assert {k_guard})
(assert (>= e_loc 0))
(assert (< e_loc (div rows d_out)))
{nondon_impl}
(assert (= oob_beta (>= e_loc k_cur)))
(assert (=> (and b_eff_neg (not donated)) (= uninit_read (not (and writes_upd writes_blk_sq writes_mq_copy writes_ms_copy)))))
(assert (=> (or (not b_eff_neg) donated) (= uninit_read false)))
(assert (or oob_beta uninit_read))
(check-sat)
"""


def _build_thm_moe_lazy_monotone_smt2(*, fault_allow_s0_prev: bool = False) -> str:
    """Prove THM-MOE-LAZY-MONOTONE: 0 <= last_step <= step_num and zero NaN/underflow."""
    b_zero = (
        "(=> (= s 0) (> beta_eff 0))"
        if fault_allow_s0_prev
        else "(=> (or (= s 0) (>= (- t s) w_sat)) (= beta_eff 0))"
    )
    return f"""(set-logic QF_LIA)
(declare-const s Int)
(declare-const t Int)
(declare-const w_sat Int)
(declare-const s_next Int)
(declare-const active Bool)
(declare-const beta_eff Int)
(assert (= w_sat 405))
(assert (>= s 0))
(assert (>= t 1))
(assert (< s t))
(assert (>= beta_eff 0))
(assert (= s_next (ite active t s)))
(assert {b_zero})
(assert (or
    (< s_next 0)
    (> s_next t)
    (< s_next s)
    (and (= s 0) (> beta_eff 0))
    (and (>= (- t s) w_sat) (> beta_eff 0))
))
(check-sat)
"""


def _build_thm_moe_lazy_idempotent_smt2(*, fault_double_decay: bool = False) -> str:
    """Prove THM-MOE-LAZY-IDEMPOTENT: flush(flush(state, T), T) == flush(state, T)."""
    slot_expr = "-1" if fault_double_decay else "(ite (< s T) -1 -2)"
    beta_expr = "1" if fault_double_decay else "(ite (and (> s 0) (< s T)) 1 -1)"
    return f"""(set-logic QF_LIA)
(declare-const T Int)
(declare-const s Int)
(declare-const slot Int)
(declare-const beta_flush Int)
(declare-const p_before Int)
(declare-const p_after Int)
(declare-const m_before Int)
(declare-const m_after Int)
(assert (>= T 0))
(assert (= s T))
(assert (= slot {slot_expr}))
(assert (= beta_flush {beta_expr}))
(assert (= p_after (ite (= slot -2) p_before (+ p_before 1))))
(assert (= m_after (ite (< beta_flush 0) m_before (+ m_before 1))))
(assert (or (not (= p_after p_before)) (not (= m_after m_before))))
(check-sat)
"""


@pytest.mark.skipif(not z3_available(), reason="Offline Z3 binary or python z3 required")
def test_z3_muon_moe_lazy_theorems_and_planted_faults() -> None:
    """Prove ALIAS, MONOTONE, and IDEMPOTENT theorems plus Metal sentinel structure."""
    hpp = (CPP_DIR / "zipsr_muon_lazy_primitive.hpp").read_text(encoding="utf-8")
    assert _extract_map(hpp, "kMuonLazyInt8DonationMap") == EXPECTED_LAZY_K2_MAP
    assert _extract_map(hpp, "kMuonLazyIdxWbDonationMap") == EXPECTED_LAZY_WB_MAP

    metal = read_all_metal_sources()
    k2_body = metal.split("kernel void zipsr_muon_int8_ue8m0_lazy_3d_kernel", maxsplit=1)[1].split(
        'template [[host_name("zipsr_muon_int8_ue8m0_lazy_3d_f32g")]]', maxsplit=1
    )[0]
    assert "if (b_eff < 0.0f)" in k2_body
    assert "upd_bf16_out[idx0] = 0u;" in k2_body
    assert "blk_sq_out[s_idx] = 0.0f;" in k2_body
    assert "static_cast<device const char*>(mq_out) != mq_in" in k2_body
    assert "static_cast<device const uchar*>(ms_out) != ms_in" in k2_body

    assert run_z3_smt2(_build_thm_moe_lazy_alias_smt2())[0] == "unsat"
    assert run_z3_smt2(_build_thm_moe_lazy_monotone_smt2())[0] == "unsat"
    assert run_z3_smt2(_build_thm_moe_lazy_idempotent_smt2())[0] == "unsat"

    assert run_z3_smt2(_build_thm_moe_lazy_alias_smt2(fault_skip_nondonated_copy=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_moe_lazy_alias_smt2(fault_ignore_window_len=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_moe_lazy_monotone_smt2(fault_allow_s0_prev=True))[0] == "sat"
    assert run_z3_smt2(_build_thm_moe_lazy_idempotent_smt2(fault_double_decay=True))[0] == "sat"
