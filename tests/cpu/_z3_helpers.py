# Copyright 2026 A2O Labs (Apache-2.0).
"""Shared offline Z3 SMT-LIB2 runner and Metal source concatenation helpers."""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

from conftest import REPO_ROOT

CPP_DIR = REPO_ROOT / "src" / "zipsr_mlx" / "kernels" / "cpp_primitive"
COMMON_HPP_PATH = CPP_DIR / "zipsr_primitive_common.hpp"
METAL_DIR = REPO_ROOT / "src" / "zipsr_mlx" / "kernels"
METAL_UNIT_ORDER: tuple[str, ...] = (
    "zipsr_metal.metal",
    "zipsr_metal_emb.metal",
    "zipsr_metal_ext.metal",
    "zipsr_metal_muon_wb.metal",
)


def read_all_metal_sources() -> str:
    """Return all Metal 3.1 shader units concatenated in deterministic build order."""
    return "\n".join((METAL_DIR / name).read_text(encoding="utf-8") for name in METAL_UNIT_ORDER)


def find_z3_bin() -> str | None:
    env_bin = os.environ.get("Z3_BIN", "").strip()
    if env_bin and Path(env_bin).is_file() and os.access(env_bin, os.X_OK):
        return env_bin
    return shutil.which("z3")


def z3_available() -> bool:
    return find_z3_bin() is not None or importlib.util.find_spec("z3") is not None


def run_z3_smt2(smt2: str) -> tuple[str, str]:
    z3_bin = find_z3_bin()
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


def build_thm_alias1_smt2(*, fault_ignore_refcount: bool = False) -> str:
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
