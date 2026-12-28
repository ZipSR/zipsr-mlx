#!/usr/bin/env python3
# Copyright 2026 A2O Labs (Apache-2.0).
"""Exact Remez equioscillation Polar Express fitter and 512x256 Schatten-4 gate (steps 3, 4)."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np

from zipsr_mlx.core.oracle import step_muon_int8_cpu_ref


def _safe_odd_quintic(lo: float, hi: float) -> tuple[tuple[float, float, float], float]:
    """Solve 4-point Remez equioscillation for p(x) = a*x + b*x^3 + c*x^5 ~ 1 on [lo, hi]."""
    xs = np.unique(np.concatenate([np.geomspace(lo, hi, 400), np.linspace(lo, hi, 400)]))
    signs = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float64)

    def _solve_4pt(pts: np.ndarray) -> tuple[np.ndarray, float]:
        mat = np.column_stack([pts, pts**3, pts**5, signs])
        sol = np.linalg.solve(mat, np.ones(4, dtype=np.float64))
        return sol[:3], float(sol[3])

    pts = np.array([lo, lo + 0.2 * (hi - lo), lo + 0.65 * (hi - lo), hi], dtype=np.float64)
    for _ in range(32):
        abc, _err = _solve_4pt(pts)
        deriv = abc[0] + 3.0 * abc[1] * xs**2 + 5.0 * abc[2] * xs**4
        chg = np.where(np.diff(np.sign(deriv)) != 0)[0]
        if chg.size < 2:
            break
        nxt = np.array([lo, xs[chg[0]], xs[chg[-1]], hi], dtype=np.float64)
        if float(np.max(np.abs(nxt - pts))) < 1e-13:
            break
        pts = nxt
    abc, _err = _solve_4pt(pts)
    pvals = abc[0] * xs + abc[1] * xs**3 + abc[2] * xs**5
    return (float(abc[0]), float(abc[1]), float(abc[2])), float(np.max(np.abs(pvals - 1.0)))


def _bf16_rtn_f32(arr: np.ndarray) -> np.ndarray:
    """Round FP32 NumPy array to BF16 round-to-nearest-even and widen back to FP32."""
    u = np.asarray(arr, dtype=np.float32).view(np.uint32)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounded = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def fit_schatten4_smooth_knee(
    steps: int, *, lower: float = 0.005, cushion: float = 1.02, step_safety: float = 1.01
) -> tuple[tuple[float, float, float], ...]:
    """Compute exact Remez-composed Polar Express coefficients with per-step safety margin."""
    coeffs: list[tuple[float, float, float]] = []
    lo = float(lower)
    for k in range(steps):
        a, b, c = _safe_odd_quintic(lo, 1.0)[0]
        s_in = cushion if k == 0 else step_safety
        a, b, c = a / s_in, b / (s_in**3), c / (s_in**5)
        if k < steps - 1:
            xs = np.geomspace(lo, 1.0, 400)
            xe = xs / s_in
            pv = a * xe + b * xe**3 + c * xe**5
            lo_o, hi_o = float(np.min(pv)), float(np.max(pv))
            coeffs.append((float(a / hi_o), float(b / hi_o), float(c / hi_o)))
            lo = lo_o / hi_o
        else:
            coeffs.append((float(a), float(b), float(c)))
    return tuple(coeffs)


def _eval_pe_tall_np(
    u: np.ndarray, coeffs: tuple[tuple[float, float, float], ...], *, use_bf16: bool
) -> np.ndarray:
    x = u.astype(np.float32)
    g0 = x.T @ x
    s4 = float(np.sum(g0.astype(np.float64) ** 2) ** 0.25)
    x = x / np.float32(s4 + 1e-6)
    if use_bf16:
        x = _bf16_rtn_f32(x)
    for ak, bk, ck in coeffs:
        g = _bf16_rtn_f32(x.T @ x) if use_bf16 else (x.T @ x)
        g2 = _bf16_rtn_f32(g @ g) if use_bf16 else (g @ g)
        b_mat = np.float32(bk) * g + np.float32(ck) * g2
        if use_bf16:
            b_mat = _bf16_rtn_f32(b_mat)
        prod = _bf16_rtn_f32(x @ b_mat) if use_bf16 else (x @ b_mat)
        x = np.float32(ak) * x + prod
        if use_bf16:
            x = _bf16_rtn_f32(x)
    return x


def _ortho_err(o_mat: np.ndarray) -> float:
    if not np.all(np.isfinite(o_mat)):
        return float("inf")
    gram = o_mat.astype(np.float64).T @ o_mat.astype(np.float64)
    return float(np.linalg.norm(gram - np.eye(gram.shape[0], dtype=np.float64), ord=2))


def evaluate_512x256_suite(coeffs: tuple[tuple[float, float, float], ...]) -> dict[str, Any]:
    """Evaluate worst-case ||O^T O - I||_2 on 512x256 high-rank suite (gate <= 0.25)."""
    rng = np.random.default_rng(42)
    gauss = rng.standard_normal((512, 256)).astype(np.float32)
    u_l, _ = np.linalg.qr(rng.standard_normal((512, 256)))
    v_r, _ = np.linalg.qr(rng.standard_normal((256, 256)))
    cond_1e2 = (u_l @ np.diag(np.geomspace(1.0, 1e-2, 256)) @ v_r.T).astype(np.float32)
    _, _, upd_u16 = step_muon_int8_cpu_ref(
        gauss,
        np.zeros((512, 256), dtype=np.int8),
        np.full((512, 2), 127, dtype=np.uint8),
        beta=0.95,
        is_first=True,
        nesterov=True,
    )
    qmat = (upd_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    cases = {"gauss_full_rank": gauss, "cond_1e2": cond_1e2, "int8_ue8m0_quant": qmat}
    results: dict[str, float] = {}
    for cname, mat in cases.items():
        for prec, bf16 in (("fp32", False), ("bf16", True)):
            results[f"{cname}_{prec}"] = _ortho_err(_eval_pe_tall_np(mat, coeffs, use_bf16=bf16))
    worst = max(results.values())
    return {
        "results": results,
        "worst_ortho_err": worst,
        "passed_0p25_gate": bool(math.isfinite(worst) and worst <= 0.25),
    }


def main() -> None:
    report: dict[str, Any] = {}
    for steps in (3, 4):
        coeffs = fit_schatten4_smooth_knee(steps, lower=0.005, cushion=1.02)
        report[f"s{steps}"] = {"coeffs": coeffs, **evaluate_512x256_suite(coeffs)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
