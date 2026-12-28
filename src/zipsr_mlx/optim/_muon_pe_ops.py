# Copyright 2026 ZipSR-MLX Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Compiled Polar Express, NS-5, and BF16-safe SYRK iteration helpers for ZipSR-Muon."""

from __future__ import annotations

from typing import Any

from ..core.constants import NS5_COEFFS, POLAR_EXPRESS_COEFFS, resolve_polar_express_coeffs
from ._muon_sparse_tile import (
    VALID_ORTHO_PRECONDS,
    aurora_polar_express_run,
)
from ._muon_sparse_tile import resolve_work_dtype as _resolve_work_dtype
from ._shared import import_mlx_utils as _import_mlx_utils

_NS5_COEFFS: tuple[float, float, float] = NS5_COEFFS
_PE_COMPILE_CACHE: dict[tuple[int, str, bool, tuple[tuple[float, float, float], ...]], Any] = {}
_AXPBY_COMPILE_CACHE: dict[tuple[int, str], Any] = {}


def _get_compiled_axpby_fn(mx: Any, w_dt: Any) -> Any:
    key = (id(mx), str(w_dt))
    cached = _AXPBY_COMPILE_CACHE.get(key)
    if cached is not None:
        return cached

    def _axpby(a: Any, x: Any, b: Any, y: Any) -> Any:
        return (a * x.astype(mx.float32) + b * y.astype(mx.float32)).astype(w_dt)

    compile_fn = getattr(mx, "compile", None)
    fn = compile_fn(_axpby, shapeless=False) if callable(compile_fn) else _axpby
    _AXPBY_COMPILE_CACHE[key] = fn
    return fn


def _syrk_or_matmul(x: Any, *, tall: bool, ext: Any | None, mx: Any) -> Any:
    syrk_fn = getattr(ext, "zipsr_bf16_syrk", None) if ext is not None else None
    if callable(syrk_fn) and getattr(x, "dtype", None) == mx.bfloat16:
        if len(x.shape) == 3:
            dims = mx.array(
                [int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), 1 if tall else 0],
                dtype=mx.uint32,
            )
        else:
            dims = mx.array(
                [1, int(x.shape[0]), int(x.shape[1]), 1 if tall else 0], dtype=mx.uint32
            )
        return syrk_fn(x, dims, tall=tall)
    xt = mx.swapaxes(x, -1, -2) if len(x.shape) == 3 else x.T
    return mx.matmul(xt, x) if tall else mx.matmul(x, xt)


def _get_compiled_pe_fn(
    mx: Any, coeffs: tuple[tuple[float, float, float], ...], w_dt: Any, *, tall: bool = False
) -> Any:
    key = (id(mx), str(w_dt), bool(tall), coeffs)
    cached = _PE_COMPILE_CACHE.get(key)
    if cached is not None:
        return cached

    def _pe_core(x: Any) -> Any:
        for ak, bk, ck in coeffs:
            xt = mx.swapaxes(x, -1, -2) if len(x.shape) == 3 else x.T
            gram = mx.matmul(xt, x) if tall else mx.matmul(x, xt)
            g2 = mx.matmul(gram, gram)
            b_mat = (bk * gram.astype(mx.float32) + ck * g2.astype(mx.float32)).astype(w_dt)
            prod = mx.matmul(x, b_mat) if tall else mx.matmul(b_mat, x)
            x = (ak * x.astype(mx.float32) + prod.astype(mx.float32)).astype(w_dt)
        return x

    compile_fn = getattr(mx, "compile", None)
    fn = compile_fn(_pe_core, shapeless=False) if callable(compile_fn) else _pe_core
    _PE_COMPILE_CACHE[key] = fn
    return fn


def _pe_iterate(
    x: Any,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: Any,
    mx: Any,
    *,
    tall: bool = False,
) -> Any:
    """Run Polar Express iterations in one compiled graph with zero inner mx.eval calls."""
    return _get_compiled_pe_fn(mx, coeffs, w_dt, tall=tall)(x)


def _pe_syrk_step(
    cur: Any,
    abc: tuple[float, float, float],
    dims_pair: tuple[Any, Any],
    syrk_fn: Any,
    axpby: Any,
    mx: Any,
    *,
    tall: bool,
) -> Any:
    gram = syrk_fn(cur, dims_pair[0], tall=tall)
    g2 = syrk_fn(gram, dims_pair[1], tall=False)
    b_mat = axpby(mx.array(abc[1], mx.float32), gram, mx.array(abc[2], mx.float32), g2)
    del gram, g2
    mx.eval(b_mat)
    prod = mx.matmul(cur, b_mat) if tall else mx.matmul(b_mat, cur)
    del b_mat
    nxt = axpby(mx.array(abc[0], mx.float32), cur, mx.array(1.0, mx.float32), prod)
    del cur, prod
    mx.eval(nxt)
    return nxt


def _pe_iterate_syrk(
    x: Any,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: Any,
    mx: Any,
    ext: Any | None,
    *,
    tall: bool,
) -> Any:
    syrk_fn = getattr(ext, "zipsr_bf16_syrk", None) if ext is not None else None
    if not (callable(syrk_fn) and w_dt == mx.bfloat16):
        return _pe_iterate(x, coeffs, w_dt, mx, tall=tall)
    axpby = _get_compiled_axpby_fn(mx, w_dt)
    batch = int(x.shape[0]) if len(x.shape) == 3 else 1
    m_dim = int(x.shape[-2])
    n_dim = int(x.shape[-1])
    s_dim = n_dim if tall else m_dim
    dims_pair = (
        mx.array([batch, m_dim, n_dim, 1 if tall else 0], dtype=mx.uint32),
        mx.array([batch, s_dim, s_dim, 0], dtype=mx.uint32),
    )
    cur = x
    del x
    for abc in coeffs:
        cur = _pe_syrk_step(cur, abc, dims_pair, syrk_fn, axpby, mx, tall=tall)
    return cur


def _normalize_pe_input(
    u: Any, w_dt: Any, variant: str, ortho_method: str, steps: int, tall: bool, mx: Any
) -> Any:
    eps = 1e-6 if ortho_method == "polar_express" else 1e-7
    mult = 1.0 if variant.endswith("_1p02") else (1.01 if ortho_method == "polar_express" else 1.0)
    u_w = u.astype(w_dt)
    u_f = u_w.astype(mx.float32)
    if ortho_method == "polar_express" and steps < 5:
        g0 = (mx.matmul(u_w.T, u_w) if tall else mx.matmul(u_w, u_w.T)).astype(mx.float32)
        denom = mx.power(mx.sum(g0 * g0), 0.25) + eps
    else:
        denom = mx.sqrt(mx.sum(u_f * u_f)) * mult + eps
    return (u_f / denom).astype(w_dt)


def polar_express_ortho(
    u: Any,
    *,
    variant: str = "nanochat_prebaked_1p02",
    steps: int = 5,
    work_dtype: str | Any = "bfloat16",
    ortho_method: str = "polar_express",
    ortho_precond: str = "none",
) -> Any:
    """Orthogonalize 2D matrix via Polar Express or NS-5 (right-Gram for tall, zero out.T)."""
    mx = _import_mlx_utils()[0]
    if len(u.shape) != 2 or ortho_method not in ("polar_express", "ns5"):
        raise ValueError(f"Invalid shape={u.shape} or ortho_method={ortho_method!r}")
    if variant not in POLAR_EXPRESS_COEFFS or not (1 <= steps <= 5):
        raise ValueError(f"Invalid variant={variant!r} or steps={steps}")
    if ortho_precond not in VALID_ORTHO_PRECONDS:
        raise ValueError(f"Unsupported ortho_precond: {ortho_precond!r}")
    w_dt = _resolve_work_dtype(work_dtype, mx)
    if getattr(u, "dtype", None) == getattr(mx, "float16", object()):
        raise ValueError("Polar Express forbids float16 input; cast to bfloat16 or float32.")
    coeffs = (
        resolve_polar_express_coeffs(variant, steps)
        if ortho_method == "polar_express"
        else (_NS5_COEFFS,) * steps
    )
    if ortho_precond == "aurora_diag":
        return aurora_polar_express_run(u, coeffs, w_dt, ortho_method, _pe_iterate, mx)
    tall = int(u.shape[0]) > int(u.shape[1])
    x = _normalize_pe_input(u, w_dt, variant, ortho_method, steps, tall, mx)
    mx.eval(x)
    out = _pe_iterate(x, coeffs, w_dt, mx, tall=tall)
    mx.eval(out)
    return out


def apply_normuon_post_ortho(
    o_t: Any,
    v_prev: Any | None,
    *,
    beta2: float = 0.95,
    eps: float = 1e-10,
    v_dtype: str = "float32",
) -> tuple[Any, Any]:
    """Post-ortho NorMuon row normalization (single-pass row-variance scaling, Frobenius-exact)."""
    mx = _import_mlx_utils()[0]
    cols = float(o_t.shape[-1])
    v_mean = mx.mean(o_t.astype(mx.float32) ** 2, axis=-1, keepdims=True)
    mx.eval(v_mean)
    v_new = (
        (1.0 - beta2) * v_mean
        if v_prev is None
        else (beta2 * v_prev.astype(mx.float32) + (1.0 - beta2) * v_mean)
    )
    row_s = 1.0 / (mx.sqrt(v_new) + eps)
    v_norm = mx.sqrt(mx.sum(v_mean) * cols)
    hat_norm = mx.sqrt(mx.sum(v_mean * (row_s * row_s)) * cols)
    eff_s = row_s * (v_norm / (hat_norm + eps))
    o_out = (o_t.astype(mx.float32) * eff_s).astype(o_t.dtype)
    v_out = v_new.astype(mx.float32 if v_dtype == "float32" else mx.bfloat16)
    mx.eval(o_out, v_out)
    return o_out, v_out
