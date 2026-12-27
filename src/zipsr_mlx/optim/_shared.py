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
"""Shared optimizer helpers, bounds guards, and 4x1 FP32 island split runner."""

from __future__ import annotations

import warnings
from typing import Any

from ..core.policy import StepScalars

MAX_KERNEL_NUMEL: int = 4_294_967_167  # UINT32_MAX - 128
SMALL_ISLAND_MAX_NUMEL: int = 1_000_000

_FP32_STEP_CACHE: dict[tuple[int, str, bool, bool], Any] = {}
_FP32_SPLIT_STEP_CACHE: dict[tuple[int, str, bool], tuple[Any, Any, Any, Any]] = {}


def import_mx() -> Any:
    import mlx.core as mx

    return mx


def import_mlx_utils() -> tuple[Any, Any, Any]:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_unflatten

    return mx, tree_flatten, tree_unflatten


def fnv1a_64(text: str) -> int:
    h = 0xCBF29CE484222325
    for byte in text.encode("utf-8"):
        h ^= byte
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def stable_param_seed(base_seed: int, name: str) -> int:
    return (int(base_seed) ^ fnv1a_64(name)) & 0xFFFFFFFFFFFFFFFF


def as_f32_scalar(val: float, mx: Any) -> Any:
    arr_fn = getattr(mx, "array", None)
    return arr_fn(val, dtype=mx.float32) if callable(arr_fn) else val


def stack_1d(mx: Any, items: list[Any], dtype: Any) -> Any:
    casted = [x.astype(dtype) if hasattr(x, "astype") else mx.array(x, dtype=dtype) for x in items]
    stack_fn = getattr(mx, "stack", None)
    return stack_fn(casted) if callable(stack_fn) else mx.array(casted, dtype=dtype)


def make_fp32_scalar_tuples(sc: StepScalars, mx: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    base = (
        as_f32_scalar(sc.beta1, mx),
        as_f32_scalar(sc.one_m_beta1, mx),
        as_f32_scalar(sc.beta2, mx),
        as_f32_scalar(sc.one_m_beta2, mx),
        as_f32_scalar(sc.inv_bc1, mx),
        as_f32_scalar(sc.inv_sqrt_bc2, mx),
        as_f32_scalar(sc.eps, mx),
        as_f32_scalar(sc.lr, mx),
    )
    return (*base, as_f32_scalar(sc.lr_wd_host, mx)), (*base, as_f32_scalar(0.0, mx))


def group_tied_params(flat_p: list[tuple[Any, Any]]) -> list[tuple[list[Any], Any]]:
    by_id: dict[int, tuple[list[Any], Any]] = {}
    for key, param in flat_p:
        pid = id(param)
        if pid in by_id:
            by_id[pid][0].append(key)
        else:
            by_id[pid] = ([key], param)
    return list(by_id.values())


def sum_tied_grads(paths: list[Any], flat_g: dict[Any, Any], mx: Any) -> Any | None:
    acc: Any | None = None
    promoted = False
    for path in paths:
        g = flat_g.pop(path, None)
        if g is None:
            continue
        if acc is None:
            acc = g
            continue
        if not promoted:
            acc = acc.astype(mx.float32)
            promoted = True
        acc = acc + g.astype(mx.float32)
    return acc


def emit_fp16_warning(fp16_paths: list[str], *, owner: str = "ZipSRAdamW") -> None:
    sample = ", ".join(fp16_paths[:3])
    warnings.warn(
        f"{owner}: {len(fp16_paths)} float16 parameter(s) (e.g., {sample}) routed to "
        "FP32-state fallback instead of 4-bit BF16-SR Metal trunk; cast weights to "
        "mx.bfloat16 (e.g. model.set_dtype(mx.bfloat16)) for 4-bit state.",
        UserWarning,
        stacklevel=3,
    )


def validate_grad_shape(name: str, p: Any, g: Any) -> None:
    if tuple(p.shape) != tuple(g.shape):
        raise ValueError(
            f"Gradient shape mismatch for {name!r}: param={tuple(p.shape)} vs grad={tuple(g.shape)}"
        )


def validate_numel_bounds(name: str, numel: int, *, require_block128: bool = False) -> None:
    if numel <= 0 or numel > MAX_KERNEL_NUMEL:
        raise ValueError(
            f"Param {name!r} numel={numel} outside valid kernel range (0, {MAX_KERNEL_NUMEL}]"
        )
    if require_block128 and (numel % 128) != 0:
        raise ValueError(f"Param {name!r} requires positive numel % 128 == 0, got {numel}")


def _resolve_phi_floor(min_phi: Any, mx: Any) -> Any:
    floor_25 = mx.array(0.25, dtype=mx.float32)
    if min_phi is None:
        return floor_25
    mp = min_phi.astype(mx.float32) if hasattr(min_phi, "astype") else mx.array(min_phi, mx.float32)
    return mx.maximum(mp, floor_25)


def get_compiled_fp32_step(
    mx: Any, out_dtype: Any, *, shapeless: bool = True, use_cautious: bool = False
) -> Any:
    key = (id(mx), str(out_dtype), bool(shapeless), bool(use_cautious))
    fn = _FP32_STEP_CACHE.get(key)
    if fn is not None:
        return fn

    def _core(w32, m32, v32, g, b1, omb1, b2, omb2, ibc1, isbc2, eps, lr, lr_wd, phi_floor=None):
        g32 = g.astype(mx.float32)
        m_new = b1 * m32 + omb1 * g32
        v_new = b2 * v32 + omb2 * (g32 * g32)
        upd = (m_new * ibc1) / (mx.sqrt(v_new) * isbc2 + eps)
        if use_cautious:
            aligned = (m_new * g32) > 0.0
            floor_v = _resolve_phi_floor(phi_floor, mx)
            phi = mx.maximum(mx.mean(aligned.astype(mx.float32)), floor_v)
            upd = mx.where(aligned, upd / phi, mx.array(0.0, dtype=mx.float32))
        w_new = w32 - lr_wd * w32 - lr * upd
        return w_new, m_new, v_new, w_new.astype(out_dtype)

    compile_fn = getattr(mx, "compile", None)
    fn = compile_fn(_core, shapeless=shapeless) if callable(compile_fn) else _core
    _FP32_STEP_CACHE[key] = fn
    return fn


def get_compiled_fp32_split_steps(
    mx: Any, out_dtype: Any, *, use_cautious: bool = False
) -> tuple[Any, Any, Any, Any]:
    key = (id(mx), str(out_dtype), bool(use_cautious))
    cached = _FP32_SPLIT_STEP_CACHE.get(key)
    if cached is not None:
        return cached

    def _c_m(m32, g, b1, omb1):
        return b1 * m32 + omb1 * g.astype(mx.float32)

    def _c_v(v32, g, b2, omb2):
        g32 = g.astype(mx.float32)
        return b2 * v32 + omb2 * (g32 * g32)

    def _c_w(w32, m_new, v_new, ibc1, isbc2, eps, lr, lr_wd):
        upd = (m_new * ibc1) / (mx.sqrt(v_new) * isbc2 + eps)
        return w32 - lr_wd * w32 - lr * upd

    def _c_w_cautious(w32, m_new, v_new, g, ibc1, isbc2, eps, lr, lr_wd, phi_floor):
        g32 = g.astype(mx.float32)
        aligned = (m_new * g32) > 0.0
        phi = mx.maximum(mx.mean(aligned.astype(mx.float32)), _resolve_phi_floor(phi_floor, mx))
        upd = mx.where(
            aligned,
            ((m_new * ibc1) / (mx.sqrt(v_new) * isbc2 + eps)) / phi,
            mx.array(0.0, dtype=mx.float32),
        )
        return w32 - lr_wd * w32 - lr * upd

    def _c_p(w_new):
        return w_new.astype(out_dtype)

    compile_fn = getattr(mx, "compile", None)
    w_fn = _c_w_cautious if use_cautious else _c_w
    raw = (_c_m, _c_v, w_fn, _c_p)
    steps: Any = tuple(compile_fn(f, shapeless=False) for f in raw) if callable(compile_fn) else raw
    _FP32_SPLIT_STEP_CACHE[key] = steps
    return steps


def run_fp32_split_4x1_step(
    bufs: list[Any],
    scalar_tuple: tuple[Any, ...],
    mx: Any,
    out_dtype: Any,
    *,
    use_cautious: bool = False,
    min_phi: Any = None,
) -> tuple[Any, Any, Any, Any]:
    """Run 4x1 single-output FP32 island step fusing g.astype(f32) inside sub-kernels."""
    steps = get_compiled_fp32_split_steps(mx, out_dtype, use_cautious=use_cautious)
    g_ref = bufs[3]
    m32_new = steps[0](bufs[1], g_ref, *scalar_tuple[:2])
    bufs[1] = None
    v32_new = steps[1](bufs[2], g_ref, *scalar_tuple[2:4])
    bufs[2] = None
    if not use_cautious:
        bufs[3] = None
        w32_new = steps[2](bufs[0], m32_new, v32_new, *scalar_tuple[4:])
    else:
        floor_v = _resolve_phi_floor(min_phi, mx)
        w32_new = steps[2](bufs[0], m32_new, v32_new, g_ref, *scalar_tuple[4:], floor_v)
        bufs[3] = None
    del g_ref
    bufs[0] = None
    return w32_new, m32_new, v32_new, steps[3](w32_new)


def key_path_to_str(key_path: tuple[Any, ...]) -> str:
    return ".".join(str(seg) for seg in key_path)
