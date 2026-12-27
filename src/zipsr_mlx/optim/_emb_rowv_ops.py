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
"""Graph-mode helpers for Mode A dense emb_rowv routing, exact bias correction, and ckpt v2."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.policy import ZipSRConfig, compute_step_scalars
from ..kernels.metal_dispatch import get_emb_rowv_kernel
from ._shared import stack_1d, validate_grad_shape, validate_numel_bounds
from .checkpoint import export_state_dict, import_state_dict

_BC_LUT_SIZE: int = 256
_BC_LUT_CACHE: dict[tuple[int, float, float], tuple[Any, Any]] = {}


def _get_bc_lut(cfg: ZipSRConfig, mx: Any) -> tuple[Any, Any]:
    key = (id(mx), float(cfg.beta1), float(cfg.beta2))
    cached = _BC_LUT_CACHE.get(key)
    if cached is not None:
        return cached
    inv_bc1 = [1.0]
    inv_s_bc2 = [1.0]
    for s in range(1, _BC_LUT_SIZE + 1):
        sc = compute_step_scalars(cfg, s)
        inv_bc1.append(sc.inv_bc1)
        inv_s_bc2.append(sc.inv_sqrt_bc2)
    pair = (mx.array(inv_bc1, dtype=mx.float32), mx.array(inv_s_bc2, dtype=mx.float32))
    _BC_LUT_CACHE[key] = pair
    return pair


def _split_log_pair(beta: float) -> tuple[float, float]:
    if beta <= 0.0:
        return 0.0, 0.0
    val = math.log(beta)
    hi = float(np.float32(val))
    lo = float(np.float32(val - float(hi)))
    return hi, lo


def _neg_expm1_step(hi_s: Any, lo_s: Any, beta: float, mx: Any) -> Any:
    if beta <= 0.0:
        return mx.array(1.0, dtype=mx.float32)
    log_hi, log_lo = _split_log_pair(beta)
    x = (
        hi_s * mx.array(log_hi, dtype=mx.float32)
        + hi_s * mx.array(log_lo, dtype=mx.float32)
        + lo_s * mx.array(log_hi, dtype=mx.float32)
        + lo_s * mx.array(log_lo, dtype=mx.float32)
    )
    expm1_fn = getattr(mx, "expm1", None)
    raw = -expm1_fn(x) if callable(expm1_fn) else (mx.array(1.0, dtype=mx.float32) - mx.exp(x))
    return mx.maximum(raw, mx.array(1e-30, dtype=mx.float32))


def _split_step_u64(step_val: Any, mx: Any) -> tuple[Any, Any, Any]:
    u64_dt = getattr(mx, "uint64", mx.uint32)
    s_u64 = step_val.astype(u64_dt) if hasattr(step_val, "astype") else mx.array(step_val, u64_dt)
    s_u64 = mx.maximum(s_u64, mx.array(1, dtype=u64_dt))
    div24 = mx.array(16777216, dtype=u64_dt)
    hi_s = (s_u64 // div24).astype(mx.float32) * mx.array(16777216.0, dtype=mx.float32)
    lo_s = (s_u64 % div24).astype(mx.float32)
    return s_u64, hi_s, lo_s


def compute_bias_correction_graph(step_val: Any, cfg: ZipSRConfig, mx: Any) -> tuple[Any, Any]:
    """Compute graph-safe bias-correction reciprocals with 0-ULP LUT (1..256) and split expm1."""
    one = mx.array(1.0, dtype=mx.float32)
    if cfg.beta1 == 0.0 and cfg.beta2 == 0.0:
        return one, one
    u64_dt = getattr(mx, "uint64", mx.uint32)
    s_u64, hi_s, lo_s = _split_step_u64(step_val, mx)
    lut1, lut2 = _get_bc_lut(cfg, mx)
    idx_cap = mx.minimum(s_u64, mx.array(_BC_LUT_SIZE, dtype=u64_dt)).astype(mx.int32)
    in_lut = s_u64 <= mx.array(_BC_LUT_SIZE, dtype=u64_dt)
    return (
        mx.where(in_lut, lut1[idx_cap], one / _neg_expm1_step(hi_s, lo_s, float(cfg.beta1), mx)),
        mx.where(
            in_lut, lut2[idx_cap], one / mx.sqrt(_neg_expm1_step(hi_s, lo_s, float(cfg.beta2), mx))
        ),
    )


def build_fparams_pair_graph(
    lr_f32: Any,
    inv_bc1: Any,
    inv_sqrt_bc2: Any,
    cfg: ZipSRConfig,
    mx: Any,
    min_phi_val: float,
) -> tuple[Any, Any, Any]:
    """Build (decay, no_decay, lr_wd) FP32 parameter vectors for trunk graph updates."""
    wd = mx.array(cfg.weight_decay, dtype=mx.float32)
    zero = mx.array(0.0, dtype=mx.float32)
    lr_wd = lr_f32 * wd
    min_phi = mx.array(min_phi_val, mx.float32)
    head = [
        lr_f32,
        mx.array(cfg.beta1, dtype=mx.float32),
        mx.array(cfg.beta2, dtype=mx.float32),
        mx.array(cfg.eps, dtype=mx.float32),
    ]
    tail = [
        inv_bc1,
        inv_sqrt_bc2,
        mx.array(1.0 - cfg.beta1, dtype=mx.float32),
        mx.array(1.0 - cfg.beta2, dtype=mx.float32),
    ]
    return (
        stack_1d(mx, [*head, wd, *tail, lr_wd, min_phi], mx.float32),
        stack_1d(mx, [*head, zero, *tail, zero, min_phi], mx.float32),
        lr_wd,
    )


def allocate_emb_rowv_state(parameter: Any, state: dict[str, Any], mx: Any) -> None:
    """Allocate `(v_row, m_q_i8, m_scale_i8)` entries inside a leaf optimizer state dict."""
    rows, cols = int(parameter.shape[0]), int(parameter.shape[1])
    n_blk = (cols + 127) // 128
    state["v_row"] = mx.zeros((rows,), dtype=mx.float32)
    state["m_q_i8"] = mx.zeros((rows, cols), dtype=mx.int8)
    state["m_scale_i8"] = mx.zeros((rows, n_blk), dtype=mx.float32)


def build_emb_rowv_fparams_graph(cols: int, lr_wd: Any, ctx: Any, cfg: ZipSRConfig) -> Any:
    """Build lazy 10-element FP32 vector for Mode A dense emb_rowv graph execution."""
    mx = ctx.mx
    vals = [
        ctx.lr_f32,
        mx.array(cfg.beta1, dtype=mx.float32),
        mx.array(1.0 - cfg.beta1, dtype=mx.float32),
        mx.array(cfg.beta2, dtype=mx.float32),
        mx.array(1.0 - cfg.beta2, dtype=mx.float32),
        ctx.inv_bc1,
        ctx.inv_sqrt_bc2,
        mx.array(cfg.eps, dtype=mx.float32),
        lr_wd,
        mx.array(1.0 / float(cols), dtype=mx.float32),
    ]
    return stack_1d(mx, vals, mx.float32)


def build_emb_rowv_dims_graph(
    rows: int, cols: int, seed: int, n_rounds: int, in_place_donated: bool, ctx: Any
) -> Any:
    """Build lazy 8-element uint32 metadata array for Mode A dense emb_rowv."""
    mx = ctx.mx
    n_blk = (cols + 127) // 128
    vals = [
        rows,
        cols,
        n_blk,
        seed & 0xFFFFFFFF,
        (seed >> 32) & 0xFFFFFFFF,
        ctx.is_first_u32,
        n_rounds,
        1 if in_place_donated else 0,
    ]
    return stack_1d(mx, vals, mx.uint32)


def _emb_fallback_launch(
    g: Any, p: Any, st: dict[str, Any], dims_arr: Any, fp_arr: Any, ctx: Any, is_bf16_g: bool
) -> Any:
    mx = ctx.mx
    rows, cols = int(p.shape[0]), int(p.shape[1])
    g_buf = g.view(mx.uint16) if is_bf16_g else g.astype(mx.float32)
    out = get_emb_rowv_kernel(bf16_grad=is_bf16_g)(
        inputs=[
            p.view(mx.uint16),
            g_buf,
            st["v_row"],
            st["m_q_i8"],
            st["m_scale_i8"],
            dims_arr,
            fp_arr,
            ctx.step_u_2,
        ],
        output_shapes=[(rows, cols), (rows,), (rows, cols), (rows, (cols + 127) // 128)],
        output_dtypes=[mx.uint16, mx.float32, mx.int8, mx.float32],
        grid=(rows * 64, 1, 1),
        threadgroup=(64, 1, 1),
    )
    st["v_row"], st["m_q_i8"], st["m_scale_i8"] = out[1], out[2], out[3]
    return out[0].view(mx.bfloat16)


def launch_emb_rowv_graph(
    ext: Any | None,
    g: Any,
    p: Any,
    st: dict[str, Any],
    *,
    seed: int,
    no_decay: bool,
    ctx: Any,
    cfg: ZipSRConfig,
    path: str = "embed",
) -> Any:
    """Dispatch Mode A dense emb_rowv via C++26 Primitive (zero reshape) or Metal fallback."""
    validate_grad_shape(path, p, g)
    validate_numel_bounds(path, int(p.size))
    mx = ctx.mx
    is_bf16_g = getattr(g, "dtype", None) == mx.bfloat16
    fp_arr = build_emb_rowv_fparams_graph(
        int(p.shape[1]), mx.array(0.0, dtype=mx.float32) if no_decay else ctx.lr_wd, ctx, cfg
    )
    emb_fn = getattr(ext, "zipsr_emb_rowv_dense_step", None) if ext is not None else None
    if callable(emb_fn):
        dims_arr = build_emb_rowv_dims_graph(
            int(p.shape[0]), int(p.shape[1]), seed, cfg.n_rounds, True, ctx
        )
        out = emb_fn(
            p,
            g if is_bf16_g else g.astype(mx.float32),
            st["v_row"],
            st["m_q_i8"],
            st["m_scale_i8"],
            dims_arr,
            fp_arr,
            ctx.step_u_2,
            bf16_grad=is_bf16_g,
        )
        st["v_row"], st["m_q_i8"], st["m_scale_i8"] = out[1], out[2], out[3]
        return out[0]
    dims_arr = build_emb_rowv_dims_graph(
        int(p.shape[0]), int(p.shape[1]), seed, cfg.n_rounds, False, ctx
    )
    return _emb_fallback_launch(g, p, st, dims_arr, fp_arr, ctx, is_bf16_g)


def _walk_state_buckets(
    node: Any,
    prefix: str,
    buckets: tuple[dict[str, Any], dict[str, Any], dict[str, Any]],
) -> None:
    if isinstance(node, dict):
        if "mq" in node:
            buckets[0][prefix] = (node["mq"], node["ms"], node["vq"], node["vs"])
            return
        if "w32" in node:
            buckets[1][prefix] = (node["w32"], node["m32"], node["v32"])
            return
        if "v_row" in node:
            buckets[2][prefix] = (node["v_row"], node["m_q_i8"], node["m_scale_i8"])
            return
        for k, v in node.items():
            if prefix == "" and k in ("step", "learning_rate"):
                continue
            path = f"{prefix}.{k}" if prefix else str(k)
            _walk_state_buckets(v, path, buckets)
        return
    if isinstance(node, (list, tuple)):
        for i, v in enumerate(node):
            path = f"{prefix}.{i}" if prefix else str(i)
            _walk_state_buckets(v, path, buckets)


def collect_emb_rowv_state(state_tree: dict[str, Any]) -> dict[str, tuple[Any, Any, Any]]:
    """Collect emb_rowv leaf tuples on demand (zero retained duplicate array references)."""
    buckets: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] = ({}, {}, {})
    _walk_state_buckets(state_tree, "", buckets)
    return buckets[2]


class _MlxStateAdapter:
    """Ephemeral adapter presenting ZipSRAdamWMLX state tree to checkpoint.{export,import}."""

    def __init__(
        self, opt: Any, buckets: tuple[dict[str, Any], dict[str, Any], dict[str, Any]]
    ) -> None:
        self.config = opt.config
        st_step = opt.state["step"]
        self.step_num = int(st_step.item()) if hasattr(st_step, "item") else int(st_step)
        lr_val = opt.learning_rate
        self._last_lr = float(lr_val.item()) if hasattr(lr_val, "item") else float(lr_val)
        self.q_state, self.fp32_state, self.emb_rowv_state = buckets
        self.zipsr_params = sum(int(v[0].size) * 2 for v in self.q_state.values())
        self.fp32_params = sum(int(v[0].size) for v in self.fp32_state.values())
        self.emb_rowv_params = sum(int(v[1].size) for v in self.emb_rowv_state.values())
        self.zipsr_tensors = len(self.q_state)
        self.fp32_tensors = len(self.fp32_state)
        self.emb_rowv_tensors = len(self.emb_rowv_state)


def _set_nested_leaf(root: dict[str, Any], path: str, payload: dict[str, Any]) -> None:
    parts = path.split(".")
    cur: Any = root
    for seg in parts[:-1]:
        if isinstance(cur, dict):
            cur = cur.setdefault(seg, {})
        else:
            cur = cur[int(seg)]
    cur[parts[-1]] = payload


def export_mlx_optimizer_state_dict(
    opt: Any, mx: Any, *, base_weights_sha256: str | None = None
) -> dict[str, Any]:
    """Export ZipSRAdamWMLX state dict in Schema v1/v2 format."""
    buckets: tuple[dict[str, Any], dict[str, Any], dict[str, Any]] = ({}, {}, {})
    _walk_state_buckets(opt.state, "", buckets)
    adapter = _MlxStateAdapter(opt, buckets)
    return export_state_dict(adapter, mx, base_weights_sha256=base_weights_sha256)


def _populate_state_leaves(new_state: dict[str, Any], adapter: _MlxStateAdapter) -> None:
    for name, vals in adapter.q_state.items():
        _set_nested_leaf(new_state, name, dict(zip(("mq", "ms", "vq", "vs"), vals, strict=True)))
    for name, vals in adapter.fp32_state.items():
        _set_nested_leaf(new_state, name, dict(zip(("w32", "m32", "v32"), vals, strict=True)))
    for name, vals in adapter.emb_rowv_state.items():
        _set_nested_leaf(
            new_state, name, dict(zip(("v_row", "m_q_i8", "m_scale_i8"), vals, strict=True))
        )


def import_mlx_optimizer_state_dict(
    opt: Any, state: dict[str, Any], mx: Any, *, strict_config: bool = True
) -> None:
    """Validate and restore Schema v1/v2 checkpoint state into ZipSRAdamWMLX."""
    adapter = _MlxStateAdapter(opt, ({}, {}, {}))
    import_state_dict(adapter, state, mx, strict_config=strict_config)
    new_state: dict[str, Any] = {
        "step": mx.array(adapter.step_num, dtype=mx.uint64),
        "learning_rate": mx.array(adapter._last_lr, dtype=mx.float32),
    }
    _populate_state_leaves(new_state, adapter)
    opt.state = new_state
    opt.base_weights_sha256 = getattr(adapter, "base_weights_sha256", None)


def build_fallback_optimizer_base(import_mx_fn: Any) -> type:
    """Construct CPU fallback Optimizer base class mirroring live MLX state.setter semantics."""

    class _FallbackOptimizer:
        def __init__(self, schedulers: dict[str, Any] | None = None) -> None:
            mx = import_mx_fn()
            self._initialized = False
            self._state: dict[str, Any] = {"step": mx.array(0, dtype=mx.uint64)}
            self._schedulers: dict[str, Any] = dict(schedulers or {})

        @property
        def state(self) -> dict[str, Any]:
            return self._state

        @state.setter
        def state(self, state: dict[str, Any]) -> None:
            # Mirror live mlx.optimizers.Optimizer: assigning state marks optimizer initialized.
            self._initialized = True
            self._state = state

        @property
        def step(self) -> Any:
            return self._state["step"]

        @property
        def learning_rate(self) -> Any:
            return self._state["learning_rate"]

        @learning_rate.setter
        def learning_rate(self, learning_rate: Any) -> None:
            self._state["learning_rate"] = import_mx_fn().array(learning_rate)

        def apply_gradients(self, gradients: Any, model: Any) -> Any:
            raise NotImplementedError

        def update(self, model: Any, gradients: dict[str, Any]) -> None:
            model.update(self.apply_gradients(gradients, model))

        def _maybe_schedule(self, name: str, param: Any) -> None:
            mx = import_mx_fn()
            if callable(param):
                self._schedulers[name] = param
                self._state[name] = _eval_scheduler(param, self.step, mx)
            else:
                self._state[name] = mx.array(param)

    return _FallbackOptimizer


def _eval_scheduler(scheduler: Any, step: Any, mx: Any) -> Any:
    try:
        val = scheduler(step)
    except TypeError:
        step_i = int(step.item()) if hasattr(step, "item") else int(step)
        val = scheduler(step_i)
    if hasattr(val, "astype") and hasattr(val, "dtype"):
        return val
    return mx.array(float(val), dtype=mx.float32)
