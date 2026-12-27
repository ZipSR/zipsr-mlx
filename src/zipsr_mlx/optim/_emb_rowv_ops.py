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
"""Graph-mode helpers for Mode A dense emb_rowv routing and checkpoint v2."""

from __future__ import annotations

from typing import Any

from ..core.policy import ZipSRConfig
from ..kernels.metal_dispatch import get_emb_rowv_kernel
from .checkpoint import export_state_dict, import_state_dict


def _stack_1d(mx: Any, items: list[Any], dtype: Any) -> Any:
    casted = [x.astype(dtype) if hasattr(x, "astype") else mx.array(x, dtype=dtype) for x in items]
    stack_fn = getattr(mx, "stack", None)
    return stack_fn(casted) if callable(stack_fn) else mx.array(casted, dtype=dtype)


def compute_bias_correction_graph(step_f32: Any, cfg: ZipSRConfig, mx: Any) -> tuple[Any, Any]:
    """Compute lazy FP32 bias-correction reciprocals for AdamW graph updates."""
    one = mx.array(1.0, dtype=mx.float32)
    floor = mx.array(1e-30, dtype=mx.float32)
    b1 = mx.array(cfg.beta1, dtype=mx.float32)
    b2 = mx.array(cfg.beta2, dtype=mx.float32)
    bc1 = mx.maximum(one - mx.power(b1, step_f32), floor)
    bc2 = mx.maximum(one - mx.power(b2, step_f32), floor)
    return one / bc1, one / mx.sqrt(bc2)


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
        _stack_1d(mx, [*head, wd, *tail, lr_wd, min_phi], mx.float32),
        _stack_1d(mx, [*head, zero, *tail, zero, min_phi], mx.float32),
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
    return _stack_1d(mx, vals, mx.float32)


def build_emb_rowv_dims_graph(
    rows: int,
    cols: int,
    seed: int,
    n_rounds: int,
    in_place_donated: bool,
    ctx: Any,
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
    return _stack_1d(mx, vals, mx.uint32)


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
) -> Any:
    """Dispatch Mode A dense emb_rowv via C++26 Primitive (zero reshape) or Metal fallback."""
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
        self.step_num = (
            int(opt.state["step"].item())
            if hasattr(opt.state["step"], "item")
            else int(opt.state["step"])
        )
        self._last_lr = (
            float(opt.learning_rate.item())
            if hasattr(opt.learning_rate, "item")
            else float(opt.learning_rate)
        )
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
        _set_nested_leaf(new_state, name, dict(zip(("mq", "ms", "vq", "vs"), vals)))
    for name, vals in adapter.fp32_state.items():
        _set_nested_leaf(new_state, name, dict(zip(("w32", "m32", "v32"), vals)))
    for name, vals in adapter.emb_rowv_state.items():
        _set_nested_leaf(new_state, name, dict(zip(("v_row", "m_q_i8", "m_scale_i8"), vals)))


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
    """Construct CPU fallback Optimizer base class when mlx.optimizers is absent."""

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
            self._initialized = False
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

        def update(self, model: Any, gradients: dict[str, Any]) -> None:
            model.update(self.apply_gradients(gradients, model))

        def _maybe_schedule(self, name: str, param: Any) -> None:
            if callable(param):
                self._schedulers[name] = param
                self._state[name] = param(self.step)
            else:
                self._state[name] = import_mx_fn().array(param)

    return _FallbackOptimizer
