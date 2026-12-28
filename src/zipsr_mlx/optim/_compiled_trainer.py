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
"""Split-graph compiled trainer (Stage-1 fwd/bwd/clip, Stage-2 opt_step) and layer-group hook."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ._mlx_graph import (
    build_graph_step_ctx,
    build_update_tree,
    flatten_key_paths,
    lookup_key_path,
)
from ._shared import import_mx, key_path_to_str, sum_tied_grads


def _import_value_and_grad(model: Any, loss_fn: Callable[..., Any]) -> Callable[..., Any]:
    try:
        import mlx.nn as nn

        return nn.value_and_grad(model, loss_fn)
    except ImportError:
        import mlx.core as mx

        return mx.value_and_grad(loss_fn)


def _tree_global_norm_sq(tree: Any, mx: Any) -> Any:
    acc: Any = mx.array(0.0, dtype=mx.float32)
    for _kp, val in flatten_key_paths(tree):
        v32 = val.astype(mx.float32)
        acc = acc + mx.sum(v32 * v32)
    return acc


def _tree_scale(tree: Any, scale_arr: Any) -> Any:
    if isinstance(tree, dict):
        return {k: _tree_scale(v, scale_arr) for k, v in tree.items()}
    if isinstance(tree, list):
        return [_tree_scale(v, scale_arr) for v in tree]
    if isinstance(tree, tuple):
        return tuple(_tree_scale(v, scale_arr) for v in tree)
    if tree is None:
        return None
    return (tree * scale_arr.astype(tree.dtype)) if hasattr(tree, "dtype") else tree


def _clip_and_scale_grads(
    grads: Any, scale_arr: Any, max_norm_arr: Any, mx: Any
) -> tuple[Any, Any]:
    scaled = _tree_scale(grads, scale_arr)
    norm_sq = _tree_global_norm_sq(scaled, mx)
    grad_norm = mx.sqrt(norm_sq)
    denom = mx.maximum(grad_norm, max_norm_arr)
    clip_coef = mx.where(
        max_norm_arr > mx.array(0.0, mx.float32), max_norm_arr / denom, mx.array(1.0, mx.float32)
    )
    clip_coef = mx.minimum(clip_coef, mx.array(1.0, mx.float32))
    return _tree_scale(scaled, clip_coef), grad_norm


def _resolve_next_lr(opt: Any, next_step_int: int, lr_override: float | None) -> float:
    if lr_override is not None:
        return float(lr_override)
    sched = opt._schedulers.get("learning_rate")
    if callable(sched):
        val = sched(int(next_step_int))
        return float(val.item()) if hasattr(val, "item") else float(val)
    cur = opt.learning_rate
    return float(cur.item()) if hasattr(cur, "item") else float(cur)


def _read_current_step(opt: Any) -> int:
    st = opt.state.get("step", 0)
    return int(st.item()) if hasattr(st, "item") else int(st)


def _build_stage_fwd_bwd(
    model: Any,
    loss_fn: Callable[..., Any],
    mx: Any,
    compile_fwd_bwd: bool,
    counts: dict[str, int],
) -> Callable[..., tuple[Any, Any, Any]]:
    val_and_grad = _import_value_and_grad(model, loss_fn)

    def _raw_fwd(args: tuple[Any, ...], scale_arr: Any, max_norm_arr: Any) -> tuple[Any, Any, Any]:
        counts["fwd_bwd"] += 1
        loss, grads = val_and_grad(model, *args)
        grads, gnorm = _clip_and_scale_grads(grads, scale_arr, max_norm_arr, mx)
        return loss, grads, gnorm

    compile_fn = getattr(mx, "compile", None)
    if compile_fwd_bwd and callable(compile_fn) and hasattr(model, "state"):
        return compile_fn(_raw_fwd, inputs=model.state, outputs=model.state)  # type: ignore[no-any-return]
    return _raw_fwd


def _build_stage_opt_step(
    opt: Any,
    model: Any,
    mx: Any,
    compile_opt_step: bool,
    counts: dict[str, int],
) -> Callable[..., None]:
    def _raw_opt(grads_in: Any, lr_arr: Any, step_arr: Any) -> None:
        counts["opt_step"] += 1
        updated = opt._apply_gradients_with_arrays(
            grads_in, model.trainable_parameters(), lr_arr, step_arr
        )
        model.update(updated)

    compile_fn = getattr(mx, "compile", None)
    if compile_opt_step and callable(compile_fn) and hasattr(model, "state"):
        return compile_fn(  # type: ignore[no-any-return]
            _raw_opt, inputs=[model.state, opt.state], outputs=[model.state, opt.state]
        )
    return _raw_opt


def build_compiled_trainer(
    opt: Any,
    model: Any,
    loss_fn: Callable[..., Any],
    *,
    max_grad_norm: float | None = None,
    grad_scale: float | None = None,
    compile_fwd_bwd: bool = True,
    compile_opt_step: bool = True,
) -> Callable[..., tuple[Any, dict[str, Any]]]:
    """Build synchronous split-graph trainer with zero async_eval and 0-D mx.array scalars."""
    mx = import_mx()
    u64_dt = getattr(mx, "uint64", mx.uint32)
    # Explicit pre-init and sync eval BEFORE tracing any compiled closure.
    opt.init(model.trainable_parameters())
    mx.eval(model.parameters(), opt.state)
    opt._bind_model_weakref(model)

    counts: dict[str, int] = {"fwd_bwd": 0, "opt_step": 0}
    fwd_bwd_fn = _build_stage_fwd_bwd(model, loss_fn, mx, compile_fwd_bwd, counts)
    opt_step_fn = _build_stage_opt_step(opt, model, mx, compile_opt_step, counts)

    base_scale = 1.0 if grad_scale is None else float(grad_scale)
    base_max_norm = 0.0 if max_grad_norm is None else float(max_grad_norm)
    step_box = [_read_current_step(opt)]

    def _train_step(
        *args: Any,
        lr: float | None = None,
        scale_override: float | None = None,
        max_norm_override: float | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        scale_arr = mx.array(
            base_scale if scale_override is None else float(scale_override), mx.float32
        )
        max_norm_arr = mx.array(
            base_max_norm if max_norm_override is None else float(max_norm_override), mx.float32
        )
        loss, grads, gnorm = fwd_bwd_fn(args, scale_arr, max_norm_arr)
        # Mandatory synchronous boundary so fwd/bwd activations release before opt_step.
        mx.eval(loss, grads, gnorm)
        grads_box = [grads]
        del grads
        step_box[0] += 1
        lr_val = _resolve_next_lr(opt, step_box[0], lr)
        opt_step_fn(grads_box.pop(), mx.array(lr_val, mx.float32), mx.array(step_box[0], u64_dt))
        mx.eval(model.parameters(), opt.state)
        gn_val = float(gnorm.item()) if hasattr(gnorm, "item") else float(gnorm)
        return loss, {
            "step": step_box[0],
            "lr": lr_val,
            "grad_norm": gn_val,
            "compile_counts": dict(counts),
        }

    _train_step.compile_counts = counts  # type: ignore[attr-defined]
    return _train_step


def _apply_per_layer_rms_clip(layer_grads: Any, max_rms: float, mx: Any) -> Any:
    if max_rms <= 0.0:
        return layer_grads
    norm_sq = _tree_global_norm_sq(layer_grads, mx)
    n_elems = sum(int(v.size) for _kp, v in flatten_key_paths(layer_grads))
    if n_elems <= 0:
        return layer_grads
    rms = mx.sqrt(norm_sq / mx.array(float(n_elems), dtype=mx.float32))
    target = mx.array(float(max_rms), dtype=mx.float32)
    coef = mx.minimum(target / mx.maximum(rms, target), mx.array(1.0, dtype=mx.float32))
    return _tree_scale(layer_grads, coef)


def _apply_group_leaves(
    opt: Any, layer_params: dict[str, Any], eff_grads: Any, ctx: Any, mx: Any
) -> dict[Any, Any]:
    flat_g = dict(flatten_key_paths(eff_grads))
    updated: dict[Any, Any] = {}
    for kp, p in flatten_key_paths(layer_params):
        canon = opt._alias_to_canonical.get(kp, kp)
        st = lookup_key_path(opt._state, canon)
        eff_g = sum_tied_grads(opt._tied_canonical.get(canon, [canon]), flat_g, mx)
        if canon in updated or eff_g is None or not isinstance(st, dict):
            continue
        meta = opt._leaf_meta.get(canon) or opt._init_leaf_state(canon, p, st, mx)
        updated[canon] = opt._apply_leaf_with_meta(key_path_to_str(canon), eff_g, p, st, meta, ctx)
    return updated


def step_layer_group_impl(
    opt: Any,
    layer_params: dict[str, Any],
    layer_grads: dict[str, Any],
    *,
    lr: Any,
    step: Any,
    max_rms: float | None = None,
) -> dict[str, Any]:
    """Minimal pluggable per-layer in-place donation hook for layerwise backward stepping."""
    mx = import_mx()
    u64_dt = getattr(mx, "uint64", mx.uint32)
    if not opt._initialized:
        opt.init(layer_params)
    elif not opt._tied_ready:
        opt._rebuild_tied_maps(layer_params)
    lr_arr = lr.astype(mx.float32) if hasattr(lr, "astype") else mx.array(float(lr), mx.float32)
    step_arr = step.astype(u64_dt) if hasattr(step, "astype") else mx.array(int(step), u64_dt)
    eff_grads = (
        _apply_per_layer_rms_clip(layer_grads, float(max_rms), mx)
        if max_rms is not None
        else layer_grads
    )
    opt.state["learning_rate"], opt.state["step"] = lr_arr, step_arr
    ctx = build_graph_step_ctx(step_arr, lr_arr, opt.config, mx)
    updated = _apply_group_leaves(opt, layer_params, eff_grads, ctx, mx)
    return build_update_tree(layer_params, (), opt._alias_to_canonical, updated)
