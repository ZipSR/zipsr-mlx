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
"""Compiled trainer (auto single-graph / P1a two-stage split-graph) and layer-group hook."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from ._emb_rowv_ops import _eval_scheduler
from ._mlx_graph import (
    build_graph_step_ctx,
    build_update_tree,
    flatten_key_paths,
    lookup_key_path,
)
from ._shared import import_mx, key_path_to_str, sum_tied_grads


@dataclass(frozen=True)
class _TrainerCfg:
    use_split: bool
    use_clip: bool
    use_scale: bool
    base_scale: float
    base_max_norm: float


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


def _clip_grads_only(grads: Any, max_norm_arr: Any, mx: Any) -> tuple[Any, Any]:
    grad_norm = mx.sqrt(_tree_global_norm_sq(grads, mx))
    denom = mx.maximum(grad_norm, max_norm_arr)
    zero = mx.array(0.0, mx.float32)
    one = mx.array(1.0, mx.float32)
    coef = mx.minimum(mx.where(max_norm_arr > zero, max_norm_arr / denom, one), one)
    return _tree_scale(grads, coef), grad_norm


def _clip_and_scale_grads(
    grads: Any, scale_arr: Any, max_norm_arr: Any, mx: Any
) -> tuple[Any, Any]:
    return _clip_grads_only(_tree_scale(grads, scale_arr), max_norm_arr, mx)


def _resolve_split_stages(
    split_stages: bool | Literal["auto"],
    max_grad_norm: float | None,
    grad_scale: float | None,
) -> bool:
    if isinstance(split_stages, bool):
        return split_stages
    if split_stages == "auto":
        return (max_grad_norm is not None) or (grad_scale is not None)
    raise ValueError(f"split_stages must be 'auto', True, or False; got {split_stages!r}")


def _resolve_next_lr(
    opt: Any, cur_step_idx: int, lr_override: float | None, mx: Any | None = None
) -> float:
    if lr_override is not None:
        return float(lr_override)
    sched = opt._schedulers.get("learning_rate")
    if callable(sched):
        if mx is not None:
            u64_dt = getattr(mx, "uint64", mx.uint32)
            val = _eval_scheduler(sched, mx.array(int(cur_step_idx), u64_dt), mx)
        else:
            val = sched(int(cur_step_idx))
        return float(val.item()) if hasattr(val, "item") else float(val)
    cur = opt.learning_rate
    return float(cur.item()) if hasattr(cur, "item") else float(cur)


def _read_current_step(opt: Any) -> int:
    st = opt.state.get("step", 0)
    return int(st.item()) if hasattr(st, "item") else int(st)


def _make_fwd_raw(
    model: Any,
    val_and_grad: Callable[..., Any],
    mx: Any,
    cfg: _TrainerCfg,
    counts: dict[str, int],
) -> Callable[..., Any]:
    if not cfg.use_clip and not cfg.use_scale:

        def _raw_plain(args: tuple[Any, ...]) -> Any:
            counts["fwd_bwd"] += 1
            return val_and_grad(model, *args)

        return _raw_plain
    if cfg.use_scale and not cfg.use_clip:

        def _raw_scale(args: tuple[Any, ...], scale_arr: Any) -> Any:
            counts["fwd_bwd"] += 1
            loss, grads = val_and_grad(model, *args)
            return loss, _tree_scale(grads, scale_arr)

        return _raw_scale
    if cfg.use_clip and not cfg.use_scale:

        def _raw_clip(args: tuple[Any, ...], max_norm_arr: Any) -> Any:
            counts["fwd_bwd"] += 1
            loss, grads = val_and_grad(model, *args)
            grads, gnorm = _clip_grads_only(grads, max_norm_arr, mx)
            return loss, grads, gnorm

        return _raw_clip

    def _raw_both(args: tuple[Any, ...], scale_arr: Any, max_norm_arr: Any) -> Any:
        counts["fwd_bwd"] += 1
        loss, grads = val_and_grad(model, *args)
        grads, gnorm = _clip_and_scale_grads(grads, scale_arr, max_norm_arr, mx)
        return loss, grads, gnorm

    return _raw_both


def _build_stage_fwd_bwd(
    model: Any,
    loss_fn: Callable[..., Any],
    mx: Any,
    cfg: _TrainerCfg,
    compile_fwd_bwd: bool,
    counts: dict[str, int],
) -> Callable[..., Any]:
    val_and_grad = _import_value_and_grad(model, loss_fn)
    raw = _make_fwd_raw(model, val_and_grad, mx, cfg, counts)
    compile_fn = getattr(mx, "compile", None)
    if compile_fwd_bwd and callable(compile_fn) and hasattr(model, "state"):
        return compile_fn(raw, inputs=model.state, outputs=model.state)  # type: ignore[no-any-return]
    return raw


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


def _apply_fused_update(opt: Any, model: Any, grads: Any, lr_arr: Any, step_arr: Any) -> None:
    updated = opt._apply_gradients_with_arrays(
        grads, model.trainable_parameters(), lr_arr, step_arr
    )
    model.update(updated)


def _make_fused_raw(
    opt: Any,
    model: Any,
    val_and_grad: Callable[..., Any],
    mx: Any,
    cfg: _TrainerCfg,
    counts: dict[str, int],
) -> Callable[..., Any]:
    if not cfg.use_clip and not cfg.use_scale:

        def _fused_plain(args: tuple[Any, ...], lr_arr: Any, step_arr: Any) -> Any:
            counts["fwd_bwd"] += 1
            counts["opt_step"] += 1
            loss, grads = val_and_grad(model, *args)
            _apply_fused_update(opt, model, grads, lr_arr, step_arr)
            return loss

        return _fused_plain
    if cfg.use_scale and not cfg.use_clip:

        def _fused_scale(args: tuple[Any, ...], lr_arr: Any, step_arr: Any, sc: Any) -> Any:
            counts["fwd_bwd"] += 1
            counts["opt_step"] += 1
            loss, grads = val_and_grad(model, *args)
            _apply_fused_update(opt, model, _tree_scale(grads, sc), lr_arr, step_arr)
            return loss

        return _fused_scale
    if cfg.use_clip and not cfg.use_scale:

        def _fused_clip(args: tuple[Any, ...], lr_arr: Any, step_arr: Any, mn: Any) -> Any:
            counts["fwd_bwd"] += 1
            counts["opt_step"] += 1
            loss, grads = val_and_grad(model, *args)
            grads, gnorm = _clip_grads_only(grads, mn, mx)
            _apply_fused_update(opt, model, grads, lr_arr, step_arr)
            return loss, gnorm

        return _fused_clip

    def _fused_both(args: tuple[Any, ...], lr_arr: Any, step_arr: Any, sc: Any, mn: Any) -> Any:
        counts["fwd_bwd"] += 1
        counts["opt_step"] += 1
        loss, grads = val_and_grad(model, *args)
        grads, gnorm = _clip_and_scale_grads(grads, sc, mn, mx)
        _apply_fused_update(opt, model, grads, lr_arr, step_arr)
        return loss, gnorm

    return _fused_both


def _build_fused_step(
    opt: Any,
    model: Any,
    loss_fn: Callable[..., Any],
    mx: Any,
    cfg: _TrainerCfg,
    compile_both: bool,
    counts: dict[str, int],
) -> Callable[..., Any]:
    val_and_grad = _import_value_and_grad(model, loss_fn)
    raw = _make_fused_raw(opt, model, val_and_grad, mx, cfg, counts)
    compile_fn = getattr(mx, "compile", None)
    if compile_both and callable(compile_fn) and hasattr(model, "state"):
        return compile_fn(raw, inputs=[model.state, opt.state], outputs=[model.state, opt.state])  # type: ignore[no-any-return]
    return raw


def _validate_overrides(
    cfg: _TrainerCfg, scale_override: float | None, max_norm_override: float | None
) -> None:
    if scale_override is not None and not cfg.use_scale:
        raise ValueError("scale_override requires grad_scale to be set at trainer build time.")
    if max_norm_override is not None and not cfg.use_clip:
        raise ValueError(
            "max_norm_override requires max_grad_norm to be set at trainer build time."
        )


def _invoke_fwd(
    fwd_fn: Callable[..., Any],
    args: tuple[Any, ...],
    cfg: _TrainerCfg,
    scale_arr: Any | None,
    max_norm_arr: Any | None,
) -> tuple[Any, Any, Any | None]:
    if not cfg.use_clip and not cfg.use_scale:
        loss, grads = fwd_fn(args)
        return loss, grads, None
    if cfg.use_scale and not cfg.use_clip:
        loss, grads = fwd_fn(args, scale_arr)
        return loss, grads, None
    if cfg.use_clip and not cfg.use_scale:
        loss, grads, gnorm = fwd_fn(args, max_norm_arr)
        return loss, grads, gnorm
    loss, grads, gnorm = fwd_fn(args, scale_arr, max_norm_arr)
    return loss, grads, gnorm


def _invoke_fused(
    fused_fn: Callable[..., Any],
    args: tuple[Any, ...],
    cfg: _TrainerCfg,
    lr_step: tuple[Any, Any],
    sc_mn: tuple[Any | None, Any | None],
) -> tuple[Any, Any | None]:
    lr_arr, step_arr = lr_step
    sc_arr, mn_arr = sc_mn
    if not cfg.use_clip and not cfg.use_scale:
        return fused_fn(args, lr_arr, step_arr), None
    if cfg.use_scale and not cfg.use_clip:
        return fused_fn(args, lr_arr, step_arr, sc_arr), None
    if cfg.use_clip and not cfg.use_scale:
        loss, gnorm = fused_fn(args, lr_arr, step_arr, mn_arr)
        return loss, gnorm
    loss, gnorm = fused_fn(args, lr_arr, step_arr, sc_arr, mn_arr)
    return loss, gnorm


def _build_override_arrays(
    cfg: _TrainerCfg, scale_override: float | None, max_norm_override: float | None, mx: Any
) -> tuple[Any | None, Any | None]:
    sc = (
        mx.array(cfg.base_scale if scale_override is None else float(scale_override), mx.float32)
        if cfg.use_scale
        else None
    )
    mn = (
        mx.array(
            cfg.base_max_norm if max_norm_override is None else float(max_norm_override),
            mx.float32,
        )
        if cfg.use_clip
        else None
    )
    return sc, mn


def _build_trainer_cfg(
    split_stages: bool | Literal["auto"],
    max_grad_norm: float | None,
    grad_scale: float | None,
) -> _TrainerCfg:
    return _TrainerCfg(
        use_split=_resolve_split_stages(split_stages, max_grad_norm, grad_scale),
        use_clip=max_grad_norm is not None,
        use_scale=grad_scale is not None,
        base_scale=1.0 if grad_scale is None else float(grad_scale),
        base_max_norm=0.0 if max_grad_norm is None else float(max_grad_norm),
    )


def _model_state_ref(model: Any) -> Any:
    return model.state if hasattr(model, "state") else model.parameters()


def _make_step_runner(
    opt: Any,
    model: Any,
    loss_fn: Callable[..., Any],
    mx: Any,
    cfg: _TrainerCfg,
    compile_flags: tuple[bool, bool],
    counts: dict[str, int],
) -> Callable[..., tuple[Any, Any | None]]:
    c_fwd, c_opt = compile_flags
    if cfg.use_split:
        fwd_fn = _build_stage_fwd_bwd(model, loss_fn, mx, cfg, c_fwd, counts)
        opt_fn = _build_stage_opt_step(opt, model, mx, c_opt, counts)

        def _exec_split(
            args: tuple[Any, ...], lr_step: tuple[Any, Any], sc_mn: tuple[Any, Any]
        ) -> tuple[Any, Any | None]:
            loss, grads, gnorm = _invoke_fwd(fwd_fn, args, cfg, sc_mn[0], sc_mn[1])
            mx.eval(loss, grads) if gnorm is None else mx.eval(loss, grads, gnorm)
            grads_box = [grads]
            del grads
            opt_fn(grads_box.pop(), lr_step[0], lr_step[1])
            mx.eval(_model_state_ref(model), opt.state)
            return loss, gnorm

        return _exec_split

    fused_fn = _build_fused_step(opt, model, loss_fn, mx, cfg, bool(c_fwd and c_opt), counts)

    def _exec_fused(
        args: tuple[Any, ...], lr_step: tuple[Any, Any], sc_mn: tuple[Any, Any]
    ) -> tuple[Any, Any | None]:
        loss, gnorm = _invoke_fused(fused_fn, args, cfg, lr_step, sc_mn)
        m_state = _model_state_ref(model)
        mx.eval(loss, m_state, opt.state) if gnorm is None else mx.eval(
            loss, gnorm, m_state, opt.state
        )
        return loss, gnorm

    return _exec_fused


def _gnorm_to_float(gnorm: Any | None) -> float | None:
    if gnorm is None:
        return None
    return float(gnorm.item()) if hasattr(gnorm, "item") else float(gnorm)


def build_compiled_trainer(
    opt: Any,
    model: Any,
    loss_fn: Callable[..., Any],
    *,
    max_grad_norm: float | None = None,
    grad_scale: float | None = None,
    split_stages: bool | Literal["auto"] = "auto",
    compile_fwd_bwd: bool = True,
    compile_opt_step: bool = True,
) -> Callable[..., tuple[Any, dict[str, Any]]]:
    """Build compiled trainer (single-graph fused when unclipped on 'auto', two-stage P1a else)."""
    cfg = _build_trainer_cfg(split_stages, max_grad_norm, grad_scale)
    mx = import_mx()
    u64_dt = getattr(mx, "uint64", mx.uint32)
    opt.init(model.trainable_parameters())
    mx.eval(model.parameters(), opt.state)
    opt._bind_model_weakref(model)

    counts: dict[str, int] = {"fwd_bwd": 0, "opt_step": 0}
    run_step = _make_step_runner(
        opt, model, loss_fn, mx, cfg, (compile_fwd_bwd, compile_opt_step), counts
    )
    step_box = [_read_current_step(opt)]

    def _train_step(
        *args: Any,
        lr: float | None = None,
        scale_override: float | None = None,
        max_norm_override: float | None = None,
    ) -> tuple[Any, dict[str, Any]]:
        _validate_overrides(cfg, scale_override, max_norm_override)
        cur_step_idx = step_box[0]
        lr_val = _resolve_next_lr(opt, cur_step_idx, lr, mx)
        next_step = cur_step_idx + 1
        lr_step = (mx.array(lr_val, mx.float32), mx.array(next_step, u64_dt))
        sc_mn = _build_override_arrays(cfg, scale_override, max_norm_override, mx)
        loss, gnorm = run_step(args, lr_step, sc_mn)
        step_box[0] = next_step
        meta = {
            "step": next_step,
            "lr": lr_val,
            "grad_norm": _gnorm_to_float(gnorm),
            "split_stages": cfg.use_split,
            "compile_counts": dict(counts),
        }
        return loss, meta

    _train_step.compile_counts = counts  # type: ignore[attr-defined]
    _train_step.split_stages = cfg.use_split  # type: ignore[attr-defined]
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
