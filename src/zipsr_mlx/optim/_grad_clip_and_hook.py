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
"""Tree gradient norm clipping, scaling, and per-layer group-step hook helpers."""

from __future__ import annotations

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


@dataclass(frozen=True)
class _TrainerCfg:
    use_split: bool
    use_clip: bool
    use_scale: bool
    base_scale: float
    base_max_norm: float


def resolve_split_stages(
    split_stages: bool | Literal["auto"],
    max_grad_norm: float | None,
    grad_scale: float | None,
) -> bool:
    if isinstance(split_stages, bool):
        return split_stages
    if split_stages == "auto":
        return (max_grad_norm is not None) or (grad_scale is not None)
    raise ValueError(f"split_stages must be 'auto', True, or False; got {split_stages!r}")


def resolve_next_lr(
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


def read_current_step(opt: Any) -> int:
    st = opt.state.get("step", 0)
    return int(st.item()) if hasattr(st, "item") else int(st)


def validate_overrides(
    cfg: _TrainerCfg, scale_override: float | None, max_norm_override: float | None
) -> None:
    if scale_override is not None and not cfg.use_scale:
        raise ValueError("scale_override requires grad_scale to be set at trainer build time.")
    if max_norm_override is not None and not cfg.use_clip:
        raise ValueError(
            "max_norm_override requires max_grad_norm to be set at trainer build time."
        )


def build_override_arrays(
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


def build_trainer_cfg(
    split_stages: bool | Literal["auto"],
    max_grad_norm: float | None,
    grad_scale: float | None,
) -> _TrainerCfg:
    return _TrainerCfg(
        use_split=resolve_split_stages(split_stages, max_grad_norm, grad_scale),
        use_clip=max_grad_norm is not None,
        use_scale=grad_scale is not None,
        base_scale=1.0 if grad_scale is None else float(grad_scale),
        base_max_norm=0.0 if max_grad_norm is None else float(max_grad_norm),
    )


def gnorm_to_float(gnorm: Any | None) -> float | None:
    if gnorm is None:
        return None
    return float(gnorm.item()) if hasattr(gnorm, "item") else float(gnorm)
