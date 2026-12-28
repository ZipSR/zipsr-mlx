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
"""Grad-path cleanup, chunking, and cached-state validators for ZipSRAdamW."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..core.policy import (
    StepScalars,
    compute_step_scalars,
    is_cautious_exempt_param,
    is_no_decay_param,
)
from ..kernels.metal_dispatch import (
    build_adamw_fparams,
    build_adamw_step_u,
)
from ._shared import make_fp32_scalar_tuples, sum_tied_grads


def _clear_grad_dict(node: dict[Any, Any], path: str) -> bool:
    if path in node:
        del node[path]
        return True
    dot = path.find(".")
    while dot >= 0:
        head = path[:dot]
        if head in node and _clear_grad_path(node[head], path[dot + 1 :]):
            return True
        dot = path.find(".", dot + 1)
    return False


def _clear_grad_path(node: Any, path: str) -> bool:
    if isinstance(node, dict):
        return _clear_grad_dict(node, path)
    if not isinstance(node, list):
        return False
    head, sep, tail = path.partition(".")
    if not head.isdigit():
        return False
    idx = int(head)
    if idx < 0 or idx >= len(node):
        return False
    if not sep:
        node[idx] = None
        return True
    return _clear_grad_path(node[idx], tail)


def _clear_group_grads(paths: list[str], grads: Any) -> None:
    for path in paths:
        _clear_grad_path(grads, path)


def _group_no_decay(paths: list[str], shape: tuple[int, ...]) -> bool:
    return any(is_no_decay_param(p_path, shape) for p_path in paths)


def _group_cautious_exempt(paths: list[str]) -> bool:
    return any(is_cautious_exempt_param(p_path) for p_path in paths)


def _append_updates(updates: list[tuple[str, Any]], paths: list[str], val: Any) -> None:
    for path in paths:
        updates.append((path, val))


def _pop_chunk_with_grads(
    groups: list[tuple[list[str], Any]],
    limit: int,
    flat_g: dict[str, Any],
    mx: Any,
) -> list[tuple[list[str], Any, Any]]:
    batch: list[tuple[list[str], Any, Any]] = []
    while groups and len(batch) < limit:
        paths, param = groups.pop(0)
        grad = sum_tied_grads(paths, flat_g, mx)
        if grad is not None:
            batch.append((paths, param, grad))
        else:
            del param
    return batch


def _validate_cached_q_state(name: str, entry: tuple[Any, ...], numel: int, mx: Any) -> None:
    if len(entry) != 4:
        raise ValueError(f"Cached q_state[{name!r}] must be a 4-tuple, got length {len(entry)}")
    specs = (
        ("mq", entry[0], numel // 2, mx.uint8),
        ("ms", entry[1], numel // 128, mx.float32),
        ("vq", entry[2], numel // 2, mx.uint8),
        ("vs", entry[3], numel // 128, mx.float32),
    )
    for label, arr, exp_size, exp_dt in specs:
        if int(getattr(arr, "size", -1)) != exp_size or getattr(arr, "dtype", None) != exp_dt:
            raise ValueError(
                f"Cached q_state[{name!r}].{label} mismatch for numel={numel}: "
                f"expected size={exp_size} dtype={exp_dt}, "
                f"got size={getattr(arr, 'size', None)} dtype={getattr(arr, 'dtype', None)}"
            )


def _validate_cached_fp32_state(
    name: str, entry: tuple[Any, ...], shape: tuple[int, ...], mx: Any
) -> None:
    if len(entry) != 3:
        raise ValueError(f"Cached fp32_state[{name!r}] must be a 3-tuple, got length {len(entry)}")
    for label, arr in zip(("w32", "m32", "v32"), entry, strict=True):
        if tuple(getattr(arr, "shape", ())) != shape or getattr(arr, "dtype", None) != mx.float32:
            raise ValueError(
                f"Cached fp32_state[{name!r}].{label} mismatch: expected shape={shape} "
                f"dtype={mx.float32}, got shape={getattr(arr, 'shape', None)} "
                f"dtype={getattr(arr, 'dtype', None)}"
            )


@dataclasses.dataclass
class _StepContext:
    step_bc: int
    sc: StepScalars
    sc_nodecay: StepScalars
    fparams_decay: Any
    fparams_nodecay: Any
    step_u_pair: tuple[Any, Any]
    fp32_scalars: tuple[tuple[Any, ...], tuple[Any, ...]]
    fp16_paths: list[str]
    mx: Any
    tree_unflatten: Any


def build_step_ctx_impl(opt: Any, mx: Any, tree_unflatten: Any) -> _StepContext:
    step_bc = opt.step_num + 1
    sc = compute_step_scalars(opt.config, step_bc, lr_override=opt._last_lr)
    sc_nd = compute_step_scalars(
        dataclasses.replace(opt.config, weight_decay=0.0), step_bc, lr_override=opt._last_lr
    )
    return _StepContext(
        step_bc=step_bc,
        sc=sc,
        sc_nodecay=sc_nd,
        fparams_decay=build_adamw_fparams(sc, opt.config, mx),
        fparams_nodecay=build_adamw_fparams(sc_nd, opt.config, mx),
        step_u_pair=(
            build_adamw_step_u(step_bc, False, mx),
            build_adamw_step_u(step_bc, True, mx),
        ),
        fp32_scalars=make_fp32_scalar_tuples(sc, mx),
        fp16_paths=[],
        mx=mx,
        tree_unflatten=tree_unflatten,
    )


def run_trunk_chunk_impl(
    opt: Any, model: Any, batch: list[Any], grads: Any, consume_grads: bool, ctx: _StepContext
) -> None:
    for paths, param, grad in batch:
        opt._validate_zipsr_leaf(paths[0], param, grad, ctx.mx)
    eval_bufs: list[Any] = []
    new_states: list[tuple[str, tuple[Any, Any, Any, Any]]] = []
    updates: list[tuple[str, Any]] = []
    while batch:
        paths, param, grad = batch.pop(0)
        if consume_grads:
            _clear_group_grads(paths, grads)
        no_decay = _group_no_decay(paths, tuple(param.shape))
        p_new, q_st = opt._launch_zipsr_leaf(
            paths[0],
            param,
            grad,
            ctx.step_bc,
            ctx.sc_nodecay if no_decay else ctx.sc,
            ctx.mx,
            fparams=ctx.fparams_nodecay if no_decay else ctx.fparams_decay,
            step_u=ctx.step_u_pair[1 if paths[0] not in opt.q_state else 0],
        )
        eval_bufs.extend((p_new, *q_st))
        new_states.append((paths[0], q_st))
        _append_updates(updates, paths, p_new)
        del param, grad, p_new, q_st
    ctx.mx.eval(*eval_bufs)
    opt.q_state.update(new_states)
    model.update(ctx.tree_unflatten(updates))


def run_island_chunk_impl(
    opt: Any, model: Any, batch: list[Any], grads: Any, consume_grads: bool, ctx: _StepContext
) -> None:
    for paths, param, grad in batch:
        opt._validate_fp32_leaf(paths[0], param, grad, ctx.mx)
    eval_bufs: list[Any] = []
    new_states: list[tuple[str, tuple[Any, Any, Any]]] = []
    updates: list[tuple[str, Any]] = []
    while batch:
        paths, param, grad = batch.pop(0)
        opt._record_fp16_if_fallback(paths, param, ctx)
        if consume_grads:
            _clear_group_grads(paths, grads)
        sc_t = ctx.fp32_scalars[1 if _group_no_decay(paths, tuple(param.shape)) else 0]
        use_caut = (
            opt._fp32_island_cautious
            and opt.config.use_cautious
            and not _group_cautious_exempt(paths)
        )
        out = opt._launch_fp32_leaf(paths[0], param, grad, sc_t, ctx.mx, use_cautious=use_caut)
        eval_bufs.extend(out)
        new_states.append((paths[0], (out[0], out[1], out[2])))
        _append_updates(updates, paths, out[3])
        del param, grad, out
    ctx.mx.eval(*eval_bufs)
    opt.fp32_state.update(new_states)
    model.update(ctx.tree_unflatten(updates))
