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
"""Mode B lazy_row_v_int8_m runtime helpers: dedup, GPU/CPU dispatch, and idempotent flush."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.emb_lazy_oracle import (
    LazyEmbCoastSchedule,
    _exact_coast_step_fp64,
    _flush_one_row_np,
    step_emb_rowv_lazy_cpu_ref,
)
from ..core.policy import ZipSRConfig, compute_step_scalars

__all__ = [
    "LazyEmbCoastSchedule",
    "_exact_coast_step_fp64",
    "allocate_emb_lazy_state",
    "apply_lazy_embedding_gradients_impl",
    "dedup_and_segment_sum_rows",
    "flush_lazy_rows_impl",
    "step_emb_rowv_lazy_cpu_ref",
]


def dedup_and_segment_sum_rows(
    token_ids: Any,
    grad_rows: Any,
    vocab_size: int,
    mx: Any,
) -> tuple[Any, Any]:
    """Validate bounds and deterministically aggregate duplicate token IDs in ascending order."""
    ids_np = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    if ids_np.size == 0:
        raise ValueError("token_ids must be non-empty for lazy_row_v_int8_m update.")
    if int(ids_np.min()) < 0 or int(ids_np.max()) >= int(vocab_size):
        raise ValueError(
            f"token_id out of bounds for vocab_size={vocab_size}: "
            f"min={int(ids_np.min())}, max={int(ids_np.max())}"
        )
    grads_np = np.asarray(grad_rows, dtype=np.float32)
    if grads_np.ndim != 2 or grads_np.shape[0] != ids_np.size:
        raise ValueError(
            f"grad_rows shape {grads_np.shape} incompatible with {ids_np.size} token_ids."
        )
    uniq_ids, inv = np.unique(ids_np, return_inverse=True)
    grad_sum = np.zeros((uniq_ids.size, grads_np.shape[1]), dtype=np.float32)
    np.add.at(grad_sum, inv, grads_np)
    return (
        mx.array(uniq_ids.astype(np.uint32), dtype=mx.uint32),
        mx.array(grad_sum, dtype=mx.float32),
    )


def allocate_emb_lazy_state(parameter: Any, state: dict[str, Any], mx: Any) -> None:
    """Allocate Mode B `lazy_row_v_int8_m` state including `last_step: uint32[V]`."""
    rows, cols = int(parameter.shape[0]), int(parameter.shape[1])
    n_blk = (cols + 127) // 128
    state["v_row"] = mx.zeros((rows,), dtype=mx.float32)
    state["m_q_i8"] = mx.zeros((rows, cols), dtype=mx.int8)
    state["m_scale_i8"] = mx.zeros((rows, n_blk), dtype=mx.float32)
    state["last_step"] = mx.zeros((rows,), dtype=mx.uint32)


def _flush_leaf_cpu(
    p: Any, st: dict[str, Any], sched: LazyEmbCoastSchedule, cfg: ZipSRConfig, mx: Any
) -> Any:
    bufs = (
        np.array(p.view(mx.uint16), dtype=np.uint16),
        np.array(st["v_row"], dtype=np.float32),
        np.array(st["m_q_i8"], dtype=np.int8),
        np.array(st["m_scale_i8"], dtype=np.float32),
        np.array(st["last_step"], dtype=np.uint32),
    )
    for r in range(int(bufs[0].shape[0])):
        _flush_one_row_np(bufs, r, sched, cfg)
    st["v_row"], st["m_q_i8"] = mx.array(bufs[1], mx.float32), mx.array(bufs[2], mx.int8)
    st["m_scale_i8"], st["last_step"] = mx.array(bufs[3], mx.float32), mx.array(bufs[4], mx.uint32)
    return mx.array(bufs[0], dtype=mx.uint16).view(mx.bfloat16)


def _pop_lazy_state_boxes(st: dict[str, Any]) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    return [st.pop("v_row")], [st.pop("m_q_i8")], [st.pop("m_scale_i8")], [st.pop("last_step")]


def _store_lazy_outs(st: dict[str, Any], outs: Any) -> Any:
    st["v_row"], st["m_q_i8"] = outs[1], outs[2]
    st["m_scale_i8"], st["last_step"] = outs[3], outs[4]
    return outs[0]


def _flush_one_leaf(
    p_box: list[Any],
    st: dict[str, Any],
    sched: LazyEmbCoastSchedule,
    cfg: ZipSRConfig,
    seed: int,
    flush_fn: Any | None,
    mx: Any,
) -> Any:
    if not callable(flush_fn):
        leaf_cfg = ZipSRConfig(**{**cfg.__dict__, "seed": int(seed)})
        return _flush_leaf_cpu(p_box.pop(), st, sched, leaf_cfg, mx)
    rows, cols = int(p_box[0].shape[0]), int(p_box[0].shape[1])
    tbls = sched.build_gpu_tables(sched.step_count, mx)
    dims = mx.array(
        [
            rows,
            cols,
            (cols + 127) // 128,
            sched.step_count,
            seed & 0xFFFFFFFF,
            (seed >> 32) & 0xFFFFFFFF,
            cfg.n_rounds,
        ],
        dtype=mx.uint32,
    )
    boxes = _pop_lazy_state_boxes(st)
    outs = flush_fn(
        p_box.pop(), boxes[0].pop(), boxes[1].pop(), boxes[2].pop(), boxes[3].pop(),
        *tbls, dims, mx.array([float(cfg.beta2), float(cfg.eps)], dtype=mx.float32),
    )  # fmt: skip
    return _store_lazy_outs(st, outs)


def _parse_param_key_path(param_path: str | tuple[Any, ...]) -> tuple[Any, ...]:
    return param_path if isinstance(param_path, tuple) else tuple(param_path.split("."))


def _run_lazy_step_cpu_fallback(
    p_box: list[Any],
    st: dict[str, Any],
    uniq_ids: Any,
    g_uniq: Any,
    sched: LazyEmbCoastSchedule,
    cfg: ZipSRConfig,
    seed: int,
    mx: Any,
) -> Any:
    out = step_emb_rowv_lazy_cpu_ref(
        np.array(p_box.pop().view(mx.uint16), dtype=np.uint16),
        np.array(st.pop("v_row"), dtype=np.float32),
        np.array(st.pop("m_q_i8"), dtype=np.int8),
        np.array(st.pop("m_scale_i8"), dtype=np.float32),
        np.array(st.pop("last_step"), dtype=np.uint32),
        np.array(uniq_ids, dtype=np.int64),
        np.array(g_uniq, dtype=np.float32),
        step=sched.step_count,
        schedule=sched,
        cfg=ZipSRConfig(**{**cfg.__dict__, "seed": int(seed)}),
    )
    st["v_row"], st["m_q_i8"] = mx.array(out[1], mx.float32), mx.array(out[2], mx.int8)
    st["m_scale_i8"], st["last_step"] = mx.array(out[3], mx.float32), mx.array(out[4], mx.uint32)
    return mx.array(out[0], dtype=mx.uint16).view(mx.bfloat16)


def _build_lazy_step_arrays(
    u_count: int,
    rows: int,
    cols: int,
    seed: int,
    cfg: ZipSRConfig,
    sched: LazyEmbCoastSchedule,
    mx: Any,
) -> tuple[tuple[Any, ...], Any, Any]:
    cur_step = sched.step_count
    sc = compute_step_scalars(cfg, cur_step, lr_override=sched.lr_hist[cur_step])
    tbls = sched.build_gpu_tables(max(cur_step - 1, 0), mx)
    dims = mx.array(
        [
            u_count,
            rows,
            cols,
            (cols + 127) // 128,
            seed & 0xFFFFFFFF,
            (seed >> 32) & 0xFFFFFFFF,
            cur_step,
            cfg.n_rounds,
        ],
        dtype=mx.uint32,
    )
    fparams = mx.array(
        [
            sc.lr, sc.beta1, sc.one_m_beta1, sc.beta2, sc.one_m_beta2,
            sc.inv_bc1, sc.inv_sqrt_bc2, sc.eps, sc.lr_wd_host, 1.0 / float(cols),
        ],
        dtype=mx.float32,
    )  # fmt: skip
    return tbls, dims, fparams


def _run_lazy_step_gpu_or_cpu(
    p_box: list[Any],
    st: dict[str, Any],
    uniq_ids: Any,
    g_uniq: Any,
    sched: LazyEmbCoastSchedule,
    cfg: ZipSRConfig,
    seed: int,
    step_fn: Any | None,
    force_grid_mode: int,
    mx: Any,
) -> Any:
    if not callable(step_fn):
        return _run_lazy_step_cpu_fallback(p_box, st, uniq_ids, g_uniq, sched, cfg, seed, mx)
    tbls, dims, fparams = _build_lazy_step_arrays(
        int(uniq_ids.shape[0]), int(p_box[0].shape[0]), int(p_box[0].shape[1]), seed, cfg, sched, mx
    )
    boxes = _pop_lazy_state_boxes(st)
    outs = step_fn(
        p_box.pop(), g_uniq, uniq_ids,
        boxes[0].pop(), boxes[1].pop(), boxes[2].pop(), boxes[3].pop(),
        *tbls, dims, fparams,
        bf16_grad=(getattr(g_uniq, "dtype", None) == mx.bfloat16),
        force_grid_mode=int(force_grid_mode),
    )  # fmt: skip
    return _store_lazy_outs(st, outs)


def _resolve_untied_lazy_leaf(
    opt: Any, model: Any, param_path: str | tuple[Any, ...]
) -> tuple[Any, Any, Any, dict[str, Any]]:
    from ._mlx_graph import lookup_key_path

    params = model.trainable_parameters()
    if not opt._initialized:
        opt.init(params)
    opt._bind_model_weakref(model)
    canon = opt._alias_to_canonical.get(
        _parse_param_key_path(param_path), _parse_param_key_path(param_path)
    )
    if len(opt._tied_canonical.get(canon, [canon])) > 1:
        raise ValueError(f"Mode B lazy_row_v_int8_m forbids tied embedding parameter: {canon}")
    p, st = lookup_key_path(params, canon), lookup_key_path(opt._state, canon)
    if p is None or not isinstance(st, dict) or "last_step" not in st:
        raise ValueError(f"Embedding leaf {canon} is not initialized for lazy_row_v_int8_m.")
    return params, canon, p, st


def apply_lazy_embedding_gradients_impl(
    opt: Any,
    model: Any,
    param_path: str | tuple[Any, ...],
    token_ids: Any,
    grad_rows: Any,
    *,
    lr: float | None = None,
    force_grid_mode: int = 0,
) -> Any:
    """Validate untied Mode B embedding leaf, dedup IDs, and run donated lazy update."""
    from ._mlx_graph import build_update_tree
    from ._shared import import_mx

    if opt.config.emb_state_mode != "lazy_row_v_int8_m":
        raise ValueError(
            f"apply_lazy_embedding_gradients requires emb_state_mode='lazy_row_v_int8_m', got {opt.config.emb_state_mode!r}"
        )
    mx = import_mx()
    params, canon, p, st = _resolve_untied_lazy_leaf(opt, model, param_path)
    uniq_ids, g_uniq = dedup_and_segment_sum_rows(token_ids, grad_rows, int(p.shape[0]), mx)
    sched = opt._lazy_schedules.setdefault(canon, LazyEmbCoastSchedule(opt.config))
    sched.advance_step(float(opt.config.learning_rate if lr is None else lr))
    p_box = [p]
    del p
    model.update(
        build_update_tree(
            params, (), opt._alias_to_canonical, {canon: mx.zeros((0,), p_box[0].dtype)}
        )
    )
    p_new = _run_lazy_step_gpu_or_cpu(
        p_box, st, uniq_ids, g_uniq, sched, opt.config,
        int((opt._leaf_meta.get(canon) or {}).get("seed", opt.config.seed)),
        getattr(getattr(opt, "_ext", None), "zipsr_emb_rowv_lazy_step", None),
        force_grid_mode, mx,
    )  # fmt: skip
    mx.eval(p_new, st["v_row"], st["m_q_i8"], st["m_scale_i8"], st["last_step"])
    model.update(build_update_tree(params, (), opt._alias_to_canonical, {canon: p_new}))
    opt.state["step"] = mx.array(sched.step_count, dtype=getattr(mx, "uint64", mx.uint32))
    return p_new


def _flush_leaf_if_ready(
    opt: Any, model: Any, params: Any, canon: Any, p: Any, flush_fn: Any | None, mx: Any
) -> Any | None:
    from ._mlx_graph import build_update_tree, lookup_key_path

    st = lookup_key_path(opt._state, canon)
    sched = opt._lazy_schedules.get(canon)
    if not isinstance(st, dict) or "last_step" not in st or sched is None or sched.step_count == 0:
        return None
    p_box = [p]
    del p
    model.update(
        build_update_tree(
            params, (), opt._alias_to_canonical, {canon: mx.zeros((0,), p_box[0].dtype)}
        )
    )
    seed = int((opt._leaf_meta.get(canon) or {}).get("seed", opt.config.seed))
    return _flush_one_leaf(p_box, st, sched, opt.config, seed, flush_fn, mx)


def flush_lazy_rows_impl(opt: Any, model: Any) -> int:
    """Idempotently flush all sleeping Mode B rows to `opt`'s current step."""
    from ._mlx_graph import build_update_tree, flatten_key_paths
    from ._shared import import_mx

    mx = import_mx()
    ext = getattr(opt, "_ext", None)
    flush_fn = getattr(ext, "zipsr_emb_rowv_lazy_flush", None) if ext is not None else None
    params = model.trainable_parameters()
    updated: dict[Any, Any] = {}
    for kp, p in flatten_key_paths(params):
        canon = opt._alias_to_canonical.get(kp, kp)
        if canon not in updated:
            res = _flush_leaf_if_ready(opt, model, params, canon, p, flush_fn, mx)
            if res is not None:
                updated[canon] = res
    if updated:
        model.update(build_update_tree(params, (), opt._alias_to_canonical, updated))
        mx.eval(model.parameters(), opt.state)
    return len(updated)
