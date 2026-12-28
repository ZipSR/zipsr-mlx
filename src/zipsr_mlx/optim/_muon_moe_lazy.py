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
"""3D SwitchLinear MoE O(1) lazy decay state, dispatch, and flush helpers (zero host sync)."""

from __future__ import annotations

from typing import Any

from ..core.muon_lazy_oracle import MoeLazyDecaySchedule
from ..core.policy import is_no_decay_param
from ._shared import group_tied_params as _group_tied_params
from ._shared import import_mlx_utils as _import_mlx_utils


def ensure_moe_lazy_schedules(opt: Any, lr_f: float, target_step: int) -> None:
    """Keep main and zero-WD float64 prefix log-WD schedules aligned to `target_step`."""
    cfg = opt.config
    if opt._moe_lazy_sched is None:
        opt._moe_lazy_sched = MoeLazyDecaySchedule(
            momentum=cfg.momentum, weight_decay=cfg.weight_decay
        )
        opt._moe_lazy_sched_nd = MoeLazyDecaySchedule(momentum=cfg.momentum, weight_decay=0.0)
    while opt._moe_lazy_sched.step_count < target_step:
        opt._moe_lazy_sched.advance_step(lr_f)
        opt._moe_lazy_sched_nd.advance_step(lr_f)


def _select_sched(opt: Any, name: str, shape: tuple[int, int, int]) -> MoeLazyDecaySchedule:
    if is_no_decay_param(name, (shape[1], shape[2])):
        return opt._moe_lazy_sched_nd
    return opt._moe_lazy_sched


def prepare_moe_lazy_step(
    opt: Any,
    name: str,
    shape: tuple[int, int, int],
    active: Any,
    step_bc: int,
    mx: Any,
) -> tuple[Any, Any, Any]:
    """Build GPU `(d_wd_catchup, beta_eff, last_step_next)` via vectorized LUT gathers."""
    last_step = opt._moe_last_step.get(name)
    if last_step is None:
        last_step = mx.zeros((int(shape[0]),), dtype=mx.uint32)
    d_wd_np, beta_np = _select_sched(opt, name, shape).build_step_tables_np(step_bc)
    d_wd = mx.array(d_wd_np, dtype=mx.float32)[last_step]
    beta_tbl = mx.array(beta_np, dtype=mx.float32)
    beta_eff = mx.where(active, beta_tbl[last_step], mx.array(-1.0, dtype=mx.float32))
    return d_wd, beta_eff, mx.where(active, mx.array(int(step_bc), dtype=mx.uint32), last_step)


def _quantize_m_fallback(m_new: Any, sh: tuple[int, int, int], mx: Any) -> tuple[Any, Any]:
    n_blk = (sh[2] + 127) // 128
    pad = n_blk * 128 - sh[2]
    m_pad = mx.pad(m_new, [(0, 0), (0, 0), (0, pad)]) if pad > 0 else m_new
    amax = mx.max(mx.abs(mx.reshape(m_pad, (sh[0], sh[1], n_blk, 128))), axis=-1)
    raw = mx.floor(mx.log2(mx.maximum(amax, 1e-35) * (256.0 / 127.0)) + 119.0 + 0.999999)
    exp_i = mx.clip(mx.where(amax == 0.0, 127.0, raw), 0.0, 254.0).astype(mx.uint8)
    sc_n = mx.repeat(mx.power(2.0, exp_i.astype(mx.float32) - 127.0), 128, axis=2)[:, :, : sh[2]]
    return mx.clip(mx.round(m_new / mx.maximum(sc_n, 1e-35)), -127.0, 127.0).astype(mx.int8), exp_i


def _decode_m_prev_fallback(
    mq_2d: Any, ms_2d: Any, sh: tuple[int, int, int], is_first: bool, mx: Any
) -> Any:
    if is_first:
        return mx.zeros(sh, dtype=mx.float32)
    sc_exp = mx.power(
        2.0, mx.reshape(ms_2d, (sh[0], sh[1], (sh[2] + 127) // 128)).astype(mx.float32) - 127.0
    )
    sc_full = mx.repeat(sc_exp, 128, axis=2)[:, :, : sh[2]]
    return mx.reshape(mq_2d, sh).astype(mx.float32) * sc_full


def _blk_sq_fallback(upd: Any, sh: tuple[int, int, int], mx: Any) -> Any:
    n_blk = (sh[2] + 127) // 128
    pad = n_blk * 128 - sh[2]
    uf = upd.astype(mx.float32)
    u_pad = mx.pad(uf, [(0, 0), (0, 0), (0, pad)]) if pad > 0 else uf
    return mx.sum(mx.reshape(u_pad * u_pad, (sh[0], sh[1], n_blk, 128)), axis=-1)


def _fallback_muon_int8_lazy_3d(
    g_2d: Any,
    mq_2d: Any,
    ms_2d: Any,
    beta_eff_chunk: Any,
    d_out: int,
    cfg: Any,
    is_first: bool,
    mx: Any,
) -> tuple[Any, Any, Any, Any]:
    sh = (int(beta_eff_chunk.shape[0]), d_out, int(g_2d.shape[1]))
    n_blk = (sh[2] + 127) // 128
    skip = beta_eff_chunk[:, None, None] < 0.0
    g_3d = mx.reshape(g_2d, sh).astype(mx.float32)
    m_new = (
        mx.where(skip, 0.0, beta_eff_chunk[:, None, None])
        * _decode_m_prev_fallback(mq_2d, ms_2d, sh, is_first, mx)
        + (1.0 - float(cfg.momentum)) * g_3d
    )
    upd = (
        ((1.0 - float(cfg.momentum)) * g_3d + float(cfg.momentum) * m_new)
        if cfg.nesterov
        else m_new
    )
    upd = mx.where(skip, 0.0, upd).astype(mx.bfloat16)
    q_n, exp_i = _quantize_m_fallback(m_new, sh, mx)
    return (
        mx.reshape(mx.where(skip, mx.reshape(mq_2d, sh), q_n), (sh[0] * d_out, sh[2])),
        mx.reshape(
            mx.where(skip, mx.reshape(ms_2d, (sh[0], d_out, n_blk)), exp_i), (sh[0] * d_out, n_blk)
        ),
        mx.reshape(upd, (sh[0] * d_out, sh[2])),
        mx.reshape(mx.where(skip, 0.0, _blk_sq_fallback(upd, sh, mx)), (sh[0] * d_out, n_blk)),
    )


def dispatch_muon_int8_lazy_chunk(
    g_2d: Any,
    mq_2d: Any,
    ms_2d: Any,
    beta_eff_chunk: Any,
    d_out: int,
    cfg: Any,
    is_first: bool,
    mx: Any,
    ext: Any | None,
) -> tuple[Any, Any, Any, Any]:
    """Dispatch window-sliced lazy K2 primitive (or pure-MLX fallback on CPU)."""
    lazy_fn = getattr(ext, "zipsr_muon_int8_lazy_3d_step", None) if ext is not None else None
    if callable(lazy_fn):
        rows, cols = int(g_2d.shape[0]), int(g_2d.shape[1])
        is_bf16 = getattr(g_2d, "dtype", None) == mx.bfloat16
        outs = lazy_fn(
            g_2d if is_bf16 else g_2d.astype(mx.float32),
            mq_2d,
            ms_2d,
            beta_eff_chunk.astype(mx.float32),
            mx.array(
                [rows, cols, (cols + 127) // 128, int(d_out), int(beta_eff_chunk.shape[0])],
                dtype=mx.uint32,
            ),
            mx.array([float(cfg.momentum), 1.0 - float(cfg.momentum)], dtype=mx.float32),
            mx.array([1 if is_first else 0, 1 if cfg.nesterov else 0], dtype=mx.uint32),
            bf16_grad=is_bf16,
            d_out=int(d_out),
        )
        return outs[0], outs[1], outs[2], outs[3]
    return _fallback_muon_int8_lazy_3d(g_2d, mq_2d, ms_2d, beta_eff_chunk, d_out, cfg, is_first, mx)


def _fallback_muon_wb_lazy(
    e0: int,
    k_cur: int,
    p_3d: Any,
    o_chunk: Any,
    slots: Any,
    d_wd_catchup: Any,
    sc: tuple[float, float, bool],
    mx: Any,
) -> Any:
    p_c = p_3d[e0 : e0 + k_cur].astype(mx.float32)
    sl_c = slots[e0 : e0 + k_cur]
    p_aw = p_c * d_wd_catchup[e0 : e0 + k_cur, None, None].astype(mx.float32)
    o_f = o_chunk.astype(mx.float32)
    eff_d = mx.where((p_aw * o_f) > 0.0, sc[0], 1.0) if sc[2] else sc[0]
    w_upd = mx.where(sl_c[:, None, None] >= 0, p_aw * eff_d - sc[1] * o_f, p_aw * sc[0]).astype(
        p_3d.dtype
    )
    p_3d[e0 : e0 + k_cur] = mx.where(sl_c[:, None, None] == -2, p_3d[e0 : e0 + k_cur], w_upd)
    return p_3d


def dispatch_muon_wb_lazy_chunk(
    e0: int,
    k_cur: int,
    p_box: list[Any],
    o_chunk: Any,
    slots: Any,
    d_wd_catchup: Any,
    decay: float,
    eff_lr: float,
    sh: tuple[int, int, int],
    use_cwd: bool,
    uparams: Any,
    mx: Any,
    ext: Any | None,
) -> Any:
    """Dispatch lazy indexed writeback primitive (full-length `d_wd_catchup[E]`)."""
    wb_fn = getattr(ext, "zipsr_muon_indexed_writeback_lazy", None) if ext is not None else None
    if callable(wb_fn) and p_box[0].dtype in (mx.bfloat16, mx.uint16):
        dims = mx.array([sh[0], sh[1] * sh[2], sh[0] * sh[1] * sh[2], e0, k_cur], dtype=mx.uint32)
        return wb_fn(
            p_box.pop(),
            o_chunk,
            slots,
            d_wd_catchup,
            dims,
            mx.array([float(decay), float(eff_lr)], dtype=mx.float32),
            uparams,
            bf16_ortho=(o_chunk.dtype == mx.bfloat16),
            win_start_e=e0,
            win_count_e=k_cur,
        )
    return _fallback_muon_wb_lazy(
        e0,
        k_cur,
        p_box.pop(),
        o_chunk,
        slots,
        d_wd_catchup,
        (float(decay), float(eff_lr), use_cwd),
        mx,
    )


def _flush_one_moe_weights(
    opt: Any,
    target_model: Any,
    paths: list[str],
    p_box: list[Any],
    sh: tuple[int, int, int],
    d_wd_flush: Any,
    last_step: Any,
    target_step: int,
    mx: Any,
    tree_unflatten: Any,
) -> None:
    from ._muon_moe3d import _pack_moe_uparams

    p_dt = p_box[0].dtype
    target_model.update(tree_unflatten([(pt, mx.zeros((0,), dtype=p_dt)) for pt in paths]))
    slots = mx.where(
        last_step < mx.array(target_step, dtype=mx.uint32),
        mx.array(-1, dtype=mx.int32),
        mx.array(-2, dtype=mx.int32),
    )
    # Force decay=1.0, eff_lr=0.0 so D_wd(s, T) never double-decays step T.
    p_new = dispatch_muon_wb_lazy_chunk(
        0, sh[0], p_box, mx.zeros((1, sh[1], sh[2]), dtype=mx.bfloat16), slots, d_wd_flush,
        1.0, 0.0, sh, False, _pack_moe_uparams(paths[0], opt.config, target_step, False, mx),
        mx, opt._ext,
    )  # fmt: skip
    mx.eval(p_new)
    target_model.update(tree_unflatten([(pt, p_new) for pt in paths]))


def _flush_m_window(
    e0: int,
    k_cur: int,
    m_boxes: tuple[list[Any], list[Any]],
    beta_flush: Any,
    sh: tuple[int, int, int],
    opt: Any,
    mx: Any,
) -> None:
    n_blk = (sh[2] + 127) // 128
    g_zero = mx.zeros((k_cur * sh[1], sh[2]), dtype=mx.bfloat16)
    if k_cur >= sh[0]:
        mq_ci = mx.reshape(m_boxes[0].pop(), (sh[0] * sh[1], sh[2]))
        ms_ci = mx.reshape(m_boxes[1].pop(), (sh[0] * sh[1], n_blk))
        b_slice = beta_flush
    else:
        mq_ci = mx.reshape(m_boxes[0][0][e0 : e0 + k_cur], (k_cur * sh[1], sh[2]))
        ms_ci = mx.reshape(m_boxes[1][0][e0 : e0 + k_cur], (k_cur * sh[1], n_blk))
        b_slice = beta_flush[e0 : e0 + k_cur]
    outs = dispatch_muon_int8_lazy_chunk(
        g_zero, mq_ci, ms_ci, b_slice, sh[1], opt.config, False, mx, opt._ext
    )
    mq_n = mx.reshape(outs[0], (k_cur, sh[1], sh[2]))
    ms_n = mx.reshape(outs[1], (k_cur, sh[1], n_blk))
    if k_cur < sh[0]:
        mq_dst, ms_dst = m_boxes[0].pop(), m_boxes[1].pop()
        mq_dst[e0 : e0 + k_cur], ms_dst[e0 : e0 + k_cur] = mq_n, ms_n
        mq_n, ms_n = mq_dst, ms_dst
    mx.eval(mq_n, ms_n)
    m_boxes[0].append(mq_n)
    m_boxes[1].append(ms_n)


def _flush_one_moe_momentum(
    opt: Any,
    name: str,
    sh: tuple[int, int, int],
    beta_tbl: Any,
    last_step: Any,
    target_step: int,
    mx: Any,
) -> None:
    from ._muon_moe3d import _resolve_moe_chunk_size

    if name not in opt.muon_state:
        return
    need_m = (last_step > mx.array(0, dtype=mx.uint32)) & (
        last_step < mx.array(target_step, dtype=mx.uint32)
    )
    beta_flush = mx.where(need_m, beta_tbl[last_step], mx.array(-1.0, dtype=mx.float32))
    mq_in, ms_in = opt.muon_state.pop(name)
    m_boxes = ([mq_in], [ms_in])
    del mq_in, ms_in
    chunk_k = _resolve_moe_chunk_size(sh, "auto")
    for e0 in range(0, sh[0], chunk_k):
        _flush_m_window(e0, min(chunk_k, sh[0] - e0), m_boxes, beta_flush, sh, opt, mx)
    opt.muon_state[name] = (m_boxes[0].pop(), m_boxes[1].pop())


def _flush_single_param(
    opt: Any,
    target_model: Any,
    name: str,
    entry: tuple[list[str], Any],
    mx: Any,
    tree_unflatten: Any,
) -> None:
    paths, param = entry
    sh = (int(param.shape[0]), int(param.shape[1]), int(param.shape[2]))
    last_step = opt._moe_last_step[name]
    sched = _select_sched(opt, name, sh)
    target_step = int(opt.step_num)
    d_wd_np, beta_np = sched.build_flush_tables_np(target_step)
    if sched.wd > 0.0:
        p_box = [param]
        del param
        _flush_one_moe_weights(
            opt, target_model, paths, p_box, sh,
            mx.array(d_wd_np, dtype=mx.float32)[last_step], last_step, target_step,
            mx, tree_unflatten,
        )  # fmt: skip
    else:
        del param
    _flush_one_moe_momentum(
        opt, name, sh, mx.array(beta_np, dtype=mx.float32), last_step, target_step, mx
    )
    ls_done = mx.full((sh[0],), target_step, dtype=mx.uint32)
    mx.eval(ls_done)
    opt._moe_last_step[name], opt._moe_lazy_dirty[name] = ls_done, False


def _resolve_flush_model(opt: Any, model: Any | None) -> Any:
    if model is not None:
        return model
    target = opt._bound_model_ref() if opt._bound_model_ref is not None else None
    if target is None:
        raise RuntimeError(
            "Cannot flush pending lazy 3D MoE experts without a live model reference; "
            "call opt.flush_lazy_experts(model) before state_dict()."
        )
    return target


def flush_lazy_experts_impl(opt: Any, model: Any | None = None) -> int:
    """Catch up all dirty 3D MoE experts to `opt.step_num` (idempotent, fail-closed)."""
    dirty = sorted(k for k, flag in opt._moe_lazy_dirty.items() if flag)
    if not dirty:
        return 0
    target_model = _resolve_flush_model(opt, model)
    mlx_u = _import_mlx_utils()
    param_map = {
        paths[0]: (paths, p)
        for paths, p in _group_tied_params(list(mlx_u[1](target_model.trainable_parameters())))
    }
    for name in dirty:
        if name not in param_map:
            raise RuntimeError(f"Lazy 3D MoE param {name!r} missing from model during flush.")
        _flush_single_param(opt, target_model, name, param_map[name], mlx_u[0], mlx_u[2])
    return len(dirty)
