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
"""Mode B lazy_row_v_int8_m helpers: O(1) float64 coasting, dedup, and idempotent flush."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.constants import bf16_u16_to_fp32_np, fp32_to_bf16_sr_u16_np, philox4x32_np
from ..core.policy import ZipSRConfig, compute_step_scalars


def _compute_w_sat(beta1: float) -> int:
    if beta1 <= 0.0:
        return 1
    if beta1 <= 0.9:
        return 256
    return min(2048, max(256, int(math.ceil(math.log(1e-9) / math.log(beta1)))))


class LazyEmbCoastSchedule:
    """CPU float64 O(1)-per-step prefix log-WD and re-anchored momentum coasting schedule.

    Explicitly guards `s == 0` (returns `alpha_coast = 0.0`) so `1 - beta2**0 == 0` never NaNs.
    """

    def __init__(self, cfg: ZipSRConfig, *, w_sat: int | None = None) -> None:
        self.beta1 = float(cfg.beta1)
        self.beta2 = float(cfg.beta2)
        self.eps = float(cfg.eps)
        self.wd = float(cfg.weight_decay)
        self.w_sat = _compute_w_sat(self.beta1) if w_sat is None else int(w_sat)
        self.l_wd: list[float] = [0.0]
        self.lr_hist: list[float] = [0.0]
        self.alpha_sat: list[float] = [0.0]
        self.step_count: int = 0

    def advance_step(self, lr: float) -> int:
        """Record step `t = step_count + 1` with scalar `lr` in O(1) float64 ops."""
        lr_f = float(lr)
        if not (math.isfinite(lr_f) and lr_f >= 0.0):
            raise ValueError(f"LazyEmbCoastSchedule lr must be finite >= 0, got {lr}")
        if lr_f * self.wd >= 1.0:
            raise ValueError(f"lr * weight_decay must be < 1.0 for log1p, got {lr_f * self.wd}")
        t = self.step_count + 1
        self.lr_hist.append(lr_f)
        self.l_wd.append(self.l_wd[-1] + math.log1p(-lr_f * self.wd))
        self.alpha_sat.append(0.0)
        self.step_count = t
        # Freeze alpha_sat[s] once s + W_sat completes so dt > W_sat never overflows.
        s_freeze = t - self.w_sat
        if s_freeze >= 1:
            self.alpha_sat[s_freeze] = self._compute_window_alpha(s_freeze, t)
        return t

    def _compute_window_alpha(self, s: int, t_end: int) -> float:
        if s <= 0 or t_end <= s:
            return 0.0
        b1 = self.beta1
        if b1 <= 0.0:
            return 0.0
        acc = 0.0
        b1_pow = 1.0
        limit = min(t_end, s + self.w_sat)
        l_end = self.l_wd[t_end]
        for j in range(s + 1, limit + 1):
            b1_pow *= b1
            bc1_j = max(1.0 - b1**j, 1e-30)
            wd_j = math.exp(l_end - self.l_wd[j])
            acc += (self.lr_hist[j] * b1_pow / bc1_j) * wd_j
        return acc

    def coast_factors(self, s: int, t_end: int) -> tuple[float, float, float, float]:
        """Return exact float64 `(d_wd, alpha_coast, b1_pow, b2_pow)` over `(s, t_end]`."""
        if t_end <= s:
            return 1.0, 0.0, 1.0, 1.0
        if t_end > self.step_count:
            raise ValueError(f"t_end={t_end} exceeds recorded step_count={self.step_count}")
        d_wd = math.exp(self.l_wd[t_end] - self.l_wd[s])
        dt = t_end - s
        if s <= 0:
            # Guard s == 0: row never activated (m_s == 0, 1 - beta2^0 == 0).
            return d_wd, 0.0, 0.0, 0.0
        b1_pow = self.beta1**dt if self.beta1 > 0.0 else 0.0
        b2_pow = self.beta2**dt if self.beta2 > 0.0 else 0.0
        if dt <= self.w_sat:
            alpha = self._compute_window_alpha(s, t_end)
        else:
            s_end = s + self.w_sat
            tail_wd = math.exp(self.l_wd[t_end] - self.l_wd[s_end])
            alpha = self.alpha_sat[s] * tail_wd
        return d_wd, alpha, b1_pow, b2_pow

    def build_gpu_tables(self, target_step: int, mx: Any) -> tuple[Any, Any, Any, Any]:
        """Build `(d_wd_tbl, alpha_tbl, b1_tbl, b2_tbl)` float32 tables indexed by `s in 0..target_step`."""
        n = int(target_step) + 1
        d_wd_np = np.ones(n, dtype=np.float32)
        alpha_np = np.zeros(n, dtype=np.float32)
        b1_np = np.zeros(n, dtype=np.float32)
        b2_np = np.zeros(n, dtype=np.float32)
        for s in range(0, target_step + 1):
            dw, al, b1p, b2p = self.coast_factors(s, target_step)
            d_wd_np[s] = np.float32(dw)
            alpha_np[s] = np.float32(al)
            b1_np[s] = np.float32(b1p)
            b2_np[s] = np.float32(b2p)
        return (
            mx.array(d_wd_np, dtype=mx.float32),
            mx.array(alpha_np, dtype=mx.float32),
            mx.array(b1_np, dtype=mx.float32),
            mx.array(b2_np, dtype=mx.float32),
        )


def _exact_coast_step_fp64(
    w_s: np.ndarray,
    m_s: np.ndarray,
    v_s: float,
    s: int,
    t_end: int,
    schedule: LazyEmbCoastSchedule,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Reference float64 awake transition for a single row from step `s` to `t_end`."""
    d_wd, alpha, b1p, b2p = schedule.coast_factors(s, t_end)
    w_f64 = w_s.astype(np.float64)
    m_f64 = m_s.astype(np.float64)
    if s <= 0 or t_end <= s:
        return (d_wd * w_f64).astype(np.float32), (b1p * m_f64).astype(np.float32), float(v_s * b2p)
    bc2_s = max(1.0 - (schedule.beta2**s), 1e-30)
    v_tilde = math.sqrt(max(float(v_s), 0.0) / bc2_s) + schedule.eps
    w_awake = d_wd * w_f64 - alpha * (m_f64 / v_tilde)
    return w_awake.astype(np.float32), (b1p * m_f64).astype(np.float32), float(v_s * b2p)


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


def _quantize_m_row(m_new: np.ndarray, cols: int, n_blk: int) -> tuple[np.ndarray, np.ndarray]:
    mq_row = np.zeros(cols, dtype=np.int8)
    ms_row = np.zeros(n_blk, dtype=np.float32)
    for b in range(n_blk):
        c0, c1 = b * 128, min(cols, (b + 1) * 128)
        mb = m_new[c0:c1]
        amax = float(np.max(np.abs(mb)))
        s_new = np.float32(0.0 if amax == 0.0 else max(amax * (1.0 / 127.0), 1e-35))
        ms_row[b] = s_new
        if amax != 0.0:
            q = np.clip(mb / s_new, -127.0, 127.0)
            qf = np.where(q >= 0.0, np.floor(q + 0.5), np.ceil(q - 0.5))
            mq_row[c0:c1] = qf.astype(np.int32).astype(np.int8)
    return mq_row, ms_row


def _dequant_m_row(mq_row: np.ndarray, ms_row: np.ndarray, cols: int, n_blk: int) -> np.ndarray:
    m_prev = np.zeros(cols, dtype=np.float32)
    for b in range(n_blk):
        c0, c1 = b * 128, min(cols, (b + 1) * 128)
        m_prev[c0:c1] = mq_row[c0:c1].astype(np.float32) * ms_row[b]
    return m_prev


def _philox_bf16_sr_row(
    w_ideal: np.ndarray, row_id: int, cols: int, seed: int, step: int, n_rounds: int
) -> np.ndarray:
    pairs = (cols + 1) // 2
    offs = row_id * pairs + np.arange(pairs, dtype=np.int64)
    r0 = philox4x32_np(seed, offs, step_counter=step, n_rounds=n_rounds)[0]
    r16 = np.stack((r0 & np.uint32(0xFFFF), (r0 >> np.uint32(16)) & np.uint32(0xFFFF)), axis=-1)
    return fp32_to_bf16_sr_u16_np(w_ideal, r16.reshape(-1)[:cols])


def _update_row_math_np(
    w_aw: np.ndarray, m_aw: np.ndarray, v_aw: float, g_r: np.ndarray, sc: Any, cols: int
) -> tuple[np.ndarray, np.ndarray, np.float32]:
    sum_g2 = float(np.sum(g_r * g_r, dtype=np.float32))
    v_new = np.float32(sc.beta2 * v_aw + sc.one_m_beta2 * (sum_g2 * (1.0 / float(cols))))
    inv_den = np.float32(1.0 / (math.sqrt(max(float(v_new), 0.0)) * sc.inv_sqrt_bc2 + sc.eps))
    m_new = (np.float32(sc.beta1) * m_aw + np.float32(sc.one_m_beta1) * g_r).astype(np.float32)
    w_dec = (w_aw - np.float32(sc.lr_wd_host) * w_aw).astype(np.float32)
    w_ideal = (w_dec - np.float32(sc.lr) * ((m_new * np.float32(sc.inv_bc1)) * inv_den)).astype(
        np.float32
    )
    return w_ideal, m_new, v_new


def _step_one_lazy_row_np(
    state: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    r: int,
    g_r: np.ndarray,
    sc: Any,
    step: int,
    schedule: LazyEmbCoastSchedule,
    cfg: ZipSRConfig,
) -> None:
    cols, n_blk, s = int(state[0].shape[1]), int(state[3].shape[1]), int(state[4][r])
    m_prev = (
        _dequant_m_row(state[2][r], state[3][r], cols, n_blk)
        if s > 0
        else np.zeros(cols, np.float32)
    )
    aw = _exact_coast_step_fp64(
        bf16_u16_to_fp32_np(state[0][r]), m_prev, float(state[1][r]), s, step - 1, schedule
    )
    w_ideal, m_new, state[1][r] = _update_row_math_np(aw[0], aw[1], aw[2], g_r, sc, cols)
    state[0][r] = _philox_bf16_sr_row(w_ideal, r, cols, cfg.seed, step, cfg.n_rounds)
    state[2][r], state[3][r] = _quantize_m_row(m_new, cols, n_blk)
    state[4][r] = np.uint32(step)


def step_emb_rowv_lazy_cpu_ref(
    p_u16: np.ndarray,
    v_row: np.ndarray,
    m_q_i8: np.ndarray,
    m_sc: np.ndarray,
    last_step: np.ndarray,
    token_ids: np.ndarray,
    grad_rows: np.ndarray,
    *,
    step: int,
    schedule: LazyEmbCoastSchedule,
    cfg: ZipSRConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic NumPy CPU reference for Mode B lazy_row_v_int8_m with O(1) coasting."""
    rows, cols = int(p_u16.shape[0]), int(p_u16.shape[1])
    ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
    if ids.size == 0 or int(ids.min()) < 0 or int(ids.max()) >= rows:
        raise ValueError(f"token_ids out of range [0, {rows})")
    uniq, inv = np.unique(ids, return_inverse=True)
    g_agg = np.zeros((uniq.size, cols), dtype=np.float32)
    np.add.at(g_agg, inv, np.asarray(grad_rows, dtype=np.float32))
    out_state = (
        np.array(p_u16, dtype=np.uint16, copy=True),
        np.array(v_row, dtype=np.float32, copy=True),
        np.array(m_q_i8, dtype=np.int8, copy=True),
        np.array(m_sc, dtype=np.float32, copy=True),
        np.array(last_step, dtype=np.uint32, copy=True),
    )
    sc = compute_step_scalars(cfg, step)
    for u_idx, r in enumerate(uniq):
        _step_one_lazy_row_np(out_state, int(r), g_agg[u_idx], sc, step, schedule, cfg)
    return out_state


def _flush_one_row_np(
    bufs: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    r: int,
    sched: LazyEmbCoastSchedule,
    cfg: ZipSRConfig,
) -> None:
    s, target = int(bufs[4][r]), sched.step_count
    if s >= target:
        return
    cols, n_blk = int(bufs[0].shape[1]), int(bufs[3].shape[1])
    m_prev = (
        _dequant_m_row(bufs[2][r], bufs[3][r], cols, n_blk) if s > 0 else np.zeros(cols, np.float32)
    )
    aw = _exact_coast_step_fp64(
        bf16_u16_to_fp32_np(bufs[0][r]), m_prev, float(bufs[1][r]), s, target, sched
    )
    bufs[0][r] = _philox_bf16_sr_row(aw[0], r, cols, cfg.seed, target, cfg.n_rounds)
    bufs[1][r] = np.float32(aw[2])
    bufs[2][r], bufs[3][r] = _quantize_m_row(aw[1], cols, n_blk)
    bufs[4][r] = np.uint32(target)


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
