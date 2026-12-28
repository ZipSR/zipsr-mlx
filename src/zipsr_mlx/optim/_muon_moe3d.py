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
"""3D SwitchLinear MoE microbatched Polar Express helpers (zero .item() sync)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

from ..core.arch_tokens import MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES
from ..core.constants import NS5_COEFFS, resolve_polar_express_coeffs
from ..core.policy import (
    _is_conv_3d_path,
    _is_final_output_head,
    _segment_matches,
    is_no_decay_param,
)
from ._muon_moe_lazy import dispatch_muon_int8_lazy_chunk, dispatch_muon_wb_lazy_chunk
from ._muon_pe_ops import _pe_iterate, _pe_iterate_syrk, _syrk_or_matmul
from ._muon_sparse_tile import (
    dispatch_muon_int8,
    muon_param_seed,
    resolve_muon_eff_lr_and_decay,
    resolve_work_dtype,
)

_MOE_ROUTER_SEGMENTS: frozenset[str] = frozenset({"router", "shared_expert_gate", "gate"})
_MAX_MOE_SCRATCH_BYTES: int = 64 * 1024 * 1024


@dataclass(frozen=True)
class _MoeStepCtx:
    name: str
    shape: tuple[int, int, int]
    is_first: bool
    use_cwd: bool
    use_syrk: bool
    cfg: Any
    lr_f: float
    mx: Any
    ext: Any | None
    e_idx: Any
    uparams: Any
    coeffs: tuple[tuple[float, float, float], ...]
    w_dt: Any
    lazy_beta_eff: Any | None = None
    lazy_d_wd: Any | None = None


def is_muon_3d_moe_param(paths: list[str], shape: tuple[int, ...]) -> bool:
    """Allow 3D (E, D_out, D_in) SwitchLinear expert weights while blocking routers & conv3d."""
    if len(shape) != 3 or shape[0] <= 0 or shape[1] <= 1 or shape[2] <= 1 or not paths:
        return False
    for raw_path in paths:
        segs = raw_path.lower().split(".")
        if _is_final_output_head(segs) or _is_conv_3d_path(segs):
            return False
        if any(_segment_matches(s, MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES) for s in segs):
            return False
        if any(_segment_matches(s, _MOE_ROUTER_SEGMENTS, ("_router", "_gate")) for s in segs):
            return False
    return True


def _resolve_moe_chunk_size(
    sh: tuple[int, int, int], expert_chunk_size: int | Literal["auto"]
) -> int:
    """Closed-form adaptive microbatch size (power of 2 clamped to [1, min(E, 32)])."""
    e_dim, m_dim, n_dim = int(sh[0]), int(sh[1]), int(sh[2])
    if expert_chunk_size != "auto":
        if isinstance(expert_chunk_size, bool) or not isinstance(expert_chunk_size, int):
            raise ValueError(
                f"expert_chunk_size must be a positive int or 'auto', got {expert_chunk_size!r}"
            )
        if expert_chunk_size < 1:
            raise ValueError(f"expert_chunk_size must be >= 1 or 'auto', got {expert_chunk_size!r}")
        return min(e_dim, expert_chunk_size)
    per_exp = math.ceil(1.25 * (7 * m_dim * n_dim + 6 * min(m_dim, n_dim) ** 2))
    active_bytes = e_dim * (m_dim * n_dim * 3 + m_dim * ((n_dim + 127) // 128))
    raw_cap = min(
        max(1, min(int(0.28 * active_bytes), _MAX_MOE_SCRATCH_BYTES) // max(1, per_exp)),
        min(e_dim, 32),
    )
    k = 1
    while (k << 1) <= raw_cap:
        k <<= 1
    if m_dim * n_dim <= 512 * 512 and e_dim >= 16:
        k = max(k, min(e_dim // 8, 16))
    return min(e_dim, k)


def _resolve_moe_active_mask(g_3d: Any, expert_counts: Any | None, mx: Any) -> Any:
    if expert_counts is not None:
        return expert_counts.astype(mx.float32) > mx.array(0.0, dtype=mx.float32)
    zero = mx.array(0.0, dtype=g_3d.dtype)
    return mx.any(g_3d != zero, axis=(1, 2))


def _pack_moe_uparams(name: str, cfg: Any, step_bc: int, use_cwd: bool, mx: Any) -> Any:
    seed = muon_param_seed(cfg.seed, name, cfg.seed_mode)
    return mx.array(
        [
            seed & 0xFFFFFFFF,
            (seed >> 32) & 0xFFFFFFFF,
            step_bc & 0xFFFFFFFF,
            (step_bc >> 32) & 0xFFFFFFFF,
            int(use_cwd),
            int(cfg.n_rounds),
        ],
        dtype=mx.uint32,
    )


def _init_moe_momentum(
    mq_in: Any | None, ms_in: Any | None, shape: tuple[int, int, int], mx: Any
) -> tuple[bool, Any, Any]:
    if mq_in is not None:
        return False, mq_in, ms_in
    return (
        True,
        mx.zeros(shape, dtype=mx.int8),
        mx.full((shape[0], shape[1], (shape[2] + 127) // 128), 127, dtype=mx.uint8),
    )


def _resolve_moe_coeffs(cfg: Any) -> tuple[tuple[float, float, float], ...]:
    if cfg.ortho_method == "polar_express":
        return resolve_polar_express_coeffs(cfg.polar_express_variant, cfg.ortho_steps)
    return (NS5_COEFFS,) * cfg.ortho_steps


def _chunk_inv_scale(u_3d: Any, sq_raw: Any | None, k_cur: int, ctx: _MoeStepCtx) -> Any:
    mx, cfg, sh = ctx.mx, ctx.cfg, ctx.shape
    eps = 1e-6 if cfg.ortho_method == "polar_express" else 1e-7
    mult = 1.0 if cfg.polar_express_variant.endswith("_1p02") else 1.01
    if sq_raw is not None and not (cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5):
        sq_3d = mx.reshape(sq_raw, (k_cur, sh[1], (sh[2] + 127) // 128))
        return (1.0 / (mx.sqrt(mx.sum(sq_3d, axis=(1, 2), keepdims=True)) * mult + eps)).astype(
            mx.bfloat16
        )
    if cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5:
        g0_f = _syrk_or_matmul(u_3d, tall=(sh[1] > sh[2]), ext=ctx.ext, mx=mx).astype(mx.float32)
        return (
            1.0 / (mx.power(mx.sum(g0_f * g0_f, axis=(1, 2), keepdims=True), 0.25) + eps)
        ).astype(mx.bfloat16)
    u_f = u_3d.astype(mx.float32)
    return (1.0 / (mx.sqrt(mx.sum(u_f * u_f, axis=(1, 2), keepdims=True)) * mult + eps)).astype(
        mx.bfloat16
    )


def _normalize_chunk(
    upd_raw: Any, sq_raw: Any | None, k_cur: int, act_chunk: Any, ctx: _MoeStepCtx
) -> Any:
    mx, sh = ctx.mx, ctx.shape
    u_2d = upd_raw.view(mx.bfloat16) if upd_raw.dtype == mx.uint16 else upd_raw
    u_3d = mx.reshape(u_2d, (k_cur, sh[1], sh[2]))
    del upd_raw, u_2d
    inv_s = _chunk_inv_scale(u_3d, sq_raw, k_cur, ctx)
    x = mx.where(act_chunk[:, None, None], u_3d * inv_s, mx.array(0.0, dtype=mx.bfloat16))
    del u_3d, inv_s
    mx.eval(x)
    return x


def _writeback_chunk_fallback(
    e0: int,
    k_cur: int,
    p_3d: Any,
    o_chunk: Any,
    act_chunk: Any,
    sc: tuple[float, float, bool],
    mx: Any,
) -> Any:
    p_c = p_3d[e0 : e0 + k_cur].astype(mx.float32)
    o_f = o_chunk.astype(mx.float32)
    eff_d = mx.where((p_c * o_f) > 0.0, sc[1], 1.0) if sc[2] else sc[1]
    w_c = mx.where(act_chunk[:, None, None], p_c * eff_d - sc[0] * o_f, p_c * sc[1]).astype(
        p_3d.dtype
    )
    p_3d[e0 : e0 + k_cur] = w_c
    return p_3d


def _writeback_chunk(
    e0: int, k_cur: int, p_box: list[Any], o_chunk: Any, active: Any, ctx: _MoeStepCtx
) -> None:
    mx, sh = ctx.mx, ctx.shape
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        ctx.lr_f, (sh[1], sh[2]), o_chunk, ctx.cfg.adjust_lr_mode, ctx.cfg.weight_decay, mx
    )
    if ctx.lazy_d_wd is not None:
        e_in_win = (ctx.e_idx >= e0) & (ctx.e_idx < e0 + k_cur)
        slots = mx.where(e_in_win & active, ctx.e_idx - e0, mx.array(-2, mx.int32))
        p_n = dispatch_muon_wb_lazy_chunk(
            e0, k_cur, p_box, o_chunk, slots, ctx.lazy_d_wd, decay, eff_lr,
            sh, ctx.use_cwd, ctx.uparams, mx, ctx.ext,
        )  # fmt: skip
        del o_chunk, slots
        mx.eval(p_n)
        p_box.append(p_n)
        return
    idx_wb = getattr(ctx.ext, "zipsr_muon_indexed_writeback", None) if ctx.ext else None
    if callable(idx_wb) and p_box[0].dtype in (mx.bfloat16, mx.uint16):
        e_in_win = (ctx.e_idx >= e0) & (ctx.e_idx < e0 + k_cur)
        slots = mx.where(
            e_in_win,
            mx.where(active, ctx.e_idx - e0, mx.array(-1, mx.int32)),
            mx.array(-2, mx.int32),
        )
        dims = mx.array(
            [sh[0], sh[1] * sh[2], sh[0] * sh[1] * sh[2], e0, k_cur],
            dtype=mx.uint32,
        )
        p_n = idx_wb(
            p_box.pop(),
            o_chunk,
            slots,
            dims,
            mx.array([float(decay), float(eff_lr)], mx.float32),
            ctx.uparams,
            bf16_ortho=(o_chunk.dtype == mx.bfloat16),
            win_start_e=e0,
            win_count_e=k_cur,
        )
        del o_chunk, slots
    else:
        p_n = _writeback_chunk_fallback(
            e0,
            k_cur,
            p_box.pop(),
            o_chunk,
            active[e0 : e0 + k_cur],
            (eff_lr, decay, ctx.use_cwd),
            mx,
        )
    mx.eval(p_n)
    p_box.append(p_n)


def _store_k2_momentum_window(
    e0: int, k_cur: int, m_boxes: tuple[list[Any], list[Any]], k2_out: Any, ctx: _MoeStepCtx
) -> tuple[Any, Any | None]:
    mx, sh = ctx.mx, ctx.shape
    mq_c = mx.reshape(k2_out[0], (k_cur, sh[1], sh[2]))
    ms_c = mx.reshape(k2_out[1], (k_cur, sh[1], (sh[2] + 127) // 128))
    if k_cur >= sh[0]:
        mq_n, ms_n = mq_c, ms_c
    else:
        mq_n, ms_n = m_boxes[0].pop(), m_boxes[1].pop()
        mq_n[e0 : e0 + k_cur] = mq_c
        ms_n[e0 : e0 + k_cur] = ms_c
    del mq_c, ms_c
    mx.eval(mq_n, ms_n, k2_out[2], k2_out[3]) if ctx.use_syrk else mx.eval(mq_n, ms_n, k2_out[2])
    m_boxes[0].append(mq_n)
    m_boxes[1].append(ms_n)
    return k2_out[2], (k2_out[3] if ctx.use_syrk else None)


def _run_chunk_k2(
    e0: int,
    k_cur: int,
    m_boxes: tuple[list[Any], list[Any]],
    g_3d: Any,
    ctx: _MoeStepCtx,
) -> Any:
    mx, sh = ctx.mx, ctx.shape
    n_blk = (sh[2] + 127) // 128
    if k_cur >= sh[0]:
        g_c = mx.reshape(g_3d, (sh[0] * sh[1], sh[2]))
        mq_c = mx.reshape(m_boxes[0].pop(), (sh[0] * sh[1], sh[2]))
        ms_c = mx.reshape(m_boxes[1].pop(), (sh[0] * sh[1], n_blk))
    else:
        g_c = mx.reshape(g_3d[e0 : e0 + k_cur], (k_cur * sh[1], sh[2]))
        mq_c = mx.reshape(m_boxes[0][0][e0 : e0 + k_cur], (k_cur * sh[1], sh[2]))
        ms_c = mx.reshape(m_boxes[1][0][e0 : e0 + k_cur], (k_cur * sh[1], n_blk))
    if ctx.lazy_beta_eff is not None:
        b_slice = ctx.lazy_beta_eff if k_cur >= sh[0] else ctx.lazy_beta_eff[e0 : e0 + k_cur]
        return dispatch_muon_int8_lazy_chunk(
            g_c, mq_c, ms_c, b_slice, sh[1], ctx.cfg, ctx.is_first, mx, ctx.ext
        )
    return dispatch_muon_int8(
        ctx.name, g_c, mq_c, ms_c, ctx.cfg, ctx.is_first, mx, ctx.ext,
        return_norm_sq=ctx.use_syrk,
    )  # fmt: skip


def _step_expert_chunk(
    e0: int,
    k_cur: int,
    boxes: tuple[list[Any], list[Any], list[Any]],
    g_3d: Any,
    active: Any,
    ctx: _MoeStepCtx,
) -> None:
    mx, sh = ctx.mx, ctx.shape
    k2_out = _run_chunk_k2(e0, k_cur, (boxes[1], boxes[2]), g_3d, ctx)
    upd_raw, sq_raw = _store_k2_momentum_window(e0, k_cur, (boxes[1], boxes[2]), k2_out, ctx)
    del k2_out
    act_c = active[e0 : e0 + k_cur]
    x = _normalize_chunk(upd_raw, sq_raw, k_cur, act_c, ctx)
    del upd_raw, sq_raw
    o_c = (
        _pe_iterate_syrk(x, ctx.coeffs, mx.bfloat16, mx, ctx.ext, tall=(sh[1] > sh[2]))
        if ctx.use_syrk
        else _pe_iterate(x.astype(ctx.w_dt), ctx.coeffs, ctx.w_dt, mx, tall=(sh[1] > sh[2]))
    )
    del x
    _writeback_chunk(
        e0, k_cur, boxes[0], mx.where(act_c[:, None, None], o_c, mx.array(0.0, dtype=o_c.dtype)),
        active, ctx,
    )  # fmt: skip


def _resolve_chunk_args(
    expert_chunk_size: int | Literal["auto"], window_size: int | None
) -> int | Literal["auto"]:
    if window_size is not None:
        if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size < 1:
            raise ValueError(f"window_size must be a positive int or None, got {window_size!r}")
        if expert_chunk_size != "auto":
            if (
                isinstance(expert_chunk_size, bool)
                or not isinstance(expert_chunk_size, int)
                or expert_chunk_size != window_size
            ):
                raise ValueError(
                    f"Conflicting expert_chunk_size={expert_chunk_size!r} and window_size={window_size!r}"
                )
        return window_size
    return expert_chunk_size


def _build_moe_ctx(
    name: str, sh: tuple[int, int, int], is_first: bool, cfg: Any, step_bc: int,
    lr_f: float, mx: Any, ext: Any | None,
    *, lazy_beta_eff: Any | None = None, lazy_d_wd: Any | None = None,
) -> _MoeStepCtx:  # fmt: skip
    w_dt = resolve_work_dtype(cfg.work_dtype, mx)
    use_cwd = bool(cfg.cwd_2d_only and not is_no_decay_param(name, (sh[1], sh[2])))
    use_syrk = bool(lazy_beta_eff is not None or (ext is not None and w_dt == mx.bfloat16))
    return _MoeStepCtx(
        name=name, shape=sh, is_first=is_first, use_cwd=use_cwd,
        use_syrk=use_syrk,
        cfg=cfg, lr_f=lr_f, mx=mx, ext=ext, e_idx=mx.arange(sh[0], dtype=mx.int32),
        uparams=_pack_moe_uparams(name, cfg, step_bc, use_cwd, mx),
        coeffs=_resolve_moe_coeffs(cfg), w_dt=w_dt,
        lazy_beta_eff=lazy_beta_eff, lazy_d_wd=lazy_d_wd,
    )  # fmt: skip


def step_muon_moe3d_param(
    name: str,
    p_3d: Any,
    g_3d: Any,
    mq_in: Any,
    ms_in: Any,
    *,
    expert_counts: Any | None,
    cfg: Any,
    step_bc: int,
    lr_f: float,
    mx: Any,
    ext: Any | None,
    expert_chunk_size: int | Literal["auto"] = "auto",
    window_size: int | None = None,
    lazy_beta_eff: Any | None = None,
    lazy_d_wd: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Update 3D SwitchLinear expert tensor (E, D_out, D_in) via microbatched PE (zero host sync)."""
    if getattr(mx, "float16", object()) in (p_3d.dtype, g_3d.dtype):
        raise ValueError(f"ZipSRMuon 3D param {name!r} forbids float16.")
    sh = (int(p_3d.shape[0]), int(p_3d.shape[1]), int(p_3d.shape[2]))
    chunk_k = _resolve_moe_chunk_size(sh, _resolve_chunk_args(expert_chunk_size, window_size))
    is_first, mq0, ms0 = _init_moe_momentum(mq_in, ms_in, sh, mx)
    boxes = ([p_3d], [mq0], [ms0])
    del p_3d, mq_in, ms_in, mq0, ms0
    mx.eval(boxes[0][0], boxes[1][0], boxes[2][0])
    active = _resolve_moe_active_mask(g_3d, expert_counts, mx)
    ctx = _build_moe_ctx(
        name, sh, is_first, cfg, step_bc, lr_f, mx, ext,
        lazy_beta_eff=lazy_beta_eff, lazy_d_wd=lazy_d_wd,
    )  # fmt: skip
    for e0 in range(0, sh[0], chunk_k):
        _step_expert_chunk(e0, min(chunk_k, sh[0] - e0), boxes, g_3d, active, ctx)
    return boxes[0].pop(), boxes[1].pop(), boxes[2].pop()
