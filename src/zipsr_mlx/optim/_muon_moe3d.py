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
"""3D SwitchLinear MoE windowed Batched Polar Express helpers (zero Python .item() sync)."""

from __future__ import annotations

from typing import Any

from ..core.arch_tokens import MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES
from ..core.constants import NS5_COEFFS, resolve_polar_express_coeffs
from ..core.policy import (
    _is_conv_3d_path,
    _is_final_output_head,
    _segment_matches,
    is_no_decay_param,
)
from ._muon_sparse_tile import (
    dispatch_muon_int8,
    muon_param_seed,
    resolve_muon_eff_lr_and_decay,
    resolve_work_dtype,
)

_MOE_ROUTER_SEGMENTS: frozenset[str] = frozenset({"router", "shared_expert_gate", "gate"})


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


def _batched_syrk_or_matmul(x: Any, *, tall: bool, ext: Any | None, mx: Any) -> Any:
    syrk_fn = getattr(ext, "zipsr_bf16_syrk", None) if ext is not None else None
    if callable(syrk_fn) and getattr(x, "dtype", None) == mx.bfloat16:
        b_dim, m_dim, n_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        dims = mx.array([b_dim, m_dim, n_dim, 1 if tall else 0], dtype=mx.uint32)
        return syrk_fn(x, dims, tall=tall)
    return mx.matmul(mx.swapaxes(x, -1, -2), x) if tall else mx.matmul(x, mx.swapaxes(x, -1, -2))


def _batched_pe_window(
    x_win: Any,
    coeffs: tuple[tuple[float, float, float], ...],
    w_dt: Any,
    *,
    tall: bool,
    ext: Any | None,
    mx: Any,
) -> Any:
    """Run Polar Express on a 3D window (B_w, M, N) with right-Gram for tall matrices."""
    x = x_win.astype(w_dt)
    for ak, bk, ck in coeffs:
        gram = _batched_syrk_or_matmul(x, tall=tall, ext=ext, mx=mx)
        g2 = mx.matmul(gram, gram)
        b_mat = (bk * gram.astype(mx.float32) + ck * g2.astype(mx.float32)).astype(w_dt)
        prod = mx.matmul(x, b_mat) if tall else mx.matmul(b_mat, x)
        x = (ak * x.astype(mx.float32) + prod.astype(mx.float32)).astype(w_dt)
    return x


def _select_window_size(d_out: int, d_in: int, requested: int) -> int:
    if requested > 0:
        return int(requested)
    return 4 if max(d_out, d_in) >= 4096 else 8


def _resolve_moe_active_mask(g_3d: Any, expert_counts: Any | None, mx: Any) -> Any:
    if expert_counts is not None:
        return expert_counts.astype(mx.float32) > mx.array(0.0, dtype=mx.float32)
    return mx.sum(mx.abs(g_3d.astype(mx.float32)), axis=(1, 2)) > mx.array(0.0, dtype=mx.float32)


def _run_moe_pe_windows(
    upd_3d: Any,
    mask_3d: Any,
    coeffs: tuple[Any, ...],
    w_dt: Any,
    cfg: Any,
    ext: Any | None,
    mx: Any,
) -> Any:
    sh = (int(upd_3d.shape[0]), int(upd_3d.shape[1]), int(upd_3d.shape[2]))
    b_e = _select_window_size(sh[1], sh[2], 8)
    mult = 1.0 if cfg.polar_express_variant.endswith("_1p02") else 1.01
    chunks: list[Any] = []
    for e0 in range(0, sh[0], b_e):
        sl = slice(e0, min(sh[0], e0 + b_e))
        u_f = mx.where(mask_3d[sl], upd_3d[sl], mx.array(0.0, upd_3d.dtype)).astype(mx.float32)
        norms = mx.sqrt(mx.sum(u_f * u_f, axis=(1, 2), keepdims=True)) * mult + 1e-6
        o_w = _batched_pe_window(
            (u_f / norms).astype(w_dt), coeffs, w_dt, tall=(sh[1] > sh[2]), ext=ext, mx=mx
        )
        chunks.append(mx.where(mask_3d[sl], o_w, mx.array(0.0, o_w.dtype)))
    return mx.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]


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


def _writeback_moe3d(
    name: str,
    p_3d: Any,
    o_3d: Any,
    active_mask: Any,
    cfg: Any,
    step_bc: int,
    lr_f: float,
    mx: Any,
    ext: Any | None,
) -> Any:
    sh = (int(p_3d.shape[0]), int(p_3d.shape[1]), int(p_3d.shape[2]))
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        lr_f, (sh[1], sh[2]), o_3d[0], cfg.adjust_lr_mode, cfg.weight_decay, mx
    )
    use_cwd = bool(cfg.cwd_2d_only and not is_no_decay_param(name, (sh[1], sh[2])))
    idx_wb = getattr(ext, "zipsr_muon_indexed_writeback", None) if ext is not None else None
    if callable(idx_wb) and p_3d.dtype in (mx.bfloat16, mx.uint16):
        slots = mx.where(
            active_mask, mx.arange(sh[0], dtype=mx.int32), mx.full((sh[0],), -1, dtype=mx.int32)
        )
        dims = mx.array([sh[0], sh[1] * sh[2], sh[0] * sh[1] * sh[2]], dtype=mx.uint32)
        return idx_wb(
            p_3d,
            o_3d,
            slots,
            dims,
            mx.array([float(decay), float(eff_lr)], mx.float32),
            _pack_moe_uparams(name, cfg, step_bc, use_cwd, mx),
            bf16_ortho=(o_3d.dtype == mx.bfloat16),
        )
    m3 = active_mask.reshape((sh[0], 1, 1))
    eff_d = (
        mx.where(
            m3 & ((p_3d.astype(mx.float32) * o_3d.astype(mx.float32)) > 0.0),
            decay,
            mx.where(m3, 1.0, decay),
        )
        if use_cwd
        else decay
    )
    return mx.where(
        m3,
        p_3d.astype(mx.float32) * eff_d - eff_lr * o_3d.astype(mx.float32),
        p_3d.astype(mx.float32) * decay,
    ).astype(p_3d.dtype)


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
    window_size: int = 8,
) -> tuple[Any, Any, Any]:
    """Update 3D SwitchLinear expert tensor (E, D_out, D_in) with ZERO Python .item() calls."""
    del window_size
    if getattr(mx, "float16", object()) in (p_3d.dtype, g_3d.dtype):
        raise ValueError(f"ZipSRMuon 3D param {name!r} forbids float16.")
    sh = (int(p_3d.shape[0]), int(p_3d.shape[1]), int(p_3d.shape[2]))
    is_first, mq_in, ms_in = _init_moe_momentum(mq_in, ms_in, sh, mx)
    mq_2d, ms_2d, upd = dispatch_muon_int8(
        name,
        g_3d.reshape((sh[0] * sh[1], sh[2])),
        mq_in.reshape((sh[0] * sh[1], sh[2])),
        ms_in.reshape((sh[0] * sh[1], (sh[2] + 127) // 128)),
        cfg,
        is_first,
        mx,
        ext,
    )
    del mq_in, ms_in
    active = _resolve_moe_active_mask(g_3d, expert_counts, mx)
    o_3d = _run_moe_pe_windows(
        upd.view(mx.bfloat16).reshape(sh),
        active.reshape((sh[0], 1, 1)),
        _resolve_moe_coeffs(cfg),
        resolve_work_dtype(cfg.work_dtype, mx),
        cfg,
        ext,
        mx,
    )
    return (
        _writeback_moe3d(name, p_3d, o_3d, active, cfg, step_bc, lr_f, mx, ext),
        mq_2d.reshape(sh),
        ms_2d.reshape((sh[0], sh[1], (sh[2] + 127) // 128)),
    )
