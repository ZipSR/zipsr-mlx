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
"""3D SwitchLinear MoE bounded-expert streaming Polar Express helpers (zero .item() sync)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..core.arch_tokens import MUON_EXCLUDED_SEGMENTS, MUON_EXCLUDED_SUFFIXES
from ..core.constants import NS5_COEFFS, resolve_polar_express_coeffs
from ..core.policy import (
    _is_conv_3d_path,
    _is_final_output_head,
    _segment_matches,
    is_no_decay_param,
)
from ._muon_pe_ops import _pe_iterate, _pe_iterate_syrk, _syrk_or_matmul
from ._muon_sparse_tile import (
    dispatch_muon_int8,
    muon_param_seed,
    resolve_muon_eff_lr_and_decay,
    resolve_work_dtype,
)

_MOE_ROUTER_SEGMENTS: frozenset[str] = frozenset({"router", "shared_expert_gate", "gate"})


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


def _resolve_moe_active_mask(g_3d: Any, expert_counts: Any | None, mx: Any) -> Any:
    if expert_counts is not None:
        return expert_counts.astype(mx.float32) > mx.array(0.0, dtype=mx.float32)
    zero = mx.array(0.0, dtype=g_3d.dtype)
    return mx.stack([mx.any(g_3d[e] != zero) for e in range(int(g_3d.shape[0]))], axis=0)


def _pack_moe_uparams(name: str, cfg: Any, step_bc: int, use_cwd: bool, mx: Any) -> Any:
    seed = muon_param_seed(cfg.seed, name, cfg.seed_mode)
    return mx.array(
        [
            seed & 0xFFFFFFFF, (seed >> 32) & 0xFFFFFFFF,
            step_bc & 0xFFFFFFFF, (step_bc >> 32) & 0xFFFFFFFF,
            int(use_cwd), int(cfg.n_rounds),
        ],
        dtype=mx.uint32,
    )  # fmt: skip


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


def _normalize_single_expert(
    upd_box: list[Any], sq_box: list[Any], act_e: Any, ctx: _MoeStepCtx
) -> Any:
    mx, cfg = ctx.mx, ctx.cfg
    u_raw = upd_box.pop()
    u_2d = u_raw.view(mx.bfloat16) if u_raw.dtype == mx.uint16 else u_raw
    del u_raw
    eps = 1e-6 if cfg.ortho_method == "polar_express" else 1e-7
    mult = 1.0 if cfg.polar_express_variant.endswith("_1p02") else 1.01
    if sq_box and not (cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5):
        inv_s = (1.0 / (mx.sqrt(mx.sum(sq_box.pop())) * mult + eps)).astype(mx.bfloat16)
    elif cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5:
        if sq_box:
            sq_box.pop()
        g0_f = _syrk_or_matmul(
            u_2d, tall=(int(u_2d.shape[0]) > int(u_2d.shape[1])), ext=ctx.ext, mx=mx
        ).astype(mx.float32)
        inv_s = (1.0 / (mx.power(mx.sum(g0_f * g0_f), 0.25) + eps)).astype(mx.bfloat16)
        del g0_f
    else:
        u_f = u_2d.astype(mx.float32)
        inv_s = (1.0 / (mx.sqrt(mx.sum(u_f * u_f)) * mult + eps)).astype(mx.bfloat16)
        del u_f
    x = mx.where(act_e, u_2d * inv_s, mx.array(0.0, dtype=mx.bfloat16))
    del u_2d, inv_s
    mx.eval(x)
    return x


def _run_single_expert_ortho(
    upd_box: list[Any], sq_box: list[Any], act_e: Any, ctx: _MoeStepCtx
) -> Any:
    x = _normalize_single_expert(upd_box, sq_box, act_e, ctx)
    tall = int(x.shape[0]) > int(x.shape[1])
    if ctx.use_syrk:
        o_e = _pe_iterate_syrk(x, ctx.coeffs, ctx.mx.bfloat16, ctx.mx, ctx.ext, tall=tall)
    else:
        o_e = _pe_iterate(x.astype(ctx.w_dt), ctx.coeffs, ctx.w_dt, ctx.mx, tall=tall)
    del x
    o_e = ctx.mx.where(act_e, o_e, ctx.mx.array(0.0, dtype=o_e.dtype))
    ctx.mx.eval(o_e)
    return o_e


def _scatter_expert_momentum(
    e: int, mq_box: list[Any], ms_box: list[Any], mq_e: Any, ms_e: Any, mx: Any
) -> None:
    idx_e = mx.array([e], dtype=mx.int32)
    mx.eval(idx_e)
    mq_n = mq_box.pop()
    ms_n = ms_box.pop()
    mq_n[idx_e] = mq_e[None]
    ms_n[idx_e] = ms_e[None]
    del mq_e, ms_e, idx_e
    mx.eval(mq_n, ms_n)
    mq_box.append(mq_n)
    ms_box.append(ms_n)


def _writeback_single_expert_fallback(
    e: int, p_3d: Any, o_e: Any, is_act: Any, sc: tuple[float, float, bool], mx: Any
) -> Any:
    p_e = p_3d[e].astype(mx.float32)
    o_f = o_e.astype(mx.float32)
    eff_d = mx.where((p_e * o_f) > 0.0, sc[1], 1.0) if sc[2] else sc[1]
    w_e = mx.where(is_act, p_e * eff_d - sc[0] * o_f, p_e * sc[1]).astype(p_3d.dtype)
    idx_e = mx.array([e], dtype=mx.int32)
    mx.eval(idx_e)
    p_3d[idx_e] = w_e[None]
    return p_3d


def _writeback_single_expert(
    e: int, p_box: list[Any], o_e: Any, active: Any, ctx: _MoeStepCtx
) -> None:
    mx, sh = ctx.mx, ctx.shape
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        ctx.lr_f, (sh[1], sh[2]), o_e, ctx.cfg.adjust_lr_mode, ctx.cfg.weight_decay, mx
    )
    idx_wb = getattr(ctx.ext, "zipsr_muon_indexed_writeback", None) if ctx.ext else None
    if callable(idx_wb) and p_box[0].dtype in (mx.bfloat16, mx.uint16):
        slots = mx.where(
            ctx.e_idx == e,
            mx.where(active, mx.array(0, mx.int32), mx.array(-1, mx.int32)),
            mx.array(-2, mx.int32),
        )
        dims = mx.array([sh[0], sh[1] * sh[2], sh[0] * sh[1] * sh[2]], dtype=mx.uint32)
        p_n = idx_wb(
            p_box.pop(), o_e[None], slots, dims,
            mx.array([float(decay), float(eff_lr)], mx.float32), ctx.uparams,
            bf16_ortho=(o_e.dtype == mx.bfloat16),
        )  # fmt: skip
        del o_e, slots
    else:
        p_n = _writeback_single_expert_fallback(
            e, p_box.pop(), o_e, active[e], (eff_lr, decay, ctx.use_cwd), mx
        )
    mx.eval(p_n)
    p_box.append(p_n)


def _step_one_expert(
    e: int,
    boxes: tuple[list[Any], list[Any], list[Any]],
    g_3d: Any,
    active: Any,
    ctx: _MoeStepCtx,
) -> None:
    k2_out = dispatch_muon_int8(
        ctx.name, g_3d[e], boxes[1][0][e], boxes[2][0][e],
        ctx.cfg, ctx.is_first, ctx.mx, ctx.ext, return_norm_sq=ctx.use_syrk,
    )  # fmt: skip
    ctx.mx.eval(*k2_out)
    upd_box = [k2_out[2]]
    sq_box = [k2_out[3]] if ctx.use_syrk else []
    _scatter_expert_momentum(e, boxes[1], boxes[2], k2_out[0], k2_out[1], ctx.mx)
    del k2_out
    o_e = _run_single_expert_ortho(upd_box, sq_box, active[e], ctx)
    _writeback_single_expert(e, boxes[0], o_e, active, ctx)


def _build_moe_ctx(
    name: str, sh: tuple[int, int, int], is_first: bool, cfg: Any, step_bc: int,
    lr_f: float, mx: Any, ext: Any | None,
) -> _MoeStepCtx:  # fmt: skip
    w_dt = resolve_work_dtype(cfg.work_dtype, mx)
    use_cwd = bool(cfg.cwd_2d_only and not is_no_decay_param(name, (sh[1], sh[2])))
    return _MoeStepCtx(
        name=name, shape=sh, is_first=is_first, use_cwd=use_cwd,
        use_syrk=bool(ext is not None and w_dt == mx.bfloat16),
        cfg=cfg, lr_f=lr_f, mx=mx, ext=ext, e_idx=mx.arange(sh[0], dtype=mx.int32),
        uparams=_pack_moe_uparams(name, cfg, step_bc, use_cwd, mx),
        coeffs=_resolve_moe_coeffs(cfg), w_dt=w_dt,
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
    expert_chunk_size: int = 1,
    window_size: int | None = None,
) -> tuple[Any, Any, Any]:
    """Update 3D SwitchLinear expert tensor (E, D_out, D_in) streaming bounded experts (zero .item())."""
    del expert_chunk_size, window_size
    if getattr(mx, "float16", object()) in (p_3d.dtype, g_3d.dtype):
        raise ValueError(f"ZipSRMuon 3D param {name!r} forbids float16.")
    sh = (int(p_3d.shape[0]), int(p_3d.shape[1]), int(p_3d.shape[2]))
    is_first, mq0, ms0 = _init_moe_momentum(mq_in, ms_in, sh, mx)
    boxes = ([p_3d], [mq0], [ms0])
    del p_3d, mq_in, ms_in, mq0, ms0
    mx.eval(boxes[0][0], boxes[1][0], boxes[2][0])
    active = _resolve_moe_active_mask(g_3d, expert_counts, mx)
    ctx = _build_moe_ctx(name, sh, is_first, cfg, step_bc, lr_f, mx, ext)
    for e in range(sh[0]):
        _step_one_expert(e, boxes, g_3d, active, ctx)
    return boxes[0].pop(), boxes[1].pop(), boxes[2].pop()
