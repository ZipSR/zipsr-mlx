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
"""Validation, parameter routing, writeback, and dispatch helpers for ZipSRMuon."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

from ..core.constants import (
    NS5_COEFFS,
    POLAR_EXPRESS_COEFFS,
    resolve_polar_express_coeffs,
)
from ..core.policy import is_no_decay_param
from ._muon_moe3d import _resolve_moe_active_mask, is_muon_3d_moe_param, step_muon_moe3d_param
from ._muon_moe_lazy import prepare_moe_lazy_step
from ._muon_pe_ops import _pe_iterate_syrk, _syrk_or_matmul, polar_express_ortho
from ._muon_sparse_tile import (
    dispatch_muon_bf16_writeback,
    dispatch_muon_int8,
    is_sparse_tile_eligible,
    resolve_muon_eff_lr_and_decay,
    validate_sta_muon_config,
)  # fmt: skip
from ._muon_sparse_tile import muon_param_seed as _muon_param_seed
from ._shared import emit_fp16_warning as _emit_fp16_warning
from ._shared import sum_tied_grads as _sum_tied_grads
from .adamw import ZipSRAdamW


def validate_muon_config(cfg: Any) -> None:
    if not (math.isfinite(cfg.learning_rate) and cfg.learning_rate >= 0.0):
        raise ValueError(f"learning_rate must be finite and >= 0, got {cfg.learning_rate}")
    if not (0.0 <= cfg.momentum < 1.0):
        raise ValueError(f"momentum must lie in [0, 1), got {cfg.momentum}")
    if not (math.isfinite(cfg.weight_decay) and cfg.weight_decay >= 0.0):
        raise ValueError(f"weight_decay must be finite and >= 0, got {cfg.weight_decay}")
    if cfg.ortho_method not in ("polar_express", "ns5"):
        raise ValueError(f"Unsupported ortho_method: {cfg.ortho_method!r}")
    if cfg.polar_express_variant not in POLAR_EXPRESS_COEFFS:
        raise ValueError(f"Unsupported polar_express_variant: {cfg.polar_express_variant!r}")
    if cfg.ortho_steps < 1 or cfg.ortho_steps > 5:
        raise ValueError(f"ortho_steps must be in [1, 5], got {cfg.ortho_steps}")
    if not (0.0 <= cfg.normuon_beta2 < 1.0) or not (
        math.isfinite(cfg.normuon_eps) and cfg.normuon_eps > 0.0
    ):
        raise ValueError("normuon_beta2 must be in [0, 1) and normuon_eps > 0")
    if cfg.normuon_dtype not in ("float32", "bfloat16"):
        raise ValueError(f"normuon_dtype must be float32/bfloat16, got {cfg.normuon_dtype!r}")
    if cfg.work_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"Polar Express forbids float16; got {cfg.work_dtype!r}")
    if cfg.seed_mode not in ("fnv1a_64", "hsdp_blake2b"):
        raise ValueError(f"Unsupported seed_mode: {cfg.seed_mode!r}")
    if cfg.n_rounds < 1:
        raise ValueError(f"n_rounds must be >= 1, got {cfg.n_rounds}")
    if cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5:
        resolve_polar_express_coeffs(cfg.polar_express_variant, cfg.ortho_steps)
    validate_sta_muon_config(cfg)


def writeback_muon_param(
    name: str,
    p: Any,
    o_t: Any,
    cfg: Any,
    step_bc: int,
    lr_f: float,
    mx: Any,
    ext: Any | None = None,
) -> Any:
    rows, cols = int(p.shape[0]), int(p.shape[1])
    eff_lr, decay = resolve_muon_eff_lr_and_decay(
        lr_f, (rows, cols), o_t, cfg.adjust_lr_mode, cfg.weight_decay, mx
    )
    use_cwd = bool(cfg.cwd_2d_only and not is_no_decay_param(name, (rows, cols)))
    if p.dtype == mx.bfloat16:
        return dispatch_muon_bf16_writeback(
            p,
            o_t,
            decay,
            eff_lr,
            _muon_param_seed(cfg.seed, name, cfg.seed_mode),
            step_bc,
            cfg.n_rounds,
            use_cwd,
            mx,
            ext,
        )
    p32, o32 = p.astype(mx.float32), o_t.astype(mx.float32)
    eff_d = mx.where((p32 * o32) > 0.0, decay, 1.0) if use_cwd else decay
    return (p32 * eff_d - eff_lr * o32).astype(p.dtype)


def partition_muon_aux(
    raw_groups: list[tuple[list[str], Any]],
    is_muon_2d_fn: Callable[[list[str], tuple[int, ...]], bool],
) -> tuple[list[tuple[list[str], Any]], list[tuple[list[str], Any]]]:
    muon_g: list[tuple[list[str], Any]] = []
    aux_g: list[tuple[list[str], Any]] = []
    for paths, param in raw_groups:
        sh = tuple(param.shape)
        if is_muon_2d_fn(paths, sh) or is_muon_3d_moe_param(paths, sh):
            muon_g.append((paths, param))
        else:
            aux_g.append((paths, param))
    return muon_g, aux_g


def run_aux_groups(
    model: Any,
    aux: ZipSRAdamW,
    aux_g: list[tuple[list[str], Any]],
    flat_g: dict[str, Any],
    aux_lr: float | None,
    mx: Any,
    tree_unflatten: Any,
) -> None:
    aux._last_lr = aux._current_lr(aux.step_num) if aux_lr is None else float(aux_lr)
    aux_ctx = aux._build_step_ctx(mx, tree_unflatten)
    aux_sorted = aux._partition_groups(aux_g, mx)
    while aux_sorted:
        paths, param = aux_sorted.pop(0)
        if (grad := _sum_tied_grads(paths, flat_g, mx)) is not None:
            aux._update_group(model, paths, param, grad, aux_ctx)
            del grad
        del param
    if aux_ctx.fp16_paths and not aux._warned_fp16:
        aux._warned_fp16 = True
        _emit_fp16_warning(aux_ctx.fp16_paths)
    aux.step_num = aux_ctx.step_bc


def can_use_fast_syrk(opt: Any, name: str, shape: tuple[int, int]) -> bool:
    cfg = opt.config
    return (
        opt._ext is not None
        and cfg.ortho_precond == "none"
        and cfg.work_dtype == "bfloat16"
        and not is_sparse_tile_eligible(
            name, shape, ffn_only=cfg.sparse_tile_ffn_only, frac=cfg.sparse_tile_frac
        )
    )


def run_norm_sq_pe(
    cfg: Any, ext: Any | None, upd_box: list[Any], sq_box: list[Any], tall: bool, mx: Any
) -> Any:
    coeffs = (
        resolve_polar_express_coeffs(cfg.polar_express_variant, cfg.ortho_steps)
        if cfg.ortho_method == "polar_express"
        else (NS5_COEFFS,) * cfg.ortho_steps
    )
    eps = 1e-6 if cfg.ortho_method == "polar_express" else 1e-7
    upd_bf16 = upd_box.pop()
    blk_sq = sq_box.pop()
    if cfg.ortho_method == "polar_express" and cfg.ortho_steps < 5:
        g0_f = _syrk_or_matmul(upd_bf16, tall=tall, ext=ext, mx=mx).astype(mx.float32)
        inv_s = (1.0 / (mx.power(mx.sum(g0_f * g0_f), 0.25) + eps)).astype(mx.bfloat16)
        del g0_f
    else:
        mult = (
            1.0
            if cfg.polar_express_variant.endswith("_1p02")
            else (1.01 if cfg.ortho_method == "polar_express" else 1.0)
        )
        inv_s = (1.0 / (mx.sqrt(mx.sum(blk_sq)) * mult + eps)).astype(mx.bfloat16)
    x = upd_bf16 * inv_s
    del upd_bf16, blk_sq
    mx.eval(x)
    return _pe_iterate_syrk(x, coeffs, mx.bfloat16, mx, ext, tall=tall)


def dispatch_muon_momentum_and_ortho(
    opt: Any,
    name: str,
    g: Any,
    mq_box: list[Any],
    ms_box: list[Any],
    shape: tuple[int, int],
    nbytes: int,
    fast_syrk: bool,
    is_first: bool,
    mx: Any,
) -> tuple[Any, Any, Any, bool]:
    cfg = opt.config
    if fast_syrk:
        mq_out, ms_out, upd_b, blk_sq = dispatch_muon_int8(
            name,
            g,
            mq_box.pop(),
            ms_box.pop(),
            cfg,
            is_first,
            mx,
            opt._ext,
            return_norm_sq=True,
        )
        mx.eval(mq_out, ms_out, upd_b, blk_sq)
        opt.muon_state[name], opt._muon_weight_bytes[name] = (mq_out, ms_out), nbytes
        upd_box, sq_box = [upd_b], [blk_sq]
        del upd_b, blk_sq
        o_t = run_norm_sq_pe(cfg, opt._ext, upd_box, sq_box, shape[0] > shape[1], mx)
        return mq_out, ms_out, o_t, False
    mq_out, ms_out, upd_u16 = dispatch_muon_int8(
        name, g, mq_box.pop(), ms_box.pop(), cfg, is_first, mx, opt._ext
    )
    mx.eval(mq_out, ms_out, upd_u16)
    opt.muon_state[name], opt._muon_weight_bytes[name] = (mq_out, ms_out), nbytes
    if is_sparse_tile_eligible(
        name, shape, ffn_only=cfg.sparse_tile_ffn_only, frac=cfg.sparse_tile_frac
    ):
        return mq_out, ms_out, upd_u16, True
    o_t = polar_express_ortho(
        upd_u16.view(mx.bfloat16),
        variant=cfg.polar_express_variant,
        steps=cfg.ortho_steps,
        work_dtype=cfg.work_dtype,
        ortho_method=cfg.ortho_method,
        ortho_precond=cfg.ortho_precond,
    )
    del upd_u16
    return mq_out, ms_out, o_t, False


def _step_moe3d_group_one(
    opt: Any,
    model: Any,
    paths: list[str],
    p_box: list[Any],
    grad: Any,
    step_bc: int,
    mx: Any,
    tree_unflatten: Any,
    ec: Any | None,
    lazy_experts: bool,
) -> Any:
    m_boxes = [[x] for x in opt.muon_state.pop(paths[0], (None, None))]
    lazy = (
        prepare_moe_lazy_step(
            opt,
            paths[0],
            (int(p_box[0].shape[0]), int(p_box[0].shape[1]), int(p_box[0].shape[2])),
            _resolve_moe_active_mask(grad, ec, mx),
            step_bc,
            mx,
        )
        if lazy_experts
        else (None, None, None)
    )
    model.update(tree_unflatten([(pt, mx.zeros((0,), dtype=p_box[0].dtype)) for pt in paths]))
    p_new, mq_out, ms_out = step_muon_moe3d_param(
        paths[0],
        p_box.pop(),
        grad,
        m_boxes[0].pop(),
        m_boxes[1].pop(),
        expert_counts=ec,
        cfg=opt.config,
        step_bc=step_bc,
        lr_f=opt._last_lr,
        mx=mx,
        ext=opt._ext,
        lazy_beta_eff=lazy[1],
        lazy_d_wd=lazy[0],
    )
    opt.muon_state[paths[0]], opt._muon_weight_bytes[paths[0]] = (mq_out, ms_out), int(p_new.nbytes)
    if lazy[2] is not None:
        mx.eval(p_new, mq_out, ms_out, lazy[2])
        opt._moe_last_step[paths[0]], opt._moe_lazy_dirty[paths[0]] = lazy[2], True
    else:
        mx.eval(p_new, mq_out, ms_out)
    return p_new


def step_muon_group_one(
    opt: Any,
    model: Any,
    paths: list[str],
    p_box: list[Any],
    grad: Any,
    step_bc: int,
    mx: Any,
    tree_unflatten: Any,
    expert_counts: Any | None,
    *,
    lazy_experts: bool = False,
) -> Any:
    if len(p_box[0].shape) != 3:
        return opt._step_muon_param_box(
            paths[0], p_box, grad, step_bc, opt._last_lr, mx,
            model=model, paths=paths, tree_unflatten=tree_unflatten,
        )  # fmt: skip
    ec = expert_counts.get(paths[0]) if isinstance(expert_counts, dict) else expert_counts
    return _step_moe3d_group_one(
        opt, model, paths, p_box, grad, step_bc, mx, tree_unflatten, ec, lazy_experts
    )
