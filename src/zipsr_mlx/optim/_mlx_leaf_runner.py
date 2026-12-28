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
"""Leaf classification, state allocation, and batch dispatch helpers for ZipSRAdamWMLX."""

from __future__ import annotations

from typing import Any

from ..core.policy import (
    is_cautious_exempt_param,
    is_fp32_island,
    is_no_decay_param,
    should_use_emb_rowv,
)
from ..kernels.metal_dispatch import build_adamw_dims_seed_flags, get_adamw_kernel
from ._emb_lazy_ops import allocate_emb_lazy_state
from ._emb_rowv_ops import allocate_emb_rowv_state, launch_emb_rowv_graph
from ._mlx_graph import (
    GraphStepContext,
    KeyPath,
    apply_fp32_graph,
    dispatch_batch_entries,
    has_restored_state,
    lookup_key_path,
)
from ._shared import (
    key_path_to_str,
    stable_param_seed,
    sum_tied_grads,
    validate_grad_shape,
    validate_numel_bounds,
)


def alias_strs(opt: Any, kp: KeyPath) -> list[str]:
    canon = opt._alias_to_canonical.get(kp, kp)
    return [key_path_to_str(p) for p in opt._tied_canonical.get(canon, [kp])]


def classify_leaf(opt: Any, kp: KeyPath, parameter: Any, mx: Any) -> dict[str, Any]:
    shape = tuple(parameter.shape)
    paths = alias_strs(opt, kp)
    is_emb = parameter.dtype == mx.bfloat16 and any(
        should_use_emb_rowv(p, shape, opt.config) for p in paths
    )
    island = (not is_emb) and (
        (parameter.dtype != mx.bfloat16)
        or any(
            is_fp32_island(
                p, shape, block_size=opt.config.block_size, fp32_island_fn=opt._fp32_island_fn
            )
            for p in paths
        )
    )
    return {
        "is_island": island,
        "is_emb_rowv": is_emb,
        "no_decay": any(is_no_decay_param(p, shape) for p in paths),
        "cautious_exempt": any(is_cautious_exempt_param(p) for p in paths),
        "seed": stable_param_seed(opt.config.seed, key_path_to_str(kp)),
    }


def allocate_leaf_state(
    opt: Any, meta: dict[str, Any], parameter: Any, state: dict[str, Any], mx: Any
) -> None:
    if meta.get("is_emb_rowv"):
        if opt.config.emb_state_mode == "lazy_row_v_int8_m":
            allocate_emb_lazy_state(parameter, state, mx)
        else:
            allocate_emb_rowv_state(parameter, state, mx)
        return
    if meta["is_island"]:
        w32 = parameter.astype(mx.float32)
        state["w32"], state["m32"], state["v32"] = w32, mx.zeros_like(w32), mx.zeros_like(w32)
        return
    numel = int(parameter.size)
    nb = numel // 128
    state["mq"] = mx.zeros((numel // 2,), dtype=mx.uint8)
    state["ms"] = mx.zeros((nb,), dtype=mx.float32)
    state["vq"] = mx.zeros((numel // 2,), dtype=mx.uint8)
    state["vs"] = mx.zeros((nb,), dtype=mx.float32)


def build_restored_meta(
    opt: Any, kp: KeyPath, parameter: Any, state: dict[str, Any]
) -> dict[str, Any]:
    shape = tuple(parameter.shape)
    paths = alias_strs(opt, kp)
    return {
        "is_island": "w32" in state,
        "is_emb_rowv": "v_row" in state,
        "no_decay": any(is_no_decay_param(p, shape) for p in paths),
        "cautious_exempt": any(is_cautious_exempt_param(p) for p in paths),
        "seed": stable_param_seed(opt.config.seed, key_path_to_str(kp)),
    }


def cache_trunk_dims(opt: Any, path_s: str, meta: dict[str, Any], parameter: Any, mx: Any) -> None:
    if meta["is_island"] or meta.get("is_emb_rowv"):
        return
    numel = int(parameter.size)
    opt._dims_cache[(path_s, numel)] = build_adamw_dims_seed_flags(
        numel, meta["seed"], opt.config, mx
    )


def init_leaf_state(
    opt: Any, kp: KeyPath, parameter: Any, state: dict[str, Any], mx: Any
) -> dict[str, Any]:
    canon = opt._alias_to_canonical.get(kp, kp)
    if canon != kp and canon in opt._leaf_meta:
        opt._leaf_meta[kp] = opt._leaf_meta[canon]
        return opt._leaf_meta[canon]
    if has_restored_state(state):
        meta = build_restored_meta(opt, canon, parameter, state)
    else:
        meta = classify_leaf(opt, canon, parameter, mx)
        if (
            meta.get("is_emb_rowv")
            and opt.config.emb_state_mode == "lazy_row_v_int8_m"
            and len(opt._tied_canonical.get(canon, [canon])) > 1
        ):
            raise ValueError(f"Mode B lazy_row_v_int8_m forbids tied embedding parameter: {canon}")
        allocate_leaf_state(opt, meta, parameter, state, mx)
    opt._leaf_meta[kp] = meta
    cache_trunk_dims(opt, key_path_to_str(canon), meta, parameter, mx)
    return meta


def launch_trunk_graph(
    opt: Any,
    path_s: str,
    g: Any,
    p: Any,
    st: dict[str, Any],
    fp_arr: Any,
    ctx: GraphStepContext,
    seed: int,
) -> Any:
    validate_grad_shape(path_s, p, g)
    numel = int(p.size)
    validate_numel_bounds(path_s, numel, require_block128=True)
    mx = ctx.mx
    is_bf16_g = getattr(g, "dtype", None) == mx.bfloat16
    dims_arr = opt._get_trunk_dims(path_s, numel, mx, seed)
    if opt._ext is not None:
        g_in = g if is_bf16_g else g.astype(mx.float32)
        out = opt._ext.zipsr_inplace_step(
            p, g_in, st["mq"], st["ms"], st["vq"], st["vs"], dims_arr, fp_arr, ctx.step_u,
            bf16_grad=is_bf16_g, use_cautious=1 if opt.config.use_cautious else 0,
            m_nf4_sr=1 if opt.config.m_nf4_sr else 0, n_rounds=opt.config.n_rounds,
        )  # fmt: skip
    else:
        g_buf = (
            g.reshape((-1,)).view(mx.uint16) if is_bf16_g else g.reshape((-1,)).astype(mx.float32)
        )
        nb = numel // 128
        out = get_adamw_kernel(bf16_grad=is_bf16_g)(
            inputs=[p.reshape((-1,)).view(mx.uint16), g_buf, st["mq"], st["ms"], st["vq"], st["vs"], dims_arr, fp_arr, ctx.step_u],
            output_shapes=[(numel,), (numel // 2,), (nb,), (numel // 2,), (nb,)],
            output_dtypes=[mx.uint16, mx.uint8, mx.float32, mx.uint8, mx.float32],
            grid=(numel // 2, 1, 1), threadgroup=(64, 1, 1),
        )  # fmt: skip
    st["mq"], st["ms"], st["vq"], st["vs"] = out[1], out[2], out[3], out[4]
    return out[0] if opt._ext is not None else out[0].view(mx.bfloat16).reshape(p.shape)


def apply_leaf_with_meta(
    opt: Any,
    path_s: str,
    g: Any,
    p: Any,
    st: dict[str, Any],
    meta: dict[str, Any],
    ctx: GraphStepContext,
) -> Any:
    fp16_dt = getattr(ctx.mx, "float16", None)
    if fp16_dt is not None and getattr(p, "dtype", None) == fp16_dt:
        ctx.fp16_paths.append(path_s)
    if meta.get("is_emb_rowv"):
        return launch_emb_rowv_graph(
            opt._ext, g, p, st, seed=meta["seed"], no_decay=meta["no_decay"],
            ctx=ctx, cfg=opt.config, path=path_s,
        )  # fmt: skip
    if meta["is_island"]:
        sc = ctx.fp32_nodecay if meta["no_decay"] else ctx.fp32_decay
        use_caut = (
            opt._fp32_island_cautious
            and opt.config.use_cautious
            and not meta.get("cautious_exempt", False)
        )
        return apply_fp32_graph(
            g, p, st, sc, ctx.mx, use_cautious=use_caut, min_phi=ctx.min_phi, path=path_s
        )
    fp_arr = ctx.fparams_nodecay if meta["no_decay"] else ctx.fparams_decay
    return launch_trunk_graph(opt, path_s, g, p, st, fp_arr, ctx, seed=meta["seed"])


def compute_updated_canon(
    opt: Any, parameters: Any, flat_g: dict[KeyPath, Any], ctx: GraphStepContext
) -> dict[KeyPath, Any]:
    updated: dict[KeyPath, Any] = {}
    batch_entries: list[tuple[KeyPath, Any, Any, dict[str, Any], dict[str, Any]]] = []
    use_batch = (
        opt._use_batch_primitive
        and opt._ext is not None
        and callable(getattr(opt._ext, "zipsr_inplace_step_batch", None))
    )
    for canon, paths in opt._tied_canonical.items():
        eff_g = sum_tied_grads(paths, flat_g, ctx.mx)
        p, st = lookup_key_path(parameters, canon), lookup_key_path(opt._state, canon)
        if eff_g is None or not isinstance(st, dict):
            continue
        meta = opt._leaf_meta.get(canon) or init_leaf_state(opt, canon, p, st, ctx.mx)
        if use_batch and not meta["is_island"] and not meta.get("is_emb_rowv"):
            batch_entries.append((canon, eff_g, p, st, meta))
        else:
            updated[canon] = apply_leaf_with_meta(
                opt, key_path_to_str(canon), eff_g, p, st, meta, ctx
            )
    if batch_entries:
        updated.update(dispatch_batch_entries(opt._ext, batch_entries, opt, ctx))
    return updated


def apply_single_impl(
    opt: Any, gradient: Any, parameter: Any, state: dict[str, Any], ctx: GraphStepContext, mx: Any
) -> Any:
    label = opt._single_leaf_ids.setdefault(id(state), f"_single_{len(opt._single_leaf_ids)}")
    kp: KeyPath = (label,)
    if has_restored_state(state):
        meta = opt._build_restored_meta(kp, parameter, state)
    else:
        meta = opt._classify_leaf(kp, parameter, mx)
        opt._allocate_leaf_state(meta, parameter, state, mx)
    return opt._apply_leaf_with_meta(label, gradient, parameter, state, meta, ctx)
