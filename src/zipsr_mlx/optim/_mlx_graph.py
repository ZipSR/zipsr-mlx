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
"""Pure-functional graph helpers, key-path traversal, and tree builders for ZipSRAdamWMLX."""

from __future__ import annotations

import dataclasses
from typing import Any

from ..core.policy import ZipSRConfig, compute_cautious_min_phi
from ._emb_rowv_ops import build_fparams_pair_graph, compute_bias_correction_graph
from ._shared import (
    SMALL_ISLAND_MAX_NUMEL,
    get_compiled_fp32_step,
    key_path_to_str,
    run_fp32_split_4x1_step,
    stack_1d,
    validate_grad_shape,
    validate_numel_bounds,
)

KeyPath = tuple[str | int, ...]


def is_leaf_array(obj: Any) -> bool:
    return (
        not isinstance(obj, (dict, list, tuple, str, bytes, bool, int, float))
        and hasattr(obj, "shape")
        and hasattr(obj, "dtype")
    )


def has_restored_state(st: dict[str, Any]) -> bool:
    return ("w32" in st) or ("mq" in st) or ("v_row" in st)


def ensure_state_skeleton(params: Any, state: Any) -> Any:
    if isinstance(params, dict):
        target = state if isinstance(state, dict) else {}
        for k, v in params.items():
            if v is None or (not isinstance(v, (dict, list, tuple)) and not is_leaf_array(v)):
                continue
            cur = target.get(k)
            target[k] = (
                (cur if isinstance(cur, dict) else {})
                if is_leaf_array(v)
                else ensure_state_skeleton(v, cur)
            )
        return target
    if isinstance(params, (list, tuple)):
        cur_list = list(state) if isinstance(state, (list, tuple)) else []
        out = [
            _skeleton_seq_item(v, cur_list[i] if i < len(cur_list) else None)
            for i, v in enumerate(params)
        ]
        return type(params)(out)
    return state if isinstance(state, dict) else {}


def _skeleton_seq_item(val: Any, existing: Any) -> Any:
    if val is None or (not isinstance(val, (dict, list, tuple)) and not is_leaf_array(val)):
        return existing
    if is_leaf_array(val):
        return existing if isinstance(existing, dict) else {}
    return ensure_state_skeleton(val, existing)


@dataclasses.dataclass
class GraphStepContext:
    fparams_decay: Any
    fparams_nodecay: Any
    step_u: Any
    step_u_2: Any
    is_first_u32: Any
    lr_f32: Any
    inv_bc1: Any
    inv_sqrt_bc2: Any
    lr_wd: Any
    fp32_decay: tuple[Any, ...]
    fp32_nodecay: tuple[Any, ...]
    min_phi: Any
    fp16_paths: list[str]
    mx: Any


def _build_step_u_parts(step_u64: Any, mx: Any) -> tuple[Any, Any, Any]:
    u64_dt = getattr(mx, "uint64", mx.uint32)
    lo = step_u64.astype(mx.uint32)
    hi = (step_u64 // mx.array(4294967296, dtype=u64_dt)).astype(mx.uint32)
    is_first = (step_u64 == mx.array(1, dtype=u64_dt)).astype(mx.uint32)
    return stack_1d(mx, [lo, hi, is_first], mx.uint32), stack_1d(mx, [lo, hi], mx.uint32), is_first


def build_graph_step_ctx(step_u64: Any, lr_arr: Any, cfg: ZipSRConfig, mx: Any) -> GraphStepContext:
    u64_dt = getattr(mx, "uint64", mx.uint32)
    safe_step = mx.maximum(step_u64, mx.array(1, dtype=u64_dt))
    lr_f32 = (
        lr_arr.astype(mx.float32) if hasattr(lr_arr, "astype") else mx.array(lr_arr, mx.float32)
    )
    inv_bc = compute_bias_correction_graph(safe_step, cfg, mx)
    min_phi_val = compute_cautious_min_phi(cfg.cautious_max_scale, cfg.block_size)
    fp_trip = build_fparams_pair_graph(lr_f32, inv_bc[0], inv_bc[1], cfg, mx, min_phi_val)
    su = _build_step_u_parts(safe_step, mx)
    base = (
        mx.array(cfg.beta1, mx.float32), mx.array(1.0 - cfg.beta1, mx.float32),
        mx.array(cfg.beta2, mx.float32), mx.array(1.0 - cfg.beta2, mx.float32),
        inv_bc[0], inv_bc[1], mx.array(cfg.eps, mx.float32), lr_f32,
    )  # fmt: skip
    return GraphStepContext(
        fparams_decay=fp_trip[0], fparams_nodecay=fp_trip[1], step_u=su[0], step_u_2=su[1],
        is_first_u32=su[2], lr_f32=lr_f32, inv_bc1=inv_bc[0], inv_sqrt_bc2=inv_bc[1],
        lr_wd=fp_trip[2], fp32_decay=(*base, fp_trip[2]), fp32_nodecay=(*base, mx.array(0.0, mx.float32)),
        min_phi=mx.array(max(0.25, min_phi_val), mx.float32), fp16_paths=[], mx=mx,
    )  # fmt: skip


def flatten_key_paths(node: Any, prefix: KeyPath = ()) -> list[tuple[KeyPath, Any]]:
    out: list[tuple[KeyPath, Any]] = []
    if isinstance(node, (dict, list, tuple)):
        pairs = node.items() if isinstance(node, dict) else enumerate(node)
        for k, v in pairs:
            if v is None:
                continue
            kp = (*prefix, k)
            if is_leaf_array(v):
                out.append((kp, v))
            elif isinstance(v, (dict, list, tuple)):
                out.extend(flatten_key_paths(v, kp))
        return out
    if node is not None and is_leaf_array(node):
        out.append((prefix or ("_single",), node))
    return out


def apply_fp32_graph(
    g: Any,
    p: Any,
    st: dict[str, Any],
    sc: tuple[Any, ...],
    mx: Any,
    *,
    use_cautious: bool = False,
    min_phi: Any = None,
    path: str = "fp32",
) -> Any:
    validate_grad_shape(path, p, g)
    validate_numel_bounds(path, int(p.size))
    floor_25 = mx.array(0.25, dtype=mx.float32)
    eff_floor = (
        floor_25
        if min_phi is None
        else mx.maximum(
            min_phi.astype(mx.float32)
            if hasattr(min_phi, "astype")
            else mx.array(min_phi, mx.float32),
            floor_25,
        )
    )
    if int(p.size) >= SMALL_ISLAND_MAX_NUMEL:
        bufs = [st.pop("w32"), st.pop("m32"), st.pop("v32"), g]
        w_new, m_new, v_new, p_new = run_fp32_split_4x1_step(
            bufs, sc, mx, p.dtype, use_cautious=use_cautious, min_phi=eff_floor
        )
    else:
        fn = get_compiled_fp32_step(mx, p.dtype, shapeless=True, use_cautious=use_cautious)
        w_new, m_new, v_new, p_new = (
            fn(st["w32"], st["m32"], st["v32"], g, *sc, eff_floor)
            if use_cautious
            else fn(st["w32"], st["m32"], st["v32"], g, *sc)
        )
    st["w32"], st["m32"], st["v32"] = w_new, m_new, v_new
    return p_new


def walk_buckets_counts(node: Any, acc: dict[str, int]) -> None:
    if isinstance(node, dict):
        if "mq" in node:
            acc["zipsr_tensors"] += 1
            acc["zipsr_params"] += int(node["mq"].size) * 2
            return
        if "w32" in node:
            acc["fp32_island_tensors"] += 1
            acc["fp32_island_params"] += int(node["w32"].size)
            return
        if "v_row" in node:
            acc["emb_rowv_tensors"] += 1
            acc["emb_rowv_params"] += int(node["m_q_i8"].size)
            return
        for k, v in node.items():
            if k not in ("step", "learning_rate"):
                walk_buckets_counts(v, acc)
    elif isinstance(node, (list, tuple)):
        for v in node:
            walk_buckets_counts(v, acc)


def lookup_key_path(root: Any, key_path: KeyPath, fallback: Any = None) -> Any:
    cur: Any = root
    for seg in key_path:
        if isinstance(cur, dict) and seg in cur:
            cur = cur[seg]
        elif isinstance(cur, (list, tuple)) and isinstance(seg, int) and 0 <= seg < len(cur):
            cur = cur[seg]
        else:
            return fallback
    return cur


def _build_update_leaf(
    val: Any, kp: KeyPath, alias_map: dict[KeyPath, KeyPath], updated: dict[KeyPath, Any]
) -> Any:
    if val is None or (not isinstance(val, (dict, list, tuple)) and not is_leaf_array(val)):
        return None
    if is_leaf_array(val):
        return updated.get(alias_map.get(kp, kp))
    return build_update_tree(val, kp, alias_map, updated)


def build_update_tree(
    node: Any, prefix: KeyPath, alias_map: dict[KeyPath, KeyPath], updated: dict[KeyPath, Any]
) -> Any:
    if isinstance(node, dict):
        out_d: dict[Any, Any] = {}
        for k, v in node.items():
            item = _build_update_leaf(v, (*prefix, k), alias_map, updated)
            if item is not None and (not isinstance(item, dict) or item):
                out_d[k] = item
        return out_d
    if isinstance(node, (list, tuple)):
        seq = [_build_update_leaf(v, (*prefix, i), alias_map, updated) for i, v in enumerate(node)]
        return type(node)(seq) if any(x is not None for x in seq) else None
    kp = prefix or ("_single",)
    return updated.get(alias_map.get(kp, kp))


def pack_batch_leaf_inputs(
    entries: list[tuple[KeyPath, Any, Any, dict[str, Any], dict[str, Any]]],
    opt: Any,
    ctx: GraphStepContext,
) -> tuple[list[list[Any]], list[bool], list[int], list[int], list[int]]:
    leaf_inputs: list[list[Any]] = []
    flags: tuple[list[bool], list[int], list[int], list[int]] = ([], [], [], [])
    for canon, g, p, st, meta in entries:
        ps = key_path_to_str(canon)
        validate_grad_shape(ps, p, g)
        validate_numel_bounds(ps, int(p.size), require_block128=True)
        is_bf16 = getattr(g, "dtype", None) == ctx.mx.bfloat16
        leaf_inputs.append([
            p, g if is_bf16 else g.astype(ctx.mx.float32),
            st["mq"], st["ms"], st["vq"], st["vs"],
            opt._get_trunk_dims(ps, int(p.size), ctx.mx, meta["seed"]),
            ctx.fparams_nodecay if meta["no_decay"] else ctx.fparams_decay,
            ctx.step_u,
        ])  # fmt: skip
        flags[0].append(is_bf16)
        flags[1].append(1 if opt.config.use_cautious else 0)
        flags[2].append(1 if opt.config.m_nf4_sr else 0)
        flags[3].append(opt.config.n_rounds)
    return leaf_inputs, flags[0], flags[1], flags[2], flags[3]


def dispatch_batch_entries(
    ext: Any,
    batch_entries: list[tuple[KeyPath, Any, Any, dict[str, Any], dict[str, Any]]],
    opt: Any,
    ctx: GraphStepContext,
) -> dict[KeyPath, Any]:
    li, bf16_g, caut, sr, rnd = pack_batch_leaf_inputs(batch_entries, opt, ctx)
    outs = ext.zipsr_inplace_step_batch(li, bf16_g, caut, sr, rnd)
    updated: dict[KeyPath, Any] = {}
    for entry, out in zip(batch_entries, outs, strict=True):
        entry[3]["mq"], entry[3]["ms"], entry[3]["vq"], entry[3]["vs"] = (
            out[1],
            out[2],
            out[3],
            out[4],
        )
        updated[entry[0]] = out[0]
    return updated
